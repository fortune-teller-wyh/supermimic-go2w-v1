# SPDX-License-Identifier: MIT
"""Analytic differentiable MDP for Go2-W smooth back-center acceleration minimization."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .rotations import mat_to_6d, mat_to_quat, quat_to_mat, yaw_mat
from .spec import (
    ACTION_SCALE_WHEEL,
    CONTROL_DT,
    EFFORT_LIMIT_LEG,
    EFFORT_LIMIT_WHEEL,
    KD_LEG,
    KD_WHEEL,
    KP_LEG,
    WHEEL_VEL_LIMIT,
    RobotSpec,
)

# Max positive reward rate = 2.0 (lin) + 1.2 (ang) + 1.0 (height) + 1.0 (orient) + 1.5 (smooth_acc) = 6.7
MAX_STEP_REWARD = 6.7 * CONTROL_DT
XI_DIM = 4  # [friction(1), com_offset(3)]


@dataclass
class RewardCfg:
    # --- Velocity & posture tracking ---
    w_track_lin: float = 2.0
    sigma_lin: float = 0.25
    w_track_lin_sq: float = -1.00
    lin_err_clip: float = 2.0

    w_track_ang: float = 1.2
    sigma_ang: float = 0.25
    w_track_ang_sq: float = -0.50
    ang_err_clip: float = 3.0

    w_height: float = 1.0
    sigma_height: float = 0.0025  # (0.05 m)^2
    w_height_sq: float = -12.0
    height_err_clip: float = 0.20

    w_orient: float = 1.0
    sigma_orient: float = 0.02
    w_orient_sq: float = -2.5

    # --- Primary objective: Back-center minimum acceleration & jerk ---
    w_smooth_acc_exp: float = 1.5
    sigma_smooth_acc: float = 1.5
    w_back_acc_z: float = -0.40       # vertical back acceleration a_z^2
    w_back_acc_xy: float = -0.18      # uncommanded horizontal back acceleration (a_xy - a_ref_xy)^2
    w_back_ang_acc_xy: float = -0.02  # roll/pitch angular acceleration alpha_xy^2
    w_back_jerk: float = -1.5e-4      # jerk ||da/dt||^2 (well scaled for dt=0.02s, 2x weight on z-jerk)
    acc_clip: float = 10.0
    ang_acc_clip: float = 20.0
    jerk_clip: float = 40.0

    # --- Motion & actuator regularization ---
    w_lin_vel_z: float = -0.50
    w_ang_vel_xy: float = -0.05
    w_leg_pos: float = -0.15         # gentle return to standing posture (leaves room for suspension)
    w_leg_vel: float = -0.005
    w_wheel_vel: float = -2e-5
    w_action_rate: float = -0.02
    w_joint_torque: float = -5e-5
    w_wheel_power: float = -2e-4

    # --- Termination ---
    w_termination: float = -15.0
    term_height: float = 0.18
    term_tilt_cos: float = 0.707     # cos(45 deg)
    term_speed: float = 12.0


def invariant_features(S) -> torch.Tensor:
    """Yaw- and xy-position-invariant state features for WorldModel and Critic."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ),
        dim=-1,
    )


def compute_back_acceleration(
    S0,
    S1,
    r_back_b: torch.Tensor,
    dt: float = CONTROL_DT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Analytic differentiable rigid-body acceleration at the back-center point.

    Returns:
        a_back_h: (..., 3) back-center linear acceleration in heading (yaw-aligned) frame [m/s^2]
                  (x = forward, y = left, z = world up)
        alpha_b:  (..., 3) base angular acceleration in body frame [rad/s^2]
        a_base_w: (..., 3) base origin linear acceleration in world frame [m/s^2]
    """
    _, _, v0, w0, _, _ = S0
    _, R1, v1, w1, _, _ = S1
    a_base_w = (v1 - v0) / dt
    alpha_w = (w1 - w0) / dt
    w_mid = 0.5 * (w0 + w1)

    # r_back in world frame: R1 @ r_back_b
    r_w = (R1 @ r_back_b.view(*([1] * (R1.dim() - 2)), 3, 1)).squeeze(-1)
    # Rigid-body point acceleration: a_P = a_O + alpha x r + omega x (omega x r)
    a_tangential = torch.linalg.cross(alpha_w, r_w, dim=-1)
    a_centripetal = torch.linalg.cross(w_mid, torch.linalg.cross(w_mid, r_w, dim=-1), dim=-1)
    a_back_w = a_base_w + a_tangential + a_centripetal

    H1 = yaw_mat(R1)
    a_back_h = (H1.transpose(-1, -2) @ a_back_w.unsqueeze(-1)).squeeze(-1)
    alpha_b = (R1.transpose(-1, -2) @ alpha_w.unsqueeze(-1)).squeeze(-1)
    return a_back_h, alpha_b, a_base_w


def normalize_xi(xi: torch.Tensor) -> torch.Tensor:
    """Normalize sim context xi = [friction(1), com_offset(3)]."""
    return torch.cat(((xi[..., :1] - 0.8) / 0.4, xi[..., 1:4] / 0.05), dim=-1)


class MDP:
    """Analytic MDP shared identically by real PhysX simulation and imagined BPTT rollouts."""

    def __init__(
        self,
        spec: RobotSpec,
        cmd,
        default_q: torch.Tensor,
        cfg: RewardCfg | None = None,
        xi_dim: int = XI_DIM,
        qd_limit: torch.Tensor | None = None,
        terrain_dim: int = 0,
    ):
        self.spec = spec
        self.cmd = cmd
        self.cfg = cfg or RewardCfg()
        self.dev = cmd.cmd.device
        self.xi_dim = int(xi_dim)
        self.terrain_dim = int(terrain_dim)
        self.dt = float(spec.control_dt)

        self.nq, self.nd, self.na, self.nj = spec.nq, spec.nd, spec.na, spec.nj
        self.q_idx_t = torch.tensor(spec.q_idx, dtype=torch.long, device=self.dev)
        self.qd_idx_t = torch.tensor(spec.qd_idx, dtype=torch.long, device=self.dev)
        self.leg_idx_t = torch.tensor(spec.leg_idx, dtype=torch.long, device=self.dev)
        self.wheel_idx_t = torch.tensor(spec.wheel_idx, dtype=torch.long, device=self.dev)
        self.leg_scales_t = torch.tensor(spec.leg_action_scales, dtype=torch.float32, device=self.dev)
        self.r_back_b = torch.tensor(spec.back_offset, dtype=torch.float32, device=self.dev)

        self.default_q = default_q.to(device=self.dev, dtype=torch.float32)
        self.default_q_leg = self.default_q[self.leg_idx_t]

        # Observation noise (matching realistic proprioception + IMU)
        # obs layout: [q_leg - q0 (12), qd_leg (12), qd_wheel (4), w_b (3), g_b (3), a_prev (16)] = 50
        noise = torch.zeros(self.obs_dim, device=self.dev)
        noise[: self.nq] = 0.01
        noise[self.nq : self.nq + self.spec.nl] = 0.35
        noise[self.nq + self.spec.nl : self.nq + self.nd] = 0.8
        noise[self.nq + self.nd : self.nq + self.nd + 3] = 0.15
        noise[self.nq + self.nd + 3 : self.nq + self.nd + 6] = 0.03
        # a_prev has zero noise
        self.obs_noise = noise
        self.max_step_reward = MAX_STEP_REWARD

        if spec.q_lo is not None and spec.q_hi is not None:
            self.q_lo_t = spec.q_lo.to(self.dev)[self.q_idx_t]
            self.q_hi_t = spec.q_hi.to(self.dev)[self.q_idx_t]
        else:
            self.q_lo_t = self.q_hi_t = None

        if qd_limit is not None:
            qd_limit = qd_limit.to(self.dev) if torch.is_tensor(qd_limit) else torch.tensor(qd_limit, device=self.dev)
            self.qd_max = qd_limit[self.qd_idx_t].abs().clamp(min=20.0, max=80.0)
        else:
            self.qd_max = torch.full((self.nd,), 60.0, device=self.dev)

    @property
    def state_dim(self) -> int:
        # p(3) + quat(4) + v(3) + w(3) + q_leg(12) + qd_all(16) = 41
        return 13 + self.nq + self.nd

    @property
    def wm_out_dim(self) -> int:
        # dp(3) + dth(3) + dv_b(3) + dw_b(3) + dq_leg(12) + dqd_all(16) = 40
        return 12 + self.nq + self.nd

    @property
    def inv_dim(self) -> int:
        # z(1) + rot6d(6) + v_b(3) + w_b(3) + q_leg(12) + qd_all(16) = 41
        return 13 + self.nq + self.nd

    @property
    def obs_dim(self) -> int:
        # q_leg_rel(12) + qd_all(16) + w_b(3) + g_b(3) + a_prev(16) = 50
        return self.nq + self.nd + 6 + self.na

    @property
    def critic_extra(self) -> int:
        # err(4) + a_back_h(3) + xi(xi_dim)
        return 7 + self.xi_dim

    def flatten_state(self, S) -> torch.Tensor:
        p, R, v, w, q, qd = S
        return torch.cat((p, mat_to_quat(R), v, w, q, qd), dim=-1)

    def unflatten_state(self, x: torch.Tensor):
        nq, nd = self.nq, self.nd
        p = x[..., 0:3]
        R = quat_to_mat(x[..., 3:7])
        v = x[..., 7:10]
        w = x[..., 10:13]
        q = x[..., 13 : 13 + nq]
        qd = x[..., 13 + nq : 13 + nq + nd]
        return (p, R, v, w, q, qd)

    def sanitize(self, S):
        """Clamp imagined states into a physically valid box to prevent rollout divergence."""
        p, R, v, w, q, qd = S
        p = torch.stack((p[..., 0], p[..., 1], p[..., 2].clamp(0.05, 1.5)), dim=-1)
        v = v.clamp(-12.0, 12.0)
        w = w.clamp(-25.0, 25.0)
        if self.q_lo_t is not None and self.q_hi_t is not None:
            q = torch.maximum(torch.minimum(q, self.q_hi_t), self.q_lo_t)
        else:
            q = q.clamp(-4.0, 4.0)
        qd = torch.maximum(torch.minimum(qd, self.qd_max), -self.qd_max)
        return (p, R, v, w, q, qd)

    def obs(self, S, a_prev: torch.Tensor) -> torch.Tensor:
        _, R, _, w, q, qd = S
        Rt = R.transpose(-1, -2)
        w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        g_b = -R[..., 2, :]  # projected gravity vector in body frame (upright -> [0, 0, -1])
        return torch.cat((q - self.default_q_leg, qd, w_b, g_b, a_prev), dim=-1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2.0 * torch.rand_like(o) - 1.0) * self.obs_noise

    def back_accel(self, S0, S1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return compute_back_acceleration(S0, S1, self.r_back_b, dt=self.dt)

    def reward(
        self,
        S0,
        S1,
        f1: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        a_back_prev: torch.Tensor | None = None,
        terms: bool = False,
    ):
        """Analytic differentiable reward combining command tracking and back-center smoothness."""
        c = self.cfg
        p, R, v, w, q, qd = S1
        cmd = self.cmd.cmd_at(f1)
        acc_ref = self.cmd.acc_ref_at(f1)

        vx_cmd, vy_cmd, wz_cmd, h_cmd = cmd[..., 0], cmd[..., 1], cmd[..., 2], cmd[..., 3]
        Rt = R.transpose(-1, -2)
        v_b = (Rt @ v.unsqueeze(-1)).squeeze(-1)
        w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)

        # Heading-aligned horizontal velocity
        fx, fy = R[..., 0, 0], R[..., 1, 0]
        fn = torch.sqrt(fx * fx + fy * fy + 1e-8)
        v_fwd = (v[..., 0] * fx + v[..., 1] * fy) / fn
        v_lat = (v[..., 1] * fx - v[..., 0] * fy) / fn

        # Projected gravity: upright => g_b = (0, 0, -1), roll/pitch error => g_b[..., :2]
        g_b = -R[..., 2, :]
        g_xy_sq = g_b[..., 0] ** 2 + g_b[..., 1] ** 2

        e_vx = torch.clamp(vx_cmd - v_fwd, -c.lin_err_clip, c.lin_err_clip)
        e_vy = torch.clamp(vy_cmd - v_lat, -c.lin_err_clip, c.lin_err_clip)
        e_wz = torch.clamp(wz_cmd - w_b[..., 2], -c.ang_err_clip, c.ang_err_clip)
        e_h = torch.clamp(h_cmd - p[..., 2], -c.height_err_clip, c.height_err_clip)

        # --- Tracking rewards ---
        r_track_lin = c.w_track_lin * torch.exp(-(e_vx**2 + 0.5 * e_vy**2) / c.sigma_lin)
        r_track_lin_sq = c.w_track_lin_sq * (e_vx**2 + e_vy**2)
        r_track_ang = c.w_track_ang * torch.exp(-(e_wz**2) / c.sigma_ang)
        r_track_ang_sq = c.w_track_ang_sq * (e_wz**2)
        r_height = c.w_height * torch.exp(-(e_h**2) / c.sigma_height)
        r_height_sq = c.w_height_sq * (e_h**2)
        r_orient = c.w_orient * torch.exp(-g_xy_sq / c.sigma_orient)
        r_orient_sq = c.w_orient_sq * g_xy_sq

        # --- Back-center acceleration & jerk ---
        a_back_h, alpha_b, _ = self.back_accel(S0, S1)
        a_err_x = torch.clamp(a_back_h[..., 0] - acc_ref[..., 0], -c.acc_clip, c.acc_clip)
        a_err_y = torch.clamp(a_back_h[..., 1] - acc_ref[..., 1], -c.acc_clip, c.acc_clip)
        a_z = torch.clamp(a_back_h[..., 2], -c.acc_clip, c.acc_clip)
        alpha_xy_sq = (
            torch.clamp(alpha_b[..., 0], -c.ang_acc_clip, c.ang_acc_clip) ** 2
            + torch.clamp(alpha_b[..., 1], -c.ang_acc_clip, c.ang_acc_clip) ** 2
        )

        acc_metric = a_err_x**2 + a_err_y**2 + 4.0 * a_z**2
        r_smooth_acc = c.w_smooth_acc_exp * torch.exp(-acc_metric / c.sigma_smooth_acc)
        r_acc_z = c.w_back_acc_z * (a_z**2)
        r_acc_xy = c.w_back_acc_xy * (a_err_x**2 + a_err_y**2)
        r_ang_acc_xy = c.w_back_ang_acc_xy * alpha_xy_sq

        if a_back_prev is not None:
            jerk_h = torch.clamp((a_back_h - a_back_prev) / self.dt, -c.jerk_clip, c.jerk_clip)
            jerk_sq = jerk_h[..., 0] ** 2 + jerk_h[..., 1] ** 2 + 2.0 * jerk_h[..., 2] ** 2
            r_jerk = c.w_back_jerk * jerk_sq
        else:
            jerk_h = torch.zeros_like(a_back_h)
            r_jerk = torch.zeros_like(v_fwd)

        # --- Regularization & analytic actuator effort ---
        r_vz = c.w_lin_vel_z * (v_b[..., 2] ** 2)
        r_wxy = c.w_ang_vel_xy * (w_b[..., 0] ** 2 + w_b[..., 1] ** 2)
        r_leg_pos = c.w_leg_pos * ((q - self.default_q_leg) ** 2).sum(-1)

        nl = self.spec.nl
        a_leg, a_wheel = a[..., :nl], a[..., nl:]
        qd_leg, qd_wheel = qd[..., :nl], qd[..., nl:]

        r_lvel = c.w_leg_vel * (qd_leg**2).sum(-1)
        r_wvel = c.w_wheel_vel * (qd_wheel**2).sum(-1)
        r_rate = c.w_action_rate * ((a - a_prev) ** 2).sum(-1)

        q_leg_tgt = self.default_q_leg + self.leg_scales_t * a_leg
        v_wheel_tgt = torch.clamp(ACTION_SCALE_WHEEL * a_wheel, -WHEEL_VEL_LIMIT, WHEEL_VEL_LIMIT)
        tau_leg = torch.clamp(KP_LEG * (q_leg_tgt - q) - KD_LEG * qd_leg, -EFFORT_LIMIT_LEG, EFFORT_LIMIT_LEG)
        tau_wheel = torch.clamp(KD_WHEEL * (v_wheel_tgt - qd_wheel), -EFFORT_LIMIT_WHEEL, EFFORT_LIMIT_WHEEL)
        r_torque = c.w_joint_torque * (tau_leg**2).sum(-1)
        r_wpower = c.w_wheel_power * torch.clamp(tau_wheel * qd_wheel, min=0.0).sum(-1)

        term = self.termination(S1).to(v_fwd.dtype)
        r_term = c.w_termination * term

        r = (
            r_track_lin + r_track_lin_sq + r_track_ang + r_track_ang_sq
            + r_height + r_height_sq + r_orient + r_orient_sq
            + r_smooth_acc + r_acc_z + r_acc_xy + r_ang_acc_xy + r_jerk
            + r_vz + r_wxy + r_leg_pos + r_lvel + r_wvel + r_rate
            + r_torque + r_wpower + r_term
        ) * self.dt

        if not terms:
            return r, a_back_h

        return r, a_back_h, {
            "track_lin": r_track_lin * self.dt,
            "track_ang": r_track_ang * self.dt,
            "height": r_height * self.dt,
            "orient": r_orient * self.dt,
            "smooth_acc": r_smooth_acc * self.dt,
            "acc_z": r_acc_z * self.dt,
            "acc_xy": r_acc_xy * self.dt,
            "ang_acc_xy": r_ang_acc_xy * self.dt,
            "jerk": r_jerk * self.dt,
            "e_vx": e_vx.detach().abs(),
            "e_wz": e_wz.detach().abs(),
            "e_h": e_h.detach().abs(),
            "a_back_norm": a_back_h.detach().norm(dim=-1),
            "a_back_z_abs": a_back_h[..., 2].detach().abs(),
            "a_back_err_norm": torch.stack((a_err_x, a_err_y, a_z), -1).detach().norm(dim=-1),
            "jerk_norm": jerk_h.detach().norm(dim=-1),
            "terminated": term.detach(),
        }

    def termination(self, S) -> torch.Tensor:
        p, R, v, _, q, qd = S
        too_low = p[..., 2] < self.cfg.term_height
        tilted = R[..., 2, 2] < self.cfg.term_tilt_cos
        fast = v.norm(dim=-1) > self.cfg.term_speed
        bad = ~torch.isfinite(q).all(-1) | ~torch.isfinite(qd).all(-1) | ~torch.isfinite(p).all(-1)
        return too_low | tilted | fast | bad

    def soft_termination(self, S, tz: float = 0.015, tt: float = 0.025) -> torch.Tensor:
        p, R = S[0], S[1]
        low = torch.sigmoid((self.cfg.term_height - p[..., 2]) / tz)
        tilt = torch.sigmoid((self.cfg.term_tilt_cos - R[..., 2, 2]) / tt)
        return 1.0 - (1.0 - low) * (1.0 - tilt)

    def critic_features(self, S, f: torch.Tensor, xi_n: torch.Tensor, a_back_h: torch.Tensor) -> torch.Tensor:
        p, R, v, w, _, _ = S
        cmd = self.cmd.cmd_at(f)
        Rt = R.transpose(-1, -2)
        v_b = (Rt @ v.unsqueeze(-1)).squeeze(-1)
        w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        err = torch.stack(
            (v_b[..., 0] - cmd[..., 0], v_b[..., 1] - cmd[..., 1], w_b[..., 2] - cmd[..., 2], p[..., 2] - cmd[..., 3]),
            dim=-1,
        )
        return torch.cat((invariant_features(S), err, a_back_h.clamp(-10.0, 10.0), xi_n), dim=-1)
