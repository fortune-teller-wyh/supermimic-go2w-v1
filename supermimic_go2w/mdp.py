# SPDX-License-Identifier: MIT
"""Analytic differentiable MDP for Go2-W smooth back-center acceleration & active suspension (V2.1).

Incorporates official Go2-W kinematics/actuator limits and key lessons from go2w-supermimic:
  - Anti-splay hip abduction constraint (strong hip posture + velocity penalty, terrain-relaxed thigh/calf)
  - Standstill braking penalty at zero command
  - Soft joint position limit penalty (0.9x URDF limits)
  - Differentiable 4-wheel forward kinematics + terrain-gated unnecessary wheel-lift & jitter suppression
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .rotations import mat_to_6d, mat_to_quat, quat_to_mat, yaw_mat
from .spec import (
    ACTION_SCALE_WHEEL,
    CALF_LENGTH,
    CONTROL_DT,
    EFFORT_LIMIT_WHEEL,
    HIP_OFFSETS_B,
    KD_WHEEL,
    THIGH_LENGTH,
    THIGH_Y_OFFSET,
    WHEEL_HALF_WIDTH,
    WHEEL_RADIUS,
    WHEEL_VEL_LIMIT,
    WHEEL_Y_EXTRA,
    RobotSpec,
)

# Max positive reward rate (nominal default; dynamically updated from RewardCfg)
MAX_STEP_REWARD = 6.7 * CONTROL_DT
XI_DIM = 8  # [friction(1), com_offset(3), mass_delta(1), delay_frac(1), kp_scale(1), kd_scale(1)]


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
    w_smooth_acc_exp: float = 2.0
    sigma_smooth_acc: float = 1.2
    w_back_acc_z: float = -1.20       # vertical back acceleration a_z^2 (primary smooth-back objective)
    w_back_acc_xy: float = -0.18      # uncommanded horizontal back acceleration (a_xy - a_ref_xy)^2
    w_back_ang_acc_xy: float = -0.02  # roll/pitch angular acceleration alpha_xy^2
    w_back_jerk: float = -2.0e-4      # jerk ||da/dt||^2 (well scaled for dt=0.02s, 2x weight on z-jerk)
    acc_clip: float = 10.0
    ang_acc_clip: float = 20.0
    jerk_clip: float = 40.0

    # --- Motion, anti-splay posture & actuator regularization (V2.1) ---
    w_lin_vel_z: float = -0.50
    w_ang_vel_xy: float = -0.05
    w_leg_pos: float = -0.35          # thigh/calf posture return (relaxed 50% on bumps; prevents scissor-leg collapse)
    w_leg_sym: float = -0.60          # L/R leg symmetry (relaxed automatically when L/R ground heights differ!)
    w_hip_pos: float = -8.00          # strong anti-splay hip abduction constraint (always active!)
    w_hip_vel: float = -0.06          # damp lateral hip chatter
    w_leg_vel: float = -0.005
    w_wheel_vel: float = -2e-5
    w_action_rate: float = -0.06      # V2.2: balanced 1st-order smoothness (preserves 2-8 Hz active suspension)
    w_action_acc: float = -0.025      # V2.2: gentle 2nd-order action accel ||a_t - 2a_{t-1} + a_{t-2}||^2
    w_joint_torque: float = -5.0e-5   # healthy thigh/hip torque headroom without choking leg stroke
    w_wheel_power: float = -2e-4

    # --- V2.1 go2w-supermimic inspired terms ---
    w_dof_limits: float = -1.50       # soft joint limit violation penalty (0.9x URDF limits)
    soft_limit_factor: float = 0.90
    w_standstill: float = -1.50       # zero-command braking (suppress creep & wheel spin)
    w_wheel_lift: float = -0.25       # terrain-gated unnecessary wheel lift penalty (flat segments only)
    w_rolling_leg_motion: float = -0.005  # terrain-gated flat-ground leg jitter penalty

    # --- Termination ---
    w_termination: float = -15.0
    term_height: float = 0.18
    term_tilt_cos: float = 0.707      # cos(45 deg)
    term_speed: float = 12.0


def invariant_features(S, h_ground: torch.Tensor | None = None) -> torch.Tensor:
    """Yaw- and xy-position-invariant state features for WorldModel and Critic."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    z_feat = (p[..., 2] - h_ground).unsqueeze(-1) if h_ground is not None else p[..., 2:3]
    return torch.cat(
        (
            z_feat,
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
    """Normalize sim context xi.

    Supports both legacy 4-dim [friction, com(3)] and V2.2 8-dim
    [friction, com(3), mass_delta, delay_frac, kp_scale, kd_scale].
    """
    base = torch.cat(((xi[..., :1] - 0.8) / 0.4, xi[..., 1:4] / 0.05), dim=-1)
    if xi.shape[-1] <= 4:
        return base
    return torch.cat(
        (
            base,
            (xi[..., 4:5] - 1.0) / 2.5,
            (xi[..., 5:6] - 0.5) / 0.5,
            (xi[..., 6:7] - 1.0) / 0.15,
            (xi[..., 7:8] - 1.0) / 0.20,
        ),
        dim=-1,
    )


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
        terrain=None,
    ):
        self.spec = spec
        self.cmd = cmd
        self.cfg = cfg or RewardCfg()
        self.dev = cmd.cmd.device
        self.xi_dim = int(xi_dim)
        self.terrain = terrain
        self.terrain_dim = int(terrain.terrain_dim) if terrain is not None else int(terrain_dim)
        self.dt = float(spec.control_dt)

        self.nq, self.nd, self.na, self.nj = spec.nq, spec.nd, spec.na, spec.nj
        self.q_idx_t = torch.tensor(spec.q_idx, dtype=torch.long, device=self.dev)
        self.qd_idx_t = torch.tensor(spec.qd_idx, dtype=torch.long, device=self.dev)
        self.leg_idx_t = torch.tensor(spec.leg_idx, dtype=torch.long, device=self.dev)
        self.wheel_idx_t = torch.tensor(spec.wheel_idx, dtype=torch.long, device=self.dev)
        self.leg_scales_t = torch.tensor(spec.leg_action_scales, dtype=torch.float32, device=self.dev)
        self.r_back_b = torch.tensor(spec.back_offset, dtype=torch.float32, device=self.dev)

        # Per-joint-type indices inside 12-dim q_leg (order-independent)
        self.hip_loc_t = torch.tensor(spec.hip_local_idx, dtype=torch.long, device=self.dev)
        self.flex_loc_t = torch.tensor(
            list(spec.thigh_local_idx) + list(spec.calf_local_idx), dtype=torch.long, device=self.dev
        )
        self.leg_kp_t = torch.tensor(spec.leg_kp, dtype=torch.float32, device=self.dev)
        self.leg_kd_t = torch.tensor(spec.leg_kd, dtype=torch.float32, device=self.dev)
        self.leg_effort_t = torch.tensor(spec.leg_effort_limit, dtype=torch.float32, device=self.dev)

        # Wheel forward-kinematics buffers (FL, FR, RL, RR)
        self._has_fk = len(spec.leg_triplets) == 4
        if self._has_fk:
            self._fk_hip = torch.tensor([t[0] for t in spec.leg_triplets], dtype=torch.long, device=self.dev)
            self._fk_thigh = torch.tensor([t[1] for t in spec.leg_triplets], dtype=torch.long, device=self.dev)
            self._fk_calf = torch.tensor([t[2] for t in spec.leg_triplets], dtype=torch.long, device=self.dev)
            self._hip_off_b = torch.tensor(HIP_OFFSETS_B, dtype=torch.float32, device=self.dev)  # (4, 3)
            self._leg_side = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32, device=self.dev)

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
        self.scan_noise = 0.005

        c = self.cfg
        self.max_step_reward = float(
            (c.w_track_lin + c.w_track_ang + c.w_height + c.w_orient + c.w_smooth_acc_exp) * self.dt
        )

        if spec.q_lo is not None and spec.q_hi is not None:
            self.q_lo_t = spec.q_lo.to(self.dev)[self.q_idx_t]
            self.q_hi_t = spec.q_hi.to(self.dev)[self.q_idx_t]
            mid = 0.5 * (self.q_lo_t + self.q_hi_t)
            half = 0.5 * (self.q_hi_t - self.q_lo_t) * float(c.soft_limit_factor)
            self.q_soft_lo_t = mid - half
            self.q_soft_hi_t = mid + half
        else:
            self.q_lo_t = self.q_hi_t = None
            self.q_soft_lo_t = self.q_soft_hi_t = None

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
        # z_rel(1) + rot6d(6) + v_b(3) + w_b(3) + q_leg(12) + qd_all(16) = 41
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
        if self.terrain is not None:
            h_g = self.terrain.height(p[..., :2])
            z = h_g + (p[..., 2] - h_g).clamp(0.05, 1.5)
        else:
            z = p[..., 2].clamp(0.05, 1.5)
        p = torch.stack((p[..., 0], p[..., 1], z), dim=-1)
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

    def add_obs_bias(
        self,
        o: torch.Tensor,
        q_bias: torch.Tensor | None = None,
        g_bias: torch.Tensor | None = None,
        w_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply constant per-episode encoder zero-offset and IMU roll/pitch/gyro biases."""
        if q_bias is None and g_bias is None and w_bias is None:
            return o
        out = o.clone()
        if q_bias is not None:
            qb = q_bias.unsqueeze(-2) if (out.ndim == q_bias.ndim + 1) else q_bias
            out[..., : self.nq] = out[..., : self.nq] + qb
        w_idx = self.nq + self.nd
        if w_bias is not None:
            wb = w_bias.unsqueeze(-2) if (out.ndim == w_bias.ndim + 1) else w_bias
            out[..., w_idx : w_idx + 3] = out[..., w_idx : w_idx + 3] + wb
        g_idx = w_idx + 3
        if g_bias is not None:
            gb = g_bias.unsqueeze(-2) if (out.ndim == g_bias.ndim + 1) else g_bias
            g_new = out[..., g_idx : g_idx + 3] + gb
            out[..., g_idx : g_idx + 3] = g_new / g_new.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return out

    def add_scan_noise(self, scan: torch.Tensor) -> torch.Tensor:
        return scan + (2.0 * torch.rand_like(scan) - 1.0) * self.scan_noise

    def back_accel(self, S0, S1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return compute_back_acceleration(S0, S1, self.r_back_b, dt=self.dt)

    def wheel_geometry(self, p: torch.Tensor, R: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact differentiable 4-wheel centers in world frame (..., 4, 3) and vertical half-extents (..., 4).

        Uses official Unitree Go2-W URDF link lengths (thigh=0.213, calf=0.2264, wheel R=0.086, w/2=0.026).
        """
        hip = q[..., self._fk_hip]      # (..., 4)
        thigh = q[..., self._fk_thigh]  # (..., 4)
        calf = q[..., self._fk_calf]    # (..., 4)

        x_h = -THIGH_LENGTH * torch.sin(thigh) - CALF_LENGTH * torch.sin(thigh + calf)
        z_h = -THIGH_LENGTH * torch.cos(thigh) - CALF_LENGTH * torch.cos(thigh + calf)
        y_h = self._leg_side * (THIGH_Y_OFFSET + WHEEL_Y_EXTRA)

        ch, sh = torch.cos(hip), torch.sin(hip)
        p_b = torch.stack(
            (
                x_h + self._hip_off_b[:, 0],
                y_h * ch - z_h * sh + self._hip_off_b[:, 1],
                y_h * sh + z_h * ch + self._hip_off_b[:, 2],
            ),
            dim=-1,
        )  # (..., 4, 3)

        p_w = p.unsqueeze(-2) + torch.einsum("...ij,...kj->...ki", R, p_b)
        # Wheel axle in body frame is (0, cos(hip), sin(hip)); vertical world component is R[..., 2, 1]*ch + R[..., 2, 2]*sh
        axle_z = R[..., 2, 1].unsqueeze(-1) * ch + R[..., 2, 2].unsqueeze(-1) * sh
        radius_z = WHEEL_RADIUS * torch.sqrt((1.0 - axle_z * axle_z).clamp_min(1e-6)) + WHEEL_HALF_WIDTH * axle_z.abs()
        return p_w, radius_z

    def reward(
        self,
        S0,
        S1,
        f1: torch.Tensor,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        a_back_prev: torch.Tensor | None = None,
        a_prev2: torch.Tensor | None = None,
        terms: bool = False,
    ):
        """Analytic differentiable reward combining command tracking, active suspension, and anti-splay."""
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

        # Active suspension height target: track low-pass smoothed terrain mean + h_cmd
        # so 12 legs actively absorb bumps and waves instead of bobbing with the ground!
        h_smooth = self.terrain.smooth_height(p[..., :2]) if self.terrain is not None else 0.0

        e_vx = torch.clamp(vx_cmd - v_fwd, -c.lin_err_clip, c.lin_err_clip)
        e_vy = torch.clamp(vy_cmd - v_lat, -c.lin_err_clip, c.lin_err_clip)
        e_wz = torch.clamp(wz_cmd - w_b[..., 2], -c.ang_err_clip, c.ang_err_clip)
        e_h = torch.clamp((h_smooth + h_cmd) - p[..., 2], -c.height_err_clip, c.height_err_clip)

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

        # --- Regularization, anti-splay posture & wheel-local rolling rewards (V2.1) ---
        r_vz = c.w_lin_vel_z * (v_b[..., 2] ** 2)
        r_wxy = c.w_ang_vel_xy * (w_b[..., 0] ** 2 + w_b[..., 1] ** 2)

        nl = self.spec.nl
        a_leg, a_wheel = a[..., :nl], a[..., nl:]
        qd_leg, qd_wheel = qd[..., :nl], qd[..., nl:]

        leg_dev = q - self.default_q_leg
        hip_dev = leg_dev[..., self.hip_loc_t]
        flex_dev = leg_dev[..., self.flex_loc_t]
        qd_hip = qd_leg[..., self.hip_loc_t]

        # Hip abduction stays strongly constrained everywhere (eliminates unnatural sideways splay)
        r_hip_pos = c.w_hip_pos * (hip_dev**2).sum(-1)
        r_hip_vel = c.w_hip_vel * (qd_hip**2).sum(-1)

        # Wheel-local terrain relief, unnecessary wheel-lift suppression & adaptive thigh/calf posture
        if self._has_fk and (c.w_wheel_lift != 0.0 or c.w_rolling_leg_motion != 0.0 or self.terrain is not None):
            wheel_p_w, wheel_rz = self.wheel_geometry(p, R, q)  # (..., 4, 3), (..., 4)
            if self.terrain is not None:
                # Use full robot-scale relief scan (1.25m x 0.72m, like go2w-supermimic) so sine-wave crests
                # are never misclassified as flat ground!
                full_rel = self.terrain.relief(p, R)  # (..., 35)
                body_relief = full_rel.amax(dim=-1) - full_rel.amin(dim=-1)  # (...,)
                wheel_hg = self.terrain.height(wheel_p_w[..., :2])  # (..., 4)
            else:
                body_relief = torch.zeros_like(v_fwd)
                wheel_hg = torch.zeros_like(wheel_rz)

            # Relax thigh/calf posture penalty moderately (50%) on rough terrain while keeping scissor-legs impossible
            flex_mult = 1.0 - 0.50 * (body_relief / 0.05).clamp(0.0, 1.0)
            r_leg_pos = c.w_leg_pos * flex_mult * (flex_dev**2).sum(-1)

            # L/R leg symmetry: strong on flat & symmetric bumps/waves, automatically relaxed on asymmetric L/R moguls
            th_q = q[..., self._fk_thigh]  # (..., 4) = FL, FR, RL, RR
            ca_q = q[..., self._fk_calf]
            sym_sq = (
                (th_q[..., 0] - th_q[..., 1]) ** 2
                + (th_q[..., 2] - th_q[..., 3]) ** 2
                + (ca_q[..., 0] - ca_q[..., 1]) ** 2
                + (ca_q[..., 2] - ca_q[..., 3]) ** 2
            )
            lr_diff = (wheel_hg[..., 0] - wheel_hg[..., 1]).abs() + (wheel_hg[..., 2] - wheel_hg[..., 3]).abs()
            sym_mult = 1.0 - 0.80 * (lr_diff / 0.06).clamp(0.0, 1.0)
            r_leg_sym = c.w_leg_sym * sym_mult * sym_sq
            leg_sym_rms = torch.sqrt(0.25 * sym_sq + 1e-12).detach()

            # Terrain-gated rolling preference: ONLY on genuinely flat patches (<2 cm relief) during straight motion,
            # discourage unnecessary wheel lift (>10 mm) and leg jitter; completely off over waves & bumps!
            flat_gate = (1.0 - (body_relief - 0.015) / 0.025).clamp(0.0, 1.0)  # (...,)
            straight_gate = torch.exp(-((vy_cmd / 0.25) ** 2) - (wz_cmd**2))  # (...,)
            gate = flat_gate * straight_gate  # (...,)

            clearance = wheel_p_w[..., 2] - wheel_rz - wheel_hg  # (..., 4)
            lift_excess = ((clearance - 0.010).clamp_min(0.0) / 0.05) ** 2
            r_wheel_lift = c.w_wheel_lift * gate * lift_excess.sum(-1)

            tilt_relax = ((torch.sqrt(g_xy_sq + 1e-12) - 0.08) / 0.22).clamp(0.0, 1.0)
            r_rolling_motion = c.w_rolling_leg_motion * gate * (qd_leg**2).mean(-1) * (1.0 - 0.8 * tilt_relax)
            wheel_lift_mean = clearance.clamp_min(0.0).mean(-1).detach()
        else:
            r_leg_pos = c.w_leg_pos * (flex_dev**2).sum(-1)
            r_leg_sym = torch.zeros_like(v_fwd)
            leg_sym_rms = torch.zeros_like(v_fwd)
            r_wheel_lift = torch.zeros_like(v_fwd)
            r_rolling_motion = torch.zeros_like(v_fwd)
            wheel_lift_mean = torch.zeros_like(v_fwd)

        # Soft joint position limits (0.9x URDF limits, from go2w-supermimic)
        if self.q_soft_lo_t is not None and self.q_soft_hi_t is not None and c.w_dof_limits != 0.0:
            lim_viol = (self.q_soft_lo_t - q).clamp_min(0.0) + (q - self.q_soft_hi_t).clamp_min(0.0)
            r_dof_limits = c.w_dof_limits * lim_viol.sum(-1)
        else:
            r_dof_limits = torch.zeros_like(v_fwd)

        # Standstill braking penalty at zero command (from go2w-supermimic)
        if c.w_standstill != 0.0:
            standing = ((vx_cmd**2 + vy_cmd**2 + wz_cmd**2) < 1e-4).to(v_fwd.dtype)
            still_cost = (v_b**2).sum(-1) + (w_b**2).sum(-1) + 0.01 * (qd_wheel**2).sum(-1)
            r_standstill = c.w_standstill * standing * still_cost.clamp(max=10.0)
        else:
            r_standstill = torch.zeros_like(v_fwd)

        r_lvel = c.w_leg_vel * (qd_leg**2).sum(-1)
        r_wvel = c.w_wheel_vel * (qd_wheel**2).sum(-1)
        da1 = a - a_prev
        r_rate = c.w_action_rate * (da1**2).sum(-1)
        if a_prev2 is not None and c.w_action_acc != 0.0:
            da2 = a - 2.0 * a_prev + a_prev2
            r_act_acc = c.w_action_acc * (da2**2).sum(-1)
        else:
            da2 = torch.zeros_like(a)
            r_act_acc = torch.zeros_like(v_fwd)

        # Per-joint analytic torque surrogate aligned with official URDF actuators
        q_leg_tgt = self.default_q_leg + self.leg_scales_t * a_leg
        v_wheel_tgt = torch.clamp(ACTION_SCALE_WHEEL * a_wheel, -WHEEL_VEL_LIMIT, WHEEL_VEL_LIMIT)
        tau_leg_raw = self.leg_kp_t * (q_leg_tgt - q) - self.leg_kd_t * qd_leg
        tau_leg = torch.maximum(torch.minimum(tau_leg_raw, self.leg_effort_t), -self.leg_effort_t)
        tau_wheel = torch.clamp(KD_WHEEL * (v_wheel_tgt - qd_wheel), -EFFORT_LIMIT_WHEEL, EFFORT_LIMIT_WHEEL)
        r_torque = c.w_joint_torque * (tau_leg**2).sum(-1)
        r_wpower = c.w_wheel_power * torch.clamp(tau_wheel * qd_wheel, min=0.0).sum(-1)

        term = self.termination(S1).to(v_fwd.dtype)
        r_term = c.w_termination * term

        r = (
            r_track_lin + r_track_lin_sq + r_track_ang + r_track_ang_sq
            + r_height + r_height_sq + r_orient + r_orient_sq
            + r_smooth_acc + r_acc_z + r_acc_xy + r_ang_acc_xy + r_jerk
            + r_vz + r_wxy + r_leg_pos + r_leg_sym + r_hip_pos + r_hip_vel
            + r_wheel_lift + r_rolling_motion + r_dof_limits + r_standstill
            + r_lvel + r_wvel + r_rate + r_act_acc + r_torque + r_wpower + r_term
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
            "hip_pos": r_hip_pos * self.dt,
            "wheel_lift_pen": r_wheel_lift * self.dt,
            "act_acc_pen": r_act_acc * self.dt,
            "e_vx": e_vx.detach().abs(),
            "e_wz": e_wz.detach().abs(),
            "e_h": e_h.detach().abs(),
            "a_back_norm": a_back_h.detach().norm(dim=-1),
            "a_back_z_abs": a_back_h[..., 2].detach().abs(),
            "a_back_err_norm": torch.stack((a_err_x, a_err_y, a_z), -1).detach().norm(dim=-1),
            "jerk_norm": jerk_h.detach().norm(dim=-1),
            "da1_norm": da1.detach().norm(dim=-1),
            "da2_norm": da2.detach().norm(dim=-1),
            "leg_dev_rms": torch.sqrt((leg_dev**2).mean(-1)).detach(),
            "leg_sym_rms": leg_sym_rms,
            "hip_dev_rms": torch.sqrt((hip_dev**2).mean(-1)).detach(),
            "hip_dev_max": hip_dev.abs().amax(dim=-1).detach(),
            "wheel_lift_m": wheel_lift_mean,
            "terminated": term.detach(),
        }

    def termination(self, S) -> torch.Tensor:
        p, R, v, _, q, qd = S
        z_rel = p[..., 2] - self.terrain.height(p[..., :2]) if self.terrain is not None else p[..., 2]
        too_low = z_rel < self.cfg.term_height
        tilted = R[..., 2, 2] < self.cfg.term_tilt_cos
        fast = v.norm(dim=-1) > self.cfg.term_speed
        bad = ~torch.isfinite(q).all(-1) | ~torch.isfinite(qd).all(-1) | ~torch.isfinite(p).all(-1)
        return too_low | tilted | fast | bad

    def soft_termination(self, S, tz: float = 0.015, tt: float = 0.025) -> torch.Tensor:
        p, R = S[0], S[1]
        z_rel = p[..., 2] - self.terrain.height(p[..., :2]) if self.terrain is not None else p[..., 2]
        low = torch.sigmoid((self.cfg.term_height - z_rel) / tz)
        tilt = torch.sigmoid((self.cfg.term_tilt_cos - R[..., 2, 2]) / tt)
        return 1.0 - (1.0 - low) * (1.0 - tilt)

    def critic_features(
        self,
        S,
        f: torch.Tensor,
        xi_n: torch.Tensor,
        a_back_h: torch.Tensor,
        h_ground: torch.Tensor | None = None,
        h_smooth: torch.Tensor | None = None,
    ) -> torch.Tensor:
        p, R, v, w, _, _ = S
        if h_ground is None and self.terrain is not None:
            h_ground = self.terrain.height(p[..., :2])
        if h_smooth is None and self.terrain is not None:
            h_smooth = self.terrain.smooth_height(p[..., :2])
        cmd = self.cmd.cmd_at(f)
        Rt = R.transpose(-1, -2)
        v_b = (Rt @ v.unsqueeze(-1)).squeeze(-1)
        w_b = (Rt @ w.unsqueeze(-1)).squeeze(-1)
        h_ref = (h_smooth + cmd[..., 3]) if h_smooth is not None else cmd[..., 3]
        err = torch.stack(
            (v_b[..., 0] - cmd[..., 0], v_b[..., 1] - cmd[..., 1], w_b[..., 2] - cmd[..., 2], p[..., 2] - h_ref),
            dim=-1,
        )
        return torch.cat((invariant_features(S, h_ground=h_ground), err, a_back_h.clamp(-10.0, 10.0), xi_n), dim=-1)
