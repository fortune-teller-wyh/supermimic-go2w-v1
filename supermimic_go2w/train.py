# SPDX-License-Identifier: MIT
"""SuperMimic training loop for Unitree Go2-W smooth back-center acceleration & active suspension (V2.1).

Combines:
  - Differentiable wheeled-legged WorldModel + BPTT (Isaac Lab 2.3 + official Go2-W URDF actuators)
  - Analytic back-center acceleration + jerk reward with smooth reference acceleration
  - V2.1 anti-splay hip constraint, terrain-adaptive leg posture, standstill braking, soft joint limits,
    and differentiable terrain-gated wheel-lift suppression (inspired by go2w-supermimic)
  - OU correlated exploration, prioritized high-accel/fall window archive, actor LR ramp,
    and collapse-guard rollback
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="SuperMimic training for Unitree Go2-W (V2.2 Smooth & Sim2Real)")
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--iterations", type=int, default=7000)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.5, help="Updates per vectorized sim step (0.5 -> 2 sim steps/iter)")
parser.add_argument("--horizon", type=int, default=16, help="Imagined BPTT rollout horizon H")
parser.add_argument("--goal_frames", type=int, default=10, help="Lookahead command frames K (10 = 0.2s)")
parser.add_argument("--hist", type=int, default=8, help="Policy observation history length")
parser.add_argument("--wm_hidden", type=int, nargs="+", default=[1024, 1024, 1024])
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=3)
parser.add_argument("--wm_batch", type=int, default=1024)
parser.add_argument("--wm_prio_frac", type=float, default=0.20, help="Prioritized high-accel/fall fraction in WM batch")
parser.add_argument("--wm_archive_frac", type=float, default=0.15, help="Rare-event archive fraction in WM batch")
parser.add_argument("--archive_size", type=int, default=50_000)
parser.add_argument("--pi_batch", type=int, default=2048)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--lr_decay_iters", type=int, default=7000)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.10)
parser.add_argument("--explore_frac", type=float, default=0.25, help="Fraction of envs with OU correlated exploration")
parser.add_argument("--explore_noise", type=float, default=0.30)
parser.add_argument("--explore_theta", type=float, default=2.0)
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--warmup_steps", type=int, default=64)
parser.add_argument("--wm_only_iters", type=int, default=300)
parser.add_argument("--actor_ramp_iters", type=int, default=250)
parser.add_argument("--collapse_term_frac", type=float, default=0.35)
parser.add_argument("--ckpt_every", type=int, default=500)
parser.add_argument("--last_every", type=int, default=200)
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--max_episode_steps", type=int, default=500)
parser.add_argument("--env_spacing", type=float, default=1.5)
parser.add_argument("--friction", type=float, default=1.0)
parser.add_argument("--com_random", type=float, nargs=3, default=(0.035, 0.035, 0.03))
parser.add_argument("--dr", type=int, default=1, choices=[0, 1], help="1=enable V2.2 Sim2Real domain randomization")
parser.add_argument("--friction_range", type=float, nargs=2, default=(0.45, 1.15))
parser.add_argument("--mass_range", type=float, nargs=2, default=(-0.5, 2.5))
parser.add_argument("--com_z_range", type=float, nargs=2, default=(-0.015, 0.035))
parser.add_argument("--delay_substeps_max", type=int, default=3, help="Max control delay in 5ms physics substeps (3 = 15ms)")
parser.add_argument("--kp_range", type=float, nargs=2, default=(0.88, 1.12))
parser.add_argument("--kd_range", type=float, nargs=2, default=(0.85, 1.15))
parser.add_argument("--push_prob", type=float, default=0.004)
parser.add_argument("--push_vel", type=float, default=0.35)
parser.add_argument("--q_bias_max", type=float, default=0.025)
parser.add_argument("--g_bias_max", type=float, default=0.020)
parser.add_argument("--w_bias_max", type=float, default=0.04)
parser.add_argument("--const_goal_frac", type=float, default=0.25, help="Fraction of rollouts with constant ZOH joystick goal")
parser.add_argument("--z_stand", type=float, default=0.40, help="Target nominal standing height [m]")
parser.add_argument("--z_reset", type=float, default=0.42, help="Spawn/reset root height [m] (wheels touch ground)")
parser.add_argument("--settle_steps", type=int, default=0, help="Optional passive settle diagnostic steps (0=use z_stand)")
parser.add_argument("--lin_vel_x", type=float, nargs=2, default=(-1.5, 1.5))
parser.add_argument("--ang_vel_z", type=float, nargs=2, default=(-1.5, 1.5))
parser.add_argument("--num_clips", type=int, default=128)
parser.add_argument("--clip_frames", type=int, default=1500)
parser.add_argument("--log_dir", type=str, default=os.path.join(REPO, "logs", "stage2_v22_blind"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--init_from", type=str, default=None, help="Warm-start from an earlier stage checkpoint (zero-pads new terrain/scan inputs)")
parser.add_argument("--terrain", type=str, default="mixed_v22", choices=["flat", "mixed", "mixed_v22", "eval_stage2"])
parser.add_argument("--terrain_scale", type=float, default=1.0, help="Vertical amplitude multiplier for terrain heightfield")
parser.add_argument("--terrain_sigma_smooth", type=float, default=0.80, help="Gaussian low-pass sigma [m] for active-suspension height target")
parser.add_argument("--policy_scan", type=int, default=0, choices=[0, 1], help="0=blind proprioceptive policy, 1=height-scan policy")
parser.add_argument("--hip_action_scale", type=float, default=0.10, help="Hip abduction action scale [rad] (Plan A anti-splay)")
parser.add_argument("--kp_hip", type=float, default=40.0)
parser.add_argument("--kd_hip", type=float, default=1.2)
parser.add_argument("--use_armature", type=int, default=1, choices=[0, 1], help="1=enable V2.2 light joint friction + spec armature (0.0)")
parser.add_argument("--use_prev_action", type=int, default=1, choices=[0, 1], help="1=pass a_{t-1} to WorldModel for exact sub-step latency modeling")
parser.add_argument("--w_track_ang", type=float, default=2.5)
parser.add_argument("--w_track_ang_sq", type=float, default=-1.60)
parser.add_argument("--w_leg_pos", type=float, default=-0.35)
parser.add_argument("--w_leg_sym", type=float, default=-0.60)
parser.add_argument("--w_hip_pos", type=float, default=-8.00)
parser.add_argument("--w_hip_vel", type=float, default=-0.06)
parser.add_argument("--w_back_acc_z", type=float, default=-1.20)
parser.add_argument("--w_smooth_acc_exp", type=float, default=2.0)
parser.add_argument("--sigma_smooth_acc", type=float, default=1.2)
parser.add_argument("--w_back_jerk", type=float, default=-2.0e-4)
parser.add_argument("--w_orient_sq", type=float, default=-3.5)
parser.add_argument("--w_action_rate", type=float, default=-0.06)
parser.add_argument("--w_action_acc", type=float, default=-0.025)
parser.add_argument("--w_joint_torque", type=float, default=-5.0e-5)
parser.add_argument("--w_dof_limits", type=float, default=-1.50)
parser.add_argument("--w_standstill", type=float, default=-1.50)
parser.add_argument("--w_wheel_lift", type=float, default=-0.25)
parser.add_argument("--w_rolling_leg_motion", type=float, default=-0.005)
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"])
parser.add_argument("--compile", type=int, default=0, help="torch.compile hot functions (0=eager, 1=compile)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import supermimic_go2w.networks as networks  # noqa: E402
from supermimic_go2w import exit_fast  # noqa: E402
from supermimic_go2w.buffer import ARCHIVE_KEYS, RareWindowArchive, ReplayBuffer  # noqa: E402
from supermimic_go2w.command import CMD_DIM, CommandLib  # noqa: E402
from supermimic_go2w.env import Go2WSim, make_sim_cfg, make_world, measure_stand_height  # noqa: E402
from supermimic_go2w.mdp import MDP, RewardCfg, normalize_xi  # noqa: E402
from supermimic_go2w.networks import Critic, Policy, WorldModel, load_warmstart  # noqa: E402
from supermimic_go2w.spec import CONTROL_DT, build_spec  # noqa: E402
from supermimic_go2w.terrain import build_terrain  # noqa: E402


def _t(v):
    return v.torch if hasattr(v, "torch") else v


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
    dev = args.device

    os.makedirs(args.log_dir, exist_ok=True)
    with open(os.path.join(args.log_dir, "args.json"), "w") as f_args:
        json.dump(vars(args), f_args, indent=2, default=str)

    # 1. Terrain + Simulation + RobotSpec
    terrain = build_terrain(
        args.terrain,
        device=dev,
        scale=args.terrain_scale,
        seed=args.seed,
        sigma_smooth=args.terrain_sigma_smooth,
    )
    terrain_dim = terrain.terrain_dim if terrain is not None else 0
    scan_dim = terrain_dim if (args.policy_scan and terrain is not None) else 0
    if terrain is not None:
        print(f"[train] {terrain.describe()} | policy_scan={args.policy_scan} (scan_dim={scan_dim})", flush=True)

    dr_on = bool(args.dr)
    use_armature = bool(args.use_armature)
    use_prev_action = bool(args.use_prev_action)
    ground_mu = max(float(args.friction), float(args.friction_range[1]) + 0.05) if dr_on else float(args.friction)
    combine_mode = "min" if dr_on else "max"

    sim_cfg = make_sim_cfg(dev, friction=ground_mu, combine_mode=combine_mode)
    sim, scene, robot = make_world(
        sim_cfg,
        args.num_envs,
        env_spacing=args.env_spacing,
        friction=ground_mu,
        terrain=terrain,
        friction_combine=combine_mode,
        kp_hip=args.kp_hip,
        kd_hip=args.kd_hip,
        use_armature=use_armature,
    )
    lim = _t(robot.data.joint_pos_limits)
    qd_lim = _t(robot.data.joint_vel_limits)
    spec = build_spec(
        robot.joint_names,
        q_lo=lim[0, :, 0].clone(),
        q_hi=lim[0, :, 1].clone(),
        hip_action_scale=args.hip_action_scale,
        kp_hip=args.kp_hip,
        kd_hip=args.kd_hip,
    )
    print(f"[train] {spec.describe()}", flush=True)

    default_q = _t(robot.data.default_joint_pos)[0].clone()
    z_stand = float(args.z_stand)
    z_reset = float(args.z_reset)
    if args.settle_steps > 0:
        measure_stand_height(sim, scene, robot, spec, z_init=z_reset, steps=args.settle_steps)

    h_range = (max(0.32, z_stand - 0.02), z_stand + 0.02)
    term_height = max(0.18, z_stand - 0.22)
    print(
        f"[train] z_reset={z_reset:.3f} m | z_stand={z_stand:.3f} m | height_cmd={h_range} | term_height={term_height:.3f} m",
        flush=True,
    )

    # 2. CommandLib + Analytic MDP + Go2WSim
    cmd = CommandLib.random(
        dev,
        num_clips=args.num_clips,
        clip_frames=args.clip_frames,
        lin_vel_x=tuple(args.lin_vel_x),
        ang_vel_z=tuple(args.ang_vel_z),
        height=h_range,
        seed=args.seed,
    )
    reward_cfg = RewardCfg(
        term_height=term_height,
        w_track_ang=args.w_track_ang,
        w_track_ang_sq=args.w_track_ang_sq,
        w_leg_pos=args.w_leg_pos,
        w_leg_sym=args.w_leg_sym,
        w_hip_pos=args.w_hip_pos,
        w_hip_vel=args.w_hip_vel,
        w_back_acc_z=args.w_back_acc_z,
        w_smooth_acc_exp=args.w_smooth_acc_exp,
        sigma_smooth_acc=args.sigma_smooth_acc,
        w_back_jerk=args.w_back_jerk,
        w_orient_sq=args.w_orient_sq,
        w_action_rate=args.w_action_rate,
        w_action_acc=args.w_action_acc,
        w_joint_torque=args.w_joint_torque,
        w_dof_limits=args.w_dof_limits,
        w_standstill=args.w_standstill,
        w_wheel_lift=args.w_wheel_lift,
        w_rolling_leg_motion=args.w_rolling_leg_motion,
    )
    mdp = MDP(spec, cmd, default_q=default_q, cfg=reward_cfg, qd_limit=qd_lim[0] * 1.5, terrain=terrain)
    env = Go2WSim(
        sim,
        scene,
        robot,
        spec,
        cmd,
        mdp,
        gamma=args.gamma,
        max_episode_steps=args.max_episode_steps,
        z_stand=z_reset,
        friction=args.friction,
        com_random=tuple(args.com_random),
        com_z_range=tuple(args.com_z_range) if dr_on else None,
        friction_range=tuple(args.friction_range) if dr_on else None,
        mass_range=tuple(args.mass_range) if dr_on else (0.0, 0.0),
        delay_substeps_max=args.delay_substeps_max if dr_on else 0,
        kp_range=tuple(args.kp_range) if dr_on else (1.0, 1.0),
        kd_range=tuple(args.kd_range) if dr_on else (1.0, 1.0),
        push_prob=args.push_prob if dr_on else 0.0,
        push_vel=args.push_vel,
        q_bias_max=args.q_bias_max if dr_on else 0.0,
        g_bias_max=args.g_bias_max if dr_on else 0.0,
        w_bias_max=args.w_bias_max if dr_on else 0.0,
        terrain=terrain,
    )

    # 3. Networks & Optimizers
    K, Hh, HZ = args.goal_frames, args.hist, args.horizon
    GOAL_DIM = CMD_DIM * K
    CRITIC_IN = mdp.inv_dim + mdp.critic_extra + GOAL_DIM + terrain_dim

    wm = WorldModel(
        mdp.inv_dim,
        spec.na,
        mdp.xi_dim,
        mdp.wm_out_dim,
        hidden=args.wm_hidden,
        terrain_dim=terrain_dim,
        use_prev_action=use_prev_action,
    ).to(dev)
    pi = Policy(mdp.obs_dim, spec.na, GOAL_DIM, hist=Hh, scan_dim=scan_dim).to(dev)
    critic = Critic(CRITIC_IN).to(dev)

    opt_wm = torch.optim.Adam(wm.parameters(), lr=args.lr)
    opt_pi = torch.optim.Adam(pi.parameters(), lr=args.lr, betas=(0.9, 0.95))
    opt_v = torch.optim.Adam(critic.parameters(), lr=args.lr)

    start_it, wall_offset, sim_steps = 0, 0.0, 0
    lr_scale = 1.0
    ramp_start = args.wm_only_iters
    collapse_strikes = 0
    last_healthy_ckpt: str | None = None

    if args.resume and args.init_from:
        raise SystemExit("[train] Provide at most one of --resume or --init_from")

    if args.resume:
        if not os.path.exists(args.resume):
            raise SystemExit(f"[train] --resume file not found: {args.resume}")
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        wm.load_state_dict(ck["wm"])
        pi.load_state_dict(ck["pi"])
        critic.load_state_dict(ck["critic"])
        if "opt_wm" in ck:
            opt_wm.load_state_dict(ck["opt_wm"])
            opt_pi.load_state_dict(ck["opt_pi"])
            opt_v.load_state_dict(ck["opt_v"])
        start_it = int(ck.get("iteration", 0))
        wall_offset = float(ck.get("wall_time", 0.0))
        sim_steps = int(ck.get("sim_steps", 0))
        last_healthy_ckpt = args.resume
        print(f"[train] resumed from {args.resume} @ it {start_it}", flush=True)
    elif args.init_from:
        if not os.path.exists(args.init_from):
            raise SystemExit(f"[train] --init_from file not found: {args.init_from}")
        ck = torch.load(args.init_from, map_location=dev, weights_only=False)
        exp_info = load_warmstart(ck, wm, pi, critic)
        print(f"[train] warm-started from {args.init_from} (expanded inputs: {exp_info})", flush=True)

    err_floor = torch.cat(
        (
            torch.full((3,), 3e-3),
            torch.full((3,), 5e-3),
            torch.full((3,), 2e-2),
            torch.full((3,), 5e-2),
            torch.full((spec.nq,), 3e-3),
            torch.full((spec.nd,), 5e-2),
        )
    ).to(dev)

    # 4. Hot rollout / loss functions
    def _critic_input(S, f, xi_n, a_back_h, g):
        parts = [mdp.critic_features(S, f, xi_n, a_back_h), g]
        if terrain is not None:
            parts.append(terrain.relief(S[0], S[1]))
        return torch.cat(parts, dim=-1)

    def _wm_rollout(s, a, a_prev, xi):
        k = a.shape[1]
        S = mdp.unflatten_state(s[:, 0])
        preds = []
        for j in range(k):
            rel = terrain.relief(S[0], S[1]) if terrain is not None else None
            hg = terrain.height(S[0][..., :2]) if terrain is not None else None
            S = wm.step(S, a[:, j], normalize_xi(xi[:, j]), relief=rel, h_ground=hg, a_prev=a_prev[:, j])
            preds.append(S)
        return tuple(torch.stack([P[i] for P in preds], dim=1) for i in range(6))

    def _wm_err(S_hat, s1, mask):
        std = torch.maximum(wm.out_norm.std(), err_floor)
        e = (wm.state_error(S_hat, mdp.unflatten_state(s1)) / std) ** 2
        e = e.mean(-1)
        denom = mask.sum().clamp(min=1.0)
        return (e * mask).sum() / denom, (e[:, -1] * mask[:, -1]).sum() / mask[:, -1].sum().clamp(min=1.0)

    def _imag_step(S, o_hist, f, xi_n, g, a_prev, const_mask, q_b, g_b, w_b):
        rel = terrain.relief(S[0], S[1]) if terrain is not None else None
        hg = terrain.height(S[0][..., :2]) if terrain is not None else None
        scan = mdp.add_scan_noise(rel) if (scan_dim > 0 and rel is not None) else None
        a = torch.clamp(pi(o_hist, g, scan=scan), -spec.action_clip, spec.action_clip)
        S1 = mdp.sanitize(wm.step(S, a, xi_n, relief=rel, h_ground=hg, a_prev=a_prev))
        o1 = mdp.add_noise(mdp.add_obs_bias(mdp.obs(S1, a), q_b, g_b, w_b))
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), dim=1)
        f1 = f + 1
        g_fut = cmd.goal(f1, K)
        if const_mask is not None:
            g1 = torch.where(const_mask[:, None], cmd.cmd_at(f1).repeat(1, K), g_fut)
        else:
            g1 = g_fut
        return S1, a, o_hist, f1, g1

    if args.compile:
        _wm_rollout = torch.compile(_wm_rollout)
        _wm_err = torch.compile(_wm_err)
        _imag_step = torch.compile(_imag_step)

    def lr_at(it: int) -> float:
        if it >= args.lr_decay_iters:
            return args.lr * 0.05
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * it / max(args.lr_decay_iters, 1))))

    def set_requires_grad(m: nn.Module, flag: bool) -> None:
        for p in m.parameters():
            p.requires_grad_(flag)

    # 5. Buffers & OU exploration
    buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, mdp.state_dim, spec.na, mdp.xi_dim)
    archive = RareWindowArchive(args.archive_size, args.wm_window, mdp.state_dim, spec.na, mdp.xi_dim, dev)
    explore_mask = torch.arange(args.num_envs, device=dev) < int(args.explore_frac * args.num_envs)
    const_goal_env = (torch.rand(args.num_envs, device=dev) < args.const_goal_frac) if args.const_goal_frac > 0.0 else None
    ou_noise = torch.zeros(args.num_envs, spec.na, device=dev)
    ou_drive = torch.zeros(args.num_envs, 2, device=dev)  # structured (common_vel, diff_yaw) wheel excitation
    wheel_names = [spec.joint_names[i] for i in spec.wheel_idx]
    wheel_side = torch.tensor([1.0 if ("FL_" in n or "RL_" in n) else -1.0 for n in wheel_names], device=dev)
    # Damp hip exploration noise so random exploration does not violently splay hips sideways
    act_noise_mult = torch.ones(spec.na, device=dev)
    if spec.hip_local_idx:
        act_noise_mult[torch.tensor(spec.hip_local_idx, dtype=torch.long, device=dev)] = 0.35
    obs_hist = torch.zeros(args.num_envs, Hh, mdp.obs_dim, device=dev)

    def sample_wm_batch() -> dict[str, torch.Tensor]:
        B = args.wm_batch
        k = min(args.wm_window, buffer.size - 1)
        if k < args.wm_window or args.wm_prio_frac <= 0:
            w = buffer.sample_windows(B, k)
            return {key: w[key] for key in ARCHIVE_KEYS}

        n_prio = int(B * args.wm_prio_frac)
        n_arch = int(B * args.wm_archive_frac) if archive.size >= 64 else 0
        n_uni = B - n_prio - n_arch

        parts = []
        if n_uni > 0:
            u = buffer.sample_windows(n_uni, k)
            parts.append({key: u[key] for key in ARCHIVE_KEYS})

        cand = buffer.sample_windows(max(4 * n_prio, 64), k)
        # Rarity score: high vertical/total back accel or episode termination
        a_b = cand["a_back"]  # (C, k, 3)
        score = a_b[..., 2].abs().amax(dim=1) + 0.3 * a_b.norm(dim=-1).amax(dim=1) + 8.0 * cand["term"].any(dim=1).float()
        rare_mask = (a_b[..., 2].abs().amax(dim=1) > 3.0) | cand["term"].any(dim=1)
        keep = rare_mask & (torch.rand_like(score) < 0.05)
        if keep.any():
            archive.add({key: cand[key][keep] for key in ARCHIVE_KEYS})
        top = (score + 1e-3 * torch.rand_like(score)).topk(n_prio).indices
        parts.append({key: cand[key][top] for key in ARCHIVE_KEYS})

        if n_arch > 0:
            parts.append(archive.sample(n_arch))
        return {key: torch.cat([p[key] for p in parts], dim=0) for key in ARCHIVE_KEYS}

    def wm_update():
        if buffer.size < 3:
            z = torch.zeros((), device=dev)
            return z, z
        w = sample_wm_batch()
        S_hat = _wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
        loss, e_last = _wm_err(S_hat, w["s1"], w["mask"])
        opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        if torch.isfinite(gn):
            opt_wm.step()
        return loss.detach(), e_last.detach()

    def sample_valid_starts(B: int):
        starts, hists, n = [], [], 0
        for _ in range(8):
            s, h = buffer.sample_starts(2 * B, Hh)
            f = s["f"]
            ok = f + HZ <= cmd.clip_end[cmd.clip_id[f]]
            idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
            if len(idx) == 0:
                continue
            starts.append({k: v[idx] for k, v in s.items()})
            hists.append({k: v[idx] for k, v in h.items()})
            n += len(idx)
            if n >= B:
                break
        return (
            {k: torch.cat([d[k] for d in starts], dim=0) for k in starts[0]},
            {k: torch.cat([d[k] for d in hists], dim=0) for k in hists[0]},
        )

    def policy_update():
        if buffer.size < 2:
            z = torch.zeros((), device=dev)
            return z, z, z, z, z
        s, h = sample_valid_starts(args.pi_batch)
        S0 = mdp.unflatten_state(s["s"])
        xi_n = normalize_xi(s["xi"])
        f = s["f"]
        a_prev = s["a_prev"]
        a_prev2_0 = s["a_prev2"]
        a_back_0 = s["a_back"]
        B = s["s"].shape[0]

        q_b = torch.empty(B, spec.nq, device=dev).uniform_(-args.q_bias_max, args.q_bias_max) if (dr_on and args.q_bias_max > 0.0) else None
        if dr_on and args.g_bias_max > 0.0:
            g_b = torch.zeros(B, 3, device=dev)
            g_b[:, :2].uniform_(-args.g_bias_max, args.g_bias_max)
        else:
            g_b = None
        w_b = torch.empty(B, 3, device=dev).uniform_(-args.w_bias_max, args.w_bias_max) if (dr_on and args.w_bias_max > 0.0) else None
        const_mask = (torch.rand(B, device=dev) < args.const_goal_frac) if args.const_goal_frac > 0.0 else None

        with torch.no_grad():
            o_hist = mdp.obs(mdp.unflatten_state(h["s"]), h["a_prev"])
            o_hist = mdp.add_obs_bias(o_hist, q_b, g_b, w_b)
        o_hist = mdp.add_noise(o_hist)

        set_requires_grad(wm, False)
        set_requires_grad(critic, False)

        g0_fut = cmd.goal(f, K)
        g0 = torch.where(const_mask[:, None], cmd.cmd_at(f).repeat(1, K), g0_fut) if const_mask is not None else g0_fut
        g, S = g0, S0
        S_prevs, S_nexts, As, Aps, Fs, Gs = [], [], [], [], [], []
        for _ in range(HZ):
            S_prevs.append(S)
            Aps.append(a_prev)
            S, a_prev, o_hist, f, g = _imag_step(S, o_hist, f, xi_n, g, a_prev, const_mask, q_b, g_b, w_b)
            S_nexts.append(S)
            As.append(a_prev)
            Fs.append(f)
            Gs.append(g)

        S_prev_seq = tuple(torch.stack([St[i] for St in S_prevs], dim=0) for i in range(6))
        S_next_seq = tuple(torch.stack([St[i] for St in S_nexts], dim=0) for i in range(6))
        # Compute analytic back-center accel across horizon so jerk is differentiable across consecutive steps
        a_back_seq, _, _ = mdp.back_accel(S_prev_seq, S_next_seq)  # (HZ, B, 3)
        a_back_prev_seq = torch.cat((a_back_0.unsqueeze(0), a_back_seq[:-1]), dim=0)
        Ap2s = [a_prev2_0] + Aps[:-1]

        flat = lambda x: x.flatten(0, 1)  # noqa: E731
        S_prev_flat = tuple(flat(t) for t in S_prev_seq)
        S_next_flat = tuple(flat(t) for t in S_next_seq)
        f_flat = flat(torch.stack(Fs, dim=0))
        a_flat = flat(torch.stack(As, dim=0))
        ap_flat = flat(torch.stack(Aps, dim=0))
        ap2_flat = flat(torch.stack(Ap2s, dim=0))
        abp_flat = flat(a_back_prev_seq)

        r_flat, _ = mdp.reward(
            S_prev_flat, S_next_flat, f_flat, a_flat, ap_flat, a_back_prev=abp_flat, a_prev2=ap2_flat, terms=False
        )
        d_flat = mdp.soft_termination(S_next_flat)
        r = r_flat.view(HZ, B)
        d = d_flat.view(HZ, B)

        alive = torch.cumprod(1.0 - d, dim=0)
        c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), dim=0)
        disc = args.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
        J = (disc * c_t * r).sum(dim=0)
        c_end = alive[-1]
        r_sum = (c_t * r).detach().sum(dim=0)
        rews, dones = r.detach(), d.detach()

        v_boot = critic(_critic_input(S, f, xi_n, a_back_seq[-1], g))
        J = J + (args.gamma**HZ) * c_end * v_boot

        loss = -J.mean()
        opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
        nn.utils.clip_grad_value_(pi.parameters(), 0.1)
        if torch.isfinite(gn) and torch.isfinite(loss):
            opt_pi.step()

        set_requires_grad(wm, True)
        set_requires_grad(critic, True)

        # Critic TD(lambda) update on detached imagined states
        with torch.no_grad():
            S_c = tuple(
                torch.cat((S0[i].unsqueeze(0), S_next_seq[i].detach()), dim=0).flatten(0, 1)
                for i in range(6)
            )
            f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs, dim=0)), dim=0).flatten()
            g_c = torch.cat((g0.unsqueeze(0), torch.stack(Gs, dim=0)), dim=0).flatten(0, 1)
            ab_c = torch.cat((a_back_0.unsqueeze(0), a_back_seq.detach()), dim=0).flatten(0, 1)
            xi_c = xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1)
            X = _critic_input(S_c, f_c, xi_c, ab_c, g_c).view(HZ + 1, B, -1)

        critic.norm.update(X)
        with torch.no_grad():
            V = critic(X)
            R_ret = V[-1]
            targets = []
            for t in range(HZ - 1, -1, -1):
                R_ret = rews[t] + args.gamma * (1.0 - dones[t]) * ((1.0 - args.lam) * V[t + 1] + args.lam * R_ret)
                targets.append(R_ret)
            targets = torch.stack(targets[::-1], dim=0)

        Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
        n_tot = Xf.shape[0]
        mb = max(n_tot // args.critic_minibatches, 1)
        v_loss = torch.zeros((), device=dev)
        for _ in range(args.critic_epochs):
            perm = torch.randperm(n_tot, device=dev)
            for i in range(args.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                if len(idx) == 0:
                    continue
                v_loss = ((critic(Xf[idx]) - Yf[idx]) ** 2).mean()
                opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                gn_v = nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                if torch.isfinite(gn_v):
                    opt_v.step()

        return loss.detach(), v_loss.detach(), (r_sum / HZ / mdp.max_step_reward).mean(), gn.detach(), c_end.mean().detach()

    # 6. Collect
    stats = {
        k: []
        for k in ("r", "ep_len", "ep_ret", "term", "done", "ab_rms", "abz_rms", "aberr_rms", "jerk", "e_vx", "e_wz", "hip_deg", "da2")
    }
    agg = {k: [] for k in ("wm", "wm8", "pi", "v", "ir", "gn", "surv")}

    @torch.no_grad()
    def collect(n_steps: int, warmup_explore: bool = False) -> None:
        nonlocal obs_hist, ou_noise, ou_drive, sim_steps
        # Warm-started Stage-2 policy already walks cleanly; use moderate exploration during WM adaptation
        ou_scale = 0.15 if (warmup_explore and args.init_from) else args.explore_noise
        sigma_ou = ou_scale * math.sqrt(2.0 * args.explore_theta)
        drv_scale = 0.4 if (warmup_explore and args.init_from) else (1.6 if warmup_explore else 0.5)
        sigma_drv = drv_scale * math.sqrt(2.0 * 1.2)
        for _ in range(n_steps):
            S = env.state()
            o_raw = mdp.obs(S, env.a_prev)
            if dr_on:
                o_raw = mdp.add_obs_bias(o_raw, env.q_bias, env.g_bias, env.w_bias)
            o = mdp.add_noise(o_raw)
            fresh = env.ep_step == 0
            obs_hist = torch.where(
                fresh[:, None, None],
                o.unsqueeze(1).expand_as(obs_hist),
                torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), dim=1),
            )
            ou_noise = torch.where(fresh[:, None], torch.zeros_like(ou_noise), ou_noise)
            ou_drive = torch.where(fresh[:, None], torch.zeros_like(ou_drive), ou_drive)
            g_fut = cmd.goal(env.f, K)
            g = torch.where(const_goal_env[:, None], cmd.cmd_at(env.f).repeat(1, K), g_fut) if const_goal_env is not None else g_fut
            pi.obs_norm.update(o)
            pi.goal_norm.update(g)

            scan = None
            if scan_dim > 0 and terrain is not None:
                scan = mdp.add_scan_noise(terrain.relief(S[0], S[1]))
                pi.scan_norm.update(scan)

            a_det = pi(obs_hist, g, scan=scan)
            ou_noise = ou_noise * (1.0 - args.explore_theta * CONTROL_DT) + sigma_ou * math.sqrt(CONTROL_DT) * torch.randn_like(a_det)
            ou_drive = ou_drive * (1.0 - 1.2 * CONTROL_DT) + sigma_drv * math.sqrt(CONTROL_DT) * torch.randn_like(ou_drive)
            ou_structured = ou_noise.clone()
            # Combine common-mode rolling + differential yaw + small per-wheel jitter
            ou_structured[:, spec.nl :] = (
                ou_drive[:, 0:1] - 0.5 * ou_drive[:, 1:2] * wheel_side.unsqueeze(0) + 0.3 * ou_noise[:, spec.nl :]
            )
            if warmup_explore:
                use_ou = torch.arange(args.num_envs, device=dev) < (args.num_envs // 2)
                noise = torch.where(use_ou[:, None], ou_structured, args.action_noise * torch.randn_like(a_det))
            else:
                noise = torch.where(explore_mask[:, None], ou_structured, args.action_noise * torch.randn_like(a_det))
            noise = noise * act_noise_mult.unsqueeze(0)
            a = torch.clamp(a_det + noise, -spec.action_clip, spec.action_clip)

            out = env.step(a)
            # Break WM sequence mask across unobservable random velocity pushes without faking episode done stats
            buf_tr = {**out, "done": out["done"] | out["pushed"]}
            buffer.add(buf_tr)
            S0, S1 = mdp.unflatten_state(out["s"]), mdp.unflatten_state(out["s1"])
            rel0 = terrain.relief(S0[0], S0[1]) if terrain is not None else None
            hg0 = terrain.height(S0[0][..., :2]) if terrain is not None else None
            wm.in_norm.update(wm.inputs(S0, out["a"], normalize_xi(out["xi"]), relief=rel0, h_ground=hg0, a_prev=out["a_prev"]))
            wm.out_norm.update(wm.targets(S0, S1))
            sim_steps += args.num_envs

            terms = out["terms"]
            stats["r"].append(float(out["r"].mean() / mdp.max_step_reward))
            stats["ab_rms"].append(float(torch.sqrt((terms["a_back_norm"] ** 2).mean())))
            stats["abz_rms"].append(float(torch.sqrt((terms["a_back_z_abs"] ** 2).mean())))
            stats["aberr_rms"].append(float(torch.sqrt((terms["a_back_err_norm"] ** 2).mean())))
            stats["jerk"].append(float(terms["jerk_norm"].mean()))
            stats["e_vx"].append(float(terms["e_vx"].mean()))
            stats["e_wz"].append(float(terms["e_wz"].mean()))
            stats["hip_deg"].append(math.degrees(float(terms["hip_dev_rms"].mean())))
            stats["da2"].append(float(terms["da2_norm"].mean()))
            if "ep_len" in out:
                stats["ep_len"].append(float(out["ep_len"].mean()))
                stats["ep_ret"].append(float(out["ep_ret_norm"].mean()))
                stats["term"].append(float(out["term"].float().sum()))
                stats["done"].append(float(out["done"].float().sum()))

    def save_ckpt(it_num: int, full: bool = False) -> str:
        ck = {
            "wm": wm.state_dict(),
            "pi": pi.state_dict(),
            "critic": critic.state_dict(),
            "opt_wm": opt_wm.state_dict(),
            "opt_pi": opt_pi.state_dict(),
            "opt_v": opt_v.state_dict(),
            "iteration": it_num,
            "wall_time": time.time() - t_start,
            "sim_steps": sim_steps,
            "z_stand": z_stand,
            "terrain_dim": terrain_dim,
            "scan_dim": scan_dim,
            "xi_dim": mdp.xi_dim,
            "use_prev_action": use_prev_action,
            "use_armature": use_armature,
            "kp_hip": float(args.kp_hip),
            "kd_hip": float(args.kd_hip),
            "default_q": default_q.cpu(),
            "args": vars(args),
            "spec": spec.to_meta(),
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        last_path = os.path.join(args.log_dir, "last.pt")
        torch.save(ck, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)
        if full:
            small = {
                k: ck[k]
                for k in (
                    "pi", "wm", "critic", "iteration", "wall_time", "sim_steps",
                    "z_stand", "terrain_dim", "scan_dim", "xi_dim", "use_prev_action",
                    "use_armature", "kp_hip", "kd_hip", "default_q", "args", "spec", "saved_at",
                )
            }
            cpath = os.path.join(args.log_dir, f"ckpt_{it_num:06d}.pt")
            torch.save(small, cpath + ".tmp")
            os.replace(cpath + ".tmp", cpath)
            return cpath
        return last_path

    t_start = time.time() - wall_offset
    if args.init_from and start_it == 0:
        last_healthy_ckpt = save_ckpt(0, full=False)

    if start_it == 0:
        collect(args.warmup_steps, warmup_explore=True)

    log_path = os.path.join(args.log_dir, "train_log.csv")
    log_f = open(log_path, "a")
    if os.path.getsize(log_path) == 0:
        log_f.write(
            "iteration,wall_min,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gn,imag_surv,"
            "sim_rew,ep_len,term_frac,ab_rms,abz_rms,aberr_rms,jerk,e_vx,e_wz,hip_deg,da2,it_per_s,lr\n"
        )

    t_start = time.time() - wall_offset
    t_log = time.time()
    step_acc = 0.0

    for it in range(start_it, args.iterations):
        lr = lr_at(it) * lr_scale
        ramp = min(1.0, max(0.0, (it - ramp_start) / max(args.actor_ramp_iters, 1)))
        for gp in opt_wm.param_groups:
            gp["lr"] = lr
        for gp in opt_v.param_groups:
            gp["lr"] = lr
        for gp in opt_pi.param_groups:
            gp["lr"] = lr * ramp

        step_acc += 1.0 / args.utd
        n_sim = int(step_acc)
        step_acc -= n_sim
        if n_sim > 0:
            collect(n_sim, warmup_explore=(it < args.wm_only_iters))

        for _ in range(args.wm_batches):
            wl, e8 = wm_update()
        agg["wm"].append(float(wl))
        agg["wm8"].append(float(e8))

        if it >= args.wm_only_iters:
            pl, vl, ir, gn, surv = policy_update()
            agg["pi"].append(float(pl))
            agg["v"].append(float(vl))
            agg["ir"].append(float(ir))
            agg["gn"].append(float(gn))
            agg["surv"].append(float(surv))

        if (it + 1) % args.log_every == 0:
            avg = lambda xs: float(sum(xs) / max(len(xs), 1))  # noqa: E731
            dt_log = max(time.time() - t_log, 1e-6)
            ips = args.log_every / dt_log
            t_log = time.time()
            wall_min = (time.time() - t_start) / 60.0
            term_frac = float(sum(stats["term"]) / max(sum(stats["done"]), 1.0))

            row = [
                it + 1, wall_min, sim_steps, avg(agg["wm"]), avg(agg["wm8"]), avg(agg["pi"]), avg(agg["v"]),
                avg(agg["ir"]), avg(agg["gn"]), avg(agg["surv"]), avg(stats["r"]), avg(stats["ep_len"]),
                term_frac, avg(stats["ab_rms"]), avg(stats["abz_rms"]), avg(stats["aberr_rms"]),
                avg(stats["jerk"]), avg(stats["e_vx"]), avg(stats["e_wz"]), avg(stats["hip_deg"]), avg(stats["da2"]), ips, lr,
            ]
            log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
            log_f.flush()
            print(
                f"it {it + 1:5d}/{args.iterations} ({wall_min:5.1f}m) | "
                f"wm {row[3]:.4f} e8 {row[4]:.4f} | "
                f"imag_r {row[7]:.3f} surv {row[9]:.3f} | "
                f"sim_r {row[10]:.3f} ep {row[11]:.0f} term {term_frac:.2f} | "
                f"a_back {row[13]:.2f} (az {row[14]:.2f} err {row[15]:.2f}) | "
                f"e_vx {row[17]:.3f} e_wz {row[18]:.3f} hip {row[19]:.2f}deg da2 {row[20]:.2f} | {ips:.1f} it/s",
                flush=True,
            )

            # Collapse guard (only active once policy is updating)
            if it >= args.wm_only_iters + args.actor_ramp_iters:
                if term_frac > args.collapse_term_frac:
                    collapse_strikes += 1
                    if collapse_strikes >= 2 and last_healthy_ckpt is not None:
                        ck_rb = torch.load(last_healthy_ckpt, map_location=dev, weights_only=False)
                        pi.load_state_dict(ck_rb["pi"])
                        critic.load_state_dict(ck_rb["critic"])
                        lr_scale = max(lr_scale * 0.5, 0.1)
                        ramp_start = it + 1
                        collapse_strikes = 0
                        opt_pi = torch.optim.Adam(pi.parameters(), lr=args.lr * lr_scale, betas=(0.9, 0.95))
                        opt_v = torch.optim.Adam(critic.parameters(), lr=args.lr * lr_scale)
                        print(
                            f"[collapse_guard] term_frac={term_frac:.2f} -> rolled back actor/critic to "
                            f"{last_healthy_ckpt} (kept updated WM), lr_scale={lr_scale:.3f}",
                            flush=True,
                        )
                else:
                    collapse_strikes = 0

            stats = {k: [] for k in stats}
            agg = {k: [] for k in agg}

        is_full = (it + 1) % args.ckpt_every == 0 or (it + 1) == args.iterations
        if is_full or (it + 1) % args.last_every == 0:
            path = save_ckpt(it + 1, full=is_full)
            if collapse_strikes == 0 and it >= args.wm_only_iters:
                last_healthy_ckpt = path
            if is_full:
                print(f"[train] saved checkpoint: {path}", flush=True)

    log_f.close()


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        code = 1
    th = threading.Thread(target=simulation_app.close, daemon=True)
    th.start()
    th.join(20.0)
    exit_fast(code)
