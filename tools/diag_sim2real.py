# SPDX-License-Identifier: MIT
"""Zero-retrain Sim2Real stress-test, spectral (PSD) & WorldModel diagnostic for SuperMimic-Go2W.

Evaluates an existing checkpoint across realistic Sim2Real perturbations in a single Isaac Sim run:
  1. nominal        : baseline eval_stage2 (friction=1.0, delay=0, payload=0, oracle lookahead)
  2. const_goal     : zero-order-hold joystick lookahead (repeats current cmd[f] K times)
  3. delay_20ms     : 1-step (20 ms) control action latency
  4. low_friction   : indoor tile friction (mu=0.45)
  5. payload_2p5kg  : +2.5 kg base mass & +5 cm vertical CoM shift (mounted sensor/water cup)
  6. sensor_bias    : fixed per-episode joint zero-offset (+/-0.03 rad) + IMU tilt bias (+/-0.025 rad)
  7. push_disturb   : periodic lateral/longitudinal velocity impulses (+/-0.40 m/s every 2 s)
  8. combined_real  : mu=0.55 + 20 ms delay + 1.5 kg payload + const_goal + sensor_bias

Also computes:
  - PSD band breakdown of vertical back acceleration `a_back_z` (<2 Hz, 2-8 Hz, 8-25 Hz)
  - First/second-order action smoothness (`da1_rms`, `da2_rms`) & peak joint torque utilization
  - Deterministic WorldModel vs real PhysX 1-step / 8-step state error & reward parity
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="Sim2Real stress-test & spectral diagnostic for Go2-W SuperMimic")
parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pt)")
parser.add_argument("--terrain", type=str, default="eval_stage2", choices=["flat", "eval_stage2"])
parser.add_argument("--terrain_scale", type=float, default=1.0)
parser.add_argument("--out_json", type=str, default=None, help="Optional path to save diagnostic JSON")
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import supermimic_go2w.networks as networks  # noqa: E402
from supermimic_go2w import exit_fast  # noqa: E402
from supermimic_go2w.command import CMD_DIM, CommandLib  # noqa: E402
from supermimic_go2w.env import Go2WSim, make_material, make_scene_cfg, make_sim_cfg, make_go2w_robot_cfg  # noqa: E402
from supermimic_go2w.mdp import MDP, RewardCfg, normalize_xi  # noqa: E402
from supermimic_go2w.networks import Policy, WorldModel  # noqa: E402
from supermimic_go2w.spec import (  # noqa: E402
    ACTION_SCALE_HIP,
    ACTION_SCALE_WHEEL,
    CONTROL_DT,
    EFFORT_LIMIT_WHEEL,
    KD_HIP,
    KD_WHEEL,
    KP_HIP,
    WHEEL_VEL_LIMIT,
    build_spec,
)
from supermimic_go2w.terrain import TERRAIN_DIM, build_terrain  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402
from isaaclab.sim import SimulationContext  # noqa: E402


def _t(v):
    return v.torch if hasattr(v, "torch") else v


def _make_world_min_combine(sim_cfg, terrain, kp_hip: float = KP_HIP, kd_hip: float = KD_HIP, use_armature: bool = True):
    """Spawn world with ground friction=1.2 and combine_mode='min' so robot shape friction controls effective mu."""
    robot_cfg = make_go2w_robot_cfg(kp_hip=kp_hip, kd_hip=kd_hip, use_armature=use_armature)
    sim = SimulationContext(sim_cfg)
    if terrain is not None:
        from isaaclab.terrains.utils import create_prim_from_mesh

        mesh = terrain.to_trimesh()
        create_prim_from_mesh(
            "/World/ground",
            mesh,
            physics_material=make_material(1.2, combine_mode="min"),
        )
    scene_cfg = make_scene_cfg(
        num_envs=1,
        robot_cfg=robot_cfg,
        env_spacing=3.0,
        friction=1.2,
        use_ground_plane=(terrain is None),
        friction_combine="min",
    )
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    return sim, scene, scene["robot"]


def _band_rms(x: np.ndarray, dt: float) -> dict[str, float]:
    """Split signal RMS into frequency bands (<2 Hz, 2-8 Hz, 8-25 Hz) using Parseval's theorem."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 8:
        return {"lt2Hz": 0.0, "2_8Hz": 0.0, "8_25Hz": 0.0, "total_rms": 0.0}
    freqs = np.fft.rfftfreq(n, d=dt)
    fft = np.fft.rfft(x)
    # One-sided power spectrum normalized so sum(psd) == mean(x^2)
    psd = (np.abs(fft) ** 2) / (n * n)
    if n % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    b_lo = float(np.sqrt(psd[freqs < 2.0].sum()))
    b_mid = float(np.sqrt(psd[(freqs >= 2.0) & (freqs < 8.0)].sum()))
    b_hi = float(np.sqrt(psd[freqs >= 8.0].sum()))
    return {
        "lt2Hz": b_lo,
        "2_8Hz": b_mid,
        "8_25Hz": b_hi,
        "total_rms": float(np.sqrt(np.mean(x**2))),
    }


def main() -> None:
    dev = args.device
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    meta = ck.get("args", {})
    z_stand = float(ck.get("z_stand", 0.40))
    z_reset = float(meta.get("z_reset", 0.42))
    hip_scale = float(meta.get("hip_action_scale", ACTION_SCALE_HIP))
    if "kp_hip" in ck:
        kp_hip = float(ck["kp_hip"])
    elif "spec" in ck and "leg_kp" in ck["spec"] and ck["spec"].get("hip_local_idx"):
        kp_hip = float(ck["spec"]["leg_kp"][ck["spec"]["hip_local_idx"][0]])
    else:
        kp_hip = KP_HIP
    kd_hip = float(ck.get("kd_hip", KD_HIP))
    use_armature = bool(ck.get("use_armature", False))
    use_prev_action = bool(ck.get("use_prev_action", False))
    xi_dim = int(ck.get("xi_dim", 4))
    K = int(meta.get("goal_frames", 10))
    Hh = int(meta.get("hist", 8))
    scan_dim = int(ck.get("scan_dim", TERRAIN_DIM if int(meta.get("policy_scan", 0)) else 0))
    terrain_dim = int(ck.get("terrain_dim", TERRAIN_DIM if args.terrain != "flat" else 0))
    networks.AMP_DTYPE = torch.bfloat16 if meta.get("amp", "none") == "bf16" else None

    terrain = build_terrain(args.terrain, device=dev, scale=args.terrain_scale)
    sim_cfg = make_sim_cfg(dev, friction=1.2, combine_mode="min")
    sim, scene, robot = _make_world_min_combine(sim_cfg, terrain, kp_hip=kp_hip, kd_hip=kd_hip, use_armature=use_armature)

    lim = _t(robot.data.joint_pos_limits)
    qd_lim = _t(robot.data.joint_vel_limits)
    default_q = _t(robot.data.default_joint_pos)[0].clone()

    spec = build_spec(
        robot.joint_names,
        q_lo=lim[0, :, 0].clone(),
        q_hi=lim[0, :, 1].clone(),
        hip_action_scale=hip_scale,
        kp_hip=kp_hip,
        kd_hip=kd_hip,
    )
    cmd = CommandLib.eval_suite_stage2(z_stand, dev) if args.terrain == "eval_stage2" else CommandLib.eval_suite(z_stand, dev)
    mdp = MDP(
        spec,
        cmd,
        default_q=default_q,
        cfg=RewardCfg(term_height=max(0.18, z_stand - 0.22)),
        xi_dim=xi_dim,
        qd_limit=qd_lim[0] * 1.5,
        terrain=terrain,
    )
    env = Go2WSim(sim, scene, robot, spec, cmd, mdp, eval_mode=True, reset_noise=False, z_stand=z_reset, friction=1.0, terrain=terrain)

    pi = Policy(mdp.obs_dim, spec.na, CMD_DIM * K, hist=Hh, scan_dim=scan_dim).to(dev)
    pi.load_state_dict(ck["pi"])
    pi.eval()

    wm = None
    if "wm" in ck:
        wm_hidden = meta.get("wm_hidden", [1024, 1024, 1024])
        wm = WorldModel(
            mdp.inv_dim,
            spec.na,
            xi_dim,
            mdp.wm_out_dim,
            hidden=wm_hidden,
            terrain_dim=terrain_dim,
            use_prev_action=use_prev_action,
        ).to(dev)
        wm.load_state_dict(ck["wm"])
        wm.eval()

    # Record baseline robot physics properties
    base_ids, _ = robot.find_bodies("base")
    base_id = int(base_ids[0])
    orig_masses = robot.root_physx_view.get_masses().clone()
    orig_coms = robot.root_physx_view.get_coms().clone()
    orig_mats = robot.root_physx_view.get_material_properties().clone()
    print(
        f"[diag] ckpt={args.ckpt} (it={ck.get('iteration')}, scan_dim={scan_dim}) | "
        f"base_mass={float(orig_masses[0, base_id]):.2f}kg | "
        f"urdf_shape_mu=[{float(orig_mats[..., 0].min()):.2f}, {float(orig_mats[..., 0].max()):.2f}]",
        flush=True,
    )

    def set_robot_physics(mu: float, extra_mass_kg: float, extra_com_z: float) -> None:
        ids = torch.tensor([0], dtype=torch.int32, device=orig_mats.device)
        mats = orig_mats.clone()
        mats[..., 0] = float(mu)
        mats[..., 1] = float(mu)
        robot.root_physx_view.set_material_properties(mats, ids)

        masses = orig_masses.clone()
        masses[0, base_id] += float(extra_mass_kg)
        robot.root_physx_view.set_masses(masses, ids)

        coms = orig_coms.clone()
        coms[0, base_id, 2] += float(extra_com_z)
        robot.root_physx_view.set_coms(coms, ids)

    rng = np.random.default_rng(args.seed)
    q_bias_vec = torch.from_numpy(rng.uniform(-0.03, 0.03, size=(1, spec.nq)).astype(np.float32)).to(dev)
    g_bias_vec = torch.from_numpy(np.array([[0.025, -0.020, 0.0]], dtype=np.float32)).to(dev)

    conditions = [
        {"name": "nominal",       "mu": 1.00, "delay": 0, "mass": 0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False},
        {"name": "const_goal",    "mu": 1.00, "delay": 0, "mass": 0.0, "com_z": 0.00, "const_goal": True,  "bias": False, "push": False},
        {"name": "delay_20ms",    "mu": 1.00, "delay": 1, "mass": 0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False},
        {"name": "low_friction",  "mu": 0.45, "delay": 0, "mass": 0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False},
        {"name": "payload_2p5kg", "mu": 1.00, "delay": 0, "mass": 2.5, "com_z": 0.05, "const_goal": False, "bias": False, "push": False},
        {"name": "sensor_bias",   "mu": 1.00, "delay": 0, "mass": 0.0, "com_z": 0.00, "const_goal": False, "bias": True,  "push": False},
        {"name": "push_disturb",  "mu": 1.00, "delay": 0, "mass": 0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": True},
        {"name": "combined_real", "mu": 0.55, "delay": 1, "mass": 1.5, "com_z": 0.03, "const_goal": True,  "bias": True,  "push": False},
    ]

    env_id0 = torch.tensor([0], dtype=torch.long, device=dev)
    lane_map = {name: xy for name, xy in (terrain.eval_lanes if terrain is not None else [])}
    leg_kp = torch.tensor(spec.leg_kp, device=dev)
    leg_kd = torch.tensor(spec.leg_kd, device=dev)
    leg_eff = torch.tensor(spec.leg_effort_limit, device=dev)
    leg_scales = torch.tensor(spec.leg_action_scales, device=dev)
    hip_loc = torch.tensor(spec.hip_local_idx, dtype=torch.long, device=dev)
    thigh_loc = torch.tensor(spec.thigh_local_idx, dtype=torch.long, device=dev)
    calf_loc = torch.tensor(spec.calf_local_idx, dtype=torch.long, device=dev)

    results = {"ckpt": args.ckpt, "terrain": args.terrain, "terrain_scale": args.terrain_scale, "scan_dim": scan_dim, "conditions": {}}

    for cond in conditions:
        set_robot_physics(cond["mu"], cond["mass"], cond["com_z"])
        per_clip = {}
        wm_1step_errs, wm_8step_errs = [], []
        sim_rew_norm_all, imag_rew_norm_all = [], []

        for c_idx, cname in enumerate(cmd.names):
            start_f = int(cmd.clip_start[c_idx])
            length = int(cmd.clip_len[c_idx]) - 1
            reset_xy = torch.tensor([lane_map[cname]], dtype=torch.float32, device=dev) if cname in lane_map else None
            env.reset(env_id0, frames=torch.tensor([start_f], dtype=torch.long, device=dev), reset_xy=reset_xy)

            obs_hist = None
            a_queue = [torch.zeros(1, spec.na, device=dev) for _ in range(cond["delay"])]
            a_prev1 = torch.zeros(1, spec.na, device=dev)
            a_prev2 = torch.zeros(1, spec.na, device=dev)

            vx_e, wz_e, tilt_l, ab_l, hip_l, hip_m = [], [], [], [], [], []
            da1_l, da2_l, tau_hip_u, tau_thigh_u, tau_calf_u, tau_whl_u = [], [], [], [], [], []
            traj_S, traj_a = [], []
            failed = False

            for step_i in range(length):
                if cond["push"] and step_i > 20 and step_i % 100 == 0:
                    sign = 1.0 if ((step_i // 100 + c_idx) % 2 == 0) else -1.0
                    vel = env._root_vel(robot.data).clone()
                    vel[0, 1] += sign * 0.40
                    vel[0, 0] += 0.20 * sign
                    robot.write_root_link_velocity_to_sim(vel, env_ids=env_id0)

                S = env.state()
                f = env.f
                cur_cmd = cmd.cmd_at(f)
                o = mdp.obs(S, a_prev1)
                if cond["bias"]:
                    o = o.clone()
                    o[:, : spec.nq] += q_bias_vec
                    g_idx = spec.nq + spec.nd + 3
                    o[:, g_idx : g_idx + 3] += g_bias_vec
                    o[:, g_idx : g_idx + 3] = o[:, g_idx : g_idx + 3] / o[:, g_idx : g_idx + 3].norm(dim=-1, keepdim=True).clamp_min(1e-6)

                if obs_hist is None:
                    obs_hist = o.unsqueeze(1).repeat(1, Hh, 1)
                else:
                    obs_hist = torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), dim=1)

                scan = None
                if scan_dim > 0:
                    scan = terrain.relief(S[0], S[1]) if terrain is not None else torch.zeros(1, scan_dim, device=dev)

                if cond["const_goal"]:
                    g = cur_cmd.repeat(1, K)
                else:
                    g = cmd.goal(f, K)

                with torch.no_grad():
                    a_cmd = torch.clamp(pi(obs_hist, g, scan=scan), -spec.action_clip, spec.action_clip)

                a_queue.append(a_cmd)
                a_exec = a_queue.pop(0)

                out = env.step(a_exec)
                S1 = mdp.unflatten_state(out["s1"])
                p1, R1, v1, w1, q1, qd1 = S1
                fx, fy = R1[0, 0, 0], R1[0, 1, 0]
                fn = math.sqrt(float(fx * fx + fy * fy) + 1e-8)
                v_fwd = float((v1[0, 0] * fx + v1[0, 1] * fy) / fn)
                wz_val = float((R1[0].T @ w1[0])[2])
                tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(R1[0, 2, 2])))))

                vx_e.append(v_fwd - float(cur_cmd[0, 0]))
                wz_e.append(wz_val - float(cur_cmd[0, 2]))
                tilt_l.append(tilt_deg)
                ab_l.append(out["a_back"][0].cpu().numpy())
                hip_l.append(math.degrees(float(out["terms"]["hip_dev_rms"][0])))
                hip_m.append(math.degrees(float(out["terms"]["hip_dev_max"][0])))
                da1_l.append(float((a_cmd - a_prev1).norm()))
                if step_i >= 2:
                    da2_l.append(float((a_cmd - 2.0 * a_prev1 + a_prev2).norm()))

                # Torque utilization estimate
                q_tgt = mdp.default_q_leg + leg_scales * a_exec[0, : spec.nl]
                tau_leg = (leg_kp * (q_tgt - q1[0]) - leg_kd * qd1[0, : spec.nl]).abs() / leg_eff
                v_w_tgt = torch.clamp(ACTION_SCALE_WHEEL * a_exec[0, spec.nl :], -WHEEL_VEL_LIMIT, WHEEL_VEL_LIMIT)
                tau_whl = (KD_WHEEL * (v_w_tgt - qd1[0, spec.nl :])).abs() / EFFORT_LIMIT_WHEEL
                tau_hip_u.append(float(tau_leg[hip_loc].max()))
                tau_thigh_u.append(float(tau_leg[thigh_loc].max()))
                tau_calf_u.append(float(tau_leg[calf_loc].max()))
                tau_whl_u.append(float(tau_whl.max()))

                if cond["name"] == "nominal":
                    sim_rew_norm_all.append(float(out["r"][0] / mdp.max_step_reward))
                    traj_S.append(tuple(t.clone() for t in S))
                    traj_a.append(a_exec.clone())

                a_prev2 = a_prev1
                a_prev1 = a_cmd
                if bool(out["term"][0]):
                    failed = True

            ab_arr = np.asarray(ab_l)
            psd = _band_rms(ab_arr[:, 2], CONTROL_DT)
            per_clip[cname] = {
                "vx_rmse": float(np.sqrt(np.mean(np.square(vx_e)))),
                "wz_rmse": float(np.sqrt(np.mean(np.square(wz_e)))),
                "tilt_rms": float(np.sqrt(np.mean(np.square(tilt_l)))),
                "a_back_z_rms": float(np.sqrt(np.mean(ab_arr[:, 2] ** 2))),
                "a_back_p95": float(np.percentile(np.linalg.norm(ab_arr, axis=-1), 95)),
                "hip_rms": float(np.sqrt(np.mean(np.square(hip_l)))),
                "hip_max": float(np.max(hip_m)),
                "da1_rms": float(np.sqrt(np.mean(np.square(da1_l)))),
                "da2_rms": float(np.sqrt(np.mean(np.square(da2_l)))) if da2_l else 0.0,
                "tau_util": {
                    "hip_max": float(np.max(tau_hip_u)),
                    "thigh_max": float(np.max(tau_thigh_u)),
                    "calf_max": float(np.max(tau_calf_u)),
                    "wheel_max": float(np.max(tau_whl_u)),
                },
                "az_psd": psd,
                "survived": not failed,
            }

            # Deterministic WM rollout parity check on nominal trajectory
            if cond["name"] == "nominal" and wm is not None and len(traj_S) >= 20:
                xi_raw = torch.zeros(1, xi_dim, device=dev)
                xi_raw[0, 0] = 1.0
                if xi_dim >= 8:
                    xi_raw[0, 6] = 1.0
                    xi_raw[0, 7] = 1.0
                xi_n = normalize_xi(xi_raw)
                std = wm.out_norm.std().clamp_min(1e-3)
                with torch.no_grad():
                    for t0 in range(10, len(traj_S) - 9, 25):
                        S_hat = traj_S[t0]
                        ab_prev_i = torch.zeros(1, 3, device=dev)
                        for h_i in range(8):
                            rel = terrain.relief(S_hat[0], S_hat[1]) if (terrain is not None and terrain_dim > 0) else None
                            hg = terrain.height(S_hat[0][..., :2]) if (terrain is not None and terrain_dim > 0) else None
                            ap = traj_a[t0 + h_i - 1] if (t0 + h_i > 0) else torch.zeros_like(traj_a[0])
                            ap2 = traj_a[t0 + h_i - 2] if (t0 + h_i > 1) else torch.zeros_like(traj_a[0])
                            S_next = mdp.sanitize(wm.step(S_hat, traj_a[t0 + h_i], xi_n, relief=rel, h_ground=hg, a_prev=ap))
                            e_norm = float(((wm.state_error(S_next, traj_S[t0 + h_i + 1]) / std) ** 2).mean())
                            if h_i == 0:
                                wm_1step_errs.append(e_norm)
                            if h_i == 7:
                                wm_8step_errs.append(e_norm)
                            f_step = torch.tensor([start_f + t0 + h_i + 1], dtype=torch.long, device=dev)
                            r_i, ab_i = mdp.reward(S_hat, S_next, f_step, traj_a[t0 + h_i], ap, a_back_prev=ab_prev_i, a_prev2=ap2, terms=False)
                            if h_i >= 1:
                                imag_rew_norm_all.append(float(r_i[0] / mdp.max_step_reward))
                            ab_prev_i = ab_i
                            S_hat = S_next

        ov_keys = ["vx_rmse", "wz_rmse", "tilt_rms", "a_back_z_rms", "a_back_p95", "hip_rms", "da1_rms", "da2_rms"]
        ov = {k: float(np.mean([per_clip[c][k] for c in per_clip])) for k in ov_keys}
        ov["hip_max"] = float(np.max([per_clip[c]["hip_max"] for c in per_clip]))
        ov["surv"] = float(np.mean([1.0 if per_clip[c]["survived"] else 0.0 for c in per_clip]))
        ov["az_psd"] = {
            bk: float(np.mean([per_clip[c]["az_psd"][bk] for c in per_clip]))
            for bk in ("lt2Hz", "2_8Hz", "8_25Hz", "total_rms")
        }
        ov["tau_util"] = {
            tk: float(np.max([per_clip[c]["tau_util"][tk] for c in per_clip]))
            for tk in ("hip_max", "thigh_max", "calf_max", "wheel_max")
        }
        if cond["name"] == "nominal" and wm_1step_errs:
            ov["wm_parity"] = {
                "wm_err1_det": float(np.mean(wm_1step_errs)),
                "wm_err8_det": float(np.mean(wm_8step_errs)),
                "sim_rew_det": float(np.mean(sim_rew_norm_all)),
                "imag_rew_det": float(np.mean(imag_rew_norm_all)),
            }

        results["conditions"][cond["name"]] = {"overall": ov, "per_clip": per_clip}
        print(
            f"[diag] {cond['name']:14s} | surv={ov['surv']*100:5.1f}% | "
            f"vx={ov['vx_rmse']:.3f} wz={ov['wz_rmse']:.3f} | tilt={ov['tilt_rms']:4.2f}deg | "
            f"az={ov['a_back_z_rms']:.3f} p95={ov['a_back_p95']:.2f} | "
            f"hip={ov['hip_rms']:.2f}deg(max {ov['hip_max']:4.1f}) | "
            f"da2={ov['da2_rms']:.3f} | "
            f"PSD(<2/2-8/8-25Hz)={ov['az_psd']['lt2Hz']:.3f}/{ov['az_psd']['2_8Hz']:.3f}/{ov['az_psd']['8_25Hz']:.3f}",
            flush=True,
        )
        if "wm_parity" in ov:
            wp = ov["wm_parity"]
            print(
                f"[diag]   WM deterministic parity: err1={wp['wm_err1_det']:.3f} err8={wp['wm_err8_det']:.3f} | "
                f"sim_rew_det={wp['sim_rew_det']:.3f} vs imag_rew_det={wp['imag_rew_det']:.3f} | "
                f"tau_max(hip/thigh/calf/whl)={ov['tau_util']['hip_max']:.2f}/{ov['tau_util']['thigh_max']:.2f}/"
                f"{ov['tau_util']['calf_max']:.2f}/{ov['tau_util']['wheel_max']:.2f}",
                flush=True,
            )

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f_out:
            json.dump(results, f_out, indent=2)
        print(f"[diag] saved JSON: {args.out_json}", flush=True)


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
