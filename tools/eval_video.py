# SPDX-License-Identifier: MIT
"""Evaluate a trained Go2-W SuperMimic checkpoint (or open-loop wheel baseline) with metrics, plots, and MP4."""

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

parser = argparse.ArgumentParser(description="Evaluate Go2-W SuperMimic policy & record headless MP4")
parser.add_argument("--ckpt", type=str, default=None, help="Path to SuperMimic checkpoint (.pt)")
parser.add_argument("--baseline_openloop", action="store_true", help="Evaluate open-loop rigid-leg wheel baseline")
parser.add_argument("--out_dir", type=str, default=os.path.join(REPO, "eval_out"))
parser.add_argument("--video", type=int, default=1, help="1=record headless MP4 (requires --enable_cameras)")
parser.add_argument("--resolution", type=int, nargs=2, default=(854, 480), metavar=("W", "H"))
parser.add_argument("--fps", type=int, default=25)
parser.add_argument("--friction", type=float, default=1.0)
parser.add_argument("--z_stand", type=float, default=None)
parser.add_argument("--wheel_radius", type=float, default=0.095, help="Effective wheel radius for open-loop baseline")
parser.add_argument("--track_width", type=float, default=0.35, help="Effective track width for open-loop baseline")
parser.add_argument("--terrain", type=str, default="flat", choices=["flat", "eval_stage2"])
parser.add_argument("--terrain_scale", type=float, default=1.0)
parser.add_argument("--label", type=str, default=None, help="Custom HUD label (e.g. 'Stage-2 V2.1 Scan')")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if args.ckpt is None and not args.baseline_openloop:
    parser.error("Provide --ckpt <path> or --baseline_openloop")

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import supermimic_go2w.networks as networks  # noqa: E402
from supermimic_go2w import exit_fast  # noqa: E402
from supermimic_go2w.command import CMD_DIM, CommandLib  # noqa: E402
from supermimic_go2w.env import Go2WSim, make_sim_cfg, make_world  # noqa: E402
from supermimic_go2w.mdp import MDP, RewardCfg  # noqa: E402
from supermimic_go2w.networks import Policy  # noqa: E402
from supermimic_go2w.spec import ACTION_SCALE_HIP, ACTION_SCALE_WHEEL, CONTROL_DT, KD_HIP, KP_HIP, build_spec  # noqa: E402
from supermimic_go2w.terrain import TERRAIN_DIM, build_terrain  # noqa: E402


def _t(v):
    return v.torch if hasattr(v, "torch") else v


class FollowRecorder:
    """Headless Replicator RGB camera that tracks robot 0 smoothly."""

    def __init__(self, resolution: tuple[int, int], sim):
        from pxr import Gf, UsdGeom
        import omni.replicator.core as rep
        import omni.usd

        self.Gf = Gf
        self.sim = sim
        stage = omni.usd.get_context().get_stage()
        prim = stage.DefinePrim("/World/eval_cam", "Camera")
        cam = UsdGeom.Camera(prim)
        cam.GetFocalLengthAttr().Set(22.0)
        cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 200.0))
        self.xform = UsdGeom.Xformable(prim)
        self.xform.ClearXformOpOrder()
        self.op = self.xform.AddTransformOp()
        self.set_pose((2.2, -2.0, 1.1), (0.0, 0.0, 0.35))
        self.rp = rep.create.render_product("/World/eval_cam", (int(resolution[0]), int(resolution[1])))
        self.ann = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.ann.attach([self.rp])

    def set_pose(self, eye, lookat, up=(0.0, 0.0, 1.0)) -> None:
        Gf = self.Gf
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*lookat), Gf.Vec3d(*up))
        self.op.Set(view.GetInverse())

    def grab(self) -> np.ndarray | None:
        self.sim.render()
        a = np.asarray(self.ann.get_data())
        if a.size == 0:
            return None
        if a.dtype != np.uint8:
            a = np.clip(a * (255.0 if float(a.max()) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        return a[..., :3].copy()

    def close(self) -> None:
        try:
            self.ann.detach()
            self.rp.destroy()
        except Exception:  # noqa: BLE001
            pass


def overlay_hud(frame: np.ndarray, text_lines: list[str]) -> np.ndarray:
    import cv2

    img = frame.copy()
    cv2.rectangle(img, (8, 8), (820, 20 + 24 * len(text_lines)), (15, 18, 25), -1)
    for i, line in enumerate(text_lines):
        cv2.putText(img, line, (18, 32 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 245, 250), 1, cv2.LINE_AA)
    return img


def main() -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    dev = args.device
    terrain = build_terrain(args.terrain, device=dev, scale=args.terrain_scale)
    if terrain is not None:
        print(f"[eval] {terrain.describe()}", flush=True)
    ck = None
    hip_scale = ACTION_SCALE_HIP
    kp_hip = KP_HIP
    kd_hip = KD_HIP
    use_armature = True
    if args.ckpt is not None:
        ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
        z_stand = float(args.z_stand if args.z_stand is not None else ck.get("z_stand", 0.40))
        z_reset = float(ck.get("args", {}).get("z_reset", 0.42))
        if "kp_hip" in ck:
            kp_hip = float(ck["kp_hip"])
        elif "spec" in ck and "leg_kp" in ck["spec"] and ck["spec"].get("hip_local_idx"):
            kp_hip = float(ck["spec"]["leg_kp"][ck["spec"]["hip_local_idx"][0]])
        kd_hip = float(ck.get("kd_hip", KD_HIP))
        use_armature = bool(ck.get("use_armature", False))
        if "args" in ck and "hip_action_scale" in ck["args"]:
            hip_scale = float(ck["args"]["hip_action_scale"])
        elif "spec" in ck and "leg_action_scales" in ck["spec"]:
            # Infer hip scale from legacy checkpoint spec
            ck_names = ck["spec"].get("joint_names", [])
            ck_leg_idx = ck["spec"].get("leg_idx", [])
            ck_scales = ck["spec"]["leg_action_scales"]
            for loc, j_i in enumerate(ck_leg_idx):
                if j_i < len(ck_names) and "_hip_" in ck_names[j_i]:
                    hip_scale = float(ck_scales[loc])
                    break
    else:
        z_stand = float(args.z_stand if args.z_stand is not None else 0.40)
        z_reset = 0.42

    sim_cfg = make_sim_cfg(dev, friction=args.friction)
    sim, scene, robot = make_world(
        sim_cfg,
        num_envs=1,
        env_spacing=3.0,
        friction=args.friction,
        terrain=terrain,
        kp_hip=kp_hip,
        kd_hip=kd_hip,
        use_armature=use_armature,
    )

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

    if args.terrain == "eval_stage2":
        cmd = CommandLib.eval_suite_stage2(z_stand, dev)
    else:
        cmd = CommandLib.eval_suite(z_stand, dev)
    mdp = MDP(
        spec,
        cmd,
        default_q=default_q,
        cfg=RewardCfg(term_height=max(0.18, z_stand - 0.22)),
        qd_limit=qd_lim[0] * 1.5,
        terrain=terrain,
    )
    env = Go2WSim(
        sim,
        scene,
        robot,
        spec,
        cmd,
        mdp,
        eval_mode=True,
        reset_noise=False,
        z_stand=z_reset,
        friction=args.friction,
        terrain=terrain,
    )

    pi = None
    K, Hh, scan_dim = 10, 8, 0
    if ck is not None:
        meta = ck.get("args", {})
        K = int(meta.get("goal_frames", 10))
        Hh = int(meta.get("hist", 8))
        scan_dim = int(ck.get("scan_dim", TERRAIN_DIM if int(meta.get("policy_scan", 0)) else 0))
        networks.AMP_DTYPE = torch.bfloat16 if meta.get("amp", "none") == "bf16" else None
        pi = Policy(mdp.obs_dim, spec.na, CMD_DIM * K, hist=Hh, scan_dim=scan_dim).to(dev)
        pi.load_state_dict(ck["pi"])
        pi.eval()
        print(
            f"[eval] loaded ckpt {args.ckpt} (it={ck.get('iteration')}, K={K}, hist={Hh}, scan_dim={scan_dim}, "
            f"hip_scale={hip_scale:.2f}, kp_hip={kp_hip:.1f}, armature={use_armature})",
            flush=True,
        )
    else:
        print("[eval] running rigid-leg open-loop differential-drive wheel baseline", flush=True)

    # Identify left vs right wheel action positions for open-loop baseline
    wheel_names = [spec.joint_names[i] for i in spec.wheel_idx]
    wheel_side = torch.tensor([1.0 if ("FL_" in n or "RL_" in n) else -1.0 for n in wheel_names], device=dev)

    rec = FollowRecorder(tuple(args.resolution), sim) if args.video else None
    video_frames: list[np.ndarray] = []
    stride = max(1, int(round((1.0 / CONTROL_DT) / max(args.fps, 1))))

    summary = {}
    all_traces = {}
    env_id0 = torch.tensor([0], dtype=torch.long, device=dev)
    lane_map = {name: xy for name, xy in (terrain.eval_lanes if terrain is not None else [])}

    for c_idx, cname in enumerate(cmd.names):
        start_f = int(cmd.clip_start[c_idx])
        length = int(cmd.clip_len[c_idx]) - 1
        reset_xy = None
        if cname in lane_map:
            reset_xy = torch.tensor([lane_map[cname]], dtype=torch.float32, device=dev)
        env.reset(env_id0, frames=torch.tensor([start_f], dtype=torch.long, device=dev), reset_xy=reset_xy)
        obs_hist = None

        vx_list, vx_cmd_list, wz_list, wz_cmd_list, z_list, h_g_list, h_sm_list = [], [], [], [], [], [], []
        ab_list, ab_err_list, jerk_list, tilt_list, leg_dev_list, leg_sym_list, hip_dev_list, hip_max_list, wlift_list, da2_list = (
            [], [], [], [], [], [], [], [], [], [],
        )
        failed = False

        # Warm up camera after first reset
        if rec is not None and c_idx == 0:
            for _ in range(3):
                rec.grab()

        for step_i in range(length):
            S = env.state()
            f = env.f
            cur_cmd = cmd.cmd_at(f)
            if pi is not None:
                o = mdp.obs(S, env.a_prev)
                if obs_hist is None:
                    obs_hist = o.unsqueeze(1).repeat(1, Hh, 1)
                else:
                    obs_hist = torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), dim=1)
                scan = None
                if scan_dim > 0:
                    scan = terrain.relief(S[0], S[1]) if terrain is not None else torch.zeros(1, scan_dim, device=dev)
                with torch.no_grad():
                    a = pi(obs_hist, cmd.goal(f, K), scan=scan)
            else:
                # Rigid-leg open-loop baseline: legs = 0 (default stance), differential wheel speed
                a = torch.zeros(1, spec.na, device=dev)
                vx_c = float(cur_cmd[0, 0])
                wz_c = float(cur_cmd[0, 2])
                w_tgt = (vx_c - wheel_side * (0.5 * args.track_width * wz_c)) / args.wheel_radius
                a[0, spec.nl :] = w_tgt / ACTION_SCALE_WHEEL

            out = env.step(a)
            S1 = mdp.unflatten_state(out["s1"])
            p1, R1, v1, w1, _, _ = S1
            fx, fy = R1[0, 0, 0], R1[0, 1, 0]
            fn = math.sqrt(float(fx * fx + fy * fy) + 1e-8)
            v_fwd = float((v1[0, 0] * fx + v1[0, 1] * fy) / fn)
            w_b = R1[0].T @ w1[0]
            wz_val = float(w_b[2])
            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(R1[0, 2, 2])))))
            h_g = float(terrain.height(p1[:, :2])[0]) if terrain is not None else 0.0
            h_sm = float(terrain.smooth_height(p1[:, :2])[0]) if terrain is not None else 0.0

            a_back = out["a_back"][0].cpu().numpy()
            acc_ref = cmd.acc_ref_at(f + 1)[0].cpu().numpy()
            a_err = a_back - acc_ref
            jerk_v = float(out["terms"]["jerk_norm"][0])
            leg_dev_deg = math.degrees(float(out["terms"]["leg_dev_rms"][0]))
            leg_sym_deg = math.degrees(float(out["terms"]["leg_sym_rms"][0])) if "leg_sym_rms" in out["terms"] else 0.0
            hip_dev_deg = math.degrees(float(out["terms"]["hip_dev_rms"][0]))
            hip_max_deg = math.degrees(float(out["terms"]["hip_dev_max"][0]))
            wlift_cm = 100.0 * float(out["terms"]["wheel_lift_m"][0])
            da2_v = float(out["terms"]["da2_norm"][0]) if "da2_norm" in out["terms"] else 0.0

            vx_list.append(v_fwd)
            vx_cmd_list.append(float(cur_cmd[0, 0]))
            wz_list.append(wz_val)
            wz_cmd_list.append(float(cur_cmd[0, 2]))
            z_list.append(float(p1[0, 2]))
            h_g_list.append(h_g)
            h_sm_list.append(h_sm)
            ab_list.append(a_back)
            ab_err_list.append(a_err)
            jerk_list.append(jerk_v)
            tilt_list.append(tilt_deg)
            leg_dev_list.append(leg_dev_deg)
            leg_sym_list.append(leg_sym_deg)
            hip_dev_list.append(hip_dev_deg)
            hip_max_list.append(hip_max_deg)
            wlift_list.append(wlift_cm)
            da2_list.append(da2_v)
            if bool(out["term"][0]):
                failed = True

            if rec is not None and (step_i % stride == 0):
                px, py, pz = float(p1[0, 0]), float(p1[0, 1]), float(p1[0, 2])
                rec.set_pose((px + 1.8, py - 1.9, max(h_g + 0.85, pz + 0.65)), (px, py, pz + 0.05))
                fr = rec.grab()
                if fr is not None:
                    default_tag = (
                        f"SuperMimic Go2-W V2.1 ({'Scan' if scan_dim > 0 else 'Blind'})"
                        if pi is not None
                        else "OpenLoop Baseline"
                    )
                    tag = args.label if args.label else default_tag
                    hud_lines = [
                        f"{tag} | {cname} ({step_i * CONTROL_DT:.1f}s)",
                        f"vx: {v_fwd:+.2f} / {float(cur_cmd[0, 0]):+.2f} m/s | wz: {wz_val:+.2f} / {float(cur_cmd[0, 2]):+.2f} | hip_rms: {hip_dev_deg:.1f} deg",
                        f"a_back: [{a_back[0]:+.2f}, {a_back[1]:+.2f}, {a_back[2]:+.2f}] m/s^2 | tilt: {tilt_deg:.1f} deg | h_g: {h_g*100:+.1f}cm",
                    ]
                    fr = overlay_hud(fr, hud_lines)
                    video_frames.append(fr)

        ab_arr = np.asarray(ab_list)
        ab_err_arr = np.asarray(ab_err_list)
        vx_arr, vxc_arr = np.asarray(vx_list), np.asarray(vx_cmd_list)
        wz_arr, wzc_arr = np.asarray(wz_list), np.asarray(wz_cmd_list)
        z_arr = np.asarray(z_list)
        hg_arr = np.asarray(h_g_list)
        hsm_arr = np.asarray(h_sm_list)
        tilt_arr = np.asarray(tilt_list)
        jerk_arr = np.asarray(jerk_list)
        leg_dev_arr = np.asarray(leg_dev_list)
        hip_dev_arr = np.asarray(hip_dev_list)
        hip_max_arr = np.asarray(hip_max_list)
        wlift_arr = np.asarray(wlift_list)

        metrics = {
            "vx_rmse": float(np.sqrt(np.mean((vx_arr - vxc_arr) ** 2))),
            "wz_rmse": float(np.sqrt(np.mean((wz_arr - wzc_arr) ** 2))),
            "height_rmse": float(np.sqrt(np.mean((z_arr - (hsm_arr + z_stand)) ** 2))),
            "tilt_rms_deg": float(np.sqrt(np.mean(tilt_arr**2))),
            "a_back_rms": float(np.sqrt(np.mean(np.sum(ab_arr**2, axis=-1)))),
            "a_back_z_rms": float(np.sqrt(np.mean(ab_arr[:, 2] ** 2))),
            "a_back_err_rms": float(np.sqrt(np.mean(np.sum(ab_err_arr**2, axis=-1)))),
            "a_back_p95": float(np.percentile(np.linalg.norm(ab_arr, axis=-1), 95)),
            "jerk_rms": float(np.sqrt(np.mean(jerk_arr**2))),
            "leg_dev_rms_deg": float(np.sqrt(np.mean(leg_dev_arr**2))),
            "leg_sym_rms_deg": float(np.sqrt(np.mean(np.square(leg_sym_list)))) if leg_sym_list else 0.0,
            "hip_dev_rms_deg": float(np.sqrt(np.mean(hip_dev_arr**2))),
            "hip_dev_max_deg": float(np.max(hip_max_arr)),
            "wheel_lift_cm": float(np.mean(wlift_arr)),
            "da2_rms": float(np.sqrt(np.mean(np.square(da2_list)))) if da2_list else 0.0,
            "survived": not failed,
        }
        summary[cname] = metrics
        all_traces[cname] = {
            "t": np.arange(length) * CONTROL_DT,
            "vx": vx_arr, "vx_cmd": vxc_arr, "wz": wz_arr, "wz_cmd": wzc_arr,
            "z": z_arr, "h_g": hg_arr, "h_sm": hsm_arr, "a_back": ab_arr, "a_err": ab_err_arr,
            "hip_dev": hip_dev_arr,
        }
        print(
            f"[eval] {cname:15s} | vx_rmse={metrics['vx_rmse']:.3f} wz_rmse={metrics['wz_rmse']:.3f} | "
            f"a_back_rms={metrics['a_back_rms']:.3f} az_rms={metrics['a_back_z_rms']:.3f} "
            f"p95={metrics['a_back_p95']:.2f} | tilt={metrics['tilt_rms_deg']:.2f}deg | "
            f"hip={metrics['hip_dev_rms_deg']:.2f}deg (max {metrics['hip_dev_max_deg']:.1f}deg) | "
            f"leg={metrics['leg_dev_rms_deg']:.1f}deg (sym {metrics['leg_sym_rms_deg']:.1f}deg) | surv={metrics['survived']}",
            flush=True,
        )

    if rec is not None:
        rec.close()
        if video_frames:
            vpath = os.path.join(args.out_dir, "eval_video.mp4")
            imageio.mimsave(vpath, video_frames, fps=args.fps, macro_block_size=None)
            print(f"[eval] saved video ({len(video_frames)} frames): {vpath}", flush=True)

    # Overall mean summary
    keys = [k for k in next(iter(summary.values())).keys() if k != "survived"]
    overall = {k: float(np.mean([summary[c][k] for c in summary])) for k in keys}
    overall["hip_dev_max_deg"] = float(np.max([summary[c]["hip_dev_max_deg"] for c in summary]))
    overall["survival_rate"] = float(np.mean([1.0 if summary[c]["survived"] else 0.0 for c in summary]))
    summary["_overall"] = overall
    mpath = os.path.join(args.out_dir, "eval_metrics.json")
    with open(mpath, "w") as fm:
        json.dump(summary, fm, indent=2)
    print(f"[eval] OVERALL: {json.dumps(overall, indent=2)}", flush=True)

    # Diagnostic curves plot
    n_c = len(cmd.names)
    fig, axes = plt.subplots(n_c, 3, figsize=(15, 2.8 * n_c), sharex=True)
    for i, cname in enumerate(cmd.names):
        tr = all_traces[cname]
        t = tr["t"]
        axes[i, 0].plot(t, tr["vx_cmd"], "k--", label="vx_cmd")
        axes[i, 0].plot(t, tr["vx"], "b-", label="vx")
        axes[i, 0].plot(t, tr["wz_cmd"], "r--", alpha=0.6, label="wz_cmd")
        axes[i, 0].plot(t, tr["wz"], "r-", alpha=0.8, label="wz")
        axes[i, 0].set_ylabel(cname)
        if i == 0:
            axes[i, 0].set_title("Velocity & Yaw Tracking")
            axes[i, 0].legend(fontsize=7, ncol=2)
        axes[i, 0].grid(True, alpha=0.3)

        axes[i, 1].plot(t, tr["a_back"][:, 0], label="ax", alpha=0.8)
        axes[i, 1].plot(t, tr["a_back"][:, 1], label="ay", alpha=0.8)
        axes[i, 1].plot(t, tr["a_back"][:, 2], label="az", linewidth=1.4)
        if i == 0:
            axes[i, 1].set_title("Back-Center Accel (Heading Frame) [m/s^2]")
            axes[i, 1].legend(fontsize=8, ncol=3)
        axes[i, 1].grid(True, alpha=0.3)

        axes[i, 2].plot(t, (tr["z"] - z_stand) * 100.0, "g-", linewidth=1.4, label="body z - z0 [cm]")
        if terrain is not None:
            axes[i, 2].plot(t, tr["h_g"] * 100.0, "k--", alpha=0.75, label="ground h [cm]")
            axes[i, 2].plot(t, tr["h_sm"] * 100.0, "c:", alpha=0.8, label="smooth h [cm]")
        else:
            axes[i, 2].plot(t, np.linalg.norm(tr["a_err"], axis=-1), "m-", alpha=0.7, label="|a_back - a_ref|")
        axes[i, 2].plot(t, tr["hip_dev"], color="orange", alpha=0.85, linewidth=1.0, label="hip rms [deg]")
        if i == 0:
            axes[i, 2].set_title(
                "Active Suspension & Hip Splay" if terrain is not None else "Accel Error, Height & Hip Splay"
            )
            axes[i, 2].legend(fontsize=7, ncol=2)
        axes[i, 2].grid(True, alpha=0.3)

    for j in range(3):
        axes[-1, j].set_xlabel("Time [s]")
    fig.tight_layout()
    ppath = os.path.join(args.out_dir, "eval_curves.png")
    fig.savefig(ppath, dpi=140)
    plt.close(fig)
    print(f"[eval] saved curves plot: {ppath}", flush=True)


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
