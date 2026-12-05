# SPDX-License-Identifier: MIT
"""Isaac Sim Go2-W calibration: standing height, joint layout, and wheel traction sanity check."""

from __future__ import annotations

import argparse
import os
import sys
import threading

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description="Calibrate Go2-W standing height & wheel traction in Isaac Sim")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--friction", type=float, default=1.0)
parser.add_argument("--settle_steps", type=int, default=120)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402

from supermimic_go2w import exit_fast  # noqa: E402
from supermimic_go2w.command import CommandLib  # noqa: E402
from supermimic_go2w.env import Go2WSim, make_sim_cfg, make_world, measure_stand_height  # noqa: E402
from supermimic_go2w.mdp import MDP, RewardCfg  # noqa: E402
from supermimic_go2w.spec import build_spec  # noqa: E402


def _t(v):
    return v.torch if hasattr(v, "torch") else v


def main() -> None:
    dev = args.device
    sim_cfg = make_sim_cfg(dev, friction=args.friction)
    sim, scene, robot = make_world(sim_cfg, args.num_envs, friction=args.friction)

    lim = _t(robot.data.joint_pos_limits)
    qd_lim = _t(robot.data.joint_vel_limits)
    default_q = _t(robot.data.default_joint_pos)[0].clone()
    spec = build_spec(robot.joint_names, q_lo=lim[0, :, 0].clone(), q_hi=lim[0, :, 1].clone())

    print("=== Go2-W Runtime Articulation Info ===", flush=True)
    print(spec.describe(), flush=True)
    for i, name in enumerate(robot.joint_names):
        kind = "WHEEL" if i in spec.wheel_idx else "LEG  "
        print(
            f"  [{i:2d}] {kind} {name:16s} | q0={float(default_q[i]):+6.3f} | "
            f"q_lim=[{float(lim[0, i, 0]):+6.2f}, {float(lim[0, i, 1]):+6.2f}] | "
            f"qd_lim={float(qd_lim[0, i]):5.1f}",
            flush=True,
        )

    # Measure exact wheel-center offset below base at default_q (before stepping gravity)
    default_pose = torch.zeros(args.num_envs, 7, device=dev)
    default_pose[:, :3] = scene.env_origins
    default_pose[:, 2] = scene.env_origins[:, 2] + 0.50
    default_pose[:, 3] = 1.0
    robot.write_root_pose_to_sim(default_pose, env_ids=None)
    robot.write_root_velocity_to_sim(torch.zeros(args.num_envs, 6, device=dev), env_ids=None)
    robot.write_joint_state_to_sim(default_q.unsqueeze(0).repeat(args.num_envs, 1), torch.zeros(args.num_envs, spec.nj, device=dev), None, None)
    scene.update(0.0)
    foot_ids, foot_names = robot.find_bodies(".*_foot")
    base_z = float(_t(robot.data.root_link_pose_w)[0, 2] - scene.env_origins[0, 2])
    foot_z = float(_t(robot.data.body_pos_w)[0, foot_ids, 2].mean() - scene.env_origins[0, 2])
    dz_base_to_axle = base_z - foot_z
    print(f"[geom] feet={foot_names} | base_z - wheel_axle_z = {dz_base_to_axle:.4f} m (est contact z ≈ {dz_base_to_axle + 0.085:.4f} m)", flush=True)

    # Check passive settle behavior (Go2-W wheels roll freely under zero action, so passive rear-squat is expected)
    z_passive, cos_passive, q_settled = measure_stand_height(sim, scene, robot, spec, z_init=0.43, steps=args.settle_steps)
    z_reset = 0.42
    z_target = 0.40
    print(f"[cal] passive zero-action z={z_passive:.4f} m (cos={cos_passive:.4f}); using z_reset={z_reset:.3f} m, z_target={z_target:.3f} m", flush=True)

    # Wheel traction check from proper above-ground spawn z_reset=0.42 m
    cmd = CommandLib.eval_suite(z_target, dev)
    mdp = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg(term_height=0.18), qd_limit=qd_lim[0] * 1.5)
    env = Go2WSim(sim, scene, robot, spec, cmd, mdp, eval_mode=True, reset_noise=False, z_stand=z_reset, friction=args.friction)
    env.reset(torch.arange(args.num_envs, device=dev), frames=torch.zeros(args.num_envs, dtype=torch.long, device=dev))

    a_drive = torch.zeros(args.num_envs, spec.na, device=dev)
    a_drive[:, spec.nl :] = 2.0  # +20.0 rad/s wheel velocity target (ACTION_SCALE_WHEEL=10.0)
    vx_hist, wz_hist, wheel_v_hist, az_hist, z_hist, cos_hist = [], [], [], [], [], []
    for step_i in range(75):
        out = env.step(a_drive)
        S1 = mdp.unflatten_state(out["s1"])
        p1, R1, v1, w1, _, qd1 = S1
        vx_hist.append(float(v1[:, 0].mean()))
        wz_hist.append(float(w1[:, 2].mean()))
        wheel_v_hist.append(float(qd1[:, spec.nl :].mean()))
        az_hist.append(float(out["a_back"][:, 2].abs().mean()))
        z_hist.append(float(p1[:, 2].mean()))
        cos_hist.append(float(R1[:, 2, 2].mean()))
    dx_total = float(env.state()[0][:, 0].mean())
    r_wheel_est = vx_hist[-1] / max(wheel_v_hist[-1], 1e-6)
    print(
        f"[traction] 1.5s @ 20.0 rad/s: vx_final={vx_hist[-1]:.3f} m/s | "
        f"wheel_qd={wheel_v_hist[-1]:.2f} rad/s | dx={dx_total:.3f} m | "
        f"eff_wheel_radius={r_wheel_est:.3f} m | z_end={z_hist[-1]:.3f} m | "
        f"cos_end={cos_hist[-1]:.3f} | mean|az|(after 0.3s)={sum(az_hist[15:])/len(az_hist[15:]):.3f} m/s^2",
        flush=True,
    )
    assert vx_hist[-1] > 0.5, f"Wheel traction too low (vx_final={vx_hist[-1]:.3f} m/s)!"
    assert cos_hist[-1] > 0.85, f"Robot fell during open-loop wheel drive (cos={cos_hist[-1]:.3f})!"
    print("CALIBRATION & TRACTION CHECK PASSED.", flush=True)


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
