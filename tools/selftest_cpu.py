# SPDX-License-Identifier: MIT
"""Pure CPU numerical & gradient self-test for supermimic_go2w (no Isaac Sim required)."""

from __future__ import annotations

import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from supermimic_go2w.buffer import RareWindowArchive, ReplayBuffer  # noqa: E402
from supermimic_go2w.command import CMD_DIM, CommandLib  # noqa: E402
from supermimic_go2w.mdp import MDP, RewardCfg, compute_back_acceleration, normalize_xi  # noqa: E402
from supermimic_go2w.networks import Critic, Policy, WorldModel, load_warmstart  # noqa: E402
from supermimic_go2w.rotations import mat_to_quat, quat_to_mat, so3_exp, so3_log, yaw_mat  # noqa: E402
from supermimic_go2w.spec import (  # noqa: E402
    ACTION_SCALE_HIP,
    CANONICAL_JOINTS,
    CONTROL_DT,
    EFFORT_LIMIT_CALF,
    EFFORT_LIMIT_HIP,
    build_spec,
    default_joint_pos_for_names,
)
from supermimic_go2w.terrain import TERRAIN_DIM, HeightfieldTerrain, build_terrain  # noqa: E402


def test_rotations() -> None:
    torch.manual_seed(0)
    rv = torch.randn(32, 3) * 0.8
    R = so3_exp(rv)
    I = torch.eye(3).expand(32, 3, 3)
    assert torch.allclose(R @ R.transpose(-1, -2), I, atol=1e-5)
    assert torch.allclose(quat_to_mat(mat_to_quat(R)), R, atol=1e-5)
    assert torch.allclose(so3_log(R), rv, atol=1e-4)
    yaw_ang = torch.linspace(-math.pi, math.pi, 16)
    Rz = so3_exp(torch.stack((torch.zeros_like(yaw_ang), torch.zeros_like(yaw_ang), yaw_ang), -1))
    assert torch.allclose(yaw_mat(Rz), Rz, atol=1e-5)
    print("[PASS] rotations")


def test_back_acceleration_physics() -> None:
    """Verify rigid-body formula a_P = a_O + alpha x r + omega x (omega x r) on exact analytical cases."""
    dt = CONTROL_DT
    h = 0.06
    r_back = torch.tensor([0.0, 0.0, h])
    I = torch.eye(3).unsqueeze(0)
    z3 = torch.zeros(1, 3)
    q = torch.zeros(1, 12)
    qd = torch.zeros(1, 16)

    a_true = torch.tensor([[1.5, -0.5, 2.0]])
    S0 = (z3, I, z3, z3, q, qd)
    S1 = (z3, I, a_true * dt, z3, q, qd)
    a_back_h, alpha_b, _ = compute_back_acceleration(S0, S1, r_back, dt=dt)
    assert torch.allclose(a_back_h, a_true, atol=1e-5), a_back_h
    assert torch.allclose(alpha_b, z3, atol=1e-5)

    w1 = torch.tensor([[0.0, 10.0 * dt, 0.0]])
    S0 = (z3, I, z3, z3, q, qd)
    S1 = (z3, I, z3, w1, q, qd)
    a_back_h, alpha_b, _ = compute_back_acceleration(S0, S1, r_back, dt=dt)
    expected = torch.tensor([[10.0 * h, 0.0, -((5.0 * dt) ** 2) * h]])
    assert torch.allclose(a_back_h, expected, atol=1e-5), (a_back_h, expected)
    assert torch.allclose(alpha_b, torch.tensor([[0.0, 10.0, 0.0]]), atol=1e-4)

    wz = torch.tensor([[0.0, 0.0, 2.0]])
    S0 = (z3, I, z3, wz, q, qd)
    S1 = (z3, I, z3, wz, q, qd)
    a_back_h, _, _ = compute_back_acceleration(S0, S1, r_back, dt=dt)
    assert torch.allclose(a_back_h, z3, atol=1e-6), a_back_h
    print("[PASS] back_acceleration_physics")


def test_command_lib() -> None:
    cmd = CommandLib.random("cpu", num_clips=8, clip_frames=400, seed=42)
    assert cmd.cmd.shape == (8 * 400, CMD_DIM)
    assert cmd.acc_ref.shape == (8 * 400, 3)
    ev = CommandLib.eval_suite(0.40, "cpu")
    s = int(ev.clip_start[2]) + 100
    vx, _, wz, _ = ev.cmd[s]
    assert abs(float(ev.acc_ref[s, 1]) - float(vx * wz)) < 1e-4
    g = ev.goal(torch.tensor([0, 10, 399]), K=10)
    assert g.shape == (3, 40)
    print("[PASS] command_lib")


def test_v21_anti_splay_and_wheel_fk() -> None:
    """Verify V2.1 order-independent actuator spec, exact 4-wheel FK, anti-splay, standstill, and soft limits."""
    # Breadth-first PhysX ordering (all hips, then thighs, then calves, then wheels)
    bfs_joints = [
        "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
        "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
        "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
        "FL_foot_joint", "FR_foot_joint", "RL_foot_joint", "RR_foot_joint",
    ]
    q_lo = torch.tensor([-1.0472] * 4 + [-1.57, -1.57, -0.52, -0.52] + [-2.7227] * 4 + [-1e6] * 4)
    q_hi = torch.tensor([1.0472] * 4 + [3.49, 3.49, 4.54, 4.54] + [-0.8378] * 4 + [1e6] * 4)
    spec = build_spec(bfs_joints, q_lo=q_lo, q_hi=q_hi)
    assert spec.hip_local_idx == [0, 1, 2, 3]
    assert spec.calf_local_idx == [8, 9, 10, 11]
    assert all(abs(spec.leg_action_scales[i] - ACTION_SCALE_HIP) < 1e-6 for i in spec.hip_local_idx)
    assert all(abs(spec.leg_effort_limit[i] - EFFORT_LIMIT_HIP) < 1e-6 for i in spec.hip_local_idx)
    assert all(abs(spec.leg_effort_limit[i] - EFFORT_LIMIT_CALF) < 1e-6 for i in spec.calf_local_idx)

    default_q = default_joint_pos_for_names(bfs_joints, "cpu")
    cmd = CommandLib.eval_suite(0.40, "cpu")
    mdp = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg())

    # 1. Wheel FK touch height check: at z = 0.4076 m, default stance puts all 4 wheel bottoms within 1 mm of z=0
    p_touch = torch.tensor([[0.0, 0.0, 0.4076]])
    R_id = torch.eye(3).unsqueeze(0)
    q_def = mdp.default_q_leg.unsqueeze(0)
    pw, rz = mdp.wheel_geometry(p_touch, R_id, q_def)
    bottoms = pw[0, :, 2] - rz[0]
    assert float(bottoms.abs().max()) < 1e-3, f"Expected wheel bottoms near 0, got {bottoms}"

    # 2. Hip splay incurs much stronger penalty than equivalent thigh deviation
    z3 = torch.zeros(1, 3)
    qd0 = torch.zeros(1, 16)
    a0 = torch.zeros(1, 16)
    f0 = torch.tensor([0], dtype=torch.long)  # standing frame (vx=0, wz=0)

    q_splay = q_def.clone()
    q_splay[0, spec.hip_local_idx] += 0.25
    q_flex = q_def.clone()
    q_flex[0, spec.thigh_local_idx] += 0.25
    S_base = (torch.tensor([[0.0, 0.0, 0.40]]), R_id, z3, z3, q_def, qd0)
    S_splay = (torch.tensor([[0.0, 0.0, 0.40]]), R_id, z3, z3, q_splay, qd0)
    S_flex = (torch.tensor([[0.0, 0.0, 0.40]]), R_id, z3, z3, q_flex, qd0)
    r_splay, _, t_splay = mdp.reward(S_base, S_splay, f0, a0, a0, terms=True)
    r_flex, _, _ = mdp.reward(S_base, S_flex, f0, a0, a0, terms=True)
    assert float(r_splay) < float(r_flex) - 0.005, f"Hip splay should be penalized more than flex: {r_splay} vs {r_flex}"
    assert abs(math.degrees(float(t_splay["hip_dev_rms"])) - math.degrees(0.25)) < 1e-3

    # 3. Wheel lift penalty activates when lifting robot off flat ground
    S_air = (torch.tensor([[0.0, 0.0, 0.46]]), R_id, z3, z3, q_def, qd0)
    _, _, t_air = mdp.reward(S_base, S_air, f0, a0, a0, terms=True)
    assert float(t_air["wheel_lift_pen"]) < -1e-4, f"Expected wheel_lift_pen < 0 when lifted, got {t_air['wheel_lift_pen']}"
    assert float(t_air["wheel_lift_m"]) > 0.04
    print(f"[PASS] v21_anti_splay_and_wheel_fk (bottom_err={float(bottoms.abs().max()):.2e}m)")


def test_wm_bptt_and_buffer() -> None:
    torch.manual_seed(1)
    spec = build_spec(CANONICAL_JOINTS)
    assert spec.nq == 12 and spec.nd == 16 and spec.na == 16
    default_q = default_joint_pos_for_names(CANONICAL_JOINTS, "cpu")
    cmd = CommandLib.random("cpu", num_clips=4, clip_frames=200, seed=0)
    mdp = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg())
    assert mdp.state_dim == 41 and mdp.wm_out_dim == 40 and mdp.obs_dim == 50

    K, Hh, HZ, B = 10, 8, 6, 12
    wm = WorldModel(mdp.inv_dim, spec.na, mdp.xi_dim, mdp.wm_out_dim, hidden=(128, 128))
    pi = Policy(mdp.obs_dim, spec.na, CMD_DIM * K, hist=Hh, enc_hidden=(64,), dec_hidden=(128, 64))
    critic = Critic(mdp.inv_dim + mdp.critic_extra + CMD_DIM * K, hidden=(64, 64))

    p = torch.tensor([[0.0, 0.0, 0.40]]).repeat(B, 1)
    R = torch.eye(3).unsqueeze(0).repeat(B, 1, 1)
    v = torch.randn(B, 3) * 0.2
    w = torch.randn(B, 3) * 0.1
    q = mdp.default_q_leg.unsqueeze(0).repeat(B, 1) + 0.05 * torch.randn(B, 12)
    qd = torch.randn(B, 16) * 0.5
    S0 = (p, R, v, w, q, qd)
    a = torch.randn(B, 16) * 0.2
    xi = torch.zeros(B, mdp.xi_dim)
    xi[:, 0] = 1.0
    xi_n = normalize_xi(xi)

    S_next = wm.step(S0, a, xi_n)
    err0 = wm.state_error(S0, S0)
    assert err0.abs().max().item() < 1e-5
    tgt = wm.targets(S0, S_next)
    assert tgt.shape == (B, 40)

    with torch.no_grad():
        wm.net[-1].weight.normal_(0.0, 0.05)

    f = torch.zeros(B, dtype=torch.long)
    o0 = mdp.obs(S0, torch.zeros(B, 16))
    o_hist = o0.unsqueeze(1).repeat(1, Hh, 1)
    g = cmd.goal(f, K)
    S = S0
    a_prev = torch.zeros(B, 16)
    a_back_0 = torch.zeros(B, 3)

    S_prevs, S_nexts, As, Aps, Fs = [], [], [], [], []
    for _ in range(HZ):
        S_prevs.append(S)
        Aps.append(a_prev)
        a_cur = torch.clamp(pi(o_hist, g), -spec.action_clip, spec.action_clip)
        S = mdp.sanitize(wm.step(S, a_cur, xi_n))
        o1 = mdp.obs(S, a_cur)
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), dim=1)
        f = f + 1
        g = cmd.goal(f, K)
        S_nexts.append(S)
        As.append(a_cur)
        Fs.append(f)
        a_prev = a_cur

    S_prev_seq = tuple(torch.stack([St[i] for St in S_prevs], dim=0) for i in range(6))
    S_next_seq = tuple(torch.stack([St[i] for St in S_nexts], dim=0) for i in range(6))
    a_back_seq, _, _ = mdp.back_accel(S_prev_seq, S_next_seq)
    a_back_prev_seq = torch.cat((a_back_0.unsqueeze(0), a_back_seq[:-1]), dim=0)
    r, _ = mdp.reward(
        tuple(t.flatten(0, 1) for t in S_prev_seq),
        tuple(t.flatten(0, 1) for t in S_next_seq),
        torch.stack(Fs).flatten(0, 1),
        torch.stack(As).flatten(0, 1),
        torch.stack(Aps).flatten(0, 1),
        a_back_prev=a_back_prev_seq.flatten(0, 1),
        terms=False,
    )
    d = mdp.soft_termination(tuple(t.flatten(0, 1) for t in S_next_seq))
    v_end = critic(torch.cat((mdp.critic_features(S, f, xi_n, a_back_seq[-1]), g), dim=-1))
    loss = -(r.view(HZ, B).sum(0) + v_end).mean() + 0.0 * d.mean()
    loss.backward()

    enc_grad = sum(p.grad.abs().sum().item() for p in pi.enc.parameters() if p.grad is not None)
    dec_grad = sum(p.grad.abs().sum().item() for p in pi.dec.parameters() if p.grad is not None)
    assert math.isfinite(enc_grad) and enc_grad > 0.0, f"bad enc_grad={enc_grad}"
    assert math.isfinite(dec_grad) and dec_grad > 0.0, f"bad dec_grad={dec_grad}"

    buf = ReplayBuffer(T=32, N=4, device="cpu", state_dim=mdp.state_dim, act_dim=spec.na, xi_dim=mdp.xi_dim)
    arch = RareWindowArchive(capacity=64, k=8, state_dim=mdp.state_dim, act_dim=spec.na, xi_dim=mdp.xi_dim, device="cpu")
    for step_i in range(20):
        buf.add({
            "s": torch.randn(4, mdp.state_dim),
            "s1": torch.randn(4, mdp.state_dim),
            "a": torch.randn(4, spec.na),
            "a_prev": torch.randn(4, spec.na),
            "a_back": torch.randn(4, 3),
            "xi": torch.ones(4, mdp.xi_dim),
            "r": torch.zeros(4),
            "f": torch.full((4,), step_i, dtype=torch.long),
            "ep_step": torch.full((4,), step_i, dtype=torch.int32),
            "done": torch.tensor([step_i == 10, False, False, False]),
            "term": torch.tensor([step_i == 10, False, False, False]),
        })
    w = buf.sample_windows(16, 8)
    assert w["s"].shape == (16, 8, mdp.state_dim) and w["mask"].shape == (16, 8)
    arch.add(w)
    aw = arch.sample(8)
    assert aw["s"].shape == (8, 8, mdp.state_dim)
    st_s, st_h = buf.sample_starts(8, Hh)
    assert st_s["a_back"].shape == (8, 3) and st_h["s"].shape == (8, Hh, mdp.state_dim)
    print(f"[PASS] wm_bptt_and_buffer (enc_grad={enc_grad:.3e}, dec_grad={dec_grad:.3e})")


def test_stage2_terrain_and_warmstart() -> None:
    torch.manual_seed(7)
    t_eval = build_terrain("eval_stage2", device="cpu", scale=1.0)
    assert t_eval is not None and t_eval.terrain_dim == TERRAIN_DIM
    mesh = t_eval.to_trimesh()
    verts = torch.from_numpy(mesh.vertices.copy()).float()
    faces = torch.from_numpy(mesh.faces.copy()).long()
    sample_f = faces[:: max(len(faces) // 256, 1)]
    bary = torch.tensor([0.25, 0.35, 0.40], dtype=torch.float32)
    tri_pts = (
        bary[0] * verts[sample_f[:, 0]]
        + bary[1] * verts[sample_f[:, 1]]
        + bary[2] * verts[sample_f[:, 2]]
    )
    z_q = t_eval.height(tri_pts[:, :2])
    max_err = float((z_q - tri_pts[:, 2]).abs().max())
    assert max_err < 1e-5, f"heightfield/trimesh mismatch: {max_err}"

    xs = torch.linspace(2.0, 10.0, 200)
    lane0_xy = torch.stack((xs, torch.full_like(xs, -12.0)), dim=-1)
    h_raw = t_eval.height(lane0_xy)
    h_sm = t_eval.smooth_height(lane0_xy)
    assert float(h_raw.abs().max()) > 0.045
    assert float(h_sm.abs().max()) < 0.010, f"smooth_height should attenuate 2m wave, got {float(h_sm.abs().max())}"

    t_flat = HeightfieldTerrain(torch.zeros(32, 32).numpy(), -2.0, -2.0, 0.125, device="cpu")
    p0 = torch.tensor([[0.0, 0.0, 0.40]])
    R0 = torch.eye(3).unsqueeze(0)
    assert t_flat.relief(p0, R0).abs().max().item() == 0.0

    spec = build_spec(CANONICAL_JOINTS)
    default_q = default_joint_pos_for_names(CANONICAL_JOINTS, "cpu")
    cmd = CommandLib.eval_suite_stage2(0.40, "cpu")
    mdp1 = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg())
    mdp2 = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg(), terrain=t_eval)
    K, Hh, B = 10, 8, 8
    G = CMD_DIM * K

    wm1 = WorldModel(mdp1.inv_dim, spec.na, mdp1.xi_dim, mdp1.wm_out_dim, hidden=(128, 128), terrain_dim=0)
    pi1 = Policy(mdp1.obs_dim, spec.na, G, hist=Hh, enc_hidden=(64,), dec_hidden=(128, 64), scan_dim=0)
    cr1 = Critic(mdp1.inv_dim + mdp1.critic_extra + G, hidden=(64, 64))
    with torch.no_grad():
        wm1.net[-1].weight.normal_(0.0, 0.05)
        wm1.in_norm.mean.normal_(0.0, 0.2)
        wm1.in_norm.var.uniform_(0.5, 2.0)
        cr1.norm.mean.normal_(0.0, 0.2)
    ck1 = {"wm": wm1.state_dict(), "pi": pi1.state_dict(), "critic": cr1.state_dict()}

    for scan_dim in (0, TERRAIN_DIM):
        wm2 = WorldModel(mdp2.inv_dim, spec.na, mdp2.xi_dim, mdp2.wm_out_dim, hidden=(128, 128), terrain_dim=TERRAIN_DIM)
        pi2 = Policy(mdp2.obs_dim, spec.na, G, hist=Hh, enc_hidden=(64,), dec_hidden=(128, 64), scan_dim=scan_dim)
        cr2 = Critic(mdp2.inv_dim + mdp2.critic_extra + G + TERRAIN_DIM, hidden=(64, 64))
        load_warmstart(ck1, wm2, pi2, cr2)

        p = torch.stack((torch.linspace(1.5, 6.0, B), torch.full((B,), -12.0), torch.full((B,), 0.40)), dim=-1)
        hg = t_eval.height(p[:, :2])
        p_world = torch.stack((p[:, 0], p[:, 1], hg + 0.40), dim=-1)
        R = so3_exp(torch.randn(B, 3) * 0.1)
        v = torch.randn(B, 3) * 0.3
        w = torch.randn(B, 3) * 0.1
        q = mdp2.default_q_leg.unsqueeze(0).repeat(B, 1) + 0.03 * torch.randn(B, 12)
        qd = torch.randn(B, 16) * 0.5
        S1_flat = (p, R, v, w, q, qd)
        S2_world = (p_world, R, v, w, q, qd)
        a = torch.randn(B, 16) * 0.2
        xi_n = normalize_xi(torch.ones(B, mdp2.xi_dim))
        rel = t_eval.relief(p_world, R)
        assert float(rel.abs().max()) > 0.01

        S1_out = wm1.step(S1_flat, a, xi_n)
        S2_out = wm2.step(S2_world, a, xi_n, relief=rel, h_ground=hg)
        assert torch.allclose(S1_out[0][:, 2], S2_out[0][:, 2] - hg, atol=1e-5)
        assert torch.allclose(S1_out[4], S2_out[4], atol=1e-5)

        o_hist = mdp2.obs(S2_world, torch.zeros(B, 16)).unsqueeze(1).repeat(1, Hh, 1)
        f = torch.zeros(B, dtype=torch.long)
        g = cmd.goal(f, K)
        a1 = pi1(o_hist, g)
        a2 = pi2(o_hist, g, scan=rel if scan_dim > 0 else None)
        assert torch.allclose(a1, a2, atol=1e-6), (a1 - a2).abs().max()

        ab = torch.randn(B, 3) * 0.5
        c1 = cr1(torch.cat((mdp1.critic_features(S1_flat, f, xi_n, ab), g), dim=-1))
        c2 = cr2(torch.cat((mdp2.critic_features(S2_world, f, xi_n, ab, h_ground=hg, h_smooth=hg), g, rel), dim=-1))
        assert torch.allclose(c1, c2, atol=1e-5), (c1 - c2).abs().max()

    t_mix = build_terrain("mixed", device="cpu", scale=1.0, seed=0)
    assert t_mix is not None
    mdp_m = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg(w_track_ang=2.0, w_track_ang_sq=-1.2), terrain=t_mix)
    wm_m = WorldModel(mdp_m.inv_dim, spec.na, mdp_m.xi_dim, mdp_m.wm_out_dim, hidden=(128, 128), terrain_dim=TERRAIN_DIM)
    pi_m = Policy(mdp_m.obs_dim, spec.na, G, hist=Hh, enc_hidden=(64,), dec_hidden=(128, 64), scan_dim=TERRAIN_DIM)
    with torch.no_grad():
        wm_m.net[-1].weight.normal_(0.0, 0.05)
    S = S2_world
    o_hist = mdp_m.obs(S, torch.zeros(B, 16)).unsqueeze(1).repeat(1, Hh, 1)
    f = torch.zeros(B, dtype=torch.long)
    a_prev = torch.zeros(B, 16)
    r_tot = torch.zeros(B)
    for _ in range(4):
        rel = t_mix.relief(S[0], S[1])
        hg = t_mix.height(S[0][:, :2])
        a_cur = torch.clamp(pi_m(o_hist, cmd.goal(f, K), scan=rel), -spec.action_clip, spec.action_clip)
        S1 = mdp_m.sanitize(wm_m.step(S, a_cur, xi_n, relief=rel, h_ground=hg))
        r_step, _ = mdp_m.reward(S, S1, f + 1, a_cur, a_prev, terms=False)
        r_tot = r_tot + r_step
        o1 = mdp_m.obs(S1, a_cur)
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), dim=1)
        S, a_prev, f = S1, a_cur, f + 1
    (-r_tot.mean()).backward()
    scan_grad = float(pi_m.dec[0].weight.grad[:, -TERRAIN_DIM:].abs().sum().item())
    assert math.isfinite(scan_grad) and scan_grad > 0.0, f"bad scan_grad={scan_grad}"
    print(f"[PASS] stage2_terrain_and_warmstart (mesh_err={max_err:.2e}, scan_grad={scan_grad:.3e})")


def test_v22_latency_wm_and_action_acc() -> None:
    """Verify V2.2 mixed_v22 terrain, XI_DIM=8, prev-action latency WM gradients, action_acc, and sensor bias."""
    torch.manual_seed(22)
    t_v22 = build_terrain("mixed_v22", device="cpu", scale=1.0, seed=0)
    assert t_v22 is not None
    mesh = t_v22.to_trimesh()
    verts = torch.from_numpy(mesh.vertices.copy()).float()
    faces = torch.from_numpy(mesh.faces.copy()).long()
    sample_f = faces[:: max(len(faces) // 256, 1)]
    bary = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32)
    pts = bary[0] * verts[sample_f[:, 0]] + bary[1] * verts[sample_f[:, 1]] + bary[2] * verts[sample_f[:, 2]]
    err_v22 = float((t_v22.height(pts[:, :2]) - pts[:, 2]).abs().max())
    assert err_v22 < 1e-5, f"mixed_v22 mesh mismatch: {err_v22}"

    # Verify normalize_xi supports both 4-dim legacy and 8-dim V2.2
    xi4 = torch.tensor([[0.8, 0.0, 0.0, 0.0]])
    xi8 = torch.tensor([[0.8, 0.0, 0.0, 0.0, 1.0, 0.5, 1.0, 1.0]])
    assert normalize_xi(xi4).abs().max().item() < 1e-6
    assert normalize_xi(xi8).abs().max().item() < 1e-6

    spec = build_spec(CANONICAL_JOINTS)
    default_q = default_joint_pos_for_names(CANONICAL_JOINTS, "cpu")
    cmd = CommandLib.eval_suite(0.40, "cpu")
    mdp = MDP(spec, cmd, default_q=default_q, cfg=RewardCfg(w_action_rate=-0.15, w_action_acc=-0.08))
    assert mdp.xi_dim == 8

    # Sensor bias preserves unit gravity vector
    S0 = (
        torch.tensor([[0.0, 0.0, 0.40]]),
        torch.eye(3).unsqueeze(0),
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        mdp.default_q_leg.unsqueeze(0),
        torch.zeros(1, 16),
    )
    o = mdp.obs(S0, torch.zeros(1, 16))
    o_b = mdp.add_obs_bias(
        o.unsqueeze(1).repeat(1, 4, 1),
        q_bias=torch.full((1, 12), 0.02),
        g_bias=torch.tensor([[0.02, -0.02, 0.0]]),
        w_bias=torch.tensor([[0.05, 0.0, -0.03]]),
    )
    g_norm = o_b[..., 31:34].norm(dim=-1)
    assert torch.allclose(g_norm, torch.ones_like(g_norm), atol=1e-5), g_norm

    # Second-order action smoothness penalizes zig-zag far more than smooth linear ramp
    f0 = torch.tensor([0], dtype=torch.long)
    a_zig = torch.full((1, 16), 0.2)
    a_prev_zig = torch.full((1, 16), -0.2)
    a_prev2_zig = torch.full((1, 16), 0.2)
    _, _, t_zig = mdp.reward(S0, S0, f0, a_zig, a_prev_zig, a_prev2=a_prev2_zig, terms=True)

    a_lin = torch.full((1, 16), 0.2)
    a_prev_lin = torch.full((1, 16), 0.1)
    a_prev2_lin = torch.full((1, 16), 0.0)
    _, _, t_lin = mdp.reward(S0, S0, f0, a_lin, a_prev_lin, a_prev2=a_prev2_lin, terms=True)
    assert abs(float(t_lin["act_acc_pen"])) < 1e-6 and float(t_zig["act_acc_pen"]) < -0.01

    # L/R leg symmetry penalty penalizes scissor-leg FL/FR asymmetry much more than equal-L2 symmetric flex
    q_sym = mdp.default_q_leg.unsqueeze(0).clone()
    q_sym[0, mdp._fk_thigh[0]] += 0.20  # FL forward
    q_sym[0, mdp._fk_thigh[1]] += 0.20  # FR forward (symmetric)
    q_scis = mdp.default_q_leg.unsqueeze(0).clone()
    q_scis[0, mdp._fk_thigh[0]] += 0.20  # FL forward
    q_scis[0, mdp._fk_thigh[1]] -= 0.20  # FR backward (scissor!)
    S_sym = (S0[0], S0[1], S0[2], S0[3], q_sym, S0[5])
    S_scis = (S0[0], S0[1], S0[2], S0[3], q_scis, S0[5])
    r_sym, _, t_sym = mdp.reward(S0, S_sym, f0, torch.zeros(1, 16), torch.zeros(1, 16), terms=True)
    r_scis, _, t_scis = mdp.reward(S0, S_scis, f0, torch.zeros(1, 16), torch.zeros(1, 16), terms=True)
    assert float(t_sym["leg_sym_rms"]) < 1e-5 and float(t_scis["leg_sym_rms"]) > 0.15
    assert float(r_scis) < float(r_sym) - 1.5e-3, f"Scissor legs should be penalized more than symmetric flex: {r_scis} vs {r_sym}"

    # WorldModel(use_prev_action=True) propagates gradient from S2 back to a0 via a_prev
    wm = WorldModel(mdp.inv_dim, spec.na, mdp.xi_dim, mdp.wm_out_dim, hidden=(64, 64), use_prev_action=True)
    with torch.no_grad():
        wm.net[-1].weight.normal_(0.0, 0.05)
    a0 = torch.randn(1, 16, requires_grad=True)
    a1 = torch.randn(1, 16)
    S1 = wm.step(S0, a0, normalize_xi(xi8), a_prev=torch.zeros_like(a0))
    S2 = wm.step(tuple(t.detach() for t in S1), a1, normalize_xi(xi8), a_prev=a0)
    S2[0].sum().backward()
    assert a0.grad is not None and float(a0.grad.abs().sum()) > 1e-6
    print(f"[PASS] v22_latency_wm_and_action_acc (mesh_err={err_v22:.2e}, zig_pen={float(t_zig['act_acc_pen']):.4f})")


if __name__ == "__main__":
    test_rotations()
    test_back_acceleration_physics()
    test_command_lib()
    test_v21_anti_splay_and_wheel_fk()
    test_wm_bptt_and_buffer()
    test_stage2_terrain_and_warmstart()
    test_v22_latency_wm_and_action_acc()
    print("ALL CPU SELFTESTS PASSED.")
