# SPDX-License-Identifier: MIT
"""Export a trained SuperMimic Go2-W Policy checkpoint (.pt) to standalone ONNX + JSON metadata."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from supermimic_go2w.command import CMD_DIM  # noqa: E402
from supermimic_go2w.networks import Policy  # noqa: E402
from supermimic_go2w.terrain import TERRAIN_DIM  # noqa: E402


class _ExportWrapper(torch.nn.Module):
    def __init__(self, pi: Policy, action_clip: float):
        super().__init__()
        self.pi = pi
        self.action_clip = float(action_clip)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, scan: torch.Tensor | None = None) -> torch.Tensor:
        return torch.clamp(self.pi(obs_hist, goal, scan=scan), -self.action_clip, self.action_clip)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SuperMimic Go2-W policy to ONNX")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pt)")
    parser.add_argument("--out", type=str, default=None, help="Output .onnx path (default: replace .pt with .onnx)")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    meta = ck.get("args", {})
    spec = ck.get("spec", {})
    K = int(meta.get("goal_frames", 10))
    Hh = int(meta.get("hist", 8))
    scan_dim = int(ck.get("scan_dim", TERRAIN_DIM if int(meta.get("policy_scan", 0)) else 0))
    obs_dim = int(ck["pi"]["obs_norm.mean"].shape[0])
    goal_dim = int(ck["pi"]["goal_norm.mean"].shape[0])
    dec_w_keys = [
        (int(k.split(".")[1]), k)
        for k in ck["pi"].keys()
        if k.startswith("dec.") and k.endswith(".weight") and k.split(".")[1].isdigit()
    ]
    if dec_w_keys:
        act_dim = int(ck["pi"][max(dec_w_keys)[1]].shape[0])
    elif "leg_idx" in spec and "wheel_idx" in spec:
        act_dim = len(spec["leg_idx"]) + len(spec["wheel_idx"])
    else:
        act_dim = 16
    action_clip = float(spec.get("action_clip", 3.0))

    pi = Policy(obs_dim, act_dim, goal_dim, hist=Hh, scan_dim=scan_dim)
    pi.load_state_dict(ck["pi"])
    pi.eval()

    out_onnx = args.out or os.path.splitext(args.ckpt)[0] + ".onnx"
    out_json = os.path.splitext(out_onnx)[0] + ".json"
    os.makedirs(os.path.dirname(os.path.abspath(out_onnx)), exist_ok=True)

    obs_dummy = torch.zeros(1, Hh, obs_dim)
    goal_dummy = torch.zeros(1, goal_dim)
    wrapper = _ExportWrapper(pi, action_clip=action_clip)
    wrapper.eval()

    if scan_dim > 0:
        scan_dummy = torch.zeros(1, scan_dim)
        inputs = (obs_dummy, goal_dummy, scan_dummy)
        input_names = ["obs_hist", "goal", "scan"]
        dynamic_axes = {"obs_hist": {0: "batch"}, "goal": {0: "batch"}, "scan": {0: "batch"}, "action": {0: "batch"}}
    else:
        inputs = (obs_dummy, goal_dummy)
        input_names = ["obs_hist", "goal"]
        dynamic_axes = {"obs_hist": {0: "batch"}, "goal": {0: "batch"}, "action": {0: "batch"}}

    torch.onnx.export(
        wrapper,
        inputs,
        out_onnx,
        input_names=input_names,
        output_names=["action"],
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        dynamo=False,
    )

    deploy_meta = {
        "source_ckpt": os.path.abspath(args.ckpt),
        "iteration": int(ck.get("iteration", 0)),
        "obs_dim": obs_dim,
        "obs_layout": ["q_leg_rel(12)", "qd_leg(12)", "qd_wheel(4)", "w_b(3)", "g_b(3)", "a_prev(16)"],
        "goal_dim": goal_dim,
        "goal_frames": K,
        "cmd_dim": CMD_DIM,
        "cmd_layout": ["vx_cmd", "vy_cmd", "wz_cmd", "h_cmd"],
        "hist": Hh,
        "scan_dim": scan_dim,
        "act_dim": act_dim,
        "z_stand": float(ck.get("z_stand", 0.40)),
        "use_armature": bool(ck.get("use_armature", False)),
        "default_q": ck["default_q"].tolist() if "default_q" in ck else None,
        "spec": spec,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(deploy_meta, f, indent=2)

    print(f"[export] ONNX saved: {out_onnx} ({os.path.getsize(out_onnx) / 1024:.1f} KB)")
    print(f"[export] Meta saved: {out_json}")

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(out_onnx, providers=["CPUExecutionProvider"])
        feed = {"obs_hist": obs_dummy.numpy(), "goal": goal_dummy.numpy()}
        if scan_dim > 0:
            feed["scan"] = scan_dummy.numpy()
        ort_out = sess.run(["action"], feed)[0]
        with torch.no_grad():
            pt_out = wrapper(*inputs).numpy()
        diff = float(abs(ort_out - pt_out).max())
        print(f"[export] ONNXRuntime parity max_diff = {diff:.2e}")
        assert diff < 1e-4, f"ONNX parity mismatch: {diff}"
    except ImportError:
        print("[export] onnxruntime not installed; skipped runtime parity check.")


if __name__ == "__main__":
    main()
