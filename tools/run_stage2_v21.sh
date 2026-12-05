#!/usr/bin/env bash
# End-to-end Stage 2 V2.1 training, evaluation, and ONNX export pipeline for SuperMimic-Go2W.
# Requires an active Isaac Sim 5.1 + Isaac Lab 2.3 + robot_lab Python environment.
#
# Usage:
#   bash tools/run_stage2_v21.sh
#   INIT_CKPT=/path/to/stage1_ckpt.pt bash tools/run_stage2_v21.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

INIT_CKPT="${INIT_CKPT:-logs/stage1_flat_v2/ckpt_002000.pt}"
if [[ ! -f "${INIT_CKPT}" ]]; then
  echo "[error] Stage-1 warm-start checkpoint not found: ${INIT_CKPT}" >&2
  echo "        Download ckpt_002000.pt from GitHub Releases (v0.1.0-stage1) or set INIT_CKPT=..." >&2
  exit 1
fi

echo "=== [Stage 2 V2.1] Step 1: Pure-CPU self-test ==="
python tools/selftest_cpu.py

COMMON_ARGS=(
  --headless --num_envs 512 --iterations 2500 --buffer_steps 1000
  --utd 0.5 --horizon 16 --wm_batches 3 --wm_only_iters 200
  --actor_ramp_iters 150 --lr_decay_iters 2500 --env_spacing 1.5
  --init_from "${INIT_CKPT}"
  --terrain mixed --terrain_scale 1.0 --terrain_sigma_smooth 0.80
  --hip_action_scale 0.10 --w_track_ang 2.0 --w_track_ang_sq -1.2
  --w_leg_pos -0.08 --w_hip_pos -8.0 --w_hip_vel -0.06
  --w_back_acc_z -0.55 --w_orient_sq -3.5
  --w_dof_limits -1.5 --w_standstill -1.5
  --w_wheel_lift -0.25 --w_rolling_leg_motion -0.005
  --amp bf16 --compile 0
)

echo "=== [Stage 2 V2.1] Step 2: Train Scan policy (with 7x5 height scan) ==="
python supermimic_go2w/train.py "${COMMON_ARGS[@]}" --policy_scan 1 --log_dir logs/stage2_v21_scan

echo "=== [Stage 2 V2.1] Step 3: Evaluate Scan policy (undulating + flat) & export ONNX ==="
python tools/eval_video.py --headless --enable_cameras --terrain eval_stage2 --video 1 \
  --label "Stage-2 V2.1 Scan" \
  --ckpt logs/stage2_v21_scan/ckpt_002500.pt --out_dir eval_stage2_v21_scan
python tools/eval_video.py --headless --terrain flat --video 0 \
  --ckpt logs/stage2_v21_scan/ckpt_002500.pt --out_dir eval_stage2_v21_scan_flat
python tools/export_onnx.py --ckpt logs/stage2_v21_scan/ckpt_002500.pt

echo "=== [Stage 2 V2.1] Step 4: Train Blind policy (proprioception only) ==="
python supermimic_go2w/train.py "${COMMON_ARGS[@]}" --policy_scan 0 --log_dir logs/stage2_v21_blind

echo "=== [Stage 2 V2.1] Step 5: Evaluate Blind policy (undulating + flat) & export ONNX ==="
python tools/eval_video.py --headless --enable_cameras --terrain eval_stage2 --video 1 \
  --label "Stage-2 V2.1 Blind" \
  --ckpt logs/stage2_v21_blind/ckpt_002500.pt --out_dir eval_stage2_v21_blind
python tools/eval_video.py --headless --terrain flat --video 0 \
  --ckpt logs/stage2_v21_blind/ckpt_002500.pt --out_dir eval_stage2_v21_blind_flat
python tools/export_onnx.py --ckpt logs/stage2_v21_blind/ckpt_002500.pt

echo "=== [Stage 2 V2.1] Done ==="
