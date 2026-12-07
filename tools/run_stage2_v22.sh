#!/usr/bin/env bash
# End-to-end Stage 2 V2.2 Smooth & Sim2Real Blind training, evaluation, stress-test & ONNX export.
# Requires an active Isaac Sim 5.1 + Isaac Lab 2.3 + robot_lab Python environment.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

echo "=== [Stage 2 V2.2] Step 1: Pure-CPU self-test ==="
python tools/selftest_cpu.py

echo "=== [Stage 2 V2.2] Step 2: Train V2.2 Blind (Smooth + Full Sim2Real DR, 7000 iters, 1024 envs) ==="
python supermimic_go2w/train.py \
  --headless --num_envs 1024 --iterations 7000 --buffer_steps 800 \
  --utd 0.5 --horizon 16 --wm_batches 3 --wm_only_iters 300 \
  --actor_ramp_iters 250 --lr_decay_iters 7000 --env_spacing 1.5 \
  --terrain mixed_v22 --terrain_scale 1.0 --terrain_sigma_smooth 0.80 \
  --policy_scan 0 --dr 1 \
  --friction_range 0.45 1.15 --mass_range -0.5 2.5 --com_z_range -0.015 0.035 \
  --delay_substeps_max 3 --kp_range 0.88 1.12 --kd_range 0.85 1.15 \
  --push_prob 0.004 --push_vel 0.35 \
  --q_bias_max 0.025 --g_bias_max 0.020 --w_bias_max 0.04 \
  --const_goal_frac 0.25 \
  --kp_hip 40.0 --kd_hip 1.2 --use_armature 1 --use_prev_action 1 \
  --hip_action_scale 0.10 --w_track_ang 2.5 --w_track_ang_sq -1.6 \
  --w_leg_pos -0.35 --w_leg_sym -0.60 --w_hip_pos -8.0 --w_hip_vel -0.06 \
  --w_back_acc_z -1.20 --w_smooth_acc_exp 2.0 --sigma_smooth_acc 1.2 \
  --w_back_jerk -0.0002 --w_orient_sq -3.5 \
  --w_action_rate -0.06 --w_action_acc -0.025 --w_joint_torque -0.00005 \
  --w_dof_limits -1.5 --w_standstill -1.5 \
  --w_wheel_lift -0.25 --w_rolling_leg_motion -0.005 \
  --amp bf16 --compile 0 \
  --log_dir logs/stage2_v22_blind

CKPT="logs/stage2_v22_blind/ckpt_007000.pt"

echo "=== [Stage 2 V2.2] Step 3: Evaluate V2.2 Blind (undulating + flat + clear MP4) ==="
python tools/eval_video.py --headless --enable_cameras --terrain eval_stage2 --video 1 \
  --label "Stage-2 V2.2 Blind" \
  --ckpt "${CKPT}" --out_dir eval_stage2_v22_blind
python tools/eval_video.py --headless --terrain flat --video 0 \
  --label "Stage-2 V2.2 Blind (Flat)" \
  --ckpt "${CKPT}" --out_dir eval_stage2_v22_blind_flat

echo "=== [Stage 2 V2.2] Step 4: Sim2Real Stress Diagnostic (scale=1.0 & scale=1.5) ==="
python tools/diag_sim2real.py --headless --terrain eval_stage2 --terrain_scale 1.0 \
  --ckpt "${CKPT}" --out_json eval_stage2_v22_blind/diag_sim2real.json
python tools/diag_sim2real.py --headless --terrain eval_stage2 --terrain_scale 1.5 \
  --ckpt "${CKPT}" --out_json eval_stage2_v22_blind/diag_sim2real_s15.json

echo "=== [Stage 2 V2.2] Step 5: Export standalone ONNX + deployment JSON ==="
python tools/export_onnx.py --ckpt "${CKPT}"

echo "=== [Stage 2 V2.2] Step 6: Extract clear video keyframes ==="
python - << 'PY'
import os, cv2
vid = "eval_stage2_v22_blind/eval_video.mp4"
out_dir = "eval_stage2_v22_blind/frames"
os.makedirs(out_dir, exist_ok=True)
cap = cv2.VideoCapture(vid)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
for name, idx in [("sine_waves", 95), ("speed_bumps", 295), ("asym_moguls", 495), ("pivot_and_bumps", 920)]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx, max(n - 1, 0)))
    ok, frame = cap.read()
    if ok:
        cv2.imwrite(os.path.join(out_dir, f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
cap.release()
print(f"[frames] extracted keyframes from {n} frames")
PY

echo "=== STAGE_B_V22_ALL_DONE ==="
