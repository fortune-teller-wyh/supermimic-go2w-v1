# SuperMimic-Go2W

Differentiable world-model + BPTT locomotion control (SuperMimic-style, **no PPO, no teacher, no mocap**) ported to the **Unitree Go2-W** four-wheeled-legged quadruped on **Isaac Sim 5.1 + Isaac Lab 2.3**, targeting **minimum center-of-mass / back-center acceleration** during motion.

---

## Stage 1 Milestone: Flat-Ground Variable Velocity & Steering

Trained from scratch for 2,000 iterations (~2.0M env steps, 512 parallel envs, ~24.5 min on RTX 5090) with:
- **Wheeled-legged state separation**: excludes unbounded continuous wheel angles from position state (`q_leg = 12`, `qd_all = 16`, total state dim `41`), matching `UNITREE_GO2W_CFG` (12 `DCMotor` leg joints + 4 velocity-controlled wheel joints).
- **Analytic differentiable back-center acceleration & jerk objective**:
  $$a_{\text{back}} = a_{\text{base}} + \alpha \times r_{\text{back}} + \omega \times (\omega \times r_{\text{back}}), \quad r_{\text{back}} = [0, 0, 0.06]^T\text{ m}$$
  paired with physically consistent heading-frame smooth reference acceleration (including centripetal coupling $a_{y,\text{ref}} = \dot{v}_y + v_x \omega_z$) and 16-step BPTT through the world model.
- **Zero-teacher stabilization**: structured common-mode + differential OU wheel exploration during world-model warmup, prioritized high-acceleration / termination `RareWindowArchive`, actor LR ramp, and collapse-guard rollback.

### Quantitative Evaluation (5-Scenario Suite, 8 s each)

Scenarios: `accel_brake` (`0 → +1.2 → 0 → -1.0 m/s`), `brisk_step` (0.25 s rapid step & brake), `slalom_turn` (`0.8 m/s` + sinusoidal yaw `±1.0 rad/s`), `sine_speed` (continuous sine speed + yaw), `pivot_and_go` (in-place yaw `±1.2 rad/s` + forward launch).

| Metric (5-Scenario Mean) | Open-Loop Rigid-Leg Baseline | **SuperMimic Go2-W (`v0.1.0-stage1`)** | Improvement |
| :--- | :---: | :---: | :---: |
| `vx_rmse` (m/s) | `0.398` | **`0.077`** | **-80.6% (5.1×)** |
| `wz_rmse` (rad/s) | `0.457` | **`0.258`** | **-43.5%** |
| `height_rmse` (m) | `0.114` | **`0.0058`** (5.8 mm) | **-94.9% (19.6×)** |
| `tilt_rms_deg` (°) | `21.44°` | **`1.62°`** | **-92.4% (13.2×)** |
| `a_back_rms` (m/s²) | `2.262` | **`1.134`** | **-49.9%** |
| **`a_back_z_rms`** (m/s²) | `1.546` | **`0.463`** | **-70.0% (3.3×)** |
| **`a_back_err_rms`** (m/s²) | `2.271` | **`0.848`** | **-62.6%** |
| `a_back_p95` (m/s²) | `3.967` | **`2.096`** | **-47.2%** |
| Survival Rate | `100%` | **`100%`** | — |

### Evaluation Curves & Videos

- SuperMimic curves: [`eval_stage1_v2/eval_curves.png`](eval_stage1_v2/eval_curves.png) | video: [`eval_stage1_v2/eval_video.mp4`](eval_stage1_v2/eval_video.mp4) | metrics: [`eval_stage1_v2/eval_metrics.json`](eval_stage1_v2/eval_metrics.json)
- Open-loop baseline curves: [`eval_baseline_openloop/eval_curves.png`](eval_baseline_openloop/eval_curves.png) | video: [`eval_baseline_openloop/eval_video.mp4`](eval_baseline_openloop/eval_video.mp4) | metrics: [`eval_baseline_openloop/eval_metrics.json`](eval_baseline_openloop/eval_metrics.json)
- Training log: [`logs/stage1_flat_v2/train_log.csv`](logs/stage1_flat_v2/train_log.csv)
- Stage 1 checkpoint (`ckpt_002000.pt`, 15 MB): available in **GitHub Releases (`v0.1.0-stage1`)**.

![SuperMimic Go2-W Stage 1 Evaluation Curves](eval_stage1_v2/eval_curves.png)

---

## Repository Layout

```text
supermimic_go2w/
├── supermimic_go2w/
│   ├── rotations.py      # Batched SO(3) math (wxyz quat, so3_exp/log, yaw_mat, 6D rot)
│   ├── spec.py           # Go2-W RobotSpec (12 leg + 4 wheel split, scales, r_back)
│   ├── command.py        # Smooth cosine-ramp & sine CommandLib + centripetal acc_ref
│   ├── mdp.py            # Analytic differentiable MDP (back-center accel & jerk)
│   ├── networks.py       # WorldModel (SiLU+LN), Goal-Conditioned History Policy, Critic
│   ├── buffer.py         # GPU ring ReplayBuffer + RareWindowArchive
│   ├── env.py            # Isaac Lab 2.3 Go2-W wrapper (200 Hz DCMotor substeps)
│   └── train.py          # SuperMimic Alg. A.1 loop + OU explore + collapse guard
├── tools/
│   ├── selftest_cpu.py   # Pure-CPU unit & BPTT gradient verification
│   ├── calibrate.py      # Go2-W geometry, standing height & wheel traction check
│   ├── eval_video.py     # 5-scenario eval, plots & headless Replicator MP4 capture
│   └── isaac-vkclamp/    # Vulkan implicit layer fixing Isaac Sim 5.1 headless RTX on Driver 595+
├── eval_stage1_v2/       # Stage 1 SuperMimic metrics, plots, and MP4
├── eval_baseline_openloop/
└── logs/stage1_flat_v2/  # Stage 1 args.json & train_log.csv
```

---

## Quick Start

Requires an existing **Isaac Sim 5.1 + Isaac Lab 2.3 + `robot_lab`** environment (Python 3.11, PyTorch 2.7+cu128).

```bash
# 1. Pure-CPU numerical & BPTT gradient self-test (no Isaac Sim required)
python tools/selftest_cpu.py

# 2. Isaac Sim geometry & wheel traction sanity check
python tools/calibrate.py --headless --num_envs 16

# 3. Stage 1 flat-ground training (512 envs, ~3.5 GB VRAM)
python supermimic_go2w/train.py \
  --headless --num_envs 512 --iterations 2000 --buffer_steps 800 \
  --utd 0.5 --horizon 16 --wm_batches 3 --wm_only_iters 200 \
  --actor_ramp_iters 200 --lr_decay_iters 2000 --compile 1 \
  --log_dir logs/stage1_flat_run

# 4. Deterministic evaluation + curves + headless MP4 video
python tools/eval_video.py \
  --headless --enable_cameras \
  --ckpt ckpt_002000.pt \
  --out_dir eval_out
```

---

## RTX 5090 + NVIDIA Driver 595+ Headless Rendering Fix

On NVIDIA Driver 595.x (`595.99.02`) + RTX 5090, Isaac Sim 5.1 headless rendering / camera capture hits two driver bugs (`librtx.scenedb.plugin.so` SIGSEGV from `maxMemoryAllocationSize == UINT64_MAX`, and `libnvidia-gpucomp.so` SIGILL `ud2` in LLVM GlobalISel on `load <128 x i1>`).

[`tools/isaac-vkclamp/`](tools/isaac-vkclamp/) contains a self-contained Vulkan implicit layer (`clamp_layer.c` + `install_clamp_layer.sh`) that resolves both issues cleanly at runtime without modifying Isaac Sim binaries. See [`tools/isaac-vkclamp/README.md`](tools/isaac-vkclamp/README.md) for build & usage instructions.

---

## Roadmap

- [x] **Stage 1**: Flat-ground variable velocity & steering with smooth back-center acceleration minimization.
- [ ] **Stage 2**: Wave / bumpy terrain + local terrain height relief input (`relief`) for active 12-leg suspension decoupling and tighter yaw tracking.
- [ ] **Stage 3**: Onboard RGB-D visual servoing and whole-body pose control.

## Acknowledgments

Architecture inspired by [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic), [RadiantForever/supermimic_wheelbipe](https://github.com/RadiantForever/supermimic_wheelbipe), and [Zhengtianjin/go2-supermimic](https://github.com/Zhengtianjin/go2-supermimic), using Go2-W assets from [fan-ziqi/robot_lab](https://github.com/fan-ziqi/robot_lab).
