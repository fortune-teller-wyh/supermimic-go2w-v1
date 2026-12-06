# SuperMimic-Go2W

Differentiable world-model + BPTT locomotion control (SuperMimic-style, **no PPO, no teacher, no mocap**) ported to the **Unitree Go2-W** four-wheeled-legged quadruped on **Isaac Sim 5.1 + Isaac Lab 2.3**, targeting **minimum center-of-mass / back-center acceleration** and **active leg suspension** on undulating terrain.

---

## Stage 2 Milestone (V2.1): Undulating-Terrain Active Suspension & Anti-Splay Alignment

Warm-started from Stage 1 via zero-weight input expansion (`load_warmstart`) and trained for 2,500 iterations (~2.5M env steps, 512 parallel envs, ~8.4 min per model on RTX 5090) on a 64×64 m C¹-blended mixed undulating heightfield (`flat`, `sine waves`, `random smooth rough`, `raised-cosine speed bumps`).

### Key Engineering Upgrades in V2.1

- **Official Go2-W URDF Audit & Per-Joint Actuator Alignment**: Verified byte-identical kinematics, inertia, collision geometry, and joint limits against [`unitree_ros/robots/go2w_description`](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2w_description). Split `cfg.actuators` into dedicated `hip`, `thigh`, `calf`, and `wheels` groups so `calf` receives its true official **`35.55 Nm` / `20.07 rad/s`** ceiling while `thigh`/`calf` retain compliant suspension PD (`KP=25, KD=0.5`) to keep vertical shock transmissibility low.
- **Physics-Based Anti-Splay Hip Control (Plan A)**: Go2-W wheel centers sit `0.1463 m` outboard of the hip roll axis (`0.0955 + 0.0508 m`), creating `~5.4 Nm` passive outward gravity torque per leg (causing `~12.4°` outward sag at `KP=25`). Pairing stiffer lateral hip PD (`KP_HIP=50, KD_HIP=1.2`), compact hip authority (`ACTION_SCALE_HIP=0.10`), strong hip posture/velocity penalties (`w_hip_pos=-8.0, w_hip_vel=-0.06`), and damped hip exploration noise holds all four legs cleanly vertical (`hip_dev_rms = 1.32°` overall; `0.76°–1.00°` on straight terrain lanes) without sacrificing 16-DoF turning flexibility.
- **Unified Heightfield & Active Suspension Target**: `HeightfieldTerrain` shares exact triangle-split barycentric queries `height(xy)` with PhysX `create_prim_from_mesh` (<`1e-5 m` error), a low-pass Gaussian mean elevation `smooth_height(xy)` (`sigma=0.80 m`) so the 12 leg joints absorb bumps while keeping the chassis flat, and a 7×5 (`35`-dim) heading-aligned local elevation scan `relief(p, R)`.
- **Regularizers & Deployment Tooling (inspired by [`go2w-supermimic`](https://github.com/uwvwko-zzz/go2w-supermimic))**:
  - Order-independent joint indexing (`spec.hip_local_idx`, `spec.leg_triplets`) resilient to PhysX breadth-first joint ordering.
  - Differentiable 4-wheel forward kinematics (`MDP.wheel_geometry()`, <`0.05 mm` touch-height error) + full body-scale terrain-gated wheel-lift suppression and flat-ground leg jitter suppression (`w_wheel_lift`, `w_rolling_leg_motion`), plus terrain-adaptive thigh/calf posture relaxation.
  - Soft joint position limit penalty (`0.9×` URDF limits) and zero-command standstill braking (`w_standstill`).
  - Standalone ONNX export (`tools/export_onnx.py`) with embedded `RunningNorm`, action clamping, JSON deployment metadata, and `onnxruntime` parity verification.

### Stage 2 V2.1 Quantitative Evaluation

#### 1. Undulating-Terrain 5-Scenario Suite (`terrain=eval_stage2`, 8 s each)

Scenarios: `sine_waves` (10 cm peak-to-peak, λ=2.0 m), `speed_bumps` (4× raised-cosine H=5.5 cm), `asym_moguls` (staggered L/R checkerboard moguls), `slalom_rough` (slalom over random smooth undulations), `pivot_and_bumps` (symmetric in-place ±1.2 rad/s pivot → speed bumps).

| Metric (5-Scenario Mean) | **V2.1 Scan (`policy_scan=1`)** | **V2.1 Blind (`policy_scan=0`)** |
| :--- | :---: | :---: |
| `vx_rmse` (m/s) | **`0.034`** | `0.055` |
| `wz_rmse` (rad/s) | **`0.069`** | `0.169` |
| `height_rmse` (m) | **`0.0074`** (7.4 mm) | `0.0111` (11.1 mm) |
| `tilt_rms_deg` (°) | **`1.49°`** | `1.82°` |
| `a_back_rms` (m/s²) | `0.915` | **`0.891`** |
| **`a_back_z_rms`** (m/s²) | `0.467` | **`0.441`** |
| **`a_back_p95`** (m/s²) | `1.67` | **`1.63`** |
| `a_back_err_rms` (m/s²) | `0.791` | **`0.782`** |
| **`hip_dev_rms_deg`** (°) | **`1.32°`** (max `6.26°`) | `2.59°` (max `13.14°`) |
| `wheel_lift` (mm) | `0.12 mm` | **`0.08 mm`** |
| Survival Rate | **`100%`** | **`100%`** |

Per-scenario breakdown for **V2.1 Scan**:

| Scenario | `vx_rmse` | `wz_rmse` | `tilt_rms` | `a_back_z_rms` | `a_back_p95` | `hip_dev_rms` (max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sine_waves` | `0.032` | `0.045` | `1.38°` | `0.498` | `1.67` | **`0.83°`** (`2.58°`) |
| `speed_bumps` | `0.035` | `0.055` | `1.61°` | `0.470` | `1.57` | **`0.76°`** (`2.51°`) |
| `asym_moguls` | `0.038` | `0.055` | `1.58°` | `0.434` | `1.59` | **`1.00°`** (`3.56°`) |
| `slalom_rough` | `0.029` | `0.091` | `1.49°` | `0.464` | `1.64` | `2.71°` (`6.26°`) |
| `pivot_and_bumps` | `0.038` | `0.099` | `1.38°` | `0.470` | `1.88` | `1.29°` (`4.28°`) |

#### 2. Flat-Ground Regression Suite (`terrain=flat`, Stage-1 5-Scenario Suite)

| Metric (5-Scenario Mean) | Stage 1 (`v0.1.0`) | **V2.1 Scan (Flat)** | **V2.1 Blind (Flat)** |
| :--- | :---: | :---: | :---: |
| `vx_rmse` (m/s) | `0.077` | `0.086` | `0.080` |
| `wz_rmse` (rad/s) | `0.258` | **`0.068`** (**-73.5%**) | `0.208` |
| `tilt_rms_deg` (°) | `1.62°` | **`1.13°`** (**-30.2%**) | `1.60°` |
| `a_back_z_rms` (m/s²) | `0.463` | `0.444` | **`0.438`** |
| `a_back_p95` (m/s²) | `2.096` | **`1.947`** | `1.994` |
| `hip_dev_rms_deg` (°) | — | **`1.66°`** | `2.56°` |
| Survival Rate | `100%` | **`100%`** | **`100%`** |

### Stage 2 V2.1 Keyframe Snapshots, Curves & Logs

| Speed Bumps (`hip_rms = 0.76°`) | Sine Waves (`hip_rms = 0.83°`) | Asymmetric Moguls (`hip_rms = 1.00°`) |
| :---: | :---: | :---: |
| ![Speed Bumps](eval_stage2_v21_scan/frames/speed_bumps.jpg) | ![Sine Waves](eval_stage2_v21_scan/frames/sine_waves.jpg) | ![Asym Moguls](eval_stage2_v21_scan/frames/asym_moguls.jpg) |

- Evaluation curves, videos & JSON metrics:
  - V2.1 Scan undulating: [`eval_stage2_v21_scan/eval_curves.png`](eval_stage2_v21_scan/eval_curves.png) | video: [`eval_stage2_v21_scan/eval_video.mp4`](eval_stage2_v21_scan/eval_video.mp4) | metrics: [`eval_stage2_v21_scan/eval_metrics.json`](eval_stage2_v21_scan/eval_metrics.json)
  - V2.1 Blind undulating: [`eval_stage2_v21_blind/eval_curves.png`](eval_stage2_v21_blind/eval_curves.png) | video: [`eval_stage2_v21_blind/eval_video.mp4`](eval_stage2_v21_blind/eval_video.mp4) | metrics: [`eval_stage2_v21_blind/eval_metrics.json`](eval_stage2_v21_blind/eval_metrics.json)
  - V2.1 Scan flat regression: [`eval_stage2_v21_scan_flat/eval_curves.png`](eval_stage2_v21_scan_flat/eval_curves.png) | metrics: [`eval_stage2_v21_scan_flat/eval_metrics.json`](eval_stage2_v21_scan_flat/eval_metrics.json)
  - V2.1 Blind flat regression: [`eval_stage2_v21_blind_flat/eval_curves.png`](eval_stage2_v21_blind_flat/eval_curves.png) | metrics: [`eval_stage2_v21_blind_flat/eval_metrics.json`](eval_stage2_v21_blind_flat/eval_metrics.json)
- Training logs & hyperparameters:
  - V2.1 Scan: [`logs/stage2_v21_scan/train_log.csv`](logs/stage2_v21_scan/train_log.csv) | [`logs/stage2_v21_scan/args.json`](logs/stage2_v21_scan/args.json)
  - V2.1 Blind: [`logs/stage2_v21_blind/train_log.csv`](logs/stage2_v21_blind/train_log.csv) | [`logs/stage2_v21_blind/args.json`](logs/stage2_v21_blind/args.json)
- Stage 2 V2.1 checkpoints & ONNX exports (`stage2_v21_{scan,blind}_ckpt_002500.{pt,onnx,json}`): available in **GitHub Releases (`v0.2.1-stage2`)**.

![SuperMimic Go2-W Stage 2 V2.1 Scan Evaluation Curves](eval_stage2_v21_scan/eval_curves.png)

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

### Stage 1 Evaluation Curves & Videos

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
│   ├── rotations.py        # Batched SO(3) math (wxyz quat, so3_exp/log, yaw_mat, 6D rot)
│   ├── spec.py             # Go2-W RobotSpec (official URDF limits, per-joint PD/scales, r_back)
│   ├── terrain.py          # Unified HeightfieldTerrain (exact barycentric height, smooth_height, 7x5 relief)
│   ├── command.py          # Smooth cosine-ramp & sine CommandLib + centripetal acc_ref + Stage 1/2 eval suites
│   ├── mdp.py              # Analytic differentiable MDP (back-center accel/jerk, anti-splay, 4-wheel FK)
│   ├── networks.py         # WorldModel (SiLU+LN), Goal-Conditioned History Policy (+scan), Critic, load_warmstart
│   ├── buffer.py           # GPU ring ReplayBuffer + RareWindowArchive
│   ├── env.py              # Isaac Lab 2.3 Go2-W wrapper (200 Hz split hip/thigh/calf DCMotor + wheels)
│   └── train.py            # SuperMimic Alg. A.1 loop + structured OU explore + collapse guard
├── tools/
│   ├── selftest_cpu.py     # Pure-CPU unit, FK, warm-start & BPTT gradient verification
│   ├── calibrate.py        # Go2-W geometry, standing height & wheel traction check
│   ├── eval_video.py       # 5-scenario flat/undulating eval, curves & headless Replicator MP4 capture
│   ├── compare_stage2.py   # Multi-run Stage-2 summary table, bar plots & 2x2 tiled video generator
│   ├── export_onnx.py      # Standalone Policy -> ONNX + JSON metadata exporter with ORT parity check
│   ├── run_stage2_v21.sh   # End-to-end Stage 2 V2.1 Scan + Blind training/eval/ONNX script
│   └── isaac-vkclamp/      # Vulkan implicit layer fixing Isaac Sim 5.1 headless RTX on Driver 595+
├── eval_stage2_v21_scan/       # Stage 2 V2.1 Scan undulating metrics, curves, keyframes & MP4
├── eval_stage2_v21_blind/      # Stage 2 V2.1 Blind undulating metrics, curves & MP4
├── eval_stage2_v21_scan_flat/  # Stage 2 V2.1 Scan flat-ground regression metrics & curves
├── eval_stage2_v21_blind_flat/ # Stage 2 V2.1 Blind flat-ground regression metrics & curves
├── eval_stage1_v2/             # Stage 1 SuperMimic metrics, plots, and MP4
├── eval_baseline_openloop/     # Stage 1 open-loop baseline metrics, plots, and MP4
├── logs/stage2_v21_scan/       # Stage 2 V2.1 Scan args.json & train_log.csv
├── logs/stage2_v21_blind/      # Stage 2 V2.1 Blind args.json & train_log.csv
└── logs/stage1_flat_v2/        # Stage 1 args.json & train_log.csv
```

---

## Quick Start

Requires an existing **Isaac Sim 5.1 + Isaac Lab 2.3 + `robot_lab`** environment (Python 3.11, PyTorch 2.7+cu128).

```bash
# 1. Pure-CPU numerical, FK, warm-start & BPTT gradient self-test (no Isaac Sim required)
python tools/selftest_cpu.py

# 2. Isaac Sim geometry & wheel traction sanity check
python tools/calibrate.py --headless --num_envs 16

# 3. Stage 1 flat-ground training from scratch (512 envs, ~3.5 GB VRAM)
python supermimic_go2w/train.py \
  --headless --num_envs 512 --iterations 2000 --buffer_steps 800 \
  --utd 0.5 --horizon 16 --wm_batches 3 --wm_only_iters 200 \
  --actor_ramp_iters 200 --lr_decay_iters 2000 --compile 1 \
  --log_dir logs/stage1_flat_run

# 4. Stage 2 V2.1 undulating-terrain active suspension (Scan + Blind + Eval + ONNX)
bash tools/run_stage2_v21.sh

# 5. Evaluate a checkpoint on undulating terrain with headless MP4 capture
python tools/eval_video.py \
  --headless --enable_cameras --terrain eval_stage2 --video 1 \
  --label "Stage-2 V2.1 Scan" \
  --ckpt logs/stage2_v21_scan/ckpt_002500.pt \
  --out_dir eval_stage2_v21_scan

# 6. Export trained policy to standalone ONNX + deployment JSON
python tools/export_onnx.py --ckpt logs/stage2_v21_scan/ckpt_002500.pt
```

---

## RTX 5090 + NVIDIA Driver 595+ Headless Rendering Fix

On NVIDIA Driver 595.x (`595.99.02`) + RTX 5090, Isaac Sim 5.1 headless rendering / camera capture hits two driver bugs (`librtx.scenedb.plugin.so` SIGSEGV from `maxMemoryAllocationSize == UINT64_MAX`, and `libnvidia-gpucomp.so` SIGILL `ud2` in LLVM GlobalISel on `load <128 x i1>`).

[`tools/isaac-vkclamp/`](tools/isaac-vkclamp/) contains a self-contained Vulkan implicit layer (`clamp_layer.c` + `install_clamp_layer.sh`) that resolves both issues cleanly at runtime without modifying Isaac Sim binaries. See [`tools/isaac-vkclamp/README.md`](tools/isaac-vkclamp/README.md) for build & usage instructions.

---

## Roadmap

- [x] **Stage 1**: Flat-ground variable velocity & steering with smooth back-center acceleration minimization (`v0.1.0-stage1`).
- [x] **Stage 2 (V2.1)**: Undulating-terrain active suspension (`HeightfieldTerrain` + `smooth_height` + 7×5 `relief`), official Go2-W URDF actuator alignment, Plan A anti-splay hip control, differentiable 4-wheel FK regularizers, and ONNX export (`v0.2.1-stage2`).
- [ ] **Stage 3**: Onboard RGB-D visual servoing and whole-body 6-DoF pose control.

## Acknowledgments

Architecture inspired by [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic), [RadiantForever/supermimic_wheelbipe](https://github.com/RadiantForever/supermimic_wheelbipe), [Zhengtianjin/go2-supermimic](https://github.com/Zhengtianjin/go2-supermimic), and [uwvwko-zzz/go2w-supermimic](https://github.com/uwvwko-zzz/go2w-supermimic), using Go2-W URDF & assets from [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) and [fan-ziqi/robot_lab](https://github.com/fan-ziqi/robot_lab).
