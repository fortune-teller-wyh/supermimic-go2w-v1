# SuperMimic-Go2W

Differentiable world-model + BPTT locomotion control (SuperMimic-style, **no PPO, no teacher, no mocap**) ported to the **Unitree Go2-W** four-wheeled-legged quadruped on **Isaac Sim 5.1 + Isaac Lab 2.3**, targeting **minimum center-of-mass / back-center acceleration** and **active leg suspension** on undulating terrain.

---

## Stage 2 Milestone (V2.2 Blind): Sim2Real Domain Randomization, Symmetric Stance & High-Contrast Rendering

Trained from scratch for 7,000 iterations (~7.17M env steps, 1,024 parallel envs, ~27 min on RTX 5090) as a **pure proprioceptive blind** controller (`policy_scan=0`, zero exteroceptive sensors required on hardware) targeting smooth back-center acceleration and Sim2Real transfer on a real Unitree Go2-W.

### Key Engineering Upgrades in V2.2

- **High-Contrast Terrain Rendering & Lighting (Zero Physics Change)**: Calibrated `HeightfieldTerrain.to_trimesh()` linear vertex colors (`primvars:displayColor` bound via matte `UsdPreviewSurface`, `roughness=0.88`) with dark-slate flats, cool steel-blue troughs, warm terracotta crests, 2 cm contour bands, crisp `0.5 m / 1.0 m` grid lines, soft slate sky `DomeLight(420)`, and 32°-elevation cross-lit `DistantLight(2200)` (`mesh_err = 0.00e+00`).
- **Full Sim2Real Domain Randomization & 8-Dim Privileged Context (`XI_DIM=8`)**:
  - Per-env friction randomization `μ ∈ [0.45, 1.15]` with PhysX `combine_mode="min"` (preventing high ground friction from masking slippery tires).
  - Per-env base payload randomization `Δm ∈ [-0.5, +2.5] kg` with proportional inertia tensor scaling and asymmetric vertical CoM shift `Δz_com ∈ [-1.5, +3.5] cm`.
  - Per-env actuator PD gain randomization (`kp × [0.88, 1.12]`, `kd × [0.85, 1.15]`, lateral hip PD tuned to `KP_HIP=40, KD_HIP=1.2`).
  - Per-episode vectorized sub-step control latency randomization (`0 / 5 / 10 / 15 ms`, matching real Go2-W SDK2 + ONNX loop latency), paired with `WorldModel(use_prev_action=True)` so 16-step BPTT differentiates through sub-step actuator lag accurately.
  - Per-episode constant sensor zero-biases (`q_bias ±0.025 rad`, `g_bias ±0.020`, `w_bias ±0.04 rad/s`), random planar push impulses (`p=0.004`, `±0.35 m/s`, masked from WM transition windows via `done | pushed`), and 25% zero-order-hold constant-horizon goals (`const_goal_frac=0.25`) for real-time joystick control.
- **Terrain-Gated L/R Leg Symmetry & Second-Order Smoothness**: Added `w_leg_sym = -0.60` (automatically relaxed up to 80% when left/right wheel ground heights differ on asymmetric moguls) + `w_leg_pos = -0.35` to eliminate asymmetric "scissor-leg" postures while preserving independent bump absorption, plus 2nd-order action acceleration penalty `w_action_acc = -0.025` (`||a_t - 2a_{t-1} + a_{t-2}||^2`).
- **Expanded `mixed_v22` Terrain & Official Faceted-Wheel Physics Finding**: Added `6.5°–11°` slopes and `9.5 cm` speed bumps (`mixed_v22`). Diagnostic FFT + 2×2 ablations revealed that the official Go2-W URDF uses faceted DAE wheel meshes (`left_wheel.dae` / `right_wheel.dae`), producing a `20–25 Hz` passive rolling buzz (`0.577 m/s²` open-loop on flat ground) that large synthetic `armature (0.01–0.02)` amplifies into chassis ringing (`>1.1 m/s²`); keeping `armature=0.0` with light bearing friction (`0.01` leg / `0.005` wheel) preserves compliant suspension.
- **Zero-Retrain Sim2Real Diagnostic Tool & Deployment Export**: Added [`tools/diag_sim2real.py`](tools/diag_sim2real.py) (8 stress conditions + 3-band `a_back_z` PSD + peak torque utilization + deterministic WM parity) and enriched [`tools/export_onnx.py`](tools/export_onnx.py) JSON metadata (`obs_layout`, `cmd_layout`, wheel scales/damping/limits).

### Stage 2 V2.2 Blind Quantitative Evaluation

#### 1. Undulating & Flat Evaluation Comparison (`eval_stage2` & `flat`, 5 scenarios × 8 s)

| Metric (5-Scenario Mean) | V2.1 Blind (`eval_stage2`) | V2.1 Scan (`eval_stage2`) | **V2.2 Blind (`eval_stage2`)** | **V2.2 Blind (`flat`)** |
| :--- | :---: | :---: | :---: | :---: |
| `vx_rmse` (m/s) | `0.055` | **`0.034`** | `0.069` | `0.115` |
| **`wz_rmse`** (rad/s) | `0.169` | `0.069` | **`0.055`** (**-67%** vs V2.1 Blind) | **`0.063`** |
| `height_rmse` (cm) | `1.11 cm` | **`0.74 cm`** | `1.08 cm` | `0.99 cm` |
| **`tilt_rms_deg`** (°) | `1.82°` | `1.49°` | **`1.44°`** (**-21%**) | **`1.14°`** |
| **`hip_dev_rms_deg`** (max) | `2.59°` (`13.14°`) | **`1.32°`** (`6.26°`) | `1.71°` (**max `5.35°`**, **-59%**) | `2.04°` (`6.40°`) |
| `leg_dev_rms` / `leg_sym_rms` | — | — | `7.89°` / `5.93°` | `8.81°` / `4.46°` |
| `a_back_z_rms` at `0 ms` (m/s²) | **`0.441`** | `0.467` | `0.645` (`0.515` at `5 ms`, `0.542` at `10 ms`*) | `0.623` |
| `wheel_lift` (mm) | **`0.08 mm`** | `0.12 mm` | **`0.09 mm`** | **`0.02 mm`** |
| Survival Rate | **`100%`** | **`100%`** | **`100%`** | **`100%`** |

*\*Note on `0 ms` vs real-robot `5–15 ms` latency*: Because V2.2 Blind is trained across `{0, 5, 10, 15 ms}` sub-step latency (mean `7.5 ms`), its phase compensation centers on real-robot `5–10 ms` delay (see exact sweep below), where it achieves `az = 0.515–0.542 m/s²` over undulating terrain — smoother than passive open-loop rolling on flat ground (`0.577 m/s²`).

#### 2. Exact `0–20 ms` Sub-Step Control Latency Sweep (`eval_stage2`, `scale=1.0`)

| Control Latency | V2.1 Blind (`0 ms` trained) `az` / `wz` / `tilt` | **V2.2 Blind (`0–15 ms` trained) `az` / `wz` / `tilt`** |
| :--- | :---: | :---: |
| `0 ms` (ideal sim) | **`0.434`** / `0.188` / `1.93°` | `0.647` / **`0.056`** / **`1.47°`** |
| **`5 ms`** (real Go2-W) | `0.474` / `0.184` / `1.99°` | `0.515` / **`0.059`** / **`1.44°`** |
| **`10 ms`** (real Go2-W) | `0.581` / `0.184` / `2.01°` | **`0.542`** / **`0.059`** / **`1.47°`** |
| **`15 ms`** (high load) | `0.672` / `0.190` / `2.11°` | **`0.661`** / **`0.065`** / **`1.48°`** |
| **`20 ms`** (1-step worst) | `0.919` / `0.191` / `2.05°` | **`0.889`** / **`0.071`** / **`1.66°`** |

#### 3. 8-Condition Sim2Real Stress Diagnostic (`tools/diag_sim2real.py`, `eval_stage2`)

| Condition | **V2.2 Blind (`s=1.0`)** `surv` / `wz` / `tilt` / `az` / `hip_max` | **V2.2 Blind (`s=1.5`, +50% terrain)** `surv` / `wz` / `tilt` / `az` / `hip_max` | V2.1 Blind (`s=1.0`) `wz` / `tilt` / `az` / `hip_max` |
| :--- | :---: | :---: | :---: |
| `nominal` | `100%` / **`0.056`** / **`1.43°`** / `0.648` / **`5.4°`** | `100%` / `0.063` / `1.66°` / `0.689` / `6.2°` | `0.168` / `1.89°` / `0.456` / `12.9°` |
| `const_goal` (ZOH joystick) | `100%` / **`0.048`** / **`1.43°`** / `0.646` / **`5.1°`** | `100%` / `0.051` / `1.68°` / `0.677` / `6.0°` | `0.178` / `1.81°` / `0.425` / `13.8°` |
| `delay_20ms` | `100%` / **`0.071`** / **`1.54°`** / **`0.894`** / **`5.5°`** | `100%` / `0.078` / `1.96°` / `0.892` / `6.6°` | `0.183` / `1.95°` / `0.909` / `13.8°` |
| `low_friction` (`μ=0.45`) | `100%` / **`0.051`** / **`1.56°`** / `0.617` / **`5.8°`** | `100%` / `0.056` / `1.88°` / `0.650` / `6.6°` | `0.183` / `2.04°` / `0.428` / `15.8°` |
| `payload_2p5kg` (+2.5 kg) | `100%` / **`0.058`** / **`1.44°`** / `0.551` / **`7.0°`** | `100%` / `0.061` / `1.79°` / `0.584` / `8.1°` | `0.160` / `2.10°` / `0.407` / `10.5°` |
| `sensor_bias` (q + IMU) | `100%` / **`0.057`** / **`1.56°`** / `0.645` / **`6.1°`** | `100%` / `0.060` / `1.89°` / `0.687` / `6.5°` | `0.176` / `2.78°` / `0.416` / `12.2°` |
| `push_disturb` (±0.4 m/s) | `100%` / **`0.059`** / **`2.03°`** / `0.645` / **`8.5°`** | `100%` / `0.061` / `2.20°` / `0.682` / `8.2°` | `0.162` / `2.46°` / `0.434` / `13.3°` |
| **`combined_real`** | `100%` / **`0.065`** / **`1.65°`** / **`0.776`** / **`5.9°`** | `100%` / `0.072` / `2.09°` / `0.787` / `6.7°` | `0.170` / `2.65°` / `0.778` / `9.8°` |

Peak nominal joint torque utilization dropped from `hip 76% / thigh 94%` (V2.1 Blind) to **`hip 65% / thigh 81% / calf 49%`** (V2.2 Blind), with deterministic 8-step WorldModel parity `err1 = 0.184, err8 = 0.433`.

### Stage 2 V2.2 Blind High-Contrast Keyframe Snapshots, Curves & Artifacts

| Speed Bumps (`hip = 0.8°`, `tilt = 1.5°`) | Sine Waves (`hip = 1.5°`, `tilt = 1.3°`) |
| :---: | :---: |
| ![V2.2 Blind Speed Bumps](eval_stage2_v22_blind/frames/speed_bumps.jpg) | ![V2.2 Blind Sine Waves](eval_stage2_v22_blind/frames/sine_waves.jpg) |
| **Asymmetric Moguls (`tilt = 0.5°`, `h_g = +2.7 cm`)** | **Pivot & Bumps (`tilt = 0.4°`, symmetric stance)** |
| ![V2.2 Blind Asym Moguls](eval_stage2_v22_blind/frames/asym_moguls.jpg) | ![V2.2 Blind Pivot and Bumps](eval_stage2_v22_blind/frames/pivot_and_bumps.jpg) |

- Evaluation curves, video & JSON diagnostics:
  - V2.2 Blind undulating: [`eval_stage2_v22_blind/eval_curves.png`](eval_stage2_v22_blind/eval_curves.png) | video: [`eval_stage2_v22_blind/eval_video.mp4`](eval_stage2_v22_blind/eval_video.mp4) | metrics: [`eval_stage2_v22_blind/eval_metrics.json`](eval_stage2_v22_blind/eval_metrics.json)
  - V2.2 Blind Sim2Real stress JSONs: [`eval_stage2_v22_blind/diag_sim2real.json`](eval_stage2_v22_blind/diag_sim2real.json) (`s=1.0`) | [`eval_stage2_v22_blind/diag_sim2real_s15.json`](eval_stage2_v22_blind/diag_sim2real_s15.json) (`s=1.5`)
  - V2.2 Blind flat regression: [`eval_stage2_v22_blind_flat/eval_curves.png`](eval_stage2_v22_blind_flat/eval_curves.png) | metrics: [`eval_stage2_v22_blind_flat/eval_metrics.json`](eval_stage2_v22_blind_flat/eval_metrics.json)
- Training logs & deployment metadata:
  - [`logs/stage2_v22_blind/train_log.csv`](logs/stage2_v22_blind/train_log.csv) | [`logs/stage2_v22_blind/args.json`](logs/stage2_v22_blind/args.json) | [`logs/stage2_v22_blind/ckpt_007000.json`](logs/stage2_v22_blind/ckpt_007000.json)
- V2.2 Blind checkpoint & standalone ONNX (`stage2_v22_blind_ckpt_007000.{pt,onnx,json}`): available in **GitHub Releases (`v0.2.2-stage2`)**.

![SuperMimic Go2-W Stage 2 V2.2 Blind Evaluation Curves](eval_stage2_v22_blind/eval_curves.png)

---

## Stage 2.5: MuJoCo + ONNX Runtime Cross-Engine Sim2Sim Verification

To verify zero-shot cross-engine transfer prior to real Go2-W hardware deployment, [`tools/sim2sim_mujoco.py`](tools/sim2sim_mujoco.py) runs the exact exported standalone **ONNX policy** (`stage2_v22_blind_ckpt_007000.onnx`, zero PyTorch / zero Isaac Sim) inside **MuJoCo** (400 Hz `implicitfast` elliptic-cone physics, smooth cylindrical wheel colliders `r = 0.086 m`, 1:1 `eval_stage2` `<hfield>` with `8.58e-07 m` raycast parity, and official URDF-aligned `DCMotor` torque-speed envelope).

### 1. Cross-Engine Parity & Smooth-Wheel Floor (`eval_stage2`, `scale=1.0`, `V2.2 Blind`)

| Simulator / Delay | Survival | `vx_rmse` | `wz_rmse` | `tilt_rms` | **`a_back_z_rms`** | `az` PSD `(<2 / 2–8 / 8–25 Hz)` | ONNX CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Isaac Sim (PhysX, faceted DAE wheels, `0 ms`) | `100%` | `0.068` | `0.056` | `1.43°` | `0.648` | `0.192 / 0.262 / 0.552` | — |
| Isaac Sim (PhysX, faceted DAE wheels, `5 ms`) | `100%` | — | `0.059` | `1.44°` | `0.515` | — | — |
| **MuJoCo (smooth cylinder wheels, `0 ms`)** | **`100%`** | **`0.053`** | `0.059` | `2.24°` | `0.517` | `0.223 / 0.184 / 0.411` | **`0.05 ms`** |
| **MuJoCo (smooth cylinder wheels, `5 ms`)** | **`100%`** | **`0.053`** | `0.059` | `2.29°` | **`0.343`** | `0.221 / 0.145 / `**`0.194`** | **`0.05 ms`** |
| **MuJoCo (smooth cylinder wheels, `10 ms`)** | **`100%`** | **`0.053`** | `0.059` | `2.27°` | **`0.399`** | `0.233 / 0.207 / 0.226` | **`0.05 ms`** |
| **MuJoCo (`flat`, `0 ms`)** | **`100%`** | `0.094` | `0.078` | `1.84°` | `0.470` | `0.094 / 0.154 / 0.432` | **`0.05 ms`** |
| **MuJoCo (`eval_stage2 s=1.5`, +50% terrain)** | **`100%`** | `0.066` | `0.062` | `2.52°` | `0.565` | — | **`0.05 ms`** |

Replacing PhysX faceted `left_wheel.dae` colliders with smooth cylindrical tires drops high-frequency `8–25 Hz` vertical acceleration by **-65%** (`0.552 → 0.194 m/s²`), confirming **V2.2 Blind achieves `0.34–0.40 m/s²` smooth back acceleration over 10 cm waves and 5.5 cm speed bumps** at realistic `5–10 ms` Go2-W control latency.

### 2. MuJoCo 10-Condition Stress Showdown: V2.2 Blind (Full DR) vs V2.1 Blind (No DR)

| MuJoCo Stress Condition (`eval_stage2 s=1.0`) | **V2.2 Blind (`v0.2.2`)** `surv` / `vx` / `wz` / `tilt` / `az` / `hip_max` | V2.1 Blind (`v0.2.1`) `surv` / `vx` / `wz` / `tilt` / `az` / `hip_max` |
| :--- | :---: | :---: |
| `nominal` (`0 ms`) | **`100%`** / **`0.053`** / **`0.059`** / `2.24°` / `0.517` / `12.3°` | `100%` / `0.139` / `0.145` / `1.95°` / `0.245` / `9.6°` |
| `const_goal` (ZOH joystick) | **`100%`** / **`0.074`** / **`0.048`** / `2.26°` / `0.509` / `13.0°` | `100%` / `0.152` / `0.161` / `1.95°` / `0.253` / `9.6°` |
| **`delay_10ms`** (real Go2-W) | **`100%`** / **`0.053`** / **`0.059`** / `2.27°` / **`0.399`** / `11.4°` | `100%` / `0.143` / `0.147` / `2.06°` / `0.429` / `9.9°` |
| `delay_20ms` | **`100%`** / **`0.055`** / **`0.064`** / `2.39°` / `0.968` / `10.9°` | `100%` / `0.144` / `0.148` / `2.13°` / `0.778` / `9.5°` |
| `low_friction` (`μ=0.45`) | **`100%`** / **`0.040`** / **`0.044`** / `2.06°` / `0.489` / **`5.2°`** | `100%` / `0.120` / `0.156` / `1.95°` / `0.215` / `14.2°` |
| **`payload_2p5kg`** (+2.5 kg) | **`100%`** / **`0.043`** / **`0.058`** / **`2.18°`** / **`0.462`** / **`12.0°`** | **80% (FALL)** / `0.197` / `0.144` / `2.55°` / `0.493` / `21.1°` |
| **`sensor_bias`** (q + IMU) | **`100%`** / **`0.046`** / **`0.059`** / **`2.23°`** / `0.539` / **`11.2°`** | `100%` / `0.063` / `0.132` / `5.41°` / `0.229` / `18.0°` |
| `push_disturb` (±0.4 m/s) | **`100%`** / **`0.088`** / **`0.066`** / `2.53°` / `0.532` / `13.2°` | `100%` / `0.176` / `0.152` / `2.38°` / `0.273` / `10.0°` |
| **`raw_mjcf_stiction`** (`arm=0.01/0.02`, `fric=0.2`, `10 ms`, ZOH) | **`100%`** / **`0.089`** / **`0.047`** / `3.00°` / **`0.540`** / **`8.0°`** | `100%` / `0.209` / `0.152` / `2.04°` / `0.558` / `9.0°` |
| **`combined_real`** | **`100%`** / **`0.068`** / **`0.039`** / **`2.14°`** / `0.880` / **`4.1°`** | `100%` / `0.146` / `0.161` / `4.08°` / `0.662` / `10.0°` |

### 3. MuJoCo Sim2Sim Keyframes, Curves & Video (`V2.2 Blind`)

| MuJoCo Speed Bumps (`hip = 0.5°`, `tilt = 0.7°`) | MuJoCo Sine Waves (`hip = 0.9°`, `h_g = +5.0 cm`) |
| :---: | :---: |
| ![MuJoCo V2.2 Speed Bumps](eval_sim2sim_mujoco_v22_blind/frames/speed_bumps.jpg) | ![MuJoCo V2.2 Sine Waves](eval_sim2sim_mujoco_v22_blind/frames/sine_waves.jpg) |
| **MuJoCo Asym Moguls (`hip = 1.1°`, `az = -0.07`)** | **MuJoCo Pivot & Bumps (`az = -0.01`, symmetric stance)** |
| ![MuJoCo V2.2 Asym Moguls](eval_sim2sim_mujoco_v22_blind/frames/asym_moguls.jpg) | ![MuJoCo V2.2 Pivot and Bumps](eval_sim2sim_mujoco_v22_blind/frames/pivot_and_bumps.jpg) |

- MuJoCo Sim2Sim artifacts:
  - V2.2 Blind: [`eval_sim2sim_mujoco_v22_blind/eval_video.mp4`](eval_sim2sim_mujoco_v22_blind/eval_video.mp4) | [`eval_sim2sim_mujoco_v22_blind/eval_curves.png`](eval_sim2sim_mujoco_v22_blind/eval_curves.png) | [`eval_sim2sim_mujoco_v22_blind/eval_curves_flat.png`](eval_sim2sim_mujoco_v22_blind/eval_curves_flat.png) | [`eval_sim2sim_mujoco_v22_blind/sim2sim_summary.json`](eval_sim2sim_mujoco_v22_blind/sim2sim_summary.json)
  - V2.1 Blind baseline: [`eval_sim2sim_mujoco_v21_blind/sim2sim_summary.json`](eval_sim2sim_mujoco_v21_blind/sim2sim_summary.json)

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
│   ├── selftest_cpu.py     # Pure-CPU unit, FK, symmetry, warm-start & BPTT gradient verification
│   ├── calibrate.py        # Go2-W geometry, standing height & wheel traction check
│   ├── eval_video.py       # 5-scenario flat/undulating eval, curves & headless Replicator MP4 capture
│   ├── diag_sim2real.py    # 8-condition Sim2Real stress suite, 3-band az PSD & deterministic WM parity
│   ├── compare_stage2.py   # Multi-run Stage-2 summary table, bar plots & 2x2 tiled video generator
│   ├── export_onnx.py      # Standalone Policy -> ONNX + full deployment JSON metadata exporter
│   ├── sim2sim_mujoco.py   # Zero-PyTorch MuJoCo + ONNX Runtime Sim2Sim verifier & hardware runner
│   ├── run_stage2_v22.sh   # End-to-end Stage 2 V2.2 Blind (Sim2Real DR) train/eval/stress/ONNX script
│   ├── run_stage2_v21.sh   # End-to-end Stage 2 V2.1 Scan + Blind training/eval/ONNX script
│   └── isaac-vkclamp/      # Vulkan implicit layer fixing Isaac Sim 5.1 headless RTX on Driver 595+
├── assets/go2w_mjcf/           # Go2-W MuJoCo MJCF model + Unitree BSD license (meshes fetchable via README)
├── eval_sim2sim_mujoco_v22_blind/ # Stage 2.5 MuJoCo+ONNX Sim2Sim video, curves, frames & 10-stress JSON
├── eval_sim2sim_mujoco_v21_blind/ # Stage 2.5 MuJoCo+ONNX V2.1 Blind baseline comparison JSON
├── eval_stage2_v22_blind/      # Stage 2 V2.2 Blind undulating metrics, stress JSONs, curves, frames & MP4
├── eval_stage2_v22_blind_flat/ # Stage 2 V2.2 Blind flat-ground regression metrics & curves
├── eval_stage2_v21_scan/       # Stage 2 V2.1 Scan undulating metrics, curves, keyframes & MP4
├── eval_stage2_v21_blind/      # Stage 2 V2.1 Blind undulating metrics, curves & MP4
├── eval_stage2_v21_scan_flat/  # Stage 2 V2.1 Scan flat-ground regression metrics & curves
├── eval_stage2_v21_blind_flat/ # Stage 2 V2.1 Blind flat-ground regression metrics & curves
├── eval_stage1_v2/             # Stage 1 SuperMimic metrics, plots, and MP4
├── eval_baseline_openloop/     # Stage 1 open-loop baseline metrics, plots, and MP4
├── logs/stage2_v22_blind/      # Stage 2 V2.2 Blind args.json, train_log.csv & deployment ckpt_007000.json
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

# 4. Stage 2 V2.2 Blind (Full Sim2Real DR + Eval + 8-Condition Stress Test + ONNX)
bash tools/run_stage2_v22.sh

# 5. Run 8-condition Sim2Real stress diagnostic on any checkpoint
python tools/diag_sim2real.py --headless --terrain eval_stage2 --terrain_scale 1.0 \
  --ckpt logs/stage2_v22_blind/ckpt_007000.pt \
  --out_json eval_stage2_v22_blind/diag_sim2real.json

# 6. Evaluate a checkpoint on undulating terrain with high-contrast headless MP4 capture
python tools/eval_video.py \
  --headless --enable_cameras --terrain eval_stage2 --video 1 \
  --label "Stage-2 V2.2 Blind" \
  --ckpt logs/stage2_v22_blind/ckpt_007000.pt \
  --out_dir eval_stage2_v22_blind

# 7. Export trained policy to standalone ONNX + deployment JSON
python tools/export_onnx.py --ckpt logs/stage2_v22_blind/ckpt_007000.pt

# 8. Cross-engine MuJoCo + ONNX Runtime Sim2Sim verification (zero PyTorch / Isaac Sim needed)
python tools/sim2sim_mujoco.py \
  --onnx logs/stage2_v22_blind/ckpt_007000.onnx \
  --mode full_bench --video 1 \
  --out_dir eval_sim2sim_mujoco_v22_blind
# Or launch interactive 3D MuJoCo viewer on desktop:
python tools/sim2sim_mujoco.py --onnx logs/stage2_v22_blind/ckpt_007000.onnx --mode viewer --terrain eval_stage2 --scenario 1
```

---

## RTX 5090 + NVIDIA Driver 595+ Headless Rendering Fix

On NVIDIA Driver 595.x (`595.99.02`) + RTX 5090, Isaac Sim 5.1 headless rendering / camera capture hits two driver bugs (`librtx.scenedb.plugin.so` SIGSEGV from `maxMemoryAllocationSize == UINT64_MAX`, and `libnvidia-gpucomp.so` SIGILL `ud2` in LLVM GlobalISel on `load <128 x i1>`).

[`tools/isaac-vkclamp/`](tools/isaac-vkclamp/) contains a self-contained Vulkan implicit layer (`clamp_layer.c` + `install_clamp_layer.sh`) that resolves both issues cleanly at runtime without modifying Isaac Sim binaries. See [`tools/isaac-vkclamp/README.md`](tools/isaac-vkclamp/README.md) for build & usage instructions.

---

## Roadmap

- [x] **Stage 1**: Flat-ground variable velocity & steering with smooth back-center acceleration minimization (`v0.1.0-stage1`).
- [x] **Stage 2 (V2.1)**: Undulating-terrain active suspension (`HeightfieldTerrain` + `smooth_height` + 7×5 `relief`), official Go2-W URDF actuator alignment, Plan A anti-splay hip control, differentiable 4-wheel FK regularizers, and ONNX export (`v0.2.1-stage2`).
- [x] **Stage 2 (V2.2 Blind)**: High-contrast terrain/lighting, 8-condition Sim2Real stress diagnostics, full Sim2Real DR (`friction`, `mass+inertia`, `CoM`, `kp/kd`, `0–15 ms` sub-step latency, sensor biases, pushes, ZOH joystick goals), `WorldModel(use_prev_action=True)`, L/R leg symmetry, and standalone ONNX + deployment JSON (`v0.2.2-stage2`).
- [x] **Stage 2.5**: MuJoCo + ONNX Runtime cross-engine Sim2Sim verification (100% survival across all 17 flat/undulating/stress conditions, `az = 0.343–0.399 m/s²` at `5–10 ms`, `0.05 ms` CPU ONNX latency) & reusable `OnnxPolicyRunner` deployment bridge.
- [ ] **Stage 2.8**: Real Unitree Go2-W SDK2 hardware bring-up & smooth-back locomotion validation.
- [ ] **Stage 3**: Fixed-object nose-tip touching & whole-body 6-DoF pose control on top of the smooth-back base.

## Acknowledgments

Architecture inspired by [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic), [RadiantForever/supermimic_wheelbipe](https://github.com/RadiantForever/supermimic_wheelbipe), [Zhengtianjin/go2-supermimic](https://github.com/Zhengtianjin/go2-supermimic), and [uwvwko-zzz/go2w-supermimic](https://github.com/uwvwko-zzz/go2w-supermimic), using Go2-W URDF & assets from [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) and [fan-ziqi/robot_lab](https://github.com/fan-ziqi/robot_lab).
