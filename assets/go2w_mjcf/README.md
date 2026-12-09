# Unitree Go2-W MuJoCo MJCF Model

`go2w.xml` is adapted from `unitree_rl_mjlab` / `go2w-supermimic` (Go2 visual/collision base derived from Unitree Robotics / MuJoCo Menagerie; see `LICENSE_menagerie_go2`).

- **Pure-physics Sim2Sim (`tools/sim2sim_mujoco.py`) works out of the box** even without downloading the 31 MB visual meshes (the script automatically falls back to colored primitive collision geometry if `assets/` is absent).
- **For full high-resolution Go2-W visual rendering & video capture**, fetch the visual `.obj`/`.stl` meshes into `assets/go2w_mjcf/assets/`:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/uwvwko-zzz/go2w-supermimic.git /tmp/go2w_meshes
git -C /tmp/go2w_meshes sparse-checkout set go2w_supermimic/robot/model/assets
mkdir -p assets/go2w_mjcf/assets
cp /tmp/go2w_meshes/go2w_supermimic/robot/model/assets/* assets/go2w_mjcf/assets/
rm -rf /tmp/go2w_meshes
```

> Note: `tools/sim2sim_mujoco.py` dynamically overrides actuator gains, torque limits, velocity limits, and joint ordering from the exported policy JSON (`ckpt_*.json`) so MuJoCo matches the exact trained Go2-W URDF/controller contract (and optionally aligns `calf + foot_motor` and `wheel` masses/inertias to official `go2w_description.urdf`, or keeps raw `go2w.xml` as a model-mismatch test).
