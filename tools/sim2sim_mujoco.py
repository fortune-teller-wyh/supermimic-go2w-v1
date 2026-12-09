# SPDX-License-Identifier: MIT
"""Standalone MuJoCo + ONNX Runtime Sim2Sim verifier for SuperMimic Go2-W.

Zero PyTorch and zero Isaac Sim dependencies: uses only `mujoco`, `onnxruntime`,
`numpy`, `scipy`, `matplotlib`, `PIL`, and `imageio`.

Also exports a clean, simulator-agnostic `OnnxPolicyRunner` class ready to be
reused directly in a real Unitree Go2-W SDK2 deployment loop.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import onnxruntime as ort
import scipy.ndimage
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
DEFAULT_XML = REPO / "assets" / "go2w_mjcf" / "go2w.xml"

CONTROL_DT = 0.02   # 50 Hz policy control
SIM_DT = 0.0025     # 400 Hz MuJoCo physics (8 substeps / 20 ms -> exact 2.5/5/10/15/20 ms latency)
SUBSTEPS = int(round(CONTROL_DT / SIM_DT))  # 8

# Official Go2-W URDF (unitree_ros/go2w_description.urdf) velocity limits for DCMotor torque-speed envelope
VEL_LIMIT_BY_TYPE = {"hip": 30.1, "thigh": 30.1, "calf": 20.07}


# ---------------------------------------------------------------------------
# 1. Hardware-ready standalone ONNX policy runner (simulator-agnostic)
# ---------------------------------------------------------------------------
class OnnxPolicyRunner:
    """Pure NumPy + ONNX Runtime policy wrapper matching SuperMimic Go2-W training contract."""

    def __init__(self, onnx_path: str | Path, meta_path: str | Path | None = None):
        self.onnx_path = Path(onnx_path)
        self.meta_path = Path(meta_path) if meta_path else self.onnx_path.with_suffix(".json")
        if not self.meta_path.exists():
            raise FileNotFoundError(f"Deployment metadata JSON not found: {self.meta_path}")
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.spec = self.meta["spec"]

        if int(self.meta.get("scan_dim", 0)) != 0:
            raise ValueError(
                f"Expected blind policy (scan_dim=0), got scan_dim={self.meta['scan_dim']} in {self.meta_path}"
            )

        self.obs_dim = int(self.meta["obs_dim"])
        self.goal_dim = int(self.meta["goal_dim"])
        self.K = int(self.meta["goal_frames"])
        self.cmd_dim = int(self.meta.get("cmd_dim", 4))
        self.H = int(self.meta["hist"])
        self.act_dim = int(self.meta["act_dim"])
        self.z_stand = float(self.meta.get("z_stand", 0.40))
        self.action_clip = float(self.spec.get("action_clip", 3.0))

        self.joint_names: list[str] = list(self.spec["joint_names"])
        self.leg_idx: list[int] = list(self.spec["leg_idx"])
        self.wheel_idx: list[int] = list(self.spec["wheel_idx"])
        self.leg_names = [self.joint_names[i] for i in self.leg_idx]
        self.wheel_names = [self.joint_names[i] for i in self.wheel_idx]

        self.default_q = np.asarray(self.meta["default_q"], dtype=np.float32)
        self.default_q_leg = self.default_q[self.leg_idx].copy()
        self.leg_action_scales = np.asarray(self.spec["leg_action_scales"], dtype=np.float32)
        self.leg_kp = np.asarray(self.spec["leg_kp"], dtype=np.float32)
        self.leg_kd = np.asarray(self.spec["leg_kd"], dtype=np.float32)
        self.leg_effort_limit = np.asarray(self.spec["leg_effort_limit"], dtype=np.float32)
        self.leg_vel_limit = np.asarray(
            [
                VEL_LIMIT_BY_TYPE["calf"] if "_calf_" in n else (VEL_LIMIT_BY_TYPE["hip"] if "_hip_" in n else VEL_LIMIT_BY_TYPE["thigh"])
                for n in self.leg_names
            ],
            dtype=np.float32,
        )
        self.hip_local_idx = np.asarray(self.spec["hip_local_idx"], dtype=np.int64)
        self.thigh_local_idx = np.asarray(self.spec["thigh_local_idx"], dtype=np.int64)
        self.calf_local_idx = np.asarray(self.spec["calf_local_idx"], dtype=np.int64)
        self.leg_triplets = [tuple(int(x) for x in t) for t in self.spec["leg_triplets"]]

        self.action_scale_wheel = float(self.spec.get("action_scale_wheel", 10.0))
        self.kd_wheel = float(self.spec.get("kd_wheel", 0.5))
        self.effort_limit_wheel = float(self.spec.get("effort_limit_wheel", 23.7))
        self.wheel_vel_limit = float(self.spec.get("wheel_vel_limit", 30.1))
        self.back_offset = np.asarray(self.spec.get("back_offset", [0.0, 0.0, 0.06]), dtype=np.float64)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

        self.obs_hist = np.zeros((1, self.H, self.obs_dim), dtype=np.float32)
        self.a_prev = np.zeros(self.act_dim, dtype=np.float32)
        self._initialized = False

    def reset(self) -> None:
        self.obs_hist.fill(0.0)
        self.a_prev.fill(0.0)
        self._initialized = False

    def build_obs(
        self,
        q_leg: np.ndarray,
        qd_leg: np.ndarray,
        qd_wheel: np.ndarray,
        w_b: np.ndarray,
        g_b: np.ndarray,
    ) -> np.ndarray:
        return np.concatenate(
            [
                (q_leg - self.default_q_leg).astype(np.float32),
                qd_leg.astype(np.float32),
                qd_wheel.astype(np.float32),
                w_b.astype(np.float32),
                g_b.astype(np.float32),
                self.a_prev.astype(np.float32),
            ],
            axis=0,
        )

    def infer(
        self,
        q_leg: np.ndarray,
        qd_leg: np.ndarray,
        qd_wheel: np.ndarray,
        w_b: np.ndarray,
        g_b: np.ndarray,
        goal: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run one 50 Hz policy step. Returns (a_clipped, q_leg_tgt, v_wheel_tgt)."""
        obs = self.build_obs(q_leg, qd_leg, qd_wheel, w_b, g_b)
        if not self._initialized:
            self.obs_hist[0, :, :] = obs[None, :]
            self._initialized = True
        else:
            self.obs_hist[0, :-1, :] = self.obs_hist[0, 1:, :]
            self.obs_hist[0, -1, :] = obs

        goal_in = np.asarray(goal, dtype=np.float32).reshape(1, self.goal_dim)
        a = self.session.run(["action"], {"obs_hist": self.obs_hist, "goal": goal_in})[0][0]
        a = np.clip(a, -self.action_clip, self.action_clip).astype(np.float32)
        if not np.isfinite(a).all():
            raise RuntimeError("Non-finite policy action in ONNX inference")
        self.a_prev = a.copy()

        q_leg_tgt = self.default_q_leg + self.leg_action_scales * a[: len(self.leg_idx)]
        v_wheel_tgt = np.clip(
            self.action_scale_wheel * a[len(self.leg_idx) :],
            -self.wheel_vel_limit,
            self.wheel_vel_limit,
        )
        return a, q_leg_tgt, v_wheel_tgt


# ---------------------------------------------------------------------------
# 2. Pure-NumPy terrain & command suites (bit-identical to supermimic_go2w)
# ---------------------------------------------------------------------------
def _smoothstep_cos(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(math.pi * u))


def _raised_cosine_bumps(coord: np.ndarray, centers: np.ndarray, height: float, half_width: float) -> np.ndarray:
    out = np.zeros_like(coord, dtype=np.float32)
    for c in centers:
        d = np.abs(coord - float(c))
        m = d < half_width
        out[m] = np.maximum(out[m], 0.5 * height * (1.0 + np.cos(math.pi * d[m] / half_width)))
    return out


@dataclass
class NumpyTerrain:
    z: np.ndarray          # (ny, nx) float32
    z_smooth: np.ndarray   # (ny, nx) float32 Gaussian low-pass
    x_min: float
    y_min: float
    res: float
    eval_lanes: list[tuple[str, tuple[float, float]]]
    name: str

    @property
    def ny(self) -> int:
        return int(self.z.shape[0])

    @property
    def nx(self) -> int:
        return int(self.z.shape[1])

    @property
    def x_max(self) -> float:
        return self.x_min + (self.nx - 1) * self.res

    @property
    def y_max(self) -> float:
        return self.y_min + (self.ny - 1) * self.res

    def _sample(self, grid: np.ndarray, x: float, y: float) -> float:
        fx = float(np.clip((x - self.x_min) / self.res, 0.0, self.nx - 1.0001))
        fy = float(np.clip((y - self.y_min) / self.res, 0.0, self.ny - 1.0001))
        ix = int(math.floor(fx))
        iy = int(math.floor(fy))
        ux = fx - ix
        uy = fy - iy
        z00 = float(grid[iy, ix])
        z10 = float(grid[iy, ix + 1])
        z01 = float(grid[iy + 1, ix])
        z11 = float(grid[iy + 1, ix + 1])
        # Exact triangle split matching MuJoCo hfield & Isaac Lab HeightfieldTerrain
        if ux >= uy:
            return z00 + ux * (z10 - z00) + uy * (z11 - z10)
        return z00 + ux * (z11 - z01) + uy * (z01 - z00)

    def height(self, x: float, y: float) -> float:
        return self._sample(self.z, x, y)

    def smooth_height(self, x: float, y: float) -> float:
        return self._sample(self.z_smooth, x, y)

    def make_texture_rgb(self) -> np.ndarray:
        """High-contrast topographic RGB image (ny, nx, 3) uint8 matching Stage A/V2.2 visual palette."""
        xs = self.x_min + np.arange(self.nx, dtype=np.float32) * self.res
        ys = self.y_min + np.arange(self.ny, dtype=np.float32) * self.res
        xx, yy = np.meshgrid(xs, ys, indexing="xy")

        z_scale = max(float(np.abs(self.z).max()), 0.05)
        t = np.clip(self.z / z_scale, -1.0, 1.0)
        # sRGB-calibrated for MuJoCo OpenGL pipeline (slightly brighter than Isaac linear RGB)
        c_low = np.array([58.0, 108.0, 168.0], dtype=np.float32)   # cool steel-blue troughs
        c_mid = np.array([112.0, 120.0, 132.0], dtype=np.float32)  # matte slate flat ground
        c_hi = np.array([220.0, 138.0, 68.0], dtype=np.float32)    # warm terracotta crests
        rgb = np.where(
            t[..., None] >= 0.0,
            c_mid + t[..., None] * (c_hi - c_mid),
            c_mid + (-t[..., None]) * (c_low - c_mid),
        )
        contour_step = 0.02
        z_mod = np.abs(((self.z + 0.5 * contour_step) % contour_step) - 0.5 * contour_step)
        on_contour = (np.abs(self.z) > 0.005) & (z_mod < 0.0022)
        rgb[on_contour] *= 0.78

        minor_half = max(0.55 * self.res, 0.022)
        major_half = max(0.75 * self.res, 0.032)
        on_minor = (np.abs((xx * 2.0) - np.round(xx * 2.0)) * 0.5 < minor_half) | (
            np.abs((yy * 2.0) - np.round(yy * 2.0)) * 0.5 < minor_half
        )
        on_major = (np.abs(xx - np.round(xx)) < major_half) | (np.abs(yy - np.round(yy)) < major_half)
        rgb[on_minor] *= 0.80
        rgb[on_major] *= 0.58
        # MuJoCo 2D textures map image row 0 to top (v=1, y=+y_max), so flip vertically!
        return np.flipud(np.clip(rgb, 0, 255).astype(np.uint8))


def build_eval_stage2_numpy(scale: float = 1.0, res: float = 0.05, sigma_smooth: float = 0.80) -> NumpyTerrain:
    x_min, x_max = -4.0, 16.0
    y_min, y_max = -16.0, 16.0
    nx = int(round((x_max - x_min) / res)) + 1
    ny = int(round((y_max - y_min) / res)) + 1
    xs = x_min + np.arange(nx, dtype=np.float32) * res
    ys = y_min + np.arange(ny, dtype=np.float32) * res
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    z = np.zeros((ny, nx), dtype=np.float32)

    def lane_mask(y_center: float, half_w: float = 2.4, fade: float = 0.5) -> np.ndarray:
        return _smoothstep_cos((half_w + fade - np.abs(yy - y_center)) / fade)

    ramp0 = _smoothstep_cos((xx - 0.6) / 0.6)
    z += lane_mask(-12.0) * (0.050 * np.sin(2.0 * math.pi * (xx - 0.6) / 2.0) * ramp0)
    z += lane_mask(-6.0) * _raised_cosine_bumps(xx, np.array([1.6, 3.1, 4.6, 6.1], dtype=np.float32), 0.055, 0.30)
    ramp2 = _smoothstep_cos((xx - 0.6) / 0.6)
    z += lane_mask(0.0) * (0.045 * np.sin(2.0 * math.pi * (xx - 0.6) / 1.8) * np.cos(2.0 * math.pi * yy / 1.0) * ramp2)

    rng = np.random.default_rng(2026)
    raw = rng.standard_normal((ny, nx)).astype(np.float32)
    sm = scipy.ndimage.gaussian_filter(raw, sigma=0.75 / res, mode="reflect")
    sm = np.clip((sm / (2.2 * max(float(sm.std()), 1e-6))) * 0.050, -0.065, 0.065)
    ramp3 = _smoothstep_cos((xx - 0.6) / 0.6)
    z += lane_mask(6.0) * (sm * ramp3)

    z += lane_mask(12.0) * _raised_cosine_bumps(xx, np.array([1.1, 2.2, 3.3], dtype=np.float32), 0.050, 0.28)
    z *= float(scale)
    z_smooth = scipy.ndimage.gaussian_filter(z, sigma=sigma_smooth / res, mode="nearest").astype(np.float32)
    eval_lanes = [
        ("sine_waves", (0.0, -12.0)),
        ("speed_bumps", (0.0, -6.0)),
        ("asym_moguls", (0.0, 0.0)),
        ("slalom_rough", (0.0, 6.0)),
        ("pivot_and_bumps", (0.0, 12.0)),
    ]
    return NumpyTerrain(z=z, z_smooth=z_smooth, x_min=x_min, y_min=y_min, res=res, eval_lanes=eval_lanes, name=f"eval_stage2(s={scale:.2f})")


def _ramp_segment(t: np.ndarray, z_stand: float, vals_and_times: list[tuple[float, float, float]]) -> np.ndarray:
    out = np.zeros((len(t), 4), dtype=np.float32)
    out[:, 3] = z_stand
    t_prev, vx_p, wz_p = 0.0, 0.0, 0.0
    for t_end, vx_n, wz_n in vals_and_times:
        mask = (t >= t_prev) & (t < t_end)
        if mask.any():
            u = np.clip((t[mask] - t_prev) / max(t_end - t_prev, 1e-6), 0.0, 1.0)
            s = 0.5 * (1.0 - np.cos(math.pi * u))
            out[mask, 0] = vx_p + s * (vx_n - vx_p)
            out[mask, 2] = wz_p + s * (wz_n - wz_p)
        t_prev, vx_p, wz_p = t_end, vx_n, wz_n
    out[t >= t_prev, 0] = vx_p
    out[t >= t_prev, 2] = wz_p
    return out


def build_eval_commands(suite: str, z_stand: float, dt: float = CONTROL_DT) -> list[tuple[str, np.ndarray]]:
    T = 400
    t = np.arange(T, dtype=np.float32) * dt
    env = np.ones(T, dtype=np.float32)
    env[:40] = 0.5 * (1.0 - np.cos(math.pi * np.linspace(0.0, 1.0, 40)))

    if suite == "eval_stage2":
        c0 = _ramp_segment(t, z_stand, [(0.3, 0.0, 0.0), (1.0, 1.0, 0.0), (8.0, 1.0, 0.0)])
        c1 = _ramp_segment(t, z_stand, [(0.3, 0.0, 0.0), (1.0, 0.9, 0.0), (8.0, 0.9, 0.0)])
        c2 = _ramp_segment(t, z_stand, [(0.3, 0.0, 0.0), (1.0, 0.9, 0.0), (8.0, 0.9, 0.0)])
        c3 = np.zeros((T, 4), dtype=np.float32)
        c3[:, 0] = 0.8 * env
        c3[:, 2] = 0.9 * np.sin(2.0 * math.pi * 0.28 * t) * env
        c3[:, 3] = z_stand
        c4 = _ramp_segment(
            t,
            z_stand,
            [(0.4, 0.0, 0.0), (1.0, 0.0, 1.2), (2.0, 0.0, 1.2), (2.8, 0.0, -1.2), (3.8, 0.0, -1.2), (4.4, 0.0, 0.0), (5.0, 1.0, 0.0), (8.0, 1.0, 0.0)],
        )
        return [("sine_waves", c0), ("speed_bumps", c1), ("asym_moguls", c2), ("slalom_rough", c3), ("pivot_and_bumps", c4)]

    # Stage-1 flat suite
    c0 = _ramp_segment(
        t,
        z_stand,
        [(0.6, 0.0, 0.0), (1.8, 1.2, 0.0), (3.4, 1.2, 0.0), (4.6, 0.0, 0.0), (5.4, 0.0, 0.0), (6.6, -1.0, 0.0), (8.0, -1.0, 0.0)],
    )
    c1 = _ramp_segment(
        t,
        z_stand,
        [(0.8, 0.0, 0.0), (1.05, 1.2, 0.0), (3.2, 1.2, 0.0), (3.45, 0.0, 0.0), (5.0, 0.0, 0.0), (5.25, 0.9, 0.0), (8.0, 0.9, 0.0)],
    )
    c2 = np.zeros((T, 4), dtype=np.float32)
    c2[:, 0] = 0.8 * env
    c2[:, 2] = 1.0 * np.sin(2.0 * math.pi * 0.30 * t) * env
    c2[:, 3] = z_stand
    c3 = np.zeros((T, 4), dtype=np.float32)
    c3[:, 0] = 1.2 * np.sin(2.0 * math.pi * 0.25 * t) * env
    c3[:, 2] = 0.6 * np.sin(2.0 * math.pi * 0.18 * t) * env
    c3[:, 3] = z_stand
    c4 = _ramp_segment(
        t,
        z_stand,
        [(0.5, 0.0, 0.0), (1.2, 0.0, 1.2), (2.6, 0.0, 1.2), (3.4, 0.0, -1.2), (4.8, 0.0, -1.2), (5.6, 1.0, 0.0), (8.0, 1.0, 0.0)],
    )
    return [("accel_brake", c0), ("brisk_step", c1), ("slalom_turn", c2), ("sine_speed", c3), ("pivot_and_go", c4)]


def compute_ref_acc(cmd_clip: np.ndarray, dt: float = CONTROL_DT) -> np.ndarray:
    vx, vy, wz = cmd_clip[:, 0], cmd_clip[:, 1], cmd_clip[:, 2]
    dvx = np.zeros_like(vx)
    dvy = np.zeros_like(vy)
    dvx[1:] = np.clip((vx[1:] - vx[:-1]) / dt, -3.0, 3.0)
    dvy[1:] = np.clip((vy[1:] - vy[:-1]) / dt, -2.0, 2.0)
    return np.stack([dvx - vy * wz, dvy + vx * wz, np.zeros_like(vx)], axis=-1)


# ---------------------------------------------------------------------------
# 3. Physics-aligned MuJoCo scene builder
# ---------------------------------------------------------------------------
def _map_joint_name(spec_name: str) -> str:
    return spec_name.replace("_foot_joint", "_wheel_joint")


def build_go2w_mjmodel(
    xml_path: Path,
    runner: OnnxPolicyRunner,
    terrain: NumpyTerrain | None = None,
    physics_mode: str = "aligned",
    mu: float = 1.0,
    payload_kg: float = 0.0,
    com_z_m: float = 0.0,
    tex_tmp_dir: Path | None = None,
) -> tuple[mujoco.MjModel, dict]:
    """Build a MuJoCo MjModel for Go2-W aligned to `runner.spec` and optional `terrain`."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    assets_dir = xml_path.parent / "assets"
    has_meshes = assets_dir.is_dir() and (assets_dir / "wheel.stl").exists()

    comp = root.find("compiler")
    comp.set("meshdir", str(assets_dir.resolve()))

    # Clean solver options: elliptic friction cone, implicitfast integrator, 400 Hz timestep
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", f"{SIM_DT}")
    opt.set("integrator", "implicitfast")
    opt.set("cone", "elliptic")
    opt.set("impratio", "20")
    opt.set("iterations", "30")
    opt.set("ls_iterations", "30")

    # Visual lighting (high contrast, crisp shadows, clean sky background)
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    for old in list(visual):
        visual.remove(old)
    ET.SubElement(visual, "headlight", ambient="0.28 0.30 0.34", diffuse="0.35 0.37 0.40", specular="0.08 0.08 0.08")
    ET.SubElement(visual, "rgba", haze="0.28 0.34 0.44 1")
    ET.SubElement(visual, "quality", shadowsize="4096")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")

    asset = root.find("asset")
    if not has_meshes:
        # Strip visual mesh references so pure-physics Sim2Sim works without 31 MB visual assets
        for m in list(asset.findall("mesh")):
            asset.remove(m)
        for g in list(root.find("worldbody").iter()):
            for child in list(g):
                if child.tag == "geom" and child.get("class") == "visual":
                    g.remove(child)
        for g in root.find("worldbody").iter("geom"):
            if g.get("class") in ("collision", "foot"):
                g.set("group", "0")
                g.set("rgba", "0.18 0.18 0.20 1" if g.get("class") == "foot" else "0.86 0.88 0.90 1")

    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1="0.34 0.42 0.54",
        rgb2="0.18 0.22 0.28",
        width="256",
        height="256",
    )

    world = root.find("worldbody")
    ET.SubElement(
        world,
        "light",
        name="sun_key",
        directional="true",
        pos="0 0 12",
        dir="0.35 -0.75 -0.58",
        ambient="0.14 0.16 0.20",
        diffuse="0.88 0.85 0.80",
        specular="0.15 0.15 0.15",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        name="fill_sky",
        directional="true",
        pos="0 0 10",
        dir="-0.4 0.5 -0.75",
        ambient="0.08 0.10 0.14",
        diffuse="0.28 0.32 0.40",
        specular="0.0 0.0 0.0",
        castshadow="false",
    )

    # Clear collision margins to 0 and apply uniform target friction on wheel cylinders
    for g in world.iter("geom"):
        if g.get("class") != "visual":
            g.set("margin", "0")
        if g.get("class") == "foot" or (g.get("name") or "").endswith("_wheel_collision"):
            g.set("friction", f"{mu:.4f} 0.005 0.0001")
            g.set("priority", "1")
            g.set("condim", "3")
            g.set("solimp", "0.95 0.99 0.001")
            g.set("solref", "0.012 1.0")

    # Apply physics mode: aligned (exact official go2w_official.urdf masses/friction/armature) vs raw_mjcf
    if physics_mode == "aligned":
        for d in root.find("default").iter("joint"):
            d.set("damping", "0.0")
            d.set("armature", "0.0")
            d.set("frictionloss", "0.01")
        for j in world.iter("joint"):
            jn = j.get("name") or ""
            if "_wheel_" in jn:
                j.set("damping", "0.0")
                j.set("armature", "0.0")
                j.set("frictionloss", "0.005")
        # Align calf (+ fixed foot_motor 0.646 kg at ankle) and wheel (0.520 kg) to official URDF
        for body in world.iter("body"):
            bn = body.get("name") or ""
            side = 1.0 if bn.startswith(("FL", "RL")) else -1.0
            if bn.endswith("_calf"):
                # Combined official calf (0.154 kg @ [0.0055, -0.001*side, -0.115]) +
                # fixed foot_motor (0.646 kg @ [0, 0.01*side, -0.2264]):
                # total mass = 0.800 kg, CoM = [0.00105, 0.00789*side, -0.20495], I_diag ~ [0.00406, 0.00468, 0.00107]
                inert = body.find("inertial")
                inert.set("mass", "0.800")
                inert.set("pos", f"0.00105 {0.00789 * side:.5f} -0.20495")
                inert.set("quat", "1 0 0 0")
                inert.set("diaginertia", "0.00406 0.00468 0.00107")
            elif bn.endswith("_wheel_link"):
                inert = body.find("inertial")
                inert.set("mass", "0.520")
                inert.set("pos", f"0 {0.06 * side:.4f} 0")
                inert.set("quat", "1 0 0 0")
                inert.set("diaginertia", "0.0007 0.0012 0.0007")
    elif physics_mode != "raw_mjcf":
        raise ValueError(f"Unknown physics_mode: {physics_mode}")

    # Optional base payload + vertical CoM shift + proportional inertia scaling
    base_body = world.find("body[@name='base_link']")
    if abs(payload_kg) > 1e-6 or abs(com_z_m) > 1e-6:
        inert = base_body.find("inertial")
        m0 = float(inert.get("mass"))
        m1 = max(1.0, m0 + float(payload_kg))
        scale_i = m1 / m0
        pos = [float(x) for x in inert.get("pos").split()]
        pos[2] += float(com_z_m)
        di = [float(x) * scale_i for x in inert.get("diaginertia").split()]
        inert.set("mass", f"{m1:.5f}")
        inert.set("pos", f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}")
        inert.set("diaginertia", f"{di[0]:.6f} {di[1]:.6f} {di[2]:.6f}")

    # Replace actuators with 16 pure torque motors ordered identically to runner.spec
    act_elem = root.find("actuator")
    for child in list(act_elem):
        act_elem.remove(child)
    for i, name in enumerate(runner.leg_names):
        lim = float(runner.leg_effort_limit[i])
        ET.SubElement(
            act_elem,
            "motor",
            name=f"tau_{name}",
            joint=name,
            gear="1",
            ctrllimited="true",
            ctrlrange=f"{-lim:.3f} {lim:.3f}",
        )
    for name in runner.wheel_names:
        mj_name = _map_joint_name(name)
        lim = float(runner.effort_limit_wheel)
        ET.SubElement(
            act_elem,
            "motor",
            name=f"tau_{mj_name}",
            joint=mj_name,
            gear="1",
            ctrllimited="true",
            ctrlrange=f"{-lim:.3f} {lim:.3f}",
        )

    # Ground or exact heightfield terrain
    hfield_info = None
    if terrain is None:
        ET.SubElement(
            asset,
            "texture",
            name="flat_grid",
            type="2d",
            builtin="checker",
            rgb1="0.40 0.44 0.50",
            rgb2="0.33 0.37 0.43",
            width="512",
            height="512",
            mark="edge",
            markrgb="0.22 0.25 0.30",
        )
        ET.SubElement(
            asset,
            "material",
            name="flat_mat",
            texture="flat_grid",
            texrepeat="100 100",
            texuniform="true",
            reflectance="0.04",
            shininess="0.1",
        )
        ET.SubElement(
            world,
            "geom",
            name="ground",
            type="plane",
            pos="0 0 0",
            size="100 100 0.1",
            material="flat_mat",
            friction=f"{mu:.4f} 0.005 0.0001",
            condim="3",
            solimp="0.95 0.99 0.001",
            solref="0.012 1.0",
        )
    else:
        z_min = float(terrain.z.min())
        z_max = float(terrain.z.max())
        z_span = max(z_max - z_min, 1e-3)
        rx = 0.5 * (terrain.x_max - terrain.x_min)
        ry = 0.5 * (terrain.y_max - terrain.y_min)
        xc = 0.5 * (terrain.x_min + terrain.x_max)
        yc = 0.5 * (terrain.y_min + terrain.y_max)

        ET.SubElement(
            asset,
            "hfield",
            name="eval_hf",
            nrow=str(terrain.ny),
            ncol=str(terrain.nx),
            size=f"{rx:.6f} {ry:.6f} {z_span:.6f} 0.50",
        )
        mat_kwargs = {"name": "terrain_mat", "reflectance": "0.04", "shininess": "0.1"}
        if tex_tmp_dir is not None:
            tex_path = tex_tmp_dir / "terrain_tex.png"
            Image.fromarray(terrain.make_texture_rgb()).save(tex_path)
            ET.SubElement(asset, "texture", name="terrain_tex", type="2d", file=str(tex_path.resolve()))
            mat_kwargs["texture"] = "terrain_tex"
        else:
            mat_kwargs["rgba"] = "0.45 0.48 0.52 1"
        ET.SubElement(asset, "material", **mat_kwargs)

        ET.SubElement(
            world,
            "geom",
            name="ground",
            type="hfield",
            hfield="eval_hf",
            pos=f"{xc:.6f} {yc:.6f} {z_min:.6f}",
            material="terrain_mat",
            friction=f"{mu:.4f} 0.005 0.0001",
            condim="3",
            solimp="0.95 0.99 0.001",
            solref="0.012 1.0",
        )
        hfield_info = {"z_min": z_min, "z_span": z_span}

    xml_str = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml_str)

    if terrain is not None and hfield_info is not None:
        z_norm = np.clip((terrain.z - hfield_info["z_min"]) / hfield_info["z_span"], 0.0, 1.0).astype(np.float32)
        adr = int(model.hfield_adr[0])
        model.hfield_data[adr : adr + z_norm.size] = z_norm.ravel(order="C")

    # Map joint & actuator indices dynamically in exact runner.spec order
    leg_jids = np.array([model.joint(n).id for n in runner.leg_names], dtype=np.int32)
    whl_jids = np.array([model.joint(_map_joint_name(n)).id for n in runner.wheel_names], dtype=np.int32)
    leg_qadr = model.jnt_qposadr[leg_jids]
    leg_vadr = model.jnt_dofadr[leg_jids]
    whl_vadr = model.jnt_dofadr[whl_jids]
    leg_act = np.array([model.actuator(f"tau_{n}").id for n in runner.leg_names], dtype=np.int32)
    whl_act = np.array([model.actuator(f"tau_{_map_joint_name(n)}").id for n in runner.wheel_names], dtype=np.int32)
    base_bid = int(model.body("base_link").id)

    info = {
        "leg_qadr": leg_qadr,
        "leg_vadr": leg_vadr,
        "whl_vadr": whl_vadr,
        "leg_act": leg_act,
        "whl_act": whl_act,
        "base_bid": base_bid,
        "has_meshes": has_meshes,
        "total_mass_kg": float(model.body_mass.sum()),
    }
    return model, info


def verify_hfield_parity(model: mujoco.MjModel, terrain: NumpyTerrain, n_pts: int = 60) -> float:
    """Raycast MuJoCo hfield against analytic `terrain.height(x, y)` to prove zero axis/scale error."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rng = np.random.default_rng(7)
    geom_id = np.empty(1, dtype=np.int32)
    max_err = 0.0
    for _ in range(n_pts):
        x = float(rng.uniform(-2.0, 12.0))
        y = float(rng.uniform(-14.0, 14.0))
        z_start = 5.0
        dist = mujoco.mj_ray(
            model,
            data,
            np.array([x, y, z_start], dtype=np.float64),
            np.array([0.0, 0.0, -1.0], dtype=np.float64),
            None,
            1,
            model.body("base_link").id,
            geom_id,
        )
        if dist < 0:
            raise RuntimeError(f"Hfield raycast missed at ({x:.2f}, {y:.2f})")
        z_mj = z_start - float(dist)
        z_ref = terrain.height(x, y)
        max_err = max(max_err, abs(z_mj - z_ref))
    assert max_err < 2.5e-3, f"MuJoCo hfield vs analytic height mismatch: {max_err:.5f} m"
    return max_err


# ---------------------------------------------------------------------------
# 4. Closed-loop evaluation & stress-test engine
# ---------------------------------------------------------------------------
def _yaw_mat(R: np.ndarray) -> np.ndarray:
    hx, hy = float(R[0, 0]), float(R[1, 0])
    n = max(math.hypot(hx, hy), 1e-8)
    c, s = hx / n, hy / n
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _az_psd_bands(az: np.ndarray, dt: float = CONTROL_DT) -> dict[str, float]:
    n = len(az)
    if n < 8:
        return {"lt2Hz": 0.0, "2_8Hz": 0.0, "8_25Hz": 0.0, "total_rms": 0.0}
    az0 = az - az.mean()
    freqs = np.fft.rfftfreq(n, d=dt)
    mag = np.fft.rfft(az0)
    # Parseval: mean(az0^2) = sum(power_k)
    power = (np.abs(mag) ** 2) / (n * n)
    if n % 2 == 0:
        power[1:-1] *= 2.0
    else:
        power[1:] *= 2.0

    def band_rms(lo: float, hi: float) -> float:
        m = (freqs >= lo) & (freqs < hi)
        return float(math.sqrt(max(float(power[m].sum()), 0.0)))

    return {
        "lt2Hz": band_rms(0.0, 2.0),
        "2_8Hz": band_rms(2.0, 8.0),
        "8_25Hz": band_rms(8.0, 25.5),
        "total_rms": float(math.sqrt(float(np.mean(az**2)))),
    }


def _draw_hud(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([14, 14, 770, 14 + 28 * len(lines) + 18], fill=(10, 14, 22, 215))
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except Exception:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 20)
        except Exception:
            font = ImageFont.load_default()
    for i, text in enumerate(lines):
        draw.text((26, 22 + 28 * i), text, fill=(238, 242, 248, 255), font=font)
    return np.asarray(img)


def run_suite_mujoco(
    runner: OnnxPolicyRunner,
    model: mujoco.MjModel,
    info: dict,
    suite: str,
    terrain: NumpyTerrain | None = None,
    delay_ms: float = 0.0,
    const_goal: bool = False,
    sensor_bias: bool = False,
    push: bool = False,
    label: str = "MuJoCo Sim2Sim",
    record_video: Path | None = None,
    frames_dir: Path | None = None,
    curves_path: Path | None = None,
    seed: int = 0,
) -> dict:
    """Run all 5 deterministic clips in MuJoCo and return metrics identical to Isaac Sim tools."""
    data = mujoco.MjData(model)
    clips = build_eval_commands(suite, runner.z_stand)
    lane_map = {name: xy for name, xy in (terrain.eval_lanes if terrain is not None else [])}

    delay_sub = int(round(delay_ms / (SIM_DT * 1000.0)))
    delay_sub = max(0, min(delay_sub, SUBSTEPS))

    rng = np.random.default_rng(seed)
    q_bias = rng.uniform(-0.03, 0.03, size=len(runner.leg_idx)).astype(np.float32) if sensor_bias else np.zeros(len(runner.leg_idx), dtype=np.float32)
    g_bias = np.array([0.025, -0.020, 0.0], dtype=np.float32) if sensor_bias else np.zeros(3, dtype=np.float32)

    renderer = None
    writer = None
    cam = None
    if record_video is not None or frames_dir is not None:
        renderer = mujoco.Renderer(model, height=720, width=1280)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, cam)
        cam.distance = 2.05
        cam.elevation = -20.0
        cam.azimuth = 128.0
    if record_video is not None:
        import imageio.v2 as imageio

        record_video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(record_video), fps=25, codec="libx264", quality=8)
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)

    # Keyframe timestamps matching eval_video.py (3.8s = step 190, 4.8s = step 240)
    keyframe_steps = {"sine_waves": 190, "speed_bumps": 190, "asym_moguls": 190, "pivot_and_bumps": 240}

    leg_qadr = info["leg_qadr"]
    leg_vadr = info["leg_vadr"]
    whl_vadr = info["whl_vadr"]
    leg_act = info["leg_act"]
    whl_act = info["whl_act"]
    base_bid = info["base_bid"]
    r_back = runner.back_offset

    # Pre-extract FL/FR/RL/RR thigh & calf local indices for exact L/R symmetry metric
    fk_thigh = np.array([t[1] for t in runner.leg_triplets], dtype=np.int64)
    fk_calf = np.array([t[2] for t in runner.leg_triplets], dtype=np.int64)

    per_clip: dict[str, dict] = {}
    curve_traces: dict[str, dict] = {}
    t_infer_ms: list[float] = []

    try:
        for cname, cmd_clip in clips:
            T = cmd_clip.shape[0]
            acc_ref = compute_ref_acc(cmd_clip, CONTROL_DT)
            x0, y0 = lane_map.get(cname, (0.0, 0.0))
            h0 = terrain.height(x0, y0) if terrain is not None else 0.0

            mujoco.mj_resetData(model, data)
            data.qpos[0] = x0
            data.qpos[1] = y0
            data.qpos[2] = h0 + 0.42
            data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            data.qpos[leg_qadr] = runner.default_q_leg
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            runner.reset()

            a_prev_applied = np.zeros(runner.act_dim, dtype=np.float32)
            a_prev2 = np.zeros(runner.act_dim, dtype=np.float32)
            a_back_prev = np.zeros(3, dtype=np.float64)

            vx_e, wz_e, h_e, tilts, ab_norms, azs, ab_errs, jerks = [], [], [], [], [], [], [], []
            hip_devs_sq, hip_max_deg, leg_devs_sq, leg_syms_sq = [], 0.0, [], []
            da1s, da2s = [], []
            tau_max = {"hip": 0.0, "thigh": 0.0, "calf": 0.0, "wheel": 0.0}
            tr_t, tr_vx, tr_vxc, tr_wz, tr_wzc, tr_az, tr_tilt, tr_hg = [], [], [], [], [], [], [], []
            survived = True

            for step_i in range(T - 1):
                # Read state S0
                p0 = data.xpos[base_bid].copy()
                R0 = data.xmat[base_bid].reshape(3, 3).copy()
                v0 = data.qvel[0:3].copy()
                wb0 = data.qvel[3:6].copy()
                ww0 = R0 @ wb0
                q_leg = data.qpos[leg_qadr].astype(np.float32).copy()
                qd_leg = data.qvel[leg_vadr].astype(np.float32).copy()
                qd_whl = data.qvel[whl_vadr].astype(np.float32).copy()
                g_b = (-R0[2, :]).astype(np.float32)

                # Optional sensor zero-bias
                q_obs = q_leg + q_bias
                g_obs = g_b + g_bias
                g_obs = g_obs / max(float(np.linalg.norm(g_obs)), 1e-6)

                # Build goal (10-frame lookahead or ZOH const_goal)
                if const_goal:
                    goal = np.tile(cmd_clip[step_i], runner.K)
                else:
                    idxs = np.minimum(step_i + 1 + np.arange(runner.K), T - 1)
                    goal = cmd_clip[idxs].reshape(-1)

                t0 = time.perf_counter()
                a_cur, _, _ = runner.infer(q_obs, qd_leg, qd_whl, wb0.astype(np.float32), g_obs, goal)
                t_infer_ms.append((time.perf_counter() - t0) * 1000.0)

                # Optional planar push impulses at t = 2.0, 4.0, 6.0 s (same as diag_sim2real.py)
                if push and step_i in (100, 200, 300):
                    sgn = 1.0 if (step_i // 100) % 2 == 1 else -1.0
                    data.qvel[0] += 0.30 * sgn
                    data.qvel[1] += 0.40 * (-sgn)

                # Step MuJoCo physics for SUBSTEPS @ 400 Hz with exact sub-step latency & DCMotor law
                for sub in range(SUBSTEPS):
                    a_eff = a_prev_applied if sub < delay_sub else a_cur
                    q_l = data.qpos[leg_qadr]
                    qd_l = data.qvel[leg_vadr]
                    qd_w = data.qvel[whl_vadr]

                    q_tgt = runner.default_q_leg + runner.leg_action_scales * a_eff[: len(leg_qadr)]
                    v_tgt = np.clip(runner.action_scale_wheel * a_eff[len(leg_qadr) :], -runner.wheel_vel_limit, runner.wheel_vel_limit)

                    # Isaac Lab DCMotor torque-speed envelope (saturation_effort == effort_limit)
                    tau_raw = runner.leg_kp * (q_tgt - q_l) - runner.leg_kd * qd_l
                    eff = runner.leg_effort_limit
                    vlim = runner.leg_vel_limit
                    tau_hi = np.clip(eff * (1.0 - qd_l / vlim), 0.0, eff)
                    tau_lo = np.clip(-eff * (1.0 + qd_l / vlim), -eff, 0.0)
                    tau_l = np.clip(tau_raw, tau_lo, tau_hi)
                    tau_w = np.clip(runner.kd_wheel * (v_tgt - qd_w), -runner.effort_limit_wheel, runner.effort_limit_wheel)

                    data.ctrl[leg_act] = tau_l
                    data.ctrl[whl_act] = tau_w
                    mujoco.mj_step(model, data)

                    tau_max["hip"] = max(tau_max["hip"], float(np.abs(tau_l[runner.hip_local_idx] / eff[runner.hip_local_idx]).max()))
                    tau_max["thigh"] = max(tau_max["thigh"], float(np.abs(tau_l[runner.thigh_local_idx] / eff[runner.thigh_local_idx]).max()))
                    tau_max["calf"] = max(tau_max["calf"], float(np.abs(tau_l[runner.calf_local_idx] / eff[runner.calf_local_idx]).max()))
                    tau_max["wheel"] = max(tau_max["wheel"], float(np.abs(tau_w / runner.effort_limit_wheel).max()))

                mujoco.mj_forward(model, data)

                # Read state S1 & compute exact SuperMimic metrics
                p1 = data.xpos[base_bid].copy()
                R1 = data.xmat[base_bid].reshape(3, 3).copy()
                v1 = data.qvel[0:3].copy()
                wb1 = data.qvel[3:6].copy()
                ww1 = R1 @ wb1
                q1 = data.qpos[leg_qadr].copy()

                vb1 = R1.T @ v1
                H1 = _yaw_mat(R1)
                v_back0 = v0 + np.cross(ww0, R0 @ r_back)
                v_back1 = v1 + np.cross(ww1, R1 @ r_back)
                a_back_h = H1.T @ ((v_back1 - v_back0) / CONTROL_DT)
                jerk = np.linalg.norm((a_back_h - a_back_prev) / CONTROL_DT) if step_i > 0 else 0.0
                a_back_prev = a_back_h.copy()

                hg = terrain.height(float(p1[0]), float(p1[1])) if terrain is not None else 0.0
                hs = terrain.smooth_height(float(p1[0]), float(p1[1])) if terrain is not None else 0.0
                z_rel = float(p1[2]) - hg
                tilt_deg = math.degrees(math.acos(float(np.clip(R1[2, 2], -1.0, 1.0))))

                leg_dev = q1 - runner.default_q_leg
                hip_dev = leg_dev[runner.hip_local_idx]
                th_q = q1[fk_thigh]
                ca_q = q1[fk_calf]
                sym_sq = 0.25 * (
                    (th_q[0] - th_q[1]) ** 2 + (th_q[2] - th_q[3]) ** 2 + (ca_q[0] - ca_q[1]) ** 2 + (ca_q[2] - ca_q[3]) ** 2
                )

                da1 = float(np.linalg.norm(a_cur - a_prev_applied))
                da2 = float(np.linalg.norm(a_cur - 2.0 * a_prev_applied + a_prev2)) if step_i > 0 else 0.0
                a_prev2 = a_prev_applied.copy()
                a_prev_applied = a_cur.copy()

                vx_e.append(float(vb1[0] - cmd_clip[step_i, 0]))
                wz_e.append(float(wb1[2] - cmd_clip[step_i, 2]))
                h_e.append(float(p1[2] - (hs + cmd_clip[step_i, 3])))
                tilts.append(tilt_deg)
                ab_norms.append(float(np.linalg.norm(a_back_h)))
                azs.append(float(a_back_h[2]))
                ab_errs.append(float(np.linalg.norm(a_back_h - acc_ref[step_i])))
                jerks.append(float(jerk))
                hip_devs_sq.append(float(np.mean(np.degrees(hip_dev) ** 2)))
                hip_max_deg = max(hip_max_deg, float(np.max(np.abs(np.degrees(hip_dev)))))
                leg_devs_sq.append(float(np.mean(np.degrees(leg_dev) ** 2)))
                leg_syms_sq.append(float(math.degrees(math.sqrt(sym_sq)) ** 2))
                da1s.append(da1)
                da2s.append(da2)

                tr_t.append(step_i * CONTROL_DT)
                tr_vx.append(float(vb1[0]))
                tr_vxc.append(float(cmd_clip[step_i, 0]))
                tr_wz.append(float(wb1[2]))
                tr_wzc.append(float(cmd_clip[step_i, 2]))
                tr_az.append(float(a_back_h[2]))
                tr_tilt.append(tilt_deg)
                tr_hg.append(hg)

                # Video / keyframe capture
                want_frame = (writer is not None and step_i % 2 == 0) or (
                    frames_dir is not None and keyframe_steps.get(cname) == step_i
                )
                if want_frame and renderer is not None and cam is not None:
                    cam.lookat[:] = [float(p1[0]), float(p1[1]), hg + 0.34]
                    renderer.update_scene(data, camera=cam)
                    rgb = renderer.render()
                    hip_rms_now = math.sqrt(float(np.mean(np.degrees(hip_dev) ** 2)))
                    hud = [
                        f"{label} | {cname} ({step_i * CONTROL_DT:.1f}s) | delay={delay_ms:.0f}ms",
                        f"vx: {vb1[0]:+.2f} / {cmd_clip[step_i, 0]:+.2f} m/s | wz: {wb1[2]:+.2f} / {cmd_clip[step_i, 2]:+.2f} | hip_rms: {hip_rms_now:.1f} deg",
                        f"a_back: [{a_back_h[0]:+.2f}, {a_back_h[1]:+.2f}, {a_back_h[2]:+.2f}] m/s^2 | tilt: {tilt_deg:.1f} deg | h_g: {hg * 100:+.1f}cm",
                    ]
                    rgb_hud = _draw_hud(rgb, hud)
                    if writer is not None and step_i % 2 == 0:
                        writer.append_data(rgb_hud)
                    if frames_dir is not None and keyframe_steps.get(cname) == step_i:
                        Image.fromarray(rgb_hud).save(frames_dir / f"{cname}.jpg", quality=88)

                if z_rel < 0.18 or float(R1[2, 2]) < 0.707 or float(np.linalg.norm(v1)) > 12.0:
                    survived = False
                    break

            az_arr = np.asarray(azs, dtype=np.float64)
            per_clip[cname] = {
                "vx_rmse": float(np.sqrt(np.mean(np.square(vx_e)))),
                "wz_rmse": float(np.sqrt(np.mean(np.square(wz_e)))),
                "height_rmse": float(np.sqrt(np.mean(np.square(h_e)))),
                "tilt_rms_deg": float(np.sqrt(np.mean(np.square(tilts)))),
                "a_back_rms": float(np.sqrt(np.mean(np.square(ab_norms)))),
                "a_back_z_rms": float(np.sqrt(np.mean(np.square(az_arr)))),
                "a_back_err_rms": float(np.sqrt(np.mean(np.square(ab_errs)))),
                "a_back_p95": float(np.percentile(ab_norms, 95)),
                "jerk_rms": float(np.sqrt(np.mean(np.square(jerks)))),
                "hip_dev_rms_deg": float(np.sqrt(np.mean(hip_devs_sq))),
                "hip_dev_max_deg": float(hip_max_deg),
                "leg_dev_rms_deg": float(np.sqrt(np.mean(leg_devs_sq))),
                "leg_sym_rms_deg": float(np.sqrt(np.mean(leg_syms_sq))),
                "da1_rms": float(np.sqrt(np.mean(np.square(da1s)))),
                "da2_rms": float(np.sqrt(np.mean(np.square(da2s)))),
                "az_psd": _az_psd_bands(az_arr),
                "tau_util": tau_max,
                "survived": survived,
                "steps": len(azs),
            }
            curve_traces[cname] = {
                "t": tr_t, "vx": tr_vx, "vxc": tr_vxc, "wz": tr_wz, "wzc": tr_wzc,
                "az": tr_az, "tilt": tr_tilt, "hg": tr_hg,
            }
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()

    # Aggregate overall summary across 5 clips
    vals = list(per_clip.values())
    overall = {
        "vx_rmse": float(np.mean([v["vx_rmse"] for v in vals])),
        "wz_rmse": float(np.mean([v["wz_rmse"] for v in vals])),
        "height_rmse": float(np.mean([v["height_rmse"] for v in vals])),
        "tilt_rms_deg": float(np.mean([v["tilt_rms_deg"] for v in vals])),
        "a_back_rms": float(np.mean([v["a_back_rms"] for v in vals])),
        "a_back_z_rms": float(np.mean([v["a_back_z_rms"] for v in vals])),
        "a_back_err_rms": float(np.mean([v["a_back_err_rms"] for v in vals])),
        "a_back_p95": float(np.mean([v["a_back_p95"] for v in vals])),
        "jerk_rms": float(np.mean([v["jerk_rms"] for v in vals])),
        "hip_dev_rms_deg": float(np.mean([v["hip_dev_rms_deg"] for v in vals])),
        "hip_dev_max_deg": float(np.max([v["hip_dev_max_deg"] for v in vals])),
        "leg_dev_rms_deg": float(np.mean([v["leg_dev_rms_deg"] for v in vals])),
        "leg_sym_rms_deg": float(np.mean([v["leg_sym_rms_deg"] for v in vals])),
        "da1_rms": float(np.mean([v["da1_rms"] for v in vals])),
        "da2_rms": float(np.mean([v["da2_rms"] for v in vals])),
        "az_psd": {
            k: float(np.mean([v["az_psd"][k] for v in vals]))
            for k in ("lt2Hz", "2_8Hz", "8_25Hz", "total_rms")
        },
        "tau_util": {
            k: float(np.max([v["tau_util"][k] for v in vals]))
            for k in ("hip", "thigh", "calf", "wheel")
        },
        "survival_rate": float(np.mean([1.0 if v["survived"] else 0.0 for v in vals])),
        "onnx_infer_ms_mean": float(np.mean(t_infer_ms)),
        "onnx_infer_ms_p99": float(np.percentile(t_infer_ms, 99)),
    }

    if curves_path is not None:
        curves_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(len(clips), 3, figsize=(16, 2.8 * len(clips)), sharex=True)
        for row, (cname, _) in enumerate(clips):
            tr = curve_traces[cname]
            ax0, ax1, ax2 = axes[row]
            ax0.plot(tr["t"], tr["vxc"], "k--", lw=1.2, label="vx_cmd")
            ax0.plot(tr["t"], tr["vx"], "#1f77b4", lw=1.4, label="vx")
            ax0.set_ylabel(f"{cname}\nvx (m/s)")
            ax0.grid(alpha=0.3)
            if row == 0:
                ax0.legend(loc="upper right", fontsize=8)

            ax1.plot(tr["t"], tr["wzc"], "k--", lw=1.2, label="wz_cmd")
            ax1.plot(tr["t"], tr["wz"], "#d62728", lw=1.4, label="wz")
            ax1.set_ylabel("wz (rad/s)")
            ax1.grid(alpha=0.3)
            if row == 0:
                ax1.legend(loc="upper right", fontsize=8)

            ax2.plot(tr["t"], tr["az"], "#2ca02c", lw=1.1, label="a_back_z (m/s^2)")
            ax2_r = ax2.twinx()
            ax2_r.plot(tr["t"], np.asarray(tr["hg"]) * 100.0, "#ff7f0e", lw=1.0, alpha=0.75, label="h_g (cm)")
            ax2.set_ylabel("az (m/s^2)")
            ax2_r.set_ylabel("h_g (cm)")
            ax2.grid(alpha=0.3)
            if row == 0:
                ax2.legend(loc="upper left", fontsize=8)
                ax2_r.legend(loc="upper right", fontsize=8)
        axes[-1, 0].set_xlabel("Time (s)")
        axes[-1, 1].set_xlabel("Time (s)")
        axes[-1, 2].set_xlabel("Time (s)")
        fig.suptitle(
            f"{label} | MuJoCo {mujoco.__version__} | az={overall['a_back_z_rms']:.3f} m/s^2 | "
            f"wz={overall['wz_rmse']:.3f} | tilt={overall['tilt_rms_deg']:.2f} deg | "
            f"hip_max={overall['hip_dev_max_deg']:.1f} deg | surv={overall['survival_rate']*100:.0f}%",
            fontsize=11,
        )
        fig.tight_layout()
        fig.savefig(curves_path, dpi=140)
        plt.close(fig)

    return {"per_clip": per_clip, "_overall": overall}


# ---------------------------------------------------------------------------
# 5. Interactive passive viewer (for local desktop inspection)
# ---------------------------------------------------------------------------
def run_interactive_viewer(
    runner: OnnxPolicyRunner,
    xml_path: Path,
    terrain_name: str,
    terrain_scale: float,
    physics_mode: str,
    delay_ms: float,
    scenario_idx: int = 1,
) -> None:
    from mujoco import viewer as mjviewer

    with tempfile.TemporaryDirectory() as tmp:
        terrain = build_eval_stage2_numpy(scale=terrain_scale) if terrain_name == "eval_stage2" else None
        model, info = build_go2w_mjmodel(xml_path, runner, terrain=terrain, physics_mode=physics_mode, tex_tmp_dir=Path(tmp))
        data = mujoco.MjData(model)
        clips = build_eval_commands("eval_stage2" if terrain is not None else "flat", runner.z_stand)
        cname, cmd_clip = clips[scenario_idx % len(clips)]
        lane_map = {name: xy for name, xy in (terrain.eval_lanes if terrain is not None else [])}
        x0, y0 = lane_map.get(cname, (0.0, 0.0))
        h0 = terrain.height(x0, y0) if terrain is not None else 0.0

        def reset_clip():
            mujoco.mj_resetData(model, data)
            data.qpos[0], data.qpos[1], data.qpos[2] = x0, y0, h0 + 0.42
            data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            data.qpos[info["leg_qadr"]] = runner.default_q_leg
            mujoco.mj_forward(model, data)
            runner.reset()

        reset_clip()
        delay_sub = max(0, min(int(round(delay_ms / (SIM_DT * 1000.0))), SUBSTEPS))
        a_prev = np.zeros(runner.act_dim, dtype=np.float32)
        step_i = 0
        print(f"[viewer] Scenario '{cname}' (terrain={terrain_name}, physics={physics_mode}, delay={delay_ms}ms)")
        with mjviewer.launch_passive(model, data) as v:
            while v.is_running():
                t0 = time.perf_counter()
                R = data.xmat[info["base_bid"]].reshape(3, 3)
                q_l = data.qpos[info["leg_qadr"]].astype(np.float32)
                qd_l = data.qvel[info["leg_vadr"]].astype(np.float32)
                qd_w = data.qvel[info["whl_vadr"]].astype(np.float32)
                w_b = data.qvel[3:6].astype(np.float32)
                g_b = (-R[2, :]).astype(np.float32)
                idxs = np.minimum(step_i + 1 + np.arange(runner.K), len(cmd_clip) - 1)
                a_cur, _, _ = runner.infer(q_l, qd_l, qd_w, w_b, g_b, cmd_clip[idxs].reshape(-1))
                for sub in range(SUBSTEPS):
                    a_eff = a_prev if sub < delay_sub else a_cur
                    ql, qdl, qdw = data.qpos[info["leg_qadr"]], data.qvel[info["leg_vadr"]], data.qvel[info["whl_vadr"]]
                    qt = runner.default_q_leg + runner.leg_action_scales * a_eff[: len(info["leg_qadr"])]
                    vt = np.clip(runner.action_scale_wheel * a_eff[len(info["leg_qadr"]) :], -runner.wheel_vel_limit, runner.wheel_vel_limit)
                    tau_raw = runner.leg_kp * (qt - ql) - runner.leg_kd * qdl
                    eff, vlim = runner.leg_effort_limit, runner.leg_vel_limit
                    data.ctrl[info["leg_act"]] = np.clip(tau_raw, np.clip(-eff * (1 + qdl / vlim), -eff, 0), np.clip(eff * (1 - qdl / vlim), 0, eff))
                    data.ctrl[info["whl_act"]] = np.clip(runner.kd_wheel * (vt - qdw), -runner.effort_limit_wheel, runner.effort_limit_wheel)
                    mujoco.mj_step(model, data)
                a_prev = a_cur
                v.sync()
                step_i += 1
                if step_i >= len(cmd_clip) - 1:
                    step_i = 0
                    reset_clip()
                dt_sleep = CONTROL_DT - (time.perf_counter() - t0)
                if dt_sleep > 0:
                    time.sleep(dt_sleep)


# ---------------------------------------------------------------------------
# 6. Main CLI (full benchmark suite, single run, or live 3D viewer)
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo + ONNX Runtime Sim2Sim verification for SuperMimic Go2-W")
    parser.add_argument("--onnx", type=str, required=True, help="Path to exported policy .onnx")
    parser.add_argument("--meta", type=str, default=None, help="Optional .json metadata path")
    parser.add_argument("--xml", type=str, default=str(DEFAULT_XML), help="Path to go2w.xml MJCF")
    parser.add_argument("--label", type=str, default="Stage-2 V2.2 Blind")
    parser.add_argument("--mode", type=str, default="full_bench", choices=["full_bench", "single", "viewer"])
    parser.add_argument("--terrain", type=str, default="eval_stage2", choices=["flat", "eval_stage2"])
    parser.add_argument("--terrain_scale", type=float, default=1.0)
    parser.add_argument("--physics_mode", type=str, default="aligned", choices=["aligned", "raw_mjcf"])
    parser.add_argument("--delay_ms", type=float, default=0.0)
    parser.add_argument("--scenario", type=int, default=1, help="Scenario index for --mode viewer")
    parser.add_argument("--video", type=int, default=1, choices=[0, 1])
    parser.add_argument("--out_dir", type=str, default=str(REPO / "eval_sim2sim_mujoco_v22_blind"))
    args = parser.parse_args()

    xml_path = Path(args.xml)
    runner = OnnxPolicyRunner(args.onnx, args.meta)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "viewer":
        run_interactive_viewer(runner, xml_path, args.terrain, args.terrain_scale, args.physics_mode, args.delay_ms, args.scenario)
        return

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)

        if args.mode == "single":
            terrain = build_eval_stage2_numpy(scale=args.terrain_scale) if args.terrain == "eval_stage2" else None
            model, info = build_go2w_mjmodel(xml_path, runner, terrain=terrain, physics_mode=args.physics_mode, tex_tmp_dir=tmp_dir)
            if terrain is not None:
                hf_err = verify_hfield_parity(model, terrain)
                print(f"[sim2sim] hfield raycast parity max_err = {hf_err:.2e} m", flush=True)
            res = run_suite_mujoco(
                runner, model, info, args.terrain, terrain=terrain, delay_ms=args.delay_ms,
                label=args.label,
                record_video=(out_dir / "eval_video.mp4") if args.video else None,
                frames_dir=(out_dir / "frames") if args.video else None,
                curves_path=out_dir / "eval_curves.png",
            )
            (out_dir / "eval_metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            o = res["_overall"]
            print(
                f"[sim2sim] {args.label} ({args.terrain}, {args.physics_mode}, delay={args.delay_ms}ms) | "
                f"surv={o['survival_rate']*100:.0f}% | vx={o['vx_rmse']:.3f} wz={o['wz_rmse']:.3f} | "
                f"tilt={o['tilt_rms_deg']:.2f}deg | az={o['a_back_z_rms']:.3f} (p95={o['a_back_p95']:.2f}) | "
                f"hip={o['hip_dev_rms_deg']:.2f}(max {o['hip_dev_max_deg']:.1f}) | "
                f"leg_sym={o['leg_sym_rms_deg']:.2f}deg | ort={o['onnx_infer_ms_mean']:.2f}ms",
                flush=True,
            )
            return

        # Full cross-engine benchmark suite:
        #   1. Flat 5-scenario suite (aligned)
        #   2. Undulating eval_stage2 s=1.0 (aligned, with video + 4 keyframes + curves)
        #   3. Undulating eval_stage2 s=1.5 (+50% terrain, aligned)
        #   4. Exact 0 / 5 / 10 / 15 / 20 ms latency sweep on eval_stage2 s=1.0
        #   5. 8-condition Sim2Real stress suite + raw_mjcf (unaligned mass + armature=0.01/0.02 + frictionloss=0.2)
        summary: dict = {
            "label": args.label,
            "onnx": str(Path(args.onnx).name),
            "mujoco_version": mujoco.__version__,
            "onnxruntime_version": ort.__version__,
            "sim_dt": SIM_DT,
            "control_dt": CONTROL_DT,
        }

        # 1. Flat
        m_flat, i_flat = build_go2w_mjmodel(xml_path, runner, terrain=None, physics_mode="aligned", tex_tmp_dir=tmp_dir)
        print(f"[sim2sim] built aligned Go2-W MJCF: total_mass={i_flat['total_mass_kg']:.3f} kg, meshes={i_flat['has_meshes']}", flush=True)
        res_flat = run_suite_mujoco(
            runner, m_flat, i_flat, "flat", terrain=None, label=f"{args.label} (MuJoCo Flat)",
            curves_path=out_dir / "eval_curves_flat.png",
        )
        summary["flat"] = res_flat
        o = res_flat["_overall"]
        print(
            f"[sim2sim] FLAT           | surv={o['survival_rate']*100:5.1f}% | vx={o['vx_rmse']:.3f} wz={o['wz_rmse']:.3f} | "
            f"tilt={o['tilt_rms_deg']:.2f}deg | az={o['a_back_z_rms']:.3f} | hip={o['hip_dev_rms_deg']:.2f}(max {o['hip_dev_max_deg']:.1f}) | "
            f"PSD={o['az_psd']['lt2Hz']:.3f}/{o['az_psd']['2_8Hz']:.3f}/{o['az_psd']['8_25Hz']:.3f} | ort={o['onnx_infer_ms_mean']:.2f}ms",
            flush=True,
        )

        # 2. Undulating eval_stage2 s=1.0 + video + keyframes + curves
        t_s10 = build_eval_stage2_numpy(scale=1.0)
        m_s10, i_s10 = build_go2w_mjmodel(xml_path, runner, terrain=t_s10, physics_mode="aligned", tex_tmp_dir=tmp_dir)
        hf_err = verify_hfield_parity(m_s10, t_s10)
        summary["hfield_raycast_max_err_m"] = hf_err
        print(f"[sim2sim] eval_stage2(s=1.0) hfield raycast parity max_err = {hf_err:.2e} m", flush=True)

        res_s10 = run_suite_mujoco(
            runner, m_s10, i_s10, "eval_stage2", terrain=t_s10, label=f"{args.label} (MuJoCo)",
            record_video=(out_dir / "eval_video.mp4") if args.video else None,
            frames_dir=(out_dir / "frames") if args.video else None,
            curves_path=out_dir / "eval_curves.png",
        )
        summary["eval_stage2_s10"] = res_s10
        o = res_s10["_overall"]
        print(
            f"[sim2sim] UNDULATING 1.0 | surv={o['survival_rate']*100:5.1f}% | vx={o['vx_rmse']:.3f} wz={o['wz_rmse']:.3f} | "
            f"tilt={o['tilt_rms_deg']:.2f}deg | az={o['a_back_z_rms']:.3f} | hip={o['hip_dev_rms_deg']:.2f}(max {o['hip_dev_max_deg']:.1f}) | "
            f"leg_sym={o['leg_sym_rms_deg']:.2f}deg | PSD={o['az_psd']['lt2Hz']:.3f}/{o['az_psd']['2_8Hz']:.3f}/{o['az_psd']['8_25Hz']:.3f}",
            flush=True,
        )

        # 3. Undulating eval_stage2 s=1.5 (+50% terrain)
        t_s15 = build_eval_stage2_numpy(scale=1.5)
        m_s15, i_s15 = build_go2w_mjmodel(xml_path, runner, terrain=t_s15, physics_mode="aligned", tex_tmp_dir=tmp_dir)
        res_s15 = run_suite_mujoco(runner, m_s15, i_s15, "eval_stage2", terrain=t_s15, label=f"{args.label} (MuJoCo s=1.5)")
        summary["eval_stage2_s15"] = res_s15
        o = res_s15["_overall"]
        print(
            f"[sim2sim] UNDULATING 1.5 | surv={o['survival_rate']*100:5.1f}% | vx={o['vx_rmse']:.3f} wz={o['wz_rmse']:.3f} | "
            f"tilt={o['tilt_rms_deg']:.2f}deg | az={o['a_back_z_rms']:.3f} | hip={o['hip_dev_rms_deg']:.2f}(max {o['hip_dev_max_deg']:.1f})",
            flush=True,
        )

        # 4. Exact 0 / 5 / 10 / 15 / 20 ms latency sweep
        delay_sweep: dict[str, dict] = {}
        print("[sim2sim] === 0-20 ms Latency Sweep (MuJoCo eval_stage2 s=1.0) ===", flush=True)
        for d_ms in (0.0, 5.0, 10.0, 15.0, 20.0):
            r_d = run_suite_mujoco(runner, m_s10, i_s10, "eval_stage2", terrain=t_s10, delay_ms=d_ms)
            od = r_d["_overall"]
            delay_sweep[f"{int(d_ms)}ms"] = od
            print(
                f"  delay={int(d_ms):2d}ms | surv={od['survival_rate']*100:5.1f}% | az={od['a_back_z_rms']:.3f} | "
                f"wz={od['wz_rmse']:.3f} | tilt={od['tilt_rms_deg']:.2f}deg | hip_max={od['hip_dev_max_deg']:.1f}deg | "
                f"PSD={od['az_psd']['lt2Hz']:.3f}/{od['az_psd']['2_8Hz']:.3f}/{od['az_psd']['8_25Hz']:.3f}",
                flush=True,
            )
        summary["delay_sweep"] = delay_sweep

        # 5. Full Sim2Real + cross-model stress suite in MuJoCo
        stress_specs = [
            {"name": "nominal",       "mode": "aligned",  "mu": 1.00, "delay": 0.0,  "mass": 0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False},
            {"name": "const_goal",    "mode": "aligned",  "mu": 1.00, "delay": 0.0,  "mass": 0.0, "com_z": 0.00, "const_goal": True,  "bias": False, "push": False},
            {"name": "delay_10ms",    "mode": "aligned",  "mu": 1.00, "delay": 10.0, "mass": 0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False},
            {"name": "delay_20ms",    "mode": "aligned",  "mu": 1.00, "delay": 20.0, "mass": 0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False},
            {"name": "low_friction",  "mode": "aligned",  "mu": 0.45, "delay": 0.0,  "mass": 0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": False},
            {"name": "payload_2p5kg", "mode": "aligned",  "mu": 1.00, "delay": 0.0,  "mass": 2.5, "com_z": 0.05, "const_goal": False, "bias": False, "push": False},
            {"name": "sensor_bias",   "mode": "aligned",  "mu": 1.00, "delay": 0.0,  "mass": 0.0, "com_z": 0.00, "const_goal": False, "bias": True,  "push": False},
            {"name": "push_disturb",  "mode": "aligned",  "mu": 1.00, "delay": 0.0,  "mass": 0.0, "com_z": 0.00, "const_goal": False, "bias": False, "push": True},
            {"name": "raw_mjcf_stiction", "mode": "raw_mjcf", "mu": 0.80, "delay": 10.0, "mass": 0.0, "com_z": 0.00, "const_goal": True, "bias": False, "push": False},
            {"name": "combined_real", "mode": "aligned",  "mu": 0.55, "delay": 20.0, "mass": 1.5, "com_z": 0.03, "const_goal": True,  "bias": True,  "push": False},
        ]
        stress_out: dict[str, dict] = {}
        print("[sim2sim] === 10-Condition MuJoCo Sim2Sim Stress Suite (eval_stage2 s=1.0) ===", flush=True)
        for sc in stress_specs:
            m_sc, i_sc = build_go2w_mjmodel(
                xml_path, runner, terrain=t_s10, physics_mode=sc["mode"],
                mu=sc["mu"], payload_kg=sc["mass"], com_z_m=sc["com_z"], tex_tmp_dir=tmp_dir,
            )
            r_sc = run_suite_mujoco(
                runner, m_sc, i_sc, "eval_stage2", terrain=t_s10,
                delay_ms=sc["delay"], const_goal=sc["const_goal"], sensor_bias=sc["bias"], push=sc["push"],
            )
            os_c = r_sc["_overall"]
            stress_out[sc["name"]] = os_c
            print(
                f"  {sc['name']:18s} | surv={os_c['survival_rate']*100:5.1f}% | vx={os_c['vx_rmse']:.3f} wz={os_c['wz_rmse']:.3f} | "
                f"tilt={os_c['tilt_rms_deg']:.2f}deg | az={os_c['a_back_z_rms']:.3f} p95={os_c['a_back_p95']:.2f} | "
                f"hip={os_c['hip_dev_rms_deg']:.2f}(max {os_c['hip_dev_max_deg']:4.1f}) | "
                f"PSD={os_c['az_psd']['lt2Hz']:.3f}/{os_c['az_psd']['2_8Hz']:.3f}/{os_c['az_psd']['8_25Hz']:.3f}",
                flush=True,
            )
        summary["stress_suite"] = stress_out

        out_json = out_dir / "sim2sim_summary.json"
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[sim2sim] saved full benchmark JSON: {out_json}", flush=True)


if __name__ == "__main__":
    main()
