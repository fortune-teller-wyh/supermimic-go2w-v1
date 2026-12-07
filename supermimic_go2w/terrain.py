# SPDX-License-Identifier: MIT
"""Continuous undulating terrain meshes + exact GPU heightfield queries for SuperMimic Go2-W.

Provides a single unified representation shared by:
  - Real PhysX simulation (`to_trimesh()` -> Isaac Lab `create_prim_from_mesh`)
  - Exact GPU surface elevation (`height(xy)` using identical triangle split -> 0 mm mismatch)
  - Low-pass smoothed reference elevation (`smooth_height(xy)` for active leg suspension)
  - Heading-aligned local elevation scan (`relief(p, R)` -> 7x5 = 35 relative height points)

Kept free of Isaac Sim imports so pure-CPU unit tests (`tools/selftest_cpu.py`) run standalone.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.ndimage
import torch
import trimesh

from .rotations import yaw_mat

# Heading-frame local elevation scan grid (7 longitudinal x 5 lateral = 35 points).
# Covers rear/front wheels (~+/-0.20 m x, +/-0.18 m y), lateral shoulders, and 0.75 m forward lookahead.
SCAN_X_OFFSETS: tuple[float, ...] = (-0.50, -0.30, -0.15, 0.00, 0.20, 0.45, 0.75)
SCAN_Y_OFFSETS: tuple[float, ...] = (-0.36, -0.18, 0.00, 0.18, 0.36)
TERRAIN_DIM: int = len(SCAN_X_OFFSETS) * len(SCAN_Y_OFFSETS)  # 35

# 9-point footprint around base center for safe reset clearance (covers all 4 Go2-W wheels)
_FOOTPRINT_OFFSETS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (-0.25, -0.22), (-0.25, 0.0), (-0.25, 0.22),
    (0.0, -0.22), (0.0, 0.22),
    (0.25, -0.22), (0.25, 0.0), (0.25, 0.22),
)


class HeightfieldTerrain:
    """Regular-grid triangle-mesh terrain with exact GPU barycentric height queries."""

    def __init__(
        self,
        z_grid: np.ndarray,
        x_min: float,
        y_min: float,
        res: float,
        device: str = "cpu",
        sigma_smooth: float = 0.80,
        name: str = "custom",
        eval_lanes: list[tuple[str, tuple[float, float]]] | None = None,
    ):
        z_np = np.asarray(z_grid, dtype=np.float32)
        assert z_np.ndim == 2, f"Expected 2D heightfield (Ny, Nx), got {z_np.shape}"
        self.name = str(name)
        self.ny, self.nx = int(z_np.shape[0]), int(z_np.shape[1])
        self.x_min = float(x_min)
        self.y_min = float(y_min)
        self.res = float(res)
        self.x_max = self.x_min + (self.nx - 1) * self.res
        self.y_max = self.y_min + (self.ny - 1) * self.res
        self.sigma_smooth = float(sigma_smooth)
        self.device = str(device)
        self.eval_lanes = list(eval_lanes) if eval_lanes is not None else []

        self._z_np = z_np.copy()
        if self.sigma_smooth > 0.0 and float(np.ptp(z_np)) > 0.0:
            z_sm_np = scipy.ndimage.gaussian_filter(z_np, sigma=self.sigma_smooth / self.res, mode="nearest").astype(
                np.float32
            )
        else:
            z_sm_np = z_np.copy()
        self._z_smooth_np = z_sm_np

        self.z = torch.from_numpy(self._z_np).to(device=self.device, dtype=torch.float32)
        self.z_smooth = torch.from_numpy(self._z_smooth_np).to(device=self.device, dtype=torch.float32)

        # Precompute heading-frame scan offsets (TERRAIN_DIM, 2)
        gx, gy = np.meshgrid(np.asarray(SCAN_X_OFFSETS, dtype=np.float32), np.asarray(SCAN_Y_OFFSETS, dtype=np.float32), indexing="ij")
        self.scan_offsets = torch.from_numpy(np.stack((gx.reshape(-1), gy.reshape(-1)), axis=-1)).to(
            device=self.device, dtype=torch.float32
        )
        self.footprint_offsets = torch.tensor(_FOOTPRINT_OFFSETS, dtype=torch.float32, device=self.device)
        self.terrain_dim = TERRAIN_DIM

    def to(self, device: str) -> "HeightfieldTerrain":
        self.device = str(device)
        self.z = self.z.to(device=self.device)
        self.z_smooth = self.z_smooth.to(device=self.device)
        self.scan_offsets = self.scan_offsets.to(device=self.device)
        self.footprint_offsets = self.footprint_offsets.to(device=self.device)
        return self

    def in_bounds(self, xy: torch.Tensor, margin: float = 2.0) -> torch.Tensor:
        x, y = xy[..., 0], xy[..., 1]
        return (
            (x >= self.x_min + margin)
            & (x <= self.x_max - margin)
            & (y >= self.y_min + margin)
            & (y <= self.y_max - margin)
        )

    def height(self, xy: torch.Tensor) -> torch.Tensor:
        """Exact barycentric height on the triangle mesh split (i00, i10, i11) & (i00, i11, i01).

        Args:
            xy: (..., 2) world x, y coordinates [m]
        Returns:
            z: (...,) exact surface height [m], piecewise differentiable w.r.t. xy
        """
        fx = ((xy[..., 0] - self.x_min) / self.res).clamp(0.0, float(self.nx - 1) - 1e-4)
        fy = ((xy[..., 1] - self.y_min) / self.res).clamp(0.0, float(self.ny - 1) - 1e-4)
        ix = fx.long()
        iy = fy.long()
        u = fx - ix.to(fx.dtype)
        v = fy - iy.to(fy.dtype)

        z00 = self.z[iy, ix]
        z10 = self.z[iy, ix + 1]
        z01 = self.z[iy + 1, ix]
        z11 = self.z[iy + 1, ix + 1]

        # Lower-right triangle (u >= v): vertices (0,0), (1,0), (1,1)
        z_lo = z00 + u * (z10 - z00) + v * (z11 - z10)
        # Upper-left triangle (u < v): vertices (0,0), (1,1), (0,1)
        z_hi = z00 + u * (z11 - z01) + v * (z01 - z00)
        return torch.where(u >= v, z_lo, z_hi)

    def smooth_height(self, xy: torch.Tensor) -> torch.Tensor:
        """Low-pass Gaussian-filtered terrain elevation (...,) for active-suspension height target."""
        fx = ((xy[..., 0] - self.x_min) / self.res).clamp(0.0, float(self.nx - 1) - 1e-4)
        fy = ((xy[..., 1] - self.y_min) / self.res).clamp(0.0, float(self.ny - 1) - 1e-4)
        ix = fx.long()
        iy = fy.long()
        u = fx - ix.to(fx.dtype)
        v = fy - iy.to(fy.dtype)

        z00 = self.z_smooth[iy, ix]
        z10 = self.z_smooth[iy, ix + 1]
        z01 = self.z_smooth[iy + 1, ix]
        z11 = self.z_smooth[iy + 1, ix + 1]
        return (1.0 - u) * (1.0 - v) * z00 + u * (1.0 - v) * z10 + (1.0 - u) * v * z01 + u * v * z11

    def max_footprint_height(self, xy: torch.Tensor) -> torch.Tensor:
        """Maximum terrain height under the robot's 4-wheel footprint around `xy` (..., 2)."""
        pts = xy.unsqueeze(-2) + self.footprint_offsets  # (..., 9, 2)
        return self.height(pts).amax(dim=-1)

    def relief(self, p: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """Heading-frame local terrain height profile relative to ground beneath base center.

        Args:
            p: (..., 3) world root position
            R: (..., 3, 3) world root rotation matrix
        Returns:
            relief: (..., 35) relative terrain heights [m], clipped to [-0.4, 0.4], zero on flat ground
        """
        H = yaw_mat(R)  # (..., 3, 3)
        H2 = H[..., :2, :2]  # (..., 2, 2) planar yaw rotation
        # offsets: (M, 2) -> rotated: (..., M, 2) = offsets @ H2^T
        rot_off = torch.einsum("...ij,mj->...mi", H2, self.scan_offsets)
        pts = p[..., :2].unsqueeze(-2) + rot_off
        h_samples = self.height(pts)  # (..., M)
        h_center = self.height(p[..., :2]).unsqueeze(-1)  # (..., 1)
        return (h_samples - h_center).clamp(-0.4, 0.4)

    def to_trimesh(self) -> trimesh.Trimesh:
        """Build a trimesh matching `height(xy)` triangle-for-triangle with height+grid vertex colors."""
        xs = self.x_min + np.arange(self.nx, dtype=np.float32) * self.res
        ys = self.y_min + np.arange(self.ny, dtype=np.float32) * self.res
        xx, yy = np.meshgrid(xs, ys, indexing="xy")  # (Ny, Nx)
        verts = np.stack((xx, yy, self._z_np), axis=-1).reshape(-1, 3)

        iy, ix = np.meshgrid(np.arange(self.ny - 1, dtype=np.int64), np.arange(self.nx - 1, dtype=np.int64), indexing="ij")
        i00 = iy * self.nx + ix
        i10 = i00 + 1
        i01 = i00 + self.nx
        i11 = i01 + 1
        f1 = np.stack((i00, i10, i11), axis=-1).reshape(-1, 3)
        f2 = np.stack((i00, i11, i01), axis=-1).reshape(-1, 3)
        faces = np.concatenate((f1, f2), axis=0)

        # Linear-space high-contrast elevation palette + topographic contours + 0.5 m / 1.0 m grid.
        # Note: Isaac Lab's `create_prim_from_mesh` writes `vertex_colors / 255.0` directly to USD
        # `primvars:displayColor` (linear RGB), so mid-tones must stay around 0.18-0.26 linear to
        # avoid white blowout and preserve crisp contrast against the white Go2-W chassis.
        z_scale = max(float(np.abs(self._z_np).max()), 0.05)
        t = np.clip(self._z_np / z_scale, -1.0, 1.0)  # [-1, 1]
        c_low = np.array([18.0, 46.0, 88.0], dtype=np.float32)   # cool steel-blue troughs
        c_mid = np.array([48.0, 54.0, 62.0], dtype=np.float32)   # matte charcoal-slate flat ground
        c_hi = np.array([178.0, 80.0, 26.0], dtype=np.float32)   # warm terracotta-amber crests
        rgb = np.where(
            t[..., None] >= 0.0,
            c_mid + t[..., None] * (c_hi - c_mid),
            c_mid + (-t[..., None]) * (c_low - c_mid),
        )
        # Subtle 2 cm elevation contour bands on undulating patches so slopes read clearly in stills
        contour_step = 0.02
        z_mod = np.abs(((self._z_np + 0.5 * contour_step) % contour_step) - 0.5 * contour_step)
        on_contour = (np.abs(self._z_np) > 0.005) & (z_mod < 0.0022)
        rgb[on_contour] *= 0.72
        # Crisp 0.5 m minor and 1.0 m major world grid lines
        minor_half = max(0.55 * self.res, 0.022)
        major_half = max(0.75 * self.res, 0.032)
        gx_minor = np.abs((xx * 2.0) - np.round(xx * 2.0)) * 0.5
        gy_minor = np.abs((yy * 2.0) - np.round(yy * 2.0)) * 0.5
        on_minor = (gx_minor < minor_half) | (gy_minor < minor_half)
        gx_major = np.abs(xx - np.round(xx))
        gy_major = np.abs(yy - np.round(yy))
        on_major = (gx_major < major_half) | (gy_major < major_half)
        rgb[on_minor] *= 0.72
        rgb[on_major] *= 0.45
        rgba = np.concatenate((np.clip(rgb, 0, 255).astype(np.uint8), np.full((self.ny, self.nx, 1), 255, dtype=np.uint8)), axis=-1)

        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.visual.vertex_colors = rgba.reshape(-1, 4)
        return mesh

    def describe(self) -> str:
        z_min = float(self._z_np.min())
        z_max = float(self._z_np.max())
        z_std = float(self._z_np.std())
        return (
            f"HeightfieldTerrain(name={self.name}, size=({self.x_max - self.x_min:.1f}x{self.y_max - self.y_min:.1f}m), "
            f"res={self.res:.3f}m, grid={self.nx}x{self.ny}, z=[{z_min:+.3f}, {z_max:+.3f}]m, std={z_std:.3f}m, "
            f"sigma_smooth={self.sigma_smooth:.2f}m, relief_dim={self.terrain_dim})"
        )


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


def _tile_weights_1d(coords: np.ndarray, edges: np.ndarray, blend: float) -> list[np.ndarray]:
    """C1 partition-of-unity 1D weights for contiguous tiles defined by `edges`."""
    n_tiles = len(edges) - 1
    ws = []
    hb = 0.5 * blend
    for i in range(n_tiles):
        lo, hi = float(edges[i]), float(edges[i + 1])
        w = np.ones_like(coords, dtype=np.float32)
        if i > 0:
            w *= _smoothstep_cos((coords - (lo - hb)) / blend)
        if i < n_tiles - 1:
            w *= _smoothstep_cos(((hi + hb) - coords) / blend)
        ws.append(w)
    w_sum = np.maximum(sum(ws), 1e-6)
    return [w / w_sum for w in ws]


def build_mixed_training_terrain(
    device: str = "cpu",
    scale: float = 1.0,
    seed: int = 0,
    size: float = 64.0,
    res: float = 0.08,
    sigma_smooth: float = 0.80,
) -> HeightfieldTerrain:
    """Build a 64x64 m C1-blended 4x4 tile training terrain covering flat, waves, smooth rough, and speed bumps."""
    rng = np.random.default_rng(seed)
    half = 0.5 * size
    n = int(round(size / res)) + 1
    xs = -half + np.arange(n, dtype=np.float32) * res
    ys = -half + np.arange(n, dtype=np.float32) * res
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    edges = np.linspace(-half, half, 5, dtype=np.float32)  # 4x4 tiles of 16 m each
    wx_list = _tile_weights_1d(xs, edges, blend=1.6)
    wy_list = _tile_weights_1d(ys, edges, blend=1.6)

    # 16 tiles: 3 flat/gentle, 4 sine waves, 5 random smooth undulations, 4 speed-bump washboards
    tile_types = [
        "flat", "waves", "rough", "bumps",
        "rough", "bumps", "flat_gentle", "waves",
        "waves", "rough", "bumps", "rough",
        "bumps", "waves", "rough", "flat",
    ]
    rng.shuffle(tile_types)

    z_total = np.zeros((n, n), dtype=np.float32)
    for idx, ttype in enumerate(tile_types):
        r, c = divmod(idx, 4)
        w2d = wy_list[r][:, None] * wx_list[c][None, :]
        if ttype == "flat":
            zt = np.zeros((n, n), dtype=np.float32)
        elif ttype == "flat_gentle":
            zt = (0.015 * np.sin(2.0 * math.pi * xx / 3.5) * np.cos(2.0 * math.pi * yy / 3.5)).astype(np.float32)
        elif ttype == "waves":
            amp = float(rng.uniform(0.035, 0.060))
            lam = float(rng.uniform(1.4, 2.6))
            ang = float(rng.uniform(0.0, math.pi))
            proj = xx * math.cos(ang) + yy * math.sin(ang)
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            zt = (amp * np.sin(2.0 * math.pi * proj / lam + phase)).astype(np.float32)
            # Add a subtle cross-wave on half the wave tiles for roll + pitch coupling
            if rng.random() < 0.5:
                proj2 = -xx * math.sin(ang) + yy * math.cos(ang)
                zt += (0.55 * amp * np.sin(2.0 * math.pi * proj2 / (lam * 0.9) + 0.7)).astype(np.float32)
        elif ttype == "rough":
            raw = rng.standard_normal((n, n)).astype(np.float32)
            corr_m = float(rng.uniform(0.45, 0.85))
            sm = scipy.ndimage.gaussian_filter(raw, sigma=corr_m / res, mode="reflect")
            # Normalize by local std so peak amplitude is reliably 4.5–7.0 cm
            std = max(float(sm.std()), 1e-6)
            target_amp = float(rng.uniform(0.045, 0.070))
            zt = np.clip((sm / (2.2 * std)) * target_amp, -target_amp * 1.25, target_amp * 1.25).astype(np.float32)
        elif ttype == "bumps":
            h_bump = float(rng.uniform(0.040, 0.075))
            half_w = float(rng.uniform(0.26, 0.42))
            spacing = float(rng.uniform(1.6, 2.4))
            ang = float(rng.choice([0.0, 0.5 * math.pi, 0.25 * math.pi, -0.25 * math.pi]))
            proj = xx * math.cos(ang) + yy * math.sin(ang)
            centers = np.arange(-size, size + spacing, spacing, dtype=np.float32) + float(rng.uniform(0.0, spacing))
            zt = _raised_cosine_bumps(proj, centers, height=h_bump, half_width=half_w)
        else:
            raise ValueError(f"Unknown tile type: {ttype}")

        z_total += w2d * zt

    z_total *= float(scale)
    return HeightfieldTerrain(
        z_total,
        x_min=-half,
        y_min=-half,
        res=res,
        device=device,
        sigma_smooth=sigma_smooth,
        name=f"mixed(s={scale:.2f})",
    )


def build_eval_stage2_terrain(
    device: str = "cpu",
    scale: float = 1.0,
    res: float = 0.05,
    sigma_smooth: float = 0.80,
) -> HeightfieldTerrain:
    """Deterministic 5-lane evaluation terrain for Stage-2 active suspension benchmarking.

    Lanes (all start on a flat pad at x=0 and travel along +X for 8 s):
      0. y = -12.0 m : sine_waves       (A=0.050 m, lambda=2.0 m -> 10 cm peak-to-peak)
      1. y =  -6.0 m : speed_bumps      (4 raised-cosine bumps, H=0.055 m, w=0.30 m @ x=1.6,3.1,4.6,6.1 m)
      2. y =   0.0 m : asym_moguls      (checkerboard 0.045 m moguls -> out-of-phase L/R wheels)
      3. y =  +6.0 m : slalom_rough     (deterministic smooth random undulations +/-0.050 m, corr=0.75 m)
      4. y = +12.0 m : pivot_and_bumps  (flat pivot pad -> 3 speed bumps H=0.050 m @ x=1.1,2.2,3.3 m)
    """
    x_min, x_max = -4.0, 16.0
    y_min, y_max = -16.0, 16.0
    nx = int(round((x_max - x_min) / res)) + 1
    ny = int(round((y_max - y_min) / res)) + 1
    xs = x_min + np.arange(nx, dtype=np.float32) * res
    ys = y_min + np.arange(ny, dtype=np.float32) * res
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    z = np.zeros((ny, nx), dtype=np.float32)

    def lane_mask(y_center: float, half_w: float = 2.4, fade: float = 0.5) -> np.ndarray:
        d = np.abs(yy - y_center)
        return _smoothstep_cos((half_w + fade - d) / fade)

    # Lane 0 (y = -12.0): longitudinal sine waves
    ramp0 = _smoothstep_cos((xx - 0.6) / 0.6)
    z0 = 0.050 * np.sin(2.0 * math.pi * (xx - 0.6) / 2.0) * ramp0
    z += lane_mask(-12.0) * z0

    # Lane 1 (y = -6.0): 4 raised-cosine speed bumps
    z1 = _raised_cosine_bumps(xx, np.array([1.6, 3.1, 4.6, 6.1], dtype=np.float32), height=0.055, half_width=0.30)
    z += lane_mask(-6.0) * z1

    # Lane 2 (y = 0.0): asymmetric checkerboard moguls (forces roll + pitch + independent legs)
    ramp2 = _smoothstep_cos((xx - 0.6) / 0.6)
    z2 = 0.045 * np.sin(2.0 * math.pi * (xx - 0.6) / 1.8) * np.cos(2.0 * math.pi * (yy - 0.0) / 1.0) * ramp2
    z += lane_mask(0.0) * z2

    # Lane 3 (y = +6.0): deterministic smooth random undulations for slalom
    rng = np.random.default_rng(2026)
    raw = rng.standard_normal((ny, nx)).astype(np.float32)
    sm = scipy.ndimage.gaussian_filter(raw, sigma=0.75 / res, mode="reflect")
    sm = np.clip((sm / (2.2 * max(float(sm.std()), 1e-6))) * 0.050, -0.065, 0.065)
    ramp3 = _smoothstep_cos((xx - 0.6) / 0.6)
    z += lane_mask(6.0) * (sm * ramp3)

    # Lane 4 (y = +12.0): flat pivot pad at x<=0.7 m, then 3 speed bumps
    z4 = _raised_cosine_bumps(xx, np.array([1.1, 2.2, 3.3], dtype=np.float32), height=0.050, half_width=0.28)
    z += lane_mask(12.0) * z4

    z *= float(scale)
    eval_lanes = [
        ("sine_waves", (0.0, -12.0)),
        ("speed_bumps", (0.0, -6.0)),
        ("asym_moguls", (0.0, 0.0)),
        ("slalom_rough", (0.0, 6.0)),
        ("pivot_and_bumps", (0.0, 12.0)),
    ]
    return HeightfieldTerrain(
        z,
        x_min=x_min,
        y_min=y_min,
        res=res,
        device=device,
        sigma_smooth=sigma_smooth,
        name=f"eval_stage2(s={scale:.2f})",
        eval_lanes=eval_lanes,
    )


def build_mixed_v22_terrain(
    device: str = "cpu",
    scale: float = 1.0,
    seed: int = 0,
    size: float = 64.0,
    res: float = 0.06,
    sigma_smooth: float = 0.80,
) -> HeightfieldTerrain:
    """Richer V2.2 64x64 m C1-blended 4x4 terrain: flat, steeper speed bumps, moguls, waves, rough, and slopes."""
    rng = np.random.default_rng(seed)
    half = 0.5 * size
    n = int(round(size / res)) + 1
    xs = -half + np.arange(n, dtype=np.float32) * res
    ys = -half + np.arange(n, dtype=np.float32) * res
    xx, yy = np.meshgrid(xs, ys, indexing="xy")

    edges = np.linspace(-half, half, 5, dtype=np.float32)
    wx_list = _tile_weights_1d(xs, edges, blend=1.6)
    wy_list = _tile_weights_1d(ys, edges, blend=1.6)

    tile_types = [
        "flat", "waves", "bumps", "moguls",
        "rough", "slopes", "bumps", "waves",
        "moguls", "rough", "slopes", "bumps",
        "waves", "bumps", "rough", "flat",
    ]
    rng.shuffle(tile_types)

    z_total = np.zeros((n, n), dtype=np.float32)
    for idx, ttype in enumerate(tile_types):
        r, c = divmod(idx, 4)
        w2d = wy_list[r][:, None] * wx_list[c][None, :]
        xc = 0.5 * (edges[c] + edges[c + 1])
        yc = 0.5 * (edges[r] + edges[r + 1])
        if ttype == "flat":
            zt = np.zeros((n, n), dtype=np.float32)
        elif ttype == "waves":
            amp = float(rng.uniform(0.040, 0.075))
            lam = float(rng.uniform(1.4, 2.6))
            ang = float(rng.uniform(0.0, math.pi))
            proj = xx * math.cos(ang) + yy * math.sin(ang)
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            zt = (amp * np.sin(2.0 * math.pi * proj / lam + phase)).astype(np.float32)
            if rng.random() < 0.5:
                proj2 = -xx * math.sin(ang) + yy * math.cos(ang)
                zt += (0.50 * amp * np.sin(2.0 * math.pi * proj2 / (lam * 0.85) + 0.7)).astype(np.float32)
        elif ttype == "moguls":
            amp = float(rng.uniform(0.042, 0.070))
            lx = float(rng.uniform(1.4, 2.0))
            ly = float(rng.uniform(0.90, 1.30))
            ang = float(rng.uniform(0.0, math.pi))
            u = xx * math.cos(ang) + yy * math.sin(ang)
            v = -xx * math.sin(ang) + yy * math.cos(ang)
            zt = (amp * np.sin(2.0 * math.pi * u / lx) * np.cos(2.0 * math.pi * v / ly)).astype(np.float32)
        elif ttype == "rough":
            raw = rng.standard_normal((n, n)).astype(np.float32)
            corr_m = float(rng.uniform(0.40, 0.80))
            sm = scipy.ndimage.gaussian_filter(raw, sigma=corr_m / res, mode="reflect")
            std = max(float(sm.std()), 1e-6)
            target_amp = float(rng.uniform(0.050, 0.085))
            zt = np.clip((sm / (2.2 * std)) * target_amp, -target_amp * 1.25, target_amp * 1.25).astype(np.float32)
        elif ttype == "bumps":
            h_bump = float(rng.uniform(0.045, 0.095))
            half_w = float(rng.uniform(0.20, 0.38))
            spacing = float(rng.uniform(1.5, 2.3))
            ang = float(rng.choice([0.0, 0.5 * math.pi, 0.25 * math.pi, -0.25 * math.pi]))
            proj = xx * math.cos(ang) + yy * math.sin(ang)
            centers = np.arange(-size, size + spacing, spacing, dtype=np.float32) + float(rng.uniform(0.0, spacing))
            zt = _raised_cosine_bumps(proj, centers, height=h_bump, half_width=half_w)
        elif ttype == "slopes":
            # Smooth C1 ramp/ridge (~6-11 deg max slope) + mild cross-slope for indoor/outdoor ramps
            ang = float(rng.uniform(0.0, math.pi))
            u = (xx - xc) * math.cos(ang) + (yy - yc) * math.sin(ang)
            v = -(xx - xc) * math.sin(ang) + (yy - yc) * math.cos(ang)
            amp_h = float(rng.uniform(0.20, 0.34))  # max slope = amp_h * 2*pi/11 ~ 0.11-0.19 rad (6.5-11 deg)
            zt = (amp_h * np.sin(2.0 * math.pi * u / 11.0) + 0.05 * np.sin(2.0 * math.pi * v / 9.0)).astype(np.float32)
        else:
            raise ValueError(f"Unknown tile type: {ttype}")

        z_total += w2d * zt

    z_total *= float(scale)
    return HeightfieldTerrain(
        z_total,
        x_min=-half,
        y_min=-half,
        res=res,
        device=device,
        sigma_smooth=sigma_smooth,
        name=f"mixed_v22(s={scale:.2f})",
    )


def build_terrain(
    name: str,
    device: str = "cpu",
    scale: float = 1.0,
    seed: int = 0,
    sigma_smooth: float = 0.80,
) -> HeightfieldTerrain | None:
    """Factory returning `None` for 'flat' (Stage-1 GroundPlane) or a `HeightfieldTerrain`."""
    key = str(name).strip().lower()
    if key in ("flat", "none", ""):
        return None
    if key == "mixed":
        return build_mixed_training_terrain(device=device, scale=scale, seed=seed, sigma_smooth=sigma_smooth)
    if key == "mixed_v22":
        return build_mixed_v22_terrain(device=device, scale=scale, seed=seed, sigma_smooth=sigma_smooth)
    if key == "eval_stage2":
        return build_eval_stage2_terrain(device=device, scale=scale, sigma_smooth=sigma_smooth)
    raise ValueError(f"Unknown terrain preset '{name}'. Choose from: flat, mixed, mixed_v22, eval_stage2.")
