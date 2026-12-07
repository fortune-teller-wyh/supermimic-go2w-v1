# SPDX-License-Identifier: MIT
"""Smooth velocity / yaw / height command library with analytic reference accelerations.

Each frame stores:
    cmd[f] = [vx_cmd, vy_cmd, wz_cmd, h_cmd]   (4 dims -> passed to policy lookahead goal)
    acc[f] = [ax_ref, ay_ref, az_ref]          (3 dims -> physically consistent smooth target accel
                                                in heading frame, including centripetal vx * wz!)

Why smooth reference acceleration matters:
    Penalizing raw ||a_back||^2 during velocity transitions causes the policy to refuse accelerating.
    Using smooth cosine ramps between velocity targets plus centripetal coupling
        ax_ref = dvx/dt - vy * wz
        ay_ref = dvy/dt + vx * wz
        az_ref = 0
    rewards tracking velocity commands smoothly while driving vertical bounce, pitch/roll surge,
    and unwanted vibrations strictly toward zero.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from .spec import CONTROL_DT

BIN_FRAMES = 50      # 1.0 s per adaptive sampling bin (@ 50 Hz)
CMD_DIM = 4          # (vx, vy, wz, h)
ACC_DIM = 3          # (ax_ref, ay_ref, az_ref) in heading frame


def compute_ref_acc(cmd_clip: torch.Tensor, dt: float = CONTROL_DT) -> torch.Tensor:
    """Compute heading-frame reference acceleration (ax_ref, ay_ref, 0) for a single clip (T, 4)."""
    vx = cmd_clip[:, 0]
    vy = cmd_clip[:, 1]
    wz = cmd_clip[:, 2]
    dvx = torch.zeros_like(vx)
    dvy = torch.zeros_like(vy)
    if cmd_clip.shape[0] > 1:
        dvx[1:] = (vx[1:] - vx[:-1]) / dt
        dvy[1:] = (vy[1:] - vy[:-1]) / dt
    # Clamp rare step impulses so reference acceleration stays physically realizable
    dvx = dvx.clamp(-3.0, 3.0)
    dvy = dvy.clamp(-2.0, 2.0)
    ax_ref = dvx - vy * wz
    ay_ref = dvy + vx * wz
    az_ref = torch.zeros_like(vx)
    return torch.stack((ax_ref, ay_ref, az_ref), dim=-1)


class CommandLib:
    """Vectorized command clip library with 1 s bins and K-frame lookahead goals."""

    def __init__(
        self,
        cmd: torch.Tensor,
        clip_lens: Sequence[int],
        device: str = "cpu",
        names: list[str] | None = None,
        dt: float = CONTROL_DT,
    ):
        assert cmd.dim() == 2 and cmd.shape[1] == CMD_DIM
        self.device = device
        self.dt = float(dt)
        self.cmd = cmd.to(device=device, dtype=torch.float32)

        lens = [int(x) for x in clip_lens]
        self.clip_len = torch.tensor(lens, dtype=torch.long, device=device)
        starts = torch.cumsum(torch.tensor([0] + lens[:-1], dtype=torch.long), 0)
        self.clip_start = starts.to(device)
        self.clip_end = self.clip_start + self.clip_len - 1
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)
        self.names = names or [f"clip{i:03d}" for i in range(len(lens))]

        # Compute physically consistent heading-frame reference acceleration per clip
        acc_parts = []
        off = 0
        for n in lens:
            acc_parts.append(compute_ref_acc(self.cmd[off : off + n], dt=self.dt))
            off += n
        self.acc_ref = torch.cat(acc_parts, dim=0)

        # 1 s bins for adaptive reset sampling
        bin_clip, bin_start = [], []
        for c, n in enumerate(lens):
            for b in range(int((n + BIN_FRAMES - 1) // BIN_FRAMES)):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, dtype=torch.long, device=device)
        self.bin_start = torch.tensor(bin_start, dtype=torch.long, device=device)
        self.num_bins = len(bin_start)
        self.frame_bin = torch.zeros(self.num_frames, dtype=torch.long, device=device)
        for b in range(self.num_bins):
            c, s = bin_clip[b], bin_start[b]
            e = min(s + BIN_FRAMES, int(self.clip_end[c]) + 1)
            self.frame_bin[s:e] = b

    @staticmethod
    def random(
        device: str,
        num_clips: int = 128,
        clip_frames: int = 1500,
        seg_frames: tuple[int, int] = (150, 350),
        ramp_frames: tuple[int, int] = (30, 85),
        lin_vel_x: tuple[float, float] = (-1.5, 1.5),
        lin_vel_y: tuple[float, float] = (0.0, 0.0),
        ang_vel_z: tuple[float, float] = (-1.5, 1.5),
        height: tuple[float, float] = (0.38, 0.42),
        standing_prob: float = 0.12,
        sine_clip_prob: float = 0.25,
        sharp_step_prob: float = 0.15,
        seed: int = 0,
        dt: float = CONTROL_DT,
    ) -> "CommandLib":
        """Generate diverse smooth ramps, sine waves, turns, and occasional brisk steps."""
        g = torch.Generator(device="cpu").manual_seed(seed)

        def randu(lo: float, hi: float) -> float:
            return float(lo + (hi - lo) * torch.rand(1, generator=g).item())

        rows, lens, names = [], [], []
        h_mid = 0.5 * (height[0] + height[1])

        for c in range(num_clips):
            block = torch.zeros(clip_frames, CMD_DIM, dtype=torch.float32)
            if torch.rand(1, generator=g).item() < sine_clip_prob:
                # Continuous smooth sinusoidal speed + steering wave (great for smooth accel/decel & turns)
                t_sec = torch.arange(clip_frames, dtype=torch.float32) * dt
                amp_vx = randu(0.3, max(abs(lin_vel_x[0]), abs(lin_vel_x[1])))
                bias_vx = randu(-0.3, 0.3)
                freq_vx = randu(0.12, 0.35)
                phase_vx = randu(0.0, 2.0 * math.pi)
                vx = (bias_vx + amp_vx * torch.sin(2.0 * math.pi * freq_vx * t_sec + phase_vx)).clamp(*lin_vel_x)

                amp_wz = randu(0.0, max(abs(ang_vel_z[0]), abs(ang_vel_z[1])))
                freq_wz = randu(0.10, 0.30)
                phase_wz = randu(0.0, 2.0 * math.pi)
                wz = (amp_wz * torch.sin(2.0 * math.pi * freq_wz * t_sec + phase_wz)).clamp(*ang_vel_z)

                # Smooth startup envelope over first 0.6 s so reset from rest is gentle
                env_n = min(30, clip_frames)
                env = torch.ones(clip_frames)
                env[:env_n] = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, env_n)))
                block[:, 0] = vx * env
                block[:, 1] = 0.0
                block[:, 2] = wz * env
                block[:, 3] = randu(*height)
                names.append(f"sine{c:03d}")
            else:
                # Piecewise segments with smooth cosine ramps (plus occasional brisk steps)
                prev = torch.tensor([0.0, 0.0, 0.0, h_mid], dtype=torch.float32)
                t = 0
                while t < clip_frames:
                    n = int(torch.randint(seg_frames[0], seg_frames[1] + 1, (1,), generator=g).item())
                    n = min(n, clip_frames - t)
                    if torch.rand(1, generator=g).item() < standing_prob:
                        tgt = torch.tensor([0.0, 0.0, 0.0, randu(*height)], dtype=torch.float32)
                    else:
                        mode = torch.rand(1, generator=g).item()
                        if mode < 0.35:
                            # Straight varying speed
                            tgt = torch.tensor([randu(*lin_vel_x), 0.0, 0.0, randu(*height)], dtype=torch.float32)
                        elif mode < 0.55:
                            # Pure in-place pivot turn (trains sharp skid-steering without splay)
                            tgt = torch.tensor([0.0, 0.0, randu(*ang_vel_z), randu(*height)], dtype=torch.float32)
                        elif mode < 0.72:
                            # Turning arc
                            tgt = torch.tensor(
                                [randu(-0.3, 0.6), 0.0, randu(*ang_vel_z), randu(*height)],
                                dtype=torch.float32,
                            )
                        else:
                            # Combined cruise + steering
                            tgt = torch.tensor(
                                [randu(*lin_vel_x), randu(*lin_vel_y), randu(*ang_vel_z), randu(*height)],
                                dtype=torch.float32,
                            )

                    if torch.rand(1, generator=g).item() < sharp_step_prob:
                        # Brisk 0.25 s ramp to test braking/acceleration pitch suppression
                        rn = min(12, n)
                    else:
                        rn = min(int(torch.randint(ramp_frames[0], ramp_frames[1] + 1, (1,), generator=g).item()), n)

                    if rn > 1:
                        alpha = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, rn)))
                        block[t : t + rn] = prev.unsqueeze(0) + alpha.unsqueeze(-1) * (tgt - prev).unsqueeze(0)
                    if rn < n:
                        block[t + rn : t + n] = tgt
                    prev = tgt
                    t += n
                names.append(f"ramp{c:03d}")

            rows.append(block)
            lens.append(clip_frames)

        return CommandLib(torch.cat(rows, dim=0), lens, device=device, names=names, dt=dt)

    @staticmethod
    def eval_suite(z_stand: float, device: str, dt: float = CONTROL_DT) -> "CommandLib":
        """Deterministic Stage-1 evaluation scenarios testing acceleration, braking, turns, and sine waves.

        Each clip is 400 steps (8.0 s @ 50 Hz):
          0. accel_brake:     0 -> +1.2 m/s -> 0 -> -1.0 m/s -> 0 (smooth ramps)
          1. brisk_step:      0 -> +1.2 m/s (0.25s step) -> 0 (0.25s brake) -> +0.8 m/s
          2. slalom_turn:     cruise +0.8 m/s with sinusoidal steering wz = +/-1.0 rad/s
          3. sine_speed:      continuous sinusoidal speed +/-1.2 m/s + mild yaw +/-0.6 rad/s
          4. pivot_and_go:    in-place yaw turn +1.2 -> -1.2 rad/s -> forward +1.0 m/s
        """
        T = 400
        t = torch.arange(T, dtype=torch.float32) * dt

        def ramp_segment(vals_and_times: list[tuple[float, float, float]]) -> torch.Tensor:
            """Piecewise linear/cosine profile: list of (t_end_s, vx, wz)."""
            out = torch.zeros(T, CMD_DIM, dtype=torch.float32)
            out[:, 3] = z_stand
            t_prev, vx_p, wz_p = 0.0, 0.0, 0.0
            for t_end, vx_n, wz_n in vals_and_times:
                mask = (t >= t_prev) & (t < t_end)
                if mask.any():
                    u = ((t[mask] - t_prev) / max(t_end - t_prev, 1e-6)).clamp(0.0, 1.0)
                    s = 0.5 * (1.0 - torch.cos(math.pi * u))
                    out[mask, 0] = vx_p + s * (vx_n - vx_p)
                    out[mask, 2] = wz_p + s * (wz_n - wz_p)
                t_prev, vx_p, wz_p = t_end, vx_n, wz_n
            out[t >= t_prev, 0] = vx_p
            out[t >= t_prev, 2] = wz_p
            return out

        c0 = ramp_segment([
            (0.6, 0.0, 0.0), (1.8, 1.2, 0.0), (3.4, 1.2, 0.0),
            (4.6, 0.0, 0.0), (5.4, 0.0, 0.0), (6.6, -1.0, 0.0), (8.0, -1.0, 0.0),
        ])
        c1 = ramp_segment([
            (0.8, 0.0, 0.0), (1.05, 1.2, 0.0), (3.2, 1.2, 0.0),
            (3.45, 0.0, 0.0), (5.0, 0.0, 0.0), (5.25, 0.9, 0.0), (8.0, 0.9, 0.0),
        ])
        c2 = torch.zeros(T, CMD_DIM, dtype=torch.float32)
        env = torch.ones(T)
        env[:40] = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, 40)))
        c2[:, 0] = 0.8 * env
        c2[:, 2] = 1.0 * torch.sin(2.0 * math.pi * 0.30 * t) * env
        c2[:, 3] = z_stand

        c3 = torch.zeros(T, CMD_DIM, dtype=torch.float32)
        c3[:, 0] = 1.2 * torch.sin(2.0 * math.pi * 0.25 * t) * env
        c3[:, 2] = 0.6 * torch.sin(2.0 * math.pi * 0.18 * t) * env
        c3[:, 3] = z_stand

        c4 = ramp_segment([
            (0.5, 0.0, 0.0), (1.2, 0.0, 1.2), (2.6, 0.0, 1.2),
            (3.4, 0.0, -1.2), (4.8, 0.0, -1.2), (5.6, 1.0, 0.0), (8.0, 1.0, 0.0),
        ])

        clips = [c0, c1, c2, c3, c4]
        names = ["accel_brake", "brisk_step", "slalom_turn", "sine_speed", "pivot_and_go"]
        return CommandLib(torch.cat(clips, dim=0), [T] * len(clips), device=device, names=names, dt=dt)

    @staticmethod
    def eval_suite_stage2(z_stand: float, device: str, dt: float = CONTROL_DT) -> "CommandLib":
        """Deterministic Stage-2 active-suspension evaluation scenarios paired with `eval_stage2` terrain lanes.

        Each clip is 400 steps (8.0 s @ 50 Hz):
          0. sine_waves:      straight cruise +1.0 m/s across 10 cm peak-to-peak longitudinal sine waves
          1. speed_bumps:     straight cruise +0.9 m/s across 4 raised-cosine speed bumps (H=5.5 cm)
          2. asym_moguls:     straight cruise +0.9 m/s across staggered L/R checkerboard moguls
          3. slalom_rough:    slalom cruise (+0.8 m/s, wz=+/-0.9 rad/s) over smooth random undulations
          4. pivot_and_bumps: symmetric in-place yaw (+1.2 -> -1.2 rad/s, net yaw=0) then +1.0 m/s over bumps
        """
        T = 400
        t = torch.arange(T, dtype=torch.float32) * dt

        def ramp_segment(vals_and_times: list[tuple[float, float, float]]) -> torch.Tensor:
            out = torch.zeros(T, CMD_DIM, dtype=torch.float32)
            out[:, 3] = z_stand
            t_prev, vx_p, wz_p = 0.0, 0.0, 0.0
            for t_end, vx_n, wz_n in vals_and_times:
                mask = (t >= t_prev) & (t < t_end)
                if mask.any():
                    u = ((t[mask] - t_prev) / max(t_end - t_prev, 1e-6)).clamp(0.0, 1.0)
                    s = 0.5 * (1.0 - torch.cos(math.pi * u))
                    out[mask, 0] = vx_p + s * (vx_n - vx_p)
                    out[mask, 2] = wz_p + s * (wz_n - wz_p)
                t_prev, vx_p, wz_p = t_end, vx_n, wz_n
            out[t >= t_prev, 0] = vx_p
            out[t >= t_prev, 2] = wz_p
            return out

        c0 = ramp_segment([(0.3, 0.0, 0.0), (1.0, 1.0, 0.0), (8.0, 1.0, 0.0)])
        c1 = ramp_segment([(0.3, 0.0, 0.0), (1.0, 0.9, 0.0), (8.0, 0.9, 0.0)])
        c2 = ramp_segment([(0.3, 0.0, 0.0), (1.0, 0.9, 0.0), (8.0, 0.9, 0.0)])

        c3 = torch.zeros(T, CMD_DIM, dtype=torch.float32)
        env = torch.ones(T)
        env[:40] = 0.5 * (1.0 - torch.cos(math.pi * torch.linspace(0.0, 1.0, 40)))
        c3[:, 0] = 0.8 * env
        c3[:, 2] = 0.9 * torch.sin(2.0 * math.pi * 0.28 * t) * env
        c3[:, 3] = z_stand

        # Exact zero net yaw integral (+0.36 + 1.20 + 0 - 1.20 - 0.36 = 0) so launch faces +X into speed bumps
        c4 = ramp_segment([
            (0.4, 0.0, 0.0),
            (1.0, 0.0, 1.2),
            (2.0, 0.0, 1.2),
            (2.8, 0.0, -1.2),
            (3.8, 0.0, -1.2),
            (4.4, 0.0, 0.0),
            (5.0, 1.0, 0.0),
            (8.0, 1.0, 0.0),
        ])

        clips = [c0, c1, c2, c3, c4]
        names = ["sine_waves", "speed_bumps", "asym_moguls", "slalom_rough", "pivot_and_bumps"]
        return CommandLib(torch.cat(clips, dim=0), [T] * len(clips), device=device, names=names, dt=dt)

    def cmd_at(self, f: torch.Tensor) -> torch.Tensor:
        return self.cmd[f]

    def acc_ref_at(self, f: torch.Tensor) -> torch.Tensor:
        return self.acc_ref[f]

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Lookahead command tensor (B, K * 4)."""
        fut = self.future_frames(f, K)
        return self.cmd[fut].reshape(f.shape[0], -1)
