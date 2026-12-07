# SPDX-License-Identifier: MIT
"""GPU ring replay buffer + rare-event window archive for SuperMimic."""

from __future__ import annotations

import torch

ARCHIVE_KEYS = ("s", "s1", "a", "a_prev", "xi", "done", "mask")


class ReplayBuffer:
    """Fixed-horizon ring buffer of transitions shaped (T, N, ...)."""

    def __init__(self, T: int, N: int, device: str, state_dim: int, act_dim: int, xi_dim: int):
        self.T = int(T)
        self.N = int(N)
        self.device = device
        f = torch.float32
        self.fields = {
            "s": (state_dim, f),
            "s1": (state_dim, f),
            "a": (act_dim, f),
            "a_prev": (act_dim, f),
            "a_prev2": (act_dim, f),
            "a_back": (3, f),
            "xi": (xi_dim, f),
            "r": ((), f),
            "f": ((), torch.long),
            "ep_step": ((), torch.int32),
            "done": ((), torch.bool),
            "term": ((), torch.bool),
        }
        self.data = {}
        for k, (shape, dt) in self.fields.items():
            shp = (self.T, self.N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[k] = torch.zeros(shp, dtype=dt, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, tr: dict) -> None:
        for k in self.fields:
            if k in tr:
                self.data[k][self.ptr] = tr[k]
            else:
                self.data[k][self.ptr].zero_()
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        return (self.ptr - self.size + age) % self.T

    def sample_windows(self, B: int, k: int) -> dict[str, torch.Tensor]:
        """Sample B contiguous k-step windows with episode-boundary mask (B, k)."""
        k = max(1, min(k, self.size - 1))
        t0 = torch.randint(0, self.size - k + 1, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        e = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, e] for key in ("s", "s1", "a", "a_prev", "xi", "done", "term", "a_back")}
        d = out["done"].float()
        out["mask"] = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1.0 - d[:, :-1]), -1), -1)
        return out

    def sample_starts(self, B: int, hist: int) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Sample B imagination seed states + observation histories (oldest -> newest)."""
        age = torch.randint(0, max(self.size, 1), (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
        back = torch.minimum(back, age.unsqueeze(-1))
        hrows = self._row(age.unsqueeze(-1) - back)
        henv = env.unsqueeze(-1).expand_as(hrows)
        start = {k: self.data[k][row, env] for k in ("s", "a_prev", "a_prev2", "a_back", "xi", "f")}
        hist_d = {k: self.data[k][hrows, henv] for k in ("s", "a_prev")}
        return start, hist_d


class RareWindowArchive:
    """Ring archive of high-acceleration / high-impact / fall k-step windows.

    Inspired by go2-supermimic's WindowArchive so the world model retains accuracy on
    hard braking, bumps, and near-falls even after the main replay ring turns over.
    """

    def __init__(self, capacity: int, k: int, state_dim: int, act_dim: int, xi_dim: int, device: str):
        self.cap = int(capacity)
        self.k = int(k)
        self.device = device
        self.data = {
            "s": torch.zeros(self.cap, self.k, state_dim, device=device),
            "s1": torch.zeros(self.cap, self.k, state_dim, device=device),
            "a": torch.zeros(self.cap, self.k, act_dim, device=device),
            "a_prev": torch.zeros(self.cap, self.k, act_dim, device=device),
            "xi": torch.zeros(self.cap, self.k, xi_dim, device=device),
            "done": torch.zeros(self.cap, self.k, dtype=torch.bool, device=device),
            "mask": torch.zeros(self.cap, self.k, device=device),
        }
        self.ptr = 0
        self.size = 0

    def add(self, w: dict[str, torch.Tensor]) -> None:
        if w["s"].shape[1] != self.k:
            return
        n = int(w["s"].shape[0])
        if n == 0:
            return
        n = min(n, self.cap)
        idx = (self.ptr + torch.arange(n, device=self.device)) % self.cap
        for key in ARCHIVE_KEYS:
            self.data[key][idx] = w[key][:n]
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def sample(self, B: int) -> dict[str, torch.Tensor]:
        idx = torch.randint(0, self.size, (B,), device=self.device)
        return {key: self.data[key][idx] for key in ARCHIVE_KEYS}
