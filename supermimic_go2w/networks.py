# SPDX-License-Identifier: MIT
"""World model, goal-conditioned history policy, and critic networks."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .rotations import so3_exp, so3_log, yaw_mat


def mlp(inp: int, hidden: Sequence[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = inp
    for h in hidden:
        layers.append(nn.Linear(d, int(h)))
        if layer_norm:
            layers.append(nn.LayerNorm(int(h)))
        layers.append(act())
        d = int(h)
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Streaming mean/variance normalizer (frozen after `max_count`)."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count = float(max_count)
        self.eps = float(eps)

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        if x.shape[0] == 0 or self.count >= self.max_count:
            return
        n = x.shape[0]
        m = x.mean(0)
        v = x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        self.mean += delta * n / tot
        self.var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)


AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None or not x.is_cuda:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class WorldModel(nn.Module):
    """Deterministic dynamics model s_{t+1} = f(s_t, a_t [, a_{t-1}], xi [, relief]) predicting local deltas."""

    def __init__(
        self,
        inv_dim: int,
        act_dim: int,
        xi_dim: int,
        out_dim: int,
        hidden: Sequence[int] = (1024, 1024, 1024),
        terrain_dim: int = 0,
        use_prev_action: bool = True,
    ):
        super().__init__()
        self.inv_dim = inv_dim
        self.act_dim = act_dim
        self.xi_dim = xi_dim
        self.terrain_dim = terrain_dim
        self.use_prev_action = bool(use_prev_action)
        self.prev_act_dim = act_dim if self.use_prev_action else 0
        self.in_dim = inv_dim + act_dim + self.prev_act_dim + xi_dim + terrain_dim
        self.out_dim = out_dim
        self.net = mlp(self.in_dim, hidden, out_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(out_dim, eps=1e-4)

    def inputs(
        self,
        S,
        a: torch.Tensor,
        xi_n: torch.Tensor,
        relief: torch.Tensor | None = None,
        h_ground: torch.Tensor | None = None,
        a_prev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from .mdp import invariant_features

        parts = [invariant_features(S, h_ground=h_ground), a]
        if self.use_prev_action:
            parts.append(a_prev if a_prev is not None else torch.zeros_like(a))
        parts.append(xi_n)
        if relief is not None and self.terrain_dim > 0:
            parts.append(relief)
        return torch.cat(parts, dim=-1)

    @staticmethod
    def targets(S, S1) -> torch.Tensor:
        """Local state deltas from S to S1."""
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (p1 - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ R1),
                (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
                q1 - q,
                qd1 - qd,
            ),
            dim=-1,
        )

    def step(
        self,
        S,
        a: torch.Tensor,
        xi_n: torch.Tensor,
        relief: torch.Tensor | None = None,
        h_ground: torch.Tensor | None = None,
        a_prev: torch.Tensor | None = None,
    ):
        p, R, v, w, q, qd = S
        y = run_mlp(
            self.net,
            self.in_norm(self.inputs(S, a, xi_n, relief=relief, h_ground=h_ground, a_prev=a_prev)),
        )
        d = y * self.out_norm.std() + self.out_norm.mean
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, q.shape[-1], qd.shape[-1]), dim=-1)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        return (p1, R1, v1, w1, q + dq, qd + dqd)

    @staticmethod
    def state_error(S_hat, S) -> torch.Tensor:
        """Local state error matching `targets` layout."""
        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (ph - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ Rh),
                (Rt @ (vh - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (wh - w).unsqueeze(-1)).squeeze(-1),
                qh - q,
                qdh - qd,
            ),
            dim=-1,
        )


class Policy(nn.Module):
    """Deterministic goal-encoder + observation-history decoder policy (with optional height scan)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        goal_dim: int,
        hist: int = 8,
        z_dim: int = 32,
        enc_hidden: Sequence[int] = (512, 256),
        dec_hidden: Sequence[int] = (1024, 512, 256),
        scan_dim: int = 0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.goal_dim = goal_dim
        self.hist = hist
        self.z_dim = z_dim
        self.scan_dim = int(scan_dim)
        self.enc = mlp(goal_dim, enc_hidden, z_dim)
        self.dec = mlp(z_dim + obs_dim * hist + self.scan_dim, dec_hidden, act_dim)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)
        self.scan_norm = RunningNorm(self.scan_dim) if self.scan_dim > 0 else None

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        scan: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z = torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))
        o = self.obs_norm(obs_hist).flatten(-2)
        if self.scan_dim > 0:
            if scan is None:
                scan = torch.zeros(*o.shape[:-1], self.scan_dim, device=o.device, dtype=o.dtype)
            s = self.scan_norm(scan)
            return run_mlp(self.dec, torch.cat((z, o, s), dim=-1))
        return run_mlp(self.dec, torch.cat((z, o), dim=-1))


class Critic(nn.Module):
    """Value network over privileged world-model state + command error + back accel + sim context [+ relief]."""

    def __init__(self, in_dim: int, hidden: Sequence[int] = (512, 256, 128)):
        super().__init__()
        self.net = mlp(in_dim, hidden, 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, self.norm(x)).squeeze(-1)


def _expand_linear_state_dict(
    old_sd: dict[str, torch.Tensor],
    new_sd: dict[str, torch.Tensor],
    weight_key: str,
    norm_prefix: str | None = None,
) -> dict[str, torch.Tensor]:
    """Copy a Stage-1 state dict into a Stage-2 module whose first Linear (+ optional RunningNorm) grew in width.

    New input columns are zero-initialized so Stage-2 starts with exact Stage-1 flat-ground behavior.
    """
    out = {}
    for k, v_new in new_sd.items():
        if k not in old_sd:
            out[k] = v_new.clone()
            continue
        v_old = old_sd[k]
        if v_old.shape == v_new.shape:
            out[k] = v_old.clone()
        elif k == weight_key and v_old.ndim == 2 and v_old.shape[0] == v_new.shape[0] and v_new.shape[1] > v_old.shape[1]:
            w = torch.zeros_like(v_new)
            w[:, : v_old.shape[1]] = v_old
            out[k] = w
        elif (
            norm_prefix is not None
            and k in (f"{norm_prefix}.mean", f"{norm_prefix}.var")
            and v_old.ndim == 1
            and v_new.shape[0] > v_old.shape[0]
        ):
            buf = torch.ones_like(v_new) if k.endswith(".var") else torch.zeros_like(v_new)
            buf[: v_old.shape[0]] = v_old
            out[k] = buf
        else:
            raise ValueError(f"Incompatible shape for key '{k}': ckpt={tuple(v_old.shape)} vs model={tuple(v_new.shape)}")
    return out


def load_warmstart(ck: dict, wm: WorldModel, pi: Policy, critic: Critic) -> dict[str, str]:
    """Warm-start Stage-2 (wm, pi, critic) from a Stage-1 checkpoint via zero-weight input expansion."""
    info = {}
    wm_sd = _expand_linear_state_dict(ck["wm"], wm.state_dict(), weight_key="net.0.weight", norm_prefix="in_norm")
    wm.load_state_dict(wm_sd)
    info["wm"] = f"{ck['wm']['net.0.weight'].shape[1]}->{wm.net[0].weight.shape[1]}"

    pi_sd = _expand_linear_state_dict(ck["pi"], pi.state_dict(), weight_key="dec.0.weight", norm_prefix=None)
    pi.load_state_dict(pi_sd)
    info["pi"] = f"{ck['pi']['dec.0.weight'].shape[1]}->{pi.dec[0].weight.shape[1]}"

    cr_sd = _expand_linear_state_dict(ck["critic"], critic.state_dict(), weight_key="net.0.weight", norm_prefix="norm")
    critic.load_state_dict(cr_sd)
    info["critic"] = f"{ck['critic']['net.0.weight'].shape[1]}->{critic.net[0].weight.shape[1]}"
    return info
