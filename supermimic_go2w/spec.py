# SPDX-License-Identifier: MIT
"""Unitree Go2-W robot specification, joint indexing, and actuator constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

# Timing (matches Isaac Lab / robot_lab UnitreeGo2W configs: 200 Hz physics, 50 Hz control)
SIM_DT = 0.005
DECIMATION = 4
CONTROL_DT = SIM_DT * DECIMATION  # 0.02 s

# Actuator parameters (matches robot_lab/assets/unitree.py UNITREE_GO2W_CFG)
KP_LEG = 25.0
KD_LEG = 0.5
EFFORT_LIMIT_LEG = 23.5
VEL_LIMIT_LEG = 30.0

KD_WHEEL = 0.5
EFFORT_LIMIT_WHEEL = 23.5
WHEEL_VEL_LIMIT = 30.0

# Action scaling: balanced O(1) scale across legs and wheels
ACTION_SCALE_HIP = 0.15
ACTION_SCALE_LEG = 0.30
ACTION_SCALE_WHEEL = 10.0
ACTION_CLIP = 3.0  # +/-0.45 rad hip, +/-0.90 rad thigh/calf, +/-30 rad/s wheels

# Back-center point offset in base link frame [m].
# From go2w_description.urdf: base collision box is (0.3762, 0.0935, 0.114) centered at (0, 0, 0),
# so the center of the top back shell is at (0.0, 0.0, 0.06).
DEFAULT_BACK_OFFSET = (0.0, 0.0, 0.06)

# Default canonical joint ordering (used for CPU unit tests when Isaac Sim is not running)
CANONICAL_LEG_JOINTS = (
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
)
CANONICAL_WHEEL_JOINTS = (
    "FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint",
)
CANONICAL_JOINTS = CANONICAL_LEG_JOINTS + CANONICAL_WHEEL_JOINTS

# Default standing joint angles (matches UNITREE_GO2W_CFG.init_state.joint_pos)
DEFAULT_JOINT_POS_MAP = {
    "hip": 0.0,
    "thigh": 0.8,
    "calf": -1.5,
    "foot": 0.0,
}


@dataclass
class RobotSpec:
    """Explicit separation between bounded leg positions (q) and all joint velocities (qd).

    Wheel angles rotate continuously without bound and MUST be excluded from `q_idx`
    so world-model state normalization and multi-step rollouts stay bounded.
    """

    joint_names: list[str]
    leg_idx: list[int]          # indices into articulation joints (12)
    wheel_idx: list[int]        # indices into articulation joints (4)
    q_idx: list[int]            # indices kept in state.q (12 leg joints, NO wheels)
    qd_idx: list[int]           # indices kept in state.qd (12 leg + 4 wheel = 16)
    leg_action_scales: list[float]  # per-leg action scale (0.125 hip, 0.25 thigh/calf)
    q_lo: torch.Tensor | None = None
    q_hi: torch.Tensor | None = None
    back_offset: tuple[float, float, float] = DEFAULT_BACK_OFFSET
    sim_dt: float = SIM_DT
    decimation: int = DECIMATION
    control_dt: float = CONTROL_DT
    wheel_vel_limit: float = WHEEL_VEL_LIMIT
    action_clip: float = ACTION_CLIP
    extra: dict = field(default_factory=dict)

    @property
    def nj(self) -> int:
        return len(self.joint_names)

    @property
    def nl(self) -> int:
        return len(self.leg_idx)

    @property
    def nw(self) -> int:
        return len(self.wheel_idx)

    @property
    def nq(self) -> int:
        return len(self.q_idx)

    @property
    def nd(self) -> int:
        return len(self.qd_idx)

    @property
    def na(self) -> int:
        return self.nl + self.nw

    def describe(self) -> str:
        return (
            f"Go2W RobotSpec: nj={self.nj} (legs={self.nl}, wheels={self.nw}) | "
            f"state q={self.nq} qd={self.nd} act={self.na} | "
            f"r_back={self.back_offset} | dt={self.control_dt:.3f}s"
        )

    def to_meta(self) -> dict:
        return {
            "joint_names": list(self.joint_names),
            "leg_idx": list(self.leg_idx),
            "wheel_idx": list(self.wheel_idx),
            "q_idx": list(self.q_idx),
            "qd_idx": list(self.qd_idx),
            "leg_action_scales": list(self.leg_action_scales),
            "back_offset": list(self.back_offset),
            "sim_dt": float(self.sim_dt),
            "decimation": int(self.decimation),
            "control_dt": float(self.control_dt),
            "wheel_vel_limit": float(self.wheel_vel_limit),
            "action_clip": float(self.action_clip),
        }


def is_wheel_joint(name: str) -> bool:
    return name.endswith("_foot_joint") or "wheel" in name.lower()


def build_spec(
    joint_names: Sequence[str],
    q_lo: torch.Tensor | None = None,
    q_hi: torch.Tensor | None = None,
    back_offset: tuple[float, float, float] = DEFAULT_BACK_OFFSET,
) -> RobotSpec:
    """Build RobotSpec directly from the articulation's runtime `joint_names`."""
    names = [str(n) for n in joint_names]
    leg_idx = [i for i, n in enumerate(names) if not is_wheel_joint(n)]
    wheel_idx = [i for i, n in enumerate(names) if is_wheel_joint(n)]
    if len(leg_idx) != 12 or len(wheel_idx) != 4:
        raise ValueError(
            f"Expected 12 leg joints and 4 wheel joints for Go2-W, got "
            f"legs={len(leg_idx)} ({[names[i] for i in leg_idx]}), "
            f"wheels={len(wheel_idx)} ({[names[i] for i in wheel_idx]})."
        )
    leg_scales = [ACTION_SCALE_HIP if "_hip_" in names[i] else ACTION_SCALE_LEG for i in leg_idx]
    # Keep state q = leg_idx order, state qd = leg_idx + wheel_idx order (matches action order!)
    q_idx = list(leg_idx)
    qd_idx = list(leg_idx) + list(wheel_idx)
    return RobotSpec(
        joint_names=names,
        leg_idx=leg_idx,
        wheel_idx=wheel_idx,
        q_idx=q_idx,
        qd_idx=qd_idx,
        leg_action_scales=leg_scales,
        q_lo=q_lo,
        q_hi=q_hi,
        back_offset=tuple(float(x) for x in back_offset),
    )


def default_joint_pos_for_names(joint_names: Sequence[str], device: str = "cpu") -> torch.Tensor:
    vals = []
    for n in joint_names:
        if "_hip_" in n:
            vals.append(DEFAULT_JOINT_POS_MAP["hip"])
        elif "_thigh_" in n:
            vals.append(DEFAULT_JOINT_POS_MAP["thigh"])
        elif "_calf_" in n:
            vals.append(DEFAULT_JOINT_POS_MAP["calf"])
        else:
            vals.append(DEFAULT_JOINT_POS_MAP["foot"])
    return torch.tensor(vals, dtype=torch.float32, device=device)
