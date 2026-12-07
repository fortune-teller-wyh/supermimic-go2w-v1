# SPDX-License-Identifier: MIT
"""Unitree Go2-W robot specification, joint indexing, and official URDF actuator constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch

# Timing (matches Isaac Lab / robot_lab UnitreeGo2W configs: 200 Hz physics, 50 Hz control)
SIM_DT = 0.005
DECIMATION = 4
CONTROL_DT = SIM_DT * DECIMATION  # 0.02 s

# Actuator parameters aligned with official unitree_ros go2w_description.urdf (V2.2):
#   hip:   firm lateral PD (KP=40, KD=1.2) to counter ~5.4 Nm gravity sag while keeping healthy
#          phase margin under real 10-20 ms control latency; effort=23.7 Nm, vel=30.1 rad/s
#   thigh: compliant suspension PD (KP=25, KD=0.5); effort=23.7 Nm, vel=30.1 rad/s
#   calf:  compliant suspension PD (KP=25, KD=0.5) with true official URDF knee effort ceiling
#          (effort=35.55 Nm, vel=20.07 rad/s) so active suspension never saturates or transmits shocks
#   wheels: effort=23.7 Nm, vel=30.1 rad/s (velocity controlled)
# Note on armature: official URDF wheel colliders are faceted DAE meshes (wheel iyy=0.0012 kg*m^2);
# large synthetic armature (0.01-0.02) amplifies 20-25 Hz wheel-facet impacts into the chassis,
# so armature stays 0.0 (matching robot_lab UNITREE_GO2W_CFG) with light joint friction (0.01/0.005).
KP_HIP = 40.0
KD_HIP = 1.2
EFFORT_LIMIT_HIP = 23.7
VEL_LIMIT_HIP = 30.1
ARMATURE_HIP = 0.0

KP_THIGH = 25.0
KD_THIGH = 0.5
EFFORT_LIMIT_THIGH = 23.7
VEL_LIMIT_THIGH = 30.1
ARMATURE_THIGH = 0.0

KP_CALF = 25.0
KD_CALF = 0.5
EFFORT_LIMIT_CALF = 35.55
VEL_LIMIT_CALF = 20.07
ARMATURE_CALF = 0.0

# Legacy scalar aliases kept for backward compatibility
KP_LEG = KP_THIGH
KD_LEG = KD_THIGH
EFFORT_LIMIT_LEG = EFFORT_LIMIT_THIGH
VEL_LIMIT_LEG = VEL_LIMIT_THIGH

KD_WHEEL = 0.5
EFFORT_LIMIT_WHEEL = 23.7
WHEEL_VEL_LIMIT = 30.1
ARMATURE_WHEEL = 0.0
JOINT_FRICTION_LEG = 0.01
JOINT_FRICTION_WHEEL = 0.005

# Action scaling (V2.1 Plan A): compact hip authority (+/-0.30 rad max) paired with KP_HIP=50
# lets the policy cancel gravity sag effortlessly (~0.10 rad) without saturating or splaying sideways,
# while preserving full thigh/calf stroke for undulating-terrain active suspension.
ACTION_SCALE_HIP = 0.10
ACTION_SCALE_LEG = 0.30
ACTION_SCALE_WHEEL = 10.0
ACTION_CLIP = 3.0  # +/-0.30 rad hip, +/-0.90 rad thigh/calf, +/-30.1 rad/s wheels

# Back-center point offset in base link frame [m].
# From official unitree_ros go2w_description.urdf: base box is (0.3762, 0.0935, 0.114),
# so the center of the top back shell is at (0.0, 0.0, 0.06).
DEFAULT_BACK_OFFSET = (0.0, 0.0, 0.06)

# Official Go2-W kinematic geometry (from unitree_ros/robots/go2w_description/urdf/go2w_description.urdf)
# Leg order for wheel forward kinematics: FL, FR, RL, RR
LEG_PREFIXES = ("FL", "FR", "RL", "RR")
HIP_OFFSETS_B = (
    (0.1934, 0.0465, 0.0),   # FL
    (0.1934, -0.0465, 0.0),  # FR
    (-0.1934, 0.0465, 0.0),  # RL
    (-0.1934, -0.0465, 0.0), # RR
)
THIGH_Y_OFFSET = 0.0955       # hip -> thigh lateral offset [m]
WHEEL_Y_EXTRA = 0.0508        # thigh/calf -> wheel center extra lateral offset [m]
THIGH_LENGTH = 0.2130         # thigh -> calf [m]
CALF_LENGTH = 0.2264          # calf -> foot_joint axle [m]
WHEEL_RADIUS = 0.0860         # effective wheel tire radius [m]
WHEEL_HALF_WIDTH = 0.0260     # wheel half thickness [m]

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
    leg_action_scales: list[float]  # per-leg action scale (0.10 hip, 0.30 thigh/calf)
    hip_local_idx: list[int] = field(default_factory=list)       # indices into 12-dim q_leg (4)
    thigh_local_idx: list[int] = field(default_factory=list)     # indices into 12-dim q_leg (4)
    calf_local_idx: list[int] = field(default_factory=list)      # indices into 12-dim q_leg (4)
    leg_triplets: list[tuple[int, int, int]] = field(default_factory=list)  # [(hip,thigh,calf)] for FL,FR,RL,RR
    leg_kp: list[float] = field(default_factory=list)
    leg_kd: list[float] = field(default_factory=list)
    leg_effort_limit: list[float] = field(default_factory=list)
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
        hip_s = self.leg_action_scales[self.hip_local_idx[0]] if self.hip_local_idx else ACTION_SCALE_HIP
        calf_e = self.leg_effort_limit[self.calf_local_idx[0]] if self.calf_local_idx else EFFORT_LIMIT_CALF
        return (
            f"Go2W RobotSpec: nj={self.nj} (legs={self.nl}, wheels={self.nw}) | "
            f"state q={self.nq} qd={self.nd} act={self.na} | "
            f"hip_scale={hip_s:.2f} calf_effort={calf_e:.2f}Nm | "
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
            "hip_local_idx": list(self.hip_local_idx),
            "thigh_local_idx": list(self.thigh_local_idx),
            "calf_local_idx": list(self.calf_local_idx),
            "leg_triplets": [list(t) for t in self.leg_triplets],
            "leg_kp": list(self.leg_kp),
            "leg_kd": list(self.leg_kd),
            "leg_effort_limit": list(self.leg_effort_limit),
            "back_offset": list(self.back_offset),
            "sim_dt": float(self.sim_dt),
            "decimation": int(self.decimation),
            "control_dt": float(self.control_dt),
            "action_scale_wheel": float(ACTION_SCALE_WHEEL),
            "kd_wheel": float(KD_WHEEL),
            "effort_limit_wheel": float(EFFORT_LIMIT_WHEEL),
            "wheel_vel_limit": float(self.wheel_vel_limit),
            "action_clip": float(self.action_clip),
            "armature": {
                "hip": float(ARMATURE_HIP),
                "thigh": float(ARMATURE_THIGH),
                "calf": float(ARMATURE_CALF),
                "wheel": float(ARMATURE_WHEEL),
            },
        }


def is_wheel_joint(name: str) -> bool:
    return name.endswith("_foot_joint") or "wheel" in name.lower()


def build_spec(
    joint_names: Sequence[str],
    q_lo: torch.Tensor | None = None,
    q_hi: torch.Tensor | None = None,
    back_offset: tuple[float, float, float] = DEFAULT_BACK_OFFSET,
    hip_action_scale: float = ACTION_SCALE_HIP,
    leg_action_scale: float = ACTION_SCALE_LEG,
    kp_hip: float = KP_HIP,
    kd_hip: float = KD_HIP,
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

    leg_names = [names[i] for i in leg_idx]
    leg_scales: list[float] = []
    hip_local: list[int] = []
    thigh_local: list[int] = []
    calf_local: list[int] = []
    leg_kp: list[float] = []
    leg_kd: list[float] = []
    leg_effort: list[float] = []

    for loc, n in enumerate(leg_names):
        if "_hip_" in n:
            hip_local.append(loc)
            leg_scales.append(float(hip_action_scale))
            leg_kp.append(float(kp_hip))
            leg_kd.append(float(kd_hip))
            leg_effort.append(EFFORT_LIMIT_HIP)
        elif "_thigh_" in n:
            thigh_local.append(loc)
            leg_scales.append(float(leg_action_scale))
            leg_kp.append(KP_THIGH)
            leg_kd.append(KD_THIGH)
            leg_effort.append(EFFORT_LIMIT_THIGH)
        elif "_calf_" in n:
            calf_local.append(loc)
            leg_scales.append(float(leg_action_scale))
            leg_kp.append(KP_CALF)
            leg_kd.append(KD_CALF)
            leg_effort.append(EFFORT_LIMIT_CALF)
        else:
            leg_scales.append(float(leg_action_scale))
            leg_kp.append(KP_THIGH)
            leg_kd.append(KD_THIGH)
            leg_effort.append(EFFORT_LIMIT_THIGH)

    # Order-independent FL/FR/RL/RR -> (hip_loc, thigh_loc, calf_loc) lookup for wheel FK
    name_to_loc = {n: loc for loc, n in enumerate(leg_names)}
    triplets: list[tuple[int, int, int]] = []
    for pfx in LEG_PREFIXES:
        h_k, t_k, c_k = f"{pfx}_hip_joint", f"{pfx}_thigh_joint", f"{pfx}_calf_joint"
        if h_k in name_to_loc and t_k in name_to_loc and c_k in name_to_loc:
            triplets.append((name_to_loc[h_k], name_to_loc[t_k], name_to_loc[c_k]))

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
        hip_local_idx=hip_local,
        thigh_local_idx=thigh_local,
        calf_local_idx=calf_local,
        leg_triplets=triplets,
        leg_kp=leg_kp,
        leg_kd=leg_kd,
        leg_effort_limit=leg_effort,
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
