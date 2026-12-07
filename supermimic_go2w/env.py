# SPDX-License-Identifier: MIT
"""Isaac Sim 5.1 / Isaac Lab 2.3 batched simulation environment for Unitree Go2-W (V2.1)."""

from __future__ import annotations

import copy

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from robot_lab.assets.unitree import UNITREE_GO2W_CFG

from .mdp import MAX_STEP_REWARD, XI_DIM
from .rotations import mat_to_quat, quat_to_mat, so3_exp
from .spec import (
    ACTION_SCALE_WHEEL,
    ARMATURE_CALF,
    ARMATURE_HIP,
    ARMATURE_THIGH,
    ARMATURE_WHEEL,
    DECIMATION,
    EFFORT_LIMIT_CALF,
    EFFORT_LIMIT_HIP,
    EFFORT_LIMIT_THIGH,
    EFFORT_LIMIT_WHEEL,
    JOINT_FRICTION_LEG,
    JOINT_FRICTION_WHEEL,
    KD_CALF,
    KD_HIP,
    KD_THIGH,
    KD_WHEEL,
    KP_CALF,
    KP_HIP,
    KP_THIGH,
    SIM_DT,
    VEL_LIMIT_CALF,
    VEL_LIMIT_HIP,
    VEL_LIMIT_THIGH,
    WHEEL_VEL_LIMIT,
    RobotSpec,
)


def _t(v):
    return v.torch if hasattr(v, "torch") else v


def make_material(friction: float = 1.0, combine_mode: str = "max") -> sim_utils.RigidBodyMaterialCfg:
    """Ground material. `max` ensures full traction regardless of URDF mesh default friction."""
    return sim_utils.RigidBodyMaterialCfg(
        friction_combine_mode=combine_mode,
        restitution_combine_mode="average",
        static_friction=float(friction),
        dynamic_friction=float(friction),
        restitution=0.0,
    )


def make_sim_cfg(device: str, friction: float = 1.0, combine_mode: str = "max") -> sim_utils.SimulationCfg:
    return sim_utils.SimulationCfg(
        dt=SIM_DT,
        render_interval=DECIMATION,
        device=device,
        physics_material=make_material(friction, combine_mode=combine_mode),
    )


def make_go2w_robot_cfg(
    kp_hip: float = KP_HIP,
    kd_hip: float = KD_HIP,
    use_armature: bool = True,
):
    """Unitree Go2-W config using official URDF kinematics/limits + aligned per-joint actuators.

    Verified byte-identical in kinematics, inertia, collision geometry, and joint limits to
    https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2w_description.
    V2.2 keeps armature=0.0 (matching official robot_lab UNITREE_GO2W_CFG so faceted DAE wheel meshes
    do not transmit 20-25 Hz impacts into the chassis) with light joint friction (0.01 leg / 0.005 wheel)
    and firm lateral hip PD (KP=40, KD=1.2) + compliant thigh/calf suspension PD (KP=25, KD=0.5).
    """
    cfg = copy.deepcopy(UNITREE_GO2W_CFG)
    cfg.spawn.activate_contact_sensors = False
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    a_hip = ARMATURE_HIP if use_armature else 0.0
    a_thigh = ARMATURE_THIGH if use_armature else 0.0
    a_calf = ARMATURE_CALF if use_armature else 0.0
    a_wheel = ARMATURE_WHEEL if use_armature else 0.0
    f_leg = JOINT_FRICTION_LEG if use_armature else 0.0
    f_wheel = JOINT_FRICTION_WHEEL if use_armature else 0.0
    cfg.actuators = {
        "hip": DCMotorCfg(
            joint_names_expr=[".*_hip_joint"],
            effort_limit=EFFORT_LIMIT_HIP,
            saturation_effort=EFFORT_LIMIT_HIP,
            velocity_limit=VEL_LIMIT_HIP,
            stiffness=float(kp_hip),
            damping=float(kd_hip),
            armature=a_hip,
            friction=f_leg,
        ),
        "thigh": DCMotorCfg(
            joint_names_expr=[".*_thigh_joint"],
            effort_limit=EFFORT_LIMIT_THIGH,
            saturation_effort=EFFORT_LIMIT_THIGH,
            velocity_limit=VEL_LIMIT_THIGH,
            stiffness=KP_THIGH,
            damping=KD_THIGH,
            armature=a_thigh,
            friction=f_leg,
        ),
        "calf": DCMotorCfg(
            joint_names_expr=[".*_calf_joint"],
            effort_limit=EFFORT_LIMIT_CALF,
            saturation_effort=EFFORT_LIMIT_CALF,
            velocity_limit=VEL_LIMIT_CALF,
            stiffness=KP_CALF,
            damping=KD_CALF,
            armature=a_calf,
            friction=f_leg,
        ),
        "wheels": ImplicitActuatorCfg(
            joint_names_expr=[".*_foot_joint"],
            effort_limit_sim=EFFORT_LIMIT_WHEEL,
            velocity_limit_sim=WHEEL_VEL_LIMIT,
            stiffness=0.0,
            damping=KD_WHEEL,
            armature=a_wheel,
            friction=f_wheel,
        ),
    }
    return cfg


def _bind_terrain_vertex_color_material(mesh_prim_path: str = "/World/ground/mesh") -> None:
    """Bind a matte UsdPreviewSurface reading `primvars:displayColor` so RTX renders vertex colors cleanly."""
    try:
        import omni.usd
        from pxr import Sdf, UsdShade

        stage = omni.usd.get_context().get_stage()
        mesh_prim = stage.GetPrimAtPath(mesh_prim_path)
        if not mesh_prim.IsValid():
            return
        mat_path = "/World/ground/terrainDisplayMat"
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.88)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set((0.06, 0.06, 0.06))

        reader = UsdShade.Shader.Define(stage, f"{mat_path}/DisplayColorReader")
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
        reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set((0.20, 0.22, 0.25))
        color_out = reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)

        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(mat)
    except Exception as e:  # noqa: BLE001
        print(f"[env] vertex-color terrain material setup skipped ({e})", flush=True)


def make_scene_cfg(
    num_envs: int,
    robot_cfg,
    env_spacing: float = 2.5,
    friction: float = 1.0,
    use_ground_plane: bool = True,
    friction_combine: str = "max",
):
    # Soft studio slate-blue ambient dome + low-angle cross-lit directional sun (~32 deg elevation)
    # so white Go2-W chassis and 5 cm terrain undulations both pop with crisp shading and shadows.
    dome_cfg = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=420.0, color=(0.34, 0.42, 0.54)),
    )
    sun_cfg = AssetBaseCfg(
        prim_path="/World/sun",
        init_state=AssetBaseCfg.InitialStateCfg(rot=(0.844818, -0.125478, 0.468290, 0.226368)),
        spawn=sim_utils.DistantLightCfg(intensity=2200.0, color=(1.0, 0.96, 0.90), angle=1.5),
    )
    if use_ground_plane:
        @configclass
        class _Go2WSceneCfg(InteractiveSceneCfg):
            ground = AssetBaseCfg(
                prim_path="/World/ground",
                spawn=sim_utils.GroundPlaneCfg(
                    size=(400.0, 400.0),
                    color=(0.18, 0.21, 0.25),
                    physics_material=make_material(friction, combine_mode=friction_combine),
                ),
            )
            light = dome_cfg
            sun = sun_cfg
            robot = robot_cfg
    else:
        @configclass
        class _Go2WSceneCfg(InteractiveSceneCfg):
            light = dome_cfg
            sun = sun_cfg
            robot = robot_cfg

    kwargs = dict(num_envs=num_envs, env_spacing=env_spacing, replicate_physics=True)
    try:
        return _Go2WSceneCfg(**kwargs, filter_collisions=True)
    except TypeError:
        return _Go2WSceneCfg(**kwargs)


def make_world(
    sim_cfg,
    num_envs: int,
    env_spacing: float = 2.5,
    friction: float = 1.0,
    terrain=None,
    friction_combine: str = "max",
    kp_hip: float = KP_HIP,
    kd_hip: float = KD_HIP,
    use_armature: bool = True,
):
    robot_cfg = make_go2w_robot_cfg(kp_hip=kp_hip, kd_hip=kd_hip, use_armature=use_armature)
    sim = SimulationContext(sim_cfg)
    if terrain is not None:
        from isaaclab.terrains.utils import create_prim_from_mesh

        mesh = terrain.to_trimesh()
        create_prim_from_mesh(
            "/World/ground",
            mesh,
            physics_material=make_material(friction, combine_mode=friction_combine),
        )
        _bind_terrain_vertex_color_material("/World/ground/mesh")
    scene = InteractiveScene(
        make_scene_cfg(
            num_envs,
            robot_cfg,
            env_spacing=env_spacing,
            friction=friction,
            use_ground_plane=(terrain is None),
            friction_combine=friction_combine,
        )
    )
    sim.reset()
    return sim, scene, scene["robot"]


@torch.no_grad()
def measure_stand_height(
    sim,
    scene,
    robot,
    spec: RobotSpec,
    z_init: float = 0.45,
    steps: int = 100,
    tail: int = 30,
    verbose: bool = True,
) -> tuple[float, float, torch.Tensor]:
    """Hold default standing pose with zero wheel velocity and measure settled root height."""
    N = int(getattr(robot, "num_instances", 1))
    dev = str(getattr(robot, "device", "cuda:0"))
    org = scene.env_origins
    default_q = _t(robot.data.default_joint_pos)[0].clone()
    q = default_q.unsqueeze(0).repeat(N, 1)
    qd = torch.zeros_like(q)

    pose = torch.zeros(N, 7, device=dev)
    pose[:, :3] = org
    pose[:, 2] = org[:, 2] + float(z_init)
    pose[:, 3] = 1.0
    robot.write_root_pose_to_sim(pose, env_ids=None)
    robot.write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), env_ids=None)
    robot.write_joint_state_to_sim(q, qd, None, None)
    scene.update(0.0)

    leg_ids = list(spec.leg_idx)
    wheel_ids = list(spec.wheel_idx)
    leg_t = torch.tensor(leg_ids, dtype=torch.long, device=dev)
    default_leg = default_q[leg_t].unsqueeze(0).expand(N, -1)
    zero_wheel = torch.zeros(N, len(wheel_ids), device=dev)

    zs, cos_t = [], []
    for i in range(steps):
        for _ in range(DECIMATION):
            robot.set_joint_position_target(default_leg, joint_ids=leg_ids)
            robot.set_joint_velocity_target(zero_wheel, joint_ids=wheel_ids)
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(SIM_DT)
        if i >= steps - tail:
            d = robot.data
            p_w = _t(d.root_link_pose_w) if hasattr(d, "root_link_pose_w") else _t(d.root_pose_w)
            zs.append(p_w[:, 2] - org[:, 2])
            cos_t.append(quat_to_mat(p_w[:, 3:7])[:, 2, 2])

    z_t = torch.stack(zs)
    c_t = torch.stack(cos_t)
    z = float(z_t.median(dim=0).values.mean()) if N > 1 else float(z_t.median())
    c = float(c_t.mean())
    q_settled = _t(robot.data.joint_pos)[0].clone()
    if verbose:
        print(f"[settle] after {steps} steps: z_stand={z:.4f} m (z_init={z_init:.3f}), upright cos={c:.4f}", flush=True)
    return z, c, q_settled


class Go2WSim:
    """Vectorized Go2-W simulation wrapper with SuperMimic state/reward/bin-resampling API."""

    def __init__(
        self,
        sim,
        scene,
        robot,
        spec: RobotSpec,
        cmd,
        mdp,
        gamma: float = 0.99,
        eval_mode: bool = False,
        max_episode_steps: int = 500,
        reset_noise: bool = True,
        z_stand: float = 0.40,
        friction: float = 1.0,
        com_random: tuple[float, float, float] = (0.02, 0.02, 0.02),
        com_z_range: tuple[float, float] | None = None,
        friction_range: tuple[float, float] | None = None,
        mass_range: tuple[float, float] = (0.0, 0.0),
        delay_substeps_max: int = 0,
        kp_range: tuple[float, float] = (1.0, 1.0),
        kd_range: tuple[float, float] = (1.0, 1.0),
        push_prob: float = 0.0,
        push_vel: float = 0.35,
        q_bias_max: float = 0.0,
        g_bias_max: float = 0.0,
        w_bias_max: float = 0.0,
        terrain=None,
        verbose: bool = True,
    ):
        self.sim = sim
        self.scene = scene
        self.robot = robot
        self.spec = spec
        self.cmd = cmd
        self.mdp = mdp
        self.terrain = terrain
        self.gamma = float(gamma)
        self.device = cmd.cmd.device
        self.N = int(scene.cfg.num_envs)
        self.eval_mode = bool(eval_mode)
        self.max_episode_steps = int(max_episode_steps) if not eval_mode else 10**9
        self.reset_noise = bool(reset_noise and not eval_mode)
        self.z_stand = float(z_stand)
        self.render_physics = False
        self.delay_substeps_max = 0 if self.eval_mode else int(max(0, min(delay_substeps_max, DECIMATION)))
        self.push_prob = 0.0 if self.eval_mode else float(push_prob)
        self.push_vel = float(push_vel)
        self.q_bias_max = 0.0 if self.eval_mode else float(q_bias_max)
        self.g_bias_max = 0.0 if self.eval_mode else float(g_bias_max)
        self.w_bias_max = 0.0 if self.eval_mode else float(w_bias_max)
        dev = self.device

        if list(robot.joint_names) != list(spec.joint_names):
            raise RuntimeError(
                f"Joint order mismatch between sim and spec:\nsim : {list(robot.joint_names)}\nspec: {spec.joint_names}"
            )

        self.default_q = _t(robot.data.default_joint_pos)[0].clone()
        self.leg_ids = list(spec.leg_idx)
        self.wheel_ids = list(spec.wheel_idx)
        self.leg_t = torch.tensor(self.leg_ids, dtype=torch.long, device=dev)
        self.wheel_t = torch.tensor(self.wheel_ids, dtype=torch.long, device=dev)
        self.q_idx_t = torch.tensor(spec.q_idx, dtype=torch.long, device=dev)
        self.qd_idx_t = torch.tensor(spec.qd_idx, dtype=torch.long, device=dev)
        self.default_leg = self.default_q[self.leg_t]
        self.leg_scales = torch.tensor(spec.leg_action_scales, dtype=torch.float32, device=dev)
        self.nl = len(self.leg_ids)

        # Context xi = [friction(1), com_offset(3), mass_delta(1), delay_frac(1), kp_scale(1), kd_scale(1)]
        xi_dim = int(getattr(mdp, "xi_dim", XI_DIM))
        self.xi = torch.zeros(self.N, xi_dim, device=dev)
        self.xi[:, 0] = float(friction)
        if xi_dim >= 8:
            self.xi[:, 6] = 1.0
            self.xi[:, 7] = 1.0

        self.delay_substeps = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.q_bias = torch.zeros(self.N, spec.nq, device=dev)
        self.g_bias = torch.zeros(self.N, 3, device=dev)
        self.w_bias = torch.zeros(self.N, 3, device=dev)

        self._com_ok = False
        self._mu_ok = False
        self._mass_ok = False
        self._gain_ok = False
        if not self.eval_mode:
            self._setup_com(com_random, com_z_range=com_z_range)
            if friction_range is not None and friction_range[1] > friction_range[0]:
                self._setup_friction(friction_range)
            if mass_range[1] > mass_range[0]:
                self._setup_mass(mass_range)
            if (kp_range[1] > kp_range[0]) or (kd_range[1] > kd_range[0]):
                self._setup_gains(kp_range, kd_range)

        # Episode & adaptive sampling bookkeeping
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, spec.na, device=dev)
        self.a_prev2 = torch.zeros(self.N, spec.na, device=dev)
        self.a_back_prev = torch.zeros(self.N, 3, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.max_step_reward = float(getattr(mdp, "max_step_reward", MAX_STEP_REWARD))
        self.G_max = self.max_step_reward / (1.0 - self.gamma)
        self.bin_G = torch.zeros(cmd.num_bins, device=dev)
        self.bin_w_avg = torch.full((cmd.num_bins,), 1.0 / max(cmd.num_bins, 1), device=dev)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)

        self.reset(torch.arange(self.N, device=dev))
        if verbose:
            t_str = self.terrain.name if self.terrain is not None else "flat"
            dr_str = (
                f"com={'on' if self._com_ok else 'off'} mu={'on' if self._mu_ok else 'off'} "
                f"mass={'on' if self._mass_ok else 'off'} gain={'on' if self._gain_ok else 'off'} "
                f"delay=0..{self.delay_substeps_max}sub push={self.push_prob:.4f}"
            )
            print(
                f"[env] Go2WSim N={self.N} z_stand={self.z_stand:.4f} m terrain={t_str} "
                f"na={spec.na} nq={spec.nq} nd={spec.nd} xi={xi_dim} | DR: {dr_str}",
                flush=True,
            )

    def _setup_com(
        self,
        rng: tuple[float, float, float],
        com_z_range: tuple[float, float] | None = None,
    ) -> None:
        if max(rng) <= 0.0 and (com_z_range is None or com_z_range[0] == com_z_range[1] == 0.0):
            return
        dev = self.device
        try:
            base_ids, _ = self.robot.find_bodies("base")
            if not base_ids:
                return
            base_id = int(base_ids[0])
            z_lo, z_hi = com_z_range if com_z_range is not None else (-rng[2], rng[2])
            gain = torch.stack(
                (
                    torch.empty(self.N, device=dev).uniform_(-rng[0], rng[0]),
                    torch.empty(self.N, device=dev).uniform_(-rng[1], rng[1]),
                    torch.empty(self.N, device=dev).uniform_(z_lo, z_hi),
                ),
                dim=-1,
            )
            coms = self.robot.root_physx_view.get_coms().clone()
            coms[:, base_id, :3] += gain.to(coms.device)
            all_ids = torch.arange(self.N, dtype=torch.int32, device=coms.device)
            self.robot.root_physx_view.set_coms(coms, all_ids)
            self.xi[:, 1:4] = gain
            self._com_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[env] CoM randomization unavailable ({e}); xi com set to 0", flush=True)

    def _setup_friction(self, mu_range: tuple[float, float]) -> None:
        dev = self.device
        try:
            mats = self.robot.root_physx_view.get_material_properties().clone()
            mu = torch.empty(self.N, device=dev).uniform_(float(mu_range[0]), float(mu_range[1]))
            mu_m = mu.to(mats.device).unsqueeze(-1)
            mats[..., 0] = mu_m
            mats[..., 1] = mu_m
            all_ids = torch.arange(self.N, dtype=torch.int32, device=mats.device)
            self.robot.root_physx_view.set_material_properties(mats, all_ids)
            self.xi[:, 0] = mu
            self._mu_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[env] Friction randomization unavailable ({e})", flush=True)

    def _setup_mass(self, mass_range: tuple[float, float]) -> None:
        dev = self.device
        try:
            base_ids, _ = self.robot.find_bodies("base")
            if not base_ids:
                return
            base_id = int(base_ids[0])
            masses = self.robot.root_physx_view.get_masses().clone()
            dm = torch.empty(self.N, device=dev).uniform_(float(mass_range[0]), float(mass_range[1]))
            old_m = masses[:, base_id].clone().clamp_min(1.0)
            new_m = (old_m + dm.to(masses.device)).clamp_min(2.0)
            masses[:, base_id] = new_m
            all_ids = torch.arange(self.N, dtype=torch.int32, device=masses.device)
            self.robot.root_physx_view.set_masses(masses, all_ids)
            try:
                inertias = self.robot.root_physx_view.get_inertias().clone()
                ratio = (new_m / old_m).to(inertias.device)
                inertias[:, base_id] *= ratio.view(-1, *([1] * (inertias.ndim - 2)))
                self.robot.root_physx_view.set_inertias(inertias, all_ids)
            except Exception:  # noqa: BLE001
                pass
            if self.xi.shape[-1] >= 5:
                self.xi[:, 4] = (new_m - old_m).to(dev)
            self._mass_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[env] Mass randomization unavailable ({e})", flush=True)

    def _setup_gains(self, kp_range: tuple[float, float], kd_range: tuple[float, float]) -> None:
        dev = self.device
        try:
            kp_s = torch.empty(self.N, device=dev).uniform_(float(kp_range[0]), float(kp_range[1]))
            kd_s = torch.empty(self.N, device=dev).uniform_(float(kd_range[0]), float(kd_range[1]))
            for name in ("hip", "thigh", "calf"):
                act = self.robot.actuators.get(name) if hasattr(self.robot, "actuators") else None
                if act is None:
                    continue
                if torch.is_tensor(act.stiffness):
                    act.stiffness = act.stiffness * kp_s.to(act.stiffness.device).unsqueeze(-1)
                if torch.is_tensor(act.damping):
                    act.damping = act.damping * kd_s.to(act.damping.device).unsqueeze(-1)
            if hasattr(self.robot, "write_joint_damping_to_sim"):
                kd_w = (KD_WHEEL * kd_s).unsqueeze(-1).expand(self.N, len(self.wheel_ids))
                self.robot.write_joint_damping_to_sim(kd_w, joint_ids=self.wheel_ids)
            if self.xi.shape[-1] >= 8:
                self.xi[:, 6] = kp_s
                self.xi[:, 7] = kd_s
            self._gain_ok = True
        except Exception as e:  # noqa: BLE001
            print(f"[env] Actuator gain randomization unavailable ({e})", flush=True)

    def _root_pose(self, d):
        for name in ("root_link_pose_w", "root_pose_w"):
            v = getattr(d, name, None)
            if v is not None:
                return _t(v)
        raise AttributeError("Cannot find root_link_pose_w / root_pose_w in ArticulationData")

    def _root_vel(self, d):
        for name in ("root_link_vel_w", "root_vel_w"):
            v = getattr(d, name, None)
            if v is not None:
                return _t(v)
        return torch.cat((_t(d.root_lin_vel_w), _t(d.root_ang_vel_w)), dim=-1)

    def state(self):
        d = self.robot.data
        pose = self._root_pose(d)
        vel = self._root_vel(d)
        p = pose[:, :3] if self.terrain is not None else (pose[:, :3] - self.scene.env_origins)
        R = quat_to_mat(pose[:, 3:7])
        jp, jv = _t(d.joint_pos), _t(d.joint_vel)
        return (p, R, vel[:, :3], vel[:, 3:6], jp[:, self.q_idx_t], jv[:, self.qd_idx_t])

    def sample_frames(self, n: int):
        m = self.cmd
        soft = torch.softmax(-20.0 * self.bin_G.clamp(min=0.0, max=self.G_max) / self.G_max, dim=0)
        self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        probs = 0.5 / m.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        end = torch.minimum(start + 50, m.clip_end[m.bin_clip[bins]])
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        return f, bins

    def reset(
        self,
        env_ids: torch.Tensor,
        frames: torch.Tensor | None = None,
        reset_xy: torch.Tensor | None = None,
    ) -> None:
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        if frames is None:
            frames, bins = self.sample_frames(n)
        else:
            bins = self.cmd.frame_bin[frames]

        q = self.default_q.unsqueeze(0).repeat(n, 1).clone()
        qd = torch.zeros(n, self.spec.nj, device=dev)
        if self.reset_noise:
            q[:, self.leg_t] += torch.empty(n, self.nl, device=dev).uniform_(-0.04, 0.04)
            # Keep hip reset noise tiny so resets stay upright & non-splayed
            if self.spec.hip_local_idx:
                hip_art_ids = self.leg_t[torch.tensor(self.spec.hip_local_idx, dtype=torch.long, device=dev)]
                q[:, hip_art_ids] = self.default_q[hip_art_ids] + torch.empty(
                    n, len(self.spec.hip_local_idx), device=dev
                ).uniform_(-0.015, 0.015)
            xy_rng = 0.6 if self.terrain is not None else 0.05
            p = torch.stack(
                (
                    torch.empty(n, device=dev).uniform_(-xy_rng, xy_rng),
                    torch.empty(n, device=dev).uniform_(-xy_rng, xy_rng),
                    torch.empty(n, device=dev).uniform_(-0.01, 0.02),
                ),
                dim=-1,
            )
            rv = torch.stack(
                (
                    torch.empty(n, device=dev).uniform_(-0.04, 0.04),
                    torch.empty(n, device=dev).uniform_(-0.04, 0.04),
                    torch.empty(n, device=dev).uniform_(-3.1416, 3.1416),
                ),
                dim=-1,
            )
            R = so3_exp(rv)
        else:
            p = torch.zeros(n, 3, device=dev)
            R = torch.eye(3, device=dev).expand(n, 3, 3)

        if self.spec.q_lo is not None and self.spec.q_hi is not None:
            q_lo = self.spec.q_lo.to(dev)
            q_hi = self.spec.q_hi.to(dev)
            q[:, self.leg_t] = torch.maximum(torch.minimum(q[:, self.leg_t], q_hi[self.leg_t]), q_lo[self.leg_t])

        if self.terrain is not None:
            if reset_xy is not None:
                xy = reset_xy.to(device=dev, dtype=torch.float32)
            else:
                xy = self.scene.env_origins[env_ids, :2] + p[:, :2]
                xy = torch.stack(
                    (
                        xy[:, 0].clamp(self.terrain.x_min + 3.0, self.terrain.x_max - 3.0),
                        xy[:, 1].clamp(self.terrain.y_min + 3.0, self.terrain.y_max - 3.0),
                    ),
                    dim=-1,
                )
            h_under = self.terrain.max_footprint_height(xy)
            pos_w = torch.stack((xy[:, 0], xy[:, 1], h_under + self.z_stand + p[:, 2]), dim=-1)
            pose = torch.cat((pos_w, mat_to_quat(R)), dim=-1)
        else:
            p = torch.stack((p[:, 0], p[:, 1], self.z_stand + p[:, 2]), dim=-1)
            pose = torch.cat((p + self.scene.env_origins[env_ids], mat_to_quat(R)), dim=-1)

        self.robot.reset(env_ids=env_ids)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q, qd, None, env_ids)
        self.robot.set_joint_position_target(q[:, self.leg_t], joint_ids=self.leg_ids, env_ids=env_ids)
        self.robot.set_joint_velocity_target(qd[:, self.wheel_t], joint_ids=self.wheel_ids, env_ids=env_ids)
        # Note: Do NOT call scene.update(0.0) here! PhysX GPU tensors do not reflect
        # write_root_*_to_sim until the next sim.step(), so scene.update(0.0) would
        # overwrite robot.data.root_link_vel_w with stale pre-reset velocities.

        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = 0.0
        self.a_prev2[env_ids] = 0.0
        self.a_back_prev[env_ids] = 0.0
        self.start_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0
        self.done_eval[env_ids] = False
        self.failed_eval[env_ids] = False

        # Re-randomize per-episode control latency (0..delay_substeps_max) and sensor zero-biases
        if self.delay_substeps_max > 0:
            d_sub = torch.randint(0, self.delay_substeps_max + 1, (n,), device=dev)
            self.delay_substeps[env_ids] = d_sub
            if self.xi.shape[-1] >= 6:
                self.xi[env_ids, 5] = d_sub.float() / float(DECIMATION)
        else:
            self.delay_substeps[env_ids] = 0
            if self.xi.shape[-1] >= 6:
                self.xi[env_ids, 5] = 0.0

        if self.q_bias_max > 0.0:
            self.q_bias[env_ids] = torch.empty(n, self.spec.nq, device=dev).uniform_(-self.q_bias_max, self.q_bias_max)
        else:
            self.q_bias[env_ids] = 0.0
        if self.g_bias_max > 0.0:
            self.g_bias[env_ids, :2] = torch.empty(n, 2, device=dev).uniform_(-self.g_bias_max, self.g_bias_max)
            self.g_bias[env_ids, 2] = 0.0
        else:
            self.g_bias[env_ids] = 0.0
        if self.w_bias_max > 0.0:
            self.w_bias[env_ids] = torch.empty(n, 3, device=dev).uniform_(-self.w_bias_max, self.w_bias_max)
        else:
            self.w_bias[env_ids] = 0.0

    def apply_action(self, a: torch.Tensor) -> None:
        clip = float(self.spec.action_clip)
        a = torch.clamp(a, -clip, clip)
        q_leg = self.default_leg + self.leg_scales * a[:, : self.nl]
        v_wheel = torch.clamp(ACTION_SCALE_WHEEL * a[:, self.nl :], -self.spec.wheel_vel_limit, self.spec.wheel_vel_limit)
        self.robot.set_joint_position_target(q_leg, joint_ids=self.leg_ids)
        self.robot.set_joint_velocity_target(v_wheel, joint_ids=self.wheel_ids)

    def physics(self, a: torch.Tensor, a_prev: torch.Tensor | None = None) -> None:
        # DCMotorCfg (legs) is an explicit actuator in Isaac Lab: write_data_to_sim() and
        # scene.update(SIM_DT) MUST run every physics substep (200 Hz) to compute accurate PD torque.
        use_delay = (a_prev is not None) and (self.delay_substeps_max > 0)
        for sub in range(DECIMATION):
            if use_delay:
                a_eff = torch.where((sub < self.delay_substeps).unsqueeze(-1), a_prev, a)
            else:
                a_eff = a
            self.apply_action(a_eff)
            self.scene.write_data_to_sim()
            self.sim.step(render=self.render_physics)
            self.scene.update(SIM_DT)

    def step(self, a: torch.Tensor) -> dict:
        clip = float(self.spec.action_clip)
        a = torch.clamp(a, -clip, clip)
        S0 = self.state()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        a_prev2 = self.a_prev2.clone()
        a_back_prev = self.a_back_prev.clone()
        ep_step = self.ep_step.clone()

        # Occasional random planar push disturbance (masked out of WM windows via `done | pushed`)
        pushed = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        if (not self.eval_mode) and self.push_prob > 0.0:
            cand = (ep_step > 15) & (torch.rand(self.N, device=self.device) < self.push_prob)
            p_ids = cand.nonzero(as_tuple=False).squeeze(-1)
            if len(p_ids) > 0:
                vel = self._root_vel(self.robot.data)[p_ids].clone()
                vel[:, 0] += torch.empty(len(p_ids), device=self.device).uniform_(-self.push_vel, self.push_vel)
                vel[:, 1] += torch.empty(len(p_ids), device=self.device).uniform_(-self.push_vel, self.push_vel)
                self.robot.write_root_link_velocity_to_sim(vel, env_ids=p_ids)
                pushed[p_ids] = True

        self.physics(a, a_prev=a_prev)

        S1 = self.state()
        clip_end = self.cmd.clip_end[self.cmd.clip_id[f]]
        f1_raw = f + 1
        f1 = torch.minimum(f1_raw, clip_end)
        r, a_back_h, terms = self.mdp.reward(
            S0, S1, f1, a, a_prev, a_back_prev=a_back_prev, a_prev2=a_prev2, terms=True
        )
        term = self.mdp.termination(S1)
        timeout = (f1_raw >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        if self.terrain is not None and not self.eval_mode:
            timeout = timeout | (~self.terrain.in_bounds(S1[0][:, :2], margin=2.0))
        done = term | timeout

        out = {
            "s": self.mdp.flatten_state(S0),
            "s1": self.mdp.flatten_state(S1),
            "a": a.clone(),
            "a_prev": a_prev,
            "a_prev2": a_prev2,
            "a_back": a_back_h.detach().clone(),
            "xi": xi,
            "f": f,
            "r": r,
            "term": term,
            "done": done,
            "pushed": pushed,
            "ep_step": ep_step,
            "terms": terms,
        }

        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev2 = a_prev
        self.a_prev = a.clone()
        self.a_back_prev = a_back_h.detach().clone()

        if self.eval_mode:
            self.failed_eval |= term & ~self.done_eval
            self.done_eval |= done
            return out

        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            T = self.ep_step[ids].float()
            boot = torch.where(
                term[ids],
                torch.zeros_like(T),
                (self.gamma**T) * (self.ep_ret[ids] / T) / (1.0 - self.gamma),
            )
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.max_step_reward)
            self.reset(ids)
        return out
