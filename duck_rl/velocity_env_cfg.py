"""URDF_DUCK (大海鸭) 前进、后退及左右转向 Manager-Based RL 环境配置。"""

from __future__ import annotations

import math
from typing import Any, cast

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp

from . import mdp as duck_mdp
from .actions import MidSwingLiftJointPositionActionCfg
from .command_limits import LINEAR_DEADBAND, MAX_FORWARD_SPEED, MAX_REVERSE_SPEED, MAX_YAW_RATE, YAW_DEADBAND
from .commands import DuckVelocityCommandCfg, policy_velocity_command
from .duck_cfg import DUCK_CFG, DUCK_JOINTS


# Disney BDX / Microduck 风格快步频高抬脚参数: 0.56s 周期 (~1.8 Hz, 3.6 步/秒), 4.8cm 鞋底中心步高 (~3.8cm 最低角净空)
GAIT_PERIOD = 0.56
STANCE_RATIO = 0.56
STEP_HEIGHT_REF = 0.052
CROUCH_DZ_REF = 0.014
SWING_HEIGHT = 0.036
IMU_DELAY_S_RANGE = (0.004, 0.028)
ENCODER_DELAY_S_RANGE = (0.002, 0.020)


@configclass
class DuckSceneCfg(InteractiveSceneCfg):
    """平地场景 + 大海鸭 10-DoF 本体 + 全身接触传感器。"""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=1.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = DUCK_CFG.replace(prim_path="{ENV_REGEX_NS}/robot")  # pyright: ignore[reportAttributeAccessIssue]
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/robot/.*",
        # 500 Hz 物理 + 50 Hz 策略 (decimation=10): 10 个物理步 = 20 ms 完整覆盖一个策略拍
        history_length=10,
        track_air_time=True,
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.80, 0.80, 0.80), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.20, 0.20, 0.22), intensity=1200.0),
    )


@configclass
class DuckObservationsCfg:
    """非对称 Actor-Critic 观测: Actor 仅使用实机可直接获取的 IMU + 电机状态 + 相位时钟 (共 41 维)。"""

    @configclass
    class PolicyCfg(ObsGroup):
        velocity_commands = ObsTerm(func=policy_velocity_command, params={"command_name": "base_velocity"})
        base_ang_vel = ObsTerm(
            func=cast(Any, duck_mdp.delayed_imu_ang_vel),
            params={"delay_s_range": IMU_DELAY_S_RANGE, "jitter_s": 0.004},
            noise=Unoise(n_min=-0.35, n_max=0.35),
        )
        projected_gravity = ObsTerm(
            func=cast(Any, duck_mdp.delayed_projected_gravity_imu),
            params={"bias_max": 0.05, "delay_s_range": IMU_DELAY_S_RANGE, "jitter_s": 0.004},
            noise=Unoise(n_min=-0.03, n_max=0.03),
        )
        joint_pos = ObsTerm(
            func=cast(Any, duck_mdp.delayed_joint_pos_rel),
            noise=Unoise(n_min=-0.015, n_max=0.015),
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=DUCK_JOINTS, preserve_order=True),
                "delay_s_range": ENCODER_DELAY_S_RANGE,
                "jitter_s": 0.002,
            },
        )
        joint_vel = ObsTerm(
            func=cast(Any, duck_mdp.delayed_joint_vel_rel),
            noise=Unoise(n_min=-0.85, n_max=0.85),
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=DUCK_JOINTS, preserve_order=True),
                "delay_s_range": ENCODER_DELAY_S_RANGE,
                "jitter_s": 0.002,
            },
        )
        actions = ObsTerm(func=mdp.last_action)
        gait_phase = ObsTerm(
            func=cast(Any, duck_mdp.gait_phase),
            params={"period": GAIT_PERIOD, "offset": 0.5, "cmd_threshold": LINEAR_DEADBAND, "ang_threshold": YAW_DEADBAND},
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=DUCK_JOINTS, preserve_order=True)},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=DUCK_JOINTS, preserve_order=True)},
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.05, n_max=0.05))

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class DuckCommandsCfg:
    """采样站立、向前或向后直行、原地转向及带前后速度的转弯。"""

    base_velocity = DuckVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(8.0, 10.0),
        rel_standing_envs=0.18,
        rel_inplace_turn_envs=0.30,  # 非站立样本中的比例,总体约为 0.82 * 0.30
        inplace_turn_speed=(0.0, MAX_YAW_RATE),
        rel_straight_envs=0.70,  # 行进样本中 70% 为纯直行，其余带转向
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-MAX_REVERSE_SPEED, MAX_FORWARD_SPEED),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-MAX_YAW_RATE, MAX_YAW_RATE),
            heading=None,
        ),
    )


@configclass
class DuckActionsCfg:
    # 与极简部署侧严格一致: 无动作低通滤波 (filter_alpha=1.0)、无停步后处理 (stop_blend_s=0.0)、无抬膝偏置 (boost=0.0)
    joint_pos = MidSwingLiftJointPositionActionCfg(
        asset_name="robot",
        joint_names=DUCK_JOINTS,
        scale=0.5,
        preserve_order=True,
        use_default_offset=True,
        period=GAIT_PERIOD,
        stance_ratio=STANCE_RATIO,
        boost=0.0,
        window=0.15,
        stop_blend_s=0.0,
        delay_steps_range=(0, 0),
        filter_alpha_range=(1.0, 1.0),
    )


@configclass
class DuckRewardsCfg:
    """Disney BDX / Microduck 风格：10-DoF 解析逆解参考轨迹模仿 + 速度跟踪 + 俏皮轻摆稳定性。"""

    termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    alive = RewTerm(func=mdp.is_alive, weight=1.0)

    # ---- 核心 1: 解析逆运动学参考步态模仿 (关节空间 + 脚底笛卡尔空间) ----
    imitation_joint_pos = RewTerm(
        func=cast(Any, duck_mdp.imitation_joint_pos_exp),
        weight=6.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=DUCK_JOINTS, preserve_order=True),
            "period": GAIT_PERIOD,
            "stance_ratio": STANCE_RATIO,
            "step_height": STEP_HEIGHT_REF,
            "crouch_dz": CROUCH_DZ_REF,
            "sway_y": 0.016,
            "sway_roll": 0.07,
            "std": 0.35,
        },
    )
    imitation_joint_l2 = RewTerm(
        func=cast(Any, duck_mdp.imitation_joint_pos_l2),
        weight=-3.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=DUCK_JOINTS, preserve_order=True),
            "period": GAIT_PERIOD,
            "stance_ratio": STANCE_RATIO,
            "step_height": STEP_HEIGHT_REF,
            "crouch_dz": CROUCH_DZ_REF,
            "sway_y": 0.016,
            "sway_roll": 0.07,
        },
    )
    imitation_sole_pos = RewTerm(
        func=cast(Any, duck_mdp.imitation_sole_pos_exp),
        weight=6.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_foot", "right_foot"], preserve_order=True),
            "period": GAIT_PERIOD,
            "stance_ratio": STANCE_RATIO,
            "step_height": STEP_HEIGHT_REF,
            "crouch_dz": CROUCH_DZ_REF,
            "sway_y": 0.016,
            "sway_roll": 0.07,
            "std": 0.032,
            "z_weight": 3.0,
        },
    )

    # ---- 核心 2: 前进速度 + 左右转向角速度跟踪 ----
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=5.0,
        params={"command_name": "base_velocity", "std": 0.18},
    )
    gait_cycle_velocity_error = RewTerm(
        func=cast(Any, duck_mdp.gait_cycle_velocity_error),
        weight=-1.5,
        params={
            "command_name": "base_velocity",
            "period": GAIT_PERIOD,
            "longitudinal_scale": 0.075,
            "lateral_scale": 0.025,
        },
    )
    track_ang_vel_z_exp = RewTerm(
        func=cast(Any, duck_mdp.track_command_yaw_rate_exp),
        weight=4.5,
        params={"command_name": "base_velocity", "std": 0.35},
    )
    ang_vel_z_error_l2 = RewTerm(
        func=cast(Any, duck_mdp.ang_vel_z_error_l2),
        weight=-0.80,
        params={"command_name": "base_velocity"},
    )
    lateral_drift_l2 = RewTerm(
        func=cast(Any, duck_mdp.lateral_drift_l2),
        weight=-0.50,
        params={"command_name": "base_velocity"},
    )
    straight_path_error = RewTerm(
        func=cast(Any, duck_mdp.straight_path_error),
        weight=-3.0,
        params={
            "command_name": "base_velocity",
            "heading_scale_rad": math.radians(10.0),
            "lateral_scale_m": 0.08,
            "sway_margin_m": 0.025,
        },
    )

    # ---- 核心 3: 机身俯仰防扑倒 + 相位耦合俏皮轻摆 (±4.6°) + 微屈膝标称高度 ----
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.14)
    waddle_orientation = RewTerm(
        func=cast(Any, duck_mdp.waddle_orientation_l2),
        weight=-8.0,
        params={
            "command_name": "base_velocity",
            "period": GAIT_PERIOD,
            "stance_ratio": STANCE_RATIO,
            "sway_roll": 0.07,
            "pitch_weight": 1.6,
            "roll_weight": 0.6,
        },
    )
    base_height = RewTerm(
        func=mdp.base_height_l2,
        weight=-80.0,
        params={"target_height": 0.191, "asset_cfg": SceneEntityCfg("robot", body_names="torso")},
    )

    # ---- 触地节律与足底保护 ----
    gait_contact = RewTerm(
        func=cast(Any, duck_mdp.feet_gait_contact),
        weight=1.8,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_foot", "right_foot"], preserve_order=True),
            "period": GAIT_PERIOD,
            "offset": 0.5,
            "stance_ratio": STANCE_RATIO,
            "cmd_threshold": LINEAR_DEADBAND,
            "ang_threshold": YAW_DEADBAND,
        },
    )
    feet_air_time = RewTerm(
        func=cast(Any, duck_mdp.feet_air_time_duck),
        weight=1.5,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_foot", "right_foot"], preserve_order=True),
            "threshold": 0.18,
            "cmd_threshold": LINEAR_DEADBAND,
            "ang_threshold": YAW_DEADBAND,
        },
    )
    swing_sole_clearance = RewTerm(
        func=cast(Any, duck_mdp.phase_sole_height_l2),
        weight=-1800.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_foot", "right_foot"], preserve_order=True),
            "target_height": SWING_HEIGHT,
            "period": GAIT_PERIOD,
            "stance_ratio": STANCE_RATIO,
        },
    )
    mid_swing_clearance = RewTerm(
        func=cast(Any, duck_mdp.mid_swing_clearance),
        weight=4.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_foot", "right_foot"], preserve_order=True),
            "target_height": SWING_HEIGHT,
            "period": GAIT_PERIOD,
            "stance_ratio": STANCE_RATIO,
        },
    )
    mid_swing_foot_drag = RewTerm(
        func=cast(Any, duck_mdp.swing_foot_drag),
        weight=-300.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_foot", "right_foot"], preserve_order=True),
            "min_height": 0.028,
            "reference_height": SWING_HEIGHT,
            "period": GAIT_PERIOD,
            "stance_ratio": STANCE_RATIO,
            "margin": 0.14,
        },
    )
    action_smoothness = RewTerm(func=cast(Any, duck_mdp.action_smoothness_penalty), weight=-0.01)
    swing_contact_penalty = RewTerm(
        func=cast(Any, duck_mdp.swing_phase_contact_penalty),
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_foot", "right_foot"], preserve_order=True),
            "period": GAIT_PERIOD,
            "offset": 0.5,
            "stance_ratio": STANCE_RATIO,
            "margin": 0.06,
        },
    )
    turn_air_penalty = RewTerm(
        func=cast(Any, duck_mdp.turn_air_penalty),
        weight=-4.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_foot", "right_foot"], preserve_order=True),
            "air_thresh": GAIT_PERIOD * (1.0 - STANCE_RATIO) + 0.04,
            "wz_thresh": 0.15,
        },
    )
    feet_com_center = RewTerm(
        func=cast(Any, duck_mdp.feet_com_foreaft_centering),
        weight=-5.0,
        params={
            "command_name": "base_velocity",
            "alpha": 0.06,
            "min_center_x": -0.005,
            "cmd_threshold": LINEAR_DEADBAND,
        },
    )
    foot_pitch_flat = RewTerm(
        func=cast(Any, duck_mdp.foot_pitch_flat_l2),
        weight=-2.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["left_foot", "right_foot"], preserve_order=True)},
    )
    feet_spacing = RewTerm(
        func=cast(Any, duck_mdp.feet_lateral_spacing),
        weight=-15.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_foot", "right_foot"], preserve_order=True),
            "min_spacing": 0.15,
            "max_spacing": 0.25,
        },
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.80,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_foot", "right_foot"], preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_foot", "right_foot"], preserve_order=True),
        },
    )
    foot_landing_impact = RewTerm(
        func=cast(Any, duck_mdp.foot_landing_impact_l2),
        weight=-3.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["left_foot", "right_foot"], preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_foot", "right_foot"], preserve_order=True),
            "near_ground_m": 0.020,
            "free_speed_m_s": 0.060,
            "braking_accel_m_s2": 9.0,
            "force_thresh_n": 60.0,
            "touchdown_window_s": 0.030,
        },
    )

    # ---- 站立回正与 50 Hz 动作平滑正则 ----
    stand_still_posture = RewTerm(
        func=cast(Any, duck_mdp.stand_still_joint_deviation_l1),
        weight=-1.5,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=DUCK_JOINTS, preserve_order=True),
            "cmd_threshold": LINEAR_DEADBAND,
            "ang_threshold": YAW_DEADBAND,
        },
    )
    stand_still_hip_roll = RewTerm(
        func=cast(Any, duck_mdp.stand_still_joint_deviation_l1),
        weight=-3.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["dof_l2_joint_inv", "dof_r2_joint_inv"], preserve_order=True
            ),
            "cmd_threshold": LINEAR_DEADBAND,
            "ang_threshold": YAW_DEADBAND,
        },
    )
    stand_still_base_motion = RewTerm(
        func=cast(Any, duck_mdp.stand_still_base_motion_l2),
        weight=-0.1,
        params={"command_name": "base_velocity", "cmd_threshold": LINEAR_DEADBAND, "ang_threshold": YAW_DEADBAND},
    )
    stand_still_joint_vel = RewTerm(
        func=cast(Any, duck_mdp.stand_still_joint_vel_l2),
        weight=-0.01,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=DUCK_JOINTS, preserve_order=True),
            "cmd_threshold": LINEAR_DEADBAND,
            "ang_threshold": YAW_DEADBAND,
        },
    )
    hip_yaw_straight = RewTerm(
        func=cast(Any, duck_mdp.hip_yaw_straight_deviation_l1),
        weight=-0.30,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=["dof_l1_joint_inv", "dof_r1_joint_inv"]),
            "ang_threshold": YAW_DEADBAND,
        },
    )
    hip_roll_reg = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.80,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["dof_l2_joint_inv", "dof_r2_joint_inv"])},
    )
    shin_contact = RewTerm(
        func=mdp.undesired_contacts,
        weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_shin"]),
            "threshold": 1.0,
        },
    )
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=DUCK_JOINTS, preserve_order=True)},
    )
    # 50 Hz 无滤波直出下的关节加权平滑度与力矩变化率权重: 消除 L2/R2 单拍 ±8° 尖峰与膝盖 ±17 Nm 乒乓冲击，同时保留 4cm 高抬脚
    action_rate_l2 = RewTerm(
        func=cast(Any, duck_mdp.weighted_action_rate_l2),
        weight=-0.38,
        params={"joint_weights": (7.0, 16.0, 1.4, 1.4, 2.0, 7.0, 16.0, 1.4, 1.4, 2.0)},
    )
    action_jerk_l2 = RewTerm(
        func=cast(Any, duck_mdp.action_jerk_l2),
        weight=-0.32,
        params={"joint_weights": (7.0, 16.0, 1.4, 1.4, 2.0, 7.0, 16.0, 1.4, 1.4, 2.0)},
    )
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-2.5e-4)
    dof_torque_rate_l2 = RewTerm(func=cast(Any, duck_mdp.joint_torque_rate_l2), weight=-1.5e-4)
    dof_acc_l2 = RewTerm(func=cast(Any, duck_mdp.joint_acc_step_l2), weight=-1.5e-6)
    joint_high_frequency = RewTerm(
        func=cast(Any, duck_mdp.joint_high_frequency_l2), weight=-1.3, params={"cutoff_hz": 9.0}
    )


@configclass
class DuckTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    illegal_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                # 小腿碰撞盒零位时离地仅 2 cm,稍一下蹲就触地;它由 rewards.shin_contact 惩罚,不作为终止条件
                body_names=["torso", ".*_hip_.*", ".*_thigh"],
            ),
            "threshold": 1.0,
        },
    )
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": 0.95},  # ~54° 倾覆立即终止
    )
    base_height_low = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.155},
    )


@configclass
class DuckEventsCfg:
    """适度域随机化(摩擦、躯干负载、初始状态微扰),提升鲁棒性与真机迁移性。"""

    physics_material = EventTerm(
        func=cast(Any, mdp.randomize_rigid_body_material),
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["torso", ".*_hip_.*", ".*_thigh", ".*_shin"]),
            "static_friction_range": (0.65, 1.15),
            "dynamic_friction_range": (0.55, 1.00),
            "restitution_range": (0.0, 0.20),
            "num_buckets": 64,
        },
    )
    # 地面摩擦系数为 1，乘法合成使每只鞋的采样值成为脚地接触摩擦系数。
    foot_physics_material = EventTerm(
        func=cast(Any, mdp.randomize_rigid_body_material),
        mode="reset",
        params={
            **physics_material.params,
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_foot", "right_foot"]),
            "make_consistent": True,
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso"),
            "mass_distribution_params": (-0.20, 0.30),
            "operation": "add",
        },
    )
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso"),
            "force_range": (0.0, 0.0),
            "torque_range": (0.0, 0.0),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
            "velocity_range": {
                "x": (-0.12, 0.12),
                "y": (-0.08, 0.08),
                "z": (-0.04, 0.04),
                "roll": (-0.12, 0.12),
                "pitch": (-0.12, 0.12),
                "yaw": (-0.20, 0.20),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.05, 0.05),
            "velocity_range": (-0.10, 0.10),
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.15, 0.15), "y": (-0.12, 0.12)}},
    )


@configclass
class DuckCurriculumCfg:
    """从零训练自动爬坡课程：第 700 轮起精炼期 (progress=1.0) 所有权重、高斯参数、指令与延迟均 100% 恢复为本文件定义值。"""

    from_scratch = CurrTerm(
        func=cast(Any, duck_mdp.from_scratch_curriculum),
        params={
            "steps_per_iter": 24,
            "lift_full_iter": 180,
            "cmd_start_iter": 80,
            "cmd_end_iter": 380,
            "delay_start_iter": 150,
            "delay_end_iter": 550,
            "reg_start_iter": 180,
            "reg_end_iter": 700,
        },
    )


@configclass
class DuckRLFlatEnvCfg(ManagerBasedRLEnvCfg):
    scene: DuckSceneCfg = DuckSceneCfg(num_envs=4096, env_spacing=1.5)
    observations: DuckObservationsCfg = DuckObservationsCfg()
    commands: DuckCommandsCfg = DuckCommandsCfg()
    actions: DuckActionsCfg = DuckActionsCfg()
    rewards: DuckRewardsCfg = DuckRewardsCfg()
    terminations: DuckTerminationsCfg = DuckTerminationsCfg()
    events: DuckEventsCfg = DuckEventsCfg()
    curriculum: DuckCurriculumCfg = DuckCurriculumCfg()

    def __post_init__(self):
        # 50 Hz 策略 (Microduck / BDX 同款控制频率) + 500 Hz 显式力矩环物理 (2×1ms 子步):
        # 既使 play_wasd 达到 1.00x 真机实时速度，又使实机 200Hz 线性插值彻底消除锯齿抖振。
        self.decimation = 10
        self.episode_length_s = 20.0
        self.sim.dt = 0.002
        self.sim.render_interval = 20
        self.sim.disable_contact_processing = True  # pyright: ignore[reportAttributeAccessIssue]
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15


@configclass
class DuckRLFlatEnvCfg_PLAY(DuckRLFlatEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 1.5
        self.curriculum.from_scratch = None  # pyright: ignore[reportAttributeAccessIssue]
        self.observations.policy.enable_corruption = False
        self.observations.policy.base_ang_vel.params["delay_s_range"] = (0.010, 0.010)
        self.observations.policy.base_ang_vel.params["jitter_s"] = 0.0
        self.observations.policy.projected_gravity.params["bias_max"] = 0.0
        self.observations.policy.projected_gravity.params["delay_s_range"] = (0.010, 0.010)
        self.observations.policy.projected_gravity.params["jitter_s"] = 0.0
        self.observations.policy.joint_pos.params["delay_s_range"] = (0.006, 0.006)
        self.observations.policy.joint_pos.params["jitter_s"] = 0.0
        self.observations.policy.joint_vel.params["delay_s_range"] = (0.006, 0.006)
        self.observations.policy.joint_vel.params["jitter_s"] = 0.0
        self.actions.joint_pos.delay_steps_range = (0, 0)
        self.actions.joint_pos.filter_alpha_range = (1.0, 1.0)
        for _act in self.scene.robot.actuators.values():
            if hasattr(_act, "torque_lag_hz_range"):
                _act.torque_lag_hz_range = None  # pyright: ignore[reportAttributeAccessIssue]
                _act.cmd_delay_s_range = (0.010, 0.010)  # pyright: ignore[reportAttributeAccessIssue]
                _act.cmd_jitter_s = 0.0  # pyright: ignore[reportAttributeAccessIssue]
        # 同一块平地上的两只鞋使用相同的标称材料；训练时仍逐脚、逐回合随机化。
        shoe = self.events.foot_physics_material
        shoe.mode = "startup"
        for prop in ("static_friction_range", "dynamic_friction_range", "restitution_range"):
            nominal = sum(shoe.params[prop]) / 2
            shoe.params[prop] = (nominal, nominal)
        shoe.params["num_buckets"] = 1
        self.events.actuator_gains = None  # pyright: ignore[reportAttributeAccessIssue]
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.rel_inplace_turn_envs = 0.0
        self.commands.base_velocity.rel_straight_envs = 0.0
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.rel_heading_envs = 0.0
        self.commands.base_velocity.ranges.lin_vel_x = (0.10, 0.38)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.events.base_external_force_torque = None  # pyright: ignore[reportAttributeAccessIssue]
        self.events.push_robot = None  # pyright: ignore[reportAttributeAccessIssue]
        self.events.reset_base.params["pose_range"] = {}
        self.events.reset_base.params["velocity_range"] = {}
        self.events.reset_robot_joints.params["position_range"] = (0.0, 0.0)
        self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
