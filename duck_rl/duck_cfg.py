"""URDF_DUCK (大海鸭) 10-DoF 双足机器人 Articulation 配置。

策略接口采用旧 v4 URDF 的关节角:
  - 顺序为 L1..L5, R1..R5 (rad)。部署驱动负责在 URDF 角和编码器角之间应用每轴标定的符号与零偏。
  - 基座 torso 采用标准 FLU 坐标系(+x 正前,+y 正左,+z 向上)
  - L1..L4 / R1..R4 为 RobStride RS02 (峰值扭矩 17 N·m, 限速 33 rad/s)
  - L5 / R5 为 RobStride RS05(峰值扭矩 5.5 N·m, 限速 33 rad/s)
  - 零位 (q=0) 即为膝弯曲 90°、鞋底完全水平的标称站立姿态(鞋底 z = -0.20556 m)
"""

from __future__ import annotations

from pathlib import Path

import isaaclab.sim as sim_utils
from .actuators import TorqueLagActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

# 由 RL_Code/merge_masses_old_urdf.py 从顶层 duck_v4_measured_v2/robot_print.urdf
# 生成。oldcoords 指控制接口的连杆坐标；外观、凸包、质量与惯量均来自实测版 CAD。
_DUCK_URDF_PATH = str(
    Path(__file__).resolve().parents[1] / "assets" / "duck_v4_measured_v2" / "duck_v4_measured_v2_oldcoords.urdf"
)

# 与 motor.cpp::defaultDuckJoints() 完全一致的 10 关节顺序
DUCK_JOINTS = [
    "dof_l1_joint_inv",  # 0: L1 左髋偏航 (RS02, ±20°)
    "dof_l2_joint_inv",  # 1: L2 左髋横滚 (RS02, ±20°)
    "dof_l3_joint",      # 2: L3 左髋俯仰 (RS02, ±45°)
    "dof_l4_joint_inv",  # 3: L4 左膝俯仰 (RS02, ±60°)
    "dof_l5_joint_inv",  # 4: L5 左踝俯仰 (RS05, -90°~+35°)
    "dof_r1_joint_inv",  # 5: R1 右髋偏航 (RS02, ±20°)
    "dof_r2_joint_inv",  # 6: R2 右髋横滚 (RS02, ±20°)
    "dof_r3_joint",      # 7: R3 右髋俯仰 (RS02, ±45°, 轴向与左腿相反)
    "dof_r4_joint_inv",  # 8: R4 右膝俯仰 (RS02, ±60°, 轴向与左腿相反)
    "dof_r5_joint_inv",  # 9: R5 右踝俯仰 (RS05, -35°~+90°, 轴向与左腿相反)
]

# 实测版 TPU 鞋网格的底面中心，在 left_foot / right_foot 局部坐标系中（m，舍入至 1 µm）。
LEFT_SOLE_OFFSET = (-0.0200, 0.02225, -0.0500)
RIGHT_SOLE_OFFSET = (-0.0200, -0.02225, -0.0500)

# CAN 下行基础延迟，按 2 ms 物理子步采样；每策略拍另有 ±2 ms 抖动。
CMD_DELAY_S_RANGE = (0.004, 0.022)

DUCK_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=_DUCK_URDF_PATH,
        fix_base=False,
        merge_fixed_joints=False,
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # 零位鞋底位于 torso 下方 0.20556 m,出生高度取 0.210 m 预留 4.4 mm 离地间隙
        pos=(0.0, 0.0, 0.210),
        joint_pos={name: 0.0 for name in DUCK_JOINTS},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.90,
    actuators={
        "hip_yaw_roll": TorqueLagActuatorCfg(
            joint_names_expr=["dof_l1_joint_inv", "dof_l2_joint_inv", "dof_r1_joint_inv", "dof_r2_joint_inv"],
            armature=0.0042,
            effort_limit=17.0,
            velocity_limit_sim=33.0,
            stiffness=60.0,
            damping=1.5,
            friction=0.15,
            dynamic_friction=0.12,
            viscous_friction=0.04,
            torque_lag_hz=85.0,
            torque_lag_hz_range=(55.0, 135.0),
            cmd_delay_s_range=CMD_DELAY_S_RANGE,
            cmd_jitter_s=0.002,
            lag_substeps=2,
            lag_dt=0.001,
            sim_dt=0.002,
        ),
        "hip_knee_pitch": TorqueLagActuatorCfg(
            joint_names_expr=["dof_l3_joint", "dof_l4_joint_inv", "dof_r3_joint", "dof_r4_joint_inv"],
            armature=0.0042,
            effort_limit=17.0,
            velocity_limit_sim=33.0,
            stiffness=80.0,
            damping=1.8,
            friction=0.22,
            dynamic_friction=0.18,
            viscous_friction=0.06,
            torque_lag_hz=85.0,
            torque_lag_hz_range=(55.0, 135.0),
            cmd_delay_s_range=CMD_DELAY_S_RANGE,
            cmd_jitter_s=0.002,
            lag_substeps=2,
            lag_dt=0.001,
            sim_dt=0.002,
        ),
        "ankle_pitch": TorqueLagActuatorCfg(
            joint_names_expr=["dof_l5_joint_inv", "dof_r5_joint_inv"],
            armature=0.0012,
            effort_limit=5.5,
            velocity_limit_sim=33.0,
            stiffness=30.0,
            damping=0.8,
            friction=0.08,
            dynamic_friction=0.06,
            viscous_friction=0.02,
            torque_lag_hz=85.0,
            torque_lag_hz_range=(55.0, 135.0),
            cmd_delay_s_range=CMD_DELAY_S_RANGE,
            cmd_jitter_s=0.002,
            lag_substeps=2,
            lag_dt=0.001,
            sim_dt=0.002,
        ),
    },
)
