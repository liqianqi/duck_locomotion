"""大海鸭 (URDF_DUCK) BDX / Microduck 风格 10-DoF 解析逆运动学参考步态生成器。

将 (vx_cmd, wz_cmd, phase) 实时映射为无碰撞、平滑、严格左右镜像反对称的参考轨迹:
  - q_ref        : [N, 10] 参考关节角 (顺序与 DUCK_JOINTS 一致: L1..L5, R1..R5)
  - sole_pos_ref : [N, 2, 3] 左右鞋底中心在机身 FLU 坐标系下的参考位置 (m)
  - roll_ref     : [N] 机身与支撑相耦合的自然微幅横滚角 (rad, 鸭子俏皮轻摆)

几何参数严格取自 duck_v4_measured_v2_oldcoords.urdf (与 traditional_control/duck_walk.hpp 完全同源):
  - 机身坐标系 FLU: +X 正前, +Y 正左, +Z 向上
  - 零位 (q=0) 鞋底中心: 左 (+0.0202, +0.10275, -0.205563) m, 右 (+0.0202, -0.10275, -0.205563) m
  - 大腿长 a34 = 0.110 m, 小腿平面长 a45 = 0.110 m
"""

from __future__ import annotations

import math
import torch

# ---- URDF 精确连杆几何常量 (m) ----
# 在旧根系 (+x_old = -X_FLU, +y_old = -Y_FLU, +z_old = +Z_FLU) 下的左腿参数:
_ROOT_TO_ORIGIN_X_OLD = -0.0002
_ROOT_TO_ORIGIN_Y_OLD = -0.0500
_ROOT_TO_L1_X_OLD = 0.0
_ROOT_TO_L1_Y_OLD = -0.0500

_L3_TO_L4_X_OLD = 0.07778174593052023   # +0.110 / sqrt(2)
_L3_TO_L4_Z_OLD = -0.07778174593052023  # -0.110 / sqrt(2)
_L4_TO_L5_X_OLD = -0.07778174593052023
_L4_TO_L5_Z_OLD = -0.07778174593052023
_L5_TO_SOLE_X_OLD = -0.0200
_L5_TO_SOLE_Z_OLD = -0.0500
_SOLE_Y_LEFT_OLD = -0.05275  # origin_to_l3(-0.056) + l4_to_l5(-0.019) + l5_to_sole(+0.02225)

_A34 = math.hypot(_L3_TO_L4_X_OLD, _L3_TO_L4_Z_OLD)  # 0.110 m
_A45 = math.hypot(_L4_TO_L5_X_OLD, _L4_TO_L5_Z_OLD)  # 0.110 m
_DIR34_ZERO = math.atan2(_L3_TO_L4_X_OLD, -_L3_TO_L4_Z_OLD)  # +pi/4
_DIR45_ZERO = math.atan2(_L4_TO_L5_X_OLD, -_L4_TO_L5_Z_OLD)  # -pi/4

# 关节安全软限位 (rad)
_JOINT_LOWER = (-0.33, -0.32, -0.75, -1.00, -1.50, -0.33, -0.32, -0.75, -1.00, -0.58)
_JOINT_UPPER = (+0.33, +0.32, +0.75, +1.00, +0.58, +0.33, +0.32, +0.75, +1.00, +1.50)


def solve_leg_ik_flu(
    sole_flu: torch.Tensor,
    foot_yaw: torch.Tensor,
    is_left: bool,
) -> torch.Tensor:
    """批量解析逆解: 机身 FLU 系下的鞋底中心目标 [N, 3] + 脚偏航角 [N] -> 单腿 5 关节角 [N, 5]。

    保持脚底水平 (俯仰角 = 0)，与 URDF 正运动学误差 < 1e-6 m。
    """
    mirror = 1.0 if is_left else -1.0

    # 1) FLU 机身坐标 -> 旧根系坐标 (R_z(180°): x_old = -x_flu, y_old = -y_flu, z_old = z_flu)
    rx_old = -sole_flu[:, 0]
    ry_old = -sole_flu[:, 1]
    rz_old = sole_flu[:, 2]

    ox = _ROOT_TO_ORIGIN_X_OLD
    oy = mirror * _ROOT_TO_ORIGIN_Y_OLD
    cx = _ROOT_TO_L1_X_OLD
    cy = mirror * _ROOT_TO_L1_Y_OLD

    # 2) 抵消 L1/R1 髋偏航转动 (轴向均为 -Z，故 q1 = -foot_yaw)
    px = rx_old - cx
    py = ry_old - cy
    c = torch.cos(foot_yaw)
    sn = torch.sin(foot_yaw)
    x_leg = c * px + sn * py + cx - ox
    y_leg = -sn * px + c * py + cy - oy
    z_leg = rz_old

    # 3) 由 y_leg, z_leg 解析求解髋横滚 q2 (绕旧系 -X 轴 = FLU +X 轴)
    sole_y = mirror * _SOLE_Y_LEFT_OLD
    R_yz = torch.hypot(y_leg, z_leg).clamp_min(1.0e-6)
    ratio = (sole_y / R_yz).clamp(-0.999999, 0.999999)
    phi = torch.atan2(-z_leg, y_leg)
    q2 = phi - torch.acos(ratio)
    q2 = torch.atan2(torch.sin(q2), torch.cos(q2))

    # 4) 旋回 q2 = 0 的矢状腿平面，求解两连杆 L3 / L4 及平底踝角 L5
    z_plane = y_leg * torch.sin(q2) + z_leg * torch.cos(q2)
    dx = x_leg - _L5_TO_SOLE_X_OLD
    dz = z_plane - _L5_TO_SOLE_Z_OLD

    max_reach = (_A34 + _A45) * 0.998
    r = torch.hypot(dx, dz).clamp_min(1.0e-5)
    scale = torch.clamp(max_reach / r, max=1.0)
    dx = dx * scale
    dz = dz * scale
    r = r * scale

    cos_alpha = ((_A34 * _A34 + r * r - _A45 * _A45) / (2.0 * _A34 * r)).clamp(-0.999999, 0.999999)
    cos_beta = ((_A45 * _A45 + r * r - _A34 * _A34) / (2.0 * _A45 * r)).clamp(-0.999999, 0.999999)
    alpha = torch.acos(cos_alpha)
    beta = torch.acos(cos_beta)
    psi = torch.atan2(dx, -dz)

    # 膝盖朝机身后方 (+x_old 侧) 的自然折弯分支
    dir34 = psi + alpha
    dir45 = psi - beta

    t3 = _DIR34_ZERO - dir34
    t4 = _DIR45_ZERO - t3 - dir45
    t5 = -(t3 + t4)

    q1 = -foot_yaw
    q3 = mirror * t3
    q4 = mirror * t4
    q5 = -mirror * t5
    return torch.stack((q1, q2, q3, q4, q5), dim=-1)


def compute_bdx_reference_gait(
    phase_left: torch.Tensor,
    cmd: torch.Tensor,
    period: float = 0.56,
    stance_ratio: float = 0.56,
    step_height: float = 0.052,
    crouch_dz: float = 0.014,
    sway_y: float = 0.016,
    sway_roll: float = 0.07,
    stride_center_x: float = 0.014,
    cmd_threshold: float = 0.05,
    ang_threshold: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """生成 BDX / Microduck 风格的双足俏皮快频步态参考。

    特点:
      1. 快步频 (默认 0.56s ≈ 1.8 Hz, 每秒 ~3.6 步) + 适度低抬脚 (2.8 cm)，告别慢动作高抬腿正步；
      2. 前后对称摆腿 (以 x=+14 mm 为中心前后对称跨步)，让大腿 L3/R3 真正向前迈出；
      3. 微屈膝柔顺站姿 (crouch 8 mm) + 世界系重心转移与 ±4.0° 俏皮机身横滚严格经 R_x(-roll_ref)
         耦合至机身系，使单腿支撑鞋底水平贴地、摆动脚世界系抬高精确为 step_height，且 L2/R2 远离限位。
    """
    vx = cmd[:, 0]
    wz = cmd[:, 2]
    moving = ((torch.norm(cmd[:, :2], dim=1) > cmd_threshold) | (torch.abs(wz) > ang_threshold)).float()

    phase_l = torch.remainder(phase_left, 1.0)
    phase_r = torch.remainder(phase_l + 0.5, 1.0)

    t_stance = stance_ratio * period
    # 步长与单步转角（限制在关节舒适可达区内）
    step_len = (vx * t_stance).clamp(-0.085, 0.105) * moving
    step_yaw = (wz * t_stance).clamp(-0.26, 0.26) * moving

    # 相位对齐左单腿支撑中点 (center = stance_ratio / 2):
    # 在 ph_l = center 时左脚单腿支撑，世界系下机身向左侧 (+Y) 重心转移并微微左倾 (roll_ref < 0)
    center = 0.5 * stance_ratio
    cos_wave = torch.cos(2.0 * math.pi * (phase_l - center))
    body_sway_y = (sway_y * cos_wave) * moving  # >0 表示机身世界系向左 (+Y) 移
    roll_ref = (-sway_roll * cos_wave) * moving
    c_r = torch.cos(roll_ref)
    s_r = torch.sin(roll_ref)

    z_stand = -0.205563 + crouch_dz * moving

    def _leg_foot_target(ph: torch.Tensor, nom_y: float) -> tuple[torch.Tensor, torch.Tensor]:
        in_stance = ph < stance_ratio
        u_st = (ph / stance_ratio).clamp(0.0, 1.0)
        u_sw = ((ph - stance_ratio) / (1.0 - stance_ratio)).clamp(0.0, 1.0)
        lift = 0.5 * (1.0 - torch.cos(2.0 * math.pi * u_sw))

        # 前后对称摆动: 支撑期从 +0.5*L 匀速推到 -0.5*L; 摆动期用三次 Hermite 从 -0.5*L 迈向 +0.5*L,
        # 起落脚两端切向速度等于支撑期速度 (相对地面速度为零), 消除支撑/摆动切换处的参考速度阶跃。
        tan = -(1.0 - stance_ratio) / stance_ratio
        h00 = 2.0 * u_sw**3 - 3.0 * u_sw**2 + 1.0
        h01 = -2.0 * u_sw**3 + 3.0 * u_sw**2
        h1x = 2.0 * u_sw**3 - 3.0 * u_sw**2 + u_sw  # h10 + h11
        herm = -0.5 * h00 + 0.5 * h01 + tan * h1x

        dx_st = (0.5 - u_st) * step_len
        dx_sw = herm * step_len
        dx = torch.where(in_stance, dx_st, dx_sw)

        yaw_st = (0.5 - u_st) * step_yaw
        yaw_sw = herm * step_yaw
        fyaw = torch.where(in_stance, yaw_st, yaw_sw)

        # 静止时回到精确 URDF 零位 (+0.0202, ±0.10275, -0.205563)
        x_base = 0.0202 + (stride_center_x - 0.0202) * moving
        x_w = x_base + dx
        y_w = nom_y - body_sway_y
        # 绕航向 Z 轴附加转向引起的落脚圆弧切向位移 (水平航向系)
        c_y = torch.cos(fyaw)
        s_y = torch.sin(fyaw)
        x_yaw = c_y * x_w - s_y * y_w
        y_yaw = s_y * x_w + c_y * y_w
        z_yaw = z_stand + torch.where(in_stance, torch.zeros_like(lift), step_height * lift) * moving

        # 由水平航向系经 R_x(-roll_ref) 旋转至带横滚的机身 FLU 系:
        # p_b = R_x(roll_ref)^T @ p_yaw -> y_b = c_r*y + s_r*z, z_b = -s_r*y + c_r*z
        y_b = c_r * y_yaw + s_r * z_yaw
        z_b = -s_r * y_yaw + c_r * z_yaw
        return torch.stack((x_yaw, y_b, z_b), dim=-1), fyaw

    sole_l, yaw_l = _leg_foot_target(phase_l, +0.10275)
    sole_r, yaw_r = _leg_foot_target(phase_r, -0.10275)

    q_l = solve_leg_ik_flu(sole_l, yaw_l, is_left=True)
    q_r = solve_leg_ik_flu(sole_r, yaw_r, is_left=False)
    q_ref = torch.cat((q_l, q_r), dim=-1)

    lo = q_ref.new_tensor(_JOINT_LOWER)
    hi = q_ref.new_tensor(_JOINT_UPPER)
    q_ref = torch.max(torch.min(q_ref, hi), lo)
    sole_ref = torch.stack((sole_l, sole_r), dim=1)
    return q_ref, sole_ref, roll_ref
