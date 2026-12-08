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

from .command_limits import LINEAR_DEADBAND, YAW_DEADBAND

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


def gait_amplitude(cmd: torch.Tensor) -> torch.Tensor:
    """在小指令下缩小步高和重心侧移，达到 0.12 m/s 或 0.35 rad/s 后使用完整步态。"""
    translation = torch.linalg.vector_norm(cmd[:, :2], dim=1) / 0.12
    rotation = cmd[:, 2].abs() / 0.35
    return torch.maximum(translation, rotation).clamp(max=1.0)


class InteractiveGaitClock:
    """键盘起停时从双支撑相位进入步态，短暂停顿保留原有换脚节律。"""

    def __init__(self, period: float, step_dt: float, num_envs: int, device: str):
        self._phase_step = step_dt / period
        self._amplitude_step = min(1.0, step_dt / 0.20)
        self._pause_steps = round(0.40 / step_dt)
        self.phase = torch.zeros(num_envs, device=device)
        self.amplitude = torch.zeros_like(self.phase)
        self._idle_steps = torch.full_like(self.phase, self._pause_steps + 1, dtype=torch.long)

    def advance(self, moving: torch.Tensor, reset: torch.Tensor) -> torch.Tensor:
        idle = torch.where(reset, self._pause_steps + 1, self._idle_steps)
        starting = moving & (idle > self._pause_steps)
        self.phase = torch.where(starting, 0.0, (self.phase + self._phase_step).remainder(1.0))
        amplitude = torch.where(reset, 0.0, self.amplitude)
        self.amplitude = amplitude + (moving.float() - amplitude).clamp(-self._amplitude_step, self._amplitude_step)
        self._idle_steps = torch.where(moving, 0, (idle + 1).clamp_max(self._pause_steps + 1))
        angle = (2.0 * math.pi) * self.phase
        return torch.stack((angle.sin(), angle.cos()), dim=1) * self.amplitude[:, None]


def swing_lift_profile(swing_progress: torch.Tensor) -> torch.Tensor:
    """水平坐标系下的归一化鞋底高度，由平滑的分段垂向速度积分得到。"""
    u = swing_progress.clamp(0.0, 1.0)
    # 前 40% 摆动时间抬脚；从地面到最高点参数化两段，下降段按时间逆向读取。
    rising = u < 0.40
    s = torch.where(rising, u / 0.40, (1.0 - u) / 0.60)
    # 下降段由最高点加速 20%、匀速 5%、制动 75%，在到达地面前逐渐降速。
    rise_ramp = torch.full_like(u, 0.30)
    ground_ramp = torch.where(rising, rise_ramp, 0.75)
    apex_ramp = torch.where(rising, rise_ramp, 0.20)
    total_area = 1.0 - 0.5 * (ground_ramp + apex_ramp)

    # 速度由 smoothstep(x) = 3x² - 2x³ 在零和巡航速度间过渡；
    # 对速度积分并按总面积归一化，使峰值为 1，各连接点的速度和加速度连续。
    x = (s / ground_ramp).clamp(0.0, 1.0)
    y = ((1.0 - s) / apex_ramp).clamp(0.0, 1.0)
    from_ground = ground_ramp * x.pow(3) * (1.0 - 0.5 * x)
    to_apex = apex_ramp * y.pow(3) * (1.0 - 0.5 * y)
    distance = torch.where(s < ground_ramp, from_ground, s - 0.5 * ground_ramp)
    distance = torch.where(s > 1.0 - apex_ramp, total_area - to_apex, distance)
    return distance / total_area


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
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """由速度指令和步态相位生成关节角、机身系鞋底位置及机身横滚参考。

    落脚制动作用在水平航向系的垂向。支撑期保留前进、转向及机身侧摆补偿的
    相对运动，关节速度由完整足端轨迹的逆解决定。
    """
    vx = cmd[:, 0]
    wz = cmd[:, 2]
    moving = ((torch.norm(cmd[:, :2], dim=1) > cmd_threshold) | (torch.abs(wz) > ang_threshold)).float()

    amplitude = gait_amplitude(cmd) * moving
    phase_l = torch.remainder(phase_left, 1.0)
    phase_r = torch.remainder(phase_l + 0.5, 1.0)

    t_stance = stance_ratio * period
    # 有符号步长：后退时支撑脚相对机身向前推，摆动脚向后落。
    step_len = (vx * t_stance).clamp(-0.085, 0.120) * moving
    step_yaw = (wz * t_stance).clamp(-0.45, 0.45) * moving

    # 相位对齐左单腿支撑中点 (center = stance_ratio / 2):
    # 在 ph_l = center 时左脚单腿支撑，世界系下机身向左侧 (+Y) 重心转移并微微左倾 (roll_ref < 0)
    center = 0.5 * stance_ratio
    cos_wave = torch.cos(2.0 * math.pi * (phase_l - center))
    body_sway_y = (sway_y * cos_wave) * amplitude  # >0 表示机身世界系向左 (+Y) 移
    roll_ref = (-sway_roll * cos_wave) * amplitude
    c_r = torch.cos(roll_ref)
    s_r = torch.sin(roll_ref)

    z_stand = -0.205563 + crouch_dz * amplitude

    def _leg_foot_target(ph: torch.Tensor, nom_y: float) -> tuple[torch.Tensor, torch.Tensor]:
        in_stance = ph < stance_ratio
        u_st = (ph / stance_ratio).clamp(0.0, 1.0)
        u_sw = ((ph - stance_ratio) / (1.0 - stance_ratio)).clamp(0.0, 1.0)
        lift = swing_lift_profile(u_sw)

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
        x_base = 0.0202 + (stride_center_x - 0.0202) * amplitude
        x_w = x_base + dx
        y_w = nom_y - body_sway_y
        # 绕航向 Z 轴附加转向引起的落脚圆弧切向位移 (水平航向系)
        c_y = torch.cos(fyaw)
        s_y = torch.sin(fyaw)
        x_yaw = c_y * x_w - s_y * y_w
        y_yaw = s_y * x_w + c_y * y_w
        z_yaw = z_stand + torch.where(in_stance, torch.zeros_like(lift), step_height * lift) * amplitude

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
