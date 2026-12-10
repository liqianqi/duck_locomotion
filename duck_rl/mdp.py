"""URDF_DUCK (大海鸭) 专用观测与奖励项。

专门针对大海鸭物理结构定制:
  1. 踝关节坐标系 (left_foot / right_foot) 位于鞋底上方 50 mm, 抬脚高度与落脚点均按真实鞋底中心
     (LEFT_SOLE_OFFSET / RIGHT_SOLE_OFFSET) 计算世界坐标,避免把零位 50 mm 踝高误判为抬脚;
  2. 5-DoF 腿无踝横滚关节,侧向重心转移必然引起脚掌横滚倾斜,故脚底姿态惩罚仅约束矢状面俯仰
     (pitch),不惩罚横滚 (roll);
  3. 移动门控同时包含线速度与偏航角速度,确保原地左/右转时
     步态奖励正常激活、站立锁定自动释放。
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from functools import lru_cache

import torch

from isaaclab.assets import Articulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import CurriculumTermCfg, ManagerTermBase, ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply, quat_apply_inverse, wrap_to_pi, yaw_quat

from .command_limits import LINEAR_DEADBAND, YAW_DEADBAND
from .duck_cfg import DUCK_JOINTS, LEFT_SOLE_OFFSET, RIGHT_SOLE_OFFSET
from .reference_gait import compute_bdx_reference_gait, gait_amplitude, swing_lift_profile


def _cmd_moving(
    env: ManagerBasedRLEnv,
    command_name: str,
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
) -> torch.Tensor:
    """判定当前指令是否要求移动(前进 或 左/右转向)。"""
    cmd = env.command_manager.get_command(command_name)
    lin = torch.norm(cmd[:, :2], dim=1) > cmd_threshold
    ang = torch.abs(cmd[:, 2]) > ang_threshold
    return lin | ang


def _cmd_moving_linear(
    env: ManagerBasedRLEnv,
    command_name: str,
    cmd_threshold: float = LINEAR_DEADBAND,
) -> torch.Tensor:
    """仅线速度移动门控(用于跨步 overstep 等只在有平移方向时有意义的项)。"""
    cmd = env.command_manager.get_command(command_name)
    return torch.norm(cmd[:, :2], dim=1) > cmd_threshold


def _leg_phase(
    env: ManagerBasedRLEnv,
    period: float,
    offset: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """无状态双腿相位时钟 [0, 1),观测与奖励严格同步。"""
    t = (env.episode_length_buf.float() * env.step_dt) % period / period
    left = t
    right = (t + offset) % 1.0
    return left, right


def swing_height_profile(
    env: ManagerBasedRLEnv, period: float, stance_ratio: float, offset: float = 0.5
) -> torch.Tensor:
    """左右脚的归一化抬脚曲线，起落脚时高度和速度均为零。"""
    phase = torch.stack(_leg_phase(env, period, offset), dim=1)
    return swing_lift_profile((phase - stance_ratio) / (1.0 - stance_ratio))


def gait_phase(
    env: ManagerBasedRLEnv,
    period: float = 0.60,
    offset: float = 0.5,
    command_name: str = "base_velocity",
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
) -> torch.Tensor:
    """运动时提供相位 (sin, cos),站立时置零,避免持续时钟诱发周期性摆动。"""
    left, _ = _leg_phase(env, period, offset)
    two_pi = 2.0 * math.pi
    phase = torch.stack([torch.sin(two_pi * left), torch.cos(two_pi * left)], dim=1)
    moving = _cmd_moving(env, command_name, cmd_threshold, ang_threshold)
    return phase * moving.unsqueeze(1).float()


class projected_gravity_imu(ManagerTermBase):
    """带每局常值安装/零位俯仰横滚偏置随机化的投影重力观测。

    实机静置时存在约 2°~3° 的 IMU 安装角或关节零位微偏 (gbx ≈ +0.035)。
    仅加逐拍白噪声无法让策略学会补偿恒定偏置；这里在 reset 时按 bias_max 采样常值
    二维水平重力偏移并重归一化，Play 模式下 bias_max=0 自动退化为精确 projected_gravity_b。
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._bias = torch.zeros(env.num_envs, 3, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        bias_max = float(self.cfg.params.get("bias_max", 0.0))
        ids = slice(None) if env_ids is None else env_ids
        if bias_max <= 0.0:
            self._bias[ids] = 0.0
            return
        n = self._env.num_envs if env_ids is None else len(self._bias[ids])
        xy = (torch.rand(n, 2, device=self.device) * 2.0 - 1.0) * bias_max
        self._bias[ids, :2] = xy
        self._bias[ids, 2] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, bias_max: float = 0.0) -> torch.Tensor:
        g = env.scene["robot"].data.projected_gravity_b
        if bias_max <= 0.0:
            return g
        g_biased = g + self._bias
        return g_biased / torch.linalg.norm(g_biased, dim=-1, keepdim=True).clamp_min(1.0e-6)


class SubstepSensorRingBuffer:
    """500 Hz (2 ms 物理子步) 原生高频传感器环形缓冲，用于无低通失真的异步 IMU 与 CAN RX 延迟随机化。

    注意：若仅在 50 Hz (20 ms) 策略拍之间做线性插值，会引入额外低通平滑而掩盖真实落地冲击尖峰；
    这里直接记录每个物理子步的真实尖锐 IMU 角速度/重力与电机 q/dq 波形，并让 USB 串口 IMU 与
    CAN 总线各自维护独立的采样传输延迟与逐拍抖动。
    """

    def __init__(self, env: ManagerBasedRLEnv, buf_len: int = 24):
        self._env = env
        self._device = env.device
        self._num_envs = env.num_envs
        self._buf_len = int(buf_len)
        robot: Articulation = env.scene["robot"]
        self._joint_ids, _ = robot.find_joints(DUCK_JOINTS, preserve_order=True)
        self._num_joints = len(self._joint_ids)

        self._ang_vel_buf = torch.zeros(self._num_envs, self._buf_len, 3, device=self._device)
        self._grav_buf = torch.zeros(self._num_envs, self._buf_len, 3, device=self._device)
        self._q_buf = torch.zeros(self._num_envs, self._buf_len, self._num_joints, device=self._device)
        self._dq_buf = torch.zeros(self._num_envs, self._buf_len, self._num_joints, device=self._device)
        self._ptr = 0
        self._last_pushed_sim_step = -1
        self._fresh = torch.ones(self._num_envs, dtype=torch.bool, device=self._device)

        self._imu_base_delay = torch.zeros(self._num_envs, 1, dtype=torch.long, device=self._device)
        self._imu_cur_delay = torch.zeros_like(self._imu_base_delay)
        self._imu_jitter_steps = 0
        self._imu_step_id = -1

        self._can_base_delay = torch.zeros(
            self._num_envs, self._num_joints, dtype=torch.long, device=self._device
        )
        self._can_cur_delay = torch.zeros_like(self._can_base_delay)
        self._can_jitter_steps = 0
        self._can_step_id = -1

    def _read_current(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        robot: Articulation = self._env.scene["robot"]
        ang = robot.data.root_ang_vel_b
        grav = robot.data.projected_gravity_b
        q = robot.data.joint_pos[:, self._joint_ids] - robot.data.default_joint_pos[:, self._joint_ids]
        dq = robot.data.joint_vel[:, self._joint_ids] - robot.data.default_joint_vel[:, self._joint_ids]
        return ang, grav, q, dq

    def push_if_needed(self, before_sim_step: bool) -> None:
        sim_cnt = int(getattr(self._env, "_sim_step_counter", 0))
        completed = sim_cnt - 1 if before_sim_step else sim_cnt
        if completed > self._last_pushed_sim_step:
            ang, grav, q, dq = self._read_current()
            self._ptr = (self._ptr + 1) % self._buf_len
            self._ang_vel_buf[:, self._ptr] = ang
            self._grav_buf[:, self._ptr] = grav
            self._q_buf[:, self._ptr] = q
            self._dq_buf[:, self._ptr] = dq
            self._last_pushed_sim_step = completed

        if not before_sim_step and bool(self._fresh.any()):
            ang, grav, q, dq = self._read_current()
            mask = self._fresh
            self._ang_vel_buf[mask] = ang[mask].unsqueeze(1).expand(-1, self._buf_len, -1)
            self._grav_buf[mask] = grav[mask].unsqueeze(1).expand(-1, self._buf_len, -1)
            self._q_buf[mask] = q[mask].unsqueeze(1).expand(-1, self._buf_len, -1)
            self._dq_buf[mask] = dq[mask].unsqueeze(1).expand(-1, self._buf_len, -1)
            self._fresh[:] = False

    def _normalize_ids(self, env_ids: Sequence[int] | None) -> tuple[slice | torch.Tensor, int]:
        if env_ids is None:
            return slice(None), self._num_envs
        if isinstance(env_ids, slice):
            return env_ids, len(range(*env_ids.indices(self._num_envs)))
        ids = torch.as_tensor(env_ids, device=self._device, dtype=torch.long)
        return ids, int(ids.numel())

    def reset_imu(
        self, env_ids: Sequence[int] | None, delay_s_range: tuple[float, float], jitter_s: float
    ) -> None:
        ids, n = self._normalize_ids(env_ids)
        if n == 0:
            return
        self._fresh[ids] = True
        dt = float(self._env.physics_dt)
        lo = min(self._buf_len - 2, max(0, round(float(delay_s_range[0]) / dt)))
        hi = min(self._buf_len - 2, max(lo, round(float(delay_s_range[1]) / dt)))
        self._imu_jitter_steps = max(0, round(float(jitter_s) / dt))
        sampled = torch.randint(lo, hi + 1, (n, 1), device=self._device)
        self._imu_base_delay[ids] = sampled
        self._imu_cur_delay[ids] = sampled
        self._imu_step_id = -1

    def reset_can(
        self, env_ids: Sequence[int] | None, delay_s_range: tuple[float, float], jitter_s: float
    ) -> None:
        ids, n = self._normalize_ids(env_ids)
        if n == 0:
            return
        self._fresh[ids] = True
        dt = float(self._env.physics_dt)
        lo = min(self._buf_len - 2, max(0, round(float(delay_s_range[0]) / dt)))
        hi = min(self._buf_len - 2, max(lo, round(float(delay_s_range[1]) / dt)))
        self._can_jitter_steps = max(0, round(float(jitter_s) / dt))
        bus = torch.randint(lo, hi + 1, (n, 1), device=self._device)
        if hi > lo:
            stagger = torch.randint(0, 2, (n, self._num_joints), device=self._device)
            sampled = (bus + stagger).clamp(lo, hi)
        else:
            sampled = bus.expand(n, self._num_joints)
        self._can_base_delay[ids] = sampled
        self._can_cur_delay[ids] = sampled
        self._can_step_id = -1

    def get_imu(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.push_if_needed(before_sim_step=False)
        step_id = int(getattr(self._env, "common_step_counter", 0))
        if self._imu_step_id != step_id:
            self._imu_step_id = step_id
            if self._imu_jitter_steps > 0:
                jit = torch.randint(
                    -self._imu_jitter_steps,
                    self._imu_jitter_steps + 1,
                    self._imu_base_delay.shape,
                    device=self._device,
                )
                self._imu_cur_delay = (self._imu_base_delay + jit).clamp(0, self._buf_len - 2)
            else:
                self._imu_cur_delay = self._imu_base_delay
        idx = ((self._ptr - self._imu_cur_delay) % self._buf_len).expand(-1, 3).unsqueeze(1)
        ang = torch.gather(self._ang_vel_buf, 1, idx).squeeze(1)
        grav = torch.gather(self._grav_buf, 1, idx).squeeze(1)
        return ang, grav

    def get_can(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.push_if_needed(before_sim_step=False)
        step_id = int(getattr(self._env, "common_step_counter", 0))
        if self._can_step_id != step_id:
            self._can_step_id = step_id
            if self._can_jitter_steps > 0:
                jit = torch.randint(
                    -self._can_jitter_steps,
                    self._can_jitter_steps + 1,
                    self._can_base_delay.shape,
                    device=self._device,
                )
                self._can_cur_delay = (self._can_base_delay + jit).clamp(0, self._buf_len - 2)
            else:
                self._can_cur_delay = self._can_base_delay
        idx = ((self._ptr - self._can_cur_delay) % self._buf_len).unsqueeze(1)
        q = torch.gather(self._q_buf, 1, idx).squeeze(1)
        dq = torch.gather(self._dq_buf, 1, idx).squeeze(1)
        return q, dq


def get_substep_sensor_buffer(env: ManagerBasedRLEnv) -> SubstepSensorRingBuffer:
    buf = getattr(env, "_duck_substep_sensors", None)
    if buf is None:
        buf = SubstepSensorRingBuffer(env)
        setattr(env, "_duck_substep_sensors", buf)
    return buf


def update_substep_sensor_buffer(env: ManagerBasedRLEnv, before_sim_step: bool = True) -> None:
    get_substep_sensor_buffer(env).push_if_needed(before_sim_step=before_sim_step)
    landing = getattr(env, "_duck_landing_impact", None)
    if before_sim_step and landing is not None:
        # Isaac Lab increments the physics counter just before applying the actions.
        landing.record_sample((env._sim_step_counter - 1) % env.cfg.decimation)


class delayed_imu_ang_vel(ManagerTermBase):
    """模拟 /dev/ttyACM0 异步串口 IMU 传输延迟 + 采样抖动的机身角速度观测。"""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._buf = get_substep_sensor_buffer(env)
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        delay_s_range = tuple(self.cfg.params.get("delay_s_range", (0.004, 0.024)))
        jitter_s = float(self.cfg.params.get("jitter_s", 0.004))
        self._buf.reset_imu(env_ids, delay_s_range, jitter_s)  # type: ignore[arg-type]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        delay_s_range: tuple[float, float] = (0.004, 0.024),
        jitter_s: float = 0.004,
    ) -> torch.Tensor:
        ang, _ = self._buf.get_imu()
        return ang


class delayed_projected_gravity_imu(ManagerTermBase):
    """与 delayed_imu_ang_vel 共享同一 IMU 串口包时间戳的延迟投影重力观测 + 常值安装角偏置随机化。"""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._buf = get_substep_sensor_buffer(env)
        self._bias = torch.zeros(env.num_envs, 3, device=env.device)
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        delay_s_range = tuple(self.cfg.params.get("delay_s_range", (0.004, 0.024)))
        jitter_s = float(self.cfg.params.get("jitter_s", 0.004))
        self._buf.reset_imu(env_ids, delay_s_range, jitter_s)  # type: ignore[arg-type]

        bias_max = float(self.cfg.params.get("bias_max", 0.0))
        ids = slice(None) if env_ids is None else env_ids
        if bias_max <= 0.0:
            self._bias[ids] = 0.0
            return
        n = self._env.num_envs if env_ids is None else len(self._bias[ids])
        xy = (torch.rand(n, 2, device=self.device) * 2.0 - 1.0) * bias_max
        self._bias[ids, :2] = xy
        self._bias[ids, 2] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        bias_max: float = 0.0,
        delay_s_range: tuple[float, float] = (0.004, 0.024),
        jitter_s: float = 0.004,
    ) -> torch.Tensor:
        _, g = self._buf.get_imu()
        if bias_max <= 0.0:
            return g
        g_biased = g + self._bias
        return g_biased / torch.linalg.norm(g_biased, dim=-1, keepdim=True).clamp_min(1.0e-6)


class delayed_joint_pos_rel(ManagerTermBase):
    """模拟 CAN RX 状态帧回传延迟 + 逐拍抖动的电机相对角度观测。"""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._buf = get_substep_sensor_buffer(env)
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        delay_s_range = tuple(self.cfg.params.get("delay_s_range", (0.002, 0.016)))
        jitter_s = float(self.cfg.params.get("jitter_s", 0.002))
        self._buf.reset_can(env_ids, delay_s_range, jitter_s)  # type: ignore[arg-type]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        delay_s_range: tuple[float, float] = (0.002, 0.016),
        jitter_s: float = 0.002,
    ) -> torch.Tensor:
        q, _ = self._buf.get_can()
        return q


class delayed_joint_vel_rel(ManagerTermBase):
    """与 delayed_joint_pos_rel 共享同一 CAN RX 帧时间戳的电机角速度观测。"""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._buf = get_substep_sensor_buffer(env)
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        delay_s_range = tuple(self.cfg.params.get("delay_s_range", (0.002, 0.016)))
        jitter_s = float(self.cfg.params.get("jitter_s", 0.002))
        self._buf.reset_can(env_ids, delay_s_range, jitter_s)  # type: ignore[arg-type]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
        delay_s_range: tuple[float, float] = (0.002, 0.016),
        jitter_s: float = 0.002,
    ) -> torch.Tensor:
        _, dq = self._buf.get_can()
        return dq


def _contact_sensor(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> ContactSensor:
    sensor = env.scene.sensors[sensor_cfg.name]
    if not isinstance(sensor, ContactSensor):
        raise TypeError(f"Expected ContactSensor at '{sensor_cfg.name}', got {type(sensor).__name__}")
    return sensor


def _sole_world_pos(asset: Articulation, foot_body_ids: list[int]) -> torch.Tensor:
    """计算 [left_foot, right_foot] 鞋底中心的世界坐标,shape=[N, 2, 3]。"""
    pos_w = asset.data.body_pos_w[:, foot_body_ids, :3]
    quat_w = asset.data.body_quat_w[:, foot_body_ids, :]
    offsets = torch.tensor(
        [LEFT_SOLE_OFFSET, RIGHT_SOLE_OFFSET],
        dtype=pos_w.dtype,
        device=pos_w.device,
    ).unsqueeze(0).expand(pos_w.shape[0], -1, -1)
    rot_off = quat_apply(quat_w.reshape(-1, 4), offsets.reshape(-1, 3)).reshape_as(pos_w)
    return pos_w + rot_off


def feet_air_time_duck(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    threshold: float = 0.22,
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
) -> torch.Tensor:
    """单脚支撑期奖励(支持前进与原地转向)。"""
    contact = _contact_sensor(env, sensor_cfg)
    assert contact.data.current_air_time is not None and contact.data.current_contact_time is not None
    air_time = contact.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    return reward * _cmd_moving(env, command_name, cmd_threshold, ang_threshold).float()


def feet_gait_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    period: float = 0.60,
    offset: float = 0.5,
    stance_ratio: float = 0.58,
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
    transition_margin: float = 0.05,
) -> torch.Tensor:
    """密集相位触地奖励:左右脚按反相周期交替支撑/摆动,起落脚边界留出柔和过渡窗消除阶跃抽动。"""
    contact = _contact_sensor(env, sensor_cfg)
    assert contact.data.current_contact_time is not None
    contact_time = contact.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    left, right = _leg_phase(env, period, offset)

    def _leg_score(ph: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        in_trans = ((ph >= stance_ratio - 0.5 * transition_margin) & (ph <= stance_ratio + transition_margin)) | (
            ph >= 1.0 - 0.5 * transition_margin
        )
        strict = (c == (ph < stance_ratio)).float()
        return torch.where(in_trans, torch.maximum(strict, torch.full_like(strict, 0.85)), strict)

    match_left = _leg_score(left, in_contact[:, 0])
    match_right = _leg_score(right, in_contact[:, 1])
    return (match_left + match_right) * _cmd_moving(env, command_name, cmd_threshold, ang_threshold).float()



@lru_cache(maxsize=8)
def _sole_geometry(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.tensor([LEFT_SOLE_OFFSET, RIGHT_SOLE_OFFSET], device=device, dtype=dtype)
    world_up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype)
    return offsets, world_up


def _sole_lowest_z(
    asset: Articulation, foot_body_ids: list[int] | torch.Tensor, half_len: float = 0.060
) -> torch.Tensor:
    """用 CAD 平底轮廓的外接矩形估计最低世界 z，同时考虑俯仰和横滚。"""
    pose = asset.data.body_link_pose_w[:, foot_body_ids]
    pos, quat = pose[..., :3], pose[..., 3:]
    offsets, world_up = _sole_geometry(pos.device, pos.dtype)
    up = world_up.expand_as(pos)
    up_local = quat_apply_inverse(quat.reshape(-1, 4), up.reshape(-1, 3)).reshape_as(pos)
    center_z = pos[..., 2] + (offsets * up_local).sum(dim=-1)
    # 实测版鞋底平面长 0.120 m、宽 0.055 m，四角各有约 1 mm 倒角。
    return center_z - half_len * up_local[..., 0].abs() - 0.0275 * up_local[..., 1].abs()


def phase_sole_height_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    period: float,
    stance_ratio: float,
    command_name: str = "base_velocity",
    offset: float = 0.5,
) -> torch.Tensor:
    """在支撑期贴地、摆动中点达到目标净空，按支撑脚基准计算相对净空以抑制单腿蹬直撑杆跳。"""
    robot: Articulation = env.scene[asset_cfg.name]
    amplitude = gait_amplitude(env.command_manager.get_command(command_name))[:, None]
    target = target_height * amplitude * swing_height_profile(env, period, stance_ratio, offset)
    raw_h = _sole_lowest_z(robot, asset_cfg.body_ids) - env.scene.env_origins[:, 2:3]
    # 扣除两脚最低点的抬升（离地弹跳或过度蹬高），防止靠把躯干顶高凑世界系 z
    stance_floor = torch.clamp(raw_h.amin(dim=1, keepdim=True), min=0.0)
    height = raw_h - stance_floor
    return (height - target).square().sum(dim=1) * _cmd_moving(env, command_name)


def mid_swing_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    period: float,
    stance_ratio: float,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """在摆动中段持续奖励接近期望净空；超过当相位目标的高度不再加分。"""
    robot: Articulation = env.scene[asset_cfg.name]
    profile = swing_height_profile(env, period, stance_ratio)
    raw_h = _sole_lowest_z(robot, asset_cfg.body_ids) - env.scene.env_origins[:, 2:3]
    # 机身超过标称高度 8 mm 以上的额外拔高不计入抬脚净空奖励，阻断“蹬直支撑膝凑步高”漏洞
    torso_z = robot.data.root_pos_w[:, 2:3] - env.scene.env_origins[:, 2:3]
    vault_excess = torch.clamp(torso_z - 0.210, min=0.0)
    height = (raw_h - vault_excess).clamp_min(0.0)
    amplitude = gait_amplitude(env.command_manager.get_command(command_name))[:, None]
    attained = torch.minimum(height / target_height, amplitude * profile)
    return (profile.square() * attained).sum(dim=1) * _cmd_moving(env, command_name)


def swing_sole_clearance(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    target_height: float = 0.10,
    stance_ratio: float = 0.58,
    period: float = 0.60,
    offset: float = 0.5,
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
) -> torch.Tensor:
    """摆动脚鞋底离地高度的**硬性缺口惩罚**。

    旧设计是 ``clamp(z, 0, target)*8`` 的软奖励：抬到 2–3 cm 后继续抬高的边际收益
    (8/m/step) 打不过力矩/加速度/跟踪代价,策略就停在 2–3 cm。现在改成
    ``-(target - z)^2`` (仅摆动期、仅低于 target 时)，把"抬到 target"变成必须满足的约束,
    不再有封顶正奖励。权重在 cfg 里给负值(建议 -300)。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    # 用步态相位的“期望摆动相”而非实际接触 air_time：
    # 用 air_time 时策略靠“不抬脚、始终贴地”规避惩罚，实测退化成 3 mm。
    left, right = _leg_phase(env, period, offset)
    swing = torch.stack([left >= stance_ratio, right >= stance_ratio], dim=1).float()
    sole_z = _sole_lowest_z(asset, list(asset_cfg.body_ids))
    deficit = torch.clamp(target_height - sole_z, min=0.0)
    reward = torch.sum(deficit.pow(2) * swing, dim=1)
    return reward * _cmd_moving(env, command_name, cmd_threshold, ang_threshold).float()


def turn_air_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    air_thresh: float = 0.22,
    wz_thresh: float = 0.15,
) -> torch.Tensor:
    """转向(|wz_cmd|>wz_thresh)时，任一脚离地时间超过 air_thresh 的秒数惩罚。

    7 ms 模型出现过"左转时左脚全程离地、只用右脚转"的问题；正常摆动腿 air_time
    约 0.2 s，这个阈值只惩罚"一直抬着不放"的脚。
    """
    contact = _contact_sensor(env, sensor_cfg)
    assert contact.data.current_air_time is not None
    air = contact.data.current_air_time[:, sensor_cfg.body_ids]
    cmd_z = env.command_manager.get_command(command_name)[:, 2]
    turning = (torch.abs(cmd_z) > wz_thresh).float()
    excess = torch.clamp(air - air_thresh, min=0.0)
    return torch.sum(excess, dim=1) * turning


def swing_foot_drag(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    min_height: float = 0.024,
    stance_ratio: float = 0.56,
    period: float = 0.56,
    offset: float = 0.5,
    margin: float = 0.11,
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
    reference_height: float = 0.036,
) -> torch.Tensor:
    """摆动中段惩罚擦地，要求的净空不高于该相位参考轨迹的净空。"""
    asset: Articulation = env.scene[asset_cfg.name]
    phase = torch.stack(_leg_phase(env, period, offset), dim=1)
    mid_swing = (phase >= stance_ratio + margin) & (phase <= 1.0 - margin)
    profile = swing_lift_profile((phase - stance_ratio) / (1.0 - stance_ratio))
    amplitude = gait_amplitude(env.command_manager.get_command(command_name))[:, None]
    clearance = amplitude * (reference_height * profile).clamp(max=min_height)
    sole_z = _sole_lowest_z(asset, list(asset_cfg.body_ids)) - env.scene.env_origins[:, 2:3]
    deficit = torch.clamp(clearance - sole_z, min=0.0)
    reward = torch.sum(deficit * mid_swing, dim=1)
    return reward * _cmd_moving(env, command_name, cmd_threshold, ang_threshold).float()




def foot_clearance_gauss(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float = 0.10,
    std: float = 0.05,
    tanh_mult: float = 2.0,
    half_len: float = 0.09,
    stance_ratio: float = 0.58,
    period: float = 0.60,
    offset: float = 0.5,
) -> torch.Tensor:
    """BDX-R 式“目标高度高斯奖励”: 摆动脚最低点越接近 target 奖励越大。

    reward = exp(-sum((sole_lowest - target)^2 * tanh(2*|v_xy|)) / std)
    - 低脚和高脚都衰减(不像旧版只罚低脚,会把脚抬到刚好卡 target);
    - tanh(脚 xy 速度) 只奖励真正在摆动的脚,站着不动拿不到。
    参考: BDX-R-IsaacLab mdp.foot_clearance_reward(target=0.1, std=0.05, weight=2)。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    ids = list(asset_cfg.body_ids)
    left, right = _leg_phase(env, period, offset)
    swing = torch.stack([left >= stance_ratio, right >= stance_ratio], dim=1).float()
    sole_z = _sole_lowest_z(asset, ids, half_len)
    foot_z_error = torch.square(sole_z - target_height)
    vel = asset.data.body_lin_vel_w[:, ids, :2]
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(vel, dim=2))
    # 只在摆动相给奖励：旧实现两侧求和时支撑脚 exp(0)=1 白拿奖励，是最大空子
    per_foot = torch.exp(-(foot_z_error * foot_velocity_tanh) / std) * swing
    return torch.sum(per_foot, dim=1)


def action_smoothness_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """BDX-R 式 raw action 一阶差分惩罚: ||a_t - a_{t-1}||。"""
    return torch.linalg.norm(env.action_manager.action - env.action_manager.prev_action, dim=1)


def weighted_action_rate_l2(
    env: ManagerBasedRLEnv,
    joint_weights: Sequence[float] = (2.2, 3.0, 1.0, 1.0, 1.3, 2.2, 3.0, 1.0, 1.0, 1.3),
) -> torch.Tensor:
    """按关节加权的动作一阶变化率惩罚：对小幅侧摆轴 L1/L2/R1/R2 施加更高平滑权重，不压抑 L3/L4 高抬腿。"""
    diff = env.action_manager.action - env.action_manager.prev_action
    w = diff.new_tensor(joint_weights)
    return torch.sum(w * torch.square(diff), dim=1)


class foot_landing_impact_l2(ManagerTermBase):
    """按物理步测量平地上鞋底的接近速度和初次承重时的垂向冲击。"""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset_cfg = cfg.params["asset_cfg"]
        sensor_cfg = cfg.params["sensor_cfg"]
        self._asset = env.scene[asset_cfg.name]
        self._feet = torch.as_tensor(asset_cfg.body_ids, device=env.device, dtype=torch.long)
        self._sensor = _contact_sensor(env, sensor_cfg)
        self._sensor_feet = torch.as_tensor(sensor_cfg.body_ids, device=env.device, dtype=torch.long)
        # N 个物理步有 N+1 个端点。每拍重写所有列，异步 reset 不跨回合做差分。
        shape = (env.num_envs, env.cfg.decimation + 1, len(self._feet))
        self.height = torch.zeros(shape, device=env.device)
        self.contact_time = torch.zeros_like(self.height)
        self.vertical_force = torch.zeros_like(self.height)
        env._duck_landing_impact = self

    def record_sample(self, index: int) -> None:
        self.height[:, index] = _sole_lowest_z(self._asset, self._feet) - self._env.scene.env_origins[:, 2:3]
        sensor = self._sensor.data
        self.contact_time[:, index] = sensor.current_contact_time[:, self._sensor_feet]
        self.vertical_force[:, index] = sensor.net_forces_w[:, self._sensor_feet, 2]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        near_ground_m: float = 0.020,
        free_speed_m_s: float = 0.060,
        braking_accel_m_s2: float = 9.0,
        force_thresh_n: float = 60.0,
        touchdown_window_s: float = 0.030,
    ) -> torch.Tensor:
        self.record_sample(env.cfg.decimation)
        # 实测鞋底最低角离地间隙的导数包含脚掌俯仰与横滚的贡献。
        clearance = self.height[:, 1:].clamp_min(0.0)
        approach_speed = -self.height.diff(dim=1) / env.physics_dt
        # v² <= v_touch² + 2 a h：接近地面时逐渐收紧允许的下降速度。
        speed_limit = torch.sqrt(free_speed_m_s**2 + 2.0 * braking_accel_m_s2 * clearance)
        proximity = (1.0 - clearance / near_ground_m).clamp_min(0.0)
        before_touchdown = self.contact_time[:, :-1] == 0
        speed_excess = (approach_speed - speed_limit).clamp_min(0.0) / 0.20
        speed_cost = (before_touchdown * proximity * speed_excess.square()).amax(dim=1)

        # 覆盖接触后的压缩过程，也能捕获一次策略拍内触地又弹开的冲击峰值。
        age = self.contact_time[:, 1:]
        loading = (age > 0.0) & (age <= touchdown_window_s + 1e-6)
        peak_force = (loading * self.vertical_force[:, 1:]).amax(dim=1)
        force_cost = ((peak_force - force_thresh_n).clamp_min(0.0) / 40.0).square()
        return (speed_cost + 0.5 * force_cost).sum(dim=1)



def swing_foot_low(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    min_height: float = 0.05,
    stance_ratio: float = 0.58,
    period: float = 0.60,
    offset: float = 0.5,
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
) -> torch.Tensor:
    """摆动相鞋底最低点 < min_height 直接终止 (硬约束, 防止拖地走)。

    连续多版软/硬惩罚都被策略用“贴地走”绕过；这里把它变成必须在摆动相抬到
    5 cm 以上的终止条件。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    left, right = _leg_phase(env, period, offset)
    swing = torch.stack([left >= stance_ratio, right >= stance_ratio], dim=1)
    sole_z = _sole_lowest_z(asset, list(asset_cfg.body_ids))
    low = (sole_z < min_height) & swing
    moving = _cmd_moving(env, command_name, cmd_threshold, ang_threshold)
    return low.any(dim=1) & moving

def feet_lateral_spacing(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    min_spacing: float = 0.16,
    max_spacing: float = 0.25,
) -> torch.Tensor:
    """两脚鞋底中心横向间距越界惩罚 (零位标称 0.2055 m), 抑制 L2/R2 同时内收并腿。

    间距在机体偏航系下取左脚减右脚的 y 分量。重心转移时两条腿朝同一侧摆,间距基本不变,
    所以这一项不妨碍侧向摆动,只压制两腿相向内收 (或过度外撇).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    sole_w = _sole_world_pos(asset, list(asset_cfg.body_ids))
    left_minus_right = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), sole_w[:, 0, :] - sole_w[:, 1, :])
    spacing = left_minus_right[:, 1]
    return torch.clamp(min_spacing - spacing, min=0.0) + torch.clamp(spacing - max_spacing, min=0.0)


def foot_pitch_flat_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """仅约束 120mm 长鞋底的矢状面俯仰水平(防止踮脚尖/磕鞋头),不约束横滚以保留 L2 重心转移。"""
    asset: Articulation = env.scene[asset_cfg.name]
    foot_quats = asset.data.body_quat_w[:, asset_cfg.body_ids, :]  # [N, 2, 4]
    n_env, n_feet, _ = foot_quats.shape
    grav_w = torch.tensor([0.0, 0.0, -1.0], device=foot_quats.device, dtype=foot_quats.dtype)
    grav_w = grav_w.view(1, 1, 3).expand(n_env, n_feet, 3).reshape(-1, 3)
    grav_foot = quat_apply_inverse(foot_quats.reshape(-1, 4), grav_w).reshape(n_env, n_feet, 3)
    # 脚局部坐标系 x 轴平行于前后方向;grav_foot[..., 0] 即俯仰倾斜分量
    return torch.sum(torch.square(grav_foot[:, :, 0]), dim=1)


def _horizontal_velocity(asset: Articulation) -> torch.Tensor:
    """在只跟随机身航向的坐标系中表示地面速度。"""
    return quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w)[:, :2]


def forward_progress(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    cmd_threshold: float = LINEAR_DEADBAND,
) -> torch.Tensor:
    """沿目标平移方向的速度线性奖励(封顶于指令速度),消除 exp 奖励在远端梯度消失。"""
    asset: Articulation = env.scene["robot"]
    cmd = env.command_manager.get_command(command_name)[:, :2]
    cmd_norm = torch.norm(cmd, dim=1)
    cmd_dir = cmd / cmd_norm.clamp(min=1.0e-6).unsqueeze(1)
    vel_xy = _horizontal_velocity(asset)
    v_along = torch.sum(vel_xy * cmd_dir, dim=1)
    reward = torch.minimum(v_along, cmd_norm)
    return reward * _cmd_moving_linear(env, command_name, cmd_threshold).float()


class gait_cycle_velocity_error(ManagerTermBase):
    """整步态周期内的机身系速度误差；纯直行时额外约束持续的横向漂移。"""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._steps = max(1, round(cfg.params["period"] / env.step_dt))
        self._errors = torch.zeros(env.num_envs, self._steps, 2, device=env.device)
        self._straight_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._index = 0

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._errors[ids] = 0.0
        self._straight_steps[ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        period: float,
        longitudinal_scale: float,
        lateral_scale: float,
    ) -> torch.Tensor:
        cmd = env.command_manager.get_command(command_name)
        self._errors[:, self._index] = _horizontal_velocity(env.scene["robot"]) - cmd[:, :2]
        self._index = (self._index + 1) % self._steps
        mean_error = self._errors.mean(dim=1)
        moving = cmd[:, 0] != 0.0
        straight = moving & (cmd[:, 1] == 0.0) & (cmd[:, 2] == 0.0)
        self._straight_steps.copy_(torch.where(straight, (self._straight_steps + 1).clamp_max(self._steps), 0))
        # 一个完整直行周期消除左右换脚的周期性侧摆；转入直行的窗口中不计旧的转弯运动。
        normalized = torch.stack(
            (mean_error[:, 0] / longitudinal_scale, mean_error[:, 1] / lateral_scale), dim=1
        )
        loss = torch.nn.functional.smooth_l1_loss(normalized, torch.zeros_like(normalized), reduction="none")
        return moving * loss[:, 0] + (self._straight_steps == self._steps) * loss[:, 1]


def ang_vel_z_error_l2(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """偏航角速度跟踪二次误差惩罚,在任意误差区间均提供非饱和梯度。"""
    asset: Articulation = env.scene["robot"]
    cmd_z = env.command_manager.get_term(command_name).policy_command()[:, 2]
    yaw_rate = asset.data.root_ang_vel_w[:, 2]
    return torch.square(yaw_rate - cmd_z)


def track_command_yaw_rate_exp(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """在世界竖直轴上跟踪策略收到的角速度，包括直行保向的修正量。"""
    return torch.exp(-ang_vel_z_error_l2(env, command_name) / std**2)


class straight_path_error(ManagerTermBase):
    """在一次连续前进或后退中，用起点和进入直行时的航向定义世界系直线。"""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._start_xy = torch.zeros(env.num_envs, 2, device=env.device)
        self._previous_direction = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._previous_direction[ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        heading_scale_rad: float,
        lateral_scale_m: float,
        sway_margin_m: float,
    ) -> torch.Tensor:
        term = env.command_manager.get_term(command_name)
        robot = env.scene["robot"].data
        direction = term.straight_direction
        straight = direction != 0
        continuing = straight & (direction == self._previous_direction)
        xy = robot.root_link_pos_w[:, :2]
        self._start_xy.copy_(torch.where(continuing[:, None], self._start_xy, xy))
        self._previous_direction.copy_(direction)

        heading = term.straight_heading
        heading_error = wrap_to_pi(robot.heading_w - heading)
        delta = xy - self._start_xy
        lateral = -heading.sin() * delta[:, 0] + heading.cos() * delta[:, 1]
        # 留出正常换脚侧摆空间；分别限制两个误差项，偏离很远时仍能奖励保向。
        yaw_sq = (heading_error / heading_scale_rad).square()
        lateral_sq = ((lateral.abs() - sway_margin_m).clamp_min(0.0) / lateral_scale_m).square()
        return straight * (yaw_sq / (1.0 + yaw_sq) + lateral_sq / (1.0 + lateral_sq))


def lateral_drift_l2(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
) -> torch.Tensor:
    """抑制非指令侧向漂移速度 vy (允许步内周期性侧摆, 但压制大横移乱窜). """
    asset: Articulation = env.scene["robot"]
    cmd_y = env.command_manager.get_command(command_name)[:, 1]
    vy = _horizontal_velocity(asset)[:, 1]
    return torch.square(vy - cmd_y)


class filtered_action_rate_l2(ManagerTermBase):
    """滤波后动作(实际下发目标)的变化率惩罚。

    raw action 的高频抖动会被一阶滤波抹掉，只惩罚 raw 会让 policy 用更大更抖的
    raw 动作去补偿滤波；这一项直接惩罚 ``SmoothedJointPositionAction._filtered``，
    对准真正下发到关节的目标。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev = None

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if self._prev is None:
            return
        if env_ids is None:
            self._prev.zero_()
        else:
            self._prev[env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, action_term_name: str = "joint_pos") -> torch.Tensor:
        term = env.action_manager.get_term(action_term_name)
        cur = term._filtered  # [N, action_dim]
        if self._prev is None:
            self._prev = torch.zeros_like(cur)
        rate = torch.sum(torch.square(cur - self._prev), dim=1)
        self._prev.copy_(cur)
        return rate


def stand_still_joint_deviation_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
) -> torch.Tensor:
    """零指令站立时将 asset_cfg 选中的关节拉回默认站姿 (本机默认角为零)."""
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    deviation = torch.sum(torch.abs(angle), dim=1)
    standing = ~_cmd_moving(env, command_name, cmd_threshold, ang_threshold)
    return deviation * standing.float()


def stand_still_base_motion_l2(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
) -> torch.Tensor:
    """站立时惩罚机体平移与三轴转动;走路、原地转向时不增加此约束。"""
    robot: Articulation = env.scene["robot"]
    motion = torch.sum(torch.square(robot.data.root_lin_vel_b), dim=1)
    motion += torch.sum(torch.square(robot.data.root_ang_vel_b), dim=1)
    standing = ~_cmd_moving(env, command_name, cmd_threshold, ang_threshold)
    return motion * standing.float()


def stand_still_joint_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
) -> torch.Tensor:
    """站立时抑制关节来回运动,补充只约束姿态偏差而不约束速度的回正项。"""
    robot: Articulation = env.scene[asset_cfg.name]
    velocity = robot.data.joint_vel[:, asset_cfg.joint_ids]
    standing = ~_cmd_moving(env, command_name, cmd_threshold, ang_threshold)
    return torch.sum(torch.square(velocity), dim=1) * standing.float()


def hip_yaw_straight_deviation_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    ang_threshold: float = YAW_DEADBAND,
) -> torch.Tensor:
    """直行/站立时约束 L1/R1 髋偏航接近 0 (不内外八字),转向时自动放开让机器人自由转脚。"""
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    deviation = torch.sum(torch.abs(angle), dim=1)
    cmd_z = env.command_manager.get_command(command_name)[:, 2]
    not_turning = torch.abs(cmd_z) <= ang_threshold
    return deviation * not_turning.float()


class feet_foreaft_balance(ManagerTermBase):
    """直行时惩罚左右脚前后长期不对称偏移(防一脚在前一脚跟步的跛行步态)。"""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        bn = list(env.scene["robot"].data.body_names)
        self.foot_ids = [bn.index("left_foot"), bn.index("right_foot")]
        self.ema = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self.ema.zero_()
        else:
            self.ema[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str = "base_velocity",
        alpha: float = 0.04,
        cmd_threshold: float = LINEAR_DEADBAND,
        ang_threshold: float = YAW_DEADBAND,
    ) -> torch.Tensor:
        robot: Articulation = env.scene["robot"]
        sole_w = _sole_world_pos(robot, self.foot_ids)
        q = yaw_quat(robot.data.root_quat_w)
        rel_l = sole_w[:, 0, :] - robot.data.root_pos_w[:, :3]
        rel_r = sole_w[:, 1, :] - robot.data.root_pos_w[:, :3]
        lx = quat_apply_inverse(q, rel_l)[:, 0]
        rx = quat_apply_inverse(q, rel_r)[:, 0]
        self.ema = (1.0 - alpha) * self.ema + alpha * (lx - rx)
        cmd = env.command_manager.get_command(command_name)
        straight = (torch.norm(cmd[:, :2], dim=1) > cmd_threshold) & (torch.abs(cmd[:, 2]) <= ang_threshold)
        return torch.abs(self.ema) * straight.float()


class feet_com_foreaft_centering(ManagerTermBase):
    """沿行进方向约束两脚的平均位置，避免双脚持续落在身体行进方向的后侧。

    整机质心在 FLU 系 x ≈ -0.0143 m，零位鞋底中心 x = +0.0202 m。
    model_7100 曾学出双脚平均 x ≈ -0.042 m（落后质心 28 mm），实机稍有滞后或 +2° 前倾即向前扑倒。
    前进时沿用 min_center_x 下界，后退时围绕参考支撑中心对称使用上界。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        bn = list(env.scene["robot"].data.body_names)
        self.foot_ids = [bn.index("left_foot"), bn.index("right_foot")]
        self.ema_center = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self.ema_center.zero_()
        else:
            self.ema_center[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str = "base_velocity",
        alpha: float = 0.04,
        min_center_x: float = -0.008,
        stride_center_x: float = 0.014,
        cmd_threshold: float = LINEAR_DEADBAND,
    ) -> torch.Tensor:
        robot: Articulation = env.scene["robot"]
        sole_w = _sole_world_pos(robot, self.foot_ids)
        q = yaw_quat(robot.data.root_quat_w)
        rel_l = sole_w[:, 0, :] - robot.data.root_pos_w[:, :3]
        rel_r = sole_w[:, 1, :] - robot.data.root_pos_w[:, :3]
        center_x = 0.5 * (quat_apply_inverse(q, rel_l)[:, 0] + quat_apply_inverse(q, rel_r)[:, 0])
        self.ema_center = (1.0 - alpha) * self.ema_center + alpha * center_x
        vx = env.command_manager.get_command(command_name)[:, 0]
        center_along_motion = (self.ema_center - stride_center_x) * vx.sign()
        margin = stride_center_x - min_center_x
        return (-margin - center_along_motion).clamp_min(0.0) * (vx.abs() > cmd_threshold)


class landing_overstep(ManagerTermBase):
    """交叉跨步加分项:奖励后脚腾空摆动并越过支撑脚落地(按大海鸭 8cm 步幅缩放)。"""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.takeoff_own = torch.zeros(env.num_envs, 2, device=env.device)
        self.takeoff_other = torch.zeros(env.num_envs, 2, device=env.device)
        self.was_air = torch.zeros(env.num_envs, 2, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self.takeoff_own.zero_()
            self.takeoff_other.zero_()
            self.was_air.zero_()
        else:
            self.takeoff_own[env_ids] = 0.0
            self.takeoff_other[env_ids] = 0.0
            self.was_air[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg,
        command_name: str = "base_velocity",
        target_overstep: float = 0.08,
        min_air_time: float = 0.12,
        min_travel: float = 0.04,
        cmd_threshold: float = LINEAR_DEADBAND,
    ) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        contact = _contact_sensor(env, sensor_cfg)
        assert (
            contact.data.current_air_time is not None
            and contact.data.last_air_time is not None
            and contact.data.current_contact_time is not None
        )
        air_time = contact.data.current_air_time[:, sensor_cfg.body_ids]
        in_air = air_time > 0.0

        sole_w = _sole_world_pos(asset, list(asset_cfg.body_ids))
        rel = sole_w - asset.data.root_pos_w[:, None, :3]
        q = yaw_quat(asset.data.root_quat_w).unsqueeze(1).expand(-1, 2, -1).reshape(-1, 4)
        sole_yaw = quat_apply_inverse(q, rel.reshape(-1, 3)).reshape(env.num_envs, 2, 3)

        cmd_xy = env.command_manager.get_command(command_name)[:, :2]
        norm = torch.norm(cmd_xy, dim=1, keepdim=True)
        fallback = torch.zeros_like(cmd_xy)
        fallback[:, 0] = 1.0
        cmd_n = torch.where(norm > 1.0e-3, cmd_xy / torch.clamp(norm, min=1.0e-6), fallback)
        progress = torch.sum(sole_yaw[:, :, :2] * cmd_n.unsqueeze(1), dim=-1)

        just_takeoff = in_air & ~self.was_air
        if torch.any(just_takeoff):
            self.takeoff_own = torch.where(just_takeoff, progress, self.takeoff_own)
            self.takeoff_other = torch.where(just_takeoff, progress.flip(dims=[1]), self.takeoff_other)

        first_contact = contact.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
        last_air = contact.data.last_air_time[:, sensor_cfg.body_ids]
        other_down = contact.data.current_contact_time[:, sensor_cfg.body_ids].flip(dims=[1]) > 0.03

        overstep = progress - progress.flip(dims=[1])
        travel = progress - self.takeoff_own
        started_behind = self.takeoff_own < self.takeoff_other + 0.015
        valid = (
            first_contact
            & other_down
            & started_behind
            & (last_air > min_air_time)
            & (travel > min_travel)
            & (overstep > 0.02)
        )
        score = torch.clamp(overstep / target_overstep, min=0.0, max=1.0)
        reward = torch.sum(score * valid.float(), dim=1)
        self.was_air = in_air
        return reward * _cmd_moving_linear(env, command_name, cmd_threshold).float()


class action_jerk_l2(ManagerTermBase):
    """动作二阶差分 (jerk) 惩罚。

    200 Hz 策略下,一阶 ``action_rate`` 对 8~15 Hz 锯齿的压制不够;二阶差分对
    "方向来回翻转" 更敏感,用来把膝盖/髋横滚的高频抖动压下去。
    历史缓冲在 reset 时清零,首帧按 a 计算,会有一个瞬态,可忽略。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        dim = env.action_manager.total_action_dim
        self._prev = torch.zeros(env.num_envs, dim, device=env.device)
        self._prev2 = torch.zeros_like(self._prev)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self._prev.zero_()
            self._prev2.zero_()
        else:
            self._prev[env_ids] = 0.0
            self._prev2[env_ids] = 0.0

    def __call__(
        self, env: ManagerBasedRLEnv, joint_weights: Sequence[float] | None = None
    ) -> torch.Tensor:
        a = env.action_manager.action
        jerk = a - 2.0 * self._prev + self._prev2
        self._prev2.copy_(self._prev)
        self._prev.copy_(a)
        if joint_weights is None:
            return torch.sum(jerk * jerk, dim=1)
        w = jerk.new_tensor(joint_weights)
        return torch.sum(w * torch.square(jerk), dim=1)


class joint_torque_rate_l2(ManagerTermBase):
    """按策略步差分的实际输出关节力矩变化率惩罚 sum((tau_t - tau_{t-1})^2)，直接消除 ±17 Nm 乒乓力矩尖峰。"""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset: Articulation = env.scene["robot"]
        self._prev_tau = asset.data.applied_torque.clone()
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self._fresh[:] = True
        else:
            self._fresh[env_ids] = True

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tau = env.scene["robot"].data.applied_torque
        diff = tau - self._prev_tau
        diff[self._fresh] = 0.0
        self._prev_tau.copy_(tau)
        self._fresh[:] = False
        return torch.sum(torch.square(diff), dim=1)


class joint_acc_step_l2(ManagerTermBase):
    """按**策略步**差分的关节加速度 L2 惩罚,与物理步长无关。

    官方 ``mdp.joint_acc_l2`` 读 ``asset.data.joint_acc``,它在每个物理步做一次速度差分。
    物理从 5 ms 改成 1 ms 后,差分窗口缩短 5 倍,脚掌落地瞬间的冲击加速度被放大数倍
    (平方后更甚),原先按 5 ms 标定的权重 -1.25e-7 等效变成一个强"别踩地"惩罚,
    策略因此学成蹲低、前倾、拖步。这里改为 ``(qd_t - qd_{t-1}) / step_dt``,
    即 200 Hz 策略步上的平均加速度,与 5 ms 物理时期的数值尺度一致。
    reset 后首帧置零,避免跨 episode 的速度跳变。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
        asset: Articulation = env.scene[self._asset_cfg.name]
        self._prev = asset.data.joint_vel.clone()
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            self._fresh[:] = True
        else:
            self._fresh[env_ids] = True

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
        asset: Articulation = env.scene[asset_cfg.name]
        vel = asset.data.joint_vel
        acc = (vel - self._prev) / env.step_dt
        acc[self._fresh] = 0.0
        self._prev.copy_(vel)
        self._fresh[:] = False
        return torch.sum(torch.square(acc[:, asset_cfg.joint_ids]), dim=1)


class joint_high_frequency_l2(ManagerTermBase):
    """十个实测关节角通过四阶 Butterworth 高通后的均方值，单位 deg²。"""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._robot: Articulation = env.scene["robot"]
        cutoff = cfg.params["cutoff_hz"]
        if not 0.0 < cutoff < 0.5 / env.step_dt:
            raise ValueError("cutoff_hz must be between zero and the policy Nyquist frequency")
        k = math.tan(math.pi * cutoff * env.step_dt)
        self._sections = []
        for angle in (math.pi / 8, 3 * math.pi / 8):
            damping = 2.0 * math.cos(angle)
            b0 = 1.0 / (1.0 + damping * k + k * k)
            a1 = 2.0 * (k * k - 1.0) * b0
            a2 = (1.0 - damping * k + k * k) * b0
            # 每个二阶节的分子为 b0 * [1, -2, 1]，采用转置直接 II 型。
            self._sections.append((b0, a1, a2))
        q = self._robot.data.joint_pos
        self._z1 = [torch.zeros_like(q), torch.zeros_like(q)]
        self._z2 = [torch.zeros_like(q), torch.zeros_like(q)]
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        # 当前姿态对应的稳态初值，避免重置或随机出生姿态产生高频尖峰。
        initial = self._sections[0][0] * self._robot.data.joint_pos[ids]
        self._z1[0][ids] = -initial
        self._z2[0][ids] = initial
        self._z1[1][ids] = 0.0
        self._z2[1][ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, cutoff_hz: float) -> torch.Tensor:
        sample = self._robot.data.joint_pos
        for i, (b0, a1, a2) in enumerate(self._sections):
            feed = b0 * sample
            out = feed + self._z1[i]
            self._z1[i].copy_(self._z2[i] - 2.0 * feed - a1 * out)
            self._z2[i].copy_(feed - a2 * out)
            sample = out
        return torch.rad2deg(sample).square().mean(dim=1)


def swing_phase_contact_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    period: float = 0.80,
    offset: float = 0.5,
    stance_ratio: float = 0.58,
    cmd_threshold: float = LINEAR_DEADBAND,
    ang_threshold: float = YAW_DEADBAND,
    margin: float = 0.06,
) -> torch.Tensor:
    """惩罚“摆动中段触地”，在起脚与落脚两端各留 margin 相位缓冲窗，避免起摆首拍猛抽膝盖造成双峰顿挫。"""
    contact = _contact_sensor(env, sensor_cfg)
    in_contact = contact.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    left, right = _leg_phase(env, period, offset)
    left_swing = (left >= stance_ratio + margin) & (left <= 1.0 - margin)
    right_swing = (right >= stance_ratio + margin) & (right <= 1.0 - margin)
    pen = (in_contact[:, 0] & left_swing).float() + (in_contact[:, 1] & right_swing).float()
    return pen * _cmd_moving(env, command_name, cmd_threshold, ang_threshold).float()


# =========================================================================
# Disney BDX / Open Duck Mini (Microduck) 风格解析逆解参考轨迹模仿奖励
# =========================================================================


def imitation_joint_pos_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    period: float = 0.56,
    stance_ratio: float = 0.56,
    step_height: float = 0.048,
    crouch_dz: float = 0.012,
    sway_y: float = 0.016,
    sway_roll: float = 0.07,
    std: float = 0.35,
) -> torch.Tensor:
    """关节空间参考轨迹指数模仿奖励 (BDX / Open Duck Mini 风格)。

    髋横滚 L2/R2 赋予 0.6 柔和权重，留出动态侧向平衡裕度；矢状面与偏航赋予 1.0 权重，
    引导大腿前后对称迈步与微屈膝灵动姿态。静止指令下 q_ref=0 自动对齐站姿。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    left_ph, _ = _leg_phase(env, period, 0.5)
    cmd = env.command_manager.get_command(command_name)
    q_ref, _, _ = compute_bdx_reference_gait(
        left_ph,
        cmd,
        period=period,
        stance_ratio=stance_ratio,
        step_height=step_height,
        crouch_dz=crouch_dz,
        sway_y=sway_y,
        sway_roll=sway_roll,
    )
    q_cur = asset.data.joint_pos[:, asset_cfg.joint_ids]
    weights = q_cur.new_tensor([1.0, 0.6, 1.0, 1.0, 1.0, 1.0, 0.6, 1.0, 1.0, 1.0])
    err_sq = torch.sum(weights * torch.square(q_cur - q_ref), dim=1)
    return torch.exp(-err_sq / (std * std))


def imitation_joint_pos_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    period: float = 0.56,
    stance_ratio: float = 0.56,
    step_height: float = 0.048,
    crouch_dz: float = 0.012,
    sway_y: float = 0.016,
    sway_roll: float = 0.07,
) -> torch.Tensor:
    """关节空间参考轨迹二次误差惩罚，在训练早期大误差区间提供非饱和全局梯度。"""
    asset: Articulation = env.scene[asset_cfg.name]
    left_ph, _ = _leg_phase(env, period, 0.5)
    cmd = env.command_manager.get_command(command_name)
    q_ref, _, _ = compute_bdx_reference_gait(
        left_ph,
        cmd,
        period=period,
        stance_ratio=stance_ratio,
        step_height=step_height,
        crouch_dz=crouch_dz,
        sway_y=sway_y,
        sway_roll=sway_roll,
    )
    q_cur = asset.data.joint_pos[:, asset_cfg.joint_ids]
    weights = q_cur.new_tensor([1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0])
    return torch.sum(weights * torch.square(q_cur - q_ref), dim=1)


def imitation_sole_pos_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    command_name: str = "base_velocity",
    period: float = 0.56,
    stance_ratio: float = 0.56,
    step_height: float = 0.048,
    crouch_dz: float = 0.012,
    sway_y: float = 0.016,
    sway_roll: float = 0.07,
    std: float = 0.032,
    z_weight: float = 3.0,
) -> torch.Tensor:
    """机身 FLU 系下双脚鞋底三维轨迹逐脚指数模仿奖励（垂向 Z 强化权重，确保直行与转弯均干脆高抬脚）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    left_ph, _ = _leg_phase(env, period, 0.5)
    cmd = env.command_manager.get_command(command_name)
    _, sole_ref, _ = compute_bdx_reference_gait(
        left_ph,
        cmd,
        period=period,
        stance_ratio=stance_ratio,
        step_height=step_height,
        crouch_dz=crouch_dz,
        sway_y=sway_y,
        sway_roll=sway_roll,
    )
    sole_w = _sole_world_pos(asset, list(asset_cfg.body_ids))
    rel_w = sole_w - asset.data.root_pos_w[:, None, :3]
    q_root = asset.data.root_quat_w.unsqueeze(1).expand(-1, 2, -1).reshape(-1, 4)
    sole_b = quat_apply_inverse(q_root, rel_w.reshape(-1, 3)).reshape(env.num_envs, 2, 3)
    axis_w = sole_b.new_tensor([1.0, 1.0, z_weight])
    err_per_foot = torch.sum(axis_w * torch.square(sole_b - sole_ref), dim=2)  # [N, 2]
    return 0.5 * torch.sum(torch.exp(-err_per_foot / (std * std)), dim=1)


def waddle_orientation_l2(
    env: ManagerBasedRLEnv,
    command_name: str = "base_velocity",
    period: float = 0.56,
    stance_ratio: float = 0.56,
    sway_roll: float = 0.07,
    pitch_weight: float = 1.5,
    roll_weight: float = 0.6,
) -> torch.Tensor:
    """BDX 鸭子姿态约束：严格抑制前后俯仰 (防前扑)，同时允许躯干随支撑脚相位自然轻摆 (±4.6°)。"""
    robot: Articulation = env.scene["robot"]
    left_ph, _ = _leg_phase(env, period, 0.5)
    cmd = env.command_manager.get_command(command_name)
    _, _, roll_ref = compute_bdx_reference_gait(
        left_ph, cmd, period=period, stance_ratio=stance_ratio, sway_roll=sway_roll
    )
    g_b = robot.data.projected_gravity_b
    # pitch=0 -> g_x=0; roll=roll_ref -> g_y = -sin(roll_ref)
    gy_ref = -torch.sin(roll_ref)
    return pitch_weight * torch.square(g_b[:, 0]) + roll_weight * torch.square(g_b[:, 1] - gy_ref)


class from_scratch_curriculum(ManagerTermBase):
    """从零训练三段自动爬坡课程：消除高探索噪声下的平滑/冲击惩罚爆炸与高斯平尾滑步局部最优，并在精炼期 100% 逐位还原原配置全部参数。

    1. 起步破局期 (0~180 轮):
       - 将动作平滑、力矩变化率与落地冲击等随探索噪声二次爆炸的惩罚设为温和初值，避免前 50 轮主动摔死；
       - 保留 50%->100% 的高抬脚净空与防擦地约束，同时把鞋底三维模仿高斯宽度放宽至 5.8 cm (z_weight=1.0)，
         使 5.2 cm 目标步高在地面 z=0 处恰好位于高斯最大梯度拐点，让纯零先验网络直接学出真单腿高抬脚；
    2. 全向指令与延迟爬坡期 (80~700 轮):
       - 80~380 轮放开完整后退 (-0.25 m/s) 与快速转向 (±1.40 rad/s) 指令，并将鞋底模仿高斯收紧回原值 (std=0.032, z_weight=3.0)；
       - 150~550 轮线性放开全链路异步 IMU / 编码器 / CAN 下行延迟与传感器噪声；
       - 180~700 轮按 p^1.5 平滑拉满软着陆缓冲、侧摆/力矩平滑与直线里程计纠偏权重；
    3. 纯精炼期 (700~2600 轮，共 1900 轮): 所有奖励惩罚权重及参数、指令范围、噪声与延迟 100% 逐位等于原配置定义值。
    """

    _LIFT_INIT_SCALES: dict[str, float] = {
        "swing_sole_clearance": 0.50,
        "mid_swing_foot_drag": 0.50,
    }
    _REG_INIT_SCALES: dict[str, float] = {
        "action_rate_l2": 0.025,
        "action_jerk_l2": 0.005,
        "foot_landing_impact": 0.01,
        "dof_torques_l2": 0.04,
        "dof_torque_rate_l2": 0.04,
        "dof_acc_l2": 0.33,
        "joint_high_frequency": 0.30,
        "feet_slide": 0.30,
        "imitation_joint_l2": 0.40,
        "straight_path_error": 0.05,
        "gait_cycle_velocity_error": 0.15,
    }

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._bypass = "--resume" in sys.argv
        self._last_applied_iter = -1
        self._progress = 1.0 if self._bypass else 0.0

        # 1) 快照全部目标奖励权重及鞋底高斯参数，保证精炼期 100% 逐位还原 velocity_env_cfg.py 中的定义
        active_rew = set(env.reward_manager.active_terms)
        self._lift_targets: dict[str, tuple[float, float]] = {}
        for name, s0 in self._LIFT_INIT_SCALES.items():
            if name in active_rew:
                self._lift_targets[name] = (s0, float(env.reward_manager.get_term_cfg(name).weight))
        self._reg_targets: dict[str, tuple[float, float]] = {}
        for name, s0 in self._REG_INIT_SCALES.items():
            if name in active_rew:
                self._reg_targets[name] = (s0, float(env.reward_manager.get_term_cfg(name).weight))

        self._sole_imitation_cfg: RewardTermCfg | None = None
        self._target_sole_std: float = 0.032
        self._target_sole_zw: float = 3.0
        if "imitation_sole_pos" in active_rew:
            scfg = env.reward_manager.get_term_cfg("imitation_sole_pos")
            if "std" in scfg.params and "z_weight" in scfg.params:
                self._sole_imitation_cfg = scfg
                self._target_sole_std = float(scfg.params["std"])
                self._target_sole_zw = float(scfg.params["z_weight"])

        # 2) 快照速度指令范围
        cmd_cfg = env.command_manager.get_term("base_velocity").cfg
        self._cmd_cfg = cmd_cfg
        self._target_lin_x = (float(cmd_cfg.ranges.lin_vel_x[0]), float(cmd_cfg.ranges.lin_vel_x[1]))
        self._target_ang_z = (float(cmd_cfg.ranges.ang_vel_z[0]), float(cmd_cfg.ranges.ang_vel_z[1]))
        self._target_inplace = (float(cmd_cfg.inplace_turn_speed[0]), float(cmd_cfg.inplace_turn_speed[1]))

        # 3) 快照策略侧异步观测延迟、偏置与噪声
        self._obs_targets: list[tuple[str, ObservationTermCfg, dict[str, object], tuple[float, float] | None]] = []
        if "policy" in env.observation_manager._group_obs_term_names:
            names = env.observation_manager._group_obs_term_names["policy"]
            cfgs = env.observation_manager._group_obs_term_cfgs["policy"]
            for tname, tcfg in zip(names, cfgs):
                saved_params: dict[str, object] = {}
                if "delay_s_range" in tcfg.params:
                    dr = tcfg.params["delay_s_range"]
                    saved_params["delay_s_range"] = (float(dr[0]), float(dr[1]))
                if "jitter_s" in tcfg.params:
                    saved_params["jitter_s"] = float(tcfg.params["jitter_s"])
                if "bias_max" in tcfg.params:
                    saved_params["bias_max"] = float(tcfg.params["bias_max"])
                saved_noise: tuple[float, float] | None = None
                if tcfg.noise is not None and hasattr(tcfg.noise, "n_min") and hasattr(tcfg.noise, "n_max"):
                    saved_noise = (float(tcfg.noise.n_min), float(tcfg.noise.n_max))
                if saved_params or saved_noise is not None:
                    self._obs_targets.append((tname, tcfg, saved_params, saved_noise))

        # 4) 快照执行器 CAN 下行延迟与力矩环带宽随机化
        self._act_targets: list[tuple[object, int, int, int, tuple[float, float] | None, float]] = []
        robot: Articulation = env.scene["robot"]
        for act in robot.actuators.values():
            if hasattr(act, "_delay_lo") and hasattr(act, "_delay_hi"):
                hz_rng = tuple(act._lag_hz_range) if act._lag_hz_range is not None else None
                self._act_targets.append(
                    (act, int(act._delay_lo), int(act._delay_hi), int(act._jitter_steps), hz_rng, float(act._lag_hz))
                )

    @staticmethod
    def _lerp(a: float, b: float, t: float) -> float:
        return a + (b - a) * t

    @staticmethod
    def _ramp(it: int, start_it: int, end_it: int) -> float:
        if it <= start_it:
            return 0.0
        if it >= end_it:
            return 1.0
        return (it - start_it) / max(1.0, float(end_it - start_it))

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int] | slice,
        steps_per_iter: int = 24,
        lift_full_iter: int = 180,
        cmd_start_iter: int = 80,
        cmd_end_iter: int = 380,
        delay_start_iter: int = 150,
        delay_end_iter: int = 550,
        reg_start_iter: int = 180,
        reg_end_iter: int = 700,
    ) -> float:
        if self._bypass:
            return 1.0

        iteration = int(env.common_step_counter) // max(1, int(steps_per_iter))
        if iteration == self._last_applied_iter:
            return self._progress
        self._last_applied_iter = iteration

        lift_p = self._ramp(iteration, 0, lift_full_iter)
        cmd_p = self._ramp(iteration, cmd_start_iter, cmd_end_iter)
        delay_p = self._ramp(iteration, delay_start_iter, delay_end_iter)
        lin_reg = self._ramp(iteration, reg_start_iter, reg_end_iter)
        reg_p = 1.0 if lin_reg >= 1.0 else (lin_reg**1.5)

        # 1) 鞋底三维模仿高斯从宽捕获域 (std=0.058, z_weight=1.0) 平滑收紧回原值 (std=0.032, z_weight=3.0)
        if self._sole_imitation_cfg is not None:
            if cmd_p >= 1.0:
                self._sole_imitation_cfg.params["std"] = self._target_sole_std
                self._sole_imitation_cfg.params["z_weight"] = self._target_sole_zw
            else:
                self._sole_imitation_cfg.params["std"] = self._lerp(
                    max(0.058, self._target_sole_std), self._target_sole_std, cmd_p
                )
                self._sole_imitation_cfg.params["z_weight"] = self._lerp(1.0, self._target_sole_zw, cmd_p)

        # 2) 更新抬脚净空与平滑/冲击/力矩正则权重 (到达 1.0 时直接写回精确原值)
        for name, (s0, target_w) in self._lift_targets.items():
            tcfg = env.reward_manager.get_term_cfg(name)
            tcfg.weight = target_w if lift_p >= 1.0 else target_w * self._lerp(s0, 1.0, lift_p)

        for name, (s0, target_w) in self._reg_targets.items():
            tcfg = env.reward_manager.get_term_cfg(name)
            tcfg.weight = target_w if reg_p >= 1.0 else target_w * self._lerp(s0, 1.0, reg_p)

        # 3) 更新速度指令空间
        if cmd_p >= 1.0:
            self._cmd_cfg.ranges.lin_vel_x = self._target_lin_x
            self._cmd_cfg.ranges.ang_vel_z = self._target_ang_z
            self._cmd_cfg.inplace_turn_speed = self._target_inplace
        else:
            start_lx = (max(0.08, self._target_lin_x[0]), min(0.35, self._target_lin_x[1]))
            start_az = (max(-0.80, self._target_ang_z[0]), min(0.80, self._target_ang_z[1]))
            start_ip = (min(0.20, self._target_inplace[1]), min(0.80, self._target_inplace[1]))
            self._cmd_cfg.ranges.lin_vel_x = (
                self._lerp(start_lx[0], self._target_lin_x[0], cmd_p),
                self._lerp(start_lx[1], self._target_lin_x[1], cmd_p),
            )
            self._cmd_cfg.ranges.ang_vel_z = (
                self._lerp(start_az[0], self._target_ang_z[0], cmd_p),
                self._lerp(start_az[1], self._target_ang_z[1], cmd_p),
            )
            self._cmd_cfg.inplace_turn_speed = (
                self._lerp(start_ip[0], self._target_inplace[0], cmd_p),
                self._lerp(start_ip[1], self._target_inplace[1], cmd_p),
            )

        # 4) 更新观测延迟与传感器噪声
        for tname, tcfg, saved_params, saved_noise in self._obs_targets:
            if delay_p >= 1.0:
                for k, v in saved_params.items():
                    tcfg.params[k] = v
                if saved_noise is not None and tcfg.noise is not None:
                    tcfg.noise.n_min = saved_noise[0]  # type: ignore[attr-defined]
                    tcfg.noise.n_max = saved_noise[1]  # type: ignore[attr-defined]
            else:
                if "delay_s_range" in saved_params:
                    tgt_lo, tgt_hi = saved_params["delay_s_range"]  # type: ignore[misc]
                    init_hi = min(0.004 if "joint" not in tname else 0.002, tgt_hi)
                    tcfg.params["delay_s_range"] = (
                        self._lerp(0.0, tgt_lo, delay_p),
                        self._lerp(init_hi, tgt_hi, delay_p),
                    )
                if "jitter_s" in saved_params:
                    tcfg.params["jitter_s"] = self._lerp(0.0, float(saved_params["jitter_s"]), delay_p)  # type: ignore[arg-type]
                if "bias_max" in saved_params:
                    tb = float(saved_params["bias_max"])  # type: ignore[arg-type]
                    tcfg.params["bias_max"] = self._lerp(0.20 * tb, tb, delay_p)
                if saved_noise is not None and tcfg.noise is not None:
                    ns = self._lerp(0.40, 1.0, delay_p)
                    tcfg.noise.n_min = saved_noise[0] * ns  # type: ignore[attr-defined]
                    tcfg.noise.n_max = saved_noise[1] * ns  # type: ignore[attr-defined]

        # 5) 更新执行器 CAN 下行延迟与力矩环带宽随机区间
        for act, tgt_lo, tgt_hi, tgt_jit, tgt_hz_rng, nom_hz in self._act_targets:
            if delay_p >= 1.0:
                act._delay_lo = tgt_lo  # type: ignore[attr-defined]
                act._delay_hi = tgt_hi  # type: ignore[attr-defined]
                act._jitter_steps = tgt_jit  # type: ignore[attr-defined]
                act._lag_hz_range = tgt_hz_rng  # type: ignore[attr-defined]
            else:
                init_hi = min(1, tgt_hi)
                act._delay_lo = round(self._lerp(0.0, float(tgt_lo), delay_p))  # type: ignore[attr-defined]
                act._delay_hi = max(act._delay_lo, round(self._lerp(float(init_hi), float(tgt_hi), delay_p)))  # type: ignore[attr-defined]
                act._jitter_steps = round(self._lerp(0.0, float(tgt_jit), delay_p))  # type: ignore[attr-defined]
                if tgt_hz_rng is not None:
                    start_hz_lo = max(tgt_hz_rng[0], nom_hz - 10.0)
                    start_hz_hi = min(tgt_hz_rng[1], nom_hz + 10.0)
                    act._lag_hz_range = (  # type: ignore[attr-defined]
                        self._lerp(start_hz_lo, tgt_hz_rng[0], delay_p),
                        self._lerp(start_hz_hi, tgt_hz_rng[1], delay_p),
                    )

        self._progress = float(reg_p)
        return self._progress
