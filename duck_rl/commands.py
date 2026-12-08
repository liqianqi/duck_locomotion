"""采样站立、直行、原地左/右转和行进转弯的机身速度指令。"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass
from isaaclab.utils.math import wrap_to_pi

from .command_limits import LINEAR_DEADBAND, MAX_YAW_RATE, YAW_DEADBAND
from .foot_odometry import StanceFootOdometry


class DuckVelocityCommand(UniformVelocityCommand):
    """支持专门原地左右转采样的速度指令器。"""

    cfg: DuckVelocityCommandCfg

    def __init__(self, cfg: DuckVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.is_inplace_turn_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.straight_direction = torch.zeros_like(self.heading_target)
        self.straight_heading = torch.zeros_like(self.heading_target)
        self._odometry = StanceFootOdometry(env, self.robot)
        self._last_heading = torch.zeros_like(self.heading_target)
        self._last_turn_rate = torch.zeros_like(self.heading_target)
        self._turn_correction = torch.zeros_like(self.heading_target)
        self._last_policy_step = -1

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        ids = slice(None) if env_ids is None else env_ids
        self.straight_direction[ids] = 0.0
        self._odometry.reset(ids)
        self._last_turn_rate[ids] = 0.0
        self._turn_correction[ids] = 0.0
        return super().reset(env_ids)

    def policy_command(self) -> torch.Tensor:
        """直行保持起步航向，转弯跟踪期望航向变化量。原始指令保留在 command。"""
        raw = self.command
        heading = self.robot.data.heading_w
        straight = (raw[:, 0].abs() > LINEAR_DEADBAND) & (raw[:, 1] == 0.0) & (raw[:, 2].abs() <= YAW_DEADBAND)
        direction = torch.where(straight, raw[:, 0].sign(), 0.0)
        lock = straight & (direction != self.straight_direction)
        self.straight_heading.copy_(torch.where(lock, heading, self.straight_heading))
        self.straight_direction.copy_(direction)
        lateral = self._odometry.update(self._env, self.straight_heading, straight, lock)
        # 倒退时，修正同方向的横偏需要相反的车头转角。
        course_offset = -direction * torch.atan(self.cfg.straight_path_gain * lateral).clamp(
            -self.cfg.straight_path_angle_limit, self.cfg.straight_path_angle_limit
        )
        error = wrap_to_pi(self.straight_heading + course_offset - heading)
        correction = (self.cfg.straight_heading_gain * error).clamp(
            -self.cfg.straight_yaw_limit, self.cfg.straight_yaw_limit
        )
        turn_rate = raw[:, 2]
        yaw_rate = torch.where(straight, correction, turn_rate + self._turn_rate_feedback(turn_rate, heading))
        # 低速直退时策略存在前向偏差。连续校准策略输入，0 和半档以上均保留原值。
        # 原始指令继续用于限加速度、奖励和步态时钟；向前、原地及混合转弯沿用原输入。
        reverse_speed = (-raw[:, 0]).clamp_min(0.0)
        taper = (1.0 - (reverse_speed / 0.125).square()).clamp_min(0.0).square()
        reverse_trim = 0.030 * reverse_speed / (0.0125 + reverse_speed) * taper
        policy_vx = raw[:, 0] - torch.where(straight, reverse_trim, 0.0)
        return torch.stack((policy_vx, raw[:, 1], yaw_rate), dim=1)

    def _turn_rate_feedback(self, requested: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
        # 每段 20 ms 使用上一拍实际下达的名义角速度，同一拍重复读取观测或奖励不会重复积分。
        correction = self._turn_correction
        step = self._env.common_step_counter
        if step != self._last_policy_step:
            measured_angle = wrap_to_pi(heading - self._last_heading)
            angle_error = self._last_turn_rate * self._env.step_dt - measured_angle
            correction = correction + self.cfg.straight_heading_gain * angle_error
            self._last_policy_step = step

        # 临近满档对称收紧反馈余量，满档直接执行原指令；松开或反向时清除上一段的补偿。
        headroom = (MAX_YAW_RATE - requested.abs()).clamp(0.0, self.cfg.straight_yaw_limit)
        same_turn = requested * self._last_turn_rate > 0.0
        self._turn_correction.copy_(torch.where(same_turn, correction.clamp(-headroom, headroom), 0.0))
        self._last_heading.copy_(heading)
        self._last_turn_rate.copy_(requested)
        return self._turn_correction

    def _resample_command(self, env_ids: Sequence[int]):
        ids = (torch.arange(self.num_envs, device=self.device)[env_ids] if isinstance(env_ids, slice)
               else torch.as_tensor(env_ids, device=self.device, dtype=torch.long))
        super()._resample_command(ids)
        if ids.numel() == 0:
            return
        standing = self.is_standing_env[ids]
        self.vel_command_b[ids[standing]] = 0.0
        # 一次抽样生成互斥工况。原地转向比例以非站立样本为分母，
        # 直行比例以余下的行进样本为分母。
        sample = torch.rand(ids.shape, device=self.device)
        turn_fraction = self.cfg.rel_inplace_turn_envs
        turn = ~standing & (sample < turn_fraction)
        straight = ~standing & ~turn & (sample < turn_fraction + (1.0 - turn_fraction) * self.cfg.rel_straight_envs)
        self.is_inplace_turn_env[ids] = turn
        self.is_heading_env[ids[straight | turn]] = False
        self.vel_command_b[ids[straight], 2] = 0.0

        turn_ids = ids[turn]
        lo, hi = self.cfg.inplace_turn_speed
        speed = torch.empty_like(turn_ids, dtype=self.vel_command_b.dtype).uniform_(lo, hi)
        sign = torch.where(torch.rand_like(speed) < 0.5, -1.0, 1.0)
        self.vel_command_b[turn_ids, :2] = 0.0
        self.vel_command_b[turn_ids, 2] = sign * speed


@configclass
class DuckVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = DuckVelocityCommand

    rel_straight_envs: float = 0.0
    rel_inplace_turn_envs: float = 0.22
    inplace_turn_speed: tuple[float, float] = (0.0, MAX_YAW_RATE)
    # 直行保向和转弯航向跟踪共用比例系数（1/s）与角速度补偿上限（rad/s）。
    straight_heading_gain: float = 2.5
    straight_yaw_limit: float = 0.70
    straight_path_gain: float = 3.5  # 横偏（m）到期望斜行角的增益
    straight_path_angle_limit: float = 0.21  # rad，约 12°


def policy_velocity_command(env, command_name: str) -> torch.Tensor:
    return env.command_manager.get_term(command_name).policy_command()
