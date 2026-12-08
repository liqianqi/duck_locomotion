"""采样站立、直行、原地左/右转和行进转弯的机身速度指令。"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass


class DuckVelocityCommand(UniformVelocityCommand):
    """支持专门原地左右转采样的速度指令器。"""

    cfg: DuckVelocityCommandCfg

    def __init__(self, cfg: DuckVelocityCommandCfg, env):
        super().__init__(cfg, env)
        self.is_inplace_turn_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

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
    inplace_turn_speed: tuple[float, float] = (0.25, 0.80)
