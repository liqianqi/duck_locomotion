"""平地直行时，从腿部编码器和 IMU 姿态估计相对起步直线的横向位移。"""

import math

import torch

from isaaclab.utils.math import quat_apply
from .duck_cfg import DUCK_JOINTS, LEFT_SOLE_OFFSET, RIGHT_SOLE_OFFSET


def sole_centers_in_torso(q: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """实测 URDF 的双腿正解。q 按左、右腿的髋偏航到踝俯仰排列，形状 (N, 2, 5)。"""
    side = offsets[:, 1].sign()  # 左腿 +1，右腿 -1
    yaw, roll, hip, knee, ankle = q.unbind(dim=2)
    pitches = torch.stack((hip, hip + knee, hip + knee - ankle), dim=2) * side[:, None]
    c1, c2, c3 = pitches.cos().unbind(dim=2)
    s1, s2, s3 = pitches.sin().unbind(dim=2)
    # URDF 股骨和胫骨在零位各向下倾斜 45°，局部 x 偏移的符号相反。
    d = 0.07778170
    x = 0.018 + d * (c1 - s1 - c2 - s2) + c3 * offsets[:, 0] + s3 * offsets[:, 2]
    y = -side * (0.056 + 0.019) + offsets[:, 1]
    z = d * (-s1 - c1 + s2 - c2) - s3 * offsets[:, 0] + c3 * offsets[:, 2]
    y_roll = roll.cos() * y + roll.sin() * z
    z_roll = -roll.sin() * y + roll.cos() * z
    # URDF 两侧的第一轴都绕 z 预旋 180°，偏航及横滚编码器轴均取负。
    x = x - 0.0182
    cx, sx = -yaw.cos(), yaw.sin()
    return torch.stack((cx * x - sx * y_roll, sx * x + cx * y_roll + side * 0.050, z_roll), dim=2)


class StanceFootOdometry:
    """按支撑脚相对躯干的反向位移做里程计；双支撑时平均两脚。"""

    def __init__(self, env, robot):
        self.robot = robot
        joint_ids, _ = robot.find_joints(DUCK_JOINTS, preserve_order=True)
        self.joint_ids = torch.tensor(joint_ids, device=env.device)
        self.offsets = torch.tensor((LEFT_SOLE_OFFSET, RIGHT_SOLE_OFFSET), device=env.device)
        self.period = env.cfg.observations.policy.gait_phase.params["period"]
        self.stance_ratio = env.cfg.actions.joint_pos.stance_ratio
        self.alpha = 1.0 - math.exp(-env.step_dt / 0.2)
        self.previous = torch.zeros(env.num_envs, 2, 2, device=env.device)
        self.valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.lateral = torch.zeros(env.num_envs, device=env.device)
        self.filtered = torch.zeros_like(self.lateral)
        self.last_step = -1

    def reset(self, ids):
        self.valid[ids] = False
        self.lateral[ids] = 0.0
        self.filtered[ids] = 0.0

    def update(self, env, heading: torch.Tensor, straight: torch.Tensor, entering: torch.Tensor) -> torch.Tensor:
        clear = ~straight | entering
        if self.last_step != env.common_step_counter:
            joints = self.robot.data.joint_pos[:, self.joint_ids].view(env.num_envs, 2, 5)
            sole_b = sole_centers_in_torso(joints, self.offsets)
            imu = self.robot.data.root_quat_w[:, None, :].expand(-1, 2, -1)
            sole = quat_apply(imu.reshape(-1, 4), sole_b.reshape(-1, 3)).view(env.num_envs, 2, 3)[..., :2]
            phase_step = env.step_dt / self.period
            clock = env.action_manager.get_term("joint_pos").interactive_gait_clock
            if clock is None:
                phase = (env.episode_length_buf - 0.5) * phase_step
            else:
                # 此处在物理步结束后采样；键盘时钟仍是刚执行步的起点相位。
                # 长停后它从双支撑重新计时，已与按回合累加的时钟分离。
                phase = clock.phase + 0.5 * phase_step
            phases = torch.stack((phase, phase + 0.5), dim=1).remainder(1.0)
            stance = phases < self.stance_ratio
            delta = ((self.previous - sole) * stance[..., None]).sum(dim=1) / stance.sum(dim=1, keepdim=True).clamp_min(1)
            dy = -heading.sin() * delta[:, 0] + heading.cos() * delta[:, 1]
            self.lateral.add_(torch.where(self.valid & ~clear, dy, 0.0))
            self.filtered.add_(self.alpha * (self.lateral - self.filtered))
            self.previous.copy_(sole)
            self.valid.fill_(True)
            self.last_step = env.common_step_counter
        self.lateral.masked_fill_(clear, 0.0)
        self.filtered.masked_fill_(clear, 0.0)
        return self.filtered
