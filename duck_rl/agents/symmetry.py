"""大海鸭在机身矢状面的镜像，用于 RSL-RL 的 PPO 数据增强。"""

import torch
from tensordict import TensorDict


def _mirror_joints(joints: torch.Tensor) -> torch.Tensor:
    # 顺序为 L1..L5、R1..R5。偏航、横滚的转动方向在镜像下反转；
    # 俯仰在镜像下同向，但 URDF 左右髋、膝、踝的俯仰轴各自反号。
    left, right = joints.split(5, dim=-1)
    return -torch.cat((right, left), dim=-1)


def _mirror_observations(obs: torch.Tensor, critic: bool) -> torch.Tensor:
    # 布局来自 DuckObservationsCfg；critic 末尾额外拼接机身线速度。
    sizes = [3, 3, 3, 10, 10, 10, 2] + ([3] if critic else [])
    cmd, ang_vel, gravity, pos, vel, last_action, phase, *lin_vel = obs.split(sizes, dim=-1)
    polar = obs.new_tensor([1, -1, 1])
    parts = [
        cmd * obs.new_tensor([1, -1, -1]),
        ang_vel * -polar,  # 角速度是轴向矢量
        gravity * polar,
        _mirror_joints(pos),
        _mirror_joints(vel),
        _mirror_joints(last_action),
        -phase,  # 左右腿交换相当于时钟增加半周期，站立时 (0, 0) 保持为零。
    ]
    if critic:
        parts.append(lin_vel[0] * polar)
    return torch.cat(parts, dim=-1)


@torch.no_grad()
def augment_left_right(
    env, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """按 RSL-RL 的 minibatch 顺序返回原始样本，再返回其镜像。"""
    obs_aug = None
    if obs is not None:
        mirrored = obs.clone(recurse=False)
        mirrored["policy"] = _mirror_observations(obs["policy"], critic=False)
        mirrored["critic"] = _mirror_observations(obs["critic"], critic=True)
        obs_aug = torch.cat((obs, mirrored), dim=0)
    actions_aug = None if actions is None else torch.cat((actions, _mirror_joints(actions)), dim=0)
    return obs_aug, actions_aug
