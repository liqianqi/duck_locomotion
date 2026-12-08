"""200 Hz 部署对齐用的关节位置动作项。

在标准 :class:`JointPositionAction` 上增加两个可随机化的 sim2real 环节:

1. **一阶低通** ``a_f[t] = alpha * a[t] + (1 - alpha) * a_f[t-1]``,
   ``alpha`` 每个 env 在 ``filter_alpha_range`` 内随机采样(1.0 = 不滤波)。
2. **动作延迟** 0~N 个策略步,每个 env 在 ``delay_steps_range`` 内随机采样。

注意:``ActionManager._action`` 仍然保存策略的原始输出,所以
``last_action`` 观测和 ``action_rate_l2`` 奖励看到的都是**未滤波、未延迟**的动作,
与实机部署端 ``last_action = action`` 的语义一致;真正送到 articulation 的是
滤波 + 延迟后的目标。

实机部署需要与训练时的 ``alpha`` 对齐:如果训练用了 ``filter_alpha_range=(0.4, 1.0)``,
部署端 ``alpha`` 取该区间内的值(推荐 0.5~0.7)都能工作。
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass

from .mdp import _cmd_moving, swing_height_profile, update_substep_sensor_buffer
from .reference_gait import InteractiveGaitClock


class SmoothedJointPositionAction(JointPositionAction):
    """带一阶低通 + 整数步延迟的关节位置动作。"""

    cfg: SmoothedJointPositionActionCfg

    def __init__(self, cfg: SmoothedJointPositionActionCfg, env):
        super().__init__(cfg, env)

        delay_lo, delay_hi = cfg.delay_steps_range
        if delay_lo < 0 or delay_hi < delay_lo:
            raise ValueError(f"invalid delay_steps_range: {cfg.delay_steps_range}")
        alpha_lo, alpha_hi = cfg.filter_alpha_range
        if not (0.0 < alpha_lo <= alpha_hi <= 1.0):
            raise ValueError(f"invalid filter_alpha_range: {cfg.filter_alpha_range}")

        self._max_delay = int(delay_hi)
        # 延迟环形缓冲:所有 env 同步 step,共用一个写指针
        self._hist = torch.zeros(
            self.num_envs, self._max_delay + 1, self.action_dim, device=self.device
        )
        self._ptr = 0
        self._filtered = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._alpha = torch.ones(self.num_envs, 1, device=self.device)
        self._delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._has_state = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)

        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        elif isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        n = ids.numel()

        delay_lo, delay_hi = self.cfg.delay_steps_range
        # inclusive upper bound
        self._delay[ids] = torch.randint(int(delay_lo), int(delay_hi) + 1, (n,), device=self.device)

        alpha_lo, alpha_hi = self.cfg.filter_alpha_range
        self._alpha[ids] = (
            torch.rand(n, 1, device=self.device) * (float(alpha_hi) - float(alpha_lo)) + float(alpha_lo)
        )

        self._filtered[ids] = 0.0
        self._hist[ids] = 0.0
        self._has_state[ids] = False

    def _filter_and_delay(self, actions: torch.Tensor) -> torch.Tensor:
        # 1) 一阶低通;reset 后的第一帧直接取当前动作,避免从 0 慢慢爬
        fresh = ~self._has_state
        ema = self._alpha * actions + (1.0 - self._alpha) * self._filtered
        self._filtered = torch.where(fresh.unsqueeze(1), actions, ema)
        self._has_state[:] = True

        if self._max_delay == 0:
            return self._filtered

        # reset 后把整个延迟缓冲填成当前动作,避免前 D 拍输出 0
        if bool(fresh.any()):
            self._hist[fresh] = self._filtered[fresh].unsqueeze(1).expand(-1, self._max_delay + 1, -1)

        # 2) 整数步延迟
        self._ptr = (self._ptr + 1) % (self._max_delay + 1)
        self._hist[:, self._ptr] = self._filtered
        idx = (self._ptr - self._delay) % (self._max_delay + 1)
        return self._hist[torch.arange(self.num_envs, device=self.device), idx]

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(self._filter_and_delay(actions))


@configclass
class SmoothedJointPositionActionCfg(JointPositionActionCfg):
    """:class:`SmoothedJointPositionAction` 的配置。"""

    class_type: type = SmoothedJointPositionAction

    delay_steps_range: tuple[int, int] = (0, 0)
    """每个 env 随机采样的动作延迟(策略步),(0, 0) = 不延迟。"""

    filter_alpha_range: tuple[float, float] = (1.0, 1.0)
    """每个 env 随机采样的一阶低通 alpha,(1.0, 1.0) = 不滤波。"""


class DeltaJointPositionAction(JointPositionAction):
    """policy 输出关节位置增量，action term 积分成绝对目标。

    结构性抑制高频动作：policy 输出的是每拍增量，目标 = 上一拍目标 + scale * 增量，
    再 clip 到关节限位。即使 policy 输出有 20 Hz 抖动，积分后的目标也不会逐拍跳变；
    配合 action_rate/jerk 惩罚，不再依赖部署端低通滤波。
    """

    cfg: "DeltaJointPositionActionCfg"

    def __init__(self, cfg: "DeltaJointPositionActionCfg", env):
        super().__init__(cfg, env)
        if not torch.is_tensor(self._offset):
            self._offset = torch.full(
                (self.num_envs, self.action_dim), float(self._offset), device=self.device
            )
        self._target = self._offset.clone()
        self._target_limits = self._asset.data.joint_pos_limits[:, self._joint_ids].clone()

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        elif isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._target[ids] = self._offset[ids]

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        delta = self._scale * actions
        self._target += delta
        self._target = torch.max(torch.min(self._target, self._target_limits[:, :, 1]), self._target_limits[:, :, 0])
        self._processed_actions = self._target.clone()


@configclass
class DeltaJointPositionActionCfg(JointPositionActionCfg):
    """``DeltaJointPositionAction`` 的配置。scale 是每策略步的增量缩放 (rad/step)。"""

    class_type: type = DeltaJointPositionAction


class TrajectoryPriorJointPositionAction(SmoothedJointPositionAction):
    """镜像步态先验加策略残差，再平滑完整的关节位置目标。"""

    cfg: "TrajectoryPriorJointPositionActionCfg"

    def __init__(self, cfg: "TrajectoryPriorJointPositionActionCfg", env):
        super().__init__(cfg, env)
        # 在腿自身的矢状面内，髋 + 膝 - 踝为脚掌俯仰角。镜像轴的符号相反。
        self._lift_offsets = torch.zeros(2, self.action_dim, device=self.device)
        for leg, (side, sign) in enumerate((("l", 1.0), ("r", -1.0))):
            for joint, amplitude in (
                (f"dof_{side}3_joint", cfg.ankle_lift - cfg.knee_lift),
                (f"dof_{side}4_joint_inv", cfg.knee_lift),
                (f"dof_{side}5_joint_inv", cfg.ankle_lift),
            ):
                self._lift_offsets[leg, self._joint_names.index(joint)] = sign * amplitude
        self._limits = self._asset.data.joint_pos_limits[:, self._joint_ids]
        if cfg.stop_blend_s < 0:
            raise ValueError("stop_blend_s must be nonnegative")
        self._stop_steps = max(1, round(cfg.stop_blend_s / env.step_dt))
        self._stop_anchor = torch.zeros_like(self._filtered)
        self._stop_step = torch.full_like(self._delay, self._stop_steps)
        self._was_moving = torch.zeros_like(self._has_state)

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        initial = self._asset.data.default_joint_pos[ids][:, self._joint_ids]
        self._filtered[ids] = initial
        self._hist[ids] = initial.unsqueeze(1)
        self._has_state[ids] = True
        self._stop_anchor[ids] = initial
        self._stop_step[ids] = self._stop_steps
        self._was_moving[ids] = False

    def process_actions(self, actions: torch.Tensor):
        JointPositionAction.process_actions(self, actions)
        lift = swing_height_profile(self._env, self.cfg.period, self.cfg.stance_ratio)
        moving = _cmd_moving(self._env, "base_velocity")
        target = self._processed_actions + (lift * moving.unsqueeze(1)) @ self._lift_offsets
        target = target.clamp(self._limits[..., 0], self._limits[..., 1])

        # 速度指令立即归零。摆腿中途松键时，从上一帧滤波目标平滑过渡到站立策略的输出。
        stopping = self._was_moving & ~moving
        self._stop_anchor.copy_(torch.where(stopping[:, None], self._filtered, self._stop_anchor))
        step = torch.where(stopping, 0, self._stop_step) + 1
        self._stop_step.copy_(torch.where(moving, self._stop_steps, step.clamp(max=self._stop_steps)))
        t = self._stop_step[:, None].to(target.dtype) / self._stop_steps
        blend = t.square() * (3.0 - 2.0 * t)
        target = torch.where(t < 1.0, torch.lerp(self._stop_anchor, target, blend), target)
        self._was_moving.copy_(moving)
        self._processed_actions = self._filter_and_delay(target)


@configclass
class TrajectoryPriorJointPositionActionCfg(SmoothedJointPositionActionCfg):
    class_type: type = TrajectoryPriorJointPositionAction
    period: float = 0.60
    stance_ratio: float = 0.58
    knee_lift: float = 0.35
    ankle_lift: float = 0.20
    stop_blend_s: float = 0.12


class MidSwingLiftJointPositionAction(SmoothedJointPositionAction):
    """绝对关节位置目标 + 镜像对称摆动中段小幅抬膝助力 + 一阶低通 + 停步平滑 + 动作延迟。

    只在“有速度指令 + 处于摆动相中段”时给膝关节一个平滑的小幅抬高 (0.15 rad ≈ 8.6°):
      - 左膝 (dof_l4_joint_inv, +Y 轴在旋转后使脚底向上): +boost * lift_l
      - 右膝 (dof_r4_joint_inv, 轴向与左腿相反):           -boost * lift_r
    与部署端 RL_INFER/src/main.cpp 严格对齐：
      1) ActionManager.action 保持未滤波 raw action(供 last_action 观测与平滑惩罚使用);
      2) 对 raw action 做一阶低通 alpha 滤波后乘 scale + offset, 再叠加镜像抬膝助力;
      3) 松键停步时用 stop_blend_s (默认 0.12 s) 三次 Hermite 曲线平滑过渡到站立目标。
      4) 最终目标经 delay_steps_range 整数步延迟缓冲后下发给物理引擎。
    """

    cfg: "MidSwingLiftJointPositionActionCfg"

    def __init__(self, cfg: "MidSwingLiftJointPositionActionCfg", env):
        super().__init__(cfg, env)
        self.interactive_gait_clock: InteractiveGaitClock | None = None
        names = list(self._joint_names)
        self._left_knee = [i for i, n in enumerate(names) if "l4" in n.lower()]
        self._right_knee = [i for i, n in enumerate(names) if "r4" in n.lower()]
        self._period = float(cfg.period)
        self._stance_ratio = float(cfg.stance_ratio)
        self._boost = float(cfg.boost)
        self._window = float(cfg.window)
        self._limits = self._asset.data.joint_pos_limits[:, self._joint_ids]
        if cfg.stop_blend_s < 0:
            raise ValueError("stop_blend_s must be nonnegative")
        self._stop_steps = max(1, round(cfg.stop_blend_s / env.step_dt)) if cfg.stop_blend_s > 0 else 0
        self._stop_anchor = torch.zeros_like(self._filtered)
        self._last_target = torch.zeros_like(self._filtered)
        self._stop_step = torch.full_like(self._delay, max(1, self._stop_steps))
        self._was_moving = torch.zeros_like(self._has_state)

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        initial = self._asset.data.default_joint_pos[ids][:, self._joint_ids]
        self._last_target[ids] = initial
        self._stop_anchor[ids] = initial
        self._hist[ids] = initial.unsqueeze(1)
        self._stop_step[ids] = max(1, self._stop_steps)
        self._was_moving[ids] = False

    def process_actions(self, actions: torch.Tensor):
        # 1) 保存原始动作并仅对 raw_actions 执行一阶低通（与部署端 action_filtered 对齐）
        self._raw_actions[:] = actions
        fresh = ~self._has_state
        ema = self._alpha * actions + (1.0 - self._alpha) * self._filtered
        self._filtered = torch.where(fresh.unsqueeze(1), actions, ema)
        self._has_state[:] = True

        # 2) 线性缩放 + 默认零位偏移
        target = self._offset + self._scale * self._filtered

        # 3) 镜像对称摆动中段抬膝助力（左膝 +boost，右膝 -boost）
        env = self._env
        clock = self.interactive_gait_clock
        if clock is None:
            t = env.episode_length_buf.float() * env.step_dt
            phase = torch.remainder(t, self._period) / self._period
        else:
            phase = clock.phase
        left = phase
        right = torch.remainder(phase + 0.5, 1.0)

        def swing01(p: torch.Tensor) -> torch.Tensor:
            return torch.clamp((p - self._stance_ratio) / (1.0 - self._stance_ratio), 0.0, 1.0)

        def window(x: torch.Tensor) -> torch.Tensor:
            return torch.exp(-0.5 * ((x - 0.5) / self._window) ** 2)

        moving_bool = _cmd_moving(env, "base_velocity")
        moving = moving_bool.float() if clock is None else clock.amplitude
        lift_l = moving * window(swing01(left))
        lift_r = moving * window(swing01(right))
        for i in self._left_knee:
            target[:, i] = target[:, i] + self._boost * lift_l
        for i in self._right_knee:
            target[:, i] = target[:, i] - self._boost * lift_r

        target = torch.max(torch.min(target, self._limits[:, :, 1]), self._limits[:, :, 0])

        # 4) 停步平滑过渡: 松键瞬间从上一拍实际目标平滑过渡到站立策略目标, 防止悬空腿砸地
        if self._stop_steps > 0:
            stopping = self._was_moving & ~moving_bool
            self._stop_anchor.copy_(torch.where(stopping[:, None], self._last_target, self._stop_anchor))
            step = torch.where(stopping, 0, self._stop_step) + 1
            self._stop_step.copy_(torch.where(moving_bool, self._stop_steps, step.clamp(max=self._stop_steps)))
            u = self._stop_step[:, None].to(target.dtype) / self._stop_steps
            blend = u.square() * (3.0 - 2.0 * u)
            target = torch.where(u < 1.0, torch.lerp(self._stop_anchor, target, blend), target)
        self._was_moving.copy_(moving_bool)
        self._last_target.copy_(target)

        # 5) 整数步延迟缓冲，模拟实机 CAN + 驱动闭环滞后 (5~15 ms)
        if self._max_delay == 0:
            self._processed_actions = target.clone()
            return
        if bool(fresh.any()):
            self._hist[fresh] = target[fresh].unsqueeze(1).expand(-1, self._max_delay + 1, -1)
        self._ptr = (self._ptr + 1) % (self._max_delay + 1)
        self._hist[:, self._ptr] = target
        idx = (self._ptr - self._delay) % (self._max_delay + 1)
        self._processed_actions = self._hist[torch.arange(self.num_envs, device=self.device), idx].clone()

    def apply_actions(self):
        update_substep_sensor_buffer(self._env, before_sim_step=True)
        super().apply_actions()


@configclass
class MidSwingLiftJointPositionActionCfg(SmoothedJointPositionActionCfg):
    class_type: type = MidSwingLiftJointPositionAction
    period: float = 0.60
    stance_ratio: float = 0.58
    boost: float = 0.15
    window: float = 0.15
    stop_blend_s: float = 0.12
