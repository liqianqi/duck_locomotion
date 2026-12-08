"""带力矩环一阶滞后的显式 PD 执行器。

Isaac Lab 的 ``ImplicitActuator`` 把 PD 交给 PhysX 隐式求解,torque 由求解器直接施加,
**没有**力矩/电流环的动态,无法在中间加滤波。这里改用显式的 ``IdealPDActuator``:

    tau_pd   = kp * (q_des - q) + kd * (0 - qdot)
    tau_cmd = clip(tau_pd, -effort_limit, +effort_limit)
    tau_sim += alpha * (tau_cmd - tau_sim)     # 对限幅后的指令施加一阶滞后

实机驱动器力矩环实测 ~150 Hz(7 ms 到 0),对应 tau = 1/(2*pi*150) = 1.06 ms。
1 kHz 物理下用 ``lag_substeps=1, lag_dt=0.001``(每个 1 ms 物理步积分一次);
200 Hz 物理下用 ``lag_substeps=5, lag_dt=0.001``(5 个 1 ms 子步)。
``lag_substeps * lag_dt`` 必须等于 ``sim.dt``,初始化时会检查。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils.types import ArticulationActions
from isaaclab.utils import configclass


class TorqueLagActuator(IdealPDActuator):
    """显式 PD + 物理子步级指令传输延迟随机化 + 一阶力矩环带宽随机化。"""

    cfg: TorqueLagActuatorCfg

    def __init__(self, cfg: TorqueLagActuatorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self._lag_hz = float(cfg.torque_lag_hz)
        self._lag_hz_range = cfg.torque_lag_hz_range
        self._lag_dt = float(cfg.lag_dt)
        self._sim_dt = float(cfg.sim_dt)
        self._lag_substeps = max(1, int(cfg.lag_substeps))
        expected_dt = self._lag_substeps * self._lag_dt
        if abs(expected_dt - self._sim_dt) > 1e-6:
            raise ValueError(
                f"TorqueLagActuator: lag_substeps*lag_dt={expected_dt} != sim_dt={cfg.sim_dt}. "
                "1 kHz physics -> (1, 0.001); 500 Hz physics -> (2, 0.001)."
            )
        nominal_alpha = 1.0 - math.exp(-2.0 * math.pi * self._lag_hz * self._lag_dt)
        self._lag_alpha = torch.full(
            (self._num_envs, self.num_joints), nominal_alpha, dtype=torch.float32, device=self._device
        )
        self._tau_state = torch.zeros(self._num_envs, self.num_joints, device=self._device)

        lo_s, hi_s = cfg.cmd_delay_s_range
        if lo_s < 0.0 or hi_s < lo_s:
            raise ValueError(f"invalid cmd_delay_s_range: {cfg.cmd_delay_s_range}")
        self._delay_lo = max(0, round(float(lo_s) / self._sim_dt))
        self._delay_hi = max(self._delay_lo, round(float(hi_s) / self._sim_dt))
        self._jitter_steps = max(0, round(float(cfg.cmd_jitter_s) / self._sim_dt))
        self._max_delay = self._delay_hi + self._jitter_steps
        self._buf_len = self._max_delay + 2
        self._q_des_buf = torch.zeros(self._num_envs, self._buf_len, self.num_joints, device=self._device)
        self._ptr = 0
        self._substep_count = 0
        self._base_delay = torch.full(
            (self._num_envs, self.num_joints), self._delay_lo, dtype=torch.long, device=self._device
        )
        self._cur_delay = self._base_delay.clone()
        self._fresh = torch.ones(self._num_envs, dtype=torch.bool, device=self._device)
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None):
        if env_ids is None:
            ids: slice | torch.Tensor = slice(None)
            n = self._num_envs
        elif isinstance(env_ids, slice):
            ids = env_ids
            n = len(range(*env_ids.indices(self._num_envs)))
        else:
            ids = torch.as_tensor(env_ids, device=self._device, dtype=torch.long)
            n = int(ids.numel())
        if n == 0:
            return

        self._tau_state[ids] = 0.0
        self._fresh[ids] = True

        if self._lag_hz_range is not None:
            hz_lo, hz_hi = float(self._lag_hz_range[0]), float(self._lag_hz_range[1])
            hz = torch.empty((n, self.num_joints), device=self._device).uniform_(hz_lo, hz_hi)
            self._lag_alpha[ids] = 1.0 - torch.exp(-2.0 * math.pi * hz * self._lag_dt)
        else:
            nominal_alpha = 1.0 - math.exp(-2.0 * math.pi * self._lag_hz * self._lag_dt)
            self._lag_alpha[ids] = nominal_alpha

        if self._max_delay > 0:
            # 同一 CAN 总线共享主传输延迟 + 各电机顺序发帧的 0~1 子步微偏置
            bus_delay = torch.randint(self._delay_lo, self._delay_hi + 1, (n, 1), device=self._device)
            if self._delay_hi > self._delay_lo:
                stagger = torch.randint(0, 2, (n, self.num_joints), device=self._device)
                sampled = (bus_delay + stagger).clamp(self._delay_lo, self._delay_hi)
            else:
                sampled = bus_delay.expand(n, self.num_joints)
            self._base_delay[ids] = sampled
            self._cur_delay[ids] = sampled

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        if self._max_delay > 0 and control_action.joint_positions is not None:
            q_des = control_action.joint_positions
            if bool(self._fresh.any()):
                self._q_des_buf[self._fresh] = q_des[self._fresh].unsqueeze(1).expand(-1, self._buf_len, -1)
                self._fresh[:] = False

            self._ptr = (self._ptr + 1) % self._buf_len
            self._q_des_buf[:, self._ptr] = q_des

            if self._jitter_steps > 0 and (self._substep_count % 10 == 0):
                jit = torch.randint(
                    -self._jitter_steps,
                    self._jitter_steps + 1,
                    self._base_delay.shape,
                    device=self._device,
                )
                self._cur_delay = (self._base_delay + jit).clamp(0, self._max_delay)
            self._substep_count += 1

            read_idx = (self._ptr - self._cur_delay) % self._buf_len
            control_action.joint_positions = torch.gather(
                self._q_des_buf, 1, read_idx.unsqueeze(1)
            ).squeeze(1)

        control_action = super().compute(control_action, joint_pos, joint_vel)
        # super() 已把裁剪后的 PD 力矩写进 applied_effort;现在让它过力矩环
        tau_cmd = self.applied_effort
        for _ in range(self._lag_substeps):
            self._tau_state += self._lag_alpha * (tau_cmd - self._tau_state)
        self.applied_effort[:] = self._tau_state
        control_action.joint_efforts = self._tau_state
        return control_action


@configclass
class TorqueLagActuatorCfg(IdealPDActuatorCfg):
    """``TorqueLagActuator`` 的配置。"""

    class_type: type = TorqueLagActuator

    torque_lag_hz: float = 150.0
    """力矩/电流环标称 -3 dB 带宽(Hz)。"""

    torque_lag_hz_range: tuple[float, float] | None = None
    """若非 None，则在每次 reset 时按 (lo_hz, hi_hz) 为各电机随机采样力矩环带宽。"""

    cmd_delay_s_range: tuple[float, float] = (0.0, 0.0)
    """CAN 下发位置指令到驱动器接收的传输延迟随机区间(s)，按 sim_dt 物理子步 (2ms) 分辨率建模。"""

    cmd_jitter_s: float = 0.0
    """每策略拍 USB-CAN 发包调度的抖动幅度(s)。"""

    lag_substeps: int = 1
    """每个物理步内积分力矩滞后的子步数。"""

    lag_dt: float = 0.001
    """子步时长(s)。lag_substeps * lag_dt 必须等于 sim.dt。"""

    sim_dt: float = 0.001
    """物理步长(s),仅用于校验 lag_substeps * lag_dt 及换算指令延迟子步数。"""
