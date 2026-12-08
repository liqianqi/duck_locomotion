"""交互式回放实测版大海鸭策略，W/S 前后移动，A/D 左右转向。

用法(必须在有图形界面的终端里跑,不能加 --headless):
    cd /home/ubuntu/AI/duck_locomotion

    /home/ubuntu/isaacsim_venv/bin/python play_wasd.py

默认从本项目的训练日志加载最新的完整权重，可通过 --checkpoint 选择对照模型。

按键说明(先用鼠标左键点一下 Isaac Sim 3D 视口,否则收不到键盘事件):
  W / ↑、S / ↓   前进、后退；可与转向组合
  Q / A / ←、E / D / →  左转、右转
  + / -          提高、降低速度，每次调整上限的 10%
  空格 / L       停步；松开方向键也会归零
"""

from __future__ import annotations

import argparse
from collections import deque
import math
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, cast

# 新训练日志位于 logs/rsl_rl/<experiment_name>/。
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher  # noqa: E402

import duck_rl  # noqa: F401, E402  触发 gym.register
from duck_rl.command_limits import MAX_DRIVE_ACCELERATION, MAX_FORWARD_SPEED, MAX_REVERSE_SPEED, MAX_YAW_RATE  # noqa: E402

_RSL_RL_DIRS = [
    Path("/home/ubuntu/IsaacLab/scripts/reinforcement_learning/rsl_rl"),
    PROJECT_ROOT.parents[1] / "IsaacLab/scripts/reinforcement_learning/rsl_rl",
]
for _d in _RSL_RL_DIRS:
    if (_d / "cli_args.py").is_file():
        sys.path.insert(0, str(_d))
        break
else:
    raise FileNotFoundError("未找到 Isaac Lab rsl_rl/cli_args.py")

import cli_args  # isort: skip  # noqa: E402

parser = argparse.ArgumentParser(description="Play a trained Duck RL policy with WASD keyboard control.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="Isaac-Velocity-Flat-DuckRL-Play-v0", help="Name of the task.")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="RL agent config entry point.")
parser.add_argument("--seed", type=int, default=None, help="Random seed.")
parser.add_argument(
    "--no-real-time",
    action="store_false",
    dest="real_time",
    default=True,
    help="Disable real-time stepping (run as fast as the GPU allows).",
)
parser.add_argument("--allow_backward", action=argparse.BooleanOptionalAction, default=True, help="允许 S 后退，默认启用。")
parser.add_argument("--vx_max", type=float, help=f"W 的速度上限（默认 {MAX_FORWARD_SPEED} m/s）。")
parser.add_argument("--reverse-max", type=float, help=f"S 的速度幅值上限（默认 {MAX_REVERSE_SPEED} m/s）。")
parser.add_argument("--wz_max", type=float, help=f"A/D 的转向速度上限（默认 {MAX_YAW_RATE} rad/s）。")
parser.add_argument("--speed-scale", type=float, help="初始速度比例 0–1。默认 0.7；手动指定速度上限时默认 1。")
parser.add_argument("--plot", action="store_true", default=False, help="开启独立关节角度曲线窗口。")
parser.add_argument("--no-plot", action="store_true", default=False, help="兼容旧参数：关闭关节角度实时曲线窗口。")
parser.add_argument("--fps", type=int, default=24, help="3D 视口目标渲染帧率 (默认 24 FPS，兼顾流畅画面与实时速度)。")
parser.add_argument("--physics-1khz", action="store_true", default=False, help="使用 1kHz 显式力矩环慢速物理步（默认使用 200Hz 隐式 PD 以大幅提升实时回放速度）。")
parser.add_argument("--filter-alpha", type=float, default=None, help="覆盖动作滤波 alpha (0.1≈4Hz, 0.2≈8Hz)；默认用 env cfg。")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
speed_limits = (args_cli.vx_max, args_cli.reverse_max, args_cli.wz_max)
if any(v is not None and (not math.isfinite(v) or v < 0.0) for v in speed_limits):
    parser.error("速度上限必须为有限的非负数。")
if args_cli.speed_scale is None:
    args_cli.speed_scale = 1.0 if any(v is not None for v in speed_limits) else 0.7
if not 0.0 <= args_cli.speed_scale <= 1.0:
    parser.error("--speed-scale 必须在 0 到 1 之间。")
if args_cli.vx_max is None:
    args_cli.vx_max = MAX_FORWARD_SPEED
if args_cli.reverse_max is None:
    args_cli.reverse_max = MAX_REVERSE_SPEED
if args_cli.wz_max is None:
    args_cli.wz_max = MAX_YAW_RATE
if getattr(args_cli, "rendering_mode", None) is None:
    args_cli.rendering_mode = "performance"
headless = args_cli.headless or os.environ.get("HEADLESS") == "1"
livestream = args_cli.livestream if args_cli.livestream >= 0 else int(os.environ.get("LIVESTREAM", "0"))
if headless and not livestream:
    parser.error("键盘遥控需要 Isaac Sim 视口。无界面评估请运行 eval_actuator_ablation.py。")
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from duck_rl.reference_gait import InteractiveGaitClock  # noqa: E402
import carb.input  # noqa: E402
import carb.settings  # noqa: E402
from packaging import version  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.devices.keyboard import Se2KeyboardCfg  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab.utils.dict import class_to_dict  # noqa: E402

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlBaseRunnerCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
    handle_deprecated_rsl_rl_cfg,
)

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import get_checkpoint_path  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

installed_version = metadata.version("rsl-rl-lib")


class DuckWASDKeyboard:
    """按住前进与转向键可组合行走，同方向的多个别名共享同一档速度。"""

    _forward = {"W", "UP", "NUMPAD_8"}
    _back = {"S", "DOWN", "NUMPAD_2"}
    _left = {"Q", "A", "LEFT", "NUMPAD_4", "NUMPAD_7"}
    _right = {"E", "D", "RIGHT", "NUMPAD_6", "NUMPAD_9"}
    _speed_steps = {"EQUAL": 1, "NUMPAD_ADD": 1, "MINUS": -1, "NUMPAD_SUBTRACT": -1}

    def __init__(
        self, cfg: Se2KeyboardCfg, viewport, allow_backward: bool = True,
        reverse_max: float = MAX_REVERSE_SPEED, speed_scale: float = 1.0,
    ):
        self._stop = {"L", "SPACE"} if allow_backward else {"L", "SPACE"} | self._back
        self._keys = self._forward | self._back | self._left | self._right | self._stop | self._speed_steps.keys()
        self._pressed: set[str] = set()
        self._viewport = viewport
        self._appwindow = viewport.app_window
        self._keyboard = self._appwindow.get_keyboard()
        self._input = carb.input.acquire_input_interface()
        self.reverse_max = reverse_max if allow_backward else 0.0
        self.speed_scale = speed_scale
        self.v_x_sensitivity = cfg.v_x_sensitivity
        self.omega_z_sensitivity = cfg.omega_z_sensitivity
        self._device = cfg.sim_device
        self.requested_command = torch.zeros(3, dtype=torch.float32, device=self._device)
        self.policy_input_command = self.requested_command.unsqueeze(0)
        # order=0 插到订阅队列首位，先于 Kit 的快捷键处理器接收本视口键盘事件。
        self._subscription = self._input.subscribe_to_input_events(self._on_input, device=self._keyboard, order=0)
        self._focus_subscription = self._appwindow.get_window_focus_event_stream().create_subscription_to_pop(
            self._on_window_focus
        )

    @property
    def speed_readout(self) -> str:
        scale = self.speed_scale
        return (
            f"Speed {scale:.0%}    W {scale * self.v_x_sensitivity:.3f} m/s    "
            f"S {-scale * self.reverse_max:.3f} m/s    A/D {scale * self.omega_z_sensitivity:.2f} rad/s"
        )

    def __str__(self) -> str:
        back = "S/↓ 后退" if "S" not in self._stop else "S/↓ 停步"
        return (
            f"=== 实测版大海鸭键盘遥控 ===\n  W/↑ 前进，{back}，A/Q/← 左转，D/E/→ 右转\n"
            f"  +/- 调整速度，空格/L 停步。点击 3D 视口激活键盘。\n  {self.speed_readout}"
        )

    def close(self):
        self._input.unsubscribe_to_input_events(self._subscription)
        self._focus_subscription = None

    @property
    def focused(self) -> bool:
        return self._appwindow.is_focused() and self._viewport.focused

    def _on_window_focus(self, event):
        if not event.payload["isFocused"]:
            self._pressed.clear()

    def _on_input(self, input_event):
        event = input_event.event
        kind = event.type
        if kind == carb.input.KeyboardEventType.CHAR:
            return True
        key = event.input.name
        if not self.focused:
            self._pressed.clear()
            return True
        shortcut_mods = (carb.input.KEYBOARD_MODIFIER_FLAG_CONTROL | carb.input.KEYBOARD_MODIFIER_FLAG_ALT
                         | carb.input.KEYBOARD_MODIFIER_FLAG_SUPER)
        if event.modifiers & shortcut_mods:
            self._pressed.clear()
            return True
        if key not in self._keys:
            return True
        if kind == carb.input.KeyboardEventType.KEY_PRESS:
            if key in self._speed_steps:
                self.speed_scale = max(0.0, min(1.0, round(self.speed_scale + self._speed_steps[key] * 0.1, 10)))
                print(self.speed_readout, flush=True)
            else:
                self._pressed.add(key)
        elif kind == carb.input.KeyboardEventType.KEY_RELEASE:
            self._pressed.discard(key)
        return False

    def advance(self) -> torch.Tensor:
        if self.focused:
            # 窗口或菜单抢走 keyup 时，以 InputProvider 当前的物理键状态补齐释放。
            self._pressed = {key for key in self._pressed if self._input.get_keyboard_value(
                self._keyboard, getattr(carb.input.KeyboardInput, key)
            ) > 0}
        else:
            self._pressed.clear()
        if self._pressed & self._stop:
            return torch.zeros(3, dtype=torch.float32, device=self._device)
        forward = bool(self._pressed & self._forward)
        backward = bool(self._pressed & self._back)
        left = bool(self._pressed & self._left)
        right = bool(self._pressed & self._right)
        return torch.tensor((
            self.speed_scale * (forward - backward) * (self.reverse_max if backward else self.v_x_sensitivity),
            0.0,
            self.speed_scale * self.omega_z_sensitivity * (left - right),
        ), dtype=torch.float32, device=self._device)


def _prepare_keyboard_commands(env_cfg: ManagerBasedRLEnvCfg):
    """把随机采样指令关掉,改由键盘独占写入。"""
    cmd_cfg = env_cfg.commands.base_velocity
    cmd_cfg.heading_command = False
    cmd_cfg.rel_heading_envs = 0.0
    cmd_cfg.rel_standing_envs = 0.0
    cmd_cfg.rel_inplace_turn_envs = 0.0
    cmd_cfg.rel_straight_envs = 0.0
    cmd_cfg.resampling_time_range = (1.0e9, 1.0e9)
    cmd_cfg.ranges.lin_vel_x = (0.0, 0.0)
    cmd_cfg.ranges.lin_vel_y = (0.0, 0.0)
    cmd_cfg.ranges.ang_vel_z = (0.0, 0.0)
    if hasattr(cmd_cfg.ranges, "heading"):
        cmd_cfg.ranges.heading = None


def _apply_keyboard_command(env, keyboard: DuckWASDKeyboard):
    """纵向起步与换向均限制加速度；松键和停步仍在本拍发出零速度。"""
    uenv = env.unwrapped
    term = uenv.command_manager.get_term("base_velocity")
    target = keyboard.advance()
    previous_vx = torch.where(uenv.episode_length_buf > 0, term.command[:, 0], 0.0)
    max_change = MAX_DRIVE_ACCELERATION * uenv.step_dt
    applied_vx = previous_vx + (target[0] - previous_vx).clamp(-max_change, max_change)
    term.command[:] = target
    term.command[:, 0] = torch.where(target[0] != 0.0, applied_vx, 0.0)
    keyboard.requested_command = target
    keyboard.policy_input_command = term.policy_command()
    return keyboard.policy_input_command


class PlaybackDisplay:
    """用地面坐标显示运动；越过取景范围后才移动相机。"""

    def __init__(self, env, label):
        self.env = env
        self.label = label
        self.robot = env.scene["robot"]
        self.origin = env.scene.env_origins[0].tolist()
        self.anchor = (0.0, 0.0)
        self.interval = max(1, round(0.12 / env.step_dt))
        self.poses = deque(maxlen=6)
        self.last_log_wall = time.perf_counter()
        self.last_log_step = 0

    def update(self, keyboard, requested, step_done):
        env = self.env
        step = env.common_step_counter
        if step_done:
            causes = [name for name in env.termination_manager.active_terms if env.termination_manager.get_term(name)[0]]
            print(f"[reset] step={step} reason={','.join(causes)}", flush=True)
            self.poses.clear()
        if step % self.interval:
            return
        x, y = (self.robot.data.root_pos_w[0, :2] - env.scene.env_origins[0, :2]).tolist()
        yaw = self.robot.data.heading_w[0].item()
        self.poses.append((step, x, y, yaw))
        old_step, old_x, old_y, old_yaw = self.poses[0]
        dt = (step - old_step) * env.step_dt
        angle = math.atan2(math.sin(yaw - old_yaw), math.cos(yaw - old_yaw))
        middle = old_yaw + angle / 2.0
        vx = ((x - old_x) * math.cos(middle) + (y - old_y) * math.sin(middle)) / dt if dt else 0.0
        wz = angle / dt if dt else 0.0
        cmd_vx, _, cmd_wz = requested[0].tolist()
        status = keyboard.speed_readout if keyboard.focused else "Click the 3D viewport to drive"
        self.label.text = (
            f"{status}\n"
            f"Command {cmd_vx:+.2f} m/s  {cmd_wz:+.2f} rad/s    "
            f"Measured {vx:+.2f} m/s  {wz:+.2f} rad/s\n"
            f"Ground x {x:+.2f} m  y {y:+.2f} m    Heading {math.degrees(yaw):+.0f} deg"
        )
        if (step - self.last_log_step) * env.step_dt >= 1.0:
            now = time.perf_counter()
            rtf = (step - self.last_log_step) * env.step_dt / (now - self.last_log_wall)
            policy_vx, _, policy_wz = keyboard.policy_input_command[0].tolist()
            print(
                f"[cmd] vx={cmd_vx:+.2f} (策略 {policy_vx:+.2f}，实测 {vx:+.2f}) m/s"
                f" | wz={cmd_wz:+.2f} (策略 {policy_wz:+.2f}，实测 {wz:+.2f}) rad/s"
                f" | x={x:+.2f} y={y:+.2f} yaw={math.degrees(yaw):+.1f}° | RTF={rtf:.2f}x",
                flush=True,
            )
            self.last_log_step, self.last_log_wall = step, now

        dx, dy = x - self.anchor[0], y - self.anchor[1]
        distance = math.hypot(dx, dy)
        if distance > 0.42:
            self.anchor = (x - 0.40 * dx / distance, y - 0.40 * dy / distance)
            center = (self.origin[0] + self.anchor[0], self.origin[1] + self.anchor[1], self.origin[2])
            view = env.cfg.viewer
            env.sim.set_camera_view(
                eye=tuple(c + v for c, v in zip(center, view.eye)),
                target=tuple(c + v for c, v in zip(center, view.lookat)),
            )


def _latest_measured_checkpoint(log_root: Path) -> str:
    # RSL-RL 的 torch.save 最后才写入 ZIP 中央目录。跳过正在写入的快照。
    models = [p for p in log_root.glob("*/model_*.pt") if p.stem[6:].isdigit() and p.is_file()]
    for model in sorted(models, key=lambda p: (p.parent.name, int(p.stem[6:])), reverse=True):
        if zipfile.is_zipfile(model):
            return str(model)
    raise FileNotFoundError(f"在 {log_root} 中找不到完整的模型文件，请用 --checkpoint 指定。")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else 1
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    runner_cfg = cast(RslRlOnPolicyRunnerCfg, agent_cfg)
    env_cfg.seed = runner_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    _prepare_keyboard_commands(env_cfg)
    # 键盘演示持续到用户关闭窗口，真实跌倒仍按原条件重置。
    env_cfg.terminations.time_out = None
    env_cfg.commands.base_velocity.debug_vis = False
    # 键盘回放用于与同一台实机对照，每次使用实测 URDF 的标称惯性参数。
    env_cfg.events.add_base_mass = None
    if args_cli.filter_alpha is not None:
        _fa = float(args_cli.filter_alpha)
        env_cfg.actions.joint_pos.filter_alpha_range = (_fa, _fa)
        print(f"[INFO] 动作滤波 alpha 覆盖为 {_fa}")

    log_root_path = PROJECT_ROOT / "logs" / "rsl_rl" / runner_cfg.experiment_name
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    elif (runner_cfg.experiment_name == "duck_v4_measured_locomotion" and runner_cfg.load_run == ".*"
          and runner_cfg.load_checkpoint == "model_.*.pt"):
        resume_path = _latest_measured_checkpoint(log_root_path)
    else:
        resume_path = get_checkpoint_path(str(log_root_path), runner_cfg.load_run, runner_cfg.load_checkpoint)
    env_cfg.log_dir = os.path.dirname(resume_path)

    # 自动对齐该 checkpoint 训练时的步态周期与先验参数，确保新旧策略权重均可直接回放
    _env_yaml = Path(resume_path).parent / "params" / "env.yaml"
    if _env_yaml.is_file():
        try:
            import yaml

            class _SafeTupleLoader(yaml.SafeLoader):
                pass

            _SafeTupleLoader.add_constructor(
                "tag:yaml.org,2002:python/tuple", lambda l, n: tuple(l.construct_sequence(n))
            )
            for _tag in ("python/name", "python/object/apply"):
                _SafeTupleLoader.add_multi_constructor(f"tag:yaml.org,2002:{_tag}:", lambda l, s, n: None)
            _saved = yaml.load(_env_yaml.read_text(), Loader=_SafeTupleLoader)
            _sim_dt_saved = float(_saved.get("sim", {}).get("dt", env_cfg.sim.dt))
            _decim_saved = int(_saved.get("decimation", env_cfg.decimation))
            _saved_step_dt = round(_sim_dt_saved * _decim_saved, 6)
            env_cfg._saved_step_dt = _saved_step_dt  # type: ignore[attr-defined]
            _gp = _saved.get("observations", {}).get("policy", {}).get("gait_phase", {}).get("params", {})
            for group in (env_cfg.observations.policy, env_cfg.observations.critic):
                if "period" in _gp:
                    group.gait_phase.params["period"] = float(_gp["period"])
                # 旧快照的默认运动阈值写在函数签名里，未序列化到 env.yaml。
                group.gait_phase.params["cmd_threshold"] = float(_gp.get("cmd_threshold", 0.05))
                group.gait_phase.params["ang_threshold"] = float(_gp.get("ang_threshold", 0.15))
            saved_commands = _saved.get("commands", {}).get("base_velocity", {})
            for key in ("straight_heading_gain", "straight_yaw_limit", "straight_path_gain", "straight_path_angle_limit"):
                if key in saved_commands:
                    setattr(env_cfg.commands.base_velocity, key, float(saved_commands[key]))
            _ap = _saved.get("actions", {}).get("joint_pos", {})
            for _k in ("period", "stance_ratio", "boost", "window", "stop_blend_s", "scale"):
                if _k in _ap and _ap[_k] is not None and hasattr(env_cfg.actions.joint_pos, _k):
                    setattr(env_cfg.actions.joint_pos, _k, float(_ap[_k]))
            print(
                f"[INFO] 已自动对齐快照参数: step_dt={_saved_step_dt*1e3:.1f}ms ({1.0/_saved_step_dt:.0f}Hz), "
                f"period={env_cfg.observations.policy.gait_phase.params['period']}s, "
                f"boost={getattr(env_cfg.actions.joint_pos, 'boost', 0.0)}"
            )
        except Exception as _exc:  # noqa: BLE001
            print(f"[WARN] 读取 env.yaml 跳过: {_exc}")

    # ---- 实时回放性能优化 & 近景跟随相机 ----
    # 0) 默认使用 200Hz (dt=5ms) PhysX 隐式 PD 回放，同时严格对齐该快照训练时的策略步长 step_dt (5ms=200Hz 或 20ms=50Hz):
    #    50Hz 策略使用 decimation=4，每个控制周期执行四次物理步。
    _target_step_dt = getattr(env_cfg, "_saved_step_dt", round(env_cfg.sim.dt * env_cfg.decimation, 6))
    if not args_cli.physics_1khz:
        from isaaclab.actuators import ImplicitActuatorCfg

        env_cfg.sim.dt = 0.005
        env_cfg.decimation = max(1, round(_target_step_dt / 0.005))
        env_cfg.scene.contact_forces.history_length = max(3, env_cfg.decimation)
        for _k, _a in list(env_cfg.scene.robot.actuators.items()):
            env_cfg.scene.robot.actuators[_k] = ImplicitActuatorCfg(
                joint_names_expr=_a.joint_names_expr,
                armature=_a.armature,
                effort_limit_sim=_a.effort_limit,
                velocity_limit_sim=_a.velocity_limit_sim,
                stiffness=_a.stiffness,
                damping=_a.damping,
                friction=_a.friction,
                dynamic_friction=_a.dynamic_friction,
                viscous_friction=_a.viscous_friction,
            )
    else:
        env_cfg.sim.dt = 0.001
        env_cfg.decimation = max(1, round(_target_step_dt / 0.001))
        for _act in env_cfg.scene.robot.actuators.values():
            if hasattr(_act, "lag_substeps"):
                _act.lag_substeps = 1
                _act.lag_dt = 0.001
                _act.sim_dt = 0.001
    # 1) 关闭回放完全不使用的 30+ 项奖励计算（仅保留轻量 alive 占位），大幅降低单核 Python 开销
    for _attr in list(vars(env_cfg.rewards).keys()):
        if not _attr.startswith("_") and _attr != "alive":
            setattr(env_cfg.rewards, attr := _attr, None)
    # 2) 关闭厚重的调试属性树侧边栏，保留纯净 3D 视口
    env_cfg.ui_window_class_type = None
    # 3) 按目标 FPS 设置渲染间隔
    target_fps = max(10, int(args_cli.fps))
    env_cfg.sim.render_interval = max(1, round(1.0 / (env_cfg.sim.dt * target_fps)))
    # 从机器人后方观察；近距离移动时固定地面参照，走出中心区域才移动取景。
    env_cfg.viewer.origin_type = "env"
    env_cfg.viewer.eye = (-1.32, -0.48, 0.86)
    env_cfg.viewer.lookat = (0.15, 0.0, 0.14)

    # 默认转换会在系统 /tmp 永久留下约 300 MB 的网格。回放使用独立临时目录，关闭后回收。
    play_assets = None
    if env_cfg.scene.robot.spawn.usd_dir is None:
        cache_dir = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "duck_locomotion"
        cache_dir.mkdir(parents=True, exist_ok=True)
        play_assets = tempfile.TemporaryDirectory(prefix="play-", dir=cache_dir)
        env_cfg.scene.robot.spawn.usd_dir = play_assets.name
    # 本循环负责实时节拍；Kit 的渲染限帧会阻塞后续控制步。
    carb.settings.get_settings().set_bool("/app/runLoops/main/rateLimitEnabled", False)
    task_env = cast(ManagerBasedRLEnv, gym.make(args_cli.task, cfg=env_cfg))
    mass = task_env.unwrapped.scene["robot"].root_physx_view.get_masses()[0].sum().item()
    print(f"[INFO] 回放机器人质量 {mass:.6f} kg（PhysX）")
    env = RslRlVecEnvWrapper(task_env, clip_actions=runner_cfg.clip_actions)

    print(f"[INFO] 加载策略权重: {resume_path}")
    runner_kwargs = class_to_dict(runner_cfg)
    if runner_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, runner_kwargs, log_dir=None, device=runner_cfg.device)
    else:
        runner = DistillationRunner(env, runner_kwargs, log_dir=None, device=runner_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # ---- 实时关节角度曲线（系统 python + TkAgg 独立窗口）----
    plot_file = None
    plot_proc = None
    plot_robot = None
    plot_action_term = None
    plot_joint_ids = None
    plot_sim_t = 0.0
    enable_plot = bool(args_cli.plot) and not bool(args_cli.no_plot) and not getattr(args_cli, "headless", False)
    plot_buf: list[str] = []
    if enable_plot:
        try:
            from duck_rl.duck_cfg import DUCK_JOINTS

            plot_robot = env.unwrapped.scene["robot"]
            plot_action_term = env.unwrapped.action_manager.get_term("joint_pos")
            plot_joint_ids, plot_names = plot_robot.find_joints(DUCK_JOINTS, preserve_order=True)
            plot_path = Path(tempfile.gettempdir()) / f"duck_play_joints_{os.getpid()}.csv"
            plot_file = open(plot_path, "w", buffering=65536)
            plot_file.write(
                "t," + ",".join(f"q_{n}" for n in plot_names) + ","
                + ",".join(f"tgt_{n}" for n in plot_names) + ","
                + ",".join(f"raw_{n}" for n in plot_names) + "\n"
            )
            plot_file.flush()
            viewer_script = Path(__file__).with_name("play_joint_plot.py")
            plot_proc = subprocess.Popen(["/usr/bin/python3", str(viewer_script), "--file", str(plot_path)])
            print(f"[INFO] 关节角度曲线窗口: {viewer_script} (file={plot_path})")
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] 关节角度曲线窗口启动失败: {exc}")
            plot_file = None
            plot_proc = None

    from omni.kit.viewport.utility import get_active_viewport_window
    import omni.ui as ui

    viewport = get_active_viewport_window()
    if viewport is None:
        raise RuntimeError("键盘回放需要打开 Isaac Sim 3D 视口。")
    settings_window = ui.Workspace.get_window("Simulation Settings")
    if settings_window is not None:
        settings_window.visible = False

    keyboard = DuckWASDKeyboard(
        Se2KeyboardCfg(
            v_x_sensitivity=args_cli.vx_max,
            v_y_sensitivity=0.0,
            omega_z_sensitivity=args_cli.wz_max,
            sim_device=env.unwrapped.device,
        ),
        viewport=viewport,
        allow_backward=args_cli.allow_backward,
        reverse_max=args_cli.reverse_max,
        speed_scale=args_cli.speed_scale,
    )
    print(keyboard)
    with viewport.get_frame("duck_speed"):
        speed_label = ui.Label(
            "", alignment=ui.Alignment.LEFT_BOTTOM, opaque_for_mouse_events=False,
            style={"margin": 10, "font_size": 16},
        )
    if viewport.app_window.is_focused():
        viewport.focus()
    display = PlaybackDisplay(env.unwrapped, speed_label)

    dt = env.unwrapped.step_dt
    obs = env.get_observations()
    uenv = env.unwrapped
    phase_cfg = env_cfg.observations.policy.gait_phase.params
    gait_period = float(phase_cfg["period"])
    gait_clock = InteractiveGaitClock(gait_period, dt, uenv.num_envs, uenv.device)
    uenv.action_manager.get_term("joint_pos").interactive_gait_clock = gait_clock
    cmd_threshold = float(phase_cfg.get("cmd_threshold", 0.05))
    ang_threshold = float(phase_cfg.get("ang_threshold", 0.15))
    deadline = time.perf_counter()
    try:
        while simulation_app.is_running():
            with torch.inference_mode():
                # 直接原地更新本拍按键对应的指令与步态相位观测，省去整套 get_observations() 重复计算
                obs["policy"][:, :3] = _apply_keyboard_command(env, keyboard)
                cmd_now = uenv.command_manager.get_command("base_velocity")
                moving = (torch.norm(cmd_now[:, :2], dim=1) > cmd_threshold) | (torch.abs(cmd_now[:, 2]) > ang_threshold)
                obs["policy"][:, 39:41] = gait_clock.advance(moving, uenv.episode_length_buf == 0)

                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                if version.parse(installed_version) >= version.parse("4.0.0"):
                    policy.reset(dones)
                display.update(keyboard, keyboard.requested_command.unsqueeze(0), bool(dones[0]))

            if plot_file is not None:
                plot_sim_t += dt
                # 降频到 50 Hz 采样并每 10 帧批量落盘，避免每 5ms 阻塞同步 GPU
                if int(uenv.common_step_counter) % 4 == 0:
                    try:
                        q_raw = plot_action_term._offset + plot_action_term._scale * plot_action_term.raw_actions
                        samples = torch.cat(
                            (plot_robot.data.joint_pos[0, plot_joint_ids], plot_action_term.processed_actions[0], q_raw[0])
                        )
                        samples = samples.masked_fill(dones[0].bool(), float("nan"))
                        plot_buf.append(f"{plot_sim_t:.5f}," + ",".join(f"{v:.5f}" for v in samples.tolist()) + "\n")
                        if len(plot_buf) >= 5:
                            plot_file.writelines(plot_buf)
                            plot_file.flush()
                            plot_buf.clear()
                    except Exception as exc:  # noqa: BLE001
                        print(f"[WARN] 关节角度记录中断：{exc}", flush=True)
                        plot_file.close()
                        plot_file = None

            if args_cli.real_time:
                # 渲染帧比普通控制帧慢，按累计仿真时间节拍等待。
                deadline += dt
                now = time.perf_counter()
                if deadline > now:
                    time.sleep(deadline - now)
                elif now - deadline > 0.25:
                    deadline = now
    finally:
        keyboard.close()
        if plot_file is not None:
            plot_file.close()
        if plot_proc is not None:
            plot_proc.terminate()

    env.close()
    if play_assets is not None:
        play_assets.cleanup()


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    cast(Any, main)()
    simulation_app.close()
