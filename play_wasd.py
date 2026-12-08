"""交互式回放实测版大海鸭策略，W 前进，Q/A 左转，E/D 右转。

用法(必须在有图形界面的终端里跑,不能加 --headless):
    cd /home/ubuntu/AI/duck_locomotion

    /home/ubuntu/isaacsim_venv/bin/python play_wasd.py

默认从本项目的训练日志加载最新的完整权重，可通过 --checkpoint 选择对照模型。

按键说明(先用鼠标左键点一下 Isaac Sim 3D 视口,否则收不到键盘事件):
  W / ↑          前进          (--vx_max,默认 0.28 m/s)
  Q / A / ←      左转          (--wz_max,默认 +0.55 rad/s)
  E / D / →      右转          (--wz_max,默认 -0.55 rad/s)
  W + Q / W + E  边走边转
  S / L / ↓      速度指令归零
"""

from __future__ import annotations

import argparse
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
parser.add_argument("--allow_backward", action="store_true", default=False, help="Allow negative vx on S.")
parser.add_argument("--vx_max", type=float, default=0.28, help="Forward speed sent by W (m/s).")
parser.add_argument("--wz_max", type=float, default=0.55, help="Yaw rate sent by Q/E (rad/s).")
parser.add_argument("--plot", action="store_true", default=False, help="开启独立关节角度实时曲线窗口（默认关闭以保证 1:1 实时帧率）。")
parser.add_argument("--no-plot", action="store_true", default=False, help="兼容旧参数：关闭关节角度实时曲线窗口。")
parser.add_argument("--fps", type=int, default=24, help="3D 视口目标渲染帧率 (默认 24 FPS，兼顾流畅画面与实时速度)。")
parser.add_argument("--physics-1khz", action="store_true", default=False, help="使用 1kHz 显式力矩环慢速物理步（默认使用 200Hz 隐式 PD 以大幅提升实时回放速度）。")
parser.add_argument("--filter-alpha", type=float, default=None, help="覆盖动作滤波 alpha (0.1≈4Hz, 0.2≈8Hz)；默认用 env cfg。")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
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
import carb.input  # noqa: E402
from packaging import version  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab.devices.keyboard import Se2Keyboard, Se2KeyboardCfg  # noqa: E402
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
from duck_rl.mdp import _horizontal_velocity  # noqa: E402

installed_version = metadata.version("rsl-rl-lib")


class DuckWASDKeyboard(Se2Keyboard):
    """按住前进与转向键可组合行走，同方向的多个别名共享同一档速度。"""

    _forward = {"W", "UP", "NUMPAD_8"}
    _back = {"S", "DOWN", "NUMPAD_2"}
    _left = {"Q", "A", "LEFT", "NUMPAD_4", "NUMPAD_7"}
    _right = {"E", "D", "RIGHT", "NUMPAD_6", "NUMPAD_9"}

    def __init__(self, cfg: Se2KeyboardCfg, allow_backward: bool = False):
        self._stop = {"L"} if allow_backward else {"L"} | self._back
        super().__init__(cfg)

    def __str__(self) -> str:
        msg = "=== 实测版大海鸭键盘遥控 ===\n"
        msg += f"  W / ↑        : 前进 ({self.v_x_sensitivity:.2f} m/s)\n"
        msg += f"  Q / A / ←    : 左转 (+{self.omega_z_sensitivity:.2f} rad/s)\n"
        msg += f"  E / D / →    : 右转 (-{self.omega_z_sensitivity:.2f} rad/s)\n"
        msg += "  S / ↓        : 后退，L 停止\n" if "S" not in self._stop else "  S / L / ↓    : 速度指令归零\n"
        msg += "  提示:先用鼠标左键点击一次 Isaac Sim 3D 视口以激活按键响应。"
        return msg

    def _create_key_bindings(self):
        self._pressed: set[str] = set()

    def reset(self):
        self._pressed.clear()
        super().reset()

    def _on_keyboard_event(self, event, *args, **kwargs):
        key = event.input.name if hasattr(event.input, "name") else event.input
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if key in self._stop:
                self._pressed.intersection_update(self._stop)
                self._pressed.add(key)
            elif self._pressed.isdisjoint(self._stop):
                self._pressed.add(key)
            if key in self._additional_callbacks:
                self._additional_callbacks[key]()
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self._pressed.discard(key)
        return True

    def advance(self) -> torch.Tensor:
        forward = bool(self._pressed & self._forward)
        backward = bool(self._pressed & self._back) and self._pressed.isdisjoint(self._stop)
        left = bool(self._pressed & self._left)
        right = bool(self._pressed & self._right)
        self._base_command[:] = (
            self.v_x_sensitivity * (forward - backward),
            0.0,
            self.omega_z_sensitivity * (left - right),
        )
        return super().advance()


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


_last_log_wall = None
_last_log_step = 0


def _apply_keyboard_command(env, keyboard: DuckWASDKeyboard):
    """在计算本拍观测前写入机体坐标系速度指令，并每秒打印一次实时速度与实时倍率(RTF)。"""
    global _last_log_wall, _last_log_step
    command = keyboard.advance()
    uenv = env.unwrapped
    uenv.command_manager.get_command("base_velocity")[:] = command
    step_cnt = int(uenv.common_step_counter)
    steps_per_sec = max(1, round(1.0 / uenv.step_dt))
    if step_cnt % steps_per_sec == 0:
        now = time.perf_counter()
        rtf_str = ""
        if _last_log_wall is not None and now > _last_log_wall:
            sim_elapsed = (step_cnt - _last_log_step) * uenv.step_dt
            rtf = sim_elapsed / (now - _last_log_wall)
            rtf_str = f" | RTF={rtf:.2f}x"
        _last_log_wall = now
        _last_log_step = step_cnt
        c = command.tolist()
        robot = uenv.scene["robot"]
        vx_meas, vy_meas = _horizontal_velocity(robot)[0].tolist()
        wz_meas = robot.data.root_ang_vel_w[0, 2].item()
        print(
            f"[cmd] vx={c[0]:+.2f} (实测 {vx_meas:+.2f}) m/s | vy=0 (实测 {vy_meas:+.2f}) m/s | "
            f"wz={c[2]:+.2f} (实测 {wz_meas:+.2f}) rad/s{rtf_str}",
            flush=True,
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
            if "period" in _gp:
                env_cfg.observations.policy.gait_phase.params["period"] = float(_gp["period"])
                env_cfg.observations.critic.gait_phase.params["period"] = float(_gp["period"])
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
    #    50Hz 策略下 decimation=4，每秒仅需 50 次 Python 步进，即使在省电 CPU 下也能跑满 RTF=1.00x 实时速度！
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
    # 4) 默认将相机拉近至机身 0.9m 处自动跟随，消除 13m 远景造成的视觉慢放错觉
    env_cfg.viewer.origin_type = "asset_root"
    env_cfg.viewer.asset_name = "robot"
    env_cfg.viewer.eye = (0.75, -0.75, 0.42)
    env_cfg.viewer.lookat = (0.0, 0.0, -0.02)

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

    keyboard = DuckWASDKeyboard(
        Se2KeyboardCfg(
            v_x_sensitivity=args_cli.vx_max,
            v_y_sensitivity=0.0,
            omega_z_sensitivity=args_cli.wz_max,
            sim_device=env.unwrapped.device,
        ),
        allow_backward=args_cli.allow_backward,
    )
    print(keyboard)

    dt = env.unwrapped.step_dt
    obs = env.get_observations()
    uenv = env.unwrapped
    gait_period = float(env_cfg.observations.policy.gait_phase.params.get("period", 0.80))
    try:
        while simulation_app.is_running():
            start_time = time.perf_counter()
            with torch.inference_mode():
                _apply_keyboard_command(env, keyboard)
                # 直接原地更新本拍按键对应的指令与步态相位观测，省去整套 get_observations() 重复计算
                cmd_now = uenv.command_manager.get_command("base_velocity")
                obs["policy"][:, :3] = cmd_now
                moving = (torch.norm(cmd_now[:, :2], dim=1) > 0.05) | (torch.abs(cmd_now[:, 2]) > 0.15)
                ph = (uenv.episode_length_buf.float() * dt) % gait_period / gait_period
                two_pi_ph = 2.0 * 3.141592653589793 * ph
                obs["policy"][:, 39] = torch.sin(two_pi_ph) * moving.float()
                obs["policy"][:, 40] = torch.cos(two_pi_ph) * moving.float()

                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
                if version.parse(installed_version) >= version.parse("4.0.0"):
                    policy.reset(dones)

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

            sleep_time = dt - (time.perf_counter() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        if plot_file is not None:
            plot_file.close()
        if plot_proc is not None:
            plot_proc.terminate()

    env.close()


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    cast(Any, main)()
    simulation_app.close()
