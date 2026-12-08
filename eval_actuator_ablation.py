"""固定前进与偏航指令评估。热身后统计全程存活环境的跟踪、鞋底净空与关节平滑度。

用法（--suite 在同一个仿真中给六组环境发送独立指令）：
    cd /home/ubuntu/AI/duck_locomotion
    /home/ubuntu/isaacsim_venv/bin/python eval_actuator_ablation.py --headless \
        --checkpoint logs/rsl_rl/duck_v4_measured_locomotion/<run>/model_400.pt \
        --suite --num-envs 8 --out /tmp/duck_diag/commands.json --plot /tmp/duck_diag/joints.png

--physics:
    implicit200  PhysX 隐式 PD,dt=5 ms,decimation=1(旧基线 13-19-56 的设置)
    implicit1k   PhysX 隐式 PD,dt=1 ms,decimation=5
    nolag1k      显式 PD,dt=1 ms,无力矩滞后
    lag1k        当前训练环境的显式 PD 与力矩环模型（保留历史参数名，默认 500 Hz 物理 / 50 Hz 策略）
--filter-alpha / --delay 默认从 checkpoint 所在 run 的 params/env.yaml 读取,保证和训练一致。
sole_cycle_peak_m 按每只脚完整相位周期统计鞋底最低角相对地面的实测峰值（m）。
joint_acc_rms_rad_s2 采用实测关节位置在策略步长上的二阶差分。
joint_above_10hz_rms_deg 报告每个关节 10 Hz 以上的角度 RMS，截去滤波首尾各一个步态周期。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", help="待评估的 RSL-RL 权重文件")
parser.add_argument("--physics", choices=["implicit200", "implicit1k", "nolag1k", "lag1k"], default="lag1k")
parser.add_argument("--lag-hz", type=float, default=None, help="覆盖 lag1k 的 torque_lag_hz")
parser.add_argument("--num-envs", type=int, default=128, help="每种指令的并行环境数")
parser.add_argument("--suite", action="store_true", help="同时评估 W、左右转、两种组合转弯和站立")
parser.add_argument("--plot", type=Path, help="保存首个工况下十个实测关节及鞋底净空的曲线")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--vx", type=float, default=0.25)
parser.add_argument("--wz", type=float, default=0.0)
parser.add_argument("--duration", type=float, default=12.0)
parser.add_argument("--warmup", type=float, default=3.0)
parser.add_argument("--filter-alpha", type=float, default=None)
parser.add_argument("--delay", type=int, nargs=2, default=None)
parser.add_argument("--disable-height-termination", action="store_true", help="关闭基座高度终止，以复现旧消融。")
parser.add_argument("--out", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if not args.checkpoint:
    parser.error("需要 --checkpoint")
if args.num_envs <= 0 or not 0 <= args.warmup < args.duration:
    parser.error("需要 --num-envs > 0 且 0 <= --warmup < --duration")
args.headless = True
sys.argv = [sys.argv[0]]  # 不把本脚本参数传给 Kit,否则 Kit 会静默退出
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
import importlib.metadata as metadata  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.utils.dict import class_to_dict  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402

import duck_rl  # noqa: F401, E402
from duck_rl.agents.rsl_rl_ppo_cfg import DuckRLFlatPPORunnerCfg  # noqa: E402
from duck_rl.duck_cfg import DUCK_JOINTS  # noqa: E402
from duck_rl.mdp import _horizontal_velocity, _sole_lowest_z  # noqa: E402
from duck_rl.velocity_env_cfg import DuckRLFlatEnvCfg_PLAY  # noqa: E402


def _train_action_params(ckpt: str):
    p = Path(ckpt).parent / "params" / "env.yaml"
    if not p.is_file():
        return None, None
    txt = p.read_text()
    # env.yaml 带 python/tuple 标签,用不安全 loader 之外的方式简单解析
    class RunConfigLoader(yaml.SafeLoader):
        pass

    loader = RunConfigLoader
    loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: tuple(l.construct_sequence(n)))
    for tag in ("python/name", "python/object/apply"):
        loader.add_multi_constructor(f"tag:yaml.org,2002:{tag}:", lambda l, s, n: None)
    d = yaml.load(txt, Loader=loader)
    a = d["actions"]["joint_pos"]
    return tuple(a.get("filter_alpha_range", (1.0, 1.0))), tuple(a.get("delay_steps_range", (0, 0)))


def _cycle_peaks(height: torch.Tensor, dt: float, warm_steps: int, period: float, phase_offset: float) -> dict:
    """height[t, env] 是 (warm_steps + t + 1) * dt 时的鞋底高度。"""
    first = math.ceil(warm_steps * dt / period + phase_offset - 1e-9)
    end = math.floor((warm_steps + len(height)) * dt / period + phase_offset + 1e-9)
    peaks = []
    for cycle in range(first, end):
        start_step = math.floor((cycle - phase_offset) * period / dt + 1e-9)
        end_step = math.floor((cycle + 1 - phase_offset) * period / dt + 1e-9)
        window = height[start_step - warm_steps : end_step - warm_steps]
        peaks.append(window.amax(dim=0))
    if not peaks:
        return {"n_env_cycles": 0, "mean": None, "p05": None, "per_cycle_mean": []}
    peaks = torch.stack(peaks)
    return {
        "n_env_cycles": peaks.numel(),
        "mean": peaks.mean().item(),
        "p05": torch.quantile(peaks, 0.05).item(),
        "per_cycle_mean": peaks.mean(dim=1).tolist(),
    }


cfg = DuckRLFlatEnvCfg_PLAY()
cfg.seed = args.seed
if args.device:
    cfg.sim.device = args.device
commands = {"command": (args.vx, args.wz)}
if args.suite:
    turn = abs(args.wz) or 0.55
    commands = {"W": (args.vx, 0.0), "Q/A": (0.0, turn), "E/D": (0.0, -turn),
                "W+Q/A": (args.vx, turn), "W+E/D": (args.vx, -turn), "Stop": (0.0, 0.0)}
cfg.scene.num_envs = args.num_envs * len(commands)
cfg.episode_length_s = args.duration + 5.0
cfg.commands.base_velocity.ranges.lin_vel_x = (args.vx, args.vx)
cfg.commands.base_velocity.ranges.ang_vel_z = (args.wz, args.wz)
cfg.commands.base_velocity.resampling_time_range = (1e9, 1e9)
cfg.commands.base_velocity.debug_vis = False
if args.disable_height_termination:
    cfg.terminations.base_height_low = None

fa, dl = _train_action_params(args.checkpoint)
if args.filter_alpha is not None:
    fa = (args.filter_alpha, args.filter_alpha)
if args.delay is not None:
    dl = tuple(args.delay)
if fa is not None:
    cfg.actions.joint_pos.filter_alpha_range = fa
if dl is not None:
    cfg.actions.joint_pos.delay_steps_range = dl
    if max(dl) > 0:
        for _a in cfg.scene.robot.actuators.values():
            if hasattr(_a, "cmd_delay_s_range"):
                _a.cmd_delay_s_range = (0.0, 0.0)
        for _term in (
            cfg.observations.policy.base_ang_vel,
            cfg.observations.policy.projected_gravity,
            cfg.observations.policy.joint_pos,
            cfg.observations.policy.joint_vel,
        ):
            if "delay_s_range" in _term.params:
                _term.params["delay_s_range"] = (0.0, 0.0)
                _term.params["jitter_s"] = 0.0

acts = cfg.scene.robot.actuators
if args.physics.startswith("implicit"):
    for k, a in list(acts.items()):
        acts[k] = ImplicitActuatorCfg(
            joint_names_expr=a.joint_names_expr,
            armature=a.armature,
            effort_limit_sim=a.effort_limit,
            velocity_limit_sim=a.velocity_limit_sim,
            stiffness=a.stiffness,
            damping=a.damping,
        )
    if args.physics == "implicit200":
        cfg.sim.dt = 0.005
        cfg.decimation = 1
        cfg.sim.render_interval = 4
elif args.physics == "nolag1k":
    for a in acts.values():
        a.torque_lag_hz = 1.0e6  # alpha -> 1
elif args.lag_hz is not None:
    for a in acts.values():
        a.torque_lag_hz = args.lag_hz

env = gym.make("Isaac-Velocity-Flat-DuckRL-Play-v0", cfg=cfg)
agent_cfg = handle_deprecated_rsl_rl_cfg(DuckRLFlatPPORunnerCfg(), metadata.version("rsl-rl-lib"))
venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
uenv = env.unwrapped
runner = OnPolicyRunner(venv, class_to_dict(agent_cfg), log_dir=None, device=uenv.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=uenv.device)

robot = uenv.scene["robot"]
foot_ids, _ = robot.find_bodies(["left_foot", "right_foot"], preserve_order=True)
joint_ids, joint_names = robot.find_joints(DUCK_JOINTS, preserve_order=True)
dt = uenv.step_dt
n_steps = int(args.duration / dt)
n_warm = int(args.warmup / dt)
if n_steps - n_warm < 3:
    parser.error(f"热身后至少需要 3 个采样点，策略步长为 {dt} s")
actual_cmd = uenv.command_manager.get_command("base_velocity")
expected_cmd = actual_cmd.new_tensor([[vx, 0.0, wz] for vx, wz in commands.values()])
expected_cmd = expected_cmd.repeat_interleave(args.num_envs, dim=0)
actual_cmd.copy_(expected_cmd)
obs = venv.get_observations()
torch.testing.assert_close(obs["policy"][:, :3], expected_cmd)

Z, TILT, VXY, WZ, TAU, ACT, RW = [], [], [], [], [], [], []
sole_heights, joint_positions = [], []
alive = torch.ones(uenv.num_envs, dtype=torch.bool, device=uenv.device)
with torch.inference_mode():
    for k in range(n_steps):
        act = policy(obs)
        obs, _, dones, _ = venv.step(act)
        alive &= ~dones.bool()
        if args.suite and dones.any():
            actual_cmd.copy_(expected_cmd)
            obs = venv.get_observations()
        if k >= n_warm:
            g = robot.data.projected_gravity_b
            Z.append(robot.data.root_pos_w[:, 2].clone())
            TILT.append(torch.rad2deg(torch.acos(torch.clamp(-g[:, 2], -1, 1))))
            VXY.append(_horizontal_velocity(robot))
            WZ.append(robot.data.root_ang_vel_w[:, 2].clone())
            sole_heights.append(_sole_lowest_z(robot, foot_ids) - uenv.scene.env_origins[:, 2:3])
            joint_positions.append(robot.data.joint_pos[:, joint_ids])
            TAU.append(robot.data.applied_torque.clone())
            ACT.append(act.clone())
            RW.append(uenv.reward_manager._step_reward.clone())


def summarize(group, vx_cmd, wz_cmd, plot):
    mask = alive[group]
    result = {"vx_cmd": vx_cmd, "wz_cmd": wz_cmd, "num_envs": args.num_envs,
              "num_survivors": int(mask.sum()), "survive": float(mask.float().mean())}
    if not mask.any():
        result["status"] = "no_survivors"
        return result
    z, tilt, vxy, wz, tau, act, rewards, heights, q = (values[:, group][:, mask] for values in recorded)
    vx, vy = vxy.unbind(dim=-1)
    joint_acc = torch.diff(q, n=2, dim=0) / dt**2
    joint_rms = joint_acc.square().mean(dim=(0, 1)).sqrt()
    phase = cfg.observations.policy.gait_phase.params
    rw = rewards.mean(dim=(0, 1))
    result.update({
        "z_mean": z.mean().item(),
        "z_p05": torch.quantile(z, 0.05).item(),
        "tilt_mean_deg": tilt.mean().item(),
        "vx_mean": vx.mean().item(),
        "vx_rmse": (vx - vx_cmd).square().mean().sqrt().item(),
        "vy_mean": vy.mean().item(),
        "vy_rms": vy.square().mean().sqrt().item(),
        "wz_mean": wz.mean().item(),
        "wz_rms": wz.square().mean().sqrt().item(),
        "wz_rmse": (wz - wz_cmd).square().mean().sqrt().item(),
        "tau_rms": tau.square().mean().sqrt().item(),
        "tau_rate_rms": (tau.diff(dim=0) / dt).square().mean().sqrt().item(),
        "act_rate_rms": (act.diff(dim=0) / dt).square().mean().sqrt().item(),
        "joint_acc_rms_rad_s2": dict(zip(joint_names, joint_rms.tolist())),
        "sole_cycle_peak_m": {
            "left": _cycle_peaks(heights[..., 0], dt, n_warm, phase["period"], 0.0),
            "right": _cycle_peaks(heights[..., 1], dt, n_warm, phase["period"], phase["offset"]),
        },
        "reward_per_s": dict(zip(uenv.reward_manager.active_terms, rw.tolist())),
        "reward_total_per_s": rw.sum().item(),
    })
    # A 4th-order zero-phase high-pass measures residual angular motion above 10 Hz.
    # Trim one gait cycle at both ends to exclude the filter's edge transients.
    from scipy.signal import butter, sosfiltfilt
    trim = math.ceil(phase["period"] / dt)
    if len(q) > 2 * trim:
        sos = butter(4, 10.0, fs=1.0 / dt, btype="highpass", output="sos")
        filtered = sosfiltfilt(sos, q.cpu().numpy(), axis=0)[trim:-trim].copy()
        hf = torch.rad2deg(torch.from_numpy(filtered))
        result["joint_above_10hz_rms_deg"] = dict(zip(joint_names, hf.square().mean(dim=(0, 1)).sqrt().tolist()))
        result["all_joints_above_10hz_rms_deg"] = hf.square().mean().sqrt().item()
    if plot:
        plot_joints(q[:, 0], heights[:, 0], vx_cmd, wz_cmd, plot)
    return result


def plot_joints(q, heights, vx_cmd, wz_cmd, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Plot three complete gait periods, using unfiltered simulated joint positions.
    count = min(len(q), round(3 * cfg.actions.joint_pos.period / dt))
    angles = torch.rad2deg(q[:count]).cpu().numpy()
    soles = heights[:count].cpu().numpy() * 100
    time = [(n_warm + i + 1) * dt for i in range(count)]
    fig, axes = plt.subplots(6, 2, figsize=(10, 10), sharex=True, sharey="row", layout="constrained")
    for side, label in enumerate(("Left", "Right")):
        axes[0, side].set_title(label)
        for joint, name in enumerate(("Hip yaw", "Hip roll", "Hip pitch", "Knee", "Ankle")):
            axes[joint, side].plot(time, angles[:, side * 5 + joint], color="#156775")
            axes[joint, 0].set_ylabel(f"{name} (°)")
        axes[5, side].plot(time, soles[:, side], color="#246845")
        axes[5, side].set_xlabel("Time (s)")
    axes[5, 0].set_ylabel("Sole height (cm)")
    for ax in axes.flat:
        ax.grid(alpha=0.22)
    fig.suptitle(f"Measured joint motion   |   vx = {vx_cmd:g} m/s, yaw rate = {wz_cmd:g} rad/s")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155)
    plt.close(fig)


recorded = [torch.stack(values) for values in (Z, TILT, VXY, WZ, TAU, ACT, RW, sole_heights, joint_positions)]
res = {
    "checkpoint": args.checkpoint, "physics": args.physics, "lag_hz": args.lag_hz,
    "filter_alpha": cfg.actions.joint_pos.filter_alpha_range,
    "delay": cfg.actions.joint_pos.delay_steps_range, "stop_blend_s": cfg.actions.joint_pos.stop_blend_s,
    "seed": args.seed,
    "duration_s": n_steps * dt, "warmup_s": n_warm * dt, "sample_dt_s": dt,
    "height_termination_enabled": cfg.terminations.base_height_low is not None,
}
for i, (name, (vx_cmd, wz_cmd)) in enumerate(commands.items()):
    group = slice(i * args.num_envs, (i + 1) * args.num_envs)
    metrics = summarize(group, vx_cmd, wz_cmd, args.plot if i == 0 else None)
    if args.suite:
        res.setdefault("commands", {})[name] = metrics
    else:
        res.update(metrics)

print("RESULT " + json.dumps(res, allow_nan=False))
if args.out:
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
env.close()
app.close()
