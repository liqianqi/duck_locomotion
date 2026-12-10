# 大海鸭双足强化学习

训练和回放前，先在终端执行：

```bash
cd /home/ubuntu/AI/duck_locomotion
source /home/ubuntu/isaacsim_venv/bin/activate
```

## 训练

从零训练 2600 轮（前 700 轮自动课程爬坡，第 700~2600 轮全权重精炼）：

```bash
python -u train.py --task Isaac-Velocity-Flat-Duck-Train-v0 \
  --num_envs 4096 --max_iterations 2600 --seed 42 \
  --run_name from_scratch_curriculum --headless
```

当前实机使用的 `model_2244.pt` 分两段续训得到。第一段从 `model_1046.pt` 训练 900 轮，保存为 `model_1945.pt`。

```bash
python -u train.py --task Isaac-Velocity-Flat-Duck-Train-v0 \
  --num_envs 4096 --device cuda:0 --seed 42 --headless --resume \
  --load_run 2026-12-08_15-54-27_soft_landing_from_747 --checkpoint model_1046.pt \
  --max_iterations 900 --run_name drive_control_from_1046
```

第二段从 `model_1945.pt` 继续 300 轮，保存为 `model_2244.pt`。

```bash
python -u train.py --task Isaac-Velocity-Flat-Duck-Train-v0 \
  --num_envs 4096 --device cuda:0 --seed 42 --headless --resume \
  --load_run 2026-12-08_16-14-59_drive_control_from_1046 --checkpoint model_1945.pt \
  --max_iterations 300 --run_name drive_control_refined_from_1945
```

权重保存在 `logs/rsl_rl/duck_v4_measured_locomotion/<运行目录>/`。重新跑第一段会生成新的时间戳目录，接着训练时，把第二段的 `--load_run` 换成新目录名即可。

## 键盘回放（play_wasd）

在图形桌面的终端运行 `python play_wasd.py`，默认加载最新的完整权重。要播放支持多档前后行走和快速转向的 `model_2244.pt`，运行：

```bash
python play_wasd.py \
  --checkpoint logs/rsl_rl/duck_v4_measured_locomotion/2026-12-08_16-41-32_drive_control_refined_from_1945/model_2244.pt
```

点击 Isaac Sim 的 3D 视口后使用键盘。

| 按键 | 动作 |
| --- | --- |
| **W / S** 或 **↑ / ↓** | 前进 / 后退 |
| **A / D**、**Q / E** 或 **← / →** | 原地左转 / 右转，可与前进、后退组合 |
| **+ / −** | 每按一次提高或降低 10% 的速度，视口显示当前设置 |
| **空格 / L** | 按住刹车，保持 W 再松开刹车会继续前进。松开所有方向键也会停步 |

默认速度档为 70%。最高档的前进、后退和转向指令分别为 0.38 m/s、0.25 m/s 和 1.40 rad/s。可以用 `python play_wasd.py --speed-scale 0.35` 从 35% 档开始，或用 `python play_wasd.py --vx_max 0.16 --reverse-max 0.10 --wz_max 1.2` 分别指定三个方向的速度上限，按指定上限起步。

视口左下角显示指令、机身实测速度、地面坐标和朝向。切到其他面板或窗口会停步，点回视口后重新按方向键即可继续。
