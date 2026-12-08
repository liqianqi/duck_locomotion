# 大海鸭双足强化学习

训练和回放前，先在终端执行：

```bash
cd /home/ubuntu/AI/duck_locomotion
source /home/ubuntu/isaacsim_venv/bin/activate
```

## 训练

从零训练 450 轮：

```bash
python train.py --task Isaac-Velocity-Flat-Duck-Train-v0 \
  --num_envs 4096 --max_iterations 450 --seed 42 \
  --run_name standalone_scratch --headless
```

从已有权重继续训练，例如从 `model_449.pt` 再训练 100 轮：

```bash
python train.py --task Isaac-Velocity-Flat-Duck-Train-v0 \
  --num_envs 4096 --seed 42 --headless --resume \
  --load_run 2026-12-07_18-42-34 --checkpoint model_449.pt \
  --max_iterations 100 --run_name continue_449
```

每次训练的权重保存在 `logs/rsl_rl/duck_v4_measured_locomotion/<运行目录>/`。

## 键盘回放（play_wasd）

在图形桌面的终端运行 `python play_wasd.py`，默认加载最新的完整权重。要播放指定模型，例如 `model_747.pt`，运行：

```bash
python play_wasd.py \
  --checkpoint logs/rsl_rl/duck_v4_measured_locomotion/2026-12-08_14-45-57_continue_448/model_747.pt
```

点击 Isaac Sim 的 3D 视口，按住 **W** 前进，**A / D** 原地左转或右转，**W+A / W+D** 边走边转，按 **S** 停步。
