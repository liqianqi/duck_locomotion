"""注册大海鸭任务并转调 Isaac Lab 官方 RSL-RL 训练脚本。

本文件不含任何训练逻辑,只做三件事:
  1. import duck_rl      → 触发 gym.register, 让 --task 能被解析
  2. 切到工程根目录       → 日志写到 logs/rsl_rl/<experiment_name>/
  3. runpy 跑官方 train.py → 训练循环、PPO、日志全部来自 Isaac Lab 官方代码

用法:
    cd /home/ubuntu/AI/duck_locomotion
    source /home/ubuntu/isaacsim_venv/bin/activate

    # 调试:64 envs 跑 100 轮(约 3 分钟)
    TERM=xterm /home/ubuntu/IsaacLab/isaaclab.sh -p train.py \
        --task Isaac-Velocity-Flat-Duck-Train-v0 \
        --num_envs 64 --max_iterations 100 --headless

    # 正式:4096 envs 跑 2000 轮
    TERM=xterm /home/ubuntu/IsaacLab/isaaclab.sh -p train.py \
        --task Isaac-Velocity-Flat-Duck-Train-v0 \
        --num_envs 4096 --max_iterations 2000 --headless

断点续训:
    TERM=xterm /home/ubuntu/IsaacLab/isaaclab.sh -p train.py \
        --task Isaac-Velocity-Flat-Duck-Train-v0 --num_envs 4096 --headless \
        --resume --load_run <run 目录名> --checkpoint model_1000.pt
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# 1) 让 `import duck_rl` 可用(未 pip install 时也能跑)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import duck_rl  # noqa: F401, E402  —— 关键是这行的副作用:gym.register

# 官方 train.py 的位置:优先用 IsaacLab 源码树,其次按相对路径推
_TRAIN_CANDIDATES = [
    Path("/home/ubuntu/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py"),
    PROJECT_ROOT.parent / "IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py",
    PROJECT_ROOT.parents[1] / "IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py",
]


def _official_train_script() -> Path:
    for path in _TRAIN_CANDIDATES:
        if path.is_file():
            return path
    tried = "\n  ".join(str(p) for p in _TRAIN_CANDIDATES)
    raise FileNotFoundError(f"未找到 Isaac Lab 官方 rsl_rl/train.py,已尝试:\n  {tried}")


if __name__ == "__main__":
    train_py = _official_train_script()

    # 官方 train.py 里 `import cli_args` 是同目录相对导入,父目录必须进 sys.path
    if str(train_py.parent) not in sys.path:
        sys.path.insert(0, str(train_py.parent))

    # 官方脚本用相对 cwd 的 "logs/rsl_rl/<experiment_name>" 作日志根目录
    os.chdir(PROJECT_ROOT)

    print(f"[duck_rl] 任务包   : {duck_rl.__file__}")
    print(f"[duck_rl] 官方训练 : {train_py}")
    print(f"[duck_rl] 工作目录 : {Path.cwd()}", flush=True)

    # run_name="__main__" 让官方脚本的 `if __name__ == "__main__"` 分支生效
    runpy.run_path(str(train_py), run_name="__main__")
