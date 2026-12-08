#!/usr/bin/env python3
"""play_wasd.py 的实时关节角度曲线窗口（系统 python + TkAgg）。

play_wasd.py 以 1 kHz 物理跑 Isaac Sim；isaacsim 的 venv 里没有 tkinter，
所以曲线窗口由 play_wasd 用 /usr/bin/python3 单独启动，读 CSV：
    t, q_L1..q_R5, tgt_L1..tgt_R5, raw_L1..raw_R5
蓝实线为实际关节角，红虚线为下发的关节目标，橙点线为默认角度加策略输出的角度偏移。
"""
from __future__ import annotations

import argparse
from collections import deque

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--file", required=True)
args = parser.parse_args()

fig, axes = plt.subplots(5, 2, figsize=(12.5, 8.0), sharex=True)
axes = axes.ravel()
lines_a, lines_t, lines_r = [], [], []
for ax in axes:
    ax.grid(alpha=0.3)
    la, = ax.plot([], [], "b-", lw=1.0, label="actual")
    lt, = ax.plot([], [], "r--", lw=0.8, label="applied target")
    lr, = ax.plot([], [], color="#ff9900", ls=":", lw=0.8, alpha=0.8, label="default + policy offset")
    lines_a.append(la)
    lines_t.append(lt)
    lines_r.append(lr)
for i in (8, 9):
    axes[i].set_xlabel("sim time [s]")
axes[0].legend(fontsize=6, loc="upper right")
fig.suptitle("Duck joint positions [rad]")
plt.ion()
fig.show()

N = 2000
t_hist: deque = deque(maxlen=N)
q_hist: deque = deque(maxlen=N)
tgt_hist: deque = deque(maxlen=N)
raw_hist: deque = deque(maxlen=N)
pos = 0
names = None
try:
    while True:
        new_lines = []
        try:
            with open(args.file, "r") as f:
                f.seek(pos)
                new_lines = f.readlines()
                pos = f.tell()
        except FileNotFoundError:
            pass
        if names is None and new_lines:
            first = new_lines[0].strip()
            if first.startswith("t,"):
                cols = first.split(",")
                names = [c[2:] for c in cols[1:11]]
                for i, n in enumerate(names):
                    axes[i].set_ylabel(n)
                new_lines = new_lines[1:]
        for line in new_lines:
            line = line.strip()
            if not line or line.startswith("t,"):
                continue
            vals = line.split(",")
            if len(vals) != 31:
                continue
            t_hist.append(float(vals[0]))
            q_hist.append([float(v) for v in vals[1:11]])
            tgt_hist.append([float(v) for v in vals[11:21]])
            raw_hist.append([float(v) for v in vals[21:31]])
        if len(t_hist) > 1:
            ts = np.asarray(t_hist)
            qs = np.asarray(q_hist)
            tg = np.asarray(tgt_hist)
            rw = np.asarray(raw_hist)
            for i in range(10):
                lines_a[i].set_data(ts, qs[:, i])
                lines_t[i].set_data(ts, tg[:, i])
                lines_r[i].set_data(ts, rw[:, i])
                axes[i].relim()
                axes[i].autoscale_view(scalex=False)
            for ax in axes:
                ax.set_xlim(ts[0], max(ts[-1], ts[0] + 1e-3))
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
        plt.pause(0.05)
except KeyboardInterrupt:
    pass
finally:
    plt.close(fig)
