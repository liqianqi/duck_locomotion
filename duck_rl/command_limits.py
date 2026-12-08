"""训练和键盘共用的机身速度指令边界。线速度为 m/s，角速度为 rad/s。"""

MAX_FORWARD_SPEED = 0.38
MAX_REVERSE_SPEED = 0.25
MAX_YAW_RATE = 1.40
# 键盘纵向起步和换向的加速度上限（m/s²）。松键立即发出零指令。
MAX_DRIVE_ACCELERATION = 0.55
# 采样器和键盘都能给出精确零值，为低速指令保留完整行走区间。
LINEAR_DEADBAND = 0.0
YAW_DEADBAND = 0.0
