"""URDF_DUCK (大海鸭) 10-DoF 双足 RL 任务注册入口。"""

import gymnasium as gym

from . import agents

gym.register(
    id="Isaac-Velocity-Flat-Duck-Train-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:DuckRLFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DuckRLFlatPPORunnerCfg"
    },
)

gym.register(
    id="Isaac-Velocity-Flat-DuckRL-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:DuckRLFlatEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:DuckRLFlatPPORunnerCfg",
    },
)
