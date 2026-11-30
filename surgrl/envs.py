"""Environment construction helpers.

The surgical tasks come from our Gymnasium/Python 3.11 port of SurRoL (package `surrol`, see README).
Every environment is goal-conditioned: observations are dicts with
    observation   : robot tip pose + jaw angle (+ object/waypoint state for manipulation tasks)
    achieved_goal : what the agent has achieved (tip position for Reach, needle position for Pick)
    desired_goal  : target 3-D position
and the reward is sparse: 0 if ||achieved - desired|| < threshold, else -1.
"""
import os
import sys
import warnings

import gymnasium as gym
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

warnings.filterwarnings('ignore', category=UserWarning, module='gymnasium')

import surrol.gym  # noqa: E402,F401  (registers the SurRoL tasks with gymnasium)

SURGICAL_TASKS = ('NeedleReach-v0', 'GauzeRetrieve-v0', 'NeedlePick-v0', 'PegTransfer-v0')


def make_env(env_id: str, render_mode=None):
    """Create one environment.

    PyBullet is used through its global client, so only one SurRoL env can live in a process at a time.
    Training and evaluation therefore share one environment instance.
    """
    if env_id in gym.registry:
        return gym.make(env_id, render_mode=render_mode, disable_env_checker=True)
    raise KeyError(f'Unknown environment {env_id}')


def env_dims(env):
    obs, _ = env.reset(seed=0)
    return dict(obs=obs['observation'].shape[0], goal=obs['desired_goal'].shape[0],
                act=env.action_space.shape[0])


def compute_reward(env, achieved, desired):
    """Vectorised sparse reward used by HER relabelling (calls the task's own reward function)."""
    return env.unwrapped.compute_reward(np.asarray(achieved), np.asarray(desired), None)
