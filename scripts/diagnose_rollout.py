"""Print a step-by-step trace of a saved policy on NeedlePick to see where it fails.

Usage: .venv/bin/python scripts/diagnose_rollout.py <model.pt> [episodes]
Columns: step, tip-to-grasp-point distance (mm, real scale), jaw angle (deg), needle lift (mm), action.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
from surgrl.envs import make_env, env_dims  # noqa: E402
from surgrl.evaluate import load_agent  # noqa: E402

env = make_env('NeedlePick-v0')
agent = load_agent(sys.argv[1], env_dims(env))
for ep in range(int(sys.argv[2]) if len(sys.argv) > 2 else 2):
    for who in ('policy', 'expert'):
        obs, _ = env.reset(seed=20_000 + ep)
        z0 = obs['achieved_goal'][2]
        print(f'--- episode {ep} {who}')
        for t in range(50):
            a = agent.act(obs['observation'], obs['desired_goal']) if who == 'policy' else \
                np.clip(env.unwrapped.get_oracle_action(obs), -1, 1)
            if t % 3 == 0 or t < 12:
                tip, wp = obs['observation'][:3], obs['observation'][13:16]
                print(f'{t:2d} tip-wp {np.linalg.norm(tip - wp) / 5 * 1000:6.1f}mm  dz {(tip[2] - wp[2]) / 5 * 1000:6.1f}mm '
                      f'jaw {np.rad2deg(obs["observation"][6]):5.1f}  lift {(obs["achieved_goal"][2] - z0) / 5 * 1000:5.1f}mm  '
                      f'a {np.round(a, 2)}')
            obs, r, _, _, info = env.step(a)
        print('success', info['is_success'])
env.close()
