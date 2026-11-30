"""Smoke test for the ported SurRoL tasks: speed, oracle/random success, and one rendered frame.

Usage:  .venv/bin/python scripts/smoke_test.py NeedleReach-v0 NeedlePick-v0
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from surgrl.envs import make_env  # noqa: E402


def run(env_id, episodes=10):
    env = make_env(env_id)
    for policy in ('oracle', 'random'):
        succ, t0, steps = [], time.time(), 0
        for ep in range(episodes):
            obs, _ = env.reset(seed=1000 + ep)
            done, info = False, {}
            while not done:
                a = env.unwrapped.get_oracle_action(obs) if policy == 'oracle' else env.action_space.sample()
                obs, r, term, trunc, info = env.step(a)
                steps += 1
                done = term or trunc
            succ.append(float(info['is_success']))
        dt = time.time() - t0
        print(f'{env_id:16s} {policy:7s} success={np.mean(succ):.2f}  {steps / dt:6.1f} steps/s')
    obs, _ = env.reset(seed=0)
    print('obs dims', {k: v.shape for k, v in obs.items()}, 'act', env.action_space.shape)
    t0 = time.time()
    img = env.unwrapped.render(320, 240)
    print('render', img.shape, f'{time.time() - t0:.2f}s')
    env.close()


if __name__ == '__main__':
    for eid in sys.argv[1:] or ['NeedleReach-v0']:
        run(eid)
