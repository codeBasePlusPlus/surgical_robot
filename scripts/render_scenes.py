"""Render task images and measure task difficulty (one task per process; PyBullet has one global client).

Usage (from `surgical/`):
    .venv/bin/python scripts/render_scenes.py NeedlePick-v0

Writes:
    figures/scenes/<task>_scene.npy            initial scene, 640x480 RGB
    figures/scenes/<task>_expert_frames.npy    scripted-expert episode, every 5th step
    results/difficulty/<task>.csv              per random/expert episode: closest distance to goal, success, time to success
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from surgrl.envs import make_env  # noqa: E402


def main(env_id, n=100):
    name = env_id.replace('-v0', '')
    os.makedirs('figures/scenes', exist_ok=True)
    os.makedirs('results/difficulty', exist_ok=True)
    env = make_env(env_id)
    thr = env.unwrapped.distance_threshold
    obs, _ = env.reset(seed=7)
    np.save(f'figures/scenes/{name}_scene.npy', env.unwrapped.render(640, 480))
    frames = [env.unwrapped.render(480, 360)]
    for t in range(50):
        obs, _, _, _, info = env.step(np.clip(env.unwrapped.get_oracle_action(obs), -1, 1))
        if (t + 1) % 5 == 0:
            frames.append(env.unwrapped.render(480, 360))
    np.save(f'figures/scenes/{name}_expert_frames.npy', np.stack(frames))

    rows = []
    rng = np.random.default_rng(0)
    for policy in ('random', 'expert'):
        for i in range(n):
            obs, _ = env.reset(seed=30_000 + i)
            d0 = np.linalg.norm(obs['achieved_goal'] - obs['desired_goal'])
            dmin, first = d0, np.nan
            for t in range(50):
                a = rng.uniform(-1, 1, 5) if policy == 'random' else np.clip(env.unwrapped.get_oracle_action(obs), -1, 1)
                obs, _, _, _, info = env.step(a)
                dmin = min(dmin, np.linalg.norm(obs['achieved_goal'] - obs['desired_goal']))
                if np.isnan(first) and info['is_success']:
                    first = t + 1
            rows.append(dict(task=name, policy=policy, episode=i, initial_dist=d0, min_dist=dmin,
                             min_dist_over_thr=dmin / thr, final_success=float(info['is_success']),
                             steps_to_success=first, threshold=thr))
    pd.DataFrame(rows).to_csv(f'results/difficulty/{name}.csv', index=False)
    df = pd.DataFrame(rows)
    print(name, df.groupby('policy')[['final_success', 'min_dist_over_thr', 'steps_to_success']].mean())
    env.close()


if __name__ == '__main__':
    main(sys.argv[1])
