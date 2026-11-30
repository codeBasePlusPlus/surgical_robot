"""Evaluation, baselines, robustness tests, trajectories and videos.

Run from the `surgical/` folder, one task per process (PyBullet uses one global client):
    .venv/bin/python -m surgrl.evaluate final  --env NeedlePick-v0            # 100 test episodes per trained run + baselines
    .venv/bin/python -m surgrl.evaluate robust --env NeedlePick-v0 --tags TD3+HER+Demo100+QF-BC
    .venv/bin/python -m surgrl.evaluate traj   --env NeedleReach-v0 --tag TD3+HER
    .venv/bin/python -m surgrl.evaluate video  --env NeedlePick-v0 --tag TD3+HER+Demo100+QF-BC

Baselines: 'Random' (uniform actions) is the lower bound; 'Scripted expert' is SurRoL's waypoint
controller, which uses privileged knowledge of the needle pose and acts as the reference
upper bound.
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import torch

from surgrl.agent import GoalActorCritic
from surgrl.envs import env_dims, make_env

TEST_SEED0 = 20_000  # held-out seeds, disjoint from training-time evaluation (10_000+) and demos (50_000+)


def load_agent(path, dims):
    d = torch.load(path, weights_only=False)
    agent = GoalActorCritic(dims, algo=d.get('algo', 'td3'))
    agent.load_state_dict(d)
    return agent


def make_policy(kind, env, agent=None, obs_noise=0.0, act_noise=0.0, rng=None):
    """Return policy(obs) -> action. obs_noise is added to what the policy *sees* (sensor noise);
    act_noise is added to what it *does* (actuation noise). Both are Gaussian standard deviations."""
    rng = rng or np.random.default_rng(0)

    def noisy(o):
        if obs_noise <= 0:
            return o
        return {k: (v + obs_noise * rng.standard_normal(v.shape)).astype(np.float32) if k != 'achieved_goal' else v
                for k, v in o.items()}

    def pol(o):
        o = noisy(o)
        if kind == 'random':
            a = rng.uniform(-1, 1, env.action_space.shape)
        elif kind == 'oracle':
            a = np.clip(env.unwrapped.get_oracle_action(o), -1, 1)
        else:
            a = agent.act(o['observation'], o['desired_goal'])
        if act_noise > 0:
            a = np.clip(a + act_noise * rng.standard_normal(a.shape), -1, 1)
        return np.asarray(a, np.float32)
    return pol


def run_episodes(env, policy, n, seed0=TEST_SEED0, record_traj=False):
    """Roll out n episodes; return per-episode metrics (and trajectories if requested)."""
    rows, trajs = [], []
    thr = env.unwrapped.distance_threshold
    for i in range(n):
        obs, _ = env.reset(seed=seed0 + i)
        tip = [obs['observation'][:3].copy()]
        ags, acts, jaws = [obs['achieved_goal'].copy()], [], [obs['observation'][6]]
        obs_hist = [obs['observation'].copy()]
        ret, first_succ, info = 0.0, np.nan, {}
        for t in range(env.spec.max_episode_steps):
            a = policy(obs)
            obs, r, _, _, info = env.step(a)
            ret += r
            if np.isnan(first_succ) and info['is_success']:
                first_succ = t + 1
            tip.append(obs['observation'][:3].copy())
            ags.append(obs['achieved_goal'].copy())
            jaws.append(obs['observation'][6])
            obs_hist.append(obs['observation'].copy())
            acts.append(a)
        d = float(np.linalg.norm(obs['achieved_goal'] - obs['desired_goal']))
        rows.append(dict(episode=i, success=float(info['is_success']), ret=ret, final_dist=d,
                         final_dist_over_thr=d / thr, steps_to_success=first_succ))
        if record_traj:
            trajs.append(dict(tip=np.array(tip), ag=np.array(ags), goal=obs['desired_goal'].copy(),
                              actions=np.array(acts), jaw=np.array(jaws), obs=np.array(obs_hist)))
    return pd.DataFrame(rows), trajs


def run_dirs(env_id, tag=None):
    pat = os.path.join('results', env_id.replace('-v0', ''), tag or '*', 'seed*')
    return sorted(d for d in glob.glob(pat) if os.path.exists(os.path.join(d, 'model_final.pt')))


# ------------------------------------------------------------------------------------------ modes
def mode_final(a):
    env = make_env(a.env)
    dims = env_dims(env)
    frames = []
    for kind, label in (('random', 'Random'), ('oracle', 'Scripted expert')):
        df, _ = run_episodes(env, make_policy(kind, env), a.episodes)
        frames.append(df.assign(tag=label, seed=0))
        print(f'{a.env} {label:16s} success {df.success.mean():.2f}', flush=True)
    for d in run_dirs(a.env):
        cfg = json.load(open(os.path.join(d, 'config.json')))
        agent = load_agent(os.path.join(d, 'model_final.pt'), dims)
        df, _ = run_episodes(env, make_policy('agent', env, agent), a.episodes)
        frames.append(df.assign(tag=cfg['tag'], seed=cfg['seed']))
        print(f'{a.env} {cfg["tag"]:24s} seed {cfg["seed"]} success {df.success.mean():.2f}', flush=True)
    out = os.path.join('results', a.env.replace('-v0', ''), 'final_eval.csv')
    pd.concat(frames).to_csv(out, index=False)
    print('wrote', out)
    env.close()


def mode_robust(a):
    env = make_env(a.env)
    dims = env_dims(env)
    thr = env.unwrapped.distance_threshold
    obs_levels = [0.0, 0.25, 0.5, 1.0, 2.0]   # x success threshold (sensor noise std)
    act_levels = [0.0, 0.1, 0.2, 0.4, 0.8]    # action noise std (actions live in [-1, 1])
    rows = []
    policies = [('Scripted expert', 'oracle', None)]
    for tag in a.tags:
        for d in run_dirs(a.env, tag):
            policies.append((tag, 'agent', load_agent(os.path.join(d, 'model_final.pt'), dims)))
    for label, kind, agent in policies:
        for lv in obs_levels:
            df, _ = run_episodes(env, make_policy(kind, env, agent, obs_noise=lv * thr), a.episodes)
            rows.append(dict(tag=label, noise='observation', level=lv, success=df.success.mean()))
        for lv in act_levels:
            df, _ = run_episodes(env, make_policy(kind, env, agent, act_noise=lv), a.episodes)
            rows.append(dict(tag=label, noise='action', level=lv, success=df.success.mean()))
        print(a.env, label, 'done', flush=True)
    out = os.path.join('results', a.env.replace('-v0', ''), 'robustness.csv')
    pd.DataFrame(rows).to_csv(out, index=False)
    print('wrote', out)
    env.close()


def mode_traj(a):
    """Trajectories of random / scripted / untrained / trained policies on the same held-out seeds."""
    env = make_env(a.env)
    dims = env_dims(env)
    d = run_dirs(a.env, a.tag)[0]
    out = {}
    pols = dict(random=make_policy('random', env), oracle=make_policy('oracle', env),
                before=make_policy('agent', env, load_agent(os.path.join(d, 'model_step0.pt'), dims)),
                after=make_policy('agent', env, load_agent(os.path.join(d, 'model_final.pt'), dims)))
    for k, pol in pols.items():
        _, tr = run_episodes(env, pol, a.episodes, record_traj=True)
        out[k] = tr
    np.save(os.path.join('results', a.env.replace('-v0', ''), 'trajectories.npy'), out, allow_pickle=True)
    print('saved trajectories', {k: len(v) for k, v in out.items()})
    env.close()


def record_frames(env, policy, seed, width=480, height=360, every=1):
    frames, info = [], {}
    obs, _ = env.reset(seed=seed)
    frames.append(env.unwrapped.render(width, height))
    for t in range(env.spec.max_episode_steps):
        obs, _, _, _, info = env.step(policy(obs))
        if (t + 1) % every == 0:
            frames.append(env.unwrapped.render(width, height))
    return frames, float(info['is_success'])


def mode_video(a):
    """Before/after videos (deliverable 3) plus per-step frames for the notebook."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    env = make_env(a.env)
    dims = env_dims(env)
    d = run_dirs(a.env, a.tag)[0]
    name = a.env.replace('-v0', '')
    os.makedirs('videos', exist_ok=True)
    os.makedirs(os.path.join('figures', 'frames'), exist_ok=True)
    pols = [('Before learning (untrained)', make_policy('agent', env, load_agent(os.path.join(d, 'model_step0.pt'), dims))),
            ('After learning', make_policy('agent', env, load_agent(os.path.join(d, 'model_final.pt'), dims)))]
    all_frames = []
    for label, pol in pols:
        for k in range(a.episodes):
            frames, s = record_frames(env, pol, TEST_SEED0 + k)
            np.save(os.path.join('figures', 'frames', f'{name}_{label.split()[0].lower()}_ep{k}.npy'),
                    np.stack(frames[::5]))
            for f in frames:
                im = Image.fromarray(f)
                dr = ImageDraw.Draw(im)
                dr.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
                dr.text((6, 5), f'{name} | {label} | episode {k + 1} | {"SUCCESS" if s else "fail"}',
                        fill=(255, 255, 255))
                all_frames.append(np.asarray(im))
    path = os.path.join('videos', f'{name}_before_after.mp4')
    imageio.mimsave(path, all_frames, fps=10, macro_block_size=8)
    print('wrote', path, len(all_frames), 'frames')
    env.close()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['final', 'robust', 'traj', 'video'])
    p.add_argument('--env', default='NeedleReach-v0')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--tag', default=None)
    p.add_argument('--tags', nargs='*', default=[])
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    if a.mode == 'video' and a.episodes == 100:
        a.episodes = 3
    if a.mode == 'traj' and a.episodes == 100:
        a.episodes = 5
    if a.mode == 'robust' and a.episodes == 100:
        a.episodes = 30
    dict(final=mode_final, robust=mode_robust, traj=mode_traj, video=mode_video)[a.mode](a)


if __name__ == '__main__':
    main()
