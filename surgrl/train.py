"""Train one agent on one surgical task with one seed, logging learning curves to CSV.

Examples (run from the `surgical/` folder):
    .venv/bin/python -m surgrl.train --env NeedleReach-v0 --algo td3 --her --steps 20000 --seed 0
    .venv/bin/python -m surgrl.train --env NeedlePick-v0 --algo td3 --her --demos 100 --qfilter --steps 100000
    .venv/bin/python -m surgrl.train --env NeedlePick-v0 --algo bc --demos 100          # behaviour cloning only

Outputs in --out (default results/<env>/<tag>/seed<k>/):
    progress.csv   one row per evaluation: env_steps, episodes, eval_success, eval_return, train_success, losses, time
    config.json    every argument, for exact replication
    model_step0.pt untrained agent (for the "before learning" video)   model_final.pt   trained agent
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from surgrl.agent import GoalActorCritic
from surgrl.envs import env_dims, make_env
from surgrl.replay import HERBuffer


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--env', default='NeedleReach-v0')
    p.add_argument('--algo', default='td3', choices=['ddpg', 'td3', 'bc'])
    p.add_argument('--her', action='store_true', help='use Hindsight Experience Replay (future, k=4)')
    p.add_argument('--her-k', type=int, default=4)
    p.add_argument('--demos', type=int, default=0, help='number of scripted-expert demonstration episodes')
    p.add_argument('--qfilter', action='store_true', help='add the Q-filtered behaviour-cloning actor loss')
    p.add_argument('--lambda-bc', type=float, default=8.0)
    p.add_argument('--td3bc', action='store_true',
                   help='always-on BC on demo samples with the Q term scaled by alpha/mean|Q| (Fujimoto and Gu, 2021)')
    p.add_argument('--alpha-bc', type=float, default=2.5)
    p.add_argument('--residual', type=float, default=0.0,
                   help='residual RL: freeze the warm-up policy as base and learn beta * r(s,g) on top (beta)')
    p.add_argument('--pretrain', type=int, default=0,
                   help='offline warm-up gradient steps on the demonstrations before interaction '
                        '(critic TD + actor BC); fixes the Q-filter cold start')
    p.add_argument('--steps', type=int, default=20000, help='environment steps (agent interaction budget)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--demo-batch', type=int, default=64)
    p.add_argument('--updates-per-episode', type=int, default=40)
    p.add_argument('--gamma', type=float, default=0.98)
    p.add_argument('--tau', type=float, default=0.005)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--noise', type=float, default=0.2, help='Gaussian exploration noise std')
    p.add_argument('--random-eps', type=float, default=0.3, help='probability of a uniformly random action')
    p.add_argument('--eval-every', type=int, default=1000, help='env steps between evaluations')
    p.add_argument('--eval-episodes', type=int, default=10)
    p.add_argument('--bc-steps', type=int, default=20000, help='gradient steps for --algo bc')
    p.add_argument('--tag', default=None, help='results sub-folder name (default built from the flags)')
    p.add_argument('--out', default=None)
    p.add_argument('--threads', type=int, default=1)
    return p.parse_args(argv)


def default_tag(a):
    if a.algo == 'bc':
        return f'BC-{a.demos}demos'
    tag = a.algo.upper() + ('+HER' if a.her else '')
    if a.demos:
        tag += f'+Demo{a.demos}' + ('+QF-BC' if a.qfilter else '') + ('+TD3BC' if a.td3bc else '') \
            + ('+WarmUp' if a.pretrain else '') + (f'+Residual{a.residual:g}' if a.residual else '')
    return tag


# --------------------------------------------------------------------------------------- rollouts
def rollout(env, policy, seed=None):
    """Run one 50-step episode. policy(obs_dict) -> action. Returns the episode dict and final success."""
    obs, _ = env.reset(seed=seed)
    T = env.spec.max_episode_steps
    ep = dict(obs=[obs['observation']], ag=[obs['achieved_goal']], g=[], actions=[])
    ret, info = 0.0, {'is_success': 0.0}
    for _ in range(T):
        a = policy(obs)
        ep['g'].append(obs['desired_goal'])
        ep['actions'].append(a)
        obs, r, term, trunc, info = env.step(a)
        ret += r
        ep['obs'].append(obs['observation'])
        ep['ag'].append(obs['achieved_goal'])
        if term:  # never happens in SurRoL; kept for safety
            break
    ep = {k: np.asarray(v, np.float32) for k, v in ep.items()}
    return ep, float(info['is_success']), ret


def evaluate(env, agent, n, seed0=10_000):
    """Deterministic evaluation on fixed seeds. The global NumPy RNG (used by SurRoL for task
    sampling) is saved and restored so evaluation does not alter the training goal sequence."""
    state = np.random.get_state()
    succ, rets = [], []
    for i in range(n):
        _, s, r = rollout(env, lambda o: agent.act(o['observation'], o['desired_goal']), seed=seed0 + i)
        succ.append(s)
        rets.append(r)
    np.random.set_state(state)
    return float(np.mean(succ)), float(np.mean(rets))


def collect_demos(env, n, seed0=50_000):
    """Scripted-expert ('oracle') episodes from SurRoL's waypoint controllers. Actions are clipped to [-1, 1]."""
    state = np.random.get_state()
    eps, succ = [], []
    for i in range(n):
        ep, s, _ = rollout(env, lambda o: np.clip(env.unwrapped.get_oracle_action(o), -1, 1).astype(np.float32),
                           seed=seed0 + i)
        eps.append(ep)
        succ.append(s)
    np.random.set_state(state)
    return eps, float(np.mean(succ))


# ------------------------------------------------------------------------------------------ main
def main(argv=None):
    a = parse_args(argv)
    torch.set_num_threads(a.threads)
    tag = a.tag or default_tag(a)
    out = a.out or os.path.join('results', a.env.replace('-v0', ''), tag, f'seed{a.seed}')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(vars(a) | {'tag': tag}, f, indent=2)

    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    env = make_env(a.env)
    dims = env_dims(env)
    T = env.spec.max_episode_steps
    # HER recomputes rewards for relabelled goals with the task's own (vectorised) reward function,
    # so task-specific success tests (e.g. PegTransfer's separate xy / z tolerances) are respected.
    reward_fn = lambda ag, g: np.asarray(env.unwrapped.compute_reward(ag, g, None), np.float32)  # noqa: E731

    agent = GoalActorCritic(dims, algo='td3' if a.algo == 'bc' else a.algo, gamma=a.gamma, lr_actor=a.lr,
                            lr_critic=a.lr, tau=a.tau, lambda_bc=a.lambda_bc, qfilter_bc=a.qfilter,
                            bc_mode='td3bc' if a.td3bc else 'qfilter', alpha_bc=a.alpha_bc)
    buf = HERBuffer(dims, T, a.steps // T + 1, reward_fn, a.her_k, use_her=a.her, rng=rng)
    demo_buf, demo_success = None, None
    if a.demos > 0:
        demo_eps, demo_success = collect_demos(env, a.demos)
        demo_buf = HERBuffer(dims, T, a.demos, reward_fn, a.her_k, use_her=a.her, rng=rng)
        for ep in demo_eps:
            demo_buf.store_episode(ep)
            agent.update_normalizers(ep['obs'], np.concatenate([ep['g'], ep['ag']]))
        print(f'[{tag} s{a.seed}] {a.demos} demos collected, expert success {demo_success:.2f}', flush=True)
    # "before learning" checkpoint = the randomly initialised agent (saved before any warm-up)
    torch.save(agent.state_dict(), os.path.join(out, 'model_step0.pt'))
    if a.pretrain > 0 and demo_buf is not None and a.algo != 'bc':
        t_pre = time.time()
        for _ in range(a.pretrain):
            pre = agent.pretrain_update(demo_buf.sample(a.batch))
        print(f'[{tag} s{a.seed}] warm-up {a.pretrain} steps: BC {pre["bc_loss"]:.4f}  Q {pre["q_mean"]:.2f}  '
              f'({time.time() - t_pre:.0f}s)', flush=True)
        torch.save(agent.state_dict(), os.path.join(out, 'model_warmup.pt'))
        if a.residual > 0:
            agent.enable_residual(beta=a.residual, lr=a.lr)
    # Freeze the input normalisers once they are fitted to the demonstrations: otherwise the running
    # statistics drift towards the agent's own (very different) early states, which silently changes the
    # warm-started policy's inputs and destroys its behaviour before any gradient step (measured: 60% -> 0%).
    freeze_norm = a.pretrain > 0 and demo_buf is not None

    fields = ['env_steps', 'episodes', 'eval_success', 'eval_return', 'train_success', 'critic_loss',
              'actor_loss', 'q_mean', 'bc_loss', 'qfilter_frac', 'wall_time']
    fcsv = open(os.path.join(out, 'progress.csv'), 'w', newline='')
    log = csv.DictWriter(fcsv, fieldnames=fields)
    log.writeheader()
    t0 = time.time()

    def write(row):
        log.writerow({k: row.get(k, '') for k in fields})
        fcsv.flush()

    # ---------------- behaviour cloning baseline: supervised learning on the demonstrations only
    if a.algo == 'bc':
        assert demo_buf is not None, '--algo bc needs --demos > 0'
        opt = agent.actor_opt
        for it in range(1, a.bc_steps + 1):
            b = demo_buf.sample(a.batch)  # HER off for BC: original goals only (p_her = 0 when --her absent)
            x = agent._input(torch.as_tensor(b['obs']), torch.as_tensor(b['g']))
            loss = ((agent.actor(x) - torch.as_tensor(b['actions'])) ** 2).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if it % (a.bc_steps // 10) == 0:
                es, er = evaluate(env, agent, a.eval_episodes)
                write(dict(env_steps=0, episodes=it, eval_success=es, eval_return=er, actor_loss=float(loss),
                           wall_time=time.time() - t0))
                print(f'[{tag} s{a.seed}] bc step {it} loss {float(loss):.4f} eval {es:.2f}', flush=True)
        torch.save(agent.state_dict(), os.path.join(out, 'model_final.pt'))
        env.close()
        return

    # ---------------- reinforcement learning
    steps, episodes, train_succ, diag = 0, 0, [], {}
    es, er = evaluate(env, agent, a.eval_episodes)
    write(dict(env_steps=0, episodes=0, eval_success=es, eval_return=er, wall_time=0.0))
    next_eval = a.eval_every
    while steps < a.steps:
        ep, s, _ = rollout(env, lambda o: agent.act(o['observation'], o['desired_goal'], a.noise, a.random_eps, rng))
        buf.store_episode(ep)
        if not freeze_norm:
            agent.update_normalizers(ep['obs'], np.concatenate([ep['g'], ep['ag']]))
        steps += T
        episodes += 1
        train_succ.append(s)
        logs = []
        for _ in range(a.updates_per_episode):
            demo_b = demo_buf.sample(a.demo_batch) if demo_buf is not None else None
            logs.append(agent.update(buf.sample(a.batch), demo_b))
        diag = {k: float(np.mean([d[k] for d in logs if k in d])) for k in logs[-1].keys() | logs[0].keys()}
        if steps >= next_eval or steps >= a.steps:
            next_eval += a.eval_every
            es, er = evaluate(env, agent, a.eval_episodes)
            row = dict(env_steps=steps, episodes=episodes, eval_success=es, eval_return=er,
                       train_success=float(np.mean(train_succ[-20:])), wall_time=time.time() - t0, **diag)
            write(row)
            print(f'[{tag} s{a.seed}] {steps:>7d} steps  eval {es:.2f}  train {row["train_success"]:.2f}  '
                  f'Q {diag.get("q_mean", 0):6.2f}  {time.time() - t0:6.0f}s', flush=True)
    torch.save(agent.state_dict(), os.path.join(out, 'model_final.pt'))
    fcsv.close()
    env.close()


if __name__ == '__main__':
    main()
