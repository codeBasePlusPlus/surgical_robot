"""Run every experiment in the notebook as a queue of independent single-core jobs.

Usage (from `surgical/`):
    .venv/bin/python scripts/run_experiments.py --phase reach      # HER / TD3 ablation on NeedleReach
    .venv/bin/python scripts/run_experiments.py --phase pick       # main comparison on NeedlePick
    .venv/bin/python scripts/run_experiments.py --phase transfer   # same recipe on GauzeRetrieve and PegTransfer
    .venv/bin/python scripts/run_experiments.py --phase eval       # final evaluation, robustness, trajectories, videos
    .venv/bin/python scripts/run_experiments.py --phase all --workers 7

Each job is one `python -m surgrl.train ...` process pinned to one thread; jobs whose
results/<env>/<tag>/seed<k>/model_final.pt already exists are skipped, so the script can be resumed.
Logs go to logs/<env>_<tag>_seed<k>.log.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
SEEDS = [0, 1, 2]

OURS = ['--algo', 'td3', '--her', '--demos', '100', '--qfilter', '--pretrain', '5000']
OURS_TAG = 'TD3+HER+Demo100+QF-BC+WarmUp'
PICK_STEPS = 20000


def train_job(env, flags, seed, steps, tag, eval_every):
    return dict(env=env, tag=tag, seed=seed,
                cmd=[PY, '-m', 'surgrl.train', '--env', env, '--seed', str(seed), '--steps', str(steps),
                     '--eval-every', str(eval_every), '--tag', tag] + flags)


def phase_jobs(phase):
    jobs = []
    if phase in ('reach', 'all'):
        for tag, flags in [('DDPG', ['--algo', 'ddpg']), ('DDPG+HER', ['--algo', 'ddpg', '--her']),
                           ('TD3', ['--algo', 'td3']), ('TD3+HER', ['--algo', 'td3', '--her'])]:
            for s in SEEDS:
                jobs.append(train_job('NeedleReach-v0', flags, s, 15000, tag, 1000))
    if phase in ('pick', 'all'):
        cfgs = [(OURS_TAG, OURS),                                                    # ours
                ('TD3+HER', ['--algo', 'td3', '--her']),                            # pure RL, no demonstrations
                ('DDPG+HER+Demo100+QF-BC', ['--algo', 'ddpg', '--her', '--demos', '100', '--qfilter'])]  # Nair et al. (2018)
        for s in SEEDS:  # seed-major order so every method gets its first seeds early
            for tag, flags in cfgs:
                jobs.append(train_job('NeedlePick-v0', flags, s, PICK_STEPS, tag, 2000))
        for s in SEEDS:
            jobs.append(dict(env='NeedlePick-v0', tag='BC-100demos', seed=s,
                             cmd=[PY, '-m', 'surgrl.train', '--env', 'NeedlePick-v0', '--algo', 'bc', '--demos', '100',
                                  '--seed', str(s), '--eval-episodes', '20']))
    if phase in ('transfer', 'all'):
        for env, steps in [('GauzeRetrieve-v0', 40000), ('PegTransfer-v0', 40000)]:
            for s in SEEDS[:3]:
                jobs.append(train_job(env, OURS, s, steps, OURS_TAG, 2000))
                jobs.append(train_job(env, ['--algo', 'td3', '--her'], s, steps, 'TD3+HER', 2000))
    if phase in ('eval', 'all'):
        ev = lambda *a: dict(env=a[1], tag=a[0], seed=-1, cmd=[PY, '-m', 'surgrl.evaluate'] + list(a))  # noqa: E731
        for env in ('NeedleReach-v0', 'NeedlePick-v0'):
            jobs.append(ev('final', '--env', env))
        jobs.append(ev('robust', '--env', 'NeedlePick-v0', '--tags', OURS_TAG, 'DDPG+HER+Demo100+QF-BC'))
        jobs.append(ev('traj', '--env', 'NeedleReach-v0', '--tag', 'TD3+HER'))
        jobs.append(ev('traj', '--env', 'NeedlePick-v0', '--tag', OURS_TAG))
        jobs.append(ev('video', '--env', 'NeedleReach-v0', '--tag', 'TD3+HER'))
        jobs.append(ev('video', '--env', 'NeedlePick-v0', '--tag', OURS_TAG))
    return jobs


def done(job):
    if job['seed'] < 0:
        return False
    return os.path.exists(os.path.join(ROOT, 'results', job['env'].replace('-v0', ''), job['tag'],
                                       f"seed{job['seed']}", 'model_final.pt'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', default='all', choices=['reach', 'pick', 'transfer', 'eval', 'all'])
    p.add_argument('--workers', type=int, default=4)  # 4 physical cores
    a = p.parse_args()
    os.makedirs(os.path.join(ROOT, 'logs'), exist_ok=True)
    queue = [j for j in phase_jobs(a.phase) if not done(j)]
    print(f'{len(queue)} jobs queued, {a.workers} workers', flush=True)
    running = []
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    while queue or running:
        while queue and len(running) < a.workers:
            j = queue.pop(0)
            name = f"{j['env'].replace('-v0', '')}_{j['tag']}_seed{j['seed']}".replace('+', 'p')
            log = open(os.path.join(ROOT, 'logs', name + '.log'), 'w')
            running.append((subprocess.Popen(j['cmd'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env), name, time.time()))
            print(f'start {name}', flush=True)
        for r in running[:]:
            if r[0].poll() is not None:
                running.remove(r)
                print(f'end   {r[1]} rc={r[0].returncode} {time.time() - r[2]:.0f}s', flush=True)
        time.sleep(5)


if __name__ == '__main__':
    main()
