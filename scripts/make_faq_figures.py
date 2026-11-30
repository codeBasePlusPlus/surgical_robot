"""Make the figures used in README.md (the FAQ) from the result files on disk.

Usage (from `surgical/`):  .venv/bin/python scripts/make_faq_figures.py
Writes figures/faq_*.png
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from surgrl import viz  # noqa: E402
from surgrl.viz import COLORS, LABELS, curve_band, load_progress  # noqa: E402

viz.set_style()
ROOT = viz.ROOT
FIG = os.path.join(ROOT, 'figures')
TASKS = ['NeedleReach', 'NeedlePick', 'GauzeRetrieve', 'PegTransfer']


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '.png'))
    plt.close(fig)
    print('wrote', name)


# 1. the four tasks ---------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
titles = {'NeedleReach': 'NeedleReach: touch above the needle', 'NeedlePick': 'NeedlePick: grasp and lift',
          'GauzeRetrieve': 'GauzeRetrieve: pick and place', 'PegTransfer': 'PegTransfer: block to peg'}
for ax, t in zip(axes, TASKS):
    ax.imshow(np.load(os.path.join(FIG, 'scenes', f'{t}_scene.npy'))[60:420, 110:560])
    ax.set_title(titles[t], fontsize=12)
    ax.axis('off')
fig.suptitle('The four SurRoL tasks on the simulated da Vinci PSM (red sphere = goal)', fontsize=13)
save(fig, 'faq_tasks')

# 2. expert film strip ---------------------------------------------------------------------------------
fr = np.load(os.path.join(FIG, 'scenes', 'NeedlePick_expert_frames.npy'))
idx = [0, 2, 4, 6, 8, 10]
fig, axes = plt.subplots(1, len(idx), figsize=(17, 2.9))
for ax, i in zip(axes, idx):
    ax.imshow(fr[i][40:320, 70:420])
    ax.axis('off')
    ax.set_title(f'step {5 * i}', fontsize=11)
fig.suptitle('Scripted expert on NeedlePick: approach, align, grasp, lift to the goal (needs ~40 of 50 steps)', fontsize=13)
save(fig, 'faq_expert')

# 3. difficulty ----------------------------------------------------------------------------------------
diff = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, 'results', 'difficulty', '*.csv')))])
fig, ax = plt.subplots(figsize=(12, 4.2))
for i, t in enumerate(TASKS):
    for pol, col, off in (('random', COLORS['Random'], -0.17), ('expert', COLORS['Scripted expert'], 0.17)):
        d = diff[(diff.task == t) & (diff.policy == pol)].min_dist_over_thr.values
        y = i + off + np.random.default_rng(i).uniform(-0.09, 0.09, len(d))
        ax.scatter(np.maximum(d, 0.05), y, s=14, color=col, alpha=0.7,
                   label=('Random policy' if pol == 'random' else 'Scripted expert') if i == 0 else None)
ax.axvline(1.0, color='#D55E00', lw=2, ls='--', label='success threshold (5 mm)')
ax.set_xscale('log')
ax.set_yticks(range(4))
ax.set_yticklabels(TASKS)
ax.set_xlabel('closest approach to the goal in an episode (multiples of the success threshold, log scale)')
ax.set_title('100 random episodes per task: random actions never get close (0% success everywhere)')
ax.legend(loc='lower right')
save(fig, 'faq_difficulty')

# 4. NeedleReach: HER ablation -------------------------------------------------------------------------
pr = load_progress('NeedleReach')
fig, ax = plt.subplots(figsize=(11, 4.6))
for t in ['DDPG', 'TD3', 'DDPG+HER', 'TD3+HER']:
    curve_band(ax, pr, t)
ax.axhline(1.0, color=COLORS['Scripted expert'], ls='--', lw=1.4, label='Scripted expert (1.00)')
ax.set_xlabel('environment steps (thousands)')
ax.set_ylabel('evaluation success rate (10 episodes)')
ax.set_ylim(-0.03, 1.05)
ax.set_title('NeedleReach: without HER nothing is learned; with HER it is solved (mean, 95% CI over seeds)')
ax.legend(loc='center right')
save(fig, 'faq_reach_her')

# 5. NeedlePick: the pilot journey ---------------------------------------------------------------------
ph = pd.read_csv(os.path.join(ROOT, 'results', 'NeedlePick', 'pilots', 'pilot_history.csv'))
ph = ph[ph.order != 'ref'].copy()
names = ['1 Pure RL: TD3 + HER', '2 + Q-filtered demos (Nair et al.)', '3 + 5k warm-up',
         '4 TD3+BC balance, 10k warm-up', '5   ... gentle exploration', '6   ... + frozen normaliser',
         '7   ... default exploration', '8 Residual RL, beta = 0.2', '9 Residual RL, beta = 0.1']
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
y = np.arange(len(ph))[::-1]
ax1.barh(y + 0.18, ph.success_before_rl, 0.36, color='#9ecae1', label='before RL (after imitation warm-up)')
ax1.barh(y - 0.18, ph.success_after_2500_rl_steps, 0.36, color='#D55E00', label='after 2 500 RL steps')
for yi, b, a_ in zip(y, ph.success_before_rl, ph.success_after_2500_rl_steps):
    ax1.text(b + 0.01, yi + 0.18, f'{b:.2f}', va='center', fontsize=9)
    ax1.text(a_ + 0.01, yi - 0.18, f'{a_:.2f}', va='center', fontsize=9, color='#D55E00', weight='bold')
ax1.axvline(0.6, color=COLORS['BC-100demos'], ls='-.', lw=1.8, label='behaviour cloning alone (~0.6)')
ax1.axvline(1.0, color=COLORS['Scripted expert'], ls='--', lw=1.4, label='scripted expert (1.0)')
ax1.set_yticks(y)
ax1.set_yticklabels(names, fontsize=10.5)
ax1.set_xlim(0, 1.05)
ax1.set_xlabel('NeedlePick evaluation success (seed 0)')
ax1.set_title('Nine diagnosed attempts: RL fine-tuning still erodes imitation')
ax1.legend(loc='lower right', fontsize=9.5)
bc = pd.read_csv(os.path.join(ROOT, 'results', 'NeedlePick', 'pilots', 'BC-100demos', 'progress.csv'))
ax2.plot(bc.episodes / 1000, bc.eval_success, marker='o', color=COLORS['BC-100demos'], label='behaviour cloning (x = 1000 gradient steps)')
for name, c in (('Residual0.1', '#D55E00'), ('Residual0.2', '#0072B2')):
    p = pd.read_csv(os.path.join(ROOT, 'results', 'NeedlePick', 'pilots', name, 'progress.csv'))
    ax2.plot(10 + p.env_steps / 1000, p.eval_success, marker='s', color=c,
             label=f'residual RL {name[-3:]}: 10k warm-up, then x = 10 + env steps / 1000')
ax2.set_ylim(-0.03, 1.05)
ax2.set_xlabel('thousands of steps')
ax2.set_ylabel('evaluation success')
ax2.set_title('Imitation reaches 60-80%; RL fine-tuning dips')
ax2.legend(fontsize=9, loc='upper left')
save(fig, 'faq_pick_journey')

# 6. architecture -------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(15, 5.8))
ax.set_xlim(0, 15)
ax.set_ylim(0, 6.2)
ax.axis('off')


def box(x, y, w, h, text, fc, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12', fc=fc, ec='#333', lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=11, weight='bold' if bold else 'normal')


def arrow(x1, y1, x2, y2, text='', dy=0.2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=16, lw=1.6, color='#333'))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, text, ha='center', fontsize=9.5)


box(0.2, 2.4, 2.6, 1.5, 'SurRoL NeedlePick\nda Vinci PSM, PyBullet\nsparse reward', '#e8f1fa', True)
box(3.8, 4.3, 3.2, 1.4, '1. Imitation warm-up\n100 scripted demos\nbehaviour cloning', '#fff3c4', True)
box(3.8, 2.3, 3.2, 1.6, '2. Policy\nfrozen BC base\n+ beta x residual r(s, g)', '#fde3cf', True)
box(8.2, 4.3, 3.2, 1.4, 'Twin critics (TD3)\nclipped double-Q\ntarget smoothing', '#d9f0e3', True)
box(8.2, 0.3, 3.2, 1.6, 'Replay buffer\nHER "future" relabelling\n(80% of samples)', '#ede1f3', True)
box(11.9, 2.3, 2.9, 1.6, 'Demo buffer\nalso trains\nthe critic', '#fff3c4')
arrow(2.8, 3.4, 3.8, 3.1, 's, g')
arrow(3.8, 2.5, 2.8, 2.6, 'a', dy=-0.35)
arrow(5.4, 4.3, 5.4, 3.9)
arrow(1.5, 2.4, 8.2, 1.1, 'episodes')
arrow(9.8, 1.9, 9.8, 4.3, 'batches')
arrow(13.3, 3.9, 11.4, 4.8)
arrow(8.2, 4.8, 7.0, 3.4, 'dQ/da')
ax.text(7.5, 6.0, 'Everything except the simulator is implemented from scratch in PyTorch (surgrl/)', ha='center', fontsize=11.5, style='italic')
save(fig, 'faq_architecture')
