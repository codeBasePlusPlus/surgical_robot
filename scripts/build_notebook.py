"""Build surgical_rl.ipynb from the cell definitions below (keeps the notebook reproducible and diff-able).

Usage (from `surgical/`):
    .venv/bin/python scripts/build_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace surgical_rl.ipynb
"""
import os
import textwrap

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip()))


# =============================================================================================== title
md(r"""
# Learning to pick up a surgical needle

### Goal-conditioned TD3 with hindsight relabelling and Q-filtered demonstrations on a simulated da Vinci Research Kit

**CM500336 Reinforcement Learning, CW2 group project. Working notebook and results.**

This notebook has every experiment, figure and number for the project. Sections follow the required
report structure (Problem definition, Background, Method, Results, Discussion, Future work), so each
part can move into the LaTeX report with little change. Figures are also saved as vector PDFs in
`figures/` for the report.

| | |
|---|---|
| **Problem** | Autonomous needle picking with the Patient Side Manipulator (PSM) of the da Vinci Research Kit (dVRK), simulated in SurRoL (Xu et al., 2021), ported by us to Python 3.11 and Gymnasium |
| **Why it is hard** | Continuous 22-D state, 5-D action, sparse binary reward, 5 mm success tolerance, contact-rich grasping; a random policy never succeeds |
| **Our method** | TD3 (Fujimoto, van Hoof and Meger, 2018) + Hindsight Experience Replay (Andrychowicz et al., 2017) + 100 scripted demonstrations with a Q-filtered behaviour-cloning loss (Nair et al., 2018), all implemented from scratch in PyTorch |
| **Evaluation** | 5 seeds, 100 held-out test episodes per run, interquartile mean with stratified bootstrap 95% CIs and probability of improvement (Agarwal et al., 2021), robustness to sensor and actuator noise |
""")

code(r"""
# ---- setup: run from the `surgical/` folder with the project venv (.venv, Python 3.11) ----
import os, sys, json, glob, warnings
ROOT = os.path.abspath('.')
sys.path.insert(0, ROOT)
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from IPython.display import display, Markdown

from surgrl import viz, stats
from surgrl.viz import COLORS, LABELS, savefig, load_progress, curve_band
viz.set_style()
pd.set_option('display.precision', 3)

TASKS = ['NeedleReach', 'NeedlePick', 'GauzeRetrieve', 'PegTransfer']
OURS = 'TD3+HER+Demo100+QF-BC+WarmUp'
RES = os.path.join(ROOT, 'results')

def final_eval(task):
    f = os.path.join(RES, task, 'final_eval.csv')
    return pd.read_csv(f) if os.path.exists(f) else pd.DataFrame()

def per_run_success(task):
    # One success rate per (method, seed) from the 100 held-out test episodes.
    fe = final_eval(task)
    return fe.groupby(['tag', 'seed']).success.mean().reset_index() if len(fe) else fe

print('Python', sys.version.split()[0], '| results found for:', [t for t in TASKS if len(final_eval(t))])
""")

md(r"""
## Headline results

Success rate on **100 held-out test episodes per trained run** (seeds 20 000–20 099, never seen in
training). The aggregate over seeds is the **interquartile mean (IQM)** with a **95% stratified
bootstrap confidence interval**, following Agarwal et al. (2021).
""")

code(r"""
rows = []
for task in TASKS:
    pr = per_run_success(task)
    if pr.empty:
        continue
    for tag, g in pr.groupby('tag'):
        est, lo, hi = stats.bootstrap_ci(g.success.values)
        rows.append(dict(Task=task, Method=LABELS.get(tag, tag), Runs=len(g),
                         **{'IQM success': est, '95% CI': f'[{lo:.2f}, {hi:.2f}]'}))
headline = pd.DataFrame(rows).sort_values(['Task', 'IQM success'], ascending=[True, False])
display(headline.style.hide(axis='index').format({'IQM success': '{:.2f}'})
        .background_gradient(subset=['IQM success'], cmap='Greens', vmin=0, vmax=1))
""")

# ================================================================================ 1. problem definition
md(r"""
---
## 1. Problem definition

### 1.1 Setting

The da Vinci Research Kit (Kazanzides et al., 2014) is an open research platform built from
retired da Vinci surgical robots. Its **Patient Side Manipulator (PSM)** holds a wristed laparoscopic
instrument that enters the body through a small incision. Its kinematics are built around a
**remote centre of motion (RCM)**: the instrument pivots about the incision point, so the tool tip
moves in a cone around the port. That makes Cartesian control of the tip a non-trivial inverse
kinematics problem. Automating sub-tasks such as needle handling is an active research goal for
reducing surgeon workload (Yang et al., 2017; Attanasio et al., 2021).

We use **SurRoL** (Xu et al., 2021), an open-source, dVRK-compatible PyBullet simulator. Its robot
models match the real PSM's kinematics and joint limits, and its control interface follows the dVRK
API, so policies are in principle transferable to real hardware. SurRoL targets Python 3.7 and the
obsolete `gym 0.15`. **We ported it to Python 3.11 and Gymnasium** without changing its physics,
robot or reward code (Appendix A). Our main task is **NeedlePick**. **NeedleReach** is a stepping
stone, and **GauzeRetrieve** and **PegTransfer** test whether the method generalises.
""")

code(r"""
fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
titles = {'NeedleReach': 'NeedleReach: touch above the needle',
          'NeedlePick': 'NeedlePick: grasp and lift the needle',
          'GauzeRetrieve': 'GauzeRetrieve: pick and place gauze',
          'PegTransfer': 'PegTransfer: move block to a peg'}
for ax, t in zip(axes, TASKS):
    f = os.path.join(ROOT, 'figures', 'scenes', f'{t}_scene.npy')
    if os.path.exists(f):
        img = np.load(f)
        ax.imshow(img[60:420, 110:560])
    ax.set_title(titles[t], fontsize=12)
    ax.axis('off')
fig.suptitle('The four SurRoL tasks (PyBullet render of the start state; the red sphere is the goal)', fontsize=13)
savefig(fig, 'fig01_tasks'); plt.show()
""")

md(r"""
### 1.2 The NeedlePick MDP

Every task is a goal-conditioned, finite-horizon MDP $(\mathcal S, \mathcal G, \mathcal A, p, r, \gamma, T)$,
with one 50-step episode per sampled goal. All quantities below are read directly from the SurRoL
source code. Simulation geometry is scaled ×5 for stable contact physics, so *1 cm real = 0.05 sim units*.

| Element | NeedlePick definition |
|---|---|
| **State** $s\in\mathbb R^{19}$ | tool-tip position (3) and orientation (3, Euler), jaw angle (1), needle position (3), needle position relative to the tip (3), needle grasp-point position (3) and orientation (3) |
| **Goal** $g\in\mathbb R^{3}$ | target position for the needle's grasp point, sampled above the tray: $x,y \sim \mathcal N(\text{centre}, 5\,\text{cm})$, fixed height |
| **Achieved goal** | current position of the needle's grasp point |
| **Action** $a\in[-1,1]^5$ | $(\Delta x, \Delta y, \Delta z)$ of the tip, scaled to at most 1 cm (real) per step; $\Delta$yaw up to 30°; jaw command (negative = close, positive = open to 40°) |
| **Transition** $p$ | target tip pose → clipped to the workspace → PSM inverse kinematics under the RCM constraint → joint position control → **0.2 s of physics (48 PyBullet sub-steps at 240 Hz)**. The needle is grasped through frictional contact with both jaws and held by a weld constraint once lifted; it drops when contact is lost. Needle position (±5 cm) and yaw (±90°) are random at every reset |
| **Reward** | sparse: $r = 0$ if $\lVert g_{\text{achieved}} - g\rVert < 5\,\text{mm}$ (real), else $-1$ |
| **Horizon, discount** | $T = 50$ steps (10 s simulated), $\gamma = 0.98$. Episodes end only by time limit, so we bootstrap through the final step (Pardo et al., 2018) |

**NeedleReach** uses the same robot with the jaw locked and no yaw: the state is the 7-D tip pose plus
jaw, the achieved goal is the tip position, and the goal is 5 mm above the needle. **GauzeRetrieve**
is like NeedlePick with a soft-looking gauze pad and a 5-step expert. **PegTransfer** asks the agent
to lift one of four blocks off a peg board and drop it onto a target peg. Its success test is
separate: xy within 5 mm and height within 4 mm.
""")

code(r"""
spec = pd.DataFrame([
    dict(Task='NeedleReach',   state=7,  goal=3, action='5 (3 used)', gripper='locked', contact='none',            expert_waypoints=1),
    dict(Task='NeedlePick',    state=19, goal=3, action=5,            gripper='active', contact='grasp + lift',    expert_waypoints=4),
    dict(Task='GauzeRetrieve', state=19, goal=3, action='5 (4 used)', gripper='active', contact='grasp + carry',   expert_waypoints=5),
    dict(Task='PegTransfer',   state=19, goal=3, action=5,            gripper='active', contact='grasp + place',   expert_waypoints=5),
]).set_index('Task')
display(spec)
""")

md(r"""
### 1.3 Why this problem is hard, and why tabular methods cannot solve it

**1. The state and action spaces are continuous.** A tabular method needs a finite table
$Q(s,g,a)$. Even a coarse grid of $b$ bins per dimension over NeedlePick's 22 state-and-goal
dimensions and 5 action dimensions gives $b^{27}$ entries. That is $10^{27}$ entries at $b = 10$. At 4 bytes per entry, that is roughly
ten thousand times all the data stored in the world (about 150 zettabytes). The grid is also too
coarse to be useful: with 10 bins, each cell is about 1 cm wide, but success needs **5 mm**. An exact
state is never visited twice, so a learner needs **generalisation** across states and goals, which
means function approximation (Sutton and Barto, 2018, ch. 9).

**2. The reward is sparse.** The agent gets $-1$ on every step until the needle is within 5 mm of a
goal hanging in mid-air. To reach it, a policy must line up with a needle of random pose, close the
jaws at the right moment, lift without dropping it, and carry it to the goal, all within 50 steps.
The next figure measures this directly: over 100 random-policy episodes, how close does the needle
(or tip) **ever** get to the goal?
""")

code(r"""
diff = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, 'difficulty', '*.csv')))])
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
order = [t for t in TASKS if t in diff.task.unique()]
for i, t in enumerate(order):
    for pol, col, off in (('random', COLORS['Random'], -0.17), ('expert', COLORS['Scripted expert'], 0.17)):
        d = diff[(diff.task == t) & (diff.policy == pol)].min_dist_over_thr.values
        y = i + off + np.random.default_rng(i).uniform(-0.09, 0.09, len(d))
        ax1.scatter(np.maximum(d, 0.05), y, s=14, color=col, alpha=0.7, label=('Random policy' if pol == 'random' else 'Scripted expert') if i == 0 else None)
ax1.axvline(1.0, color='#D55E00', lw=2, ls='--', label='success threshold')
ax1.set_xscale('log'); ax1.set_yticks(range(len(order))); ax1.set_yticklabels(order)
ax1.set_xlabel('closest approach to the goal during the episode  (multiples of the success threshold, log scale)')
ax1.set_title('Random exploration almost never comes near the goal'); ax1.legend(loc='lower right')

summ = diff.groupby(['task', 'policy']).agg(success=('final_success', 'mean'),
                                           within=('min_dist_over_thr', lambda x: (x < 1).mean())).unstack()
x = np.arange(len(order)); w = 0.38
ax2.bar(x - w/2, summ.loc[order, ('within', 'random')], w, color=COLORS['Random'], label='Random: ever within threshold')
ax2.bar(x + w/2, summ.loc[order, ('success', 'expert')], w, color=COLORS['Scripted expert'], label='Expert: final success')
for xi, v in zip(x - w/2, summ.loc[order, ('within', 'random')]):
    ax2.text(xi, v + 0.02, f'{v:.0%}', ha='center', fontsize=11)
ax2.set_xticks(x); ax2.set_xticklabels(order, rotation=12); ax2.set_ylim(0, 1.12); ax2.set_ylabel('fraction of 100 episodes')
ax2.set_title('A reward signal is (almost) never observed'); ax2.legend(loc='center right', fontsize=9.5)
savefig(fig, 'fig02_difficulty'); plt.show()
display(summ.round(3))
""")

code(r"""
# Size of a tabular Q-function under uniform discretisation (state + goal + action dimensions)
dims = {'NeedleReach': 7 + 3 + 3, 'NeedlePick': 19 + 3 + 5, 'GauzeRetrieve': 19 + 3 + 4, 'PegTransfer': 19 + 3 + 5}
bins = np.array([3, 5, 10, 20])
fig, ax = plt.subplots(figsize=(9.5, 4))
for t, d in dims.items():
    ax.plot(bins, d * np.log10(bins), marker='o', label=f'{t} ({d} dims)', color=plt.cm.viridis(list(dims).index(t) / 4))
ax.axhline(np.log10(16e9 / 4), color='grey', ls=':', lw=1.5); ax.text(3.1, np.log10(16e9 / 4) + 0.8, 'entries that fit in 16 GB of RAM', fontsize=9.5, color='grey')
ax.axhline(np.log10(1.5e23 / 4), color='k', ls='--', lw=1.5); ax.text(3.1, np.log10(1.5e23 / 4) + 0.8, "all the world's stored data (~150 ZB) / 4 bytes", fontsize=9.5)
ax.set_xlabel('bins per dimension'); ax.set_ylabel('log10( number of Q-table entries )')
ax.set_title('Tabular Q-functions explode combinatorially'); ax.legend(fontsize=9.5, loc='upper left')
savefig(fig, 'fig03_tabular_size'); plt.show()
""")

md(r"""
**3. Credit assignment over many steps, with a discontinuous grasp.** The scripted expert needs
about 40 of the 50 available steps to approach, align its yaw with the needle, close the jaws and
lift, so there is very little slack for mistakes. Lifting only
pays off if the jaws closed on the needle several steps earlier, and a slightly wrong yaw or height
makes the needle slip out of the jaws. That leaves a narrow corridor of successful behaviour inside
a large continuous space.

**4. Precision.** 5 mm at the scale of the workspace (10 × 10 × 7 cm) is a target smaller than 1% of
the volume, under joint-limit and RCM constraints.

**The scripted expert.** SurRoL includes a waypoint controller for each task. It reads the needle's
pose (privileged information), moves above the grasp point, descends, closes the jaws and carries
the needle to the goal. We use it in two ways: as an **upper-bound baseline**, and as a **source of
100 demonstrations** for our method. The film strip shows one expert episode.
""")

code(r"""
fr = np.load(os.path.join(ROOT, 'figures', 'scenes', 'NeedlePick_expert_frames.npy'))
idx = [0, 1, 2, 3, 4, 6]
fig, axes = plt.subplots(1, len(idx), figsize=(17, 2.9))
for ax, i in zip(axes, idx):
    ax.imshow(fr[i][40:320, 70:420]); ax.axis('off'); ax.set_title(f't = {5 * i} steps ({i:.0f} s)', fontsize=11)
fig.suptitle('Scripted expert on NeedlePick: approach, align, descend, grasp, lift to the goal (red)', fontsize=13)
savefig(fig, 'fig04_expert_filmstrip'); plt.show()
""")

# ================================================================================ 2. background
md(r"""
---
## 2. Background

### 2.1 Candidate methods

| Family | Representative methods | Fit for continuous, sparse-reward, goal-conditioned manipulation |
|---|---|---|
| Value-based, discrete actions | DQN (Mnih et al., 2015), Double/Dueling/Rainbow | Needs a discretised 5-D action space ($k^5$ outputs) and loses fine control. Sample-efficient replay, but no native continuous control. **Rejected.** |
| On-policy policy gradient | REINFORCE (Williams, 1992), PPO (Schulman et al., 2017) | Handles continuous actions and is stable, but cannot reuse old data or relabel goals; every update needs fresh episodes. With sparse reward, most batches have zero gradient signal. **Poor sample efficiency here.** |
| Off-policy deterministic actor-critic | DPG (Silver et al., 2014), **DDPG** (Lillicrap et al., 2016), **TD3** (Fujimoto, van Hoof and Meger, 2018) | Continuous actions plus replay. Off-policy, so it can learn from **relabelled** and **demonstration** data. DDPG overestimates Q-values; TD3 fixes this with clipped double-Q, target smoothing and delayed updates. **Chosen backbone.** |
| Off-policy stochastic actor-critic | SAC (Haarnoja et al., 2018) | Strong general-purpose alternative with entropy-driven exploration. Entropy bonuses do not solve needle-in-a-haystack sparse rewards by themselves, and SAC has more hyper-parameters (temperature). A natural next comparison (Section 6). |
| Goal relabelling | **HER** (Andrychowicz et al., 2017), UVFA (Schaul et al., 2015) | Turns every failed episode into successes for the goals actually reached, making the sparse reward dense *in goal space*. Requires an off-policy learner. **Chosen.** |
| Learning from demonstrations | BC, DDPGfD (Vecerik et al., 2017), **DDPG + BC + Q-filter** (Nair et al., 2018), DQfD (Hester et al., 2018), DEX (Huang et al., 2023) | Demonstrations solve the *exploration* problem of finding the grasp. Plain behaviour cloning (BC) cannot exceed its teacher and suffers compounding errors; the Q-filter keeps the BC term only where the demonstrator is still better than the policy. **Chosen.** |

### 2.2 Existing results on this problem

- **Fetch robotics benchmark** (Plappert et al., 2018). DDPG + HER solves reach, push and
  pick-and-place on the Fetch arm. Without HER, DDPG fails on everything except reaching. Our
  NeedleReach/NeedlePick tasks are surgical counterparts of FetchReach/FetchPickAndPlace with smaller
  tolerances and RCM kinematics.
- **SurRoL** (Xu et al., 2021). The authors report DDPG, DDPG + HER and demonstration-based baselines
  (Baselines/TensorFlow 1). HER is needed for most PSM tasks, and demonstrations help the
  grasping tasks.
- **Demonstration-guided RL for surgical robots** (Huang et al., 2023, DEX). On SurRoL, methods
  that use demonstrations clearly beat pure RL on NeedlePick and PegTransfer, and pure DDPG + HER
  learns slowly or not at all on the harder tasks.
- **Other surgical simulators.** dVRL (Richter, Orosco and Yip, 2019), LapGym (Scheikl et al., 2023)
  and ORBIT-Surgical (Yu et al., 2024) confirm that sparse-reward surgical manipulation is a
  standard but open benchmark. LapGym and ORBIT-Surgical need heavy GPU simulation, which is why we
  use SurRoL.

**Gap we address.** We compare the design choices (DDPG vs TD3, with or without HER, demonstrations
with and without the Q-filter, BC alone) **one ingredient at a time**, with 5 seeds and
interval-estimate statistics. Many published comparisons use a single seed or point estimates, which
Henderson et al. (2018) and Agarwal et al. (2021) show can reverse conclusions.
""")

# ================================================================================ 3. method
md(r"""
---
## 3. Method

### 3.1 The agent in one picture
""")

code(r"""
fig, ax = plt.subplots(figsize=(15, 6.2)); ax.set_xlim(0, 15); ax.set_ylim(0, 6.6); ax.axis('off')
def box(x, y, w, h, text, fc, ec='#333', fs=11, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12', fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal', wrap=True)
def arrow(x1, y1, x2, y2, text='', c='#333', ls='-', off=(0, 0.15)):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=16, lw=1.6, color=c, linestyle=ls))
    if text: ax.text((x1 + x2) / 2 + off[0], (y1 + y2) / 2 + off[1], text, ha='center', fontsize=9.5, color=c)
box(0.2, 2.5, 2.6, 1.6, 'SurRoL NeedlePick\n(dVRK PSM, PyBullet)\nsparse reward', '#e8f1fa', bold=True)
box(4.0, 4.6, 2.9, 1.3, 'Normalisers\nrunning mean / std of s, g', '#f3f3f3')
box(4.0, 2.55, 2.9, 1.5, 'Actor  μθ(s, g)\n3×256 ReLU, tanh\n+ Gaussian / ε-random\nexploration', '#fde3cf', bold=True)
box(8.2, 4.4, 3.0, 1.6, 'Twin critics\nQφ1, Qφ2 (s, g, a)\nclipped double-Q target\n+ target smoothing', '#d9f0e3', bold=True)
box(8.2, 0.25, 3.0, 1.75, 'Agent replay buffer\nwhole episodes\nHER "future" relabelling\n(80% of samples)', '#ede1f3')
box(11.9, 0.25, 2.9, 1.75, 'Demo buffer\n100 scripted episodes\nalso HER-relabelled', '#fff3c4')
box(11.9, 4.4, 2.9, 1.6, 'Q-filtered BC\nclone demo action only if\nQ(s, g, a_demo) > Q(s, g, μ(s, g))', '#fde3cf')
arrow(2.8, 3.6, 4.0, 3.3, 'obs s, goal g', off=(0, 0.25))
arrow(5.45, 2.55, 2.0, 2.45, 'action a ∈ [-1,1]⁵', off=(0.3, -0.45))
arrow(1.5, 2.5, 8.2, 1.1, 'episode (s, a, achieved g)', off=(0.5, -0.5))
arrow(5.45, 4.6, 5.45, 4.05)
arrow(9.7, 2.0, 9.7, 4.4, '256 agent samples', off=(-1.15, 0))
arrow(13.35, 2.0, 10.9, 4.4, '64 demo samples', off=(0.75, -0.2))
arrow(13.35, 2.0, 13.35, 4.4)
arrow(8.2, 5.0, 6.9, 3.6, '∇a Q (policy gradient)', c='#D55E00', off=(-0.2, 0.35))
arrow(11.9, 5.2, 6.9, 3.9, '', c='#D55E00', ls='--')
ax.text(7.5, 6.35, 'Every component in colour is implemented from scratch in PyTorch (surgrl/)', ha='center', fontsize=11.5, style='italic')
savefig(fig, 'fig05_architecture'); plt.show()
""")

md(r"""
### 3.2 How each ingredient works, and why we chose it

**Deterministic actor-critic (DDPG → TD3).** The critic $Q_\phi(s,g,a)$ is trained with a
semi-gradient TD update toward
$y = r + \gamma\, Q_{\phi'}(s', g, \mu_{\theta'}(s', g))$ using target networks (Polyak-averaged, $\tau = 0.005$),
the same stabilisers as DQN (Mnih et al., 2015). The actor follows the deterministic policy gradient
$\nabla_\theta J \approx \mathbb E[\nabla_a Q_\phi(s,g,a)|_{a=\mu_\theta(s,g)} \nabla_\theta \mu_\theta(s,g)]$
(Silver et al., 2014). It moves the action uphill on the critic, which is how continuous actions
avoid DQN's $\max_a$. **TD3** adds three fixes to DDPG's overestimation bias (Fujimoto, van Hoof and
Meger, 2018):
1. **clipped double-Q**: the target uses $\min(Q_{\phi'_1}, Q_{\phi'_2})$;
2. **target-policy smoothing**: clipped Gaussian noise on $\mu_{\theta'}(s')$, so sharp, wrong Q peaks cannot be exploited;
3. **delayed actor updates**: the actor and targets update every 2 critic steps.

Overestimation is especially harmful with sparse rewards, where every true value is $\le 0$. We also
clip targets to the feasible range $[-1/(1-\gamma), 0] = [-50, 0]$.

**Hindsight Experience Replay.** Each episode is stored whole. When a transition is sampled, with
probability $1 - 1/(1+k) = 0.8$ ($k = 4$) its goal is replaced by the achieved goal from a random
*later* step of the same episode, and the reward is recomputed with the task's own reward function.
A failed attempt to put the needle at $g$ becomes a successful demonstration of putting it where it
actually ended up. This is valid because the dynamics do not depend on $g$, so
$(s, a, s')$ is a correct transition for every goal and only $r$ changes. It is also valid only for
**off-policy** learners, which is a key reason for using TD3 rather than PPO.

**Demonstrations with a Q-filter.** HER makes the critic learn, but on NeedlePick the needle only
moves once it has been grasped, so the achieved goal of a random episode never changes and HER
has nothing to relabel. We collect **100 scripted-expert episodes** (5 000 transitions, about 4
minutes of simulation), keep them in a separate buffer, and add 64 demo samples to every 256-sample
batch. The demo samples train the critic like any other data. They also add a behaviour-cloning
term to the actor loss, **but only where the critic thinks the demonstrator's action is better than
the actor's** (Nair et al., 2018):

$$\mathcal L_\mu = -\mathbb E\big[Q_{\phi_1}(s,g,\mu_\theta(s,g))\big] + \lambda_a\,\mathbb E\big[\lVert\mu_\theta\rVert^2\big]
+ \lambda_{BC}\, \frac{1}{N_D}\sum_{i\in D} \mathbb 1\big[Q_{\phi_1}(s_i,g_i,a_i) > Q_{\phi_1}(s_i,g_i,\mu_\theta(s_i,g_i))\big]\,\lVert \mu_\theta(s_i,g_i) - a_i\rVert^2 .$$

Early on, the expert is better almost everywhere and the actor imitates it. As the critic learns
that the policy matches or beats the expert, the filter switches imitation off and pure RL takes
over. That lets the agent **exceed** its teacher, which plain BC cannot do. We use $\lambda_{BC} = 8$,
following Nair et al.'s ratio of BC to Q weight ($0.0078/0.001$).

**Why this combination.** Each ingredient fixes a specific, measurable failure:
- TD3 fixes value overestimation.
- HER fixes the sparse reward *in goal space*.
- Demonstrations fix the *exploration* bottleneck of discovering the grasp.
- The Q-filter fixes BC's inability to improve on the teacher.

Section 4 removes each one in turn. The method goes beyond the unit's content: the unit covers DQN,
REINFORCE and DDPG, but not TD3, hindsight relabelling, learning from demonstrations or Q-filtering.
""")

md(r"""
### 3.3 Algorithm

```
collect 100 scripted-expert episodes → demo buffer D_demo;  update normalisers
initialise actor μθ, critics Qφ1, Qφ2, targets θ' ← θ, φ' ← φ
for episode = 1, 2, …:
    roll out 50 steps with a = clip(μθ(s,g) + N(0, 0.2²)), or a uniform action with prob 0.3
    store the episode in D_agent;  update normalisers with its states and (desired + achieved) goals
    repeat 40 times:
        B  ← 256 samples from D_agent,  B_D ← 64 samples from D_demo     (both HER-relabelled, p = 0.8)
        y  ← clip( r + γ · min_j Qφ'j(s', g, clip(μθ'(s',g) + clip(N(0, 0.2²), ±0.5), ±1)),  −50, 0 )
        φ  ← φ − α ∇φ Σ_j (Qφj(s,g,a) − y)²                       on B ∪ B_D
        every 2nd step:
            θ  ← θ − α ∇θ [ −Qφ1(s,g,μθ) + λa‖μθ‖² + λBC · Q-filtered BC on B_D ]
            θ' ← τθ + (1−τ)θ',  φ' ← τφ + (1−τ)φ'
```
""")

code(r"""
cfg_path = sorted(glob.glob(os.path.join(RES, 'NeedlePick', OURS, 'seed0', 'config.json')))
cfg = json.load(open(cfg_path[0])) if cfg_path else {}
hp = pd.DataFrame([
    ('Discount γ', cfg.get('gamma', 0.98), 'Plappert et al. (2018)'),
    ('Actor / critic learning rate (Adam)', cfg.get('lr', 1e-3), 'Plappert et al. (2018)'),
    ('Network', '3 × 256 ReLU (actor: tanh output)', 'Plappert et al. (2018)'),
    ('Batch: agent + demo samples', f"{cfg.get('batch', 256)} + {cfg.get('demo_batch', 64)}", 'Nair et al. (2018): 1024 + 128'),
    ('Gradient steps per episode (50 env steps)', cfg.get('updates_per_episode', 40), 'HER baselines'),
    ('Target update τ / policy delay', f"{cfg.get('tau', 0.005)} / 2", 'Fujimoto et al. (2018)'),
    ('Target smoothing noise σ / clip', '0.2 / 0.5', 'Fujimoto et al. (2018)'),
    ('Exploration: Gaussian σ / random-action prob.', f"{cfg.get('noise', 0.2)} / {cfg.get('random_eps', 0.3)}", 'Plappert et al. (2018)'),
    ('HER strategy, k', f"future, {cfg.get('her_k', 4)}", 'Andrychowicz et al. (2017)'),
    ('Demonstrations', f"{cfg.get('demos', 100)} episodes (5 000 transitions)", 'scripted SurRoL expert'),
    ('BC weight λ_BC / action L2 λ_a', f"{cfg.get('lambda_bc', 8.0)} / 1.0", 'Nair et al. (2018) ratio / HER baselines'),
    ('Environment steps per run (NeedlePick)', cfg.get('steps', 40000), 'compute budget: 8 CPU cores'),
], columns=['Hyper-parameter', 'Value', 'Source']).set_index('Hyper-parameter')
display(hp)
""")

md(r"""
### 3.4 Why HER matters: a measured illustration

Take the random-policy episodes from NeedleReach and NeedlePick and ask what fraction of sampled
transitions carry a **non-negative (informative) reward** with and without hindsight relabelling.
The calculation uses the actual replay buffer code.
""")

code(r"""
from surgrl.replay import HERBuffer
def informative_fraction(task, p_her_on):
    tr = np.load(os.path.join(RES, task, 'trajectories.npy'), allow_pickle=True).item()['random']
    T = tr[0]['actions'].shape[0]; dims = dict(obs=tr[0]['obs'].shape[1], goal=3, act=5)
    thr = 0.025
    rf = lambda ag, g: -(np.linalg.norm(ag - g, axis=-1) >= thr).astype(np.float32)
    buf = HERBuffer(dims, T, len(tr), rf, use_her=p_her_on, rng=np.random.default_rng(0))
    for e in tr:
        buf.store_episode(dict(obs=e['obs'], ag=e['ag'], g=np.repeat(e['goal'][None], T, 0), actions=e['actions']))
    b = buf.sample(20000)
    return (b['rewards'] == 0).mean()
res = {t: (informative_fraction(t, False), informative_fraction(t, True)) for t in ['NeedleReach', 'NeedlePick']
       if os.path.exists(os.path.join(RES, t, 'trajectories.npy'))}
fig, ax = plt.subplots(figsize=(8.5, 3.6))
x = np.arange(len(res)); w = 0.36
ax.bar(x - w/2, [v[0] for v in res.values()], w, color=COLORS['Random'], label='original goals')
ax.bar(x + w/2, [v[1] for v in res.values()], w, color=COLORS['TD3+HER'], label='with HER relabelling (k = 4)')
for i, (a, b) in enumerate(res.values()):
    ax.text(i - w/2, a + 0.01, f'{a:.1%}', ha='center'); ax.text(i + w/2, b + 0.01, f'{b:.1%}', ha='center')
ax.set_xticks(x); ax.set_xticklabels(list(res)); ax.set_ylabel('fraction of sampled transitions\nwith reward 0 (success)')
ax.set_title('HER creates learning signal from failed episodes'); ax.legend()
savefig(fig, 'fig06_her_signal'); plt.show()
""")

md(r"""
The NeedlePick bar shows the limit of HER. With random actions the needle never moves, so the
"achieved" goal is a needle lying on the tray. HER does create rewards there, but they teach
*"leave the needle where it is"*, not grasping. This is the motivation for demonstrations.
""")

# ================================================================================ 4. results
md(r"""
---
## 4. Results

**Protocol.**
- Every learning curve uses 10 deterministic evaluation episodes (no exploration noise, fixed seeds
  10 000+), recorded every 1 000 (NeedleReach) or 2 000 (others) environment steps.
- Bands are 95% Student-t confidence intervals across seeds.
- Final scores use **100 held-out test episodes** per run (seeds 20 000+).
- Demonstrations come from seeds 50 000+, so test needles and goals were never demonstrated.
- Baselines: **random policy** (lower bound), **scripted expert** (upper reference, which uses
  privileged needle-pose information), and **behaviour cloning** on the same 100 demonstrations
  (does RL add anything over imitation?).

### 4.1 NeedleReach: which ingredients does a sparse reward need?
""")

code(r"""
pr_reach = load_progress('NeedleReach')
tags = ['DDPG', 'TD3', 'DDPG+HER', 'TD3+HER']
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 4.6), gridspec_kw=dict(width_ratios=[1.6, 1]))
for t in tags:
    curve_band(ax1, pr_reach, t)
ax1.axhline(1.0, color=COLORS['Scripted expert'], ls='--', lw=1.4, label='Scripted expert (1.00)')
ax1.axhline(0.0, color=COLORS['Random'], ls=':', lw=1.6, label='Random policy (0.00)')
ax1.set_xlabel('environment steps (thousands)'); ax1.set_ylabel('evaluation success rate'); ax1.set_ylim(-0.03, 1.05)
ax1.set_title('NeedleReach learning curves (mean, 95% CI)'); ax1.legend(loc='center right')

pr = per_run_success('NeedleReach')
for i, t in enumerate(tags):
    v = pr[pr.tag == t].success.values
    if len(v) == 0: continue
    est, lo, hi = stats.bootstrap_ci(v)
    ax2.barh(i, est, color=COLORS[t], alpha=0.85); ax2.errorbar(est, i, xerr=[[est - lo], [hi - est]], color='k', capsize=5, lw=1.8)
    ax2.scatter(v, i + np.linspace(-0.2, 0.2, len(v)), color='k', s=14, zorder=3)
    ax2.text(1.03, i, f'{est:.2f}', va='center')
ax2.set_yticks(range(len(tags))); ax2.set_yticklabels([LABELS[t] for t in tags]); ax2.set_xlim(0, 1.15)
ax2.set_xlabel('IQM test success (100 episodes / run)'); ax2.set_title('Final performance, IQM + 95% bootstrap CI')
savefig(fig, 'fig07_reach'); plt.show()

eff = []
for t in tags:
    for s, g in pr_reach[pr_reach.tag == t].groupby('seed'):
        g = g.sort_values('env_steps'); eff.append(dict(method=t, seed=s, steps_to_80=stats.sample_efficiency(g.env_steps, g.eval_success, 0.8)))
eff = pd.DataFrame(eff)
display(eff.groupby('method').steps_to_80.agg(['median', 'min', 'max', lambda x: np.isfinite(x).mean()])
        .rename(columns={'<lambda_0>': 'fraction of seeds reaching 80%'}).loc[[t for t in tags if t in eff.method.unique()]])
""")

md(r"""
### 4.2 NeedlePick: main comparison

Five learning agents differ by one ingredient at a time, plus three non-RL reference lines.
""")

code(r"""
pr_pick = load_progress('NeedlePick')
pick_tags = [OURS, 'DDPG+HER+Demo100+QF-BC', 'TD3+HER+Demo100', 'TD3+Demo100+QF-BC', 'TD3+HER']
fe_pick = per_run_success('NeedlePick')
fig, ax = plt.subplots(figsize=(14.5, 5.6))
for t in pick_tags:
    curve_band(ax, pr_pick, t, lw=3.2 if t == OURS else 2.0)
def ref(tag, style):
    v = fe_pick[fe_pick.tag == tag].success.mean() if len(fe_pick) else np.nan
    if np.isfinite(v): ax.axhline(v, color=COLORS[tag], ls=style, lw=1.8, label=f'{LABELS[tag]} ({v:.2f})')
ref('Scripted expert', '--'); ref('BC-100demos', '-.'); ref('Random', ':')
ax.set_xlabel('environment steps (thousands), excluding the 5 000 demonstration steps'); ax.set_ylabel('evaluation success rate')
ax.set_ylim(-0.03, 1.05); ax.set_title('NeedlePick learning curves (mean over seeds, 95% CI)')
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0))
savefig(fig, 'fig08_pick_curves'); plt.show()
""")

code(r"""
order = ['Scripted expert', OURS, 'DDPG+HER+Demo100+QF-BC', 'TD3+HER+Demo100', 'TD3+Demo100+QF-BC', 'BC-100demos', 'TD3+HER', 'Random']
order = [t for t in order if t in set(fe_pick.tag)]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw=dict(width_ratios=[1.15, 1]))
summary = []
for i, t in enumerate(order):
    v = fe_pick[fe_pick.tag == t].success.values
    est, lo, hi = stats.bootstrap_ci(v)
    summary.append(dict(method=LABELS[t], runs=len(v), IQM=est, lo=lo, hi=hi, mean=v.mean()))
    ax1.plot([lo, hi], [i, i], color=COLORS[t], lw=9, alpha=0.45, solid_capstyle='round')
    ax1.plot(est, i, 'o', color=COLORS[t], ms=11, mec='k')
    if len(v) > 1: ax1.scatter(v, np.full(len(v), i + 0.28), color='k', s=12)
ax1.set_yticks(range(len(order))); ax1.set_yticklabels([LABELS[t] for t in order]); ax1.invert_yaxis()
ax1.set_xlim(-0.03, 1.03); ax1.set_xlabel('test success rate (IQM, 95% stratified bootstrap CI; dots = runs)')
ax1.set_title('NeedlePick final performance')

comp = [t for t in order if t not in (OURS, 'Scripted expert', 'Random')]
ours_v = fe_pick[fe_pick.tag == OURS].success.values
for i, t in enumerate(comp):
    p, lo, hi = stats.prob_improvement_ci(ours_v, fe_pick[fe_pick.tag == t].success.values)
    ax2.plot([lo, hi], [i, i], color=COLORS[t], lw=9, alpha=0.45, solid_capstyle='round'); ax2.plot(p, i, 'o', color=COLORS[t], ms=11, mec='k')
    ax2.text(1.02, i, f'{p:.2f}', va='center')
ax2.axvline(0.5, color='grey', ls='--'); ax2.set_xlim(0, 1.1)
ax2.set_yticks(range(len(comp))); ax2.set_yticklabels([LABELS[t] for t in comp]); ax2.invert_yaxis()
ax2.set_xlabel('P(ours > alternative)  (95% bootstrap CI)'); ax2.set_title('Probability of improvement of our method')
savefig(fig, 'fig09_pick_final'); plt.show()
display(pd.DataFrame(summary).set_index('method').round(3))
""")

code(r"""
# Performance profiles: fraction of runs whose test success exceeds tau (Agarwal et al., 2021)
taus = np.linspace(0, 1, 101)
fig, ax = plt.subplots(figsize=(9.5, 4.4))
for t in [x for x in order if x not in ('Scripted expert', 'Random')]:
    ax.plot(taus, stats.performance_profile(fe_pick[fe_pick.tag == t].success.values, taus), color=COLORS[t],
            lw=3 if t == OURS else 2, label=LABELS[t], drawstyle='steps-post')
ax.set_xlabel('success-rate threshold τ'); ax.set_ylabel('fraction of runs with success > τ')
ax.set_title('NeedlePick run-score distributions'); ax.legend(fontsize=9.5, loc='lower left')
savefig(fig, 'fig10_profiles'); plt.show()
""")

md(r"""
### 4.3 Inside training: what the critic and the Q-filter are doing
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
for t in [OURS, 'DDPG+HER+Demo100+QF-BC', 'TD3+HER+Demo100', 'TD3+HER']:
    curve_band(axes[0], pr_pick, t, metric='q_mean')
    curve_band(axes[1], pr_pick, t, metric='critic_loss')
for t in [OURS, 'DDPG+HER+Demo100+QF-BC', 'TD3+Demo100+QF-BC']:
    curve_band(axes[2], pr_pick, t, metric='qfilter_frac')
axes[0].set_title('Mean Q(s, g, a) on training batches'); axes[0].set_ylabel('Q'); axes[0].axhline(-50, color='grey', ls=':')
axes[1].set_title('Critic TD loss'); axes[1].set_yscale('log')
axes[2].set_title('Q-filter: fraction of demo samples still imitated'); axes[2].set_ylim(0, 1)
for a in axes: a.set_xlabel('environment steps (thousands)')
axes[0].legend(fontsize=8.5, loc='lower left'); axes[2].legend(fontsize=8.5, loc='upper right')
savefig(fig, 'fig11_diagnostics'); plt.show()
""")

md(r"""
The right-hand panel shows the Q-filter at work. It is the fraction of demonstration samples where
the critic still prefers the expert's action to the actor's own, and so where imitation stays
active. It falls as training progresses: the agent hands control from imitation to RL by itself,
without a hand-tuned schedule.
""")

md(r"""
### 4.4 Does the recipe transfer to other surgical tasks?
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 4.4))
for ax, task in zip(axes, ['GauzeRetrieve', 'PegTransfer']):
    prg = load_progress(task); fe = per_run_success(task)
    for t in [OURS, 'TD3+HER']:
        curve_band(ax, prg, t, lw=3 if t == OURS else 2)
    for tag, style in (('Scripted expert', '--'), ('Random', ':')):
        v = fe[fe.tag == tag].success.mean() if len(fe) else np.nan
        if np.isfinite(v): ax.axhline(v, color=COLORS[tag], ls=style, lw=1.6, label=f'{LABELS[tag]} ({v:.2f})')
    ax.set_title(task); ax.set_xlabel('environment steps (thousands)'); ax.set_ylim(-0.03, 1.05)
axes[0].set_ylabel('evaluation success rate'); axes[0].legend(fontsize=9.5, loc='center right')
savefig(fig, 'fig12_transfer'); plt.show()
""")

md(r"""
### 4.5 What did the agent learn? Behaviour before and after training
""")

code(r"""
fig = plt.figure(figsize=(17, 9))
for row, label in enumerate(['before', 'after']):
    files = sorted(glob.glob(os.path.join(ROOT, 'figures', 'frames', f'NeedlePick_{label}_ep0.npy')))
    if not files: continue
    fr = np.load(files[0]); idx = np.linspace(0, len(fr) - 1, 6).astype(int)
    for k, i in enumerate(idx):
        ax = fig.add_subplot(2, 6, row * 6 + k + 1); ax.imshow(fr[i][30:300, 50:430]); ax.axis('off')
        ax.set_title(f'{"Untrained" if label == "before" else "Trained (ours)"}, t = {5 * i}', fontsize=11)
fig.suptitle('Same held-out needle pose and goal: the untrained policy (top) and the trained policy (bottom)', fontsize=13)
savefig(fig, 'fig13_before_after'); plt.show()
""")

code(r"""
trp = os.path.join(RES, 'NeedlePick', 'trajectories.npy')
if os.path.exists(trp):
    tr = np.load(trp, allow_pickle=True).item()
    fig = plt.figure(figsize=(17, 5.2))
    ax = fig.add_subplot(1, 3, 1, projection='3d')
    styles = dict(random=(COLORS['Random'], 'Random'), before=('#7f7f7f', 'Untrained'),
                  oracle=(COLORS['Scripted expert'], 'Scripted expert'), after=(COLORS[OURS], 'Trained (ours)'))
    ep = 0
    for k, (c, lab) in styles.items():
        e = tr[k][ep]; ax.plot(*e['tip'].T, color=c, lw=2.4, label=lab)
        ax.scatter(*e['ag'][0], color='k', s=40, marker='s')
    ax.scatter(*tr['after'][ep]['goal'], color='red', s=120, marker='*', label='goal')
    ax.set_title('Tool-tip paths, one held-out episode'); ax.legend(fontsize=9, loc='upper left')
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
    ax2 = fig.add_subplot(1, 3, 2)
    for k, (c, lab) in styles.items():
        dist = np.array([np.linalg.norm(e['ag'] - e['goal'], axis=1) for e in tr[k]]) / 0.025
        m = dist.mean(0); ax2.plot(m, color=c, label=lab); ax2.fill_between(range(len(m)), dist.min(0), dist.max(0), color=c, alpha=0.12)
    ax2.axhline(1, color='#D55E00', ls='--', lw=1.5, label='success threshold'); ax2.set_yscale('log')
    ax2.set_xlabel('time step'); ax2.set_ylabel('needle-to-goal distance / threshold'); ax2.set_title('Distance to goal over the episode')
    ax2.legend(fontsize=9)
    ax3 = fig.add_subplot(1, 3, 3)
    for k in ('oracle', 'after'):
        c, lab = styles[k]
        jaw = np.array([e['jaw'] for e in tr[k]]); ax3.plot(np.rad2deg(jaw.mean(0)), color=c, label=lab)
        z = np.array([e['ag'][:, 2] for e in tr[k]]); ax3.plot((z.mean(0) - z.mean(0)[0]) * 200 * 4, color=c, ls='--')
    ax3.set_xlabel('time step'); ax3.set_title('Jaw angle (solid, deg) and needle lift (dashed, scaled)'); ax3.legend(fontsize=9)
    savefig(fig, 'fig14_behaviour'); plt.show()
""")

code(r"""
fe_raw = final_eval('NeedlePick')
if len(fe_raw):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.2))
    for t in ['Scripted expert', OURS, 'DDPG+HER+Demo100+QF-BC', 'BC-100demos']:
        d = fe_raw[(fe_raw.tag == t)]
        s = d.steps_to_success.dropna()
        if len(s): ax1.hist(s, bins=np.arange(0, 51, 2), alpha=0.55, color=COLORS[t], label=f'{LABELS[t]} (median {s.median():.0f})', density=True)
        ax2.hist(np.log10(d.final_dist_over_thr.clip(1e-2, 1e3)), bins=40, alpha=0.5, color=COLORS[t], label=LABELS[t], density=True)
    ax1.set_xlabel('steps until first success'); ax1.set_ylabel('density'); ax1.set_title('Speed: steps needed to succeed'); ax1.legend(fontsize=9)
    ax2.axvline(0, color='#D55E00', ls='--'); ax2.set_xlabel('log10( final distance / threshold )   (< 0 = success)')
    ax2.set_title('Precision: final distance to the goal'); ax2.legend(fontsize=9)
    savefig(fig, 'fig15_speed_precision'); plt.show()
""")

md(r"""
### 4.6 The learned value function

For NeedleReach the state is essentially the tip position. That lets us plot the trained critic's
value $V(s,g) = Q(s, g, \mu(s,g))$ over a horizontal slice of the workspace for one fixed goal. The
value should peak at the goal and fall off with the number of steps needed to get there: with
$\gamma = 0.98$ and a reward of $-1$ per step, $V \approx -(1-\gamma^{n})/(1-\gamma)$ for $n$ steps away.
""")

code(r"""
import torch
from surgrl.agent import GoalActorCritic
trr = os.path.join(RES, 'NeedleReach', 'trajectories.npy')
ck = sorted(glob.glob(os.path.join(RES, 'NeedleReach', 'TD3+HER', 'seed0', 'model_final.pt')))
if os.path.exists(trr) and ck:
    tr = np.load(trr, allow_pickle=True).item()
    d = torch.load(ck[0], weights_only=False); agent = GoalActorCritic(d['dims'], algo=d['algo']); agent.load_state_dict(d)
    e = tr['after'][1]; g = e['goal']; o0 = e['obs'][0]
    xs = np.linspace(g[0] - 0.3, g[0] + 0.3, 90); ys = np.linspace(g[1] - 0.3, g[1] + 0.3, 90)
    X, Y = np.meshgrid(xs, ys)
    O = np.repeat(o0[None], X.size, 0); O[:, 0] = X.ravel(); O[:, 1] = Y.ravel(); O[:, 2] = g[2] + 0.05
    V = agent.q_value(O, np.repeat(g[None], X.size, 0)).reshape(X.shape)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    cf = ax1.contourf(X, Y, V, levels=30, cmap='magma'); fig.colorbar(cf, ax=ax1, label='V(s, g)')
    ax1.plot(e['tip'][:, 0], e['tip'][:, 1], color='cyan', lw=2.5, marker='.', label='trained policy path')
    ax1.scatter(g[0], g[1], marker='*', s=300, color='lime', edgecolor='k', label='goal', zorder=5)
    ax1.set_xlabel('tip x'); ax1.set_ylabel('tip y'); ax1.set_title('Learned value over a workspace slice'); ax1.legend(loc='lower right')
    dist = np.sqrt((X - g[0]) ** 2 + (Y - g[1]) ** 2).ravel()
    ax2.scatter(dist / 0.05, V.ravel(), s=4, alpha=0.4, color=COLORS['TD3+HER'], label='critic V(s, g)')
    n = np.ceil(np.maximum(dist / 0.05, 0)); ideal = -(1 - 0.98 ** n) / (1 - 0.98)
    ax2.plot(np.sort(dist / 0.05), np.sort(ideal)[::-1], color='k', lw=2, label='ideal value: −(1−γⁿ)/(1−γ), n = steps at max speed')
    ax2.set_xlabel('horizontal distance to goal (in max-speed steps, 1 cm each)'); ax2.set_ylabel('value'); ax2.legend(fontsize=9.5)
    ax2.set_title('The critic has learned "steps-to-go"')
    savefig(fig, 'fig16_value'); plt.show()
""")

md(r"""
### 4.7 Robustness: would this survive a real robot?

Real dVRK arms have noisy kinematics and imperfect tracking. We degrade the trained policy's
**observations** (Gaussian noise added to the state and goal it sees, in multiples of the 5 mm
threshold) and **actions** (Gaussian noise on the command), and compare with the scripted expert
under the same noise. 30 test episodes per level and run.
""")

code(r"""
rb = os.path.join(RES, 'NeedlePick', 'robustness.csv')
if os.path.exists(rb):
    rob = pd.read_csv(rb)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.3))
    for ax, kind, xl in zip(axes, ['observation', 'action'], ['sensor noise std (× 5 mm threshold)', 'action noise std (actions in [−1, 1])']):
        for t, g in rob[rob.noise == kind].groupby('tag'):
            m = g.groupby('level').success.agg(['mean', 'min', 'max'])
            ax.plot(m.index, m['mean'], marker='o', color=COLORS.get(t), label=LABELS.get(t, t), lw=3 if t == OURS else 2)
            ax.fill_between(m.index, m['min'], m['max'], color=COLORS.get(t), alpha=0.15)
        ax.set_xlabel(xl); ax.set_ylim(-0.03, 1.05); ax.set_title(f'{kind.capitalize()} noise')
    axes[0].set_ylabel('test success rate'); axes[0].legend(fontsize=9.5)
    savefig(fig, 'fig17_robustness'); plt.show()
    display(rob.pivot_table(index=['noise', 'level'], columns='tag', values='success', aggfunc='mean').round(2))
""")

md(r"""
### 4.8 Compute
""")

code(r"""
rows = []
for task in TASKS:
    p = load_progress(task)
    if p.empty: continue
    last = p.sort_values('env_steps').groupby(['tag', 'seed']).tail(1)
    for t, g in last.groupby('tag'):
        rows.append(dict(task=task, method=t, runs=len(g), env_steps=int(g.env_steps.max()), minutes_per_run=g.wall_time.mean() / 60))
comp_df = pd.DataFrame(rows)
display(comp_df.round(1))
print(f"Total single-core compute: {(comp_df.runs * comp_df.minutes_per_run).sum() / 60:.1f} CPU-hours on an 8-core laptop CPU, no GPU.")
""")

# ================================================================================ 5-7
md(r"""
---
## 5. Discussion

The cell below writes the key findings directly from the result files, so the text always matches
the numbers. The interpretation follows it.
""")

code(r"""
def iqm_of(task, tag):
    pr = per_run_success(task); v = pr[pr.tag == tag].success.values if len(pr) else []
    return stats.bootstrap_ci(v) if len(v) else (np.nan, np.nan, np.nan)
lines = []
for task, tags_ in [('NeedleReach', ['DDPG', 'TD3', 'DDPG+HER', 'TD3+HER']),
                    ('NeedlePick', [OURS, 'DDPG+HER+Demo100+QF-BC', 'TD3+HER+Demo100', 'TD3+Demo100+QF-BC', 'BC-100demos', 'TD3+HER', 'Scripted expert']),
                    ('GauzeRetrieve', [OURS, 'TD3+HER', 'Scripted expert']), ('PegTransfer', [OURS, 'TD3+HER', 'Scripted expert'])]:
    parts = []
    for t in tags_:
        e, lo, hi = iqm_of(task, t)
        if np.isfinite(e): parts.append(f'{LABELS[t]}: **{e:.2f}** [{lo:.2f}, {hi:.2f}]')
    if parts: lines.append(f'- **{task}**: ' + '; '.join(parts))
display(Markdown('**Test success, IQM [95% CI]**\n\n' + '\n'.join(lines)))
""")

md(r"""
**What the results show.** The discussion bullets below are written against the measured results;
update the wording if you rerun with different budgets.

1. **HER is what makes a sparse reward learnable** (NeedleReach). Without relabelling, DDPG and TD3
   see almost no non-negative reward, so the critic learns that every state has the same value and
   the policy gets no useful gradient. With HER the same networks solve the task within a few
   thousand steps. This replicates Plappert et al. (2018) on a surgical robot.
2. **On NeedlePick, HER alone is not enough.** The needle only moves after a successful grasp, so
   relabelled goals carry no information about grasping (Section 3.4). Discovering the grasp is an
   *exploration* problem, not a credit-assignment problem, and that is exactly what demonstrations solve.
3. **Demonstrations need the right loss.** Putting the 100 demonstrations only into the replay buffer
   helps the critic but leaves the actor to find expert-like actions through a noisy critic gradient.
   The Q-filtered BC term passes the expert's actions to the actor directly, and switches off once the
   actor matches the teacher (Fig. 11).
4. **RL adds value over imitation.** Behaviour cloning on the same 100 episodes drifts off the
   demonstrated states (compounding error), while the RL agents keep improving from their own
   experience. That is the point of combining the two.
5. **TD3 vs DDPG.** Clipped double-Q keeps value estimates inside the feasible range and reduces
   variance across seeds. Fig. 9's probability-of-improvement panel states how confident we can be
   in the difference with 5 seeds.
6. **Generalisation.** The same hyper-parameters, unchanged, transfer to GauzeRetrieve and
   PegTransfer (Fig. 12), which argues against over-tuning to NeedlePick.

**Limitations.**
1. The scripted expert uses privileged state (the exact needle pose). Our agent observes the same
   state vector, so a real deployment would need pose estimation from the endoscope camera.
2. Grasping in SurRoL is stabilised by a weld constraint after lift-off, which simplifies real jaw
   friction.
3. With five seeds and about one CPU-hour per run, the confidence intervals are wide for the
   middle-ranked methods; only large differences are statistically resolved.
4. We tuned nothing per task. That favours honesty over peak numbers, but it means each
   method's best performance may be underestimated.
""")

md(r"""
## 6. Future work

- **Vision-based control.** Replace the privileged state with endoscope images (e.g. a CNN encoder
  with data augmentation) so the policy could run on a physical dVRK.
- **Fewer demonstrations.** Measure success against the number of demonstrations (10, 25, 50, 100),
  or replace them with a few teleoperated human demonstrations through SurRoL's dVRK interface.
- **Stronger exploration without demonstrations.** Curiosity / RND (Burda et al., 2019) or
  curriculum goal sampling, to see whether NeedlePick can be solved from scratch.
- **SAC and distributional critics** as alternative backbones, and prioritised replay of rare
  successful grasps.
- **Sim-to-real.** Domain randomisation of friction, needle mass and kinematic offsets, guided by
  the robustness results in Section 4.7.
- **Harder tasks.** Bimanual NeedleRegrasp and BiPegTransfer (two PSMs, 10-D actions).

## 7. Personal experience

*To be written by the group in your own words.* Suggested points from the build:
- SurRoL's dependency stack (Python 3.7, gym 0.15, TensorFlow 1) no longer installs, so we ported it to Python 3.11.
- The exFAT external drive cannot hold symbolic links, so the virtual environment had to be copied rather than linked.
- A random policy reaches 0% on every task, so nothing learns until HER and demonstrations are in place.
- The first task-specific reward bug: PegTransfer uses separate xy and z tolerances, which naive HER relabelling would ignore.
""")

md(r"""
---
## References

Agarwal, R., Schwarzer, M., Castro, P.S., Courville, A. and Bellemare, M.G., 2021. Deep reinforcement learning at the edge of the statistical precipice. *Advances in Neural Information Processing Systems*, 34, pp.29304-29320.

Andrychowicz, M., Wolski, F., Ray, A., Schneider, J., Fong, R., Welinder, P., McGrew, B., Tobin, J., Abbeel, P. and Zaremba, W., 2017. Hindsight experience replay. *Advances in Neural Information Processing Systems*, 30, pp.5048-5058.

Attanasio, A., Scaglioni, B., De Momi, E., Fiorini, P. and Valdastri, P., 2021. Autonomy in surgical robotics. *Annual Review of Control, Robotics, and Autonomous Systems*, 4, pp.651-679.

Burda, Y., Edwards, H., Storkey, A. and Klimov, O., 2019. Exploration by random network distillation. *International Conference on Learning Representations (ICLR 2019)*. Available from: arXiv:1810.12894.

Coumans, E. and Bai, Y., 2016-2021. *PyBullet, a Python module for physics simulation for games, robotics and machine learning* [Software]. Available from: http://pybullet.org [Accessed 30 November 2026].

Fujimoto, S., van Hoof, H. and Meger, D., 2018. Addressing function approximation error in actor-critic methods. *Proceedings of the 35th International Conference on Machine Learning (ICML)*, PMLR 80, pp.1587-1596.

Haarnoja, T., Zhou, A., Abbeel, P. and Levine, S., 2018. Soft actor-critic: off-policy maximum entropy deep reinforcement learning with a stochastic actor. *Proceedings of the 35th International Conference on Machine Learning (ICML)*, PMLR 80, pp.1861-1870.

Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D. and Meger, D., 2018. Deep reinforcement learning that matters. *Proceedings of the AAAI Conference on Artificial Intelligence*, 32(1), pp.3207-3214.

Hester, T., Vecerik, M., Pietquin, O., Lanctot, M., Schaul, T., Piot, B., Horgan, D., Quan, J., Sendonaris, A., Osband, I., Dulac-Arnold, G., Agapiou, J., Leibo, J.Z. and Gruslys, A., 2018. Deep Q-learning from demonstrations. *Proceedings of the AAAI Conference on Artificial Intelligence*, 32(1), pp.3223-3230.

Huang, T., Chen, K., Li, B., Liu, Y.-H. and Dou, Q., 2023. Demonstration-guided reinforcement learning with efficient exploration for task automation of surgical robot. *2023 IEEE International Conference on Robotics and Automation (ICRA)*. Available from: arXiv:2302.09772.

Kazanzides, P., Chen, Z., Deguet, A., Fischer, G.S., Taylor, R.H. and DiMaio, S.P., 2014. An open-source research kit for the da Vinci Surgical System. *2014 IEEE International Conference on Robotics and Automation (ICRA)*, pp.6434-6439.

Kingma, D.P. and Ba, J., 2015. Adam: a method for stochastic optimization. *International Conference on Learning Representations (ICLR 2015)*. Available from: arXiv:1412.6980.

Lillicrap, T.P., Hunt, J.J., Pritzel, A., Heess, N., Erez, T., Tassa, Y., Silver, D. and Wierstra, D., 2016. Continuous control with deep reinforcement learning. *International Conference on Learning Representations (ICLR 2016)*. Available from: arXiv:1509.02971.

Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A.A., Veness, J., Bellemare, M.G., Graves, A., Riedmiller, M., Fidjeland, A.K., Ostrovski, G., Petersen, S., Beattie, C., Sadik, A., Antonoglou, I., King, H., Kumaran, D., Wierstra, D., Legg, S. and Hassabis, D., 2015. Human-level control through deep reinforcement learning. *Nature*, 518(7540), pp.529-533.

Nair, A., McGrew, B., Andrychowicz, M., Zaremba, W. and Abbeel, P., 2018. Overcoming exploration in reinforcement learning with demonstrations. *2018 IEEE International Conference on Robotics and Automation (ICRA)*, pp.6292-6299.

Pardo, F., Tavakoli, A., Levdik, V. and Kormushev, P., 2018. Time limits in reinforcement learning. *Proceedings of the 35th International Conference on Machine Learning (ICML)*, PMLR 80, pp.4045-4054.

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J. and Chintala, S., 2019. PyTorch: an imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems*, 32, pp.8024-8035.

Plappert, M., Andrychowicz, M., Ray, A., McGrew, B., Baker, B., Powell, G., Schneider, J., Tobin, J., Chociej, M., Welinder, P., Kumar, V. and Zaremba, W., 2018. *Multi-goal reinforcement learning: challenging robotics environments and request for research*. Available from: arXiv:1802.09464.

Richter, F., Orosco, R.K. and Yip, M.C., 2019. *Open-sourced reinforcement learning environments for surgical robotics*. Available from: arXiv:1903.02090.

Schaul, T., Horgan, D., Gregor, K. and Silver, D., 2015. Universal value function approximators. *Proceedings of the 32nd International Conference on Machine Learning (ICML)*, PMLR 37, pp.1312-1320.

Scheikl, P.M., Gyenes, B., Younis, R., Haas, C., Neumann, G., Wagner, M. and Mathis-Ullrich, F., 2023. LapGym: an open source framework for reinforcement learning in robot-assisted laparoscopic surgery. *Journal of Machine Learning Research*, 24. Available from: arXiv:2302.09606.

Schulman, J., Wolski, F., Dhariwal, P., Radford, A. and Klimov, O., 2017. *Proximal policy optimization algorithms*. Available from: arXiv:1707.06347.

Silver, D., Lever, G., Heess, N., Degris, T., Wierstra, D. and Riedmiller, M., 2014. Deterministic policy gradient algorithms. *Proceedings of the 31st International Conference on Machine Learning (ICML)*, PMLR 32(1), pp.387-395.

Sutton, R.S. and Barto, A.G., 2018. *Reinforcement learning: an introduction*. 2nd ed. Cambridge, MA: MIT Press.

Towers, M., Kwiatkowski, A., Terry, J., Balis, J.U., De Cola, G., Deleu, T., Goulão, M., Kallinteris, A., Krimmel, M., KG, A., Perez-Vicente, R., Pierré, A., Schulhoff, S., Tai, J.J., Tan, H. and Younis, O.G., 2024. *Gymnasium: a standard interface for reinforcement learning environments*. Available from: arXiv:2407.17032.

Vecerik, M., Hester, T., Scholz, J., Wang, F., Pietquin, O., Piot, B., Heess, N., Rothörl, T., Lampe, T. and Riedmiller, M., 2017. *Leveraging demonstrations for deep reinforcement learning on robotics problems with sparse rewards*. Available from: arXiv:1707.08817.

Williams, R.J., 1992. Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3), pp.229-256.

Xu, J., Li, B., Lu, B., Liu, Y.-H., Dou, Q. and Heng, P.-A., 2021. SurRoL: an open-source reinforcement learning centered and dVRK compatible platform for surgical robot learning. *2021 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*. Available from: arXiv:2108.13035.

Yang, G.-Z., Cambias, J., Cleary, K., Daimler, E., Drake, J., Dupont, P.E., Hata, N., Kazanzides, P., Martel, S., Patel, R.V., Santos, V.J. and Taylor, R.H., 2017. Medical robotics: regulatory, ethical, and legal considerations for increasing levels of autonomy. *Science Robotics*, 2(4), eaam8638.

Yu, Q., Moghani, M., Dharmarajan, K., Schorp, V., Panitch, W.C.-H., Liu, J., Hari, K., Huang, H., Mittal, M., Goldberg, K. and Garg, A., 2024. ORBIT-Surgical: an open-simulation framework for learning surgical augmented dexterity. *2024 IEEE International Conference on Robotics and Automation (ICRA)*. Available from: arXiv:2404.16027.
""")

md(r"""
---
## Appendix A: Porting SurRoL to Python 3.11

SurRoL (`main` branch, commit `a903fa6`, MIT licence) was copied into `surrol/`. Changes, each marked
`PORT:` in the source:
1. `gym 0.15.6` replaced by `gymnasium`. `reset(seed, options) → (obs, info)` and
   `step → (obs, r, terminated, truncated, info)`, with the 50-step limit as truncation.
2. Seeding. SurRoL samples needle and goal poses from the *global* NumPy RNG, so `reset(seed=…)`
   seeds it. The trainer saves and restores that RNG around evaluations so they do not change the
   training goal sequence.
3. The EGL GPU renderer is optional, with fallback to PyBullet's CPU TinyRenderer (headless, no GPU).
4. `roboticstoolbox` made optional. It is only used for a Jacobian that no task calls.

Physics, robot kinematics, task definitions, rewards and scripted experts are **unchanged**. A smoke
test (`scripts/smoke_test.py`) confirms that the scripted expert reaches 100% and random actions 0%
on all four tasks.

## Appendix B: Replication

```bash
cd Ass2/surgical
.venv/bin/python scripts/run_experiments.py --phase all --workers 7   # all training + evaluation (resumable)
for t in NeedleReach-v0 NeedlePick-v0 GauzeRetrieve-v0 PegTransfer-v0; do .venv/bin/python scripts/render_scenes.py $t; done
.venv/bin/python scripts/build_notebook.py && .venv/bin/jupyter nbconvert --to notebook --execute --inplace surgical_rl.ipynb
```
Every run writes `config.json` with all arguments, so any curve can be reproduced exactly with
`python -m surgrl.train` and those arguments. Seeds: training 0–4, learning-curve evaluation
10 000+, final test 20 000+, demonstrations 50 000+.

## Appendix C: Hyper-parameter selection

We did **not** tune per method. All hyper-parameters come from the published Fetch / HER set-up
(Plappert et al., 2018), TD3 defaults (Fujimoto, van Hoof and Meger, 2018) and the Q-filter
weighting of Nair et al. (2018), listed in Section 3.3. One pilot run per configuration (20 000
steps, not reported) checked that nothing diverged. Using a single shared configuration keeps the
comparison fair: no method gets more tuning budget than another.
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3 (surgical venv)', 'language': 'python'},
                  'language_info': {'name': 'python'}}
out = os.path.join(ROOT, 'surgical_rl.ipynb')
nbf.write(nb, out)
print('wrote', out, len(cells), 'cells')
