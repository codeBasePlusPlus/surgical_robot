# Surgical robot RL: FAQ

CM500336 Reinforcement Learning, CW2 group project. Teaching a simulated **da Vinci surgical robot**
(dVRK Patient Side Manipulator) to reach for and pick up a surgical needle, with reinforcement
learning methods we implemented ourselves.

![The four SurRoL tasks](figures/faq_tasks.png)

---

## Where are we, in one paragraph?

The simulator runs on Python 3.11, all our RL code is written from scratch, and the first
experiment is finished.
- **NeedleReach:** Hindsight Experience Replay (HER) makes a sparse-reward surgical task learnable.
  Without HER, 0%; with HER, 100% in about 3–4k steps.
- **NeedlePick (the main task):** pure RL scores 0% and imitating 100 expert demonstrations scores
  about 60%.
- **RL on top of imitation:** we have not yet beaten imitation. Nine diagnosed attempts all lose
  some performance in the first 2,500 RL steps. The best (residual RL, β = 0.1) keeps 30% of
  episodes successful, against 0% for the rest.
- **Not run yet:** the full multi-seed NeedlePick study. See *What still needs doing?*

---

## Why a surgical robot and not Lunar Lander or Bipedal Walker?

| | Lunar Lander | Bipedal Walker | **Surgical robot (ours)** |
|---|---|---|---|
| State / action | 8-D / 4 discrete | 24-D / 4 continuous | 19-D + 3-D goal / 5 continuous |
| Reward | dense, shaped | dense | **sparse: success or nothing** |
| Random policy | about −200 | falls | **0% success on every task** |
| How many groups pick it | many | many | very few |
| Methods it needs | DQN family (taught) | TD3/SAC/PPO | **TD3 + HER + demonstrations (beyond the unit)** |
| Real-world relevance | toy | locomotion | **autonomy in surgery** (Yang et al., 2017; Attanasio et al., 2021) |

## Why should this get a better mark?

The marking criteria grade four things, and the 70%+ band asks for methods "beyond the content
covered explicitly in the unit". How this project lines up:

| Criterion | How this project addresses it |
|---|---|
| **Quality** (performance relative to difficulty, sophistication) | A hard, sparse-reward, contact-rich task. The methods (TD3, HER, demonstrations, Q-filtering, TD3+BC, residual RL) are all beyond the unit, which stops at DQN, REINFORCE and DDPG. |
| **Rigour** | Several seeds with 95% confidence bands; baselines covering the random policy (lower bound), scripted expert (upper bound) and behaviour cloning (is RL even needed?); one-ingredient-at-a-time ablations; interquartile-mean and probability-of-improvement statistics (Agarwal et al., 2021) built into `surgrl/stats.py`. |
| **Understanding** | Every failure was diagnosed with a measured cause (see the NeedlePick history below), and each design change has a reason and a citation. This is the "principled decisions" the criteria ask for. |
| **Presentation** | A distinctive problem with good visuals (renders, film strips, before/after video tooling), and figures saved as PDF for the LaTeX report. |

**A caveat:** the Quality score will depend on how well the final NeedlePick agent performs. At the
moment the strongest *quality* evidence is NeedleReach, and the strongest *understanding* evidence
is the NeedlePick diagnosis.

---

## What exactly is the problem?

![Scripted expert](figures/faq_expert.png)

**NeedlePick** as an MDP, taken from the SurRoL source code:

- **State (19-D):**
  - tool-tip position and orientation (6);
  - jaw angle (1);
  - needle position, and needle position relative to the tip (6);
  - grasp-point position and orientation (6).
- **Goal (3-D):** where the needle's grasp point should end up, a random point above the tray.
- **Action (5-D, each in [−1, 1]):**
  - tip movement (up to 1 cm per step);
  - yaw rotation (up to 30°);
  - jaw open or close.
- **Transitions:**
  1. The action becomes a target tip pose.
  2. Inverse kinematics finds the joint angles under the remote-centre-of-motion constraint (the
     instrument pivots about the incision).
  3. The simulator runs 0.2 s of PyBullet physics.
  4. A grasp works only if both jaws actually contact the needle.
  5. The needle pose is random on every episode.
- **Reward:** 0 if the needle is within 5 mm of the goal, otherwise −1. That's all.
- **Horizon:** 50 steps. The expert needs about 40 of them, so there is almost no slack.

**Why tabular RL can't do it:** everything is continuous. Even 10 bins per dimension gives
10²⁷ table entries, and 10 bins is still too coarse for a 5 mm target.

**Why it is hard even for deep RL:** random actions never come close to the goal.

![Difficulty](figures/faq_difficulty.png)

---

## What are TD3, HER and the other pieces?

![Architecture](figures/faq_architecture.png)

- **TD3** (Fujimoto, van Hoof and Meger, 2018) is DDPG (Week 8 of the unit) plus three fixes for
  overestimated Q-values:
  1. use the *minimum* of two critics;
  2. add a little noise to the target action;
  3. update the actor only every second critic step.
- **HER** (Andrychowicz et al., 2017) makes sparse rewards learnable. When the needle didn't reach
  goal A but ended at B, the episode is replayed as if B had been the goal, which turns it into a
  success. It needs an off-policy learner, which is one reason we use TD3.
- **Demonstrations.** SurRoL's scripted expert produces 100 episodes, and the agent learns from them.
- **Behaviour cloning (BC)** is plain supervised imitation of the expert's actions.
- **Q-filter** (Nair et al., 2018): imitate the expert only where the critic says the expert's
  action beats the agent's own.
- **TD3+BC balance** (Fujimoto and Gu, 2021): always imitate, and scale the RL term by 1/|Q|.
- **Residual RL** (Silver et al., 2018; Johannink et al., 2019): freeze the imitation policy and
  let RL learn only a small correction on top (at most β cm per step).

---

## What exactly happened? (the build log)

1. **Ported SurRoL to Python 3.11.** The original needs Python 3.7, gym 0.15 and TensorFlow 1, which
   no longer install and which the group didn't want in the submission. We changed only the
   interface: `gym` → `gymnasium`, seeding, an optional GPU renderer and an optional robotics
   toolbox. Physics, robots, rewards and experts are untouched. A smoke test confirms the expert
   scores 100% and random actions 0% on all four tasks.
2. **Wrote the RL code from scratch** in `surgrl/`: DDPG/TD3, the HER buffer, normalisers,
   demonstrations, Q-filter, TD3+BC, residual RL, evaluation and statistics.
3. **NeedleReach ablation** (3 seeds each; TD3 + HER has 2): **HER is the difference between
   failing and solving.**

   ![NeedleReach](figures/faq_reach_her.png)

4. **NeedlePick: nine diagnosed attempts**, all on seed 0 and all transcribed in
   `results/NeedlePick/pilots/pilot_history.csv`.

   ![NeedlePick journey](figures/faq_pick_journey.png)

   | # | Attempt | What happened | Measured reason |
   |---|---|---|---|
   | 1 | Pure RL (TD3 + HER) | 0% | Random play never moves the needle, so HER only relabels "leave it on the tray" |
   | 2 | + Q-filtered demos (Nair et al.) | 0% | The Q-filter kept only 7% of demos; the critic starts flat |
   | 3 | + 5k-step warm-up | 0% | The filter kept 5%: the actor exploits critic overestimation and switches imitation off |
   | 4–5 | TD3+BC balance, 10k warm-up | 60% → 0% | RL wipes out the warm-started policy within 2,500 steps |
   | 6–7 | + frozen normaliser, no action penalty | 60% → 0% | Imitation error on the demos rose 0.007 → 0.034: the Q-gradient drags the actor off the demos |
   | 8 | Residual RL, β = 0.2 | 65% → 0% | A 2 mm/step correction is enough to break the grasp |
   | 9 | Residual RL, β = 0.1 | **65% → 30%** | Smallest drop; the trend is that the more RL is constrained, the less it forgets |
   | ref | Behaviour cloning alone | ~60% (peak 80%) | Precise but brittle |

   The common thread is a known problem of offline-to-online RL: **the critic is inaccurate when RL
   starts, and any freedom the actor has gets used to exploit it.**

---

## Results so far

| Task | Method | Success | Seeds |
|---|---|---|---|
| NeedleReach | DDPG / TD3 (no HER) | 0% | 3 / 3 |
| NeedleReach | DDPG + HER | 100% (by about 3k steps) | 3 |
| NeedleReach | TD3 + HER | 100% (by about 4k steps) | 2 |
| NeedlePick | Random policy | 0% | 100 episodes |
| NeedlePick | Scripted expert | 100% | 100 episodes |
| NeedlePick | Pure RL (TD3 + HER) | 0% | 1 (pilot) |
| NeedlePick | Behaviour cloning, 100 demos | 60% (peak 80%) | 1 (pilot) |
| NeedlePick | Best RL fine-tune (residual, β = 0.1) | 30% after 2,500 RL steps | 1 (pilot) |

---

## What still needs doing?

1. **Fix the RL fine-tuning dip.** These are the most promising next steps, each backed by the
   literature and by our diagnosis:
   - *Critic warm-up on online data before any actor update*: train the critic on the agent's
     first few hundred episodes before the actor moves (cf. Cal-QL, Nakamoto et al., 2023).
   - An even smaller residual (β = 0.05), or a residual that grows slowly.
   - Longer runs (20–40k steps), since the dip may recover. Our pilots were stopped at 2,500 steps.
2. **Run the main study:** at least 3 seeds per method:
   `scripts/run_experiments.py --phase pick`, then `--phase eval` (final 100-episode tests,
   robustness, trajectories, before/after video).
3. **Update the notebook.** `surgical_rl.ipynb` (built by `scripts/build_notebook.py`) is written
   and its figures are coded, but it has **not been executed**, and its Method section still
   describes the Q-filter version. Once the final method is chosen, update that section and run it.
4. **Check four reference entries before they go in the report.** Our author lists for Yu et al.
   (2024), Towers et al. (2024), Scheikl et al. (2023) and Hester et al. (2018) were written from
   memory.
5. **Write Personal Experience in our own words.** It must come from the group.

---

## Tech stack

| Layer | Tool |
|---|---|
| Language | Python 3.11.9 (venv in `.venv/`, Linux x86-64) |
| Simulator | SurRoL (ported) on PyBullet 3.2.7 |
| Environment API | Gymnasium 1.4 |
| Neural networks | PyTorch 2.15 (CPU) |
| Analysis | NumPy, SciPy, pandas, Matplotlib |
| Notebook | Jupyter, nbformat/nbconvert (the notebook is generated by a script) |
| Hardware used | Laptop CPU: i7-1165G7, 4 cores, no GPU |

## Why PyTorch and not JAX? Why not Colab?

The bottleneck is PyBullet physics on the CPU (48 sub-steps plus inverse kinematics per action).
The networks are small (3×256). JAX only pays off with a JAX simulator running thousands of
environments on a GPU, and no surgical simulator like that exists. PyTorch is also closer to the
unit's pseudocode, which helps everyone explain the code. Colab's GPU wouldn't help for the same
reason.

## Is this "implemented from scratch" as the brief requires?

Yes. **Everything in `surgrl/` is ours**: the agent, HER, demonstrations, Q-filter, TD3+BC,
residual RL, normaliser, evaluation, statistics and plots. No RL library is used.

| Third-party | Used for | Our changes |
|---|---|---|
| SurRoL (Xu et al., 2021), github.com/med-air/SurRoL, branch `main` commit a903fa6, MIT licence (`surrol/LICENSE_SurRoL`) | Robot, tasks, rewards, scripted experts | Python 3.11 / Gymnasium port; every change is marked `PORT:` in the code |
| PyBullet, Gymnasium, PyTorch, NumPy, SciPy, pandas, Matplotlib, imageio, Pillow, Jupyter | Generic libraries | none |

---

## How do I run it?

From this folder:

```bash
# 0. Use the bundled venv (Linux), or rebuild it (see below)
.venv/bin/python scripts/smoke_test.py NeedleReach-v0 NeedlePick-v0      # expert ~100%, random 0%

# 1. One run of anything, e.g. TD3 + HER on NeedleReach (~5 min at full CPU speed)
.venv/bin/python -m surgrl.train --env NeedleReach-v0 --algo td3 --her --steps 15000 --seed 0

# 2. The best NeedlePick variant so far (residual RL on a BC warm-up)
.venv/bin/python -m surgrl.train --env NeedlePick-v0 --algo td3 --her --demos 100 --pretrain 10000 \
    --residual 0.1 --noise 0.1 --random-eps 0 --steps 20000 --seed 0

# 3. Experiment queues (resumable), figures, notebook
.venv/bin/python scripts/run_experiments.py --phase reach    # or pick / eval / all
.venv/bin/python scripts/make_faq_figures.py
.venv/bin/python scripts/build_notebook.py && .venv/bin/jupyter nbconvert --to notebook --execute --inplace surgical_rl.ipynb

# Step-by-step trace of a saved NeedlePick policy against the expert
.venv/bin/python scripts/diagnose_rollout.py results/NeedlePick/pilots/BC-100demos/model_final.pt
```

**Rebuilding the venv** (the zip does not include it):

```bash
python3.11 -m venv .venv            # on exFAT/FAT drives: --copies; see note below
.venv/bin/pip install -r requirements.txt   # includes the CPU-only PyTorch index; exact pinned versions
```
*exFAT note:* the T7 drive can't store symlinks, so `venv`'s `lib64 → lib` step fails. We created
the venv with symlinks disabled and copied `libpython3.11.so.1.0` into `.venv/lib/`.

**Speed tip:** set the laptop's power mode to *Performance*. During our runs the CPU was capped at
1.1–1.3 GHz, about 3× slower than normal.

## How long do runs take?

At full clock speed, one process:

| Task | Speed | One run |
|---|---|---|
| NeedleReach | ~35 steps/s | 15k-step run ≈ 10 min |
| NeedlePick | ~40 steps/s, plus evaluation and updates | 20k-step run ≈ 30–40 min |

Run at most 4 jobs in parallel: the CPU has 4 physical cores.

## Folder layout

| Path | What |
|---|---|
| `surgrl/` | **Our code**: `agent.py`, `replay.py` (HER), `normalizer.py`, `networks.py`, `train.py`, `evaluate.py`, `stats.py`, `viz.py` |
| `surrol/` | Ported SurRoL simulator (third-party, MIT) |
| `scripts/` | Smoke test, experiment queue, scene renders, FAQ figures, notebook builder, rollout diagnostics |
| `results/` | Each run's `config.json`, `progress.csv` and checkpoints; `difficulty/`; `NeedlePick/pilots/` |
| `figures/` | Figures (`faq_*.png`), scene renders (`scenes/`) |
| `surgical_rl.ipynb` | Report-structured notebook (needs executing; see above) |
| `logs/` | Training logs |

## Seeds

| Use | Seeds |
|---|---|
| Training | 0, 1, 2 |
| Learning-curve evaluation | 10 000+ |
| Final test | 20 000+ |
| Difficulty analysis | 30 000+ |
| Demonstrations | 50 000+ |

These ranges never overlap, so test needles and goals are never ones the agent saw demonstrated.

---

## Key references

Agarwal, R., Schwarzer, M., Castro, P.S., Courville, A. and Bellemare, M.G., 2021. Deep reinforcement learning at the edge of the statistical precipice. *Advances in Neural Information Processing Systems*, 34, pp.29304-29320.

Andrychowicz, M., Wolski, F., Ray, A., Schneider, J., Fong, R., Welinder, P., McGrew, B., Tobin, J., Abbeel, P. and Zaremba, W., 2017. Hindsight experience replay. *Advances in Neural Information Processing Systems*, 30, pp.5048-5058.

Attanasio, A., Scaglioni, B., De Momi, E., Fiorini, P. and Valdastri, P., 2021. Autonomy in surgical robotics. *Annual Review of Control, Robotics, and Autonomous Systems*, 4, pp.651-679.

Fujimoto, S. and Gu, S.S., 2021. A minimalist approach to offline reinforcement learning. *Advances in Neural Information Processing Systems*, 34, pp.20132-20145.

Fujimoto, S., van Hoof, H. and Meger, D., 2018. Addressing function approximation error in actor-critic methods. *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80, pp.1587-1596.

Johannink, T., Bahl, S., Nair, A., Luo, J., Kumar, A., Loskyll, M., Ojea, J.A., Solowjow, E. and Levine, S., 2019. Residual reinforcement learning for robot control. *2019 IEEE International Conference on Robotics and Automation (ICRA)*, pp.6023-6029.

Nair, A., McGrew, B., Andrychowicz, M., Zaremba, W. and Abbeel, P., 2018. Overcoming exploration in reinforcement learning with demonstrations. *2018 IEEE International Conference on Robotics and Automation (ICRA)*, pp.6292-6299.

Nakamoto, M., Zhai, Y., Singh, A., Mark, M.S., Ma, Y., Finn, C., Kumar, A. and Levine, S., 2023. Cal-QL: calibrated offline RL pre-training for efficient online fine-tuning. *Advances in Neural Information Processing Systems*, 36.

Silver, T., Allen, K., Tenenbaum, J. and Kaelbling, L., 2018. *Residual policy learning*. Available from: arXiv:1812.06298.

Xu, J., Li, B., Lu, B., Liu, Y.-H., Dou, Q. and Heng, P.-A., 2021. SurRoL: an open-source reinforcement learning centered and dVRK compatible platform for surgical robot learning. *2021 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*. Available from: arXiv:2108.13035.

Yang, G.-Z., Cambias, J., Cleary, K., Daimler, E., Drake, J., Dupont, P.E., Hata, N., Kazanzides, P., Martel, S., Patel, R.V., Santos, V.J. and Taylor, R.H., 2017. Medical robotics: regulatory, ethical, and legal considerations for increasing levels of autonomy. *Science Robotics*, 2(4), eaam8638.

The full list is at the end of `surgical_rl.ipynb`.
