# R2 Task B crossover: memory wipes against notes that creep shut

Date: 2026-12-23. The paper's core figure. Until now one store was perfect and the other decayed: wipes hurt memory (Task B delay grid), vibration hurt notes (vibration grid). Here both decay at once, so the question becomes: over (memory loss, note decay, delay), which store wins, what does keeping both buy, and where do learned agents land?

## Setup
- Env `DrawerRecall` (N = 4 drawers) as in `docs/r2_task_b_first_result.md`, with two changes (`src/wam/envs/mj_drawer_recall.py`):
  - `vibrate_shut=False`: a fully shut drawer sits on its catch and is not kicked; only a drawer left ajar random-walks. The old default also kicked the shut unlocked drawer, which then crept out and gave the answer away (a policy with no memory and no note scored 0.74 at 0.3 m/s; correction note in the Task B report). A **leak control** (notes disabled, no memory, open a drawer read as ajar, else the last one) is run once per (vibration, delay): 0.22–0.28 in all 21 runs (1000 episodes each, chance 0.25). It catches a leak that shows as an ajar drawer, the only way this scene can show the answer.
  - `watch_delay`: watching (default) the robot sees the drawers during the wait; away it sees nothing until the choice. During the wait it has no free hand either way, so it cannot re-mark the note. This asymmetry is an interface assumption (`docs/problem_formulation.md`), not a result.
- Memory: wipe after every step with probability w ∈ {0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1}. Notes: vibration σ ∈ {0, 0.05, …, 0.3} m/s per delay step. Delay D ∈ {4, 16, 64}. The two axes have different units, so where the boundary sits depends on the ranges chosen; what carries over is its shape and that the gain peaks on it.
- References (`docs/theory.md`, section 6). At the choice a robot may waste one step and read the drawers again (the episode allows N + D + 2 steps), so the hand-built note policies look again when nothing reads ajar.
  - **S***: best memory without notes (proved closed form).
  - **note**: hand-built note policy, no memory (simulated).
  - **both**: note and memory, no refresh; memory first (a non-zero memory is never wrong, since a wipe only sets it to 0), else the note. Closed form under independence (claim 6a) and replayed.
  - **refresh**: as both, and a drawer read as ajar is copied into an empty memory at every step.
  - **information bound U**: no policy that may write the note, with any memory size, can beat it, up to misreads (claim 6b).
- All policies and U are replayed on the same 4000 recorded episodes per (σ, D) with the same wipe draws, so their differences carry no env noise; gaps to U are paired per episode. The notes in this map are free (mark cost 0): success does not depend on the cost.

Reproduce (4 CPU cores, ~5 min, commit `2da5a98`):

    python experiments/r2_task_b_crossover.py --out docs/results/r2 --episodes 4000 --seed 0
    python experiments/r2_task_b_crossover_report.py docs/results/r2 docs/figures

Raw rows: `docs/results/r2/b3_map.json`. Figure: `docs/figures/r2_task_b_crossover.png` (top: S* minus note, blue = memory better, red = note better, black line = equal, hatched = within 0.02, a tie at this sample size; bottom: success that refresh adds over the better pure store).

## Checks
- `both` replayed vs its closed form: max difference 0.012. Memory replayed vs S*: max 0.013.
- Watching, refresh minus U (paired): −0.004 to +0.012 over 168 cells, paired SE ≤ 0.006; 3 cells lie more than 2 SE above U, about what chance gives for 168 cells (≈ 4). Away, refresh minus U: −0.004 to +0.009 (1 cell above by > 2 SE); `both` minus U: −0.015 to +0.009. So **refresh matches the bound within about 0.01**, watching or away: for the policies modelled there is little left to gain.

## Results: D = 16, watching
Each cell: the better pure store (M = memory S*, N = note, = = tie within 0.02), its success, and what refresh adds.

| vibration \ w | 0 | 0.001 | 0.002 | 0.005 | 0.01 | 0.02 | 0.05 | 0.1 |
|---|---|---|---|---|---|---|---|---|
| 0 | = 1.00 +0.00 | = 0.99 +0.01 | N 0.99 +0.01 | N 0.99 +0.01 | N 0.99 +0.01 | N 0.99 +0.01 | N 0.99 +0.00 | N 0.99 +0.00 |
| 0.05 | = 1.00 +0.00 | = 1.00 +0.00 | N 1.00 +0.00 | N 1.00 +0.00 | N 1.00 +0.00 | N 1.00 +0.00 | N 1.00 +0.00 | N 1.00 -0.00 |
| 0.1 | M 1.00 +0.00 | = 0.99 +0.01 | = 0.98 +0.02 | N 0.98 +0.02 | N 0.98 +0.02 | N 0.98 +0.02 | N 0.98 +0.02 | N 0.98 +0.02 |
| 0.15 | M 1.00 +0.00 | M 0.99 +0.01 | M 0.97 +0.02 | M 0.94 +0.06 | = 0.88 +0.11 | N 0.88 +0.11 | N 0.88 +0.09 | N 0.88 +0.07 |
| 0.2 | M 1.00 -0.00 | M 0.99 +0.01 | M 0.97 +0.02 | M 0.94 +0.05 | M 0.88 +0.10 | = 0.77 +0.19 | N 0.77 +0.15 | N 0.77 +0.10 |
| 0.25 | M 1.00 -0.00 | M 0.99 +0.01 | M 0.97 +0.02 | M 0.94 +0.05 | M 0.88 +0.10 | M 0.77 +0.17 | N 0.67 +0.20 | N 0.67 +0.14 |
| 0.3 | M 1.00 -0.00 | M 0.99 +0.01 | M 0.97 +0.02 | M 0.94 +0.04 | M 0.88 +0.08 | M 0.77 +0.15 | N 0.60 +0.23 | N 0.60 +0.15 |

Full tables for D = 4 and 64 come from the report script.

Findings
1. **Which store wins flips along a boundary, and the boundary moves with the delay.** Memory wins when wipes are rare and the scene shakes; notes win when wipes are common and the scene is still. A longer wait pushes the boundary to smaller w (memory falls like (1 − w)^D) and also costs the note more under vibration (σ 0.15: 0.97 / 0.88 / 0.71 at D 4 / 16 / 64), so the region where either store alone is nearly perfect shrinks.
2. **Keeping both pays most on the boundary.** What refresh adds over the better pure store is ≤ 0.01 where either store is nearly perfect and largest on the line: up to 0.18 at D 4, 0.23 at D 16 and 0.22 at D 64 (absolute success). On the line a robot that commits to one store gives up as much as 0.23 of success, almost a quarter of all episodes.
3. **Most of the gain is plain redundancy; the refresh adds up to 0.08.** `both` alone adds up to 0.15–0.16 over the better pure store: the answer is lost only if both stores lose it. Refreshing memory from the visible note adds up to 0.05 (D 4) and 0.08 (D 16, 64) on top, because memory then only has to last from the moment the note is lost, not from the moment the drawer was found.
4. **Success, not return.** With a note cost c, return is 2 × success − 1 minus c for the policies that write a note, so in return terms the note side loses c / 2 of success (0.01 at the 0.02 used for the learned agents): the boundary shifts by that, and every gain shrinks by that.

What this gives the paper, and what a reviewer will say
- The map is a clean way to show H6, but on its own it is derivable on paper: memory decays as (1 − w)^D, the note with σ, and the gain on the line is redundancy plus repair. What makes it an empirical result is where learned agents land on it: next section (they land on the refresh line, and the probes show the backup), plus the D = 64 notebook.

## Learned agents on the map (GRU, D = 16)

Same env (watching, note cost 0.02), learned by the NumPy GRU actor-critic (`wam.agents.gru_pg`, hidden 16, lr 1e-2, as in b2). Four cells chosen after the map: two on the boundary (w 0.02 / σ 0.2 is a tie; w 0.05 / σ 0.3 is just on the note side), one deep in the note region (w 0.05 / σ 0.1), one deep in the memory region (w 0.005 / σ 0.25). Arms: GRU that may write notes, GRU without notes, memoryless + notes (hidden state reset every step). 5 seeds, 48 000 training episodes, stochastic evaluation on 2000 episodes, and two clearing probes (every drawer pushed shut after step N + D // 4 = 8 or N + 3D // 4 = 16). In brackets: the hand-built refresh policy under the same probe (replayed, 3000 episodes).

Command (seeds 0–4; the job was stopped twice by the machine and resumed from its partial file, so runs span commits `5c55ac1`–`168e466`; the env and the GRU code did not change between them):

    python experiments/r2_gru_task_b_crossover.py --out docs/results/r2 --cells 0.02:0.2 0.05:0.3 0.05:0.1 0.005:0.25 --delay 16 --episodes 48000 --seeds 5 --eval-episodes 2000
    python experiments/r2_task_b_crossover_report.py docs/results/r2 docs/figures

Results: `docs/results/r2/b4_gru_map.json`; figure `docs/figures/r2_task_b_crossover_gru.png`.

| w | vibration | S* | note | both | refresh (bound) | GRU, no notes | GRU + notes | notes / ep | cleared early [refresh] | cleared late [refresh] | memoryless + notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.1 | 0.55 | 0.98 | 0.99 | 1.00 (1.00) | 0.54 ± 0.01 | 0.99 ± 0.00 | 1.00 | 0.56 ± 0.02 [0.64] | 0.82 ± 0.02 [0.83] | 0.96 ± 0.00 |
| 0.02 | 0.2 | 0.77 | 0.77 | 0.93 | 0.97 (0.96) | 0.76 ± 0.01 | 0.93 ± 0.05 | 0.92 | 0.77 ± 0.08 [0.82] | 0.86 ± 0.09 [0.91] | 0.75 ± 0.01 |
| 0.005 | 0.25 | 0.94 | 0.67 | 0.97 | 0.99 (0.99) | 0.88 ± 0.09 | 0.96 ± 0.01 | 0.57 | 0.94 ± 0.00 [0.95] | 0.95 ± 0.01 [0.97] | 0.66 ± 0.01 |
| 0.05 | 0.3 | 0.55 | 0.60 | 0.76 | 0.83 (0.83) | 0.54 ± 0.01 | 0.83 ± 0.01 | 0.98 | 0.63 ± 0.01 [0.63] | 0.74 ± 0.00 [0.76] | 0.59 ± 0.00 |

Findings
5. **No learned agent beats its bound.** GRUs without notes sit on S* (0.54 vs 0.55, 0.76 vs 0.77) or below it (0.88 ± 0.09 vs 0.94: one weak seed); memoryless note agents sit on or just under the hand-built note line (0.96 vs 0.98, 0.59 vs 0.60); GRUs with notes stay at or under the information bound in every cell.
6. **The GRU that may write notes uses both stores and lands on the refresh line, above both pure stores.** On the boundary at w 0.05 / σ 0.3 it reaches 0.83 ± 0.01, where memory alone gets 0.55, the note alone 0.60 and both stores without refresh 0.76; only refresh (0.83) gets there. At the tie cell (w 0.02 / σ 0.2) it gets 0.93 ± 0.05 against 0.77 for either store alone (bound 0.96; one seed at 0.84 pulls the mean down). Deep in a region it matches the better store (0.99 in the note region; 0.96 in the memory region, near refresh at 0.99).
7. **The clearing probes say how: it keeps a copy read from the note.** If the policy only wrote a note, pushing the drawers shut would drop it to the memory line; if it refreshed memory from the note until the clear, a late clear would hurt less than an early one, by about what refresh predicts. That is what happens (early clears hurt the GRU a little more than refresh): late vs early 0.74 vs 0.63 (refresh 0.76 vs 0.63) at w 0.05 / σ 0.3, and 0.82 vs 0.56 (refresh 0.83 vs 0.64) at w 0.05 / σ 0.1. In the memory region it writes fewer notes (0.57 per episode) and barely cares about clearing (0.94 / 0.95). This turns Task B finding 12 (a backup refreshed from the note, seen at 2 short delays with 3 seeds) into a measured match with a hand-built policy at D = 16, with 5 seeds and two clearing times.
8. **The GRU never uses the second look** at the choice (21 steps every episode, the minimum), so the extra read in the bound is not what separates it from the bound.

Limits: one delay, four cells, a kinematic arm; 48k episodes is one budget (the weak seeds in the tie and memory cells may be budget). D = 64 is in `notebooks/r2_task_b_crossover_d64.ipynb` (not run).

### One panel for the paper

The map at D = 16 with the four GRU cells on it, in one panel: colour is S* minus note (b3), each marker is the learned gain from notes at that cell, GRU + notes minus GRU without notes, paired by seed (b4). No new runs.

    python experiments/r2_task_b_paper_panel.py docs/results/r2 docs/figures

Figure: `docs/figures/r2_task_b_paper_panel.png`.

| w | vibration | S* - note (map) | GRU + notes - GRU no notes (mean ± std, 5 seeds) |
|---|---|---|---|
| 0.005 | 0.25 | +0.27 | +0.08 ± 0.09 |
| 0.02 | 0.2 | +0.00 | +0.17 ± 0.04 |
| 0.05 | 0.3 | -0.05 | +0.28 ± 0.02 |
| 0.05 | 0.1 | -0.43 | +0.45 ± 0.01 |

The learned gain from notes falls in the same order as the map moves from the note region to the memory region: largest deep on the note side, smallest deep on the memory side. It stays positive even in the memory region because the GRU with notes uses both stores (finding 6), so the marker is not the same quantity as the colour and should not be read as a second estimate of S* minus note. Four cells, one delay; the order is a check, not a fit.

## Persistent-register control

The `register` policy (`src/wam/agents/drawer_reference.py`) is the `memory` policy on internal bits that wipes never reset and that cost no motion. It leaves no note, so vibration and tidying cannot reach it. Closed form: `register_success(N, k) = min(1, 2^k / N)` at every delay, wipe rate and vibration (test `test_persistent_register_control`).

Four cells, N = 4, D = 16, watching, `vibrate_shut=False`, 2000 episodes each (seed 3, one run, SE about 0.01):

| wipe w | vibration (m/s) | memory | note | refresh | register |
|---|---|---|---|---|---|
| 0 | 0 | 1.00 | 0.99 | 1.00 | 1.00 |
| 0.05 | 0 | 0.56 | 0.99 | 1.00 | 1.00 |
| 0 | 0.3 | 1.00 | 0.60 | 1.00 | 1.00 |
| 0.05 | 0.3 | 0.55 | 0.60 | 0.82 | 1.00 |

Memory matches S* (0.548 at w = 0.05). The register is at 1.00 in every cell, also where both other stores are lossy. So in Task B every advantage of a note over memory comes from persistence, not from the note being physical: a store that survives wipes, sits outside the world and costs nothing dominates the note. A note only pays when such a store is not available (the agent's state is volatile by assumption), or when something only a physical note has (others can read it, it survives a change of robot or policy) is part of the task. Neither is modelled yet.

## Re-mark action during the wait (two-way repair)

Env option `allow_remark=True` (watching only): during the delay `OPEN_i` nudges drawer i back out to the note gap, as a fresh note. A drawer already on its catch has to be pulled, and pulling is trying a drawer, which the robot cannot do during the wait, so a nudge only moves a drawer that still sticks out. Locked drawers never leave the catch, so a nudge tells nothing about which drawer opens.

Policies (`src/wam/agents/drawer_reference.py`): `remark` = `refresh` plus, when no drawer reads as ajar, a nudge to the drawer in a non-zero memory (a faint note that reads as shut but is still off its catch comes back). `note_remark` (ablation, no memory) nudges the drawer it reads as ajar.

N = 4, D = 16, watching, `vibrate_shut=False`, 2000 episodes per cell and policy, seed 3, one run (SE about 0.01 or less); `note` is run without wipes (it has no memory):

    python experiments/r2_task_b_remark.py --out docs/results/r2 --episodes 2000 --seed 3

| wipe w | vibration (m/s) | memory | note | refresh | note_remark | remark | nudges / ep (remark) |
|---|---|---|---|---|---|---|---|
| 0.05 | 0.3 | 0.55 | 0.61 | 0.84 | 0.47 | **0.88** | 3.2 |
| 0.02 | 0.2 | 0.76 | 0.75 | 0.96 | 0.79 | **0.99** | 1.8 |
| 0.05 | 0.1 | 0.55 | 0.96 | 1.00 | 0.96 | 1.00 | 1.1 |
| 0.005 | 0.25 | 0.93 | 0.67 | 0.98 | 0.60 | 0.99 | 2.8 |
| 0 | 0.3 | 1.00 | 0.61 | 1.00 | 0.47 | 1.00 | 4.1 |

Results in `docs/results/r2/b5_remark.json`.

1. **Memory can repair the note.** Where both stores are lossy, `remark` beats `refresh` by +0.04 (0.88 vs 0.84 at w 0.05 / σ 0.3) and +0.04 (0.99 vs 0.96 at w 0.02 / σ 0.2), with 2 to 3 nudges per episode. Refresh sat within about 0.01 of the information bound U (above), so `remark` goes past U: U only covers policies that write the note in the drawer phase. Two-way repair beats one-way repair.
2. **It cannot undo sudden loss.** At σ 0.3 a fresh note lands straight on its catch in about 6 % of delay steps (300 trials, one step), and a note on its catch cannot be nudged. That is why `remark` stays at 0.88 there and does not reach the persistent register (1.00).
3. **Negative: topping up a visible note hurts.** `note_remark` is worse than leaving the note alone (0.47 vs 0.61 at σ 0.3, 0.60 vs 0.67 at σ 0.25). The robot only reads ajar or not, and vibration is symmetric, so a nudge resets a note that drifted further out back to the gap, nearer its catch. A first `remark` rule that also nudged visible notes gave 0.84 at w 0.05 / σ 0.3 (2000 episodes, same seed), no better than refresh (first run, rule since changed). The useful nudge is the one memory triggers when the note looks gone.

Limits: hand-built policies only (a first learned agent is below), one delay, one seed per cell, a kinematic arm. The persistent register still dominates every cell, so this does not change the open framing question (volatile memory by assumption, or a task where only a physical note works).

### A GRU that may nudge

Same GRU as the map cells (hidden 16, 48k episodes, 5 seeds, 2000 eval episodes, same two clearing probes), notes allowed and `allow_remark=True`, one cell: w 0.05 / σ 0.3, D 16. Commit `b703290` plus the `--remark` option in the script.

    python experiments/r2_gru_task_b_crossover.py --out docs/results/r2 --cells 0.05:0.3 --delay 16 --seeds 5 --remark --name b6_gru_remark

| agent | success | cleared early | cleared late | marks / ep |
|---|---|---|---|---|
| GRU + notes (b4) | 0.83 ± 0.01 | 0.63 | 0.74 | 1.0 |
| GRU + notes + nudge | 0.84 ± 0.01 | 0.62 | 0.76 | 3.9 |
| `refresh` (hand-built) | 0.84 | 0.63 | 0.76 | |
| `remark` (hand-built) | 0.88 | | | 3.2 |

Results in `docs/results/r2/b6_gru_remark.json`. Seeds 0.825 to 0.858.

1. **The GRU learns to nudge, but barely gains from it.** It makes about 3 nudges per episode (3.9 marks vs 1.0 without the action, close to `remark`'s 3.2), yet ends at 0.84, the `refresh` line, not at `remark`'s 0.88. Paired by seed against the b4 GRU, the gain is +0.013 ± 0.006 (5 seeds, about 2 SE).
2. **The clearing probes do not move.** If it nudged from memory when the note looks gone, it could put back a cleared note while memory still holds the answer; the early / late probes (0.62 / 0.76) match the GRU without the action (0.63 / 0.74). (Correction, Dec 27: a cleared note sits on its catch and cannot be nudged, so these probes cannot show memory-triggered nudging either way; see the probe below.)
3. Our guess was that it nudges whatever it reads as ajar (the rule that gave 0.84 by hand, finding 3 above). The probe below shows it is only half right.

Limits: one cell, one training budget, one delay. A strict reviewer would read this as "the learner does not find two-way repair", so the paper can claim two-way repair only for the hand-built policy for now.

### When the nudging GRU nudges

Same five agents, re-trained with the same config and seeds (success 0.825 to 0.858, identical to b6 seed by seed), then 2000 stochastic evaluation episodes per seed with every wait step logged: what the agent read just before acting (the opened drawer's note in view, or no drawer read as ajar), which drawer it nudged, and whether that drawer could still move (off its catch). A repair chance is a wait step where the note is out of view but the drawer can still be nudged. Results `docs/results/r2/b7_gru_remark_probe.json` (its meta records the parent commit; the script is in the commit that adds it).

    python experiments/r2_gru_remark_probe.py --cell 0.05:0.3 --delay 16 --episodes 48000 --seeds 5 --eval-episodes 2000

| per episode, mean ± sd over 5 seeds | value |
|---|---|
| nudges | 2.9 ± 0.7 (seeds 1.8 to 3.7) |
| share of nudges made while the note is in view | 0.42 ± 0.09 (note in view on 0.65 of wait steps) |
| right drawer, when the note is in view | 0.52 ± 0.08 |
| right drawer, when no note is in view (chance 0.25) | 0.57 ± 0.10 |
| nudges on a wrong drawer (no effect, cost paid) | 1.3 ± 0.4 |
| nudges that moved the opened drawer | 0.85 ± 0.28 |
| repair chances | 1.0 |
| repair chances missed | 0.79 ± 0.10 |

1. **It does both, and does neither well.** About 40 % of its nudges hit a note it can still see (the move that hurts by hand), and about 60 % come when no note is in view. In that second case it picks the right drawer 57 % of the time, well above chance, so it does use memory to repair. But it takes only about one repair chance in five; `remark` takes every one while its memory holds.
2. **Many nudges are wasted.** About 1.3 nudges per episode go to a wrong drawer, which sits on its catch and cannot move, so they only pay the mark cost. Even with the note in view it picks the right drawer only half the time.
3. **How much it nudges barely matters to it.** Nudges per episode vary twofold across seeds (1.8 to 3.7), useful nudges too (0.5 to 1.1), while success stays within 0.825 to 0.858. The learned nudging looks close to cost-neutral noise around the `refresh` behaviour, not a repair strategy.

Limits: same cell, budget and delay as above; the probe counts what the agent read, not what its memory holds, so "uses memory" rests on the above-chance hit rate, not on a read of the hidden state. The longer budget is tried below.

### Twice the training budget

The same probe with 96k training episodes instead of 48k, seeds 0 to 3 (four, to fit four cores), compared seed by seed with the 48k agents above. Results `docs/results/r2/b8_gru_remark_long.json` (meta: commit `da97326`, the code is unchanged).

    python experiments/r2_gru_remark_probe.py --cell 0.05:0.3 --delay 16 --episodes 96000 --seeds 4 --eval-episodes 2000 --workers 4 --name b8_gru_remark_long

| mean ± sd over seeds 0 to 3 | 48k | 96k | paired change |
|---|---|---|---|
| success | 0.836 ± 0.009 | 0.852 ± 0.024 | +0.016 ± 0.017 |
| success per seed | 0.843 / 0.825 / 0.843 / 0.833 | 0.864 / 0.836 / 0.880 / 0.829 | |
| nudges per episode | 3.0 ± 0.8 | 3.0 ± 1.8 | +0.0 ± 1.3 |
| right drawer, when the note is in view | 0.50 ± 0.08 | 0.22 ± 0.10 | -0.29 ± 0.13 |
| right drawer, when no note is in view (chance 0.25) | 0.55 ± 0.11 | 0.52 ± 0.11 | -0.03 ± 0.08 |
| nudges that moved the opened drawer | 0.88 ± 0.31 | 0.44 ± 0.24 | -0.43 ± 0.10 |
| repair chances missed | 0.81 ± 0.10 | 0.70 ± 0.28 | -0.11 ± 0.21 |

1. **On average, more training buys little.** Success rises by 0.016 ± 0.017, the size of the seed spread; with four seeds this is not a reliable gain. Three of four agents stay on the `refresh` line (0.83 to 0.86).
2. **One seed finds the repair.** Seed 2 reaches 0.880, the `remark` level (one evaluation has a standard error of about 0.008, so this is well above its 48k value of 0.843), and misses only a third of its repair chances (0.34 against 0.75 at 48k). It also nudges the most (5.4 per episode, 3.2 of them on wrong drawers), so it reaches the right move with a lot of wasted cost.
3. **What all agents learn with more training is to leave the visible note alone.** With the note in view, the share of nudges on the opened drawer falls from 0.50 to 0.22, in all four seeds; these nudges go to wrong drawers instead (no effect, cost paid). This is the move that hurts by hand (`note_remark` 0.47 against `note` 0.61), so the learner is slowly removing it. Repair from memory, the move that helps, does not improve on average (right drawer with no note in view 0.55 to 0.52).

Reading: the learned agent can find two-way repair (one seed in four), but it does not find it reliably within 96k episodes at this cell. The claim stays as before: two-way repair is shown for the hand-built policy; the learned agent is reported as reaching it in some seeds only. Limits: four seeds, one cell, one budget doubling; seeds 0 to 3 of the 48k agents were re-used from the probe above, not re-trained.

### Eight seeds at 96k

Four more agents at 96k (seeds 4 to 7, same config), to see whether the seed-2 strategy is reliable. Results `docs/results/r2/b9_gru_remark_long_seeds4to7.json`, pooled here with seeds 0 to 3 from `b8_gru_remark_long.json` (meta: commit `bc70b26`, which only adds `--seed-start`; the training code is unchanged).

    python experiments/r2_gru_remark_probe.py --cell 0.05:0.3 --delay 16 --episodes 96000 --seeds 4 --seed-start 4 --eval-episodes 2000 --workers 4 --name b9_gru_remark_long_seeds4to7

| seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | mean ± sd |
|---|---|---|---|---|---|---|---|---|---|
| success | 0.864 | 0.836 | 0.880 | 0.829 | 0.835 | 0.862 | 0.838 | 0.849 | 0.849 ± 0.018 |
| nudges per episode | 2.7 | 1.2 | 5.4 | 2.8 | 3.4 | 3.2 | 2.0 | 2.0 | 2.8 ± 1.3 |
| repair chances missed | 0.65 | 0.92 | 0.34 | 0.90 | 0.88 | 0.45 | 0.93 | 0.84 | 0.74 ± 0.23 |
| right drawer, note in view | 0.29 | 0.32 | 0.15 | 0.12 | 0.20 | 0.35 | 0.19 | 0.20 | 0.23 ± 0.08 |
| right drawer, no note in view (chance 0.25) | 0.61 | 0.55 | 0.57 | 0.36 | 0.40 | 0.58 | 0.41 | 0.46 | 0.49 ± 0.10 |

Hand-built at this cell: `refresh` 0.84, `remark` 0.88.

1. **The seed-2 strategy is not reliable.** One agent in eight reaches the `remark` level; two more (seeds 0 and 5) sit half-way at 0.86; five stay on the `refresh` line (0.83 to 0.85). The mean over eight seeds is 0.849 (standard error 0.006), close to `refresh`.
2. **What separates the good agents is repair, not nudging as such.** Across the eight agents, success falls as the share of missed repair chances rises (correlation -0.93); its link to the number of nudges is weaker (0.68). The three best agents are the three that miss the fewest chances (0.34, 0.45, 0.65). So when a learned agent beats `refresh`, it does so with the move the hand-built `remark` uses.
3. **More training is not monotone per seed.** Seed 4 was 0.858 at 48k and is 0.835 at 96k.

Reading: the claim stays as before. Two-way repair is shown for the hand-built policy; the learned agent finds it in 1 of 8 seeds and part of it in 2 more, and when it does, the gain comes from repair. Limits: one cell, one budget; seeds 5 to 7 have no 48k pair. A training signal that makes repair easier to find (a nudge cost that starts low) is the next test.

### A nudge cost that starts low

Same cell and budget as the first probe (48k episodes), seeds 0 to 3, but during training a nudge first costs nothing and its cost rises linearly to the note cost (0.02) over the first half of training. Notes and evaluation always cost 0.02. The idea was that free nudges early on would let the agent stumble on repair before nudging becomes costly. Results `docs/results/r2/b10_gru_remark_cost_schedule.json` (meta: commit `9f89b9c`), compared seed by seed with the same seeds of `b7_gru_remark_probe.json` (no schedule; the default reproduces it, since the schedule draws no random numbers).

    python experiments/r2_gru_remark_probe.py --cell 0.05:0.3 --delay 16 --episodes 48000 --seeds 4 --nudge-cost-start 0.0 --nudge-cost-warmup 0.5 --name b10_gru_remark_cost_schedule

| seed | 0 | 1 | 2 | 3 | mean |
|---|---|---|---|---|---|
| success, no schedule (b7) | 0.843 | 0.825 | 0.843 | 0.833 | 0.836 |
| success, cost schedule | 0.838 | 0.828 | 0.829 | 0.834 | 0.832 |
| nudges per episode, no schedule / schedule | 3.7 / 2.1 | 1.8 / 2.9 | 3.5 / 4.3 | 2.9 / 3.5 | 3.0 / 3.2 |
| repair chances missed, no schedule / schedule | 0.71 / 0.93 | 0.92 / 0.83 | 0.75 / 0.90 | 0.86 / 0.67 | 0.81 / 0.83 |
| wrong-drawer nudges per episode, no schedule / schedule | 1.6 / 1.3 | 0.9 / 1.8 | 1.3 / 3.2 | 1.7 / 1.8 | 1.4 / 2.0 |

Hand-built at this cell: `refresh` 0.84, `remark` 0.88.

1. **The schedule does not help.** Paired change -0.004 ± 0.004 (standard error, 4 seeds): no agent leaves the `refresh` line.
2. **Cheap early nudges teach nudging, not repair.** Agents nudge a little more, mostly on wrong drawers (1.4 → 2.0 per episode), and miss as many repair chances as before (0.81 → 0.83 on average; one seed better, two worse).

Reading: an honest negative. Making nudges cheap early is not enough for the learner to find two-way repair at 48k; the claim stays as before. Limits: one schedule (start 0, rise over half of training), one budget, 4 seeds. Not tried: the schedule at 96k, a schedule on the wrong-drawer nudges only, or a shaping signal for the drawer that opened.

### All re-mark runs in one figure

One figure and table for the paper, pooling the hand-built references (`b5_remark.json`) and every probe run of the nudging GRU at this cell (`b7`, `b8` + `b9`, `b10`; 17 agents). No new runs: the script only reads the JSON files above.

    python experiments/r2_remark_report.py docs/results/r2 docs/figures

| policy | seeds | success (mean ± SE) | missed repair chances |
|---|---|---|---|
| memory only (hand-built) | | 0.549 | |
| note only (hand-built) | | 0.608 | |
| refresh (hand-built) | | 0.835 | |
| remark, two-way repair (hand-built) | | 0.880 | |
| GRU + nudges, 48k episodes | 5 | 0.840 ± 0.006 | 0.78 |
| GRU + nudges, 96k episodes | 8 | 0.849 ± 0.006 | 0.74 |
| GRU + nudges, 48k, nudge cost starts at 0 | 4 | 0.832 ± 0.002 | 0.83 |

Figure: `docs/figures/r2_task_b_remark.png`. (a) Every learned agent sits far above the single stores (memory 0.55, note 0.61) and on or just above the `refresh` line; one of 17 reaches `remark`. (b) Over all 17 agents, success falls as the share of missed repair chances rises (correlation -0.86; -0.93 over the eight 96k agents alone, above). The correlation pools three training settings and is not a causal claim.
