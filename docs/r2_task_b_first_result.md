# R2 Task B, first result: which drawer opens, recalled after a delay

Date: 2026-12-21. Tabular learner on primitive actions, as in Tasks A and C. The question: when the robot learns a fact only by touching the scene (which drawer is not locked) and needs it after a delay, how does a physical note (leaving that drawer a crack open) compare with internal memory as the delay grows? Tasks A and C were about how *much* to remember; Task B is about how *long*.

## Setup
- Env `DrawerRecall` (`src/wam/envs/mj_drawer_recall.py`): N drawers side by side, exactly one opens (uniform at random), the others are locked. The robot tries them in order; it sees "open" only at the drawer that opens, and must close it before moving on. Then it waits D steps (other work; the delay has no clock in the observation), then has to open the right drawer: +1 if right, −1 if wrong; running out of time (N + D + 2 steps) gives −1.
- Note: `CLOSE_AJAR` leaves the open drawer 3 cm out, cost 0.02. Drawers are bodies on slide joints with dry friction; a drawer left ajar is let go with a random speed (σ 0.15 m/s) and stops where friction stops it (gap 30 ± 4 mm). The robot reads every drawer's gap through noise (σ 4 mm) and counts it as ajar past 15 mm. With these numbers a note is misread in about 0.5 % of episodes (closed form, `docs/theory.md` section 5).
- Agent: k-bit finite-state controller, Sarsa(λ = 0.9), optimistic initial values (1.5), 20 000 episodes, greedy evaluation on 300 episodes; two exploration schedules (ε from 0.3 or 0.1 down to 0.01), the better on training returns is reported (same protocol as Task C). **Memory wipes**: with probability 0.03 per step the memory goes back to 0. **Tidying probe**: every drawer is pushed shut after step N + D // 2. 3 seeds per cell, mean ± std across seeds.
- **References** (`src/wam/agents/drawer_reference.py`, proofs in `docs/theory.md` section 5): without notes no policy with k bits, stochastic or not, can beat min(1, 2^k / N), and under wipes no policy can beat S*(N, D, w) = (1 + Σ_{j=1}^{N−1} (1 − w)^(N+D−j)) / N; a 2-bit (N = 4) or 1-bit (N = 2) memory reaches it. The hand-built note policy succeeds 0.996 (N = 4) and 0.997 (N = 2), independent of D and w. Both closed forms are checked against simulation in the tests.

Reproduce (4 CPU cores, ~25 min, run at commit `3835b63`; env and agent code are unchanged since, only the reference formulas were fixed in `f487dd9`, and the report script recomputes them):

    python experiments/r2_task_b.py --out docs/results/r2 --episodes 20000 --seeds 3 --eval-episodes 300 --grid delay
    python experiments/r2_task_b_report.py docs/results/r2 docs/figures

Raw per-seed JSON (both schedules): `docs/results/r2/b1_delay.json`. Figure: `docs/figures/r2_task_b_delay.png`. The full table (return, notes per episode, tidying probe, schedule per seed) comes from the report script.

## Results: success against delay

Best possible without notes for that many bits in brackets.

| N | wipes | agent | D = 0 | D = 4 | D = 8 | D = 16 |
|---|---|---|---|---|---|---|
| 2 | 0 | 0 bits, no notes | 0.51 [0.50] | 0.50 [0.50] | 0.51 [0.50] | 0.50 [0.50] |
| 2 | 0 | 1 bit, no notes | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] | 1.00 [1.00] |
| 2 | 0 | note, no memory | 1.00 | 0.99 | 0.99 | 1.00 |
| 2 | 0 | note + 1 bit | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 | 0.03 | 1 bit, no notes | 0.99 [0.98] | 0.94 [0.93] | 0.88 [0.88] | 0.80 [0.80] |
| 2 | 0.03 | note, no memory | 1.00 | 0.99 | 1.00 | 1.00 |
| 2 | 0.03 | note + 1 bit | 1.00 | 1.00 | 0.99 | 1.00 |
| 4 | 0 | 0 bits, no notes | 0.23 [0.25] | 0.25 [0.25] | 0.27 [0.25] | 0.24 [0.25] |
| 4 | 0 | 1 bit, no notes | 0.49 [0.50] | 0.50 [0.50] | 0.50 [0.50] | 0.48 [0.50] |
| 4 | 0 | 2 bits, no notes | 1.00 [1.00] | 1.00 [1.00] | **0.76** [1.00] | **0.64 ± 0.12** [1.00] |
| 4 | 0 | note, no memory | 0.99 | 0.99 | 0.99 | 0.99 |
| 4 | 0 | note + 2 bits | 1.00 | 0.99 | 0.99 | 0.99 |
| 4 | 0.03 | 1 bit, no notes | 0.51 [0.48] | 0.47 [0.45] | 0.43 [0.43] | 0.35 [0.39] |
| 4 | 0.03 | 2 bits, no notes | 0.95 [0.96] | **0.73 ± 0.11** [0.87] | **0.48** [0.80] | **0.32** [0.68] |
| 4 | 0.03 | note, no memory | 0.99 | 0.99 | 0.99 | 0.99 |
| 4 | 0.03 | note + 2 bits | 0.99 | 1.00 | 0.99 | 0.99 |

Std across seeds is ≤ 0.06 where not shown. Bold: learned agent well below the bound (learning failure).

Notes per episode and the tidying probe (selected rows):

| N | D | wipes | agent | notes / ep | success | success, drawers shut |
|---|---|---|---|---|---|---|
| 2 | 0 | 0 | note, no memory | 0.83 | 1.00 | 0.36 ± 0.25 |
| 2 | 16 | 0 | note, no memory | 1.00 | 1.00 | 0.49 |
| 2 | 16 | 0 | note + 1 bit | 1.00 | 1.00 | 0.48 |
| 2 | 16 | 0.03 | 1 bit, no notes | 0 | 0.80 | 0.80 |
| 4 | 0 | 0 | note + 2 bits | 0.35 | 1.00 | 0.66 ± 0.10 |
| 4 | 0 | 0.03 | note + 2 bits | 0.56 | 0.99 | 0.42 ± 0.10 |
| 4 | 4 | 0 | note + 2 bits | 1.00 | 0.99 | 0.27 |
| 4 | 16 | 0 | note, no memory | 1.00 | 0.99 | 0.27 |
| 4 | 16 | 0.03 | note + 2 bits | 1.00 | 0.99 | 0.22 ± 0.15 |
| 4 | 16 | 0 | 2 bits, no notes | 0 | 0.64 | 0.65 |

## Findings
1. **The bounds hold and are reached where the learner works.** Without notes, success never beats 2^k / N (0 bits: 1/N; 1 bit with 4 drawers: 0.50) and, under wipes, never beats S*. With 1 bit and 2 drawers the learned agent sits on S* at every delay (0.99, 0.94, 0.88, 0.80 vs 0.98, 0.93, 0.88, 0.80). One cell is 0.03 above its bound (4 drawers, 1 bit, wipes, D = 0: 0.51 vs 0.48), within the evaluation noise of 900 episodes.
2. **Memory decays with the delay, a note does not.** Under wipes the best possible memory falls with D (4 drawers: 0.96 → 0.68 from D = 0 to 16), because the index has to survive one wipe draw per step. The note agents stay at 0.99–1.00 at every delay, with or without wipes, at a cost of 0.02 per episode. This is the cleanest "how long" result so far: the gap between the note and the best possible memory grows with the delay (0.04 → 0.31 for 4 drawers), and with a note cost c notes pay when c < 2 (0.996 − S*), i.e. up to c ≈ 0.08 at D = 0 and 0.63 at D = 16 (4 drawers, w = 0.03).
3. **Learning to hold a fact across a long delay is hard for the tabular learner; a note removes the problem.** With 4 drawers and no wipes, a 2-bit memory is enough in principle (bound 1.00), yet the learned agent reaches 1.00 only up to D = 4 and drops to 0.76 at D = 8 and 0.64 at D = 16 (one drawer index never learned, success ≈ 3/4). With wipes it falls far below the bound from D = 4 on (0.32 vs 0.68 at D = 16). In pilots (not saved; 1–2 seeds) 50 000 episodes or λ = 0.97 / 1.0 did not fix it. The note agents learn at every delay: the note turns a decision that depends on step j into one that depends on the current observation, so no value has to be carried through D aliased steps. This is a statement about this learner (tabular Sarsa with joint memory actions), not about memory in general; the GRU is the obvious next check.
4. **Mixed agents use memory when the wait is short and notes when it is long.** With 4 drawers and 2 bits, the agent writes 0.35 notes per episode at D = 0 (0.56 with wipes) and keeps the rest in memory, so tidying hurts it less (0.66 vs 0.25). From D = 4 on it writes a note every episode and tidying drops it to chance (0.16–0.27): it keeps no internal backup, as in R1, Task A and Task C. The memoryless agents also over-write slightly: 1.00 notes per episode where 0.75 (4 drawers) or 0.5 (2 drawers) would do, since the last drawer can be the default answer.
5. **Fragility (H5) again, in the opposite direction from wipes.** Pushing the drawers shut mid-delay sends every note user to about 1/N; agents that use only memory keep their success (0.80 → 0.80 and 0.64 → 0.65 in the rows above). World resets hurt notes, memory resets hurt memory.

## Notes that creep shut (vibration grid)

A note in the world is not free of decay either. In the vibration grid every drawer gets a random kick at each delay step (speed σ 0.05 / 0.1 / 0.15 m/s; dry friction stops it within a few millimetres), so the ajar drawer random-walks and can creep below the 15 mm read threshold. Only the unlocked drawer can move. N = 4, no wipes, D = 4 / 8 / 16, 3 seeds, same learner. ~40 min on 4 cores at commit `3835b63`:

    python experiments/r2_task_b.py --out docs/results/r2 --episodes 20000 --seeds 3 --eval-episodes 300 --grid vibration

Raw JSON: `docs/results/r2/b1_vibration.json`. The hand-built note policy is simulated in the same env (3000 episodes, no closed form for the random walk).

| vibration (m/s) | agent | D = 4 | D = 8 | D = 16 |
|---|---|---|---|---|
| 0.05 | note, no memory [hand-built] | 0.99 [0.99] | 0.99 [0.99] | 0.99 [0.99] |
| 0.05 | note + 2 bits | 0.99 | 0.99 | 0.99 |
| 0.05 | 2 bits, no notes | 0.73 ± 0.01 | 0.83 ± 0.12 | 0.75 ± 0.21 |
| 0.1 | note, no memory [hand-built] | 0.98 [0.99] | 0.98 [0.98] | 0.97 [0.96] |
| 0.1 | note + 2 bits | 0.99 | 0.98 | 0.97 |
| 0.1 | 2 bits, no notes | 0.83 ± 0.11 | 0.90 ± 0.12 | 0.58 ± 0.19 |
| 0.15 | note, no memory [hand-built] | 0.96 [0.95] | 0.91 [0.90] | 0.86 [0.86] |
| 0.15 | note + 2 bits | 0.96 | 0.95 | 0.88 |
| 0.15 | 2 bits, no notes | 0.85 ± 0.09 | 0.79 ± 0.01 | 0.72 ± 0.13 |

Findings
6. **Notes decay with the delay too, once the world moves.** At 0.15 m/s the note policy falls from 0.95 to 0.86 between D = 4 and 16; learned note agents sit on the hand-built line (within 0.01). Both stores now decay with the delay, for different reasons: memory through wipes (S*: 0.87 → 0.68 at w = 0.03), notes through the scene (0.95 → 0.86 at 0.15 m/s). Which is better depends on both rates; in this grid notes still win against any memory that loses 3 % per step, and lose against perfect memory. A grid with both wipes and vibration would give the crossover; not run.
7. **Tentative: with unreliable notes the agent keeps some memory.** At 0.15 m/s and D = 8 the agent with notes and 2 bits beats the pure note agent (0.95 vs 0.91) and keeps 0.56 ± 0.20 success when the drawers are pushed shut (vs 0.16 for the pure note agent); at lower vibration it keeps no backup (0.08–0.31). Same direction as Task C's readability sweep (the learner moves information into the more reliable store), but one cell with a large spread; do not claim it yet.
8. **The 2-bit memory without notes is noisier than without vibration (0.58–0.90, stds up to 0.21)** although vibration cannot hurt it in principle (bound 1.00; a rattling unlocked drawer can even give the answer away). Moving drawers change the observed pattern, which splits the tabular agent's states, the same learner limit as the noisy reads in Task C. Not a result about memory.

The tidying probe under vibration gives 0.01–0.38 for the note agents: after tidying, the choice is often made in states the agent rarely saw in training (no drawer reads ajar), where its greedy action is arbitrary. Below chance, so read it as "no backup", not as a number.

## What this means for the paper
- Task B gives the "how long" axis: the advantage of a note over the *best possible* internal memory grows with the delay under memory loss, with a proven bound on the memory side (theory section 5). Together with Task C (how much) this is the core of a workshop figure.
- The learning result (finding 3) is a second, separate argument for notes: they shorten credit assignment. It needs the GRU check before it goes in the paper.
