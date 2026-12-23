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

**Correction (2026-12-23).** In this grid the env also kicked the *shut* unlocked drawer (locked ones cannot move), so it could creep out and show the answer without any note: a policy with no memory and no note scores 0.34 / 0.59 / 0.74 at 0.1 / 0.2 / 0.3 m/s (D 16, 400 episodes; chance 0.25). No claim below compares an agent in this grid with S* (it has no wipes), and the note numbers barely change once shut drawers sit on a catch (hand-built note, D 16, 0.15 m/s: 0.86 here, 0.85 with the catch). But finding 8's "a rattling unlocked drawer can even give the answer away" is exactly that leak, and finding 6's comparison with S* (a bound for a scene that shows nothing) is only valid with the catch. The crossover (`docs/r2_task_b_crossover.md`) uses the catch (`vibrate_shut=False`) and checks the leak in every cell.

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
- ~~The learning result (finding 3) is a second, separate argument for notes: they shorten credit assignment. It needs the GRU check before it goes in the paper.~~ Checked (next section): a GRU holds the drawer across every delay with 4 drawers, so finding 3 is a property of tabular Sarsa and stays out of the paper as a general claim. What survives is smaller: allowing notes cuts the training needed at long delays, and with 8 drawers and D = 64 the GRU without notes does not get there within the budget.

## A recurrent learner on Task B (GRU, b2)

Question: is the tabular learner's failure at long delays (finding 3) a property of the task or of the learner? Same `DrawerRecall` env, learned by the NumPy GRU actor-critic of R1 / Task A (`wam.agents.gru_pg`), input `encode_drawer_recall` (one-hot stage, front drawer open, ajar bit of each drawer). Wipes reset the hidden state to zero after a step with probability w, as in `FSCAgent`, so the bound S* of theory section 5 applies unchanged.

Grid: N ∈ {4, 8} drawers, D ∈ {0, 4, 16, 64}, w ∈ {0, 0.03}, note cost 0.02; GRU with and without notes at hidden 16 and 64, and a memoryless control (notes allowed, hidden state reset every step). 96 000 training episodes (batches of 32), learning rate 1e-2 (hidden 16) or 3e-3 (hidden 64) fixed from a pilot at N = 4, D = 16; 3 seeds; stochastic evaluation on 500 episodes; the clearing probe pushes every drawer shut at step N + D // 2. "Episodes to 90 %": training episodes until the training return first gets 90 % of the way from −1 to the reference return (mean over seeds; a seed that never gets there counts as the full 96 000).

Command (commit `d106eb3`, seeds 0–2):

    python experiments/r2_gru_task_b.py --out docs/results/r2 --episodes 96000 --seeds 3 --eval-episodes 500
    python experiments/r2_gru_task_b_report.py docs/results/r2 docs/figures

Results: `docs/results/r2/b2_gru.json`, full table from the report script; figure `docs/figures/r2_task_b_gru.png`. Selected rows (hidden 16 / 64 where they differ):

| N | D | wipe | GRU, no notes | bound | GRU + notes | notes / ep | episodes to 90 % (k), no notes vs notes |
|---|---|---|---|---|---|---|---|
| 4 | 16 | 0 | 1.00 / 1.00 | 1.00 | 1.00 / 0.99 | 0.32 / 0.34 | 21 / 21 vs 15 / 13 |
| 4 | 64 | 0 | 1.00 / 1.00 | 1.00 | 1.00 / 1.00 | 0.34 / 0.45 | 31 / 32 vs 22 / 21 |
| 8 | 16 | 0 | 1.00 / 1.00 | 1.00 | 0.99 / 1.00 | 0.35 / 1.00 | 52 / 57 vs 41 / 37 |
| 8 | 64 | 0 | 0.73 ± 0.08 / 0.75 ± 0.17 | 1.00 | 0.99 / 0.99 | 0.12 / 0.96 | 96 (3 never) / 94 (2 never) vs 84 / 74 |
| 4 | 4 | 0.03 | 0.87 / 0.84 | 0.87 | 1.00 / 1.00 | 0.77 / 0.85 | |
| 4 | 16 | 0.03 | 0.70 / 0.66 | 0.68 | 1.00 / 1.00 | 1.00 / 1.00 | |
| 4 | 64 | 0.03 | 0.33 / 0.27 | 0.35 | 1.00 / 1.00 | 0.92 / 1.00 | |
| 8 | 16 | 0.03 | 0.52 / 0.54 | 0.60 | 0.99 / 0.99 | 1.00 / 1.00 | |
| 8 | 64 | 0.03 | 0.12 / 0.12 | 0.24 | 0.98 / 0.98 | 0.98 / 1.00 | |

The memoryless control reaches 0.99 in every cell (one note per episode) and drops to 0.03–0.11 when the drawers are pushed shut.

Findings
9. **The tabular failure is a learner limit.** With 4 drawers and no wipes the GRU without notes reaches 1.00 at every delay up to 64, at both sizes and in every seed, where 2-bit tabular Sarsa got 0.64 at D = 16. With 8 drawers it reaches 1.00 up to D = 16. This is the expected result (Ni et al. 2023 test recurrent agents on T-Maze memory lengths well beyond ours; exact variant and lengths to check before citing) and it removes finding 3 as a general claim.
10. **The memory bound is reached by a second learner.** Under wipes the GRU without notes sits on S* or below it in every cell: on it for 4 drawers up to D = 16 (0.87 vs 0.87 at D = 4, 0.70 / 0.66 vs 0.68 at D = 16), below it at the longest waits (4 drawers, D = 64: 0.27–0.33 vs 0.35; 8 drawers, D = 16 and 64: 0.52–0.54 vs 0.60 and 0.12 vs 0.24). The highest cell (0.70 vs 0.68) was retrained with the same seeds and re-evaluated on 5000 fresh episodes per seed (10 × 500, env seeds 30000 + 100 × seed + batch): 0.677, 0.680, 0.686 against S* = 0.684 (a one-off check, not saved in the JSON). No cell beats the bound, as the theory says. Note agents stay at 0.98–1.00 at every delay. So the "how long" result (finding 2) no longer rests on tabular Sarsa.
11. **Allowing notes shortens training at long waits (mechanism untested).** Without wipes the GRU that may write notes gets to 90 % with less training than without from D = 16 on (4 drawers: 13–22k vs 21–32k episodes; 8 drawers, D = 16: 37–41k vs 52–57k). At 8 drawers and D = 64 the GRU without notes stays at 0.73–0.75 (bound 1.00; 5 of 6 seeds never reach 90 % in 96k episodes) while note agents reach 0.99. This is a budget statement: longer training might close it (not run). The gain is not clearly *from* the notes: the 4-drawer note agents write 0.32–0.45 notes per episode and keep 0.90–0.99 when the drawers are cleared, and at 8 drawers, D = 64 the hidden-16 note agent writes 0.12 notes per episode and keeps 0.98 when cleared, so it solved the task mostly from memory. At short waits there is no difference.
12. **With 4 drawers and reliable memory the GRU mostly uses memory; with lossy memory it writes a note and keeps a backup read from the note.** Without wipes, the GRU with notes writes 0.04–0.45 notes per episode at 4 drawers (it keeps the index in memory; tidying costs little). Not at 8 drawers with hidden 64, which writes 0.96–1.00 notes per episode from D = 16 on and drops to 0.35–0.59 when the drawers are cleared. With wipes it writes a note almost every episode (0.73–1.00). Unlike the tabular agents (finding 4), it then keeps an internal backup: when the drawers are pushed shut it keeps 0.98 (D = 0) and 0.93 (D = 4) with 4 drawers, *above* the best memory without notes (0.96, 0.87). That is only possible if it reads the note into memory before the clear: a backup refreshed at the last moment the note is seen has to survive about D − D // 2 + 1 wipes, success ≈ (1 − w)^(D − D//2 + 1) + (1 − (1 − w)^(D − D//2 + 1)) / N = 0.98, 0.93 (4 drawers, D = 0, 4), which matches. At longer waits the backup gets weaker than that line (D = 16: 0.59–0.61 vs 0.82) and at D = 64 there is none (0.26–0.29, chance 0.25). At 8 drawers it is on the line at D = 0 (0.95–0.97 vs 0.97) and below it from D = 4 (0.57–0.82 vs 0.92; D = 16: 0.19–0.24 vs 0.79; D = 64: 0.12–0.13, chance). Interpretation, 3 seeds: the learner moves information into the more reliable store and, at short waits, keeps the other as a partial backup, the same direction as Task C's readability sweep and finding 7.

What changes for the paper
- Finding 3 goes out. Allowing notes shortens training at long delays (finding 11), a modest, budget-dependent effect with an untested mechanism; it can be a sentence, not a claim.
- Finding 2 (the advantage of a note over the best possible memory grows with the delay under memory loss) is now backed by the proof and by two learners that reach the bound at short and medium delays (the GRU stays below it at the longest ones).
- Finding 12 is a new, testable picture of mixed storage for the paper's discussion: with free memory the policy keeps facts inside; with lossy memory it writes them into the world and refreshes an internal copy from them. It needs more seeds and a probe that clears the note earlier or later before it is a claim.
