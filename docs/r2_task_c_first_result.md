# R2 Task C, first result: counting to K with a tally of tokens

Date: 2026-12-19. Tabular learner on primitive actions, as in Task A. The question: when the memory a task needs grows (counting to K needs ⌈log2(K+1)⌉ bits), does a physical note keep working where a fixed internal memory runs out, and what does each cost?

## Setup
- Env `CountToK` (`src/wam/envs/mj_count_to_k.py`): do one action (PRESS: a scoop, a button press) exactly K times, then DONE. +1 if exactly K presses, −1 otherwise; running out of time (2K + 4 steps) also gives −1, so the time-out is never free (unlike `VisitOnce`, see E11).
- Note: K tokens (2 cm cubes) lie on a "to do" line. PRESS_NOTE presses and, in the same motion, slides the next token 5 cm back to a "done" line (a tally), cost 0.02 per token. Tokens settle under MuJoCo contact physics (place noise σ 3 mm) and are read through a noisy pose estimate (σ 5 mm, threshold 2.5 cm). The observation is the number of tokens seen on the "done" line; a plain PRESS leaves no trace.
- Agent: k-bit finite-state controller, Sarsa(λ = 0.9), optimistic initial values (1.5), 20 000 episodes, greedy evaluation on 300 episodes. **Memory wipes**: with probability 0.05 per step the internal memory is reset to 0 (a restart or handover). **Tidying probe**: every token is put back on the "to do" line after step K // 2 + 1.
- **Learner protocol (decided in pilots, applied to every cell):** two exploration schedules (ε from 0.3 or from 0.1 down to 0.01) are trained for every cell and seed, and the one with the higher mean return over the last 2000 *training* episodes is reported. Why: a tally is only correct if *every* press writes a token, so heavy exploration keeps corrupting it (one plain PRESS and "7 tokens" no longer means 7 presses). In pilots (not saved; 20 000 episodes) the memoryless tally agent with ε from 0.3 and no optimism failed in all 4 runs at K = 5 and 7, and with optimism it still failed at K = 7 unless ε started at 0.1; a 3-bit counter at K = 7 learned in 3 of 3 seeds with ε from 0.3 but in 1 of 3 with ε from 0.1. This is the usual difficulty of value learning with aliased observations (Singh, Jaakkola & Jordan 1994). Both schedules are in the JSON; the report script prints the chosen one per seed.
- 3 seeds per cell (0–2 train, 10 000+seed evaluation, 20 000+seed probe), mean ± std across seeds.
- **Reference** (hand-built, analytical): the tally (note every press, no memory) returns 1 − 0.02 K and ignores wipes; an internal counter (needs k ≥ ⌈log2(K+1)⌉) succeeds with probability (1 − wipe)^K, because a wipe after any press restarts its count. Mixtures of notes and memory are not counted, so the reference is not an optimum.

Reproduce (4 CPU cores, ~25 min, at commit `e957037`):

    python experiments/r2_task_c.py --out docs/results/r2 --episodes 20000 --seeds 3 --eval-episodes 300 --grid scaling
    python experiments/r2_task_c_report.py docs/results/r2 docs/figures

Raw per-seed JSON (both schedules): `docs/results/r2/c1_scaling.json`. Figure: `docs/figures/r2_task_c_scaling.png`.

## Results: success

| memory | K = 2 | K = 3 | K = 5 | K = 7 |
|---|---|---|---|---|
| bits needed for a counter | 2 | 2 | 3 | 3 |
| 1 bit, no notes | 0.00 | 0.00 | 0.00 | 0.00 |
| 2 bits, no notes | 1.00 | 1.00 | 0.00 | 0.00 |
| 3 bits, no notes | 1.00 | 1.00 | 1.00 | 1.00 |
| tally, no memory | 1.00 | 1.00 | 1.00 | 1.00 |
| tally + 2 bits | 1.00 | 1.00 | 1.00 | 1.00 |
| *with wipes 0.05 per step* | | | | |
| 2 bits, no notes | 0.90 ± 0.02 | 0.86 ± 0.03 | 0.00 | 0.00 |
| 3 bits, no notes | 0.90 ± 0.01 | 0.86 ± 0.00 | 0.75 ± 0.03 | **0.00** (ideal 0.70) |
| ideal counter (1 − 0.05)^K | 0.90 | 0.86 | 0.77 | 0.70 |
| tally, no memory | 1.00 | 1.00 | 1.00 | 1.00 |
| tally + 2 bits | 1.00 | 0.97 ± 0.03 | 0.92 ± 0.02 | 0.93 ± 0.03 |

0-bit agents without notes always fail (success 0). Std is 0.00 where not shown.

Return, notes per episode and the tidying probe (selected rows; the full table comes from the report script):

| K | wipes | memory | return | reference | notes / ep | success, tokens tidied |
|---|---|---|---|---|---|---|
| 3 | 0 | 2 bits | 1.00 | 1.00 | 0 | 1.00 |
| 3 | 0 | tally | 0.94 | 0.94 | 3.00 | 0.00 |
| 3 | 0 | tally + 2 bits | 0.96 | 1.00 | 2.00 | 0.00 |
| 7 | 0 | 3 bits | 1.00 | 1.00 | 0 | 1.00 |
| 7 | 0 | tally | 0.86 | 0.86 | 7.00 | 0.00 |
| 7 | 0 | tally + 2 bits | 0.91 ± 0.01 | 0.86 | 4.33 | 0.00 |
| 5 | 0.05 | 3 bits | 0.50 ± 0.06 | 0.55 | 0 | 0.76 ± 0.03 |
| 5 | 0.05 | tally | 0.90 | 0.90 | 5.00 | 0.00 |
| 7 | 0.05 | 3 bits | −1.00 | 0.40 | 0 | 0.00 |
| 7 | 0.05 | tally | 0.86 | 0.86 | 7.00 | 0.00 |
| 7 | 0.05 | tally + 2 bits | 0.75 ± 0.05 | 0.86 | 5.36 | 0.00 |

## Findings
1. **Capacity threshold, exactly as counted.** Internal memory succeeds if and only if k ≥ ⌈log2(K+1)⌉: 2 bits count to 3 but not to 5; 3 bits count to 7. The memoryless tally succeeds at every K. A note substitutes for capacity that grows with the task (H4), here with a clean, predictable threshold instead of the gradual drop of Task A.
2. **What the tally costs instead.** The tally pays one note per repetition: return 1 − 0.02 K (0.86 at K = 7), against 1.00 for a big enough counter. Without wipes and with enough bits, notes are pure cost.
3. **Under wipes the counters land on the ideal line.** Learned counters reach (1 − 0.05)^K within noise for K = 2, 3, 5 (0.90, 0.86, 0.75 vs 0.90, 0.86, 0.77); the tally stays at 1.00. Loss of internal state hurts a counter more the longer it has to count; a tally does not care.
4. **Mixing is learned, but not the cheapest mix.** With notes *and* 2 bits, agents split the count: at K = 5 and 7 (beyond 2 bits) they write 3 and 4.3 tokens and keep the rest in memory, which beats the pure tally (0.91 vs 0.86 at K = 7). But the cheapest mix needs far fewer notes: 4 memory states and one token already distinguish 8 counts (one token per 4 presses), and at K = 3 no note is needed at all, yet agents write 2. Cheap notes are over-used again, as in R1. Under wipes the mixed agents keep part of the count in fragile memory and lose to the pure tally (0.75 vs 0.86 at K = 7).
5. **Fragility (H5), in its sharpest form.** Tidying the tokens mid-count drops every agent that uses notes to 0 success: it restarts the count from the table and overshoots. Agents that count internally do not care (1.00, or their wipe level). Tally and counter fail in opposite situations: world reset versus memory reset.
6. **Negative / learning failure.** 3 bits under wipes at K = 7: success 0 (the agent never says DONE and runs out of time), although an ideal counter gets 0.70 success (return 0.40). The other wiped counters learned fine; this one cell is a learning failure, not a property of internal memory.

## Note-cost crossover (C1 cost grid)

Same env, learner and protocol. K = 3 with 2 bits and K = 7 with 3 bits (just enough for an internal counter), notes allowed, note cost 0.02 / 0.05 / 0.15 / 0.3, wipes 0 or 0.05, 3 seeds. Commit `099ae19` (Task C code unchanged since `e957037`), ~10 min on 4 cores:

    python experiments/r2_task_c.py --out docs/results/r2 --episodes 20000 --seeds 3 --eval-episodes 300 --grid cost

Raw JSON: `docs/results/r2/c1_cost.json`.

**Prediction from the two hand-built policies.** Without wipes a counter is free, so any positive note cost should stop the notes. With wipes w, the tally (1 − cK) beats the counter (2(1 − w)^K − 1) when the note cost is below c* = 2(1 − (1 − w)^K) / K: **c* ≈ 0.095 for K = 3 and 0.086 for K = 7** at w = 0.05.

| K | wipes | note cost | notes / ep | return | best pure policy (return) | success, tokens tidied |
|---|---|---|---|---|---|---|
| 3 | 0 | 0.02 | 2.00 | 0.96 | counter (1.00) | 0.00 |
| 3 | 0 | 0.05 | 1.67 | 0.92 ± 0.02 | counter (1.00) | 0.33 ± 0.47 |
| 3 | 0 | 0.15 | 0.67 | 0.90 ± 0.07 | counter (1.00) | 0.67 ± 0.47 |
| 3 | 0 | 0.3 | 0.00 | 1.00 | counter (1.00) | 1.00 |
| 3 | 0.05 | 0.02 | 2.33 | 0.90 ± 0.05 | tally (0.94) | 0.00 |
| 3 | 0.05 | 0.05 | 2.00 | 0.80 ± 0.01 | tally (0.85) | 0.00 |
| 3 | 0.05 | 0.15 | 1.00 | 0.64 ± 0.01 | counter (0.71) | 0.59 ± 0.42 |
| 3 | 0.05 | 0.3 | 0.33 | 0.66 ± 0.13 | counter (0.71) | 0.89 ± 0.00 |
| 7 | 0 | 0.02 | 2.67 | 0.95 ± 0.02 | counter (1.00) | 0.00 |
| 7 | 0 | 0.05 | 2.67 | 0.86 ± 0.03 | counter (1.00) | 0.00 |
| 7 | 0 | 0.15 | 1.00 | 0.85 ± 0.00 | counter (1.00) | 0.33 ± 0.47 |
| 7 | 0 | 0.3 | 1.33 | 0.60 ± 0.14 | counter (1.00) | 0.00 |
| 7 | 0.05 | 0.02 | 3.99 | 0.62 ± 0.02 | tally (0.86) | 0.00 |
| 7 | 0.05 | 0.05 | 2.67 | 0.52 ± 0.02 | tally (0.65) | 0.00 |
| 7 | 0.05 | 0.15 | 1.94 | 0.27 ± 0.03 | counter (0.40) | 0.26 ± 0.36 |
| 7 | 0.05 | 0.3 | 1.00 | −0.33 ± 0.49 | counter (0.40) | 0.50 ± 0.35 |

Success is 1.00 in every row without wipes; with wipes 0.97–0.88 (K = 3) and 0.85–0.49 (K = 7).

Findings
7. **The direction is right.** Notes per episode fall as notes get dearer (K = 3: 2.0 → 1.7 → 0.7 → 0), and wipes keep more notes at the same price (K = 3 at 0.15: 1.0 with wipes vs 0.7 without; at 0.3: 0.3 vs 0). The fewer notes, the less the tidying probe hurts.
8. **But the learned policies are mixtures that lose to the better pure strategy.** Without wipes the agents keep writing 0.7–2.7 cheap notes they do not need (return 0.60–0.96 vs 1.00 for the counter alone); only K = 3 at cost 0.3 drops notes fully. With wipes every cell is below the better pure policy, by 0.04–0.07 at K = 3 and by 0.13–0.73 at K = 7. The predicted switch at c* ≈ 0.09 does not show as a switch: the agent moves gradually and never becomes a pure tally below c*.
9. **Spare memory hurts under wipes.** At K = 7, cost 0.02, wipes 0.05: a memoryless tally agent gets 0.86 (scaling grid), the same agent with 3 bits gets 0.62, because it keeps part of the count in memory that wipes erase. It is trained with the wipes, so this is a learning failure of the tabular learner (a local optimum), not something the task forces.

So for the paper: the capacity threshold (findings 1–3) is clean; the cost trade-off is only qualitatively right with this learner, and a claim about *where* a learned agent switches from memory to notes needs a better learner first (GRU with the priced bottleneck, or more training).

## Caveats
- Tabular learner and primitive actions; the press itself is not simulated, only the tokens.
- The learner protocol picks between two exploration schedules per cell on training returns. Without it, the tally loses at K ≥ 5 for learning reasons alone (pilot, see Setup). The comparison is between memory types each given its better schedule, not with one fixed learner.
- Pose noise is far below the threshold (5 mm vs 25 mm), so reading the tally never fails here. The readability sweep (σ up to 20 mm) is in `docs/theory.md`, section 4: the learned tally follows a closed-form ceiling at K = 3, and the tabular learner breaks for every agent at K = 7 once reads are noisy.
- K is fixed per environment and known to the policy through training; a version where K is shown only at the start (so it must also be remembered) is open.
