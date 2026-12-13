# R1 first result: tabular agents learn to leave notes when internal memory is scarce

Date: 2026-12-13. Everything here is a toy (1D corridor, tabular Sarsa(λ)); it tests the logic of the hypotheses, not manipulation.

## Setup
- Task `VisitOnce(length=6, n_items=3, max_steps=40)`: collect each item once (+1), re-collecting costs −1, uncollected items at the end cost −1 each. Observation = (position, item here, mark here); the collected flag is hidden.
- Notes: `MARK` and `COLLECT_MARK` (collect and set the item aside in one motion) write a persistent, visible mark; each write costs `mark_cost` (0.02 unless stated). "No notes" = writes have no effect.
- Agent: tabular finite-state controller with k bits of internal memory, joint action (env action, next memory), Sarsa(λ=0.9), α=0.1, γ=0.99, ε linearly 0.3→0.01, 20 000 training episodes (`src/wam/agents/fsc.py`).
- Evaluation: greedy policy, 500 episodes on a fresh env seed. **Scramble probe**: same policy, all marks erased after step 10 (someone tidied up).
- 5 seeds per cell, mean ± std across seeds. Success = every item collected at least once (does not penalize re-collection; see return and re-collections).

Reproduce (CPU, ~8 min on 2 cores):

    python experiments/r1_marks.py --out docs/results/r1 --episodes 20000 --seeds 5 --eval-episodes 500
    python experiments/r1_report.py docs/results/r1
    python experiments/r1_plots.py docs/results/r1 docs/figures

Seeds 0–4 (train), 10 000+seed (eval), 20 000+seed (scramble). Results produced at commit `4923cee`; raw per-seed JSON in `docs/results/r1/`.

![notes vs internal memory](figures/r1_notes_vs_internal_memory.png)
![note cost crossover](figures/r1_note_cost_crossover.png)

## Findings
1. **H1 (substitution) holds in the toy.** With no internal memory (k=0) the agent fails without notes (success 0.00) and succeeds with them (1.00, return 2.91 ± 0.01). It learns to write notes from reward alone; nothing rewards marking itself.
2. **H3 (robustness) holds, clearly.** With interruptions (random teleport, p=0.1 per step), notes beat internal memory at every budget: k=3 internal only reaches 0.66 ± 0.09 success vs 0.96 ± 0.01 with notes; a memoryless agent with notes (0.85 ± 0.17) beats 3 bits of internal memory without them. Under internal-memory wipes (p=0.2 per step, k=2) internal-only drops to 0.55 ± 0.18, with notes stays at 0.96 ± 0.01.
3. **H2 (trade-off) holds: a clean crossover.** With k=2, notes per episode fall from 8.1 (cost 0) to 0.4 (cost 0.5) and 0.0 (cost 0.9), and the agent switches to internal memory with no loss (return 3.00). With k=0 the agent keeps writing ~3 notes (one per item) even when each costs 0.9 — it has no alternative.
4. **H5 (fragility) is real.** Erasing notes mid-episode causes re-collections (e.g. interruptions, k=0: return 2.50 → 0.70, 1.75 re-collections per episode). Agents with spare internal memory (k=3) **still rely on the notes** when notes are cheap (1.83 re-collections after erasure): they do not keep an internal backup.

## Caveats / negative results (keep in the paper)
- **Over-marking**: with cheap notes agents write 5–8 notes for 3 items (marks on empty cells, repeated marks). Not harmful here, but the "one note per event" picture is too clean. Measure note efficiency in later tasks.
- **Without interruptions the task needs only ~1 bit** (remember "I just collected here"); k=1 already gets 0.84 and k=2 gets 1.00. The substantive evidence is the interruption / wipe setting.
- **The combined `COLLECT_MARK` action matters.** With separate COLLECT and MARK a memoryless deterministic policy cannot solve the task (identical observation before and after COLLECT). We gave the agent the combined action on purpose (a note is a variant of how the object is put down); this design choice must be stated and ablated.
- **Success rate hides the scramble effect** (it counts items collected at least once). Use return and re-collections for the probe. Re-collections after erasure also depend on whether the policy revisits cells, so a low number (k=0, cost 0.9) can mean "never comes back", not "does not rely on notes".
- Tabular Sarsa(λ) is not optimal for POMDPs; internal-memory agents might do better with a better learner (e.g. policy gradient, or a GRU). R3 baselines must check this before claiming H3 in general.
- One environment size (L=6, N=3). Scaling in N (H4) not tested yet.

## Tables
### e1_memory_vs_marks

`python experiments/r1_marks.py --out docs/results/r1 --episodes 20000 --seeds 5 --eval-episodes 500` at commit 4923cee

| interrupt | marks | k | eval.success | eval.return | eval.marks | eval.recollect | eval_scrambled.return | eval_scrambled.recollect |
|---|---|---|---|---|---|---|---|---|
| 0.0 | False | 0 | 0.00 ± 0.00 | -3.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -3.00 ± 0.00 | 0.00 ± 0.00 |
| 0.0 | False | 1 | 0.84 ± 0.21 | 2.68 ± 0.41 | 0.00 ± 0.00 | 0.00 ± 0.00 | 2.66 ± 0.44 | 0.00 ± 0.00 |
| 0.0 | False | 2 | 1.00 ± 0.00 | 3.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 3.00 ± 0.00 | 0.00 ± 0.00 |
| 0.0 | False | 3 | 1.00 ± 0.00 | 3.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 3.00 ± 0.00 | 0.00 ± 0.00 |
| 0.0 | True | 0 | 1.00 ± 0.00 | 2.91 ± 0.01 | 4.71 ± 0.41 | 0.00 ± 0.00 | 2.43 ± 0.15 | 0.45 ± 0.14 |
| 0.0 | True | 1 | 0.99 ± 0.02 | 2.89 ± 0.04 | 4.75 ± 0.58 | 0.00 ± 0.00 | 2.02 ± 0.70 | 0.80 ± 0.56 |
| 0.0 | True | 2 | 0.99 ± 0.02 | 2.86 ± 0.05 | 5.96 ± 1.21 | 0.00 ± 0.00 | 1.71 ± 0.31 | 1.13 ± 0.31 |
| 0.0 | True | 3 | 1.00 ± 0.00 | 2.89 ± 0.02 | 5.52 ± 1.13 | 0.00 ± 0.00 | 1.93 ± 0.27 | 0.94 ± 0.26 |
| 0.1 | False | 0 | 0.00 ± 0.00 | -3.66 ± 1.32 | 0.00 ± 0.00 | 0.79 ± 1.58 | -3.59 ± 1.18 | 0.73 ± 1.45 |
| 0.1 | False | 1 | 0.19 ± 0.20 | -0.54 ± 1.21 | 0.00 ± 0.00 | 1.00 ± 0.70 | -0.63 ± 1.25 | 1.08 ± 0.72 |
| 0.1 | False | 2 | 0.51 ± 0.22 | 1.05 ± 0.24 | 0.00 ± 0.00 | 0.78 ± 0.33 | 1.08 ± 0.25 | 0.75 ± 0.32 |
| 0.1 | False | 3 | 0.66 ± 0.09 | 1.60 ± 0.20 | 0.00 ± 0.00 | 0.59 ± 0.05 | 1.60 ± 0.22 | 0.62 ± 0.06 |
| 0.1 | True | 0 | 0.85 ± 0.17 | 2.50 ± 0.54 | 6.67 ± 3.62 | 0.00 ± 0.00 | 0.70 ± 0.17 | 1.75 ± 0.32 |
| 0.1 | True | 1 | 0.89 ± 0.03 | 2.61 ± 0.10 | 6.82 ± 2.27 | 0.00 ± 0.00 | 1.01 ± 0.14 | 1.56 ± 0.10 |
| 0.1 | True | 2 | 0.94 ± 0.03 | 2.71 ± 0.06 | 7.23 ± 0.75 | 0.00 ± 0.00 | 1.14 ± 0.18 | 1.53 ± 0.14 |
| 0.1 | True | 3 | 0.96 ± 0.01 | 2.80 ± 0.02 | 6.05 ± 0.58 | 0.00 ± 0.00 | 0.92 ± 0.11 | 1.83 ± 0.11 |

### e2_mark_cost

`python experiments/r1_marks.py --out docs/results/r1 --episodes 20000 --seeds 5 --eval-episodes 500` at commit 4923cee

| k | mark_cost | eval.success | eval.return | eval.marks | eval.recollect | eval_scrambled.return | eval_scrambled.recollect |
|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.96 ± 0.09 | 2.91 ± 0.17 | 4.79 ± 0.68 | 0.00 ± 0.00 | 2.42 ± 0.35 | 0.51 ± 0.23 |
| 0 | 0.1 | 0.96 ± 0.09 | 2.51 ± 0.21 | 4.08 ± 0.50 | 0.00 ± 0.00 | 2.16 ± 0.52 | 0.31 ± 0.28 |
| 0 | 0.25 | 0.90 ± 0.21 | 1.77 ± 0.60 | 3.47 ± 0.67 | 0.00 ± 0.00 | 1.58 ± 0.63 | 0.15 ± 0.13 |
| 0 | 0.5 | 1.00 ± 0.00 | 1.45 ± 0.10 | 3.10 ± 0.20 | 0.00 ± 0.00 | 1.35 ± 0.20 | 0.07 ± 0.13 |
| 0 | 0.9 | 1.00 ± 0.00 | 0.30 ± 0.00 | 3.00 ± 0.00 | 0.00 ± 0.00 | 0.30 ± 0.00 | 0.00 ± 0.00 |
| 2 | 0.0 | 0.98 ± 0.03 | 2.95 ± 0.06 | 8.06 ± 1.53 | 0.00 ± 0.00 | 1.85 ± 0.18 | 1.11 ± 0.20 |
| 2 | 0.1 | 0.99 ± 0.02 | 2.65 ± 0.07 | 3.26 ± 0.40 | 0.00 ± 0.00 | 1.66 ± 0.47 | 0.88 ± 0.42 |
| 2 | 0.25 | 0.90 ± 0.19 | 2.10 ± 0.61 | 2.23 ± 0.47 | 0.00 ± 0.00 | 1.35 ± 1.02 | 0.59 ± 0.33 |
| 2 | 0.5 | 1.00 ± 0.00 | 2.80 ± 0.24 | 0.39 ± 0.48 | 0.00 ± 0.00 | 2.74 ± 0.34 | 0.04 ± 0.09 |
| 2 | 0.9 | 1.00 ± 0.00 | 3.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 3.00 ± 0.00 | 0.00 ± 0.00 |

### e3_memory_wipe

`python experiments/r1_marks.py --out docs/results/r1 --episodes 20000 --seeds 5 --eval-episodes 500` at commit 4923cee

| marks | wipe | eval.success | eval.return | eval.marks | eval.recollect | eval_scrambled.return | eval_scrambled.recollect |
|---|---|---|---|---|---|---|---|
| False | 0.0 | 1.00 ± 0.00 | 3.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 3.00 ± 0.00 | 0.00 ± 0.00 |
| False | 0.05 | 0.95 ± 0.02 | 2.79 ± 0.01 | 0.00 ± 0.00 | 0.10 ± 0.03 | 2.77 ± 0.04 | 0.10 ± 0.03 |
| False | 0.2 | 0.55 ± 0.18 | 1.65 ± 0.45 | 0.00 ± 0.00 | 0.34 ± 0.14 | 1.64 ± 0.48 | 0.34 ± 0.16 |
| True | 0.0 | 0.99 ± 0.02 | 2.86 ± 0.05 | 5.96 ± 1.21 | 0.00 ± 0.00 | 1.71 ± 0.31 | 1.13 ± 0.31 |
| True | 0.05 | 0.96 ± 0.04 | 2.76 ± 0.11 | 8.10 ± 1.83 | 0.00 ± 0.01 | 1.73 ± 0.21 | 0.99 ± 0.24 |
| True | 0.2 | 0.96 ± 0.01 | 2.79 ± 0.06 | 6.06 ± 1.79 | 0.00 ± 0.00 | 1.66 ± 0.17 | 1.12 ± 0.15 |

