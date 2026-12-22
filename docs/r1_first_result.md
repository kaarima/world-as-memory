# R1 first result: tabular agents learn to leave notes when internal memory is scarce

> **Update (session 3, same day): finding 2 is weaker than first stated.** With a GRU of 64 hidden units, internal memory handles interruptions as well as notes do. Notes keep a clear advantage only (a) when internal capacity is small and (b) when internal memory is *lost* (wipes), at every capacity tested. See "Follow-up" below.

Date: 2026-12-13. Everything here is a toy (1D corridor, tabular Sarsa(λ)); it tests the logic of the hypotheses, not manipulation.

## Setup
- Task `VisitOnce(length=6, n_items=3, max_steps=40)`: collect each item once (+1), re-collecting costs −1, uncollected items at the end cost −1 each. Observation = (position, item here, mark here); the collected flag is hidden.
- Notes: `MARK` and `COLLECT_MARK` (collect and set the item aside in one motion) write a persistent, visible mark; each write costs `mark_cost` (0.02 unless stated). "No notes" = writes have no effect.
- Agent: tabular finite-state controller with k bits of internal memory, joint action (env action, next memory), Sarsa(λ=0.9), α=0.1, γ=0.99, ε linearly 0.3→0.01, 20 000 training episodes (`src/wam/agents/fsc.py`).
- Evaluation: greedy policy, 500 episodes on a fresh env seed. **Scramble probe**: same policy, all marks erased after step 10 (someone tidied up).
- 5 seeds per cell, mean ± std across seeds. Success = every item collected at least once (does not penalize re-collection; see return and re-collections).

Reproduce (CPU, 2 cores: e1–e3 ~8 min, e4 ~4 min, e5 ~10 min, e6 ~25 min):

    python experiments/r1_marks.py --out docs/results/r1 --episodes 20000 --seeds 5 --eval-episodes 500 --only e1 e2 e3
    python experiments/r1_marks.py --out docs/results/r1 --episodes 20000 --seeds 5 --eval-episodes 500 --only e4 e5
    python experiments/r1_gru.py --out docs/results/r1 --episodes 96000 --seeds 5 --eval-episodes 500
    python experiments/r1_report.py docs/results/r1
    python experiments/r1_plots.py docs/results/r1 docs/figures

Seeds 0–4 (train), 10 000+seed (eval), 20 000+seed (scramble). e1–e3 produced at commit `4923cee`, e4–e5 at `ff9569e`, e6 at `d89732c` (each JSON records its command and commit); raw per-seed JSON in `docs/results/r1/`.

![notes vs internal memory](figures/r1_notes_vs_internal_memory.png)
![note cost crossover](figures/r1_note_cost_crossover.png)

## Findings
1. **H1 (substitution) holds in the toy.** With no internal memory (k=0) the agent fails without notes (success 0.00) and succeeds with them (1.00, return 2.91 ± 0.01). It learns to write notes from reward alone; nothing rewards marking itself.
2. **H3 (robustness) holds for tabular agents; only partly for a GRU (see Follow-up).** With interruptions (random teleport, p=0.1 per step), notes beat internal memory at every budget: k=3 internal only reaches 0.66 ± 0.09 success vs 0.96 ± 0.01 with notes; a memoryless agent with notes (0.85 ± 0.17) beats 3 bits of internal memory without them. Under internal-memory wipes (p=0.2 per step, k=2) internal-only drops to 0.55 ± 0.18, with notes stays at 0.96 ± 0.01.
3. **H2 (trade-off) holds: a clean crossover.** With k=2, notes per episode fall from 8.1 (cost 0) to 0.4 (cost 0.5) and 0.0 (cost 0.9), and the agent switches to internal memory with no loss (return 3.00). With k=0 the agent keeps writing ~3 notes (one per item) even when each costs 0.9 — it has no alternative.
4. **H5 (fragility) is real.** Erasing notes mid-episode causes re-collections (e.g. interruptions, k=0: return 2.50 → 0.70, 1.75 re-collections per episode). Agents with spare internal memory (k=3) **still rely on the notes** when notes are cheap (1.83 re-collections after erasure): they do not keep an internal backup.

## Caveats / negative results (keep in the paper)
- **Over-marking**: with cheap notes agents write 5–8 notes for 3 items (marks on empty cells, repeated marks). Not harmful here, but the "one note per event" picture is too clean. Measure note efficiency in later tasks.
- **Without interruptions the task needs only ~1 bit** (remember "I just collected here"); k=1 already gets 0.84 and k=2 gets 1.00. The substantive evidence is the interruption / wipe setting.
- **The combined `COLLECT_MARK` action matters.** With separate COLLECT and MARK a memoryless deterministic policy cannot solve the task (identical observation before and after COLLECT). We gave the agent the combined action on purpose (a note is a variant of how the object is put down); this design choice must be stated and ablated.
- **Success rate hides the scramble effect** (it counts items collected at least once). Use return and re-collections for the probe. Re-collections after erasure also depend on whether the policy revisits cells, so a low number (k=0, cost 0.9) can mean "never comes back", not "does not rely on notes".
- Tabular Sarsa(λ) is not optimal for POMDPs. Checked in the follow-up: a GRU does much better without notes.

## Follow-up (session 3): ablation, scaling, GRU baseline

![ablation and scaling](figures/r1_ablation_scaling.png)
![GRU capacity](figures/r1_gru_capacity.png)

**E4: note as a separate step (ablation of the combined collect-and-mark action).** With `combined_note=False` a note costs its own MARK step.
- k=0 fails (success 0.00), as predicted: the observation is the same before and after COLLECT, so a memoryless policy cannot do "collect, then mark".
- With k≥1 the agent still learns to write notes (2–3 per episode without interruptions, close to one per item and less over-marking than with the combined action; 5–6 with interruptions).
- With interruptions, separate notes help less than combined ones: success 0.54 / 0.75 / 0.68 for k=1/2/3, against 0.89 / 0.94 / 0.96 combined and 0.19 / 0.51 / 0.66 without notes.
- **Implication for R2:** what matters is that the note is a cheap variant of an action the robot does anyway (where and how an object is put down). In the MuJoCo tasks, design notes as variants of the place pose, not as extra primitives.

**E5: scaling in the number of items** (corridor of 8, 60 steps, interruptions p=0.1, tabular).
- Without notes, success falls with N even with 3 bits: 0.24 → 0.15 → 0.06 → 0.06 for N = 2…5.
- With notes and k=3: 0.94 → 0.94 → 0.91 → 0.88, nearly flat.
- With notes and k=0: 0.86 → 0.80 → 0.62 → 0.61. The memoryless agent struggles with navigation in the longer corridor (which way to sweep), not with remembering items. So a few internal bits are still useful *alongside* notes.
- This supports H4 for the tabular learner (for N≤5 only). The GRU version of this scaling test is not run yet.

**E6: GRU actor-critic baseline** (NumPy, BPTT, 96 000 episodes, hidden 4/16/64, sampled actions at evaluation).
- **Interruptions:** without notes, return is 0.43 / 2.68 / 2.96 for 4 / 16 / 64 units; with notes 2.89 / 2.93 / 2.94. **At 64 units internal memory matches notes (negative result for H3).** The tabular gap came from limited capacity and a weak learner, not from interruptions as such.
- **Memory wipes (p=0.2 per step):** without notes 0.28 / 0.82 / 0.97 success, return −0.13 / 2.03 / 2.21 (re-collections after a wipe); with notes 0.99–1.00 success, return 2.90–2.94 at every size. **Robustness to internal-state loss is where notes clearly win.**
- **Reliance on notes shrinks with capacity:** after notes are erased, re-collections drop from 2.41 (4 units) to 0.76 (64 units) with interruptions. Large networks keep an internal backup, while small ones rely entirely on the notes. Large GRUs also write almost exactly one note per item (3.1 per episode).

**Revised claims (proposed):**
1. Learned physical notes substitute for internal memory *capacity*. This is the write-side counterpart of Martin et al. 2026; supported for both learners.
2. Notes make policies robust to *loss* of internal state (restarts, handovers). Supported at every capacity tested.
3. Notes do **not** beat a large enough recurrent memory on interruptions alone. Report this.
4. Notes are fragile to erasure; reliance falls with capacity.

**Still open:** the GRU scaling in N; soft per-bit cost for the GRU (e.g. an information bottleneck on h); more seeds where variance is large (tabular k=0).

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

### e4_separate_note

`python experiments/r1_marks.py --out docs/results/r1 --episodes 20000 --seeds 5 --eval-episodes 500 --only e4` at commit ff9569e

| interrupt | combined_note | k | eval.success | eval.return | eval.marks | eval.recollect | eval_scrambled.return | eval_scrambled.recollect |
|---|---|---|---|---|---|---|---|---|
| 0.0 | False | 0 | 0.00 ± 0.00 | -3.01 ± 0.01 | 0.50 ± 0.33 | 0.00 ± 0.00 | -3.02 ± 0.01 | 0.00 ± 0.00 |
| 0.0 | False | 1 | 1.00 ± 0.00 | 2.94 ± 0.02 | 2.90 ± 1.09 | 0.00 ± 0.00 | 2.73 ± 0.16 | 0.20 ± 0.14 |
| 0.0 | False | 2 | 1.00 ± 0.00 | 2.94 ± 0.01 | 2.92 ± 0.43 | 0.00 ± 0.00 | 2.65 ± 0.16 | 0.24 ± 0.14 |
| 0.0 | False | 3 | 1.00 ± 0.00 | 2.96 ± 0.03 | 1.86 ± 1.44 | 0.00 ± 0.00 | 2.83 ± 0.28 | 0.12 ± 0.25 |
| 0.0 | True | 0 | 1.00 ± 0.00 | 2.91 ± 0.01 | 4.71 ± 0.41 | 0.00 ± 0.00 | 2.43 ± 0.15 | 0.45 ± 0.14 |
| 0.0 | True | 1 | 0.99 ± 0.02 | 2.89 ± 0.04 | 4.75 ± 0.58 | 0.00 ± 0.00 | 2.02 ± 0.70 | 0.80 ± 0.56 |
| 0.0 | True | 2 | 0.99 ± 0.02 | 2.86 ± 0.05 | 5.96 ± 1.21 | 0.00 ± 0.00 | 1.71 ± 0.31 | 1.13 ± 0.31 |
| 0.0 | True | 3 | 1.00 ± 0.00 | 2.89 ± 0.02 | 5.52 ± 1.13 | 0.00 ± 0.00 | 1.93 ± 0.27 | 0.94 ± 0.26 |
| 0.1 | False | 0 | 0.00 ± 0.00 | -3.04 ± 0.01 | 2.02 ± 0.65 | 0.00 ± 0.00 | -3.06 ± 0.02 | 0.00 ± 0.00 |
| 0.1 | False | 1 | 0.54 ± 0.21 | 1.54 ± 0.56 | 4.72 ± 0.66 | 0.18 ± 0.05 | 0.91 ± 0.48 | 0.92 ± 0.21 |
| 0.1 | False | 2 | 0.75 ± 0.10 | 2.10 ± 0.26 | 6.11 ± 1.77 | 0.20 ± 0.07 | 1.33 ± 0.10 | 1.06 ± 0.26 |
| 0.1 | False | 3 | 0.68 ± 0.03 | 1.67 ± 0.16 | 4.59 ± 1.45 | 0.47 ± 0.14 | 1.32 ± 0.23 | 0.96 ± 0.22 |
| 0.1 | True | 0 | 0.85 ± 0.17 | 2.50 ± 0.54 | 6.67 ± 3.62 | 0.00 ± 0.00 | 0.70 ± 0.17 | 1.75 ± 0.32 |
| 0.1 | True | 1 | 0.89 ± 0.03 | 2.61 ± 0.10 | 6.82 ± 2.27 | 0.00 ± 0.00 | 1.01 ± 0.14 | 1.56 ± 0.10 |
| 0.1 | True | 2 | 0.94 ± 0.03 | 2.71 ± 0.06 | 7.23 ± 0.75 | 0.00 ± 0.00 | 1.14 ± 0.18 | 1.53 ± 0.14 |
| 0.1 | True | 3 | 0.96 ± 0.01 | 2.80 ± 0.02 | 6.05 ± 0.58 | 0.00 ± 0.00 | 0.92 ± 0.11 | 1.83 ± 0.11 |

### e5_scaling

`python experiments/r1_marks.py --out docs/results/r1 --episodes 20000 --seeds 5 --eval-episodes 500 --only e5` at commit ff9569e

| n_items | marks | k | eval.success | eval.return | eval.marks | eval.recollect | eval_scrambled.return | eval_scrambled.recollect |
|---|---|---|---|---|---|---|---|---|
| 2 | False | 0 | 0.00 ± 0.00 | -3.88 ± 2.63 | 0.00 ± 0.00 | 2.05 ± 2.83 | -3.85 ± 2.64 | 2.02 ± 2.84 |
| 2 | False | 2 | 0.24 ± 0.11 | -0.45 ± 0.30 | 0.00 ± 0.00 | 0.45 ± 0.15 | -0.49 ± 0.26 | 0.48 ± 0.16 |
| 2 | False | 3 | 0.24 ± 0.15 | -0.44 ± 0.29 | 0.00 ± 0.00 | 0.44 ± 0.28 | -0.53 ± 0.24 | 0.49 ± 0.31 |
| 2 | True | 0 | 0.86 ± 0.09 | 1.58 ± 0.20 | 5.53 ± 0.77 | 0.00 ± 0.00 | 0.53 ± 0.14 | 0.99 ± 0.18 |
| 2 | True | 2 | 0.93 ± 0.05 | 1.69 ± 0.08 | 8.50 ± 2.34 | 0.00 ± 0.00 | 0.76 ± 0.09 | 0.89 ± 0.04 |
| 2 | True | 3 | 0.94 ± 0.04 | 1.72 ± 0.11 | 7.63 ± 1.46 | 0.01 ± 0.01 | 0.72 ± 0.04 | 0.95 ± 0.05 |
| 3 | False | 0 | 0.00 ± 0.00 | -3.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | -3.00 ± 0.00 | 0.00 ± 0.00 |
| 3 | False | 2 | 0.12 ± 0.05 | -0.65 ± 0.50 | 0.00 ± 0.00 | 0.55 ± 0.16 | -0.59 ± 0.50 | 0.59 ± 0.21 |
| 3 | False | 3 | 0.15 ± 0.08 | -0.48 ± 0.60 | 0.00 ± 0.00 | 0.83 ± 0.36 | -0.47 ± 0.59 | 0.81 ± 0.41 |
| 3 | True | 0 | 0.80 ± 0.16 | 2.32 ± 0.41 | 8.24 ± 4.09 | 0.00 ± 0.00 | 0.96 ± 0.12 | 1.31 ± 0.30 |
| 3 | True | 2 | 0.91 ± 0.05 | 2.64 ± 0.07 | 8.87 ± 1.86 | 0.00 ± 0.00 | 1.26 ± 0.08 | 1.35 ± 0.06 |
| 3 | True | 3 | 0.94 ± 0.02 | 2.69 ± 0.04 | 7.87 ± 1.53 | 0.02 ± 0.02 | 1.15 ± 0.06 | 1.55 ± 0.04 |
| 4 | False | 0 | 0.00 ± 0.00 | -6.59 ± 3.18 | 0.00 ± 0.00 | 2.89 ± 3.55 | -6.67 ± 3.36 | 2.97 ± 3.74 |
| 4 | False | 2 | 0.06 ± 0.04 | -0.73 ± 0.52 | 0.00 ± 0.00 | 0.78 ± 0.29 | -0.76 ± 0.56 | 0.80 ± 0.28 |
| 4 | False | 3 | 0.06 ± 0.04 | -0.70 ± 0.51 | 0.00 ± 0.00 | 0.71 ± 0.18 | -0.57 ± 0.41 | 0.72 ± 0.17 |
| 4 | True | 0 | 0.62 ± 0.24 | 2.73 ± 0.84 | 7.44 ± 2.46 | 0.00 ± 0.00 | 1.19 ± 0.41 | 1.50 ± 0.37 |
| 4 | True | 2 | 0.90 ± 0.06 | 3.55 ± 0.14 | 10.20 ± 1.95 | 0.00 ± 0.00 | 1.82 ± 0.14 | 1.68 ± 0.23 |
| 4 | True | 3 | 0.91 ± 0.01 | 3.57 ± 0.07 | 9.63 ± 1.12 | 0.03 ± 0.05 | 1.79 ± 0.14 | 1.78 ± 0.13 |
| 5 | False | 0 | 0.00 ± 0.00 | -8.56 ± 4.94 | 0.00 ± 0.00 | 3.99 ± 5.45 | -8.75 ± 5.31 | 4.18 ± 5.84 |
| 5 | False | 2 | 0.03 ± 0.02 | -1.23 ± 0.95 | 0.00 ± 0.00 | 1.35 ± 0.59 | -1.26 ± 0.86 | 1.25 ± 0.47 |
| 5 | False | 3 | 0.06 ± 0.02 | -0.33 ± 0.19 | 0.00 ± 0.00 | 1.13 ± 0.17 | -0.43 ± 0.20 | 1.12 ± 0.23 |
| 5 | True | 0 | 0.61 ± 0.22 | 3.61 ± 0.68 | 13.20 ± 8.81 | 0.00 ± 0.00 | 1.52 ± 0.35 | 2.04 ± 0.47 |
| 5 | True | 2 | 0.92 ± 0.03 | 4.61 ± 0.06 | 10.14 ± 1.33 | 0.00 ± 0.01 | 2.11 ± 0.07 | 2.39 ± 0.07 |
| 5 | True | 3 | 0.88 ± 0.03 | 4.45 ± 0.07 | 10.99 ± 1.32 | 0.05 ± 0.04 | 2.25 ± 0.23 | 2.21 ± 0.21 |

### e6_gru

`python experiments/r1_gru.py --out docs/results/r1 --episodes 96000 --seeds 5 --eval-episodes 500` at commit d89732c

| interrupt | wipe | marks | hidden | eval.success | eval.return | eval.marks | eval.recollect | eval_scrambled.return | eval_scrambled.recollect |
|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 0.2 | False | 4 | 0.28 ± 0.20 | -0.13 ± 0.95 | 0.00 ± 0.00 | 0.96 ± 0.25 | -0.16 ± 0.93 | 0.96 ± 0.25 |
| 0.0 | 0.2 | False | 16 | 0.82 ± 0.14 | 2.03 ± 0.16 | 0.00 ± 0.00 | 0.56 ± 0.21 | 2.06 ± 0.18 | 0.53 ± 0.15 |
| 0.0 | 0.2 | False | 64 | 0.97 ± 0.04 | 2.21 ± 0.06 | 0.00 ± 0.00 | 0.73 ± 0.05 | 2.20 ± 0.02 | 0.75 ± 0.06 |
| 0.0 | 0.2 | True | 4 | 0.99 ± 0.00 | 2.90 ± 0.01 | 4.06 ± 0.22 | 0.00 ± 0.00 | 1.25 ± 0.13 | 1.63 ± 0.13 |
| 0.0 | 0.2 | True | 16 | 1.00 ± 0.00 | 2.93 ± 0.01 | 3.38 ± 0.21 | 0.00 ± 0.00 | 1.82 ± 0.61 | 1.08 ± 0.60 |
| 0.0 | 0.2 | True | 64 | 1.00 ± 0.00 | 2.94 ± 0.00 | 3.10 ± 0.03 | 0.00 ± 0.00 | 2.47 ± 0.13 | 0.46 ± 0.12 |
| 0.1 | 0.0 | False | 4 | 0.37 ± 0.19 | 0.43 ± 1.00 | 0.00 ± 0.00 | 0.81 ± 0.35 | 0.32 ± 1.06 | 0.88 ± 0.42 |
| 0.1 | 0.0 | False | 16 | 0.88 ± 0.06 | 2.68 ± 0.14 | 0.00 ± 0.00 | 0.07 ± 0.03 | 2.69 ± 0.16 | 0.06 ± 0.03 |
| 0.1 | 0.0 | False | 64 | 0.98 ± 0.02 | 2.96 ± 0.04 | 0.00 ± 0.00 | 0.01 ± 0.01 | 2.97 ± 0.03 | 0.01 ± 0.01 |
| 0.1 | 0.0 | True | 4 | 0.99 ± 0.01 | 2.89 ± 0.02 | 3.79 ± 0.04 | 0.00 ± 0.00 | 0.41 ± 0.05 | 2.41 ± 0.04 |
| 0.1 | 0.0 | True | 16 | 1.00 ± 0.00 | 2.93 ± 0.00 | 3.49 ± 0.07 | 0.00 ± 0.00 | 0.43 ± 0.06 | 2.44 ± 0.07 |
| 0.1 | 0.0 | True | 64 | 1.00 ± 0.00 | 2.94 ± 0.00 | 3.11 ± 0.11 | 0.00 ± 0.00 | 2.11 ± 0.71 | 0.76 ± 0.72 |


## Follow-up (session 4): soft memory cost (E7)

![bit cost](figures/r1_bit_cost.png)

The agent (k=2) now pays `bit_cost` × (number of set bits in the memory it writes) at every step, so holding information costs and memory 0 is free (`FSCAgent(bit_cost=...)`). Sweep: note cost {0, 0.1, 0.25, 0.5, 0.9} × bit cost {0, 0.01, 0.03, 0.1}, with and without interruptions, 5 seeds, 20 000 episodes. Return in the table excludes the memory cost.

    python experiments/r1_marks.py --out docs/results/r1 --episodes 20000 --seeds 5 --eval-episodes 500 --only e7
    python experiments/r1_plot_bit_cost.py docs/results/r1 docs/figures   (run from experiments/)

Produced at commit `4b0be26`; raw JSON `docs/results/r1/e7_bit_cost.json`.

- **Bit cost prunes internal memory without hurting the task.** Bits held fall from ~1.0 to 0.25–0.5 per step at bit cost 0.1 in every setting, with no drop in success (e.g. interruptions, free notes: 0.90 → 0.95).
- **It also removes most over-marking when notes are free** (no interruptions: 8.1 → 3.5 notes per episode).
- **Negative result: a costlier memory does not push the agent towards notes.** The number of notes is set almost entirely by the note cost; across the bit-cost axis it stays flat (or falls). The expected continuous trade-off (pay for bits → write more notes) does not show up. Most likely the agent was holding bits it did not need (the task needs ~1 bit), so the cost just removes idle bits.
- **Caveat on the measure:** "set bits" depends on how memory states are labelled (the agent can put its most common state on 0). It is a storage cost, not an information cost. The next step is a cost on the information in memory (entropy / mutual information with history), which is labelling-free, ideally on the GRU.

## Follow-up (session 5): information cost on the GRU state (E9)

![info cost](figures/r1_info_cost.png)

A labelling-free memory cost, replacing E7's popcount. The 64-unit GRU now carries `h + s·eps` to the next step (`eps ~ N(0, I)`, learned per-unit noise scale `s`) and pays `beta × KL(N(h, s²) || N(0, I))` per carried step (`GRUAgent(info_cost=beta)`, `src/wam/agents/gru_pg.py`). The KL is the variational bound of Alemi et al. (arXiv 1612.00410) on the information the carried state holds about the past, so `beta` is a price per nat of internal memory per step. Unlike IBAC (Igl et al., arXiv 1910.12911), the bottleneck is only on what is kept across time: the heads read the current step's noise-free state. Gradients are checked against finite differences (`tests/test_gru_pg.py`).

Toy task as E6 (length 6, 3 items, 40 steps, interruptions 0.1), 96 000 episodes, 5 seeds, evaluation on 500 episodes with sampled actions; probe: all notes erased after step 10. "Memory bits" is the KL bound in bits per carried step, averaged over evaluation steps; it is an upper bound and very loose when the learned noise is small (hundreds of bits at beta = 0).

    python experiments/r1_gru.py --exp e9 --out docs/results/r1 --episodes 96000 --seeds 5 --eval-episodes 500
    python experiments/r1_gru.py --exp e9w --out docs/results/r1 --episodes 96000 --seeds 5 --eval-episodes 500
    python experiments/r1_plot_info_cost.py docs/results/r1 docs/figures   (run from experiments/)

E9 at commit `17d0d02`, E9w (price ramped up over the first half of training, no notes) at commit `c7edf8f`. Raw JSON: `docs/results/r1/e9_info_cost.json`, `e9w_info_warmup.json`.

| notes | note cost | price / nat | success | return | notes / ep | memory bits / step | return, notes erased |
|---|---|---|---|---|---|---|---|
| no | – | 0 | 0.96 ± 0.03 | 2.91 ± 0.08 | 0 | 313 | 2.92 |
| no | – | 0.001 | 0.18 ± 0.19 | −0.91 ± 1.22 | 0 | 261 ± 188 | −0.89 |
| no | – | 0.01 | 0.18 ± 0.07 | −0.71 ± 0.13 | 0 | 1.96 | −0.79 |
| no | – | 0.1 | 0.13 ± 0.01 | −0.86 ± 0.11 | 0 | 0.07 | −0.87 |
| yes | 0.02 | 0 | 1.00 ± 0.00 | 2.94 ± 0.00 | 3.06 | 267 | 2.27 ± 0.08 |
| yes | 0.02 | 0.001 | 0.99 ± 0.00 | 2.92 ± 0.01 | 3.29 | 24.8 | 1.46 ± 0.61 |
| yes | 0.02 | 0.01 | 0.98 ± 0.01 | 2.86 ± 0.02 | 4.02 | 3.53 | 0.61 ± 0.05 |
| yes | 0.02 | 0.1 | 0.98 ± 0.00 | 2.85 ± 0.02 | 4.46 | 0.14 | 0.80 ± 0.05 |
| yes | 0.3 | 0 | 1.00 ± 0.00 | 2.10 ± 0.00 | 3.00 | 259 | 1.34 ± 0.10 |
| yes | 0.3 | 0.001 | 0.99 ± 0.01 | 2.07 ± 0.01 | 2.99 | 13.6 | −1.10 ± 0.07 |
| yes | 0.3 | 0.01 | 0.99 ± 0.01 | 2.05 ± 0.01 | 3.01 | 1.12 | −0.55 ± 0.04 |
| yes | 0.3 | 0.1 | 0.97 ± 0.01 | 1.99 ± 0.05 | 3.01 | 0.09 | −0.56 ± 0.06 |

Full table (all six prices) from `python experiments/r1_report.py docs/results/r1`.

Findings
- **With notes, internal memory can be priced almost to zero at no cost to the task.** Success stays 0.97–1.00 and return drops by at most 0.1 while the memory bound falls from hundreds of bits to ~0.1 bit per step. The notes carry what the task needs.
- **Pricing memory removes the internal backup (H5 becomes sharper).** At price 0 the GRU with notes keeps a copy in its state: erasing the notes only costs 0.7 (cheap notes) or 0.8 (dear notes) of return. Once memory has a price, erasing the notes drops return to 0.5–0.8 (cheap notes) or below zero (dear notes). The agent stops storing what the world already stores.
- **Cheap notes get over-used as memory gets dearer.** With note cost 0.02, notes per episode rise from 3.1 to 4.5 as the price grows; with note cost 0.3 they stay at exactly 3. This is the first sign of the expected trade-off (dearer memory, more writing) that E7's popcount cost did not show, but the extra notes are repeats on already-processed items, not new information. Worth checking before calling it a trade-off.
- **Negative / unresolved: the no-notes GRU collapses even at a tiny price (0.001), and a price warm-up does not fix it.** A memory of three items needs about 3 bits, worth far more than 0.001 × 2 nats × 40 steps, so an optimal agent should keep it. Per-seed curves show agents that learn the task and then fall apart late in training (e.g. E9w seed 2: return 2.3 → −2.4), so this is a training instability, not the true price–return curve. The no-notes column must not be used as evidence that notes "beat" priced memory until training is stable. Likely causes: the KL gradient shares one clipped gradient norm with the policy gradient, and noisy carried states raise policy-gradient variance (the problem Igl et al.'s selective noise injection addresses). Next: clip the KL separately, lower the learning rate, try SNI.

## Follow-up (session 6): stable priced memory without notes (E10)

![info cost, stable](figures/r1_info_cost_stable.png)

**Cause of the E9 collapse.** In a one-seed diagnostic run (price 0.001, no notes, not committed as a result) the mean |h| of the GRU state grew from 0.3 to above 1 while return fell, and the learned noise scale grew past the prior's (s up to e^1.3 ≈ 3.7). The noise is added to the state the GRU keeps; where the update gate holds the old state (z near 1, which is how a GRU remembers) the noise adds up step after step like a random walk, so the state drifts far outside the range of `tanh` and the heads read garbage. Nothing stopped the noise from growing beyond the prior, where it only destroys information.

**Fix** (`GRUAgent(carry_clip=1.0, max_noise=1.0, learned_prior=True)`, `src/wam/agents/gru_pg.py`, gradients checked in `tests/test_gru_pg.py`):
- clip the noisy carried state to [−1, 1];
- cap the noise scale at the prior's (s ≤ σ);
- learn the prior N(μ, σ²) per unit instead of N(0, 1), so a unit that holds a constant value no longer pays h²/2 per step.

Clip and cap are deterministic, so by the data-processing inequality the KL is still an upper bound on the information carried; any prior gives an upper bound, so learning it only tightens it. The numbers in this section are therefore not directly comparable to E9's memory bits.

Same grid as E9 (toy task, 64 units, interruptions 0.1, 96 000 episodes, 5 seeds, 500 evaluation episodes, notes erased after step 10 in the probe), commit `cb86184`. Raw JSON: `docs/results/r1/e10_info_cost_stable.json`.

    python experiments/r1_gru.py --exp e10 --out docs/results/r1 --episodes 96000 --seeds 5 --eval-episodes 500
    python experiments/r1_plot_info_cost.py docs/results/r1 docs/figures e10   (run from experiments/)

| notes | note cost | price / nat | success | return | notes / ep | memory bits / step | return, notes erased |
|---|---|---|---|---|---|---|---|
| no | – | 0 | 0.92 ± 0.05 | 2.76 ± 0.15 | 0 | 304 | 2.79 |
| no | – | 0.001 | 0.69 ± 0.06 | 2.03 ± 0.19 | 0 | 23.5 | 2.02 |
| no | – | 0.003 | 0.64 ± 0.06 | 1.76 ± 0.09 | 0 | 8.6 | 1.71 |
| no | – | 0.01 | 0.32 ± 0.05 | 0.29 ± 0.23 | 0 | 1.1 | 0.26 |
| no | – | 0.03 | 0.26 ± 0.03 | −0.26 ± 0.10 | 0 | 0.15 | −0.25 |
| no | – | 0.1 | 0.15 ± 0.04 | −0.77 ± 0.13 | 0 | 0.05 | −0.77 |
| yes | 0.02 | 0 | 1.00 ± 0.00 | 2.94 ± 0.00 | 3.06 | 248 | 2.37 ± 0.13 |
| yes | 0.02 | 0.001 | 0.99 ± 0.01 | 2.92 ± 0.02 | 3.28 | 11.4 | 0.78 ± 0.68 |
| yes | 0.02 | 0.01 | 0.98 ± 0.01 | 2.88 ± 0.02 | 3.49 | 2.5 | 0.61 ± 0.07 |
| yes | 0.02 | 0.1 | 0.98 ± 0.00 | 2.89 ± 0.01 | 3.34 | 0.02 | 0.82 ± 0.04 |
| yes | 0.3 | 0 | 1.00 ± 0.00 | 2.10 ± 0.00 | 3.00 | 246 | 0.86 ± 0.99 |
| yes | 0.3 | 0.001 | 0.99 ± 0.01 | 2.07 ± 0.02 | 2.99 | 5.5 | −0.99 ± 0.08 |
| yes | 0.3 | 0.01 | 0.98 ± 0.01 | 2.06 ± 0.02 | 2.98 | 1.8 | −0.80 ± 0.06 |
| yes | 0.3 | 0.1 | 0.99 ± 0.01 | 2.08 ± 0.01 | 2.99 | 0.02 | −0.56 ± 0.07 |

Full table (all six prices) from `python experiments/r1_report.py docs/results/r1`.

Findings
- **The collapse is gone.** No seed learns the task and then falls apart. Without notes, return now falls smoothly with the price: 2.76 → 2.03 → 1.76 → 0.29 → −0.26 → −0.77. Price 0 is slightly lower than E9 (2.76 vs 2.91), one seed (2.50) pulling the mean down.
- **With notes, the price still does not matter** (return 2.88–2.94 at every price with cheap notes, 2.06–2.10 with dear notes), and the memory bound falls to ~0.02 bit per step. At price 0.003 notes give 2.89 against 1.76 without; at 0.01, 2.88 against 0.29.
- **The internal backup disappears again once memory has a price** (return with notes erased: 2.37 → 0.4–0.8 for cheap notes, 0.86 → below −0.5 for dear notes). Same as E9, so this finding did not depend on the unstable training.
- **Cheap notes: 3.3–3.5 per episode under a price, against 3.06 at price 0.** Smaller rise than E9 (up to 4.5). Still not checked whether the extra notes carry information.
- **Caveat: the no-notes curve is still not the optimal trade-off.** A rough estimate: memory is worth about 3.5 of return here (2.76 with it vs −0.8 without), a successful episode takes about 15 steps (E9 evaluation), and the task needs at most 3 bits ≈ 2.1 nats per step, so an ideal memory would cost about 0.01 × 2.1 × 15 ≈ 0.3 at price 0.01. Losing 2.5 of return at that price means the GRU is not finding the cheapest memory; a Gaussian noise channel needs more nats than the ideal, and the price-0.01 learning curves were still rising at the end of training. So the fair reading is: *without notes, priced memory is costlier and harder to learn; with notes, the price stops mattering.* It is not yet evidence that the best possible priced memory loses to notes at these prices.

## Follow-up (session 7): what the extra notes carry (E11), and a hand-built reference for E10 (E12)

### E11: the extra cheap notes carry nothing the policy uses

E10's cheap-note runs (note cost 0.02, 64 units, interruptions 0.1, stabilized bottleneck, 96 000 episodes, 5 seeds, 500 evaluation episodes) again, with every note write sorted into three kinds: a new mark on an unmarked item, a repeat on a cell that is already marked (the world does not change, so it cannot carry new information), and a breadcrumb on an empty cell. One more evaluation charges breadcrumbs but leaves no mark (`VisitOnce(block_empty_marks=True)`): if the policy reads its breadcrumbs, return should drop. Commit `68e9597`. Raw JSON: `docs/results/r1/e11_note_content.json`. The training is the same as E10 seed for seed, and every run reproduces E10's evaluation return exactly.

    python experiments/r1_gru.py --exp e11 --out docs/results/r1 --episodes 96000 --seeds 5 --eval-episodes 500

| price / nat | return | notes / ep | new item marks | repeats | breadcrumbs | memory bits / step | return, breadcrumbs blocked |
|---|---|---|---|---|---|---|---|
| 0 | 2.94 ± 0.00 | 3.06 | 3.00 | 0.03 | 0.03 | 248 | 2.94 ± 0.00 |
| 0.003 | 2.89 ± 0.02 | 3.33 | 2.98 | 0.19 | 0.16 | 3.8 | 2.89 ± 0.03 |
| 0.01 | 2.88 ± 0.02 | 3.49 | 2.98 | 0.24 | 0.27 | 2.5 | 2.90 ± 0.02 |
| 0.1 | 2.89 ± 0.01 | 3.34 | 2.98 | 0.20 | 0.16 | 0.02 | 2.89 ± 0.02 |

Findings
- **The extra notes are not information.** The new item marks stay at ~3 (one per item). The extra 0.3–0.5 notes per episode are half repeats, which change nothing in the world, and half breadcrumbs, and blocking the breadcrumbs does not lower return at any price (mean differences ≤ 0.02, within seed noise).
- **They are sampling noise.** With greedy actions (`eval_greedy` in the JSON) repeats and breadcrumbs are exactly 0.00 at every price.
- **Why there is room for noise: under any price the agent stops calling DONE.** At price 0 an episode lasts 11.5 steps; at every positive price it runs to the 40-step limit (success still 0.97–0.99). Knowing when all three items are done takes a count held in memory; the task has no cost per step and a time-out after all items are collected costs nothing, so the cheapest policy drops the count and lets the clock end the episode. The extra notes are the few stray writes of a stochastic policy over the ~29 extra steps.
- **Task-design caveat (for Karima):** the free time-out is a loophole. A small cost per step, or a penalty for timing out, would make "knowing when you are done" worth memory again. All R1 tasks so far have it.

### E12: the cheapest memory without notes, as a reference for E10

Hand-built "frontier" policy (`src/wam/agents/reference.py`): it keeps one number, the count `f` of cells it has dealt with from the left; it walks to cell `f`, collects if there is an item, moves the frontier on, calls DONE at the end, and after an interruption walks back. It never re-collects or misses an item, with no notes, so it gets return 3.0 under interruptions 0.1. Its memory is priced two ways:

- **ideal:** `f` is a function of the past, so it holds H(f_t) nats at step t; summed over carried steps, 9.06 nats per episode (1.34 bits per carried step). No memory with this policy can be charged less.
- **through the GRU's channel:** `f` is written as a level in [−1, 1], carried as `clip(level + s·ε, −1, 1)` and read back as the nearest level (noise can corrupt it), and charged the KL to one Gaussian prior shared by all steps, fitted to the levels, which is what the GRU bottleneck pays per unit. For each price the noise scale `s` with the best priced objective is used (41 values from 0.005 to 1).

Calling DONE at once (return −3, no memory) is the floor. E10's GRUs are priced the same way: return − price × (mean KL per carried step × carried steps); this is an approximation (a product of means, not a mean of products). Commit `ad36b10`, 20 000 evaluation episodes, evaluation seed 10 000. Raw JSON: `docs/results/r1/e12_reference.json`.

    python experiments/r1_reference.py --out docs/results/r1 --episodes 20000
    python r1_plot_reference.py ../docs/results/r1 ../docs/figures   (run from experiments/)

![reference](figures/r1_reference.png)

Priced objective (return − price × nats), mean over 5 seeds for the GRUs:

| price / nat | frontier, ideal | frontier, GRU channel | GRU, no notes | GRU, notes 0.02 | GRU, notes 0.3 |
|---|---|---|---|---|---|
| 0 | 3.00 | 3.00 | 2.76 | 2.94 | 2.10 |
| 0.001 | 2.99 | 2.97 | 1.50 | 2.69 | 1.92 |
| 0.003 | 2.97 | 2.92 | 1.06 | 2.59 | 1.81 |
| 0.01 | 2.91 | 2.76 | 0.00 | 2.21 | 1.57 |
| 0.03 | 2.73 | 2.31 | −0.38 | 2.21 | 2.00 |
| 0.1 | 2.09 | 0.85 | −0.90 | 2.83 | 2.02 |

At these prices the reference keeps its return at 2.87–3.00 (the channel version lowers `s` only a little: 0.04–0.07).

Findings
- **E10's no-notes curve is a learning failure, not the trade-off.** At every positive price the no-notes GRU is 1.5–2.8 below the hand-built memory sent through the *same* noisy channel (e.g. 0.00 vs 2.76 at price 0.01; return 0.29 vs 3.00). This confirms the E10 caveat with a measured reference instead of a rough estimate.
- **Notes still win at high prices, even against the best hand-built memory.** Ideal notes cost about 3 × 0.02 = 0.06 per episode and need no memory; the frontier memory costs 9.06 × price nats. So notes are cheaper above about 0.007 per nat against the ideal, and above about 0.003 against the GRU channel. At price 0.1 the learned note agent (2.83) beats even the ideal internal memory (2.09).
- **At low and middle prices (≤ 0.03) a good internal memory would beat the learned note agents' objective**, because the note agents still pay for memory they do not need (23–103 nats per episode at prices 0.003–0.03, part of it held over the ~29 extra wandering steps found in E11). Their return is fine (2.88–2.92); their memory is not minimal.
- **The memory this task needs is tiny** (1.34 bits per step). The notes-vs-memory crossover therefore sits at a low price. A task that needs more memory (more items, longer horizon, Task B/C) should move it; this is what H4 predicts and what the paper should show.

Caveats
- The frontier policy is one hand-built strategy, not a proven optimum; a cheaper one might exist (it would only widen the gap to the GRU). The "ideal" line is a lower bound on the cost for this policy, not for every policy.
- The reference is evaluated on 20 000 episodes with a fixed seed; the GRUs on 500 per seed.
- Whether a longer-trained GRU reaches the reference is open: E13 (`notebooks/r1_long_priced_memory.ipynb`, 4× training at prices 0.003–0.03) is ready, not run.

## Decision (2026-12-22): the R1 toy charges for time from now on

E11 showed that once internal memory has a price, agents drop the "all done" count and let the free 40-step time-out end the episode: the time-out acts as a memory that costs nothing. Tasks B and C already give −1 for running out of time, and memory benchmarks either charge per step (POPGym Labyrinth Explore, MiniGrid) or make a time-out forfeit the rest of the reward (Memory Gym); observing the remaining time (Pardo et al. 2018) is not an option here, since a visible clock is a free external memory (`related_work.md`, section 8).

So VisitOnce runs with `step_cost=0.01` as the main R1 setting: E14 (`python experiments/r1_gru.py --exp e14`, `notebooks/r1_step_cost.ipynb`) re-runs E10 with it, and E11–E12 follow. E7–E13 stay as the record of the free time-out version and as an ablation. Until E14 is in, the R1 crossover price (0.003–0.007 per nat, E12) and "below ~0.03 a good internal memory beats the note agents" are provisional: both partly rest on memory held over the steps the agent wanders until the time-out. With a step cost, knowing when to stop becomes a priced trade-off (about 17 nats to hold the count against about 0.3 return saved at 0.01 per step), so at high prices agents may still choose the time-out; that would be a result, not a bug.
