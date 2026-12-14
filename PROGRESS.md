# Progress

Newest entry first. Each entry: what was done, decisions, what's next.

## 2026-12-14 (session 4)
Done
- Soft memory cost (E7): `FSCAgent(bit_cost=...)` charges per held bit per step. It prunes idle internal memory (bits held 1.0 → 0.25–0.5) with no loss and removes most over-marking. **Negative result:** a costlier memory does not make the agent write more notes; note count is set by the note cost alone.
- R2 Task A in MuJoCo (`ProcessOnce`): boxes on a table, note = put the box down rotated 45° or pushed back 4 cm, settles under contact physics, read through a noisy pose estimate. Scripted expert. Tests run in CI (CI now installs MuJoCo).
- First Task A result: same picture as R1. Memoryless + notes 1.00 success vs 0.00 without; with interruptions notes 0.89–0.96 vs 0.48 for 2 internal bits; exactly ~1 note per box (over-marking gone); clearing the table hurts badly (H5).
- `docs/venues.md`: ICRA 2027 workshops 24 or 28 May (acceptances 31 Jan 2027), RSS 2027 Athens 6–11 July, CoRL 2027 not announced. No calls open.
- E8 (GRU scaling in N) script and Kaggle notebook ready, not run.
Decisions
- Popcount bit cost is labelling-dependent; switch to an information cost (entropy of memory) for the bottleneck experiments.
- Task A stays primitive-level for now; next MuJoCo step is a hand that actually grasps, so a note costs motion.
Next
- Run E8 notebook (Karima, Kaggle CPU) and commit `e8_gru_scaling.json`.
- GRU on Task A (does a large GRU close the interruption gap with real boxes too?).
- Information-bottleneck cost on the GRU state; Task A with a mocap gripper.

## 2026-12-13 (session 3)
Done
- Ablation: note as a separate MARK step. A memoryless agent cannot use it (as predicted). With 1–3 bits notes still help under interruptions, but less than when the note is part of putting the item down.
- Scaling in N (tabular, corridor of 8, interruptions): without notes success falls to ~0.06 at N=5; with notes and 3 bits it stays ~0.9.
- GRU actor-critic in NumPy (BPTT, gradient-checked), hidden 4/16/64.
- **Negative result:** a 64-unit GRU without notes matches notes under interruptions (return 2.96 vs 2.94). Notes still clearly win under memory wipes at every size (2.94 vs 2.21) and when capacity is small. Large GRUs keep an internal backup when notes are erased; small ones do not.
Decisions
- Proposed revision of claims in `docs/r1_first_result.md`: notes substitute for capacity and give robustness to internal-state loss; they do not beat large recurrent memory on interruptions alone. Needs Karima's review.
- In R2, design notes as variants of the place pose, not as extra primitives (the ablation shows this matters).
Next
- GRU scaling in N; information-bottleneck cost on the GRU state (learned trade-off instead of fixed size).
- R2 Task A in MuJoCo (process N objects once; nudge as note), then move GRU training to a notebook.

## 2026-12-13 (session 2)
Done
- R0 novelty check: `docs/related_work.md` (25 works checked). No prior work found where a manipulation policy learns to write physical notes. Closest: Martin et al. 2026 (arXiv 2604.08756), artifacts as memory, read side only, grid navigation, unintentional traces.
- `docs/problem_formulation.md`: POMDP with k-bit internal memory, definition of a physical note, operational test (erase notes, measure drop), hypotheses H1–H5.
- Toy task extended (combined COLLECT_MARK action, mark cost, interruptions, mark erasure); tabular finite-state controller with Sarsa(λ) and memory wipes; 13 tests.
- First result `docs/r1_first_result.md`: memoryless agents learn to leave notes (success 0 → 1); with interruptions notes beat 3 bits of internal memory (0.96 vs 0.66); clean cost crossover (k=2 agents stop marking at cost ≥ 0.5); notes are fragile when erased and agents keep no internal backup.
Decisions
- Position against Martin et al. 2026 as "the write side of world memory, in manipulation". Needs Karima's approval.
- Notes are modelled as a variant of how the motor action ends (COLLECT_MARK), not a separate step; to be ablated.
Next
- GRU / policy-gradient baseline (check H3 is not a tabular artifact), scaling in N (H4), separate-MARK ablation, soft per-bit cost.
- Then R2 Task A in MuJoCo.

## 2026-12-13
- Repo set up: README, roadmap, dev rules, CI, first toy grid task with markable items.
- Decision: start with a fast toy testbed to test the core hypothesis before MuJoCo.
- Next: R0 novelty check, then the memory-budget wrapper.
