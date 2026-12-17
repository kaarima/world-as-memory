# Progress

Newest entry first. Each entry: what was done, decisions, what's next.

## 2026-12-17 (session 6)
Done
- Found why the priced GRU without notes collapsed (E9): the noise added to the kept state piles up like a random walk wherever the GRU holds memory (update gate near 1), so the state drifts out of `tanh` range; the learned noise also grew past the prior's.
- Fix in `GRUAgent`: clip the noisy carried state to [−1, 1], cap the noise at the prior's scale, learn the prior per unit (tighter bound). The KL stays an upper bound (data-processing inequality). Gradients checked for every combination.
- E10 (E9 grid with the fix, 90 runs): no more collapse. Without notes, return falls smoothly with the price (2.76 → 2.03 → 1.76 → 0.29 → −0.26 → −0.77); with notes it stays 2.9 at every price and memory goes to ~0.02 bit per step. The internal backup still disappears under a price (E9 finding holds).
- **Caveat:** the no-notes agents lose far more return than an ideal memory would cost (rough estimate ~0.3 at price 0.01 vs 2.5 lost), and their curves were still rising. So E10 says priced memory is costlier *and harder to learn* without notes, not yet that the best priced memory loses to notes.
Decisions
- New bottleneck runs use `carry_clip=1.0, max_noise=1.0, learned_prior=True`; E9 stays in the docs as the record of the unstable version.
- E10 memory bits use a learned prior, so they are not comparable to E9's bits.
Next
- Longer training (Kaggle notebook) at prices 0.003–0.03 without notes, plus a hand-built cheapest memory as a reference line.
- Check whether the extra cheap notes under a price carry information.
- Same stable bottleneck on MuJoCo Task A; real fingers in Task A; Task B.
- Karima: still to run `notebooks/r2_gru_task_a.ipynb` and `notebooks/r1_gru_scaling.ipynb` on Kaggle.

## 2026-12-15 (session 5)
Done
- GRU on MuJoCo Task A (A2, 3 seeds, hidden 4 and 64): same as the toy. A 64-unit GRU without notes matches notes under interruptions (2.97 vs 2.94); notes win under memory wipes (2.94 vs 2.26) and at 4 units (2.89 vs −0.19). Full grid in `notebooks/r2_gru_task_a.ipynb`.
- Information cost on the GRU memory (E9): a learned noise channel on the carried state, priced per nat (variational bound, Alemi et al. 2016). With notes, memory falls from hundreds of bits to ~0.1 bit per step with no loss (success 0.97–1.00), and the agent stops keeping an internal backup (clearing notes: 2.27 → 0.5–0.8). Cheap notes get over-used as memory gets dearer (3.1 → 4.5 per episode).
- **Negative / unresolved:** without notes the priced GRU collapses even at a tiny price, also with a price warm-up (E9w). Curves show learn-then-collapse, so it is a training instability, not the real trade-off. Don't use the no-notes column as evidence yet.
- Task A with a hand (A3): mocap hand, weld grasp, box carried and put down; the note is a wrist turn or push in the air, charged by its extra motion time. Same picture as A1, plus a clean crossover: with 2 bits and no interruptions notes go 2.7 → 1.6 → 0 as a note costs 0.02 → 0.2 → 0.8; with interruptions the agent keeps writing them at 0.2 (2.6 per episode).
- Related work: VIB (1612.00410), IBAC/SNI (1910.12911), quantized bottleneck insertion (1811.12530) added to `docs/related_work.md`.
- Work now on the branch `dev/world-as-memory-daily`.
Decisions
- The bottleneck prices only memory across time (heads read the current step for free); this differs from IBAC, which compresses the current observation.
- Notes in A3 are priced by simulated motion time × a reward rate, not a hand-set constant.
- A2 ran as three slices with 3 seeds; the 5-seed grid goes to Kaggle.
Next
- Stabilize the priced GRU without notes (separate KL clipping, lower lr, selective noise injection), then redo E9's no-notes column.
- Check whether the extra cheap notes under a memory price carry information or are repeats.
- Real fingers in Task A (contact grasp); then Task B.
- Karima: run `notebooks/r2_gru_task_a.ipynb` and `notebooks/r1_gru_scaling.ipynb` on Kaggle.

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
