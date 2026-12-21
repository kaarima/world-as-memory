# Progress

Newest entry first. Each entry: what was done, decisions, what's next.

## 2026-12-21 (session 10)
Done
- R2 Task B in MuJoCo (`DrawerRecall`): N drawers, one opens, the robot finds it by trying them, waits D steps, then has to open it again. Note = leave that drawer ajar (slide joint with dry friction, read through noise). Hand-built note and memory policies, tests.
- Theory (`docs/theory.md`, section 5), for any policy without notes, stochastic too: success ≤ 2^k / N with k bits, and under wipes ≤ S* = (1 + Σ_{j≥1} (1 − w)^(N+D−j)) / N, reached by a ⌈log2 N⌉-bit memory that gives its free state to drawer 0 (the obvious "not found = last drawer" encoding is worse). Closed forms match simulation in the tests.
- Delay grid (432 runs): note agents stay at 0.99–1.00 at every delay with and without wipes; the best possible memory falls with D under wipes (4 drawers, w 0.03: 0.96 → 0.68 from D 0 to 16). With 2 drawers the 1-bit learner sits exactly on S* (0.99, 0.94, 0.88, 0.80).
- **Negative / learner limit:** with 4 drawers the 2-bit tabular learner fails at long delays even without wipes (0.76 at D 8, 0.64 at D 16, bound 1.00; with wipes 0.32 vs 0.68). Longer training and λ up to 1.0 did not help in pilots. Note agents learn at every delay.
- Vibration grid (162 runs): when drawers are kicked during the delay, notes decay too (0.95 → 0.86 from D 4 to 16 at 0.15 m/s), learned agents on the hand-built line. Tentative: with unreliable notes the mixed agent keeps a partial backup (one cell, large spread).
- Mixed agents use memory for short waits (0.35 notes / episode at D 0) and a note every time from D 4 on, with no backup (tidying drops them to chance).
- Related work: HIDE (2609.38886; `reopen_drawer` is the closest task, memory stays inside the policy) and DexMemArena (2612.21537; facts learned by touch).
Decisions
- Task B is the "how long" axis (Task C was "how much"). Paper claim it supports: under memory loss, a note's advantage over the *best possible* internal memory grows with the delay (proved bound on the memory side).
- The finding "notes make long-delay learning easy for tabular Sarsa" stays out of the paper until a GRU confirms or refutes it.
- Report references are recomputed by the report script, so the JSON from commit `3835b63` reports the corrected bound.
Next
- Still open for Karima: step cost yes/no; text scratchpads as internal memory; four notebooks (E13, E8, A2 grid, step cost once decided).
- GRU on Task B (long delays) and on Task C (priced bottleneck); one grid with both wipes and vibration (the crossover); Task B with a real lift (heavy box).

## 2026-12-20 (session 9)
Done
- R4 theory, first part (`docs/theory.md`), for Task C: (1) a deterministic k-bit policy must move at least floor(K / 2^k) tokens to count to K, reachable by a mixed-radix counter; (2) without notes no deterministic policy beats (1 − w)^K under wipes (stochastic ones can, but only for w > 0.35 at K = 7); (3) closed-form success of the tally under read noise, ≈ (1 − p)^(K + 1). Wipes hurt memory once per press, misreads hurt a note once per read: both decay geometrically in K.
- Checks: memoryless agents write exactly K notes (the bound); agents with spare memory write 2–4x more than they need (K = 7, 2 bits: 4.33 vs 1). Learned counters sit on the wipe ceiling (except the known K = 7 failure).
- Task C readability sweep (216 runs, read noise up to 20 mm, misreads up to 10.6 % per token): closed forms match simulated hand-built policies within 0.01; the learned tally sits on its ceiling at K = 3 (0.97 / 0.82 / 0.66); with 2 bits the learner moves the count into memory as reads get worse and stays within 0.03 of the better pure store under wipes (0.88 at σ 20 mm vs 0.71 for my hand-built redundant policy).
- **Negative:** at K = 7 with read noise ≥ 15 mm the tabular learner fails for every agent, even the counter whose reads carry no information (phantom reads split its states). Learner limit, not a result about notes.
- Code: `wam.agents.count_reference` (hand-built tally / counter / redundant policies and closed forms, tested), `--grid read`, report table and figure.
Decisions
- Paper claim for readability: "a learner adapts to the more reliable store", backed at K = 3 only; "better than both stores" is not supported (margin within seed noise).
Next
- Still open for Karima: step cost yes/no (then `notebooks/r1_step_cost.ipynb`); whether text scratchpads count as internal memory; four notebooks to run (E13, E8, A2 grid, step cost once decided).
- GRU on Task C (priced bottleneck), now also needed for noisy reads at K = 7; K shown only at the start; Task B.

## 2026-12-19 (session 8)
Done
- R2 Task C in MuJoCo (`CountToK`): press exactly K times; the note is a tally (slide one token per press to a "done" line), tokens settle under contact physics and are read through noisy poses. No free time-out (running out of time gives −1).
- C1 scaling grid (288 runs): internal memory counts to K if and only if k ≥ ⌈log2(K+1)⌉ (2 bits to 3, 3 bits to 7); the memoryless tally works at every K, at a cost of one note per press (return 0.86 at K = 7). Under wipes learned counters sit on the ideal (1 − w)^K line (0.90, 0.86, 0.75) while the tally stays at 1.00. Tidying the tokens mid-count drops every note user to 0; counters do not care.
- Agents with notes and 2 bits mix the two (3 and 4.3 notes at K = 5 and 7) but over-write: one token plus 4 memory states already distinguish 8 counts.
- C1 cost grid (96 runs): notes fall as they get dearer and wipes keep more of them, but the learned mixtures lose to the better pure policy, and spare memory hurts under wipes (K = 7: 0.62 with 3 bits vs 0.86 memoryless). The predicted switch near c* ≈ 0.09 does not appear as a switch.
- **Negative:** 3 bits under wipes at K = 7 never learns (success 0 vs 0.70 ideal).
- Learner change for Task C: optimistic initial values (`FSCAgent(q_init=...)`, default 0 keeps old results) and the better of two exploration schedules per cell, chosen on training returns. Without it a tally fails at K ≥ 5 for learning reasons alone: one plain press corrupts the count.
- Related work: text scratchpads (Notes-to-Self 2602.21013, Heed 2611.41246), counting in robot memory (ReCAT 2609.35200, POPGym 2303.01859), memoryless RL in POMDPs (Singh et al. 1994, Loch & Singh 1998). Still nothing where the policy changes the scene to keep a count.
- Step cost (optional, not run): `VisitOnce(step_cost=...)` (off by default), `--exp e14` and `notebooks/r1_step_cost.ipynb`, waiting for Karima's decision.
Decisions
- Task C claims: the capacity threshold and the wipe line are clean; the note-cost trade-off is only qualitative with the tabular learner.
- Text scratchpads count as internal memory in our framing (they live in the model's input and are lost on a restart). Needs Karima's approval for the paper.
Next
- Karima: decide on the step cost (then run `notebooks/r1_step_cost.ipynb`); still to run E13, E8 and the A2 grid notebooks.
- GRU with the priced bottleneck on Task C (does a better learner find the cheap mixture and the switch at c*?).
- Task C readability sweep; Task B; real fingers in Task A.

## 2026-12-18 (session 7)
Done
- E11: each note write is now sorted into new item mark / repeat on a marked cell / breadcrumb on an empty cell, with a probe that blocks breadcrumbs. Under a memory price the extra notes (0.3–0.5 per episode) are half repeats and half breadcrumbs; blocking breadcrumbs changes nothing, and with greedy actions they are 0. They are sampling noise, not information. E11 reproduces E10 exactly seed for seed.
- Side finding: under any price the note agents stop calling DONE and let the 40-step time-out end the episode (11.5 → 40 steps, success 0.97–0.99). Knowing "all done" needs a count in memory, and the task does not charge for time, so the price removes it.
- E12: hand-built "frontier" memory for the no-notes task (one number, 1.34 bits per step, return 3.0 under interruptions), priced ideally and through the GRU's own noisy channel. The no-notes GRU is 1.5–2.8 below it in priced objective at every positive price, so E10's no-notes curve is a learning failure.
- Notes still beat even the ideal hand-built memory above ~0.007 per nat (price 0.1: 2.83 vs 2.09). Below ~0.03 a good internal memory would beat the learned note agents' objective, because they keep memory they do not need.
- E13 (no-notes runs, 4x longer training) script and Kaggle notebook ready, not run.
- Related work: Tishby & Polani 2011, Rubin, Shamir & Tishby 2012 (value vs information).
Decisions
- The claim "notes beat priced internal memory" now needs a price range and a reference line: in this toy, above ~0.003–0.007 per nat.
- Proposed (needs Karima): add a small cost per step or a time-out penalty to the tasks, so the free time-out stops hiding the "when am I done" memory.
Next
- Karima: run `notebooks/r1_long_priced_memory.ipynb` (E13), plus the two older notebooks (E8, A2 grid).
- Re-run E10–E12 with a step cost once Karima decides; then a task that needs more memory (more items, Task B/C) to move the crossover.
- Same stable bottleneck on MuJoCo Task A; real fingers in Task A.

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
