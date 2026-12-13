# Progress

Newest entry first. Each entry: what was done, decisions, what's next.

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
