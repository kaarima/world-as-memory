# Problem formulation (R0)

Draft for discussion; notation follows Toro Icarte et al. (2020) for memory actions and Martin et al. (2026) for artifacts (see `related_work.md`).

## Setting: POMDP with a memory budget

A POMDP ⟨S, A, T, R, Ω, O, γ⟩. The agent has an **internal memory** m ∈ M_k with |M_k| = 2^k (k bits). At every step it observes o_t, reads m_t and picks a pair

    (a_t, m_{t+1}) = π(o_t, m_t),   a_t ∈ A,  m_{t+1} ∈ M_k.

- k = 0: memoryless (reactive) policy.
- k > 0: finite-state controller (Peshkin et al. 2001 style); a GRU/transformer is the k → ∞ limit with soft capacity.

Internal memory is charged either as a hard budget (k fixed) or with a cost λ per bit per step (reward r_t − λ k), and may be **lost**: with probability p_wipe per step m is reset to 0 (models policy restarts, handovers between robots, crashes).

## Physical notes

Split the world state s = (s_task, s_free). s_free are degrees of freedom that **do not affect task reward** but are **observable** and **persistent** (object pose offsets, a lid angle, a token's position). A **note** is an action whose effect on s_free is deliberate, i.e. the agent changes s_free so that a later observation o_{t'} carries information about its past that o_{t'} would otherwise not carry.

Operational test (adapted from Martin et al.'s "externalizes memory"): a policy **uses world memory** if its return drops when s_free is randomized (scrambled) at an intermediate step, while the return of the same policy is unchanged under the same scrambling in a version of the task where notes are disabled. Measured quantities:
- *marking rate*: fraction of task-relevant events (e.g. object processed) followed by a write to s_free;
- *scramble sensitivity*: return drop when s_free is randomized mid-episode;
- *wipe robustness*: return as a function of p_wipe.

Writing a note may cost time or effort (mark cost c ≥ 0), so it must pay for itself.

## Hypotheses

- **H1 (substitution).** When internal memory is scarce (small k or large λ) and notes are available, learned policies use notes and reach the return of a policy with sufficient internal memory. When notes are unavailable, return drops.
- **H2 (trade-off).** For fixed c > 0 there is a crossover in (k, λ): with enough cheap internal memory the agent stops writing notes. The crossover moves with c.
- **H3 (robustness).** Under internal-memory loss (p_wipe > 0) or episode interruptions, world-memory policies degrade much less than internal-memory policies, because notes persist across the loss.
- **H4 (scaling).** For "visit each of N objects once", internal memory needs ~N bits (log of the number of collected subsets reachable), while world memory needs 0 internal bits for any N, at a cost of N note actions.
- **H5 (fragility).** Notes fail when s_free is perturbed by others (scramble), giving a measurable failure mode that internal memory does not have. Report this honestly; it bounds when world memory is the right choice.

## First testbed (R1)

`VisitOnce` corridor: N items in L cells; the agent sees (position, item here, mark here) but not whether an item was collected. Actions: LEFT, RIGHT, COLLECT, MARK, DONE, COLLECT_MARK (collect and set the item aside in one motion, i.e. motor action × note bit). Interruptions teleport the agent to a random cell with probability p_int, so it must re-identify collected items.

Note: with a single combined action, a memoryless policy can solve the task (COLLECT_MARK on an unmarked item, move on marked ones). With separate COLLECT and MARK actions, a memoryless deterministic policy cannot (the observation is identical before and after COLLECT), so a 1-bit internal memory is needed even with notes. This is a real property of the action interface and worth reporting: in manipulation the note is most useful when it is a *variation of how the motor action ends* (where the object is put down), not a separate step.
