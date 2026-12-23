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

### Where the boundary is: internal memory vs a note

The split is set by the agent–environment interface, not by persistence:

- **Internal memory** is any state the agent carries that the environment's dynamics do not act on and that the agent can set at will and read back without its sensors: the finite-state memory m, a GRU hidden state, a frame stack, a Peshkin-style memory register, and a text scratchpad or chain of thought fed back into a model's own input.
- **A physical note** is information stored in s_free that the agent can only *write* through its actuators (a motor action, which costs time) and only *read* through its normal sensors (noisy perception). The world's own dynamics act on it: it can creep (Task B vibration), be misread (Task C read noise) or be tidied by someone else (the clearing probe).

This follows the classic rule that whatever the agent cannot change arbitrarily belongs to its environment (Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed.), and the line Martin et al. (2026) draw between explicit memory states the agent manipulates (Peshkin et al. 2001) and memory realized "through environment dynamics and the conventional, unprivileged sensory stream".

Consequences:
- A text scratchpad (Notes-to-Self, 2602.21013; DexMemArena's GT Memory, 2612.21537) is internal memory here, even though Notes-to-Self calls it "external": the policy writes and reads it directly. Text written on a whiteboard and read through the camera is a physical note.
- That notes survive a policy restart (the wipe model) is a consequence of the definition, not the definition. A scratchpad saved to disk would also survive a restart, so robustness to wipes alone does not separate the two; a persistent internal register (bits that survive wipes and cost no motion) is the control that separates "persistent" from "physical".
- **Watching vs away (an interface assumption).** While it waits, the robot may still see the scene but has no free hand: every delay action is a wait. So during the wait memory can be repaired from a visible note, but the note cannot be repaired from memory. This asymmetry is chosen, not found. Task B makes it a switch (`watch_delay`): away, the robot sees nothing until it comes back, and keeping both stores is plain redundancy; watching, refreshing memory from the note does better (`docs/theory.md`, section 6). A re-mark action during the wait would make the repair go both ways (not modelled).
- "World memory" is an operational term for this interface, not a claim about extended cognition (Clark & Chalmers 1998 would call both kinds extended).

## Hypotheses

- **H1 (substitution).** When internal memory is scarce (small k or large λ) and notes are available, learned policies use notes and reach the return of a policy with sufficient internal memory. When notes are unavailable, return drops.
- **H2 (trade-off).** For fixed c > 0 there is a crossover in (k, λ): with enough cheap internal memory the agent stops writing notes. The crossover moves with c.
- **H3 (robustness).** Under internal-memory loss (p_wipe > 0) or episode interruptions, world-memory policies degrade much less than internal-memory policies, because notes persist across the loss.
- **H4 (scaling).** For "visit each of N objects once", internal memory needs ~N bits (log of the number of collected subsets reachable), while world memory needs 0 internal bits for any N, at a cost of N note actions.
- **H5 (fragility).** Notes fail when s_free is perturbed by others (scramble), giving a measurable failure mode that internal memory does not have. Report this honestly; it bounds when world memory is the right choice.
- **H6 (crossover, Task B).** When both stores decay (memory through wipes, notes through a moving scene), which one wins flips along a boundary in (wipe rate, note decay) that moves with the delay; keeping both is worth most near that boundary, and a learner that may write notes ends up using both there.

## First testbed (R1)

`VisitOnce` corridor: N items in L cells; the agent sees (position, item here, mark here) but not whether an item was collected. Actions: LEFT, RIGHT, COLLECT, MARK, DONE, COLLECT_MARK (collect and set the item aside in one motion, i.e. motor action × note bit). Interruptions teleport the agent to a random cell with probability p_int, so it must re-identify collected items.

Note: with a single combined action, a memoryless policy can solve the task (COLLECT_MARK on an unmarked item, move on marked ones). With separate COLLECT and MARK actions, a memoryless deterministic policy cannot (the observation is identical before and after COLLECT), so a 1-bit internal memory is needed even with notes. This is a real property of the action interface and worth reporting: in manipulation the note is most useful when it is a *variation of how the motor action ends* (where the object is put down), not a separate step.
