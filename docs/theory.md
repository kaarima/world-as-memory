# R4 Theory: what memory and notes can and cannot do in Tasks C and B

Date: 2026-12-20. Scope: Task C (`CountToK`, count to K), the simplest task where the memory a policy needs grows with the task and the note can be read wrongly. Three small results, each checked against the runs in `docs/r2_task_c_first_result.md`. They are first steps towards the R4 item "bounds relating internal-memory capacity, trace persistence / noise and return"; R1 and Task A are not covered yet. Section 5 (added 2026-12-21) covers Task B.

Notation. K repetitions to count. A k-bit controller has 2^k memory states, starts in state 0, and a **wipe** sends it back to state 0 with probability w after every step (as `FSCAgent` does). A **note** is one token moved from the "to do" to the "done" line; the policy observes how many tokens it reads on the "done" line. Each read of a token is wrong with probability p_up (a to-do token read as done) or p_down (a done token missed). Code for every number below: `src/wam/agents/count_reference.py`.

## 1. Capacity: how many notes a k-bit policy must write

**Claim.** Without wipes and read noise, a deterministic k-bit policy that counts exactly to K with probability 1 must move at least

    N*(K, k) = ceil((K + 1) / 2^k) − 1 = floor(K / 2^k)

tokens, and this is achievable.

**Why.** Look at the moments just before each decision in a successful run, when the true count is c = 0, 1, ..., K. What the policy can use at that moment is the pair (memory state, tokens read). If two counts i < j shared the same pair, everything after would repeat identically (the policy is deterministic, the tokens read change only through its own actions, and time is not observed), so it would press the same number R of further times from both, and i + R and j + R cannot both equal K. So the K + 1 counts need K + 1 different pairs. With at most N tokens moved there are at most 2^k (N + 1) pairs, so 2^k (N + 1) ≥ K + 1. A mixed-radix counter reaches the bound: keep c mod 2^k in memory and move one token each time it wraps (PRESS_NOTE presses and moves in one action).

Special cases: memoryless (k = 0) needs K tokens, the tally; k ≥ ceil(log2(K + 1)) needs none, the counter. This is the capacity threshold of finding 1 in the Task C report, plus what lies between.

**Against the runs** (no wipes, note cost 0.02):

| K | bits | least notes N* | learned notes / episode | source |
|---|---|---|---|---|
| 2, 3, 5, 7 | 0 | K | 2.00, 3.00, 5.00, 7.00 | C1 scaling |
| 3 | 2 | 0 | 2.00 | C1 scaling |
| 5 | 2 | 1 | 3.00 | C1 scaling |
| 7 | 2 | 1 | 4.33 | C1 scaling |
| 3 | 2 | 0 | 2.00 / 1.67 / 0.67 / 0.00 at cost 0.02 / 0.05 / 0.15 / 0.3 | C1 cost |
| 7 | 3 | 0 | 2.67 / 2.67 / 1.00 / 1.33 at cost 0.02 / 0.05 / 0.15 / 0.3 | C1 cost |

Memoryless agents sit exactly on the bound; agents with spare memory write 2 to 4 times more notes than they need. The bound gives a number for the "cheap notes are over-used" finding of R1 and Task C: at K = 7 with 2 bits and cost 0.02 the excess costs 0.07 return per episode.

## 2. Wipes: the ceiling of memory without notes

**Claim.** Without notes, any deterministic policy succeeds with probability at most (1 − w)^K, whatever its number of bits. The internal counter reaches it.

**Why.** Without notes the tokens never move, so what the policy reads carries no information about the count. A deterministic policy that succeeds without wipes does exactly K presses and then DONE, so K wipe draws fall between the first press and DONE. If any of them fires, the policy is back in its start state with c ≥ 1 presses already done and, reading nothing new, behaves as from the start again: it presses at least K more times and overshoots. So all K draws must miss.

**Stochastic policies can beat it when wipes are frequent.** A memoryless policy that presses with probability ρ and says DONE otherwise succeeds with probability ρ^K (1 − ρ), at most K^K / (K + 1)^(K + 1) (0.049 at K = 7, ignoring the time limit). That beats (1 − w)^7 once w > 0.35. At the w = 0.05 we use, the bound is far above this (0.70 vs 0.049), and our learners evaluate greedily (deterministic), so the bound applies to every number we report. This matches Singh, Jaakkola & Jordan (1994), who point out that in partially observable problems stochastic policies can do better than deterministic ones.

**Against the runs.** Learned counters reach the ceiling within noise at K = 2, 3, 5 (0.90, 0.86, 0.75 vs 0.90, 0.86, 0.77, C1 scaling). The one cell far below it (3 bits, K = 7: 0 vs 0.70) is a learning failure, as reported. The tally is not limited by w at all (1.00 in every wiped cell).

## 3. Read noise: the ceiling of the tally

**Claim (exact for the hand-built tally, not a bound for all memoryless policies).** If each token read is wrong independently with p_up / p_down, the tally (press and move while fewer than K tokens are read, then DONE) succeeds with probability

    S_tally = (1 − p_down)^K · Π_{c = 0}^{K−1} [1 − p_up^(K−c) (1 − p_down)^c]  ≈  (1 − p_up)(1 − p_down)^K  for small p.

**Why.** With c presses done the read is (c − D) + U with D ~ Bin(c, p_down) misses and U ~ Bin(K − c, p_up) phantoms. Before K the tally can only fail by reading K too early, which needs every one of the K − c to-do tokens read as done and no done token missed. At K it fails if any done token is missed (it presses again and overshoots). For small p only the last press and the final read matter.

The note's readability is set by geometry: the threshold sits half a note offset from both lines, so p_up = Φ(−offset / (2σ_read)) and p_down = Φ(−offset / (2·sqrt(σ_read² + σ_place²))). Only offset / σ counts: a note that is moved further (more motion, more cost) is a note that is read more reliably.

**The two failure modes mirror each other.** A wipe hurts a counter at each of K presses, (1 − w)^K; a misread hurts a tally at K + 1 reads, about (1 − p)^(K + 1). Both decay geometrically in K. Internal memory and a physical note each have a "persistence" number (1 − w per step, 1 − p per read), and the better store for a long count is the one with the higher number, not the one that is "inside" or "outside".

**Check against simulation** (hand-built tally in `CountToK`, 5000 episodes, table in section 4): within 0.01 at every noise level, for K = 3 and 7. The learned memoryless tally reaches it at K = 3.

## 4. Readability sweep: hand-built and learned agents

Reproduce (4 CPU cores): learned agents ~37 min at commit `def5b83`, hand-built ~2 min at commit `50dec89`:

    python experiments/r2_task_c.py --out docs/results/r2 --episodes 20000 --seeds 3 --eval-episodes 300 --grid read
    python experiments/r2_task_c_read_reference.py --out docs/results/r2 --episodes 5000 --seed 0
    python experiments/r2_task_c_report.py docs/results/r2 docs/figures

Same env, learner and protocol as the Task C report (3 seeds, better of two exploration schedules per seed, chosen on training returns); only the read noise σ changes (0.005 m is the C1 scaling grid). Raw JSON: `docs/results/r2/c1_read.json`, `docs/results/r2/c1_read_reference.json`. Figure: `docs/figures/r2_task_c_read.png`. Misread chance per token and read: σ 0.01 → 0.6 %, 0.015 → 4.8 %, 0.02 → 10.6 %.

**Hand-built policies** (5000 episodes each, success; the closed forms of sections 2 and 3 in brackets):

| K | wipes | policy | σ 0.005 | σ 0.01 | σ 0.015 | σ 0.02 |
|---|---|---|---|---|---|---|
| 3 | any | tally | 1.00 (1.00) | 0.97 (0.97) | 0.82 (0.82) | 0.65 (0.64) |
| 3 | 0 | counter | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 | 0.05 | counter | 0.86 (0.86) | 0.86 (0.86) | 0.86 (0.86) | 0.86 (0.86) |
| 3 | 0.05 | redundant | 1.00 | 0.98 | 0.86 | 0.71 |
| 7 | any | tally | 1.00 (1.00) | 0.94 (0.94) | 0.66 (0.67) | 0.42 (0.42) |
| 7 | 0.05 | counter | 0.70 (0.70) | 0.70 (0.70) | 0.70 (0.70) | 0.70 (0.70) |
| 7 | 0.05 | redundant | 1.00 | 0.95 | 0.70 | 0.46 |

The closed forms match the simulation everywhere (within 0.01). The hand-built redundant policy (count in memory, fall back on the tally only when memory is back at 0) is only as good as its first read: it cannot tell the start from a wipe, so a phantom token at the start already breaks it. It beats the tally at every noise level, and the counter only while reads are reliable (σ ≤ 0.01).

**Learned agents** (success, mean ± std over 3 seeds; hand-built of the same kind in brackets, "tally + 2 bits" against the redundant policy, which needs 3 bits at K = 7):

| K | wipes | agent | σ 0.005 | σ 0.01 | σ 0.015 | σ 0.02 |
|---|---|---|---|---|---|---|
| 3 | 0 | tally | 1.00 [1.00] | 0.97 ± 0.01 [0.97] | 0.82 ± 0.01 [0.82] | 0.66 ± 0.02 [0.65] |
| 3 | 0 | tally + 2 bits | 1.00 | 0.97 ± 0.02 | 0.96 ± 0.04 | **1.00** |
| 3 | 0 | counter | 1.00 | 1.00 | 1.00 | 1.00 |
| 3 | 0.05 | tally | 1.00 | 0.97 ± 0.01 | 0.82 ± 0.01 | 0.66 ± 0.02 |
| 3 | 0.05 | tally + 2 bits | 0.97 ± 0.03 [1.00] | 0.95 ± 0.05 [0.98] | 0.87 ± 0.02 [0.86] | **0.88 ± 0.03** [0.71] |
| 3 | 0.05 | counter | 0.86 ± 0.03 | 0.85 ± 0.01 | 0.87 ± 0.00 | 0.86 ± 0.01 |
| 7 | 0 | tally | 1.00 | 0.94 ± 0.02 [0.94] | **0.00** [0.66] | **0.00** [0.42] |
| 7 | 0 | tally + 2 bits | 1.00 | 0.90 ± 0.03 | 0.00 | 0.03 ± 0.03 |
| 7 | 0 | counter | 1.00 | 0.61 ± 0.44 | **0.01 ± 0.01** [1.00] | **0.01 ± 0.01** [1.00] |
| 7 | 0.05 | tally | 1.00 | 0.62 ± 0.44 | 0.00 | 0.00 |
| 7 | 0.05 | tally + 2 bits | 0.93 ± 0.03 | 0.85 ± 0.01 | 0.00 | 0.00 |
| 7 | 0.05 | counter | 0.00 [0.70] | 0.23 ± 0.32 | 0.01 ± 0.01 | 0.03 ± 0.02 |

Findings
1. **The learned tally sits on its ceiling** at K = 3: 0.97, 0.82, 0.66 against 0.97, 0.82, 0.65. Read noise hurts a note exactly as section 3 predicts, and wipes do not touch it.
2. **With 2 bits and notes the learner moves the count to whichever store is more reliable.** As reads get worse, it stops relying on the tokens: at σ = 0.02 without wipes it succeeds every time and tidying the tokens no longer hurts it (probe success 0.99 vs 0.34 at σ = 0.01), so the count is back in memory; it still moves 1.3 tokens per episode that it does not read (again the over-writing of section 1). With wipes it stays within 0.03 of the better pure store at every noise level (0.97, 0.95, 0.87, 0.88 vs 1.00, 0.97, 0.86, 0.86): close to the tally while reads are good, close to the counter when they are bad, and above the hand-built redundant policy at σ = 0.02 (0.88 vs 0.71). The margin over the counter at σ ≥ 0.015 (0.01–0.02) is within seed noise, so the claim is "as good as the better store", not "better than both".
3. **Negative: at K = 7, read noise of 1.5 cm or more breaks the tabular learner for every agent, also for the counter, whose reads carry no information at all.** The tokens never move without notes, yet phantom reads (about 3 in 10 reads at σ = 0.015 with 7 tokens) split the counter's states by observation, and each rare (read, memory) pair has to be learned separately. At σ = 0.01 one seed in three already fails for the tally with wipes and for the counter without them (the ± 0.44 cells). This is a property of the learner (no generalisation across observations), not of notes or of memory; the K = 7 noisy cells say nothing about the hypotheses.

So readability is a real cost of a physical note, it has a clean closed form, and a learner with a small memory adapts to it at K = 3. Testing this at larger K needs a learner that generalises across observations (the GRU), which is already the next Task C item.

## 5. Task B: a fact learned by touch, kept across a delay

Setup (`DrawerRecall`, `src/wam/envs/mj_drawer_recall.py`): N drawers, one opens (uniform at random), the robot tries them in order 0..N−1 and sees "open" only at the one that opens, then waits D steps, then has to open the right one. Without notes nothing in the scene shows which drawer opened. Wipes as before: after every step the memory goes to state 0 with probability w. Code: `src/wam/agents/drawer_reference.py`.

**Claim 5a (capacity, any policy, stochastic too).** Without notes, a k-bit policy succeeds with probability at most min(1, 2^k / N).
Why: at the choice the observation is the same for every target, so the answer depends only on the memory state m. Success = (1/N) Σ_i Σ_m P(m | i) π(i | m) ≤ (1/N) Σ_m Σ_i π(i | m) = 2^k / N.

**Claim 5b (wipes, any policy without notes, stochastic too).** Success is at most

    S*(N, D, w) = (1 + Σ_{j=1}^{N−1} (1 − w)^(N + D − j)) / N,

and a deterministic policy with ⌈log2 N⌉ bits reaches it.
Why: if the target is drawer j, the robot learns it at step j, and N + D − j wipe draws follow before the choice. After the last wipe that fires, at step τ ≥ j, the memory is 0 and everything the robot sees afterwards is the same for every target (all drawers shut, the delay has no clock), so its answer has a distribution g_τ that does not depend on the target. Summing over targets, the wiped episodes add at most Σ_τ P(last wipe at τ) Σ_{j ≤ τ} g_τ(j) ≤ P(any wipe after step 0) = 1 − (1 − w)^(N+D) to N · success, and the unwiped ones at most Σ_j (1 − w)^(N+D−j). Adding the two gives S*. Reached by: memory holds the index of the drawer that opened, and state 0 means both "drawer 0" and "not found yet" (if it is not drawer 0 the robot will still see it open later). The free memory state should go to drawer 0, whose index would face the most wipes; giving it to the last drawer (the obvious encoding, "not found = the last one") is strictly worse when w > 0. With only 2^k < N states the same argument gives (1 + Σ_{j=1}^{2^k−1} (1 − w)^(N+D−j)) / N, which is 2^k / N without wipes (5a).

(5b needs a scene that shows nothing after the last wipe: with vibration that moves a shut drawer it fails, see section 6.)

So memory without notes decays with the delay, roughly like (1 − w)^D, and no learner can do better. A note does not depend on D or w at all; it fails only through reads (claim 5c) or if the scene changes.

**Claim 5c (the note policy under read noise, exact).** The hand-built note policy (leave the open drawer ajar, then open the lowest drawer read as ajar, the last one if none) succeeds with probability (1/N) Σ_i [(1 − p_up)^i (1 − p_down) + 1{i = N−1} (1 − p_up)^(N−1) p_down], where p_up is the chance a shut drawer reads as ajar and p_down the chance the ajar one reads as shut. With the default read noise (σ 4 mm, threshold 15 mm, the gap rests at 30 ± 4 mm) both are below 0.5 %.

**When notes pay.** With note cost c the note policy returns 2 S_note − 1 − c, memory 2 S* − 1, so notes win when c < 2 (S_note − S*). Without wipes S* = 1 and notes never pay; with wipes the break-even cost grows with the delay.

## 6. Task B with both stores decaying: wipes and notes that creep shut

Setup: as section 5, plus vibration during the delay: every drawer that is not fully shut gets a random kick at each delay step (`DrawerRecall(vibrate_shut=False)`; a shut drawer sits on its catch), so a note random-walks and can creep below the read threshold. Code: `both_success`, `note_timelines`, `offline_success` in `src/wam/agents/drawer_reference.py`.

**Why the catch matters.** With the older env default (`vibrate_shut=True`) the *shut* unlocked drawer is kicked too and creeps out, while locked drawers cannot move. Then the scene shows the answer without any note: a policy with no memory and no note scores 0.34 / 0.59 / 0.74 at 0.1 / 0.2 / 0.3 m/s (N 4, D 16, 400 episodes), against chance 0.25, and claim 5b does not hold (its proof needs "all drawers shut after the last wipe"). Every result below uses the catch; the leak control sits at 0.22–0.28 in all 336 cells (1000 episodes each, chance 0.25).

**A second look.** At the choice a robot may waste one step (`CLOSE`) and read the drawers again before the time-out (the episode allows N + D + 2 steps), so every policy below looks again when nothing reads ajar and its memory is empty, and the bound counts that read.

**Claim 6a (both stores, no refresh, exact under independence).** The policy `both` leaves the drawer ajar and keeps its index in memory as in 5b. At the choice it trusts a non-zero memory (a wipe only ever sets memory to 0, so a non-zero memory is never wrong), else a drawer read as ajar, else it looks again, else drawer 0. Wipes and vibration are independent, and vibration acts only during the delay, so a note is seen at the choice with a probability q that does not depend on its drawer. Then, up to misreads,

    S_both = (1 + Σ_{j=1}^{N−1} [m_j + (1 − m_j) q]) / N = P_note + (1 − q)(S* − 1/N),   m_j = (1 − w)^(N+D−j),

with q = (N P_note − 1) / (N − 1). This is the textbook parallel-redundancy line: the answer is lost only if both stores lose it.

**Claim 6b (information bound, any policy that may write the note, any memory size).** Fix the wipe draws and let τ be the step after which the last wipe fires (τ = −1 if none). Give the robot τ for free. After τ it knows only what it sees from then on. Call a "sign" seeing the target open in front of it, or reading the target ajar. With a sign it can answer right. Without one, the target is one of the C = min(τ, N − 1) + 1 drawers it tried at or before τ, each with prior 1/C. Because reads are thresholded bits, every no-sign history is the same observation sequence (up to a shut drawer misread as ajar), so the answer has one distribution g over drawers whatever the target. Let s_j be the chance that drawer j, if it is the target, shows a sign after τ: s_j = s if the robot marked it (the same s for every drawer, since vibration starts only with the delay) and 0 if it left it shut. Then

    P(right | τ, target among those C) ≤ (1/C) [ Σ_j s_j + Σ_j (1 − s_j) g(j) ] ≤ (1/C) [ Σ_j s_j + max_j (1 − s_j) ].

Marking every drawer gives (1/C)[C s + 1 − s]; leaving one drawer unmarked gives (1/C)[(C − 1) s + 1], the same; leaving more unmarked gives less. (Targets tried after τ are seen open in front, so they always give a sign.) So the best any policy can do given τ and a target among the C is s + (1 − s)/C, which is what the bound averages over episodes: U = E[ 1{sign after τ} + 1{no sign} / C ]. One step needs care: the wipe after the wasted step at the choice only hurts a robot that looks again, so when it fires the bound takes, episode by episode, the better of answering at once or looking again (a slightly loose, prophet-style choice). U depends on what the robot can see: watching, every delay step is a chance to see the note; away (`watch_delay=False`), only the drawer steps and the two reads at the choice count. Misreads are left out: a shut drawer reads ajar in under 0.01 % of reads, but there are N reads per step, so at D = 64 about 1 % of episodes contain one.

**Claim 6c (the bound is met by the simplest policy that uses both stores).** Watching, `refresh` (copy a drawer read as ajar into an empty memory at every step) matches U within about 0.01 (paired per-episode differences, numbers in `docs/r2_task_b_crossover.md`). Away, refresh can copy only during the drawer phase, so `both` and refresh are close, and both sit just below the away bound. So for the policies we can think of, there is little left to gain: keep both stores, trust memory when it holds something, and while the note is visible keep repairing memory from it. The repair goes one way only: during the wait the robot has no free hand (every delay action is a wait), so it cannot re-mark the note from memory. That asymmetry is an assumption of the interface, not a finding: a re-mark action during the wait would allow the other direction (not modelled).

**What the map shows**: see `docs/r2_task_b_crossover.md`.

## What this does not cover yet
- A bound for mixtures under both wipes and read noise (the redundant policy in section 4 is one hand-built point, not an optimum).
- Stochastic policies beyond the one counterexample; the learning problem (why learners over-write notes, finding 4 of the Task C report).
- R1 (`VisitOnce`) and Task A, where the needed memory is a set, not a number; H4 there is the same counting argument over reachable subsets, not yet written out.
