# Roadmap

Work top to bottom. Every item ends with code that runs and tests that pass (CPU), or a written note in `docs/`.

## R0 – Novelty check (do first)
- [x] Thorough related-work search: stigmergy / autostigmergy in RL, "Artifacts as Memory Beyond the Agent Boundary" (arXiv 2604.08756), external-memory RL (Peshkin et al. 2001), robot memory policies (GMP 2604.18933, CAMP 2606.21188, MEM 2603.03596, RMBench 2603.01229, RoboMME 2603.04639, LIBERO-Mem 2511.11478, CGEM 2611.16386, AURA 2606.02775, surprise-gated memory 2606.03787), situated / extended cognition
- [x] `docs/related_work.md`: what exists, closest work, exact gap; flag immediately if deliberate external memory for manipulation already exists
- [x] `docs/problem_formulation.md`: POMDP with internal-memory budget; definition of a "physical note"; hypotheses

## R1 – Toy testbed (fast, CPU)
- [x] Project skeleton, CI
- [x] Grid "visit each item once" task with optional markable objects, combined collect-and-mark action, mark cost, interruptions, mark-erasure probe
- [x] Internal-memory budget: k-bit finite-state controller with memory wipes (`src/wam/agents/fsc.py`)
- [x] Soft cost per bit (λ per held bit per step), E7: prunes idle bits, does not push towards notes (`docs/r1_first_result.md`)
- [ ] k-dim continuous-state version
- [x] Tabular RL from scratch: memoryless + finite-state controller, Sarsa(λ)
- [x] Small recurrent (GRU) baseline trained with policy gradient, to check that H3 is not an artifact of tabular Sarsa (it partly is: see `docs/r1_first_result.md`)
- [x] First result: does the agent learn to mark objects when memory is costly? `docs/r1_first_result.md`
- [x] Scaling in N items (H4, tabular) and separate COLLECT/MARK ablation
- [ ] GRU scaling in N (script + notebook ready: `notebooks/r1_gru_scaling.ipynb`, not run yet)
- [x] Information-bottleneck cost on the GRU state: price per nat on the carried state, E9 (`docs/r1_first_result.md`)
- [x] Stable training of the priced GRU without notes: clip the noisy carried state, cap the noise scale, learned prior; E10 (`docs/r1_first_result.md`)
- [x] Hand-built cheapest memory as a reference for E10 (E12): the no-notes GRU is far below it, so the E10 curve is a learning failure (`docs/r1_first_result.md`)
- [ ] Longer training of the no-notes priced GRU at prices 0.003–0.03 (E13, notebook ready: `notebooks/r1_long_priced_memory.ipynb`, not run yet)
- [x] Do the extra cheap notes under a memory price carry information? No: repeats and unused breadcrumbs from sampling noise, while the agent runs to the time-out instead of calling DONE (E11)
- [ ] Close the free time-out loophole: decided 2026-12-22, step cost 0.01 is the main R1 setting (`docs/r1_first_result.md`); re-run E10–E12 with it (`--exp e14`, `notebooks/r1_step_cost.ipynb`, not run yet)

## R2 – MuJoCo manipulation tasks
- [x] Task A: process each of N objects exactly once, notes = rotated / pushed-back place pose (`docs/r2_task_a_first_result.md`; kinematic pick, no arm yet)
- [x] Task A with a simulated hand (mocap hand, weld grasp; a note is charged by its extra motion time) (`src/wam/envs/mj_gripper_process_once.py`)
- [ ] Task A with real fingers (contact grasp instead of the weld)
- [x] GRU on Task A (`experiments/r2_gru.py`)
- [x] Task B: remember which drawer opens (the others are locked) across a delay; note = leave it ajar (`docs/r2_task_b_first_result.md`; kinematic, tabular)
- [x] Task B delay grid and notes that creep shut (vibration grid)
- [x] GRU on Task B: it holds the drawer across every delay with 4 drawers (tabular failure = learner limit), sits on or below the bound under wipes, and keeps a backup refreshed from the note (`docs/r2_task_b_first_result.md`, b2)
- [ ] Task B follow-ups: heavy-box variant with a real lift; GRU at 8 drawers, D = 64 with a longer budget; more seeds and earlier / later clearing for the refreshed-backup finding
- [x] Task B crossover map: wipes × vibration × delay (336 cells), S* against simulated note survival, both stores with and without refresh, information bound reached by refresh (`docs/r2_task_b_crossover.md`, theory section 6); env fix: shut drawers on a catch (the old vibration leaked the answer)
- [x] GRU agents on 4 cells of the map at D = 16 (b4): on the refresh line, clearing probes match a refreshed backup
- [ ] GRU agents on the map at D = 64 (`notebooks/r2_task_b_crossover_d64.ipynb`, not run yet)
- [x] Re-mark action during the wait (two-way repair): memory restores a faint note, beats refresh where both stores are lossy; topping up a visible note hurts (`docs/r2_task_b_crossover.md`)
- [x] GRU that may use the re-mark action, one cell: learns to nudge, ends on the refresh line (0.84), not at `remark` (0.88)
- [x] Probe when the nudging GRU nudges: both kinds, about 40 % on a visible note, misses about 4 of 5 repair chances (`docs/r2_task_b_crossover.md`)
- [x] Longer budget (96k) for the nudging GRU: +0.016 ± 0.017 on average (noise level); 1 of 4 seeds reaches `remark` (0.88); agents stop nudging the drawer whose note they can see (`docs/r2_task_b_crossover.md`)
- [x] Eight seeds at 96k for the nudging GRU: 1 of 8 reaches `remark`, mean 0.849 (near `refresh`); success tracks repair chances taken (r = -0.93 with missed chances) (`docs/r2_task_b_crossover.md`)
- [x] Nudge cost schedule (free at first, rising to the note cost over half of training), 48k, 4 seeds: no gain (-0.004 ± 0.004), more wrong-drawer nudges, same missed repair chances (`docs/r2_task_b_crossover.md`)
- [ ] Away-variant learned agents
- [x] Persistent-register control: k internal bits that survive wipes and cost no motion, to separate "persistent" from "physical" (`docs/r2_task_b_crossover.md`): the register dominates the note in every Task B cell tried
- [x] Task C: count-to-K (repeat an action K times; tokens can be moved) (`docs/r2_task_c_first_result.md`; kinematic, tabular)
- [x] Task C readability sweep (`docs/theory.md`, section 4)
- [ ] Task C follow-ups: K shown only at the start, GRU with the priced bottleneck on Task C (also needed for noisy reads at K = 7)
- [ ] Scripted experts + demo datasets; interruption / reset-mid-episode variants

## R3 – Policies
- [ ] Baselines: memoryless MLP, GRU, history transformer, gated memory
- [ ] Method: memory-budgeted policy (information bottleneck on internal state) trained with RL; imitation + RL fine-tuning variant
- [ ] Kaggle/Colab notebooks for GPU training

## R4 – Theory
- [x] First results for Task C: least notes for a k-bit counter, wipe ceiling (1 − w)^K, read-noise ceiling of the tally (`docs/theory.md`)
- [x] Empirical check on Task C (C1 grids and the readability sweep)
- [x] Task B: capacity bound 2^k / N and the best possible memory under wipes, for any policy without notes (`docs/theory.md`, section 5)
- [ ] Bounds for R1 / Task A (memory over sets of items), and for mixtures under both wipes and read noise

## R5 – Paper
- [ ] Find open workshop calls (ICRA / RSS / CoRL 2027) and log deadlines in `docs/venues.md` (timelines logged 2026-12-14; no calls open yet, re-check Feb 2027)
- [ ] Figures, result tables, ablations
  - [x] Re-mark (two-way repair) figure and table: hand-built lines and all 17 nudging-GRU agents (`experiments/r2_remark_report.py`, `docs/figures/r2_task_b_remark.png`)
  - [x] Headline table, one memory-loss setting per MuJoCo task (A, B, C): memory only, note only, note + memory, notes cleared (`experiments/paper_tables.py`, `docs/paper_tables.md`)
  - [x] Task B crossover panel at D = 16: which store wins, with the learned gain from notes at the four GRU cells (`experiments/r2_task_b_paper_panel.py`, `docs/figures/r2_task_b_paper_panel.png`)
  - [x] Figure list for the draft: main paper vs appendix, each with its script (`docs/paper_figures.md`)
  - [x] Fig. 1: the three MuJoCo tasks with their notes, drawn from real episode states (`experiments/paper_fig1_tasks.py`, `docs/figures/paper_fig1_tasks.png`)
- [ ] Workshop paper draft (author writes the text), then extend to main conference
