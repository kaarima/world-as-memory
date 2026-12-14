# R2 Task A, first result: the R1 picture holds with physical boxes in MuJoCo

Date: 2026-12-14. Still a tabular learner on primitive actions; this checks that notes written as place poses survive real contact physics and noisy pose reading, not that a low-level controller can learn them.

## Setup
- Env `ProcessOnce(n_slots=6, n_objects=3, max_steps=40)` (`src/wam/envs/mj_process_once.py`): boxes (5 cm cubes) on a table in MuJoCo. Actions LEFT, RIGHT, PROCESS (pick and put back in canonical pose), PROCESS_NOTE (pick and put back with a different pose), DONE. Same rewards as R1 (+1 first process, −1 re-process, −1 per unprocessed box at the end), note cost 0.02.
- Note kinds: **yaw** (put down rotated by 45°) or **offset** (put down 4 cm further back). Every place has pose error (σ = 5 mm position, 0.05 rad yaw) and the box is dropped and settles for 60 MuJoCo steps (0.24 s). The agent reads the note through a noisy pose estimate (σ 5 mm / 0.05 rad), thresholded at half the note size. The processed flag is never observed.
- The pick is kinematic and the hand is not simulated (primitive level). A simulated arm comes later.
- Agent: same k-bit finite-state controller and Sarsa(λ) as R1, 15 000 episodes, greedy evaluation on 300 episodes. **Clearing probe**: every box put back in canonical pose after step 10.
- 5 seeds per cell (0–4 train, 10 000+seed eval, 20 000+seed probe), mean ± std across seeds.

Reproduce (4 CPU cores, ~25 min, at commit `df10ea2`):

    python experiments/r2_task_a.py --out docs/results/r2 --episodes 15000 --seeds 5 --eval-episodes 300
    python experiments/r1_report.py docs/results/r2

Raw per-seed JSON: `docs/results/r2/a1_fsc.json`.

## Results (yaw notes unless stated)

| interruptions | notes | k | success | return | notes / ep | return, notes cleared | re-processed, notes cleared |
|---|---|---|---|---|---|---|---|
| 0 | no | 0 | 0.00 ± 0.00 | −3.00 ± 0.00 | 0 | −3.00 | 0.00 |
| 0 | no | 2 | 0.99 ± 0.02 | 2.98 ± 0.05 | 0 | 2.99 | 0.00 |
| 0 | yes | 0 | 1.00 ± 0.00 | 2.94 ± 0.00 | 3.00 | 2.82 ± 0.14 | 0.11 ± 0.14 |
| 0 | yes | 2 | 1.00 ± 0.00 | 2.95 ± 0.01 | 2.55 | 2.53 ± 0.22 | 0.41 ± 0.22 |
| 0.1 | no | 0 | 0.00 ± 0.00 | −3.00 ± 0.00 | 0 | −3.00 | 0.00 |
| 0.1 | no | 2 | 0.48 ± 0.22 | 0.79 ± 1.46 | 0 | 0.79 | 0.85 |
| 0.1 | yes | 0 | 0.89 ± 0.16 | 2.67 ± 0.44 | 2.86 | 0.70 ± 0.02 | 1.92 ± 0.40 |
| 0.1 | yes | 2 | 0.91 ± 0.04 | 2.73 ± 0.09 | 2.79 | 1.07 ± 0.09 | 1.66 ± 0.04 |
| 0.1 | offset notes | 0 | 0.90 ± 0.09 | 2.66 ± 0.23 | 2.90 | 0.64 ± 0.03 | 1.99 ± 0.23 |
| 0.1 | offset notes | 2 | 0.96 ± 0.02 | 2.81 ± 0.04 | 2.98 | 1.12 ± 0.09 | 1.70 ± 0.08 |

## Findings
1. **H1 holds in MuJoCo.** A memoryless agent fails without notes (success 0.00) and succeeds with them (1.00), writing exactly one note per box. The agent learns to rotate the box it has just processed from reward alone.
2. **H3 for the tabular learner holds again.** With interruptions, 2 bits of internal memory reach 0.48 ± 0.22 success; a memoryless agent with notes reaches 0.89 and one with notes and 2 bits 0.91–0.96. (R1 showed a 64-unit GRU closes this gap in the toy; the GRU has not been run on Task A yet.)
3. **Over-marking is gone.** In the toy, cheap notes led to 5–8 marks for 3 items. Here notes can only be written on boxes, by processing them, and agents write 2.5–3.0 notes for 3 boxes. Tying the note to the object action removes spurious notes.
4. **Both note kinds work.** Rotation and push-back give the same success within noise. Offset notes are a bit harder to read (pose noise is ~1/3 of the threshold), which shows as rare re-processing (0.01–0.03 per episode).
5. **Fragility again (H5).** With interruptions, clearing the table at step 10 drops return from ~2.7 to 0.6–1.1 with ~2 re-processed boxes. Agents with 2 spare bits keep only a slightly better backup (1.66 vs 1.92 re-processed).

## Caveats
- Kinematic pick, no arm: contact physics only matters for how the box settles and how readable the note is. The next step is a simulated gripper (or a mocap hand with a weld grasp) so that a note costs real motion.
- The pose estimate is a stand-in for perception; nothing here uses images.
- Without interruptions the probe hardly matters for k=0 (one sweep, no revisits), so the probe numbers that mean something are the interruption rows.
