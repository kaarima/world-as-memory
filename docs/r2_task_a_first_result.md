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

## Follow-up (session 5): a hand that carries the box, notes priced by motion (A3)

Env `GripperProcessOnce` (`src/wam/envs/mj_gripper_process_once.py`): same task, actions, rewards and observations, but PROCESS / PROCESS_NOTE now run a simulated pick-and-place. A mocap hand moves down to the box at 0.3 m/s, a weld constraint is switched on (stand-in for a closed gripper, no finger contacts yet), the hand lifts the box to 8 cm, carries it back over the slot, lowers it and releases it; the box settles under contact physics. The note is an extra motion while the box is in the air: a 45° wrist turn at 2 rad/s, or a 4 cm move back. **Motion is charged, not set by hand:** each process costs `time_cost` per second of executed hand motion beyond a plain pick-and-place (0.77 s), so a yaw note costs ≈ 0.02 at `time_cost` 0.05 and re-processing a noted box plain pays the turn back.

Same tabular agents as A1 (15 000 episodes, 300 evaluation episodes, clearing probe after step 10), **3 seeds** (0–2) per cell, mean ± std.

    python experiments/r2_task_a.py --env gripper --out docs/results/r2 --episodes 15000 --seeds 3 --eval-episodes 300
    python experiments/r1_report.py docs/results/r2

At commit `10166f4` (4 CPU cores, about an hour). Raw JSON: `docs/results/r2/a3_fsc_gripper.json`.

| interruptions | notes | k | time cost (yaw note cost) | success | return | notes / ep | return, notes cleared |
|---|---|---|---|---|---|---|---|
| 0 | no | 0 | 0.05 | 0.00 ± 0.00 | −6.77 ± 5.32 | 0 | −7.09 |
| 0 | no | 2 | 0.05 | 1.00 ± 0.00 | 3.00 ± 0.00 | 0 | 3.00 |
| 0 | yes | 0 | 0.05 (0.02) | 1.00 ± 0.00 | 2.94 ± 0.00 | 3.00 | 2.94 |
| 0 | yes | 2 | 0.05 (0.02) | 0.93 ± 0.10 | 2.71 ± 0.33 | 2.73 | 2.37 ± 0.53 |
| 0 | yes | 2 | 0.5 (≈0.2) | 0.93 ± 0.10 | 2.54 ± 0.07 | 1.57 ± 0.66 | 2.41 ± 0.08 |
| 0 | yes | 2 | 2.0 (≈0.8) | 1.00 ± 0.00 | 2.89 ± 0.00 | 0.00 | 2.89 |
| 0.1 | no | 0 | 0.05 | 0.00 ± 0.00 | −4.86 ± 2.63 | 0 | −4.68 |
| 0.1 | no | 2 | 0.05 | 0.47 ± 0.25 | 1.14 ± 0.73 | 0 | 1.12 |
| 0.1 | yes | 0 | 0.05 (0.02) | 0.87 ± 0.14 | 2.59 ± 0.40 | 2.82 | 0.69 ± 0.03 |
| 0.1 | yes | 2 | 0.05 (0.02) | 0.96 ± 0.02 | 2.86 ± 0.04 | 2.96 | 0.99 ± 0.06 |
| 0.1 | yes | 2 | 0.5 (≈0.2) | 0.93 ± 0.03 | 2.30 ± 0.07 | 2.60 ± 0.21 | 0.32 ± 0.06 |
| 0.1 | yes | 2 | 2.0 (≈0.8) | 0.75 ± 0.08 | 1.39 ± 0.24 | 0.50 ± 0.01 | 0.98 ± 0.40 |
| 0.1 | offset notes | 0 | 0.05 (≈0.007) | 0.94 ± 0.05 | 2.81 ± 0.15 | 2.92 | 0.79 ± 0.03 |
| 0.1 | offset notes | 2 | 0.05 (≈0.007) | 0.95 ± 0.02 | 2.86 ± 0.04 | 2.95 | 1.00 ± 0.05 |

Findings
1. **The A1 picture survives a carried box.** Memoryless + notes: success 1.00 without interruptions and 0.87–0.94 with them, against 0.00 without notes; 2 bits alone reach 0.47 under interruptions. Notes written by a wrist turn or a push while the box is in the hand settle and stay readable.
2. **Clean note-cost crossover with a physical cost (H2).** With 2 bits and no interruptions, notes per episode fall from 2.7 to 1.6 to 0 as the yaw note costs 0.02, 0.2, 0.8: when internal memory is enough, the agent stops paying for the wrist turn. With interruptions the crossover moves: at a note cost of 0.2 the agent still writes 2.6 notes per episode, and at 0.8 it still writes some (0.5) and gets more return (1.39) than 2 bits alone (1.14).
3. **Fragility again (H5).** Under interruptions, clearing the table after step 10 drops return from ~2.6–2.9 to 0.3–1.0.
4. The memoryless agent without notes does worse than in A1 (−6.8 vs −3.0) because it keeps re-processing boxes; with no way to tell them apart it never learns to stop. Not a property of notes.

Caveats: weld grasp, no fingers; 3 seeds (in each of the two k=2 cells with 0.93 ± 0.10 one seed reaches only 0.78–0.79 success); the reward per second of motion is a modelling choice, the time itself comes from the simulated trajectory.

## Follow-up (session 5): GRU on Task A (A2)

Same GRU actor-critic and settings as R1 E6 (`experiments/r2_gru.py`): kinematic Task A (A1 env), yaw notes at cost 0.02, input = one-hot slot, box here and the raw note signal (`encode_process_once`; the GRU has to learn the threshold), 96 000 episodes, evaluation on 500 episodes with sampled actions, clearing probe after step 10. **3 seeds** (0–2) per cell and only hidden 4 and 64; the full grid (hidden 4/16/64, 5 seeds) is `notebooks/r2_gru_task_a.ipynb`.

    python experiments/r2_gru.py --out docs/results/r2 --episodes 96000 --seeds 3 --eval-episodes 500 --hidden 64 --conds interrupt
    python experiments/r2_gru.py --out docs/results/r2 --episodes 96000 --seeds 3 --eval-episodes 500 --hidden 64 --conds wipe
    python experiments/r2_gru.py --out docs/results/r2 --episodes 96000 --seeds 3 --eval-episodes 500 --hidden 4 --conds interrupt wipe

Run as three slices (commits `decbd20`, `7ae199d`, `a15e034`; the GRU and env code are the same in all three) and merged into `docs/results/r2/a2_gru.json`.

| memory loss | notes | hidden | success | return | return, notes cleared |
|---|---|---|---|---|---|
| interruptions 0.1 | no | 4 | 0.23 ± 0.04 | −0.19 ± 0.09 | −0.27 |
| interruptions 0.1 | yes | 4 | 0.98 ± 0.00 | 2.89 ± 0.01 | 0.44 ± 0.04 |
| interruptions 0.1 | no | 64 | 0.99 ± 0.02 | 2.97 ± 0.04 | 2.97 |
| interruptions 0.1 | yes | 64 | 1.00 ± 0.00 | 2.94 ± 0.00 | 1.52 ± 0.79 |
| wipes 0.2 | no | 4 | 0.48 ± 0.10 | 0.88 ± 0.72 | 0.86 |
| wipes 0.2 | yes | 4 | 1.00 ± 0.00 | 2.92 ± 0.00 | 1.19 ± 0.08 |
| wipes 0.2 | no | 64 | 0.96 ± 0.02 | 2.26 ± 0.10 | 2.27 |
| wipes 0.2 | yes | 64 | 1.00 ± 0.00 | 2.94 ± 0.00 | 2.41 ± 0.20 |

Findings (same as the toy E6, now with physical boxes and noisy pose reading)
1. **A large GRU closes the interruption gap.** 64 units without notes: 0.99 success, return 2.97, the same as with notes (2.94). Notes do not beat large internal memory on interruptions alone.
2. **Notes still win under internal-memory loss.** With wipes, 64 units: 2.94 with notes vs 2.26 without (toy: 2.94 vs 2.21).
3. **Notes stand in for capacity.** 4 units: 2.89–2.92 with notes vs −0.19 / 0.88 without.
4. **Small GRUs rely on the notes, large ones keep a backup** (clearing the table: 0.44 / 1.19 for 4 units vs 1.52 / 2.41 for 64), as in the toy.
