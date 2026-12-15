"""R2 Task A (MuJoCo): process each of N objects on a table exactly once.

A row of ``n_slots`` slots on a table; ``n_objects`` of them hold a box. The
robot works at one slot at a time with primitive actions:

- LEFT / RIGHT: move the hand one slot.
- PROCESS: pick the box up and put it back down in its canonical pose.
- PROCESS_NOTE: same pick-and-place, but the box is put down with a different
  pose: rotated by ``note_yaw`` (``note_kind="yaw"``) or pushed back by
  ``note_offset`` (``note_kind="offset"``). This is the physical note: a cheap
  variant of a place the robot does anyway (see the E4 ablation in R1).
- DONE: end the episode.

Reward as in the toy ``VisitOnce``: +1 the first time a box is processed, -1
for every later time, -1 per unprocessed box at the end; each note costs
``mark_cost``. Whether a box was processed is hidden: the observation only has
the box pose as a camera-free pose estimate (yaw and offset, with Gaussian
``obs_noise``), so a note is readable only through the physical scene.

Physics: the pick is kinematic (the box is lifted by setting its free joint),
the place drops the box from ``drop_height`` with a small random pose error
(``place_noise``) and lets it settle under MuJoCo contact dynamics for
``settle_steps`` steps. The hand itself is not simulated (primitive level).
This is a first MuJoCo version; a simulated arm and grasp come later.

Interruptions (``interrupt_prob``) move the hand to a random slot. If
``clear_notes_at`` is set, every box is put back in canonical pose after that
step (someone tidied the table): the erasure probe.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

LEFT, RIGHT, PROCESS, PROCESS_NOTE, DONE = range(5)
N_ACTIONS = 5

BOX_HALF = 0.025
SLOT_SPACING = 0.12


def _model_xml(n_slots: int) -> str:
    width = n_slots * SLOT_SPACING / 2 + 0.1
    boxes = "\n".join(
        f'''    <body name="box{i}" pos="0 0 -1">
      <freejoint name="box{i}"/>
      <geom type="box" size="{BOX_HALF} {BOX_HALF} {BOX_HALF}" mass="0.1" rgba="0.8 0.4 0.3 1"
            friction="1 0.01 0.001"/>
    </body>'''
        for i in range(n_slots)
    )
    return f'''<mujoco model="process_once">
  <option timestep="0.004"/>
  <worldbody>
    <light pos="0 0 1.5"/>
    <geom name="table" type="box" pos="0 0 -0.02" size="{width} 0.25 0.02" rgba="0.7 0.7 0.7 1"/>
{boxes}
  </worldbody>
</mujoco>'''


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _yaw_mod(yaw: float) -> float:
    """A cube looks the same every 90 degrees: fold yaw into [0, pi/4]."""
    a = abs(yaw) % (np.pi / 2)
    return min(a, np.pi / 2 - a)


@dataclass
class ProcessOnce:
    n_slots: int = 6
    n_objects: int = 3
    allow_notes: bool = True
    note_kind: str = "yaw"
    note_yaw: float = np.pi / 4
    note_offset: float = 0.04
    max_steps: int = 40
    mark_cost: float = 0.0
    interrupt_prob: float = 0.0
    clear_notes_at: int | None = None
    place_noise: float = 0.005
    obs_noise: float = 0.005
    drop_height: float = 0.005
    settle_steps: int = 60
    seed: int | None = None
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        if self.note_kind not in ("yaw", "offset"):
            raise ValueError("note_kind must be 'yaw' or 'offset'")
        self.rng = np.random.default_rng(self.seed)
        self.model = mujoco.MjModel.from_xml_string(_model_xml(self.n_slots))
        self.data = mujoco.MjData(self.model)
        self._qadr = [self.model.jnt_qposadr[self.model.joint(f"box{i}").id] for i in range(self.n_slots)]
        self._vadr = [self.model.jnt_dofadr[self.model.joint(f"box{i}").id] for i in range(self.n_slots)]

    @property
    def n_obs(self) -> int:
        """Distinct values of ``obs_index``: slot x (box here) x (note read)."""
        return self.n_slots * 3

    def slot_x(self, i: int) -> float:
        return (i - (self.n_slots - 1) / 2) * SLOT_SPACING

    # --- physics helpers -------------------------------------------------
    def _set_box(self, i: int, x: float, y: float, z: float, yaw: float) -> None:
        a = self._qadr[i]
        self.data.qpos[a : a + 3] = (x, y, z)
        self.data.qpos[a + 3 : a + 7] = _yaw_quat(yaw)
        v = self._vadr[i]
        self.data.qvel[v : v + 6] = 0.0

    def _box_pose(self, i: int) -> tuple[np.ndarray, float]:
        a = self._qadr[i]
        return self.data.qpos[a : a + 3].copy(), _quat_yaw(self.data.qpos[a + 3 : a + 7])

    def _settle(self) -> None:
        for _ in range(self.settle_steps):
            mujoco.mj_step(self.model, self.data)

    def _place(self, i: int, note: bool) -> None:
        dx, dy = self.rng.normal(0, self.place_noise, 2)
        dyaw = self.rng.normal(0, 0.05)
        yaw, y = 0.0, 0.0
        if note and self.note_kind == "yaw":
            yaw = self.note_yaw
        if note and self.note_kind == "offset":
            y = self.note_offset
        self._set_box(i, self.slot_x(i) + dx, y + dy, BOX_HALF + self.drop_height, yaw + dyaw)
        self._settle()

    # --- env API -----------------------------------------------------------
    def reset(self) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.has_box = np.zeros(self.n_slots, dtype=bool)
        self.has_box[self.rng.choice(self.n_slots, self.n_objects, replace=False)] = True
        for i in range(self.n_slots):
            if self.has_box[i]:
                self._set_box(i, self.slot_x(i), 0.0, BOX_HALF, 0.0)
            else:
                self._set_box(i, 10.0 + i, 10.0, BOX_HALF, 0.0)  # parked far away
        self._settle()
        self.processed = np.zeros(self.n_slots, dtype=bool)
        self.pos = 0
        self.t = 0
        self.n_marks = 0
        self.n_recollect = 0
        self.interrupted = False
        return self._obs()

    def note_signal(self, i: int) -> float:
        """Noisy pose estimate of box i used to read a note (radians or metres)."""
        p, yaw = self._box_pose(i)
        if self.note_kind == "yaw":
            return _yaw_mod(yaw + self.rng.normal(0, self.obs_noise * 10))
        return abs(p[1] + self.rng.normal(0, self.obs_noise))

    def note_threshold(self) -> float:
        return self.note_yaw / 2 if self.note_kind == "yaw" else self.note_offset / 2

    def _obs(self) -> np.ndarray:
        p = self.pos
        sig = self.note_signal(p) if self.has_box[p] else 0.0
        self._last_note = bool(self.has_box[p] and sig > self.note_threshold())
        self._last_sig = sig
        return np.array([p / (self.n_slots - 1), float(self.has_box[p]), sig])

    def obs_index(self) -> int:
        """Tabular observation: slot, and 0 = no box, 1 = box, 2 = box with a note."""
        p = self.pos
        return p * 3 + (0 if not self.has_box[p] else 1 + int(self._last_note))

    def _process(self, note: bool) -> float:
        p = self.pos
        if not self.has_box[p]:
            return 0.0
        reward = -1.0 if self.processed[p] else 1.0
        self.n_recollect += int(self.processed[p])
        self.processed[p] = True
        write = note and self.allow_notes
        if write:
            self.n_marks += 1
            reward -= self.mark_cost
        self._place(p, write)
        return reward

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self.t += 1
        reward, done = 0.0, False
        p = self.pos
        if action == LEFT:
            self.pos = max(0, p - 1)
        elif action == RIGHT:
            self.pos = min(self.n_slots - 1, p + 1)
        elif action == PROCESS:
            reward = self._process(note=False)
        elif action == PROCESS_NOTE:
            reward = self._process(note=True)
        elif action == DONE:
            done = True
            reward = -float(np.sum(self.has_box & ~self.processed))
        self.interrupted = False
        if not done and self.interrupt_prob > 0 and self.rng.random() < self.interrupt_prob:
            self.pos = int(self.rng.integers(self.n_slots))
            self.interrupted = True
        if self.clear_notes_at is not None and self.t == self.clear_notes_at:
            for i in np.flatnonzero(self.has_box):
                self._set_box(i, self.slot_x(i), 0.0, BOX_HALF, 0.0)
            self._settle()
        if self.t >= self.max_steps and not done:
            done = True
            reward += -float(np.sum(self.has_box & ~self.processed))
        return self._obs(), reward, done

    def success(self) -> bool:
        return bool(np.all(self.processed[self.has_box]))


def encode_process_once(env: ProcessOnce) -> np.ndarray:
    """GRU input: one-hot slot, box here, and the raw note signal scaled so that
    a clean note reads ~1 (the learner has to find the threshold itself)."""
    x = np.zeros(env.n_slots + 2)
    x[env.pos] = 1.0
    x[env.n_slots] = float(env.has_box[env.pos])
    x[env.n_slots + 1] = env._last_sig / (2 * env.note_threshold())
    return x


def scripted_expert(env: ProcessOnce, use_notes: bool = True):
    """Reads notes, never re-processes a noted box. Returns a policy obs -> action.

    It sweeps left to the first slot, then right, processing every box without
    a note. After an interruption it goes back to the first slot and sweeps again
    (it is told about interruptions; it is a demonstrator, not a baseline).
    """
    state = {"phase": "home"}

    def policy(_obs: np.ndarray) -> int:
        if env.interrupted:
            state["phase"] = "home"
        if state["phase"] == "home":
            if env.pos > 0:
                return LEFT
            state["phase"] = "sweep"
        if env.has_box[env.pos] and not env._last_note and not state.get(("done", env.pos)):
            state[("done", env.pos)] = not use_notes  # without notes it remembers internally
            return PROCESS_NOTE if use_notes else PROCESS
        if env.pos == env.n_slots - 1:
            return DONE
        return RIGHT

    return policy
