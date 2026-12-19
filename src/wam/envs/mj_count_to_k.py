"""R2 Task C (MuJoCo): do an action exactly K times.

The robot has to repeat one action (``PRESS``: add a scoop, press a button,
tighten a turn) exactly ``k_target`` times and then say ``DONE``. Nothing in the
scene shows how many repetitions are done, so a policy without a note has to
count in its own memory: ``ceil(log2(K + 1))`` bits (counts 0..K).

Physical note: ``k_target`` tokens (2 cm cubes) lie in a row on the table, the
"to do" line. ``PRESS_NOTE`` does the repetition and, in the same motion, slides
the next token back to the "done" line, ``note_offset`` further away (a tally:
one token per repetition). Each moved token costs ``mark_cost``. The tokens are
placed with a small pose error and settle under MuJoCo contact dynamics; the
robot reads them through a noisy pose estimate (``obs_noise``), so the count it
sees is the number of tokens whose estimated offset is past half the note size.
If no token is left in the "to do" line, ``PRESS_NOTE`` is a plain ``PRESS``.

Reward: at ``DONE``, +1 if exactly ``k_target`` repetitions were done, else -1.
Running out of time (``max_steps``, default 2K + 4) also gives -1, so letting
the clock run out never pays (no free time-out, unlike ``VisitOnce``). Notes
cost ``mark_cost`` each.

Probes: ``clear_notes_at`` puts every token back on the "to do" line after that
step (someone tidied the table). Internal-memory loss (memory wipes) is a
property of the agent (``FSCAgent(wipe_prob=...)``), not of the env.

As in Task A the robot is not simulated (primitive level): contact physics only
decides where a moved token comes to rest and how readable it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

PRESS, PRESS_NOTE, DONE = range(3)
N_ACTIONS = 3

TOKEN_HALF = 0.01
TOKEN_SPACING = 0.04


def _model_xml(n_tokens: int) -> str:
    width = n_tokens * TOKEN_SPACING / 2 + 0.1
    tokens = "\n".join(
        f'''    <body name="token{i}" pos="0 0 -1">
      <freejoint name="token{i}"/>
      <geom type="box" size="{TOKEN_HALF} {TOKEN_HALF} {TOKEN_HALF}" mass="0.01" rgba="0.2 0.5 0.8 1"
            friction="1 0.01 0.001"/>
    </body>'''
        for i in range(n_tokens)
    )
    return f'''<mujoco model="count_to_k">
  <option timestep="0.004"/>
  <worldbody>
    <light pos="0 0 1.5"/>
    <geom name="table" type="box" pos="0 0.03 -0.02" size="{width} 0.15 0.02" rgba="0.7 0.7 0.7 1"/>
{tokens}
  </worldbody>
</mujoco>'''


@dataclass
class CountToK:
    k_target: int = 3
    allow_notes: bool = True
    note_offset: float = 0.05
    max_steps: int | None = None
    mark_cost: float = 0.0
    clear_notes_at: int | None = None
    place_noise: float = 0.003
    obs_noise: float = 0.005
    drop_height: float = 0.003
    settle_steps: int = 40
    seed: int | None = None
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        if self.k_target < 1:
            raise ValueError("k_target must be at least 1")
        if self.max_steps is None:
            self.max_steps = 2 * self.k_target + 4
        self.rng = np.random.default_rng(self.seed)
        self.model = mujoco.MjModel.from_xml_string(_model_xml(self.k_target))
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(f"token{i}").id for i in range(self.k_target)]
        self._qadr = [self.model.jnt_qposadr[j] for j in joints]
        self._vadr = [self.model.jnt_dofadr[j] for j in joints]

    @property
    def n_obs(self) -> int:
        """Distinct values of ``obs_index``: the token count read, 0..K."""
        return self.k_target + 1

    def token_x(self, i: int) -> float:
        return (i - (self.k_target - 1) / 2) * TOKEN_SPACING

    # --- physics helpers -------------------------------------------------
    def _set_token(self, i: int, x: float, y: float, z: float) -> None:
        a = self._qadr[i]
        self.data.qpos[a : a + 3] = (x, y, z)
        self.data.qpos[a + 3 : a + 7] = (1.0, 0.0, 0.0, 0.0)
        v = self._vadr[i]
        self.data.qvel[v : v + 6] = 0.0

    def token_pos(self, i: int) -> np.ndarray:
        a = self._qadr[i]
        return self.data.qpos[a : a + 3].copy()

    def _settle(self) -> None:
        for _ in range(self.settle_steps):
            mujoco.mj_step(self.model, self.data)

    def _reset_tokens(self) -> None:
        for i in range(self.k_target):
            self._set_token(i, self.token_x(i), 0.0, TOKEN_HALF)
        self._settle()

    def _slide_next_token(self) -> bool:
        """Move the first token still on the "to do" line to the "done" line."""
        todo = [i for i in range(self.k_target) if self.token_pos(i)[1] < self.note_offset / 2]
        if not todo:
            return False
        i = todo[0]
        dx, dy = self.rng.normal(0, self.place_noise, 2)
        self._set_token(i, self.token_x(i) + dx, self.note_offset + dy, TOKEN_HALF + self.drop_height)
        self._settle()
        return True

    # --- env API -----------------------------------------------------------
    def reset(self) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self._reset_tokens()
        self.count = 0
        self.t = 0
        self.n_marks = 0
        self.n_recollect = 0  # repetitions past K (for the shared report fields)
        self.ended_ok = False
        return self._obs()

    def read_count(self) -> int:
        """Tokens seen on the "done" line through the noisy pose estimate."""
        y = np.array([self.token_pos(i)[1] for i in range(self.k_target)])
        y_hat = y + self.rng.normal(0, self.obs_noise, self.k_target)
        return int(np.sum(y_hat > self.note_offset / 2))

    def _obs(self) -> np.ndarray:
        self._last_count = self.read_count()
        return np.array([self._last_count / self.k_target])

    def obs_index(self) -> int:
        return self._last_count

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        self.t += 1
        reward, done = 0.0, False
        if action in (PRESS, PRESS_NOTE):
            self.count += 1
            self.n_recollect += int(self.count > self.k_target)
            if action == PRESS_NOTE and self.allow_notes and self._slide_next_token():
                self.n_marks += 1
                reward -= self.mark_cost
        elif action == DONE:
            done = True
            self.ended_ok = self.count == self.k_target
            reward += 1.0 if self.ended_ok else -1.0
        if self.clear_notes_at is not None and self.t == self.clear_notes_at:
            self._reset_tokens()
        if self.t >= self.max_steps and not done:
            done = True
            reward -= 1.0
        return self._obs(), reward, done

    def success(self) -> bool:
        """Ended with DONE after exactly K repetitions."""
        return self.ended_ok


def scripted_expert(env: CountToK):
    """Reads the tally: PRESS_NOTE while fewer than K tokens are on the "done"
    line, then DONE. Needs no internal memory."""

    def policy(_obs: np.ndarray) -> int:
        return PRESS_NOTE if env.obs_index() < env.k_target else DONE

    return policy
