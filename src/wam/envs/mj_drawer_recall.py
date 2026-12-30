"""R2 Task B (MuJoCo): remember which drawer opens, across a delay.

A cabinet has ``n_drawers`` drawers side by side; exactly one opens, the others
are locked (which one is drawn at random each episode). The robot checks the
drawers one by one: at drawer t the env tries to pull it out, so the robot sees
whether *this* drawer opens, and then has to close it before moving on. Then it
leaves for ``delay`` steps (other work), comes back and has to open the drawer
that opens (``OPEN_i``). Whether a drawer is locked cannot be seen from outside:
the only moment the robot learns it is when it tries that drawer.

A policy without a note has to keep the index of the open-able drawer in its
own memory from the moment it finds it until the end of the delay:
``ceil(log2(N))`` bits ("not found yet" doubles as "it is the last one").

Physical note: ``CLOSE_AJAR`` closes the drawer but leaves it ``note_gap``
out (people leave a drawer open a crack). It costs ``mark_cost``. The drawer
is a body on a slide joint with dry friction (``frictionloss``); it is let go
with a small random speed and comes to rest where friction stops it, against
the cabinet stop at 0 if it gets there. The robot reads every drawer through a
noisy estimate of how far it sticks out (``obs_noise``); a drawer counts as
ajar if the estimate is past half the note gap. Locked drawers cannot move.

Actions: ``CLOSE``, ``CLOSE_AJAR``, ``OPEN_0 .. OPEN_{N-1}``.
- At drawer t: ``CLOSE_AJAR`` leaves it ajar if it is the one that opened (a
  locked drawer never opened, so nothing happens and nothing is charged); any
  other action closes it fully. Then the robot moves to drawer t + 1.
- During the delay every action is a wait. ``vibration`` (default 0) kicks
  every drawer with a random speed at each delay step (a busy workshop); dry
  friction stops it, so a note can creep shut, and a closed drawer that opens
  can creep out. That second effect leaks the answer: a policy with no memory
  and no note beats chance (``vibrate_shut=True``, the default, kept so older
  results reproduce). With ``vibrate_shut=False`` a fully shut drawer sits on
  its catch and is not kicked (gap below ``catch_gap``), so only a note moves
  and a note that creeps shut stays shut.
- At the end: ``OPEN_i`` ends the episode, +1 if drawer i is the one that
  opens, else -1. ``CLOSE`` / ``CLOSE_AJAR`` there waste a step; running out of
  time (``N + delay + 2`` steps) gives -1, so the time-out never pays.

Observation index: (stage, is the drawer in front open now, which drawers read
as ajar). Stages are the N drawers, the delay (one stage: no clock) and the
final choice.

``watch_delay=False``: the robot is away during the delay and sees nothing
(the ajar bits read 0 at the delay stage); it reads the drawers again only at
the choice. With the default (``True``) a policy can copy a visible note back
into memory during the wait; away, it cannot.

``allow_remark=True`` (needs ``watch_delay``): during the delay ``OPEN_i``
nudges drawer i back out to the note gap (re-mark, released as a fresh note,
charged ``remark_cost`` per nudge, ``mark_cost`` when that is None, counted
in ``n_marks``). A drawer on its
catch (gap below ``catch_gap``) has to be pulled to come out, and pulling is
trying a drawer, which the robot cannot do during the wait, so a nudge only
moves a drawer that still sticks out. Locked drawers never leave the catch, so
a nudge tells nothing about which drawer opens: it can only top up a note
before it creeps shut. With the default (``False``) every delay action is a
wait, as before.

Probe: ``clear_notes_at`` pushes every drawer fully shut after that step
(someone tidied up). Internal-memory wipes are a property of the agent.

As in Tasks A and C the arm is not simulated (primitive level): MuJoCo only
decides where a released drawer comes to rest and how readable its gap is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

CLOSE, CLOSE_AJAR = 0, 1
OPEN0 = 2

DRAWER_TRAVEL = 0.2
OPEN_GAP = 0.15
LOCK_TRAVEL = 1e-5
DRAWER_WIDTH = 0.12


def n_actions(n_drawers: int) -> int:
    return OPEN0 + n_drawers


def _model_xml(n: int, frictionloss: float, damping: float) -> str:
    half = DRAWER_WIDTH / 2 - 0.005
    drawers = "\n".join(
        f'''    <body name="drawer{i}" pos="{(i - (n - 1) / 2) * DRAWER_WIDTH} 0 0.1">
      <joint name="drawer{i}" type="slide" axis="0 -1 0" range="0 {DRAWER_TRAVEL}" limited="true"
             frictionloss="{frictionloss}" damping="{damping}"/>
      <geom type="box" size="{half} 0.15 0.04" mass="0.5" rgba="0.6 0.45 0.3 1" contype="0" conaffinity="0"/>
    </body>'''
        for i in range(n)
    )
    return f'''<mujoco model="drawer_recall">
  <option timestep="0.004" gravity="0 0 -9.81"/>
  <worldbody>
    <light pos="0 0 1.5"/>
{drawers}
  </worldbody>
</mujoco>'''


@dataclass
class DrawerRecall:
    n_drawers: int = 3
    delay: int = 4
    allow_notes: bool = True
    note_gap: float = 0.03
    mark_cost: float = 0.0
    clear_notes_at: int | None = None
    release_speed: float = 0.15
    obs_noise: float = 0.004
    vibration: float = 0.0
    vibrate_shut: bool = True
    catch_gap: float = 0.002
    watch_delay: bool = True
    allow_remark: bool = False
    remark_cost: float | None = None
    frictionloss: float = 2.0
    damping: float = 1.0
    settle_steps: int = 50
    seed: int | None = None
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        if self.n_drawers < 2:
            raise ValueError("n_drawers must be at least 2")
        if self.delay < 0:
            raise ValueError("delay must be >= 0")
        if self.allow_remark and not self.watch_delay:
            raise ValueError("allow_remark needs watch_delay: an away robot cannot nudge a drawer")
        self.max_steps = self.n_drawers + self.delay + 2
        self.rng = np.random.default_rng(self.seed)
        self.model = mujoco.MjModel.from_xml_string(_model_xml(self.n_drawers, self.frictionloss, self.damping))
        self.data = mujoco.MjData(self.model)
        self._jid = [self.model.joint(f"drawer{i}").id for i in range(self.n_drawers)]
        self._qadr = [self.model.jnt_qposadr[j] for j in self._jid]
        self._vadr = [self.model.jnt_dofadr[j] for j in self._jid]

    # --- sizes -------------------------------------------------------------
    @property
    def n_actions(self) -> int:
        return n_actions(self.n_drawers)

    @property
    def n_stages(self) -> int:
        return self.n_drawers + 2  # drawers, delay, choice

    @property
    def n_obs(self) -> int:
        return self.n_stages * 2 * 2**self.n_drawers

    @property
    def stage(self) -> int:
        if self.t < self.n_drawers:
            return self.t
        if self.t < self.n_drawers + self.delay:
            return self.n_drawers  # delay
        return self.n_drawers + 1  # choice

    # --- physics helpers -----------------------------------------------------
    def gap(self, i: int) -> float:
        return float(self.data.qpos[self._qadr[i]])

    def _release(self, i: int, x: float, speed: float = 0.0) -> None:
        self.data.qpos[self._qadr[i]] = x
        self.data.qvel[self._vadr[i]] = speed
        self._settle()

    def _settle(self) -> None:
        for _ in range(self.settle_steps):
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0

    def _lock_all_but(self, target: int) -> None:
        for i, j in enumerate(self._jid):
            self.model.jnt_range[j] = (0.0, DRAWER_TRAVEL if i == target else LOCK_TRAVEL)

    def _try(self, i: int) -> None:
        """The robot pulls drawer i: it opens only if it is the unlocked one."""
        if i == self.target:
            self._release(i, OPEN_GAP)

    # --- env API -------------------------------------------------------------
    def reset(self) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.target = int(self.rng.integers(self.n_drawers))
        self._lock_all_but(self.target)
        self.t = 0
        self.n_marks = 0
        self.n_recollect = 0  # shared report field, unused here
        self.ended_ok = False
        self._try(0)
        return self._obs()

    def read_ajar(self) -> int:
        """Bit i set if drawer i is read as sticking out past half the note gap."""
        g = np.array([self.gap(i) for i in range(self.n_drawers)])
        g_hat = g + self.rng.normal(0, self.obs_noise, self.n_drawers)
        bits = g_hat > self.note_gap / 2
        return int(np.sum(bits * (1 << np.arange(self.n_drawers))))

    def front_open(self) -> bool:
        return self.t < self.n_drawers and self.t == self.target and self.gap(self.t) > OPEN_GAP / 2

    def _obs(self) -> np.ndarray:
        self._pattern = self.read_ajar()
        if not self.watch_delay and self.stage == self.n_drawers:
            self._pattern = 0  # away: nothing seen during the delay
        self._front = int(self.front_open())
        return np.array([self.stage, self._front, self._pattern], dtype=float)

    def obs_index(self) -> int:
        return (self.stage * 2 + self._front) * 2**self.n_drawers + self._pattern

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        stage = self.stage
        reward, done = 0.0, False
        if stage < self.n_drawers:
            i = stage
            if i == self.target:
                if action == CLOSE_AJAR and self.allow_notes:
                    speed = self.rng.normal(0, self.release_speed)
                    self._release(i, self.note_gap, speed)
                    self.n_marks += 1
                    reward -= self.mark_cost
                else:
                    self._release(i, 0.0)
        elif stage == self.n_drawers:
            if self.allow_remark and action >= OPEN0:
                i = action - OPEN0
                if self.gap(i) >= self.catch_gap:
                    self._release(i, self.note_gap, self.rng.normal(0, self.release_speed))
                self.n_marks += 1
                reward -= self.mark_cost if self.remark_cost is None else self.remark_cost
            if self.vibration > 0:
                kick = self.rng.normal(0, self.vibration, self.n_drawers)
                if not self.vibrate_shut:
                    kick[[self.gap(i) < self.catch_gap for i in range(self.n_drawers)]] = 0.0
                self.data.qvel[self._vadr] = kick
                self._settle()
        else:
            if action >= OPEN0:
                done = True
                self.ended_ok = action - OPEN0 == self.target
                reward += 1.0 if self.ended_ok else -1.0
        self.t += 1
        if not done and self.t < self.n_drawers:
            self._try(self.t)
        if self.clear_notes_at is not None and self.t == self.clear_notes_at:
            for i in range(self.n_drawers):
                self._release(i, 0.0)
        if self.t >= self.max_steps and not done:
            done = True
            reward -= 1.0
        return self._obs(), reward, done

    def success(self) -> bool:
        return self.ended_ok


def encode_drawer_recall(env: DrawerRecall) -> np.ndarray:
    """GRU input: one-hot stage (N drawers, delay, choice), whether the drawer in
    front is open now, and the ajar bit of every drawer (the same noisy reading
    the tabular agents see). Size ``n_drawers + 3 + n_drawers``."""
    n = env.n_drawers
    x = np.zeros(2 * n + 3)
    x[env.stage] = 1.0
    x[n + 2] = float(env._front)
    x[n + 3:] = (env._pattern >> np.arange(n)) & 1
    return x


def encode_size(n_drawers: int) -> int:
    return 2 * n_drawers + 3


def scripted_expert(env: DrawerRecall):
    """Leaves the drawer that opens ajar, then opens the drawer read as ajar.
    Needs no internal memory."""

    def policy(_obs: np.ndarray) -> int:
        if env.stage < env.n_drawers:
            return CLOSE_AJAR if env._front else CLOSE
        if env.stage == env.n_drawers:
            return CLOSE
        return OPEN0 + pick_from_pattern(env._pattern, env.n_drawers)

    return policy


def pick_from_pattern(pattern: int, n: int) -> int:
    """Lowest drawer read as ajar; the last drawer if none is."""
    for i in range(n):
        if pattern >> i & 1:
            return i
    return n - 1
