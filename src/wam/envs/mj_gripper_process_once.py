"""R2 Task A with a simulated hand: the note costs real motion.

Same task, actions, rewards and observations as ``ProcessOnce``; only how a
box is processed changes. PROCESS and PROCESS_NOTE now run a pick-and-place
with a mocap hand in MuJoCo:

1. the hand starts above the slot and moves down to the box at ``speed``;
2. a weld constraint between hand and box is switched on (a stand-in for a
   closed gripper: no finger contacts yet);
3. the hand lifts the box to ``lift_height``;
4. a note adds one motion while the box is in the air: turn the wrist by
   ``note_yaw`` at ``yaw_speed`` (``note_kind="yaw"``), or move back by
   ``note_offset`` (``note_kind="offset"``);
5. the hand lowers the box to ``drop_height`` above the table, the weld is
   released and the box settles under contact dynamics.

Every motion segment is simulated (the box follows the hand through the
constraint), so pose errors come from the physics plus a small target error
``place_noise``. Motion is charged, not set by hand: every process costs
``time_cost`` per second of executed hand motion beyond a plain pick-and-place
of a canonical box (``plain_time``). A yaw note therefore costs its wrist turn
(about 0.02 with the defaults), an offset note its push-back (about 0.007), and
re-processing a noted box plain costs the turn back. ``mark_cost`` is unused.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .mj_process_once import BOX_HALF, SLOT_SPACING, ProcessOnce, _quat_yaw, _yaw_quat


def _gripper_xml(n_slots: int) -> str:
    width = n_slots * SLOT_SPACING / 2 + 0.1
    boxes = "\n".join(
        f'''    <body name="box{i}" pos="0 0 -1">
      <freejoint name="box{i}"/>
      <geom type="box" size="{BOX_HALF} {BOX_HALF} {BOX_HALF}" mass="0.1" rgba="0.8 0.4 0.3 1"
            friction="1 0.01 0.001"/>
    </body>'''
        for i in range(n_slots)
    )
    welds = "\n".join(
        f'    <weld name="grasp{i}" body1="hand" body2="box{i}" active="false" solref="0.01 1"/>'
        for i in range(n_slots)
    )
    return f'''<mujoco model="process_once_gripper">
  <option timestep="0.004"/>
  <worldbody>
    <light pos="0 0 1.5"/>
    <geom name="table" type="box" pos="0 0 -0.02" size="{width} 0.25 0.02" rgba="0.7 0.7 0.7 1"/>
    <body name="hand" mocap="true" pos="0 0 0.15">
      <geom type="box" size="0.01 0.04 0.01" pos="0 0 {BOX_HALF + 0.01}" contype="0"
            conaffinity="0" rgba="0.2 0.2 0.8 0.6"/>
    </body>
{boxes}
  </worldbody>
  <equality>
{welds}
  </equality>
</mujoco>'''


@dataclass
class GripperProcessOnce(ProcessOnce):
    speed: float = 0.3  # m/s, hand translation
    yaw_speed: float = 2.0  # rad/s, wrist turn
    lift_height: float = 0.08
    approach_height: float = 0.15
    time_cost: float = 0.05  # reward per second of extra motion for a note
    place_noise: float = 0.003

    def __post_init__(self) -> None:
        super().__post_init__()
        self.model = mujoco.MjModel.from_xml_string(_gripper_xml(self.n_slots))
        self.data = mujoco.MjData(self.model)
        self._qadr = [self.model.jnt_qposadr[self.model.joint(f"box{i}").id] for i in range(self.n_slots)]
        self._vadr = [self.model.jnt_dofadr[self.model.joint(f"box{i}").id] for i in range(self.n_slots)]
        self._mocap = self.model.body("hand").mocapid[0]
        self._eq = [self.model.equality(f"grasp{i}").id for i in range(self.n_slots)]
        self.motion_time = 0.0
        self.plain_time = self._segment_time(note=False)
        self.nominal_note_cost = self.time_cost * (self._segment_time(note=True) - self.plain_time)

    def _process(self, note: bool) -> float:
        p = self.pos
        if not self.has_box[p]:
            return 0.0
        reward = -1.0 if self.processed[p] else 1.0
        self.n_recollect += int(self.processed[p])
        self.processed[p] = True
        write = note and self.allow_notes
        self.n_marks += int(write)
        self._place(p, write)
        return reward - self.time_cost * max(0.0, self.motion_time - self.plain_time)

    # --- motion ------------------------------------------------------------
    def _segment_time(self, note: bool) -> float:
        """Duration of the scripted pick-and-place (same steps as ``_pick_place``)."""
        dt = self.model.opt.timestep
        down = self.approach_height - BOX_HALF
        lift = self.lift_height - BOX_HALF
        lower = self.lift_height - (BOX_HALF + self.drop_height)
        n = sum(self._n_steps(d / self.speed) for d in (down, lift, lower))
        if note:
            n += self._n_steps(self.note_yaw / self.yaw_speed if self.note_kind == "yaw"
                               else self.note_offset / self.speed)
        return n * dt

    def _n_steps(self, seconds: float) -> int:
        return max(1, int(np.ceil(seconds / self.model.opt.timestep)))

    def _move(self, pos: np.ndarray, yaw: float) -> None:
        """Move the hand in a straight line (position and yaw) to the target."""
        p0 = self.data.mocap_pos[self._mocap].copy()
        y0 = _quat_yaw(self.data.mocap_quat[self._mocap])
        dist = np.linalg.norm(pos - p0)
        n = max(self._n_steps(dist / self.speed), self._n_steps(abs(yaw - y0) / self.yaw_speed))
        for k in range(1, n + 1):
            a = k / n
            self.data.mocap_pos[self._mocap] = p0 + a * (pos - p0)
            self.data.mocap_quat[self._mocap] = _yaw_quat(y0 + a * (yaw - y0))
            mujoco.mj_step(self.model, self.data)
        self.motion_time += n * self.model.opt.timestep

    def _grasp(self, i: int) -> None:
        """Switch on the weld, holding the box where it is relative to the hand."""
        e = self._eq[i]
        hand, box = self.model.body("hand").id, self.model.body(f"box{i}").id
        hp, hq = self.data.xpos[hand], self.data.xquat[hand]
        bp, bq = self.data.xpos[box], self.data.xquat[box]
        hq_inv = np.zeros(4)
        mujoco.mju_negQuat(hq_inv, hq)
        rel_p = np.zeros(3)
        mujoco.mju_rotVecQuat(rel_p, bp - hp, hq_inv)
        rel_q = np.zeros(4)
        mujoco.mju_mulQuat(rel_q, hq_inv, bq)
        self.model.eq_data[e, 0:3] = 0.0
        self.model.eq_data[e, 3:6] = rel_p
        self.model.eq_data[e, 6:10] = rel_q
        self.model.eq_data[e, 10] = 1.0
        self.data.eq_active[e] = 1

    def _release(self, i: int) -> None:
        self.data.eq_active[self._eq[i]] = 0

    def _place(self, i: int, note: bool) -> None:
        """Pick box i up and put it down, with the note motion if ``note``."""
        bp, byaw = self._box_pose(i)
        x0, y0 = bp[0], bp[1]
        self.data.mocap_pos[self._mocap] = (x0, y0, self.approach_height)
        self.data.mocap_quat[self._mocap] = _yaw_quat(byaw)
        mujoco.mj_forward(self.model, self.data)
        self.motion_time = 0.0
        self._move(np.array([x0, y0, bp[2]]), byaw)
        self._grasp(i)
        self._move(np.array([x0, y0, self.lift_height]), byaw)
        # the hand carries the box back over the slot centre (target with a small error)
        dx, dy = self.rng.normal(0, self.place_noise, 2)
        tx, ty, tyaw = self.slot_x(i) + dx, dy, self.rng.normal(0, 0.03)
        if note and self.note_kind == "yaw":
            tyaw += self.note_yaw
        if note and self.note_kind == "offset":
            ty += self.note_offset
        self._move(np.array([tx, ty, self.lift_height]), tyaw)
        self._move(np.array([tx, ty, BOX_HALF + self.drop_height]), tyaw)
        self._release(i)
        self.data.mocap_pos[self._mocap, 2] = self.approach_height
        self._settle()
