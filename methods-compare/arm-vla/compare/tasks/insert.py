"""Task A, shape insertion by touch: pick up a plug (round handle, square peg underneath), and push the peg into a square hole.

The hole is only 1.5 mm wider than the peg on every side, turned by a random angle, and its reported position is wrong by up to
3 mm and 1.5 degrees. The position report gets the plug to the hole; the last millimetres have to be found by contact.
Same arm, hand, 12 actions and 25 Hz as the bottle task; the hand opens and closes between the poses of tip_grasp.npz.

Observation (59): the 51 numbers of task.py with the plug instead of the bottle and the REPORTED hole instead of the coaster,
plus sine and cosine of the reported turn between peg and hole (4-fold symmetric, so times 4), depth of the peg below the
block top, a contact clock (seconds since the peg first rested on the block) with a 0.7 Hz rhythm started by it, and the offset of
the peg's lower face from the reported hole on a fine scale (6 mm), because the last millimetres decide.
All poses come from the simulator through PoseSource; a camera estimate can be plugged in there.

Concepts used: peg-in-hole insertion under position uncertainty; mocap bodies as movable fixtures.
"""
from __future__ import annotations


import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import station as S                                                          # noqa: E402
from skills_tip import Grasp, TipTask                                        # noqa: E402
from station import palm_frame                                               # noqa: E402
from task import DT, SUB, Q_STEP, C_STEP, C_MAX                              # noqa: E402

PEG, PEG_L = 0.018, 0.035                    # half width and length of the square peg
GAP, BLOCK_H, BLOCK_W = 0.0015, 0.024, 0.052  # hole wider by GAP per side; block height; half width of the block
TURN = np.radians(10.0)                      # plug and hole are each turned by up to this much
ERR_XY, ERR_YAW = 0.003, np.radians(1.5)     # largest error of the reported hole pose
T_MAX = 16.0
N_OBS = 59
BEAT = 0.7                                   # Hz, rhythm input that starts when the peg first rests on the block


def build_spec():
    s = S.build_spec()
    o = s.option                          # solver that lets held things creep 5 mm instead of 30 mm per carry (bottle task: pyramidal, 1, 8, 12)
    o.cone, o.impratio, o.iterations, o.ls_iterations = mujoco.mjtCone.mjCONE_ELLIPTIC, 10, 50, 50

    for n in ("coaster", "bottle_cap"):
        s.delete(s.geom(n))
    b = s.body("bottle")
    for n in ("bottle_col", "bottle_side"):
        s.delete(s.geom(n))
    zp = -S.BOTTLE_H / 2 + PEG_L / 2
    G = mujoco.mjtGeom
    b.add_geom(name="peg", type=G.mjGEOM_BOX, size=[PEG, PEG, PEG_L / 2], pos=[0, 0, zp], mass=0.07, contype=4, conaffinity=0, condim=4,
               friction=[0.3, 0.01, 1e-3], rgba=[0.85, 0.55, 0.2, 1])
    top, low = S.BOTTLE_H / 2, -S.BOTTLE_H / 2 + PEG_L
    b.add_geom(name="handle", type=G.mjGEOM_CYLINDER, size=[S.BOTTLE_R, (top - low) / 2, 0], pos=[0, 0, (top + low) / 2], mass=0.18,
               contype=0, conaffinity=0, rgba=[0.2, 0.45, 0.7, 1])
    b.add_geom(name="bottle_side", type=G.mjGEOM_CAPSULE, size=[S.BOTTLE_R, 0, 0], fromto=[0, 0, low + .005, 0, 0, top - .010], density=0, mass=0,
               contype=0, conaffinity=2, condim=4, friction=[1.0, 0.01, 1e-3], rgba=[0, 0, 0, 0], group=3)
    k = s.worldbody.add_body(name="block", mocap=True, pos=[*S.COASTER_XY, S.TABLE_Z])
    a = PEG + GAP
    w = (BLOCK_W - a) / 2
    for i, (p, h) in enumerate((((a + w, 0), (w, BLOCK_W)), ((-a - w, 0), (w, BLOCK_W)), ((0, a + w), (a, w)), ((0, -a - w), (a, w)))):
        k.add_geom(name=f"wall{i}", type=G.mjGEOM_BOX, size=[*h, BLOCK_H / 2], pos=[*p, BLOCK_H / 2], contype=0, conaffinity=6, condim=4,
                   friction=[0.3, 0.01, 1e-3], rgba=[0.35, 0.38, 0.42, 1])
    return s


def wrap4(x):
    """angle modulo a quarter turn, in (-45, 45] degrees"""
    return (x + np.pi / 4) % (np.pi / 2) - np.pi / 4


class PoseSource:
    """Where object poses come from. This one reads the simulator and adds the fixed error of the episode to the hole
    (and the aim offset a planner may set to search beside the reported place).
    A camera version only needs the same two methods."""

    def __init__(self, task):
        self.t = task

    def plug(self):
        return self.t.bottle()

    def hole(self):
        t = self.t
        return t.hole_xy + t.err[:2] + t.aim, t.hole_yaw + t.err[2]


class InsertTask(TipTask):
    n_act, n_obs = 12, N_OBS
    T_MAX = T_MAX

    def __init__(self, jitter=0.04, model=None, grasp=None):
        super().__init__(jitter, model or build_spec().compile(), grasp)
        self.poses, self.aim = PoseSource(self), np.zeros(2)
        self.walls = [self.m.geom(f"wall{i}").id for i in range(4)]
        self.peg = self.m.geom("peg").id

    def reset(self, seed=None):
        rng, self.aim = np.random.default_rng(seed), np.zeros(2)
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        from task import finger_targets
        d.qpos[:7] = S.HOME_READY
        self.c = np.zeros(5)
        d.qpos[7:27] = np.clip(finger_targets(self.c), self.flo, self.fhi)
        xy = S.BOTTLE_XY + rng.uniform(-1, 1, 2) * self.jitter
        yaw = rng.uniform(-TURN, TURN)
        d.qpos[self.jb:self.jb + 7] = [*xy, self.rest_z + 0.0005, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.hole_xy = S.COASTER_XY + rng.uniform(-1, 1, 2) * self.jitter * 0.75
        self.hole_yaw = rng.uniform(-TURN, TURN)
        r, a = ERR_XY * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        self.err = np.array([r * np.cos(a), r * np.sin(a), rng.uniform(-ERR_YAW, ERR_YAW)])
        self.q_t = d.qpos[:7].copy()
        self.k, self.lifted, self.ok, self.clock, self.stats = 0, False, 0, 0, dict(max_h=0.0, fmax=0.0, push=0.0)
        self.place_block(); self._ctrl()
        mujoco.mj_forward(m, d)
        return self.obs()

    def place_block(self):
        self.d.mocap_pos[0] = [*self.hole_xy, S.TABLE_Z]
        self.d.mocap_quat[0] = [np.cos(self.hole_yaw / 2), 0, 0, np.sin(self.hole_yaw / 2)]

    @property
    def goal(self):
        return self.poses.hole()[0]

    def turn(self):
        """reported angle the peg still has to turn"""
        _, R = self.poses.plug()
        return wrap4(self.poses.hole()[1] - np.arctan2(R[1, 0], R[0, 0]))

    def height(self):
        return self.bottle()[0][2] - self.rest_z

    def tip(self):
        """centre of the peg's lower face, height measured from the bench"""
        b, R = self.poses.plug()
        return b - R[:, 2] * S.BOTTLE_H / 2 - [0, 0, S.TABLE_Z]

    def block_force(self):
        """total normal force between peg and block (measured for the report, not observed)"""
        d, f, s = self.d, np.zeros(6), 0.0
        for k in range(d.ncon):
            g = d.contact[k].geom
            if self.peg in g and (g[0] in self.walls or g[1] in self.walls):
                mujoco.mj_contactForce(self.m, d, k, f); s += f[0]
        return s

    def step(self, a):
        a = np.clip(a, -1, 1)
        d = self.d
        self.q_t = np.clip(self.q_t + Q_STEP * a[:7], self.lo, self.hi)
        self.q_t = np.clip(self.q_t, d.qpos[:7] - 0.25, d.qpos[:7] + 0.25)
        self.c = np.clip(self.c + C_STEP * a[7:12], 0, C_MAX)
        self._ctrl()
        mujoco.mj_step(self.m, d, SUB)
        self.k += 1
        self.stats["push"] = max(self.stats["push"], self.block_force())
        done, info = self.outcome()
        return self.obs(), done, info

    def on_block(self):
        """the peg rests on the block instead of being in the hole"""
        e = self.tip()
        return self.lifted and abs(e[2] - BLOCK_H) < 0.002 and np.linalg.norm(e[:2] - self.goal) < 0.03

    def beat(self):
        w = 2 * np.pi * BEAT * self.clock * DT
        return (np.sin(w), np.cos(w)) if self.clock else (0.0, 0.0)

    def obs(self):
        d = self.d
        p, R = palm_frame(self.m, d, "right")
        b, Rb = self.poses.plug()
        g = np.array([*self.goal, self.rest_z])
        w, e = 4 * self.turn(), self.tip()
        return np.concatenate([d.qpos[:7], self.q_t - d.qpos[:7], self.c, np.tanh(self.touch() / 5.0), p - [0.35, -0.2, 0.5], R[:, 1], R[:, 2],
                               (R.T @ (b - p)) * 5, (R.T @ (g - p)) * 3, (g - b) * 5, Rb[:, 2], d.qvel[self.vb:self.vb + 3],
                               [float(self.lifted), self.k * DT / T_MAX - 0.5, np.sin(w), np.cos(w), np.clip((BLOCK_H - e[2]) * 40, -1, 1),
                                min(self.clock * DT / 4, 1.5), *self.beat(), *np.tanh((e[:2] - g[:2]) / 0.006)]]).astype(np.float32)

    def outcome(self):
        b, Rb = self.bottle()
        h, up = b[2] - self.rest_z, Rb[2, 2]
        t = self.touch()
        self.lifted = self.lifted or (h > 0.04 and up > 0.8)
        self.clock = self.clock + 1 if self.clock or self.on_block() else 0
        if h > BLOCK_H + 0.015:
            self.clock = 0
        st = self.stats
        st["max_h"] = max(st["max_h"], float(h)); st["fmax"] = max(st["fmax"], float(t.max()))
        inside = np.abs(b[:2] - self.hole_xy).max() < 0.004
        seated = self.lifted and inside and h < 0.004 and up > 0.99
        self.ok = self.ok + 1 if seated and t.max() < 0.05 else 0
        fell = b[2] < S.TABLE_Z - 0.02 or up < 0.5
        success = self.ok >= 10
        done = success or fell or self.k * DT >= T_MAX
        return done, dict(success=bool(success), fell=bool(fell), seated=bool(seated), goal_err=float(np.linalg.norm(b[:2] - self.hole_xy)), h=float(h), up=float(up),
                          t=self.k * DT, **st)


class Events:
    """Test events, the same for any method; call once before every task.step. `applied` is the share that really happened.
    block: the block slides 4 cm in 0.4 s once the plug is 3 cm up, and the report follows it.
    blind: at the same moment the block is knocked 3 mm and the report does NOT follow (on top of the usual error).
    pull:  the plug is pulled down with 8 N for 0.32 s once it is 3 cm up."""
    KINDS = ("none", "block", "blind", "pull")

    def __init__(self, t, kind="none", seed=0):
        a = np.random.default_rng(10_000 + seed).uniform(0, 2 * np.pi)
        self.t, self.kind, self.n, self.u, self.applied = t, kind, 0, np.array([np.cos(a), np.sin(a)]), 0.0

    def __call__(self):
        t, k = self.t, self.kind
        t.d.xfrc_applied[t.bb] = 0
        if k == "none" or not (self.n or t.height() > 0.03):
            return
        self.n += 1
        if k in ("block", "blind") and self.n <= 10:
            v = self.u * (0.04 if k == "block" else 0.003) / 10
            t.hole_xy = t.hole_xy + v
            if k == "blind":
                t.err = t.err - np.r_[v, 0]
            t.place_block(); self.applied += 0.1
        elif k == "pull" and self.n <= 8:
            t.d.xfrc_applied[t.bb, 2] = -8.0
            self.applied += 0.125
