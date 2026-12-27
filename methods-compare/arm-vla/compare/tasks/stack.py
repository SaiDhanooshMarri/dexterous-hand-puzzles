"""Task C, stacking cups: build a tower of three. The base cup stands on the bench; cup 1 goes on it, then cup 2 on cup 1.

Long sequence with a precise release: each cup has to end within 10 mm of the one below, and the hand has to leave without
touching the tower. Same arm, hand, 12 actions and 25 Hz as the other tasks; fingertip grasp of tip_grasp.npz.
A cup is a closed cylinder (31 mm radius, 110 mm high, 0.15 kg) standing on six small feet. Its body origin is the grip point,
34 mm above the bottom, so the controllers of the other tasks can be used as they are.

Observation (56): joints, tracking error, closures, touch, palm pose; the cup that is next, the place where it has to go and the
difference (rough and on a 10 mm scale), its tilt and speed; whether it has been lifted, time, cups placed, height of the goal,
height of the palm over the tower. Poses come from the simulator through PoseSource, ready to be replaced by a camera estimate.

Concepts used: tower building as a sequence of pick and place with a state-derived stage counter.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import station as S                                                          # noqa: E402
from skills_tip import TipTask                                               # noqa: E402
from station import palm_frame                                               # noqa: E402
from task import C_MAX, C_STEP, DT, Q_STEP, SUB, finger_targets              # noqa: E402

CUP_H, GRIP, FOOT = 0.110, 0.034, 0.004      # cup height, grip point above the bottom, radius of a foot
BASE_XY, CUP1_XY, CUP2_XY = np.array([0.50, -0.01]), np.array([0.36, -0.11]), np.array([0.38, -0.385])
SPREAD = 0.03                                # every cup starts within +-3 cm of its place, x and y
NEAR = 0.010                                 # largest offset between two stacked cups
T_MAX = 24.0
N_OBS = 56
CUPS = ("bottle", "free_cup2", "free_base")  # first the two that are carried, in order; "bottle" keeps the name of the shared station


def _cup(b, rgba):
    G = mujoco.mjtGeom
    off = dict(contype=0, conaffinity=0)
    b.add_geom(name=f"obj_{b.name}_wall", type=G.mjGEOM_CYLINDER, size=[S.BOTTLE_R, CUP_H / 2, 0], pos=[0, 0, CUP_H / 2 - GRIP], mass=0.15, contype=0, conaffinity=8, condim=4,
               friction=[0.6, 0.01, 1e-3], rgba=rgba)
    b.add_geom(name=f"obj_{b.name}_side", type=G.mjGEOM_CAPSULE, size=[S.BOTTLE_R, 0, 0], fromto=[0, 0, .004 - GRIP, 0, 0, CUP_H - GRIP - .006], mass=0, density=0, contype=0, conaffinity=2, condim=4,
               friction=[1.0, 0.01, 1e-3], rgba=[0, 0, 0, 0], group=3)
    for k in range(6):
        a = k * np.pi / 3
        b.add_geom(name=f"obj_{b.name}_foot{k}", type=G.mjGEOM_SPHERE, size=[FOOT, 0, 0], pos=[.020 * np.cos(a), .020 * np.sin(a), FOOT - GRIP - .0005], mass=0, density=0, contype=12, conaffinity=0, condim=3,
                   friction=[0.6, 0.01, 1e-3], rgba=[.1, .1, .1, 1], group=3)


def build_spec():
    s = S.build_spec()
    o = s.option
    o.cone, o.impratio, o.iterations, o.ls_iterations = mujoco.mjtCone.mjCONE_ELLIPTIC, 10, 50, 50      # as in insert.py
    for n in ("coaster", "bottle_cap", "bottle_col", "bottle_side"):
        s.delete(s.geom(n))
    z = S.TABLE_Z + GRIP
    s.body("bottle").pos = [*CUP1_XY, z]
    for n, xy in ((CUPS[1], CUP2_XY), (CUPS[2], BASE_XY)):
        b = s.worldbody.add_body(name=n, pos=[*xy, z]); b.add_freejoint(name=n + "_free")
    for n, c in zip(CUPS, ([.85, .4, .3, 1], [.3, .55, .8, 1], [.9, .8, .4, 1])):
        _cup(s.body(n), c)
    return s


class PoseSource:
    """Pose of each cup by index: 0, 1 = the cups to carry, 2 = the base. Reads the simulator."""

    def __init__(self, task):
        self.t = task

    def cup(self, i):
        q = self.t.d.qpos[self.t.adr[i]:self.t.adr[i] + 7]
        w, x, y, z = q[3:]
        return q[:3].copy(), np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


class StackTask(TipTask):
    n_act, n_obs, T_MAX = 12, N_OBS, T_MAX

    def __init__(self, jitter=SPREAD, model=None, grasp=None):
        self.stage = 0
        super().__init__(jitter, model or build_spec().compile(), grasp)
        self.rest_z = S.TABLE_Z + GRIP
        m = self.m
        self.adr = [m.joint("bottle_free" if i == 0 else n + "_free").qposadr[0] for i, n in enumerate(CUPS)]
        self.dof = [m.joint("bottle_free" if i == 0 else n + "_free").dofadr[0] for i, n in enumerate(CUPS)]
        self.bodies = [m.body(n).id for n in CUPS]
        self.poses = PoseSource(self)

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = S.HOME_READY
        self.c = np.zeros(5)
        d.qpos[7:27] = np.clip(finger_targets(self.c), self.flo, self.fhi)
        for a, xy in zip(self.adr, (CUP1_XY, CUP2_XY, BASE_XY)):
            d.qpos[a:a + 7] = [*(xy + rng.uniform(-1, 1, 2) * self.jitter), self.rest_z, 1, 0, 0, 0]
        self.q_t = d.qpos[:7].copy()
        self.k, self.ok, self.free, self.lifted, self.placed = 0, 0, 0, False, 0
        self.stats = dict(max_h=0.0, fmax=0.0, tower=0)
        self.set_stage(0); self._ctrl()
        mujoco.mj_forward(m, d)
        return self.obs()

    def set_stage(self, n):
        """n cups are on the tower; everything named bottle_* now means the cup that is next (the last one when all are placed)"""
        self.stage = n
        i = min(n, 1)
        self.act_i, self.jb, self.vb, self.bb = i, self.adr[i], self.dof[i], self.bodies[i]
        self.lifted = False

    def support(self):
        """centre (grip point) of the cup that carries the next one"""
        return self.poses.cup(2 if self.act_i == 0 else 0)[0]

    @property
    def goal(self):
        return self.support()[:2]

    @property
    def goal_z(self):
        return self.support()[2] + CUP_H

    def height(self):
        return self.poses.cup(self.act_i)[0][2] - self.rest_z

    def on(self, i, j):
        (a, ua), (b, _) = self.poses.cup(i), self.poses.cup(j)
        return np.linalg.norm(a[:2] - b[:2]) < NEAR and abs(a[2] - b[2] - CUP_H) < 0.003 and ua[2] > 0.995

    def step(self, a):
        a = np.clip(a, -1, 1)
        d = self.d
        self.q_t = np.clip(self.q_t + Q_STEP * a[:7], self.lo, self.hi)
        self.q_t = np.clip(self.q_t, d.qpos[:7] - 0.25, d.qpos[:7] + 0.25)
        self.c = np.clip(self.c + C_STEP * a[7:12], 0, C_MAX)
        self._ctrl()
        mujoco.mj_step(self.m, d, SUB)
        self.k += 1
        done, info = self.outcome()
        return self.obs(), done, info

    def outcome(self):
        t, b = self.touch(), self.poses.cup(self.act_i)
        self.lifted = self.lifted or (b[0][2] - self.rest_z > 0.04 and b[1][2] > 0.8)
        # stage: counts only cups that stand on the tower with the hand off
        i, below = self.act_i, 2 if self.act_i == 0 else 0
        self.free = self.free + 1 if self.stage < 2 and self.on(i, below) and t.max() < 0.05 else 0
        if self.stage >= 1 and not self.on(0, 2):
            self.set_stage(0)
        elif self.stage == 2 and not self.on(1, 0):
            self.set_stage(1)
        elif self.free >= 5:
            self.set_stage(self.stage + 1); self.free = 0
        ups = [self.poses.cup(i) for i in range(3)]
        fell = any(u[2] < 0.6 or p[2] < S.TABLE_Z - 0.02 for p, u in ups)
        self.ok = self.ok + 1 if self.stage == 2 and t.max() < 0.05 else 0
        st = self.stats
        st["max_h"], st["fmax"], st["tower"] = max(st["max_h"], float(b[0][2] - self.rest_z)), max(st["fmax"], float(t.max())), max(st["tower"], self.stage)
        success = self.ok >= 10
        done = success or fell or self.k * DT >= T_MAX
        off = [float(np.linalg.norm(ups[0][0][:2] - ups[2][0][:2])), float(np.linalg.norm(ups[1][0][:2] - ups[0][0][:2]))]
        return done, dict(success=bool(success), fell=bool(fell), stage=self.stage, off1=off[0], off2=off[1], t=self.k * DT, **st)

    def obs(self):
        d = self.d
        p, R = palm_frame(self.m, d, "right")
        b, up = self.poses.cup(self.act_i)
        g = np.array([*self.goal, self.goal_z])
        return np.concatenate([d.qpos[:7], self.q_t - d.qpos[:7], self.c, np.tanh(self.touch() / 5.0), p - [0.35, -0.2, 0.5], R[:, 1], R[:, 2],
                               (R.T @ (b - p)) * 5, (R.T @ (g - p)) * 3, (g - b) * 5, up, d.qvel[self.vb:self.vb + 3],
                               [float(self.lifted), self.k * DT / T_MAX - 0.5, self.stage / 2, (g[2] - self.rest_z) * 5, (p[2] - self.tower_top()) * 5],
                               np.tanh((b[:2] - g[:2]) / 0.010)]).astype(np.float32)

    def tower_top(self):
        return self.rest_z - GRIP + CUP_H * (1 + self.stage)


class Events:
    """Test events, the same for any method; call once before every task.step. `applied` is the share that really happened.
    base:  the base cup slides 4 cm in 0.4 s once cup 1 is 3 cm up.
    cup:   cup 2 slides 4 cm in 0.4 s right after cup 1 has been placed.
    pull:  cup 2 is pulled down with 8 N for 0.32 s once it is 3 cm up."""
    KINDS = ("none", "base", "cup", "pull")

    def __init__(self, t, kind="none", seed=0):
        a = np.random.default_rng(10_000 + seed).uniform(0, 2 * np.pi)
        self.t, self.kind, self.n, self.u, self.applied = t, kind, 0, np.array([np.cos(a), np.sin(a)]), 0.0

    def __call__(self):
        t, k, d = self.t, self.kind, self.t.d
        d.xfrc_applied[t.bodies[1]] = 0
        start = dict(none=False, base=t.stage == 0 and t.height() > 0.03, cup=t.stage == 1, pull=t.stage == 1 and t.height() > 0.03)[k]
        if not (self.n or start):
            return
        self.n += 1
        if k in ("base", "cup") and self.n <= 10:
            a = t.adr[2 if k == "base" else 1]
            d.qpos[a:a + 2] += self.u * 0.004
            self.applied += 0.1
        elif k == "pull" and self.n <= 8:
            d.xfrc_applied[t.bodies[1], 2] = -8.0
            self.applied += 0.125
