"""Task B, pouring: pick up an open jug with the fingertips, pour a wanted amount into a cup, put the jug back.

The amount of water in the jug is not known to the controller; it sees what has arrived in the cup, as from a kitchen scale.
Same arm, hand, 12 actions and 25 Hz as the bottle task.

Water is a FLOW MODEL, not a fluid simulation: the jug can hold a certain volume at each tilt (cylinder cut by the level
surface), what is above that runs over the lip with a short delay, leaves as a stream and lands on a ballistic curve,
either in the cup or beside it. The weight of the remaining water acts on the jug.

Observation (66): the 51 numbers of task.py (jug, and the cup as the goal), then: horizontal lean of the jug (2), amount in the cup,
amount still missing on a coarse and a fine scale, flow in ml/s, spilled amount, landing point of the stream minus cup (3, fine), lip
minus cup rim (3), jug minus its mat (2). Poses come from the simulator through PoseSource; a camera estimate can be plugged in there.

Concepts used: quasi-static volume of a tilted cylinder; free-fall jet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import station as S                                                          # noqa: E402
from skills_tip import TipTask                                        # noqa: E402
from station import palm_frame                                               # noqa: E402
from task import C_MAX, C_STEP, DT, Q_STEP, SUB                              # noqa: E402

R_IN, H_IN = 0.027, 0.160                    # inside of the jug (m)
JUG_XY, CUP_XY = np.array([0.42, -0.15]), np.array([0.44, 0.06])
GRIP = -0.035                                # the hand holds the jug this far below its middle
CUP_R, CUP_IN, CUP_H = 0.040, 0.036, 0.085   # cup outside, inside, height
SHELL = 0.10                                 # kg
FILL, WANT = (220.0, 290.0), (80.0, 130.0)   # ml in the jug, ml wanted
TOL, SPILL, MAT = 10.0, 10.0, 0.04           # success: amount within TOL ml, spilled less than SPILL ml, jug within MAT m of its start
TAU, Q_MAX, V_JET = 0.25, 120.0, 0.25        # delay of the flow (s), largest flow (ml/s), horizontal speed at the lip (m/s)
SPREAD = 0.03
T_MAX = 20.0
N_OBS = 66


def _capacity():
    """ml that stay in the open cylinder when it leans by 0..90 degrees (index = degree)"""
    r = np.linspace(-R_IN, R_IN, 241); r = (r[1:] + r[:-1]) / 2
    w = 2 * np.sqrt(R_IN ** 2 - r ** 2) * (r[1] - r[0])
    out = []
    for a in np.radians(np.arange(91)):
        h = np.clip(H_IN - (R_IN - r) * np.tan(min(a, 1.5700)), 0, H_IN)     # r = +R_IN is the lip; the level surface falls away from it
        out.append(1e6 * (w * h).sum())
    return np.array(out)


CAPACITY = _capacity()


def column(V):
    """height of the middle of the water column above the middle of the jug"""
    return V * 1e-6 / (np.pi * R_IN ** 2) / 2 - H_IN / 2


def lean(R, xp=np):
    """angle of the jug from vertical, horizontal direction it leans to"""
    z = R[:, 2]
    n = xp.sqrt(z[0] ** 2 + z[1] ** 2 + 1e-12)
    return xp.arctan2(n, z[2]), xp.stack([z[0], z[1], 0 * z[0]]) / n


def lip(b, R, th, u, xp=np):
    """lowest point of the rim, and where a stream from there passes the height of the cup rim"""
    z = R[:, 2]
    e = u * xp.cos(th) - xp.array([0, 0, 1.0]) * xp.sin(th)                  # in the rim plane, downhill
    p = b + z * (S.BOTTLE_H / 2) + e * R_IN
    fall = xp.maximum(p[2] - (S.TABLE_Z + CUP_H), 0.0)
    return p, p[:2] + u[:2] * V_JET * xp.sqrt(2 * fall / 9.81)


def flow(V, q, th, xp=np):
    """one control step of the water: -> new flow (ml/s)"""
    over = xp.maximum(V - xp.interp(xp.degrees(th), xp.arange(91.0), xp.asarray(CAPACITY)), 0.0)
    want = xp.minimum(over / 0.30, Q_MAX)
    q = q + (want - q) * (DT / TAU)
    return xp.minimum(xp.where(q < 0.2, 0.0, q), V / DT)


def caught(land, cup, high, xp=np):
    """share of the stream (8 mm wide) that lands in the cup"""
    return xp.clip((CUP_IN - xp.linalg.norm(land - cup)) / 0.008 + 0.5, 0, 1) * high


def build_spec():
    s = S.build_spec()
    o = s.option
    o.cone, o.impratio, o.iterations, o.ls_iterations = mujoco.mjtCone.mjCONE_ELLIPTIC, 50, 50, 50      # as in insert.py, stiffer friction for the long hold on its side
    for n in ("coaster", "bottle_cap", "bottle_col", "bottle_side"):
        s.delete(s.geom(n))
    G, b, h = mujoco.mjtGeom, s.body("bottle"), S.BOTTLE_H / 2
    b.pos = [*JUG_XY, S.TABLE_Z + h]
    b.add_geom(name="jug", type=G.mjGEOM_CYLINDER, size=[S.BOTTLE_R, h, 0], mass=SHELL, contype=0, conaffinity=0, rgba=[.6, .8, .9, .5])
    b.add_geom(name="bottle_side", type=G.mjGEOM_CAPSULE, size=[S.BOTTLE_R, 0, 0], fromto=[0, 0, .004 - h, 0, 0, h - .006], mass=0, density=0, contype=0, conaffinity=2, condim=4,
               friction=[1.0, 0.01, 1e-3], rgba=[0, 0, 0, 0], group=3)
    for k in range(8):
        a = k * np.pi / 4
        c, n = np.cos(a), np.sin(a)
        b.add_geom(name=f"foot{k}", type=G.mjGEOM_SPHERE, size=[.004, 0, 0], pos=[.024 * c, .024 * n, .0035 - h], mass=0, density=0, contype=12, conaffinity=0, condim=3, friction=[0.6, 0.01, 1e-3], group=3)
        b.add_geom(name=f"rim{k}", type=G.mjGEOM_SPHERE, size=[.003, 0, 0], pos=[.028 * c, .028 * n, h - .003], mass=0, density=0, contype=8, conaffinity=0, condim=3, friction=[0.4, 0.01, 1e-3], group=3)
    c = s.worldbody.add_body(name="cup", mocap=True, pos=[*CUP_XY, S.TABLE_Z])
    c.add_geom(name="cup", type=G.mjGEOM_CYLINDER, size=[CUP_R, CUP_H / 2, 0], pos=[0, 0, CUP_H / 2], contype=0, conaffinity=8, condim=3, friction=[0.4, 0.01, 1e-3], rgba=[.9, .9, .9, 1])
    return s


class PoseSource:
    """Poses of jug and cup. Reads the simulator."""

    def __init__(self, task):
        self.t = task

    def jug(self):
        return self.t.bottle()

    def cup(self):
        return self.t.goal.copy()


class PourTask(TipTask):
    n_act, n_obs, T_MAX = 12, N_OBS, T_MAX

    def __init__(self, jitter=SPREAD, model=None, grasp=None):
        super().__init__(jitter, model or build_spec().compile(), grasp)
        self.poses, self.mocap = PoseSource(self), self.m.body("cup").mocapid[0]

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = S.HOME_READY
        self.c = np.zeros(5)
        d.qpos[7:27] = np.clip(self.g.targets(self.c), self.flo, self.fhi)
        self.home = JUG_XY + rng.uniform(-1, 1, 2) * self.jitter
        d.qpos[self.jb:self.jb + 7] = [*self.home, self.rest_z, 1, 0, 0, 0]
        self.goal = CUP_XY + rng.uniform(-1, 1, 2) * self.jitter
        self.V, self.want = float(rng.uniform(*FILL)), float(rng.uniform(*WANT))
        self.q, self.got, self.spilled = 0.0, 0.0, 0.0
        d.mocap_pos[self.mocap] = [*self.goal, S.TABLE_Z]
        self.q_t = d.qpos[:7].copy()
        self.k, self.ok, self.lifted = 0, 0, False
        self.stats = dict(max_h=0.0, fmax=0.0)
        self._ctrl(); self._weight(); mujoco.mj_forward(m, d)
        return self.obs()

    def _weight(self, extra=0.0):
        """weight of the water at the middle of its column (slosh to the low side is left out), and an extra pull at the jug's middle"""
        w = np.array([0, 0, -9.81 * self.V / 1000])
        r = self.poses.jug()[1][:, 2] * column(self.V)
        self.d.xfrc_applied[self.bb] = np.r_[w - [0, 0, extra], np.cross(r, w)]

    def move_cup(self, xy):
        self.goal = np.asarray(xy, float).copy(); self.d.mocap_pos[self.mocap, :2] = self.goal

    def height(self):
        return self.d.qpos[self.jb + 2] - self.rest_z

    def stream(self):
        """lean angle, lip, landing point, share caught"""
        b, R = self.poses.jug()
        th, u = lean(R); p, land = lip(b, R, th, u)
        return th, u, p, land, caught(land, self.goal, p[2] > S.TABLE_Z + CUP_H - 0.002)

    def step(self, a, extra=0.0):
        a, d = np.clip(a, -1, 1), self.d
        self.q_t = np.clip(self.q_t + Q_STEP * a[:7], self.lo, self.hi)
        self.q_t = np.clip(self.q_t, d.qpos[:7] - 0.25, d.qpos[:7] + 0.25)
        self.c = np.clip(self.c + C_STEP * a[7:12], 0, C_MAX)
        self._ctrl(); self._weight(getattr(self, "pull", 0.0))
        mujoco.mj_step(self.m, d, SUB)
        self.k += 1
        th, _, _, _, share = self.stream()
        self.q = float(flow(self.V, self.q, th))
        self.V -= self.q * DT; self.got += share * self.q * DT; self.spilled += (1 - share) * self.q * DT
        done, info = self.outcome()
        return self.obs(), done, info

    def outcome(self):
        b, R = self.poses.jug()
        t, h, up = self.touch(), b[2] - self.rest_z, R[2, 2]
        self.lifted = self.lifted or (h > 0.04 and up > 0.8)
        st = self.stats
        st["max_h"], st["fmax"] = max(st["max_h"], float(h)), max(st["fmax"], float(t.max()))
        back = np.linalg.norm(b[:2] - self.home) < MAT and abs(h) < 0.004 and up > 0.995 and t.max() < 0.05
        right = abs(self.got - self.want) <= TOL and self.spilled <= SPILL
        self.ok = self.ok + 1 if self.lifted and back and right and self.q == 0 else 0
        fell = b[2] < S.TABLE_Z - 0.02 or (up < 0.5 and h < -0.01)
        success = self.ok >= 10
        done = success or fell or self.k * DT >= T_MAX
        return done, dict(success=bool(success), fell=bool(fell), got=self.got, want=self.want, miss=self.got - self.want, spilled=self.spilled, h=float(h), back=bool(back), t=self.k * DT, **st)

    def obs(self):
        d = self.d
        p, R = palm_frame(self.m, d, "right")
        b, Rb = self.poses.jug()
        th, u, l, land, _ = self.stream()
        g, need = np.array([*self.poses.cup(), self.rest_z]), self.want - self.got
        return np.concatenate([d.qpos[:7], self.q_t - d.qpos[:7], self.c, np.tanh(self.touch() / 5.0), p - [0.35, -0.2, 0.5], R[:, 1], R[:, 2],
                               (R.T @ (b - p)) * 5, (R.T @ (g - p)) * 3, (g - b) * 5, Rb[:, 2], d.qvel[self.vb:self.vb + 3], [float(self.lifted), self.k * DT / T_MAX - 0.5],
                               Rb[:2, 2], [self.got / 100, need / 100, np.tanh(need / 15), self.q / 50, self.spilled / 20], np.tanh((land - g[:2]) / 0.02), [th],
                               (l - [*g[:2], S.TABLE_Z + CUP_H]) * 5, (b[:2] - self.home) * 5]).astype(np.float32)


class Events:
    """Test events, the same for any method; call once before every task.step. `applied` is the share that really happened.
    cup:   the cup slides 4 cm in 0.4 s once the jug leans by 30 degrees.
    more:  the wanted amount rises by 30 ml once 40 ml have arrived.
    pull:  the jug is pulled down with 4 N for 0.32 s once it is 3 cm up."""
    KINDS = ("none", "cup", "more", "pull")

    def __init__(self, t, kind="none", seed=0):
        a = np.random.default_rng(10_000 + seed).uniform(0, 2 * np.pi)
        self.t, self.kind, self.n, self.u, self.applied = t, kind, 0, np.array([np.cos(a), np.sin(a)]), 0.0
        t.pull = 0.0

    def __call__(self):
        t, k = self.t, self.kind
        t.pull = 0.0
        start = dict(none=False, cup=t.height() > 0.03 and lean(t.poses.jug()[1])[0] > np.radians(30), more=t.got > 40, pull=t.height() > 0.03)[k]
        if not (self.n or start):
            return
        self.n += 1
        if k == "cup" and self.n <= 10:
            t.move_cup(t.goal + self.u * 0.004); self.applied += 0.1
        elif k == "more" and self.n == 1:
            t.want += 30.0; self.applied = 1.0
        elif k == "pull" and self.n <= 8:
            t.pull = 4.0; self.applied += 0.125
