"""Shared task for the method comparison: pick the bottle up with the fingertips, carry it over the bench and
stand it on the coaster. Every method sees the same observation, uses the same 12 actions and is judged by the
same success test.

Action (12, in [-1, 1], 25 Hz): 7 arm joint-target increments + 5 finger closing rates (thumb..little finger).
Observation (51): arm joints and targets, finger closures, 6 touch values, palm pose, bottle and coaster in the palm
frame, bottle tilt and height, lifted flag, time.

Concepts used: fingertip-first power grasp with touch-gated closing; joint-delta action interface.
"""
from __future__ import annotations

import mujoco
import numpy as np

import station as S
from station import palm_frame

DT, SUB = 0.04, 10
Q_STEP, C_STEP = 0.06, 0.08                       # max joint-target change / closure change per control step
T_MAX = 12.0
# open / closed hand poses found for the G1 + Wuji pour task (humanoid-gpu/home/wbc.py)
OPEN_TH, CLOSED_TH = np.array([-0.2, -1.2, 0.0, 0.1]), np.array([1.04, -1.45, 0.59, 0.26])
OPEN_F, CLOSED_F = np.array([0.05, 0.0, 0.05, 0.05]), np.array([1.10, 0.0, 1.35, 0.85])
SPREAD = np.array([0.10, 0.0, -0.08, -0.16])
C_MAX = 1.25


def finger_targets(c, xp=np):
    """Closure (5,) -> 20 joint targets in actuator order (thumb, index, middle, ring, little)."""
    out = [xp.asarray(OPEN_TH) + c[0] * xp.asarray(CLOSED_TH - OPEN_TH)]
    for i in range(4):
        q = xp.asarray(OPEN_F) + c[i + 1] * xp.asarray(CLOSED_F - OPEN_F)
        out.append(q + xp.asarray(np.array([0, 1.0, 0, 0])) * SPREAD[i] * (1 - 0.6 * xp.minimum(c[i + 1], 1.0)))
    return xp.concatenate(out)


class Task:
    n_act, n_obs = 12, 51

    def __init__(self, jitter=0.04, model=None):
        self.m = model or S.build_spec().compile()
        self.d = mujoco.MjData(self.m)
        self.jitter = jitter
        m = self.m
        self.lo, self.hi = m.jnt_range[:7, 0].copy(), m.jnt_range[:7, 1].copy()
        self.jb = m.joint("bottle_free").qposadr[0]
        self.vb = m.joint("bottle_free").dofadr[0]
        self.flo, self.fhi = m.jnt_range[7:27, 0], m.jnt_range[7:27, 1]
        self.touch_adr = m.sensor("r_thumb_touch").adr[0]
        self.rest_z = S.TABLE_Z + S.BOTTLE_H / 2

    # ------------------------------------------------------------------ episode
    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:7] = S.HOME_READY
        self.c = np.zeros(5)
        d.qpos[7:27] = np.clip(finger_targets(self.c), self.flo, self.fhi)
        xy = S.BOTTLE_XY + rng.uniform(-1, 1, 2) * self.jitter
        d.qpos[self.jb:self.jb + 7] = [*xy, self.rest_z + 0.0005, 1, 0, 0, 0]
        self.goal = S.COASTER_XY + rng.uniform(-1, 1, 2) * self.jitter * 0.75
        g = m.geom("coaster").id
        m.geom_pos[g, :2] = self.goal
        self.q_t = d.qpos[:7].copy()
        self.k, self.lifted, self.ok, self.stats = 0, False, 0, dict(max_h=0.0, tip=0, touch_steps=0, fmax=0.0, slip=0.0)
        self._ctrl()
        mujoco.mj_forward(m, d)
        self.start_xy = xy.copy()
        return self.obs()

    def _ctrl(self):
        self.d.ctrl[:7] = self.q_t
        self.d.ctrl[7:27] = np.clip(finger_targets(self.c), self.flo, self.fhi)

    def step(self, a):
        a = np.clip(a, -1, 1)
        self.q_t = np.clip(self.q_t + Q_STEP * a[:7], self.lo, self.hi)
        self.q_t = np.clip(self.q_t, self.d.qpos[:7] - 0.25, self.d.qpos[:7] + 0.25)      # no wind-up against contact
        self.c = np.clip(self.c + C_STEP * a[7:12], 0, C_MAX)
        self._ctrl()
        mujoco.mj_step(self.m, self.d, SUB)
        self.k += 1
        return self.obs(), *self.outcome()

    # ------------------------------------------------------------------ state
    def bottle(self):
        q = self.d.qpos[self.jb:self.jb + 7]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q[3:7])
        return q[:3].copy(), R.reshape(3, 3)

    def touch(self):
        return self.d.sensordata[self.touch_adr:self.touch_adr + 6].copy()

    def obs(self):
        d = self.d
        p, R = palm_frame(self.m, d, "right")
        b, Rb = self.bottle()
        g = np.array([*self.goal, self.rest_z])
        return np.concatenate([d.qpos[:7], self.q_t - d.qpos[:7], self.c, np.tanh(self.touch() / 5.0),
                               p - [0.35, -0.2, 0.5], R[:, 1], R[:, 2], (R.T @ (b - p)) * 5, (R.T @ (g - p)) * 3, (g - b) * 5,
                               Rb[:, 2], d.qvel[self.vb:self.vb + 3], [float(self.lifted), self.k * DT / T_MAX - 0.5]]).astype(np.float32)

    def outcome(self):
        b, Rb = self.bottle()
        h, up = b[2] - self.rest_z, Rb[2, 2]
        t = self.touch()
        self.lifted = self.lifted or (h > 0.04 and up > 0.8)
        st = self.stats
        st["max_h"] = max(st["max_h"], float(h)); st["fmax"] = max(st["fmax"], float(t.max()))
        near = np.linalg.norm(b[:2] - self.goal)
        placed = self.lifted and near < 0.03 and abs(h) < 0.006 and up > 0.99 and t.max() < 0.05
        self.ok = self.ok + 1 if placed else 0
        fell = b[2] < S.TABLE_Z - 0.02 or up < 0.5
        success = self.ok >= 10                    # standing on the coaster, released, for 0.4 s
        done = success or fell or self.k * DT >= T_MAX
        return done, dict(success=bool(success), fell=bool(fell), goal_err=float(near), h=float(h), up=float(up),
                          t=self.k * DT, **st)
