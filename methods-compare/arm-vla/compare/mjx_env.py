"""The same task as task.py on the GPU (MuJoCo MJX), for thousands of parallel stations. Same action, observation and
success test; only the reward (needed by RL) is added here.

Reward: approach -> fingertips around the bottle -> lift -> carry -> stand on the coaster -> release.
Concepts used: potential-style dense shaping with a staged structure; auto-reset vectorised environments.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx

import station as S
import task as K


class MjxTask:
    n_act, n_obs = K.Task.n_act, K.Task.n_obs

    def __init__(self, jitter=0.04, demo_states=None, sub=10, gentle=False):
        # gentle: human-like handling terms (calm hand, thumb tip against fingers, settled release) + random nudges
        self.gentle = gentle
        self.cpu = K.Task(jitter)
        self.cpu.reset(0)
        m = self.cpu.m
        impl = os.environ.get("MJX_IMPL", "jax")             # "warp" = MuJoCo Warp backend (much faster with contacts)
        self.mx, self.jitter, self.sub = mjx.put_model(m, impl=impl), jitter, sub
        self.jb, self.vb, self.ta = int(self.cpu.jb), int(self.cpu.vb), int(self.cpu.touch_adr)
        self.wrist = m.body("r_wrist").id
        self.tips = np.array([m.site(f"r_{f}_tip").id for f in S.FINGERS])
        self.lo, self.hi, self.flo, self.fhi = map(jp.asarray, (self.cpu.lo, self.cpu.hi, self.cpu.flo, self.cpu.fhi))
        self.rest_z = float(self.cpu.rest_z)
        if impl == "warp":
            n = int(os.environ.get("MJX_WORLDS", "2048"))
            self.d0 = mjx.make_data(m, impl="warp", naconmax=24 * n, njmax=160)
            self.d0 = self.d0.replace(qpos=jp.asarray(self.cpu.d.qpos), qvel=jp.asarray(self.cpu.d.qvel), ctrl=jp.asarray(self.cpu.d.ctrl))
        else:
            self.d0 = mjx.put_data(m, self.cpu.d)
        self.demo = None if demo_states is None else {k: jp.asarray(v) for k, v in demo_states.items()}
        self.p_demo = 0.5                                   # share of episodes that start from a demonstration state

    # ---- state = dict(d, q_t, c, goal, k, lifted, ok, prev potential)
    def reset(self, key):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        xy = jp.asarray(S.BOTTLE_XY) + jax.random.uniform(k1, (2,), minval=-1, maxval=1) * self.jitter
        goal = jp.asarray(S.COASTER_XY) + jax.random.uniform(k2, (2,), minval=-1, maxval=1) * self.jitter * 0.75
        c = jp.zeros(5)
        qpos = self.d0.qpos.at[:7].set(jp.asarray(S.HOME_READY)).at[7:27].set(jp.clip(K.finger_targets(c, jp), self.flo, self.fhi))
        qpos = qpos.at[self.jb:self.jb + 7].set(jp.concatenate([xy, jp.array([self.rest_z + 5e-4, 1, 0, 0, 0])]))
        qvel, q_t, k, lifted = jp.zeros_like(self.d0.qvel), qpos[:7], jp.zeros((), jp.int32), jp.zeros((), bool)
        if self.demo is not None:
            i = jax.random.randint(k3, (), 0, self.demo["qpos"].shape[0])
            use = jax.random.uniform(k4) < self.p_demo
            pick = lambda a, b: jp.where(use, self.demo[a][i], b)
            qpos, qvel, q_t, c, goal = pick("qpos", qpos), pick("qvel", qvel), pick("q_t", q_t), pick("c", c), pick("goal", goal)
            lifted = jp.where(use, self.demo["lifted"][i], lifted)
        d = self.d0.replace(qpos=qpos, qvel=qvel, ctrl=self._ctrl(q_t, c), qacc_warmstart=jp.zeros_like(self.d0.qacc_warmstart))
        d = mjx.forward(self.mx, d)
        s = dict(d=d, q_t=q_t, c=c, goal=goal, k=k, lifted=lifted, ok=jp.zeros((), jp.int32), pot=jp.zeros(()), pa=jp.zeros(12), rng=k3)
        s["pot"] = self._potential(s)[0]
        return s, self.obs(s)

    def _ctrl(self, q_t, c):
        return jp.concatenate([q_t, jp.clip(K.finger_targets(c, jp), self.flo, self.fhi)])

    def _palm(self, d):
        R = d.xmat[self.wrist].reshape(3, 3)
        return d.xpos[self.wrist] + R @ jp.array([0.004, 0.0, -0.06]), jp.stack([R[:, 0], R[:, 1], -R[:, 2]], 1)

    def _bottle(self, d):
        q = d.qpos[self.jb:self.jb + 7]
        w, x, y, z = q[3], q[4], q[5], q[6]
        up = jp.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        return q[:3], up

    def obs(self, s):
        d = s["d"]
        p, R = self._palm(d)
        b, up = self._bottle(d)
        g = jp.concatenate([s["goal"], jp.array([self.rest_z])])
        t = d.sensordata[self.ta:self.ta + 6]
        return jp.concatenate([d.qpos[:7], s["q_t"] - d.qpos[:7], s["c"], jp.tanh(t / 5.0), p - jp.array([0.35, -0.2, 0.5]),
                               R[:, 1], R[:, 2], (R.T @ (b - p)) * 5, (R.T @ (g - p)) * 3, (g - b) * 5, up,
                               d.qvel[self.vb:self.vb + 3], jp.array([s["lifted"].astype(float), s["k"] * K.DT / K.T_MAX - 0.5])])

    def _potential(self, s):
        """Progress through the task in [0, ~10]; the reward pays its increase."""
        d = s["d"]
        p, R = self._palm(d)
        b, up = self._bottle(d)
        t = d.sensordata[self.ta:self.ta + 6]
        h = b[2] - self.rest_z
        tgt = b - R[:, 1] * (S.BOTTLE_R + 0.028) - R[:, 2] * 0.018 + jp.array([0, 0, 0.012])
        reach = jp.exp(-8 * jp.linalg.norm(tgt - p)) * (0.5 + 0.5 * jp.clip(R[2, 0], 0, 1))
        thumb = t[0] if self.gentle else jp.maximum(t[0], t[5])
        grip = jp.minimum(jp.tanh(thumb / 2), jp.tanh(jp.sort(t[1:5])[-2] / 2))           # thumb opposing >= 2 fingers
        near = jp.linalg.norm(b[:2] - s["goal"])
        held = grip > 0.2
        lift = jp.clip(h / 0.06, 0, 1) * (up[2] > 0.7)
        carry = jp.exp(-6 * near)
        stand = (near < 0.03) & (jp.abs(h) < 0.006) & (up[2] > 0.99)
        before = reach + grip + 2 * lift * held + 3 * lift * carry * held
        if self.gentle:                                     # opening the hand pays only once the bottle has settled
            stand = stand & (jp.linalg.norm(d.qvel[self.vb:self.vb + 3]) < 0.04) & (up[2] > 0.995)
        after = 7 + jp.exp(-4 * jp.max(t)) + jp.clip(jp.linalg.norm(tgt - p) / 0.08, 0, 1)
        lower = 6 + 1.0 * (1 - jp.clip(h / 0.08, 0, 1))
        placing = s["lifted"] & (near < 0.03) & (up[2] > 0.9)
        pot = jp.where(placing, jp.where(stand, after, lower), before)
        return pot, (h, near, up[2], jp.max(t), stand)

    def step(self, s, a):
        a = jp.clip(a, -1, 1)
        d = s["d"]
        p0, b0 = self._palm(d)[0], d.qpos[self.jb:self.jb + 3]
        q_t = jp.clip(s["q_t"] + K.Q_STEP * a[:7], self.lo, self.hi)
        q_t = jp.clip(q_t, d.qpos[:7] - 0.25, d.qpos[:7] + 0.25)
        c = jp.clip(s["c"] + K.C_STEP * a[7:12], 0, K.C_MAX)
        d = d.replace(ctrl=self._ctrl(q_t, c))
        if self.gentle:                                     # a random nudge about every 3 s while the bottle is in the hand
            key, k1, k2 = jax.random.split(s["rng"], 3)
            hit = (jax.random.uniform(k1) < 1 / 75) & (b0[2] - self.rest_z > 0.03)
            d = d.replace(qvel=d.qvel.at[self.vb:self.vb + 3].add(hit * jax.random.uniform(k2, (3,), minval=-0.35, maxval=0.35)))
            s = {**s, "rng": key}
        d = jax.lax.scan(lambda x, _: (mjx.step(self.mx, x), None), d, None, self.sub)[0]
        s = {**s, "d": d, "q_t": q_t, "c": c, "k": s["k"] + 1}
        b, up = self._bottle(d)
        s["lifted"] = s["lifted"] | ((b[2] - self.rest_z > 0.04) & (up[2] > 0.8))
        pot, (h, near, u, tmax, stand) = self._potential(s)
        placed = s["lifted"] & stand & (tmax < 0.05)
        s["ok"] = jp.where(placed, s["ok"] + 1, 0)
        success = s["ok"] >= 10
        bad = ~jp.isfinite(d.qpos).all() | ~jp.isfinite(d.qvel).all()
        fell = (b[2] < S.TABLE_Z - 0.02) | (u < 0.5) | bad
        r = 2.0 * (pot - s["pot"]) + 0.02 * pot + 20.0 * success - 4.0 * fell - 0.004 * jp.sum(a ** 2) - 0.02 * jp.maximum(tmax - 12, 0)
        if self.gentle:
            t = d.sensordata[self.ta:self.ta + 6]
            v = jp.linalg.norm(self._palm(d)[0] - p0) / K.DT
            vb = jp.linalg.norm(b - b0) / K.DT
            near_table = (jp.abs(h) < 0.05) & s["lifted"]
            r = r - 1.5 * jp.maximum(v - 0.40, 0) - 0.03 * jp.sum((a - s["pa"]) ** 2) - 0.6 * near_table * jp.maximum(vb - 0.10, 0) \
                - 0.05 * jp.tanh(t[5]) - 0.04 * jp.maximum(jp.max(t) - 7, 0) - 0.05 * jp.linalg.norm(d.qvel[self.vb + 3:self.vb + 6])
            s["pa"] = a
        s["pot"] = pot
        timeout = s["k"] * K.DT >= K.T_MAX
        return s, self.obs(s), jp.nan_to_num(r), success | fell, timeout, dict(success=success, fell=fell, lifted=s["lifted"])
