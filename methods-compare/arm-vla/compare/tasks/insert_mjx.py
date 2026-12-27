"""The insertion task of insert.py on the GPU, for PPO: same action, observation and success test, plus reward and random events.

Reward: approach, thumb tip against fingertips, lift, carry, peg over the true hole, depth in the hole, release. The reward may
use the true hole; the observation only has the reported one.
Training events (gentle=True): block slides 2-6 cm (half of the episodes, report follows), blind knock of 1-4 mm (half), pulls of
3-10 N for 0.16-0.5 s about once in 3 s, small random nudges. Check episodes (gentle=False): a quarter each plain, block, blind, pull.

    python insert_mjx.py            compares observation and one step with the CPU task

Concepts used: potential-based shaping; privileged reward with a noisy observation; domain randomisation of events.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx

import insert as I
import station as S
import task as K
from mjx_env_tip import TipMjx
from skills_tip import Grasp


class InsertMjx(TipMjx):
    n_act, n_obs = 12, I.N_OBS

    def __init__(self, jitter=0.04, demo_states=None, sub=10, gentle=False):
        self.g, self.gentle, self.jitter, self.sub = Grasp.load(), gentle, jitter, sub
        self.cpu = I.InsertTask(jitter); self.cpu.reset(0)
        m, c = self.cpu.m, self.cpu
        self.bb = m.body("bottle").id
        far = [i for i in range(m.ngeom) if m.geom_contype[i] == 2 and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE and not m.geom(i).name.endswith("_distal_col")]
        self.far, self.far_size = np.array(far), jp.asarray(m.geom_size[far])
        self.palm_g = m.geom("r_palm_col").id
        s = m.geom_size[self.palm_g]
        self.palm_pts = jp.array([[x * s[0], s[1], z * s[2]] for x in (-1, 0, 1) for z in (-1, 0, 1)])
        impl = os.environ.get("MJX_IMPL", "jax")
        self.mx = mjx.put_model(m, impl=impl)
        self.jb, self.vb, self.ta, self.wrist = int(c.jb), int(c.vb), int(c.touch_adr), m.body("r_wrist").id
        self.lo, self.hi, self.flo, self.fhi = map(jp.asarray, (c.lo, c.hi, c.flo, c.fhi))
        self.rest_z = float(c.rest_z)
        if impl == "warp":
            n = int(os.environ.get("MJX_WORLDS", "2048")) if gentle or __name__ == "__main__" else 256      # check runs use 256 worlds
            self.d0 = mjx.make_data(m, impl="warp", naconmax=24 * n, njmax=200).replace(
                qpos=jp.asarray(c.d.qpos), qvel=jp.asarray(c.d.qvel), ctrl=jp.asarray(c.d.ctrl), mocap_pos=jp.asarray(c.d.mocap_pos), mocap_quat=jp.asarray(c.d.mocap_quat))
        else:
            self.d0 = mjx.put_data(m, c.d)
        self.demo = None if demo_states is None else {k: jp.asarray(v) for k, v in demo_states.items()}
        self.p_demo = 0.5

    # ---- state: d, q_t, c, hole (x, y, yaw), err (x, y, yaw), k, lifted, ok, clock, pot, pa, rng and the event plan
    def reset(self, key):
        k = jax.random.split(key, 20)
        U = lambda i, a, b, n=(): jax.random.uniform(k[i], n, minval=a, maxval=b)
        xy, yaw = jp.asarray(S.BOTTLE_XY) + U(0, -1, 1, (2,)) * self.jitter, U(1, -I.TURN, I.TURN)
        hole = jp.concatenate([jp.asarray(S.COASTER_XY) + U(2, -1, 1, (2,)) * self.jitter * 0.75, U(3, -I.TURN, I.TURN, (1,))])
        r, a = I.ERR_XY * jp.sqrt(U(4, 0, 1)), U(5, 0, 2 * jp.pi)
        err = jp.array([r * jp.cos(a), r * jp.sin(a), U(6, -I.ERR_YAW, I.ERR_YAW)])
        c = jp.zeros(5)
        qpos = self.d0.qpos.at[:7].set(jp.asarray(S.HOME_READY)).at[7:27].set(jp.clip(K.finger_targets(c, jp), self.flo, self.fhi))
        qpos = qpos.at[self.jb:self.jb + 7].set(jp.array([xy[0], xy[1], self.rest_z + 5e-4, jp.cos(yaw / 2), 0, 0, jp.sin(yaw / 2)]))
        qvel, q_t, lifted, clock = jp.zeros_like(self.d0.qvel), qpos[:7], jp.zeros((), bool), jp.zeros((), jp.int32)
        if self.demo is not None:
            i, use = jax.random.randint(k[7], (), 0, self.demo["qpos"].shape[0]), U(8, 0, 1) < self.p_demo
            D = {n: v[i] for n, v in self.demo.items()}
            pick = lambda a, b: jp.where(use, a, b)
            qpos, qvel, q_t, c = pick(D["qpos"], qpos), pick(D["qvel"], qvel), pick(D["q_t"], q_t), pick(D["c"], c)
            hole, err, clock = pick(D["goal"][:3], hole), pick(D["goal"][3:6], err), pick(D["goal"][6], 0.0).astype(jp.int32)
            lifted = pick(D["lifted"], lifted)
        unit = lambda x: jp.array([jp.cos(x), jp.sin(x)])
        if self.gentle:
            n1, on1, on2, h1 = jax.random.randint(k[9], (), 5, 16), U(10, 0, 1) < .5, U(11, 0, 1) < .5, U(12, .01, .06)
            v1, v2, n2, kind = unit(U(13, 0, 2 * jp.pi)) * U(14, .02, .06) / n1, unit(U(15, 0, 2 * jp.pi)) * U(16, .001, .004) / 10, 10, jp.array(-1)
        else:
            kind = jax.random.randint(k[9], (), 0, 4)
            n1, n2, h1, on1, on2, u = 10, 10, 0.03, kind == 1, kind == 2, unit(U(13, 0, 2 * jp.pi))
            v1, v2 = u * .04 / 10, u * .003 / 10
        d = self.d0.replace(qpos=qpos, qvel=qvel, ctrl=self._ctrl(q_t, c), qacc_warmstart=jp.zeros_like(self.d0.qacc_warmstart), **self._block(hole))
        d = mjx.forward(self.mx, d)
        z = jp.zeros((), jp.int32)
        s = dict(d=d, q_t=q_t, c=c, hole=hole, err=err, k=z, lifted=lifted, ok=z, clock=clock, pot=jp.zeros(()), pa=jp.zeros(12), rng=k[17],
                 n1=jp.where(on1, n1, 0), v1=v1, n2=jp.where(on2, n2, 0), v2=v2, h1=jp.asarray(h1, jp.float32), started=jp.zeros((), bool),
                 pull_n=z, pull_f=jp.zeros(()), tested=kind != 3, kind=kind, moved=jp.zeros(2))
        s["pot"] = self._potential(s)[0]
        return s, self.obs(s)

    def _block(self, hole):
        q = jp.array([jp.cos(hole[2] / 2), 0, 0, jp.sin(hole[2] / 2)])
        return dict(mocap_pos=jp.array([[hole[0], hole[1], S.TABLE_Z]]), mocap_quat=q[None])

    def _tip(self, b, up):
        return b - up * S.BOTTLE_H / 2 - jp.array([0, 0, S.TABLE_Z])

    def _yaw(self, d):
        w, x, y, z = d.qpos[self.jb + 3:self.jb + 7]
        return jp.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))

    def obs(self, s):
        d = s["d"]
        p, R = self._palm(d)
        b, up = self._bottle(d)
        rep = s["hole"] + s["err"]
        g = jp.array([rep[0], rep[1], self.rest_z])
        t = d.sensordata[self.ta:self.ta + 6]
        e, w, q = self._tip(b, up), 4 * I.wrap4(rep[2] - self._yaw(d)), 2 * jp.pi * I.BEAT * s["clock"] * K.DT
        on = (s["clock"] > 0).astype(jp.float32)
        return jp.concatenate([d.qpos[:7], s["q_t"] - d.qpos[:7], s["c"], jp.tanh(t / 5.0), p - jp.array([0.35, -0.2, 0.5]),
                               R[:, 1], R[:, 2], (R.T @ (b - p)) * 5, (R.T @ (g - p)) * 3, (g - b) * 5, up, d.qvel[self.vb:self.vb + 3],
                               jp.array([s["lifted"].astype(jp.float32), s["k"] * K.DT / I.T_MAX - 0.5, jp.sin(w), jp.cos(w),
                                         jp.clip((I.BLOCK_H - e[2]) * 40, -1, 1), jp.minimum(s["clock"] * K.DT / 4, 1.5), on * jp.sin(q), on * jp.cos(q)]),
                               jp.tanh((e[:2] - g[:2]) / 0.006)])

    def _potential(self, s):
        d = s["d"]
        p, R = self._palm(d)
        b, up = self._bottle(d)
        t = d.sensordata[self.ta:self.ta + 6]
        h, e, R0 = b[2] - self.rest_z, self._tip(b, up), jp.asarray(self.g.R0)
        tgt = b - R0 @ jp.asarray(self.g.c)
        off = jp.linalg.norm(tgt - p)
        reach = jp.exp(-8 * off) * (0.5 + 0.5 * jp.clip(0.5 * ((R * R0).sum() - 1), 0, 1))
        clean = jp.clip((self.clearance(d) + 0.0005) / 0.001, 0, 1)
        grip = jp.minimum(jp.tanh(t[0] / 2), jp.tanh(jp.sort(t[1:5])[-2])) * (0.3 + 0.7 * clean)
        held = grip > 0.25
        near = jp.linalg.norm(e[:2] - s["hole"][:2])
        before = reach + grip + held * jp.clip(h / 0.05, 0, 1) * (up[2] > 0.7) * (2 + 3 * jp.exp(-6 * near))
        turn = jp.abs(I.wrap4(s["hole"][2] - self._yaw(d)))
        above = s["lifted"] & (near < 0.02) & (up[2] > 0.9)
        deep = jp.clip((I.BLOCK_H - e[2]) / I.BLOCK_H, 0, 1)
        insert = 6 + 0.5 * jp.exp(-near / 0.004) + 0.3 * jp.exp(-turn / 0.05) + 0.4 * (1 - jp.clip((e[2] - I.BLOCK_H) / 0.04, 0, 1)) + 2.0 * deep
        inside = jp.abs(b[:2] - s["hole"][:2]).max() < 0.004
        seated = s["lifted"] & inside & (h < 0.004) & (up[2] > 0.99)
        after = 9.2 + jp.exp(-2 * jp.max(t)) + jp.clip(off / 0.08, 0, 1)
        return jp.where(above, jp.where(seated, after, insert), before), (h, near, up[2], jp.max(t), seated)

    def step(self, s, a):
        a = jp.clip(a, -1, 1)
        key, k1, k2, k3, k4, k5 = jax.random.split(s["rng"], 6)
        d = s["d"]
        h0 = d.qpos[self.jb + 2] - self.rest_z
        p0, b0 = self._palm(d)[0], d.qpos[self.jb:self.jb + 3]
        # events
        on = s["started"] | (h0 > s["h1"])
        m1, m2 = (on & (s["n1"] > 0)).astype(jp.int32), (on & (s["n2"] > 0)).astype(jp.int32)
        hole = s["hole"].at[:2].add(m1 * s["v1"] + m2 * s["v2"])
        err = s["err"].at[:2].add(-m2 * s["v2"])
        n, f, up3 = s["pull_n"], s["pull_f"], h0 > 0.03
        if self.gentle:
            start = up3 & (n == 0) & (jax.random.uniform(k1) < 1 / 75)
            f, n, tested = jp.where(start, jax.random.uniform(k2, minval=3., maxval=10.), f), jp.where(start, jax.random.randint(k3, (), 4, 13), n), s["tested"]
            hit = (jax.random.uniform(k4) < 1 / 75) & up3
            d = d.replace(qvel=d.qvel.at[self.vb:self.vb + 3].add(hit * jax.random.uniform(k5, (3,), minval=-0.2, maxval=0.2)))
        else:
            start = up3 & ~s["tested"]
            f, n, tested = jp.where(start, 8.0, f), jp.where(start, 8, n), s["tested"] | start
        s = {**s, "hole": hole, "err": err, "started": on, "n1": s["n1"] - m1, "n2": s["n2"] - m2, "rng": key, "tested": tested, "pull_f": f, "pull_n": jp.maximum(n - 1, 0),
             "moved": s["moved"] + jp.array([m1 * jp.linalg.norm(s["v1"]), m2 * jp.linalg.norm(s["v2"])])}
        s["pot"] = jp.where(m1 + m2 > 0, self._potential(s)[0], s["pot"])
        # control step
        q_t = jp.clip(s["q_t"] + K.Q_STEP * a[:7], self.lo, self.hi)
        q_t = jp.clip(q_t, d.qpos[:7] - 0.25, d.qpos[:7] + 0.25)
        c = jp.clip(s["c"] + K.C_STEP * a[7:12], 0, K.C_MAX)
        d = d.replace(ctrl=self._ctrl(q_t, c), xfrc_applied=d.xfrc_applied.at[self.bb].set(jp.zeros(6).at[2].set(jp.where(n > 0, -f, 0.0))), **self._block(hole))
        d = jax.lax.scan(lambda x, _: (mjx.step(self.mx, x), None), d, None, self.sub)[0]
        s.update(d=d, q_t=q_t, c=c, k=s["k"] + 1)
        b, up = self._bottle(d)
        e, h = self._tip(b, up), b[2] - self.rest_z
        s["lifted"] = s["lifted"] | ((h > 0.04) & (up[2] > 0.8))
        rep = hole[:2] + err[:2]
        rests = s["lifted"] & (jp.abs(e[2] - I.BLOCK_H) < 0.002) & (jp.linalg.norm(e[:2] - rep) < 0.03)
        s["clock"] = jp.where(h > I.BLOCK_H + 0.015, 0, jp.where((s["clock"] > 0) | rests, s["clock"] + 1, 0))
        pot, (h, near, u, tmax, seated) = self._potential(s)
        s["ok"] = jp.where(seated & (tmax < 0.05), s["ok"] + 1, 0)
        success = s["ok"] >= 10
        bad = ~jp.isfinite(d.qpos).all() | ~jp.isfinite(d.qvel).all()
        fell = (b[2] < S.TABLE_Z - 0.02) | (u < 0.5) | bad
        r = 2.0 * (pot - s["pot"]) + 0.02 * pot + 20.0 * success - 4.0 * fell - 0.004 * jp.sum(a ** 2) - 0.02 * jp.maximum(tmax - 12, 0) - 0.05
        if self.gentle:
            t = d.sensordata[self.ta:self.ta + 6]
            v = jp.linalg.norm(self._palm(d)[0] - p0) / K.DT
            carried = h > 0.02
            other = 1 - jp.clip((self.clearance(d) + 0.0005) / 0.001, 0, 1)
            r = r - 1.5 * jp.maximum(v - 0.40, 0) - 0.03 * jp.sum((a - s["pa"]) ** 2) - 0.05 * jp.tanh(t[5]) - 0.04 * jp.maximum(tmax - 7, 0) \
                - carried * (0.06 * (t[0] < 0.3) + 0.10 * other + 0.06 * (1 - jp.clip(t[1:5] / 0.5, 0, 1).mean()))
            s["pa"] = a
        s["pot"] = pot
        return s, self.obs(s), jp.nan_to_num(r), success | fell, s["k"] * K.DT >= I.T_MAX, dict(success=success, fell=fell, lifted=s["lifted"])


if __name__ == "__main__":
    import time
    from insert_skills import InsertSkills
    N = int(os.environ.get("MJX_WORLDS", 64))
    env, t = InsertMjx(), I.InsertTask()
    st, _ = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), N))
    step, ob = jax.jit(jax.vmap(env.step)), jax.jit(jax.vmap(env.obs))
    t.reset(3); sk = InsertSkills(t); worst = np.zeros(I.N_OBS); drift = []
    for i in range(230):
        a = sk.act()
        if i % 20 == 0 or i > 200:
            D = lambda x: jp.broadcast_to(jp.asarray(x), (N,) + np.shape(x))
            s = {**st, "q_t": D(t.q_t), "c": D(t.c), "hole": D(np.r_[t.hole_xy, t.hole_yaw]), "err": D(t.err), "k": D(np.int32(t.k)), "lifted": D(bool(t.lifted)), "clock": D(np.int32(t.clock)),
                 "n1": D(np.int32(0)), "n2": D(np.int32(0)), "tested": D(True)}
            s["d"] = st["d"].replace(qpos=D(t.d.qpos).astype(jp.float32), qvel=D(t.d.qvel).astype(jp.float32), qacc_warmstart=D(t.d.qacc_warmstart).astype(jp.float32), ctrl=D(t.d.ctrl).astype(jp.float32))
            s2, o2, *_ = step(s, D(a.astype(np.float32)))
        o, done, inf = t.step(a)
        if i % 20 == 0 or i > 200:
            e = np.abs(np.array(o2[0]) - o); worst = np.maximum(worst, e); drift.append(e.max())
            print(i, sk.phase, "largest observation error after one step", round(float(e.max()), 4), "at", int(e.argmax()), "tip z", round(float(t.tip()[2]) * 1000, 1), flush=True)
        if done:
            break
    t0 = time.time()
    for _ in range(20):
        s2, *_ = step(s2, jp.zeros((N, 12)))
    jax.block_until_ready(s2["pot"]); print("control steps per second", round(20 * N / (time.time() - t0)))
