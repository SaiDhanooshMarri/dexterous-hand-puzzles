"""The pouring task of pour.py on the GPU, for PPO: same action, observation, water model and success test, plus reward and random events.

Reward: approach, thumb tip against fingertips, lift, stream over the cup, water in the cup, straighten up, back to the mat, let go;
minus spilled water and minus what is poured beyond the wanted amount.
Training events (gentle=True): those of pour_events.py plus small random nudges. Check episodes (gentle=False): a quarter each
plain, cup, more, pull.

    python pour_mjx.py            compares observation and water with the CPU task along one scripted episode

Concepts used: potential-based shaping over a sequence of stages; domain randomisation of events.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx

import pour as I
import station as S
import task as K
from mjx_env_tip import TipMjx
from skills_tip import Grasp
from stack_mjx import StackMjx


class PourMjx(TipMjx):
    n_act, n_obs = 12, I.N_OBS
    _clear = StackMjx._clear

    def __init__(self, jitter=I.SPREAD, demo_states=None, sub=10, gentle=False):
        self.g, self.gentle, self.jitter, self.sub = Grasp.load(), gentle, jitter, sub
        self.cpu = c = I.PourTask(jitter); c.reset(0)
        m = c.m
        far = [i for i in range(m.ngeom) if m.geom_contype[i] == 2 and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE and not m.geom(i).name.endswith("_distal_col")]
        self.far, self.far_size = np.array(far), jp.asarray(m.geom_size[far])
        self.palm_g = m.geom("r_palm_col").id
        s = m.geom_size[self.palm_g]
        self.palm_pts = jp.array([[x * s[0], s[1], z * s[2]] for x in (-1, 0, 1) for z in (-1, 0, 1)])
        impl = os.environ.get("MJX_IMPL", "jax")
        self.mx = mjx.put_model(m, impl=impl)
        self.jb, self.vb, self.bb, self.ta = int(c.jb), int(c.vb), int(c.bb), int(c.touch_adr)
        self.wrist = m.body("r_wrist").id
        self.lo, self.hi, self.flo, self.fhi = map(jp.asarray, (c.lo, c.hi, c.flo, c.fhi))
        self.rest_z = float(c.rest_z)
        if impl == "warp":
            n = int(os.environ.get("MJX_WORLDS", "2048")) if gentle or __name__ == "__main__" else 256
            self.d0 = mjx.make_data(m, impl="warp", naconmax=40 * n, njmax=240).replace(qpos=jp.asarray(c.d.qpos), qvel=jp.asarray(c.d.qvel), ctrl=jp.asarray(c.d.ctrl))
        else:
            self.d0 = mjx.put_data(m, c.d)
        self.demo = None if demo_states is None else {k: jp.asarray(v) for k, v in demo_states.items()}
        self.p_demo = 0.5

    def jug(self, d):
        q = d.qpos[self.jb:self.jb + 7]
        w, x, y, z = q[3], q[4], q[5], q[6]
        return q[:3], jp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

    def stream(self, d, goal):
        b, R = self.jug(d)
        th, u = I.lean(R, jp); p, land = I.lip(b, R, th, u, jp)
        return b, R, th, p, land, I.caught(land, goal, p[2] > S.TABLE_Z + I.CUP_H - 0.002, jp)

    def _cup(self, d, xy):
        return d.replace(mocap_pos=jp.array([[xy[0], xy[1], S.TABLE_Z]]))

    def reset(self, key):
        k = jax.random.split(key, 24)
        U = lambda i, a, b, n=(): jax.random.uniform(k[i], n, minval=a, maxval=b)
        c = jp.zeros(5)
        qpos = self.d0.qpos.at[:7].set(jp.asarray(S.HOME_READY)).at[7:27].set(jp.clip(K.finger_targets(c, jp), self.flo, self.fhi))
        home, goal = jp.asarray(I.JUG_XY) + U(0, -1, 1, (2,)) * self.jitter, jp.asarray(I.CUP_XY) + U(1, -1, 1, (2,)) * self.jitter
        qpos = qpos.at[self.jb:self.jb + 7].set(jp.array([home[0], home[1], self.rest_z, 1, 0, 0, 0]))
        V, want = U(2, *I.FILL), U(3, *I.WANT)
        qvel, q_t, lifted, z, zero = jp.zeros_like(self.d0.qvel), qpos[:7], jp.zeros((), bool), jp.zeros((), jp.int32), jp.zeros(())
        q = got = spilled = zero
        if self.demo is not None:
            i, use = jax.random.randint(k[7], (), 0, self.demo["qpos"].shape[0]), U(8, 0, 1) < self.p_demo
            D = {n: v[i] for n, v in self.demo.items()}
            pick = lambda a, b: jp.where(use, a, b)
            qpos, qvel, q_t, c, lifted = pick(D["qpos"], qpos), pick(D["qvel"], qvel), pick(D["q_t"], q_t), pick(D["c"], c), pick(D["lifted"], lifted)
            e = D["goal"]
            goal, home, V, q, got, want, spilled = pick(e[:2], goal), pick(e[2:4], home), pick(e[4], V), pick(e[5], q), pick(e[6], got), pick(e[7], want), pick(e[8], spilled)
        a = U(11, 0, 2 * jp.pi); unit = jp.array([jp.cos(a), jp.sin(a)])
        if self.gentle:
            n = jax.random.randint(k[9], (), 5, 16)
            v, n, at = unit * U(12, .02, .06) / n, jp.where(U(13, 0, 1) < .5, n, 0), U(14, .3, 1.1)
            more, when, tested = U(15, 15., 40.) * (U(16, 0, 1) < .5) * (got < 20), U(17, 20., 70.), jp.ones((), bool)
        else:
            kind = jax.random.randint(k[9], (), 0, 4)
            v, n, at, more, when, tested = unit * .004, jp.where(kind == 1, 10, 0), jp.radians(30.), 30.0 * (kind == 2), jp.array(40.), kind != 3
        d = self.d0.replace(qpos=qpos, qvel=qvel, ctrl=self._ctrl(q_t, c), qacc_warmstart=jp.zeros_like(self.d0.qacc_warmstart))
        d = mjx.forward(self.mx, self._cup(d, goal))
        s = dict(d=d, q_t=q_t, c=c, k=z, lifted=lifted, ok=z, pot=zero, pa=jp.zeros(12), rng=k[18], goal=goal, home=home, V=V, q=q, got=got, want=want, spilled=spilled,
                 v=v, n=n, at=at, on=jp.zeros((), bool), more=more, when=when, tested=tested, pull_n=z, pull_f=zero)
        s["pot"] = self._potential(s)
        return s, self.obs(s)

    def obs(self, s):
        d = s["d"]
        p, R = self._palm(d)
        b, Rb, th, l, land, _ = self.stream(d, s["goal"])
        g, need = jp.array([s["goal"][0], s["goal"][1], self.rest_z]), s["want"] - s["got"]
        t = d.sensordata[self.ta:self.ta + 6]
        return jp.concatenate([d.qpos[:7], s["q_t"] - d.qpos[:7], s["c"], jp.tanh(t / 5.0), p - jp.array([0.35, -0.2, 0.5]), R[:, 1], R[:, 2], (R.T @ (b - p)) * 5, (R.T @ (g - p)) * 3, (g - b) * 5, Rb[:, 2],
                               d.qvel[self.vb:self.vb + 3], jp.array([s["lifted"].astype(jp.float32), s["k"] * K.DT / I.T_MAX - 0.5]), Rb[:2, 2],
                               jp.array([s["got"] / 100, need / 100, jp.tanh(need / 15), s["q"] / 50, s["spilled"] / 20]), jp.tanh((land - g[:2]) / 0.02), th[None],
                               (l - jp.array([g[0], g[1], S.TABLE_Z + I.CUP_H])) * 5, (b[:2] - s["home"]) * 5])

    def _potential(self, s):
        d = s["d"]
        p, R = self._palm(d)
        b, Rb, th, l, land, share = self.stream(d, s["goal"])
        up, t = Rb[2, 2], d.sensordata[self.ta:self.ta + 6]
        R0, h = jp.asarray(self.g.R0), b[2] - self.rest_z
        off = jp.linalg.norm(b + Rb[:, 2] * I.GRIP - R @ jp.asarray(self.g.c) - p)
        turn = jp.clip(0.5 * ((R * R0).sum() - 1), 0, 1)
        reach = (0.7 * jp.exp(-8 * off) + 0.3 * jp.exp(-2 * off)) * jp.where(s["lifted"], 1.0, 0.5 + 0.5 * turn)
        clean = jp.clip((self._clear(d, b, Rb[:, 2]) + 0.0005) / 0.001, 0, 1)
        grip = jp.minimum(jp.tanh(t[0] / 2), jp.tanh(jp.sort(t[1:5])[-2])) * (0.3 + 0.7 * clean)
        held, high = grip > 0.25, jp.clip(h / 0.06, 0, 1)
        need = s["want"] - s["got"]
        enough = need - 0.42 * s["q"] < 4.0
        aim = jp.linalg.norm(land - s["goal"])
        before = reach + grip + held * high * (2 + jp.exp(-5 * jp.linalg.norm(l[:2] - s["goal"])) + jp.exp(-aim / 0.03) * (0.5 + 1.5 * jp.clip(th / 1.3, 0, 1)))
        back = jp.linalg.norm(b[:2] - s["home"])
        rests = (jp.abs(h) < 0.004) & (up > 0.995) & (back < I.MAT)
        carry = reach + grip + 1.5 * jp.clip(1 - th / 1.3, 0, 1) + 2 * jp.exp(-6 * back) + 1.5 * jp.exp(-back / 0.03) * (up > 0.97) * (1 - jp.clip(h / 0.08, 0, 1))
        after = 7.2 + 1.5 * jp.exp(-2 * jp.max(t)) + 0.5 * jp.clip(off / 0.08, 0, 1)
        water = 8.0 * jp.clip(s["got"] / s["want"], 0, 1)
        return water + jp.where(enough, 1.0 + jp.where(rests & s["lifted"], after, carry), before) - 0.10 * jp.minimum(s["spilled"], 60) - 0.10 * jp.clip(-need - 3, 0, 60)

    def step(self, s, a):
        a = jp.clip(a, -1, 1)
        key, k1, k2, k3, k4, k5 = jax.random.split(s["rng"], 6)
        d = s["d"]
        b, Rb = self.jug(d)
        h0, p0, t0 = b[2] - self.rest_z, self._palm(d)[0], d.sensordata[self.ta:self.ta + 6].max()
        # events
        on = s["on"] | ((h0 > 0.03) & (I.lean(Rb, jp)[0] > s["at"]))
        m1 = (on & (s["n"] > 0)).astype(jp.int32)
        goal = s["goal"] + m1 * s["v"]
        extra = jp.where(s["got"] > s["when"], s["more"], 0.0)
        n, f = s["pull_n"], s["pull_f"]
        if self.gentle:
            air = (h0 > 0.03) & s["lifted"] & (t0 > 0.3)
            start = air & (n == 0) & (jax.random.uniform(k1) < 1 / 75)
            f, n, tested = jp.where(start, jax.random.uniform(k2, minval=1., maxval=5.), f), jp.where(start, jax.random.randint(k3, (), 4, 13), n), s["tested"]
            hit = (jax.random.uniform(k4) < 1 / 75) & air & (Rb[2, 2] > 0.82)
            d = d.replace(qvel=d.qvel.at[self.vb:self.vb + 3].add(hit * jax.random.uniform(k5, (3,), minval=-0.15, maxval=0.15)))
        else:
            start = (h0 > 0.03) & ~s["tested"]
            f, n, tested = jp.where(start, 4.0, f), jp.where(start, 8, n), s["tested"] | start
        d = self._cup(d, goal)
        s = {**s, "d": d, "on": on, "n": s["n"] - m1, "goal": goal, "want": s["want"] + extra, "more": s["more"] - extra, "rng": key, "tested": tested, "pull_f": f, "pull_n": jp.maximum(n - 1, 0)}
        s["pot"] = jp.where((m1 > 0) | (extra > 0), self._potential(s), s["pot"])
        # control step
        q_t = jp.clip(s["q_t"] + K.Q_STEP * a[:7], self.lo, self.hi)
        q_t = jp.clip(q_t, d.qpos[:7] - 0.25, d.qpos[:7] + 0.25)
        c = jp.clip(s["c"] + K.C_STEP * a[7:12], 0, K.C_MAX)
        w = jp.array([0, 0, -9.81 / 1000]) * s["V"]
        force = jp.concatenate([w - jp.array([0, 0, 1.0]) * jp.where(n > 0, jp.where(self.gentle & (Rb[2, 2] < 0.825), 0.0, f), 0.0), jp.cross(Rb[:, 2] * I.column(s["V"]), w)])
        d = d.replace(ctrl=self._ctrl(q_t, c), xfrc_applied=jp.zeros_like(d.xfrc_applied).at[self.bb].set(force))
        d = jax.lax.scan(lambda y, _: (mjx.step(self.mx, y), None), d, None, self.sub)[0]
        b, Rb, th, l, land, share = self.stream(d, goal)
        q = I.flow(s["V"], s["q"], th, jp)
        s.update(d=d, q_t=q_t, c=c, k=s["k"] + 1, q=q, V=s["V"] - q * K.DT, got=s["got"] + share * q * K.DT, spilled=s["spilled"] + (1 - share) * q * K.DT)
        t = d.sensordata[self.ta:self.ta + 6]
        h, up, tmax = b[2] - self.rest_z, Rb[2, 2], t.max()
        s["lifted"] = s["lifted"] | ((h > 0.04) & (up > 0.8))
        back = (jp.linalg.norm(b[:2] - s["home"]) < I.MAT) & (jp.abs(h) < 0.004) & (up > 0.995) & (tmax < 0.05)
        right = (jp.abs(s["got"] - s["want"]) <= I.TOL) & (s["spilled"] <= I.SPILL)
        s["ok"] = jp.where(s["lifted"] & back & right & (q == 0), s["ok"] + 1, 0)
        bad = ~jp.isfinite(d.qpos).all() | ~jp.isfinite(d.qvel).all()
        fell, success = (b[2] < S.TABLE_Z - 0.02) | ((up < 0.5) & (h < -0.01)) | bad, s["ok"] >= 10
        pot = self._potential(s)
        r = 2.0 * (pot - s["pot"]) + 0.01 * pot + 20.0 * success - 8.0 * fell - 0.004 * jp.sum(a ** 2) - 0.02 * jp.maximum(tmax - 12, 0) - 0.05
        if self.gentle:
            speed, carried = jp.linalg.norm(self._palm(d)[0] - p0) / K.DT, (h > 0.02) & s["lifted"] & (tmax > 0.05)
            other = 1 - jp.clip((self._clear(d, b, Rb[:, 2]) + 0.0005) / 0.001, 0, 1)
            r = r - 1.5 * jp.maximum(speed - 0.45, 0) - 0.03 * jp.sum((a - s["pa"]) ** 2) - 0.05 * jp.tanh(t[5]) - 0.04 * jp.maximum(tmax - 8, 0) \
                - carried * (0.06 * (t[0] < 0.3) + 0.10 * other + 0.06 * (1 - jp.clip(t[1:5] / 0.5, 0, 1).mean()))
            s["pa"] = a
        s["pot"] = pot
        return s, self.obs(s), jp.nan_to_num(r), success | fell, s["k"] * K.DT >= I.T_MAX, dict(success=success, fell=fell, lifted=s["lifted"])


if __name__ == "__main__":
    import time
    from pour_skills import PourSkills
    N = int(os.environ.get("MJX_WORLDS", 64))
    env, t = PourMjx(), I.PourTask()
    st, _ = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), N))
    step = jax.jit(jax.vmap(env.step))
    t.reset(3); t.pull = 0.0; sk = PourSkills(t); worst = 0
    for i in range(400):
        a, look = sk.act(), i % 15 == 0
        if look:
            D = lambda x: jp.broadcast_to(jp.asarray(x), (N,) + np.shape(x))
            F = lambda x: D(np.asarray(x, np.float32))
            s = {**st, "q_t": F(t.q_t), "c": F(t.c), "k": D(np.int32(t.k)), "lifted": D(bool(t.lifted)), "goal": F(t.goal), "home": F(t.home), "V": F(t.V), "q": F(t.q), "got": F(t.got), "want": F(t.want), "spilled": F(t.spilled),
                 "n": D(np.int32(0)), "more": F(0.0), "tested": D(True)}
            s["d"] = st["d"].replace(qpos=F(t.d.qpos), qvel=F(t.d.qvel), qacc_warmstart=F(t.d.qacc_warmstart), ctrl=F(t.d.ctrl))
            s2, o2, r, *_ = step(s, D(a.astype(np.float32)))
        o, done, inf = t.step(a)
        if look:
            e = np.abs(np.array(o2[0]) - o); worst = max(worst, e.max())
            print(i, sk.phase, "observation error", round(float(e.max()), 4), "at", int(e.argmax()), "got", round(t.got, 1), round(float(s2["got"][0]), 1), "score", round(float(s2["pot"][0]), 2), flush=True)
        if done:
            break
    t1 = time.time()
    for _ in range(20):
        s2, *_ = step(s2, jp.zeros((N, 12)))
    jax.block_until_ready(s2["pot"]); print("largest error", worst, "control steps per second", round(20 * N / (time.time() - t1)), inf)
