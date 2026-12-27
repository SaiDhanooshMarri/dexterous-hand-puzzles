"""The stacking task of stack.py on the GPU, for PPO: same action, observation, stages and success test, plus reward and random events.

Reward: per cup approach, thumb tip against fingertips, lift above the tower, carry, lower, release, back off; a placed cup keeps
its full score, so knocking the tower over costs all of it.
Training events (gentle=True): those of stack_events.py plus small random nudges. Check episodes (gentle=False): a quarter each
plain, base, cup, pull.

    python stack_mjx.py            compares observation and stage with the CPU task along one scripted episode

Concepts used: potential-based shaping over a sequence of stages; domain randomisation of events.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx

import stack as I
import station as S
import task as K
from mjx_env_tip import TipMjx
from skills_tip import Grasp

FULL = 9.0                                     # score of one finished cup


class StackMjx(TipMjx):
    n_act, n_obs = 12, I.N_OBS

    def __init__(self, jitter=I.SPREAD, demo_states=None, sub=10, gentle=False):
        self.g, self.gentle, self.jitter, self.sub = Grasp.load(), gentle, jitter, sub
        self.cpu = c = I.StackTask(jitter); c.reset(0)
        m = c.m
        far = [i for i in range(m.ngeom) if m.geom_contype[i] == 2 and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE and not m.geom(i).name.endswith("_distal_col")]
        self.far, self.far_size = np.array(far), jp.asarray(m.geom_size[far])
        self.palm_g = m.geom("r_palm_col").id
        s = m.geom_size[self.palm_g]
        self.palm_pts = jp.array([[x * s[0], s[1], z * s[2]] for x in (-1, 0, 1) for z in (-1, 0, 1)])
        impl = os.environ.get("MJX_IMPL", "jax")
        self.mx = mjx.put_model(m, impl=impl)
        self.adr, self.dof, self.bod = np.array(c.adr), np.array(c.dof), np.array(c.bodies)
        self.ta, self.wrist = int(c.touch_adr), m.body("r_wrist").id
        self.lo, self.hi, self.flo, self.fhi = map(jp.asarray, (c.lo, c.hi, c.flo, c.fhi))
        self.rest_z = float(c.rest_z)
        if impl == "warp":
            n = int(os.environ.get("MJX_WORLDS", "2048")) if gentle or __name__ == "__main__" else 256      # check runs use 256 worlds
            self.d0 = mjx.make_data(m, impl="warp", naconmax=40 * n, njmax=240).replace(qpos=jp.asarray(c.d.qpos), qvel=jp.asarray(c.d.qvel), ctrl=jp.asarray(c.d.ctrl))
        else:
            self.d0 = mjx.put_data(m, c.d)
        self.demo = None if demo_states is None else {k: jp.asarray(v) for k, v in demo_states.items()}
        self.p_demo = 0.5

    # ---- cups
    def cups(self, d):
        """positions (3,3) and up vectors (3,3); 0, 1 = to carry, 2 = base"""
        q = d.qpos[self.adr[:, None] + np.arange(7)]
        w, x, y, z = q[:, 3], q[:, 4], q[:, 5], q[:, 6]
        return q[:, :3], jp.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)

    def active(self, d, stage):
        P, U = self.cups(d)
        i = jp.minimum(stage, 1)
        below = jp.where(i == 0, 2, 0)
        return P, U, i, P[i], U[i], P[below] + jp.array([0, 0, I.CUP_H])

    def _on(self, P, U, i, j):
        return (jp.linalg.norm(P[i, :2] - P[j, :2]) < I.NEAR) & (jp.abs(P[i, 2] - P[j, 2] - I.CUP_H) < 0.003) & (U[i, 2] > 0.995)

    def reset(self, key):
        k = jax.random.split(key, 20)
        U = lambda i, a, b, n=(): jax.random.uniform(k[i], n, minval=a, maxval=b)
        c = jp.zeros(5)
        qpos = self.d0.qpos.at[:7].set(jp.asarray(S.HOME_READY)).at[7:27].set(jp.clip(K.finger_targets(c, jp), self.flo, self.fhi))
        for a, xy, r in zip(self.adr, (I.CUP1_XY, I.CUP2_XY, I.BASE_XY), U(0, -1, 1, (3, 2))):
            p = jp.asarray(xy) + r * self.jitter
            qpos = qpos.at[a:a + 7].set(jp.array([p[0], p[1], self.rest_z, 1, 0, 0, 0]))
        qvel, q_t, lifted, stage, z = jp.zeros_like(self.d0.qvel), qpos[:7], jp.zeros((), bool), jp.zeros((), jp.int32), jp.zeros((), jp.int32)
        if self.demo is not None:
            i, use = jax.random.randint(k[7], (), 0, self.demo["qpos"].shape[0]), U(8, 0, 1) < self.p_demo
            D = {n: v[i] for n, v in self.demo.items()}
            pick = lambda a, b: jp.where(use, a, b)
            qpos, qvel, q_t, c, lifted = pick(D["qpos"], qpos), pick(D["qvel"], qvel), pick(D["q_t"], q_t), pick(D["c"], c), pick(D["lifted"], lifted)
            stage = pick(D["goal"][0], 0.0).astype(jp.int32)
        unit = lambda x: jp.array([jp.cos(x), jp.sin(x)])
        if self.gentle:
            n1, n2 = jax.random.randint(k[9], (), 5, 16), jax.random.randint(k[10], (), 5, 16)
            v1, v2 = unit(U(11, 0, 2 * jp.pi)) * U(12, .02, .06) / n1, unit(U(13, 0, 2 * jp.pi)) * U(14, .02, .06) / n2
            on1, on2, h1, kind = U(15, 0, 1) < .5, U(16, 0, 1) < .5, U(17, .01, .08), jp.array(-1)
        else:
            kind, u = jax.random.randint(k[9], (), 0, 4), unit(U(11, 0, 2 * jp.pi))
            n1, n2, v1, v2, on1, on2, h1 = 10, 10, u * .004, u * .004, kind == 1, kind == 2, jp.array(.03)
        d = self.d0.replace(qpos=qpos, qvel=qvel, ctrl=self._ctrl(q_t, c), qacc_warmstart=jp.zeros_like(self.d0.qacc_warmstart))
        d = mjx.forward(self.mx, d)
        s = dict(d=d, q_t=q_t, c=c, k=z, lifted=lifted, ok=z, free=z, stage=stage, pot=jp.zeros(()), pa=jp.zeros(12), rng=k[18], n1=jp.where(on1, n1, 0), v1=v1, n2=jp.where(on2, n2, 0), v2=v2,
                 h1=h1, started=jp.zeros((), bool), pull_n=z, pull_f=jp.zeros(()), tested=kind != 3, kind=kind, moved=jp.zeros(2))
        s["pot"] = self._potential(s)
        return s, self.obs(s)

    def obs(self, s):
        d = s["d"]
        p, R = self._palm(d)
        _, _, i, b, up, g = self.active(d, s["stage"])
        v = d.qvel[jp.asarray(self.dof)[i] + jp.arange(3)]
        t = d.sensordata[self.ta:self.ta + 6]
        top = self.rest_z - I.GRIP + I.CUP_H * (1 + s["stage"])
        return jp.concatenate([d.qpos[:7], s["q_t"] - d.qpos[:7], s["c"], jp.tanh(t / 5.0), p - jp.array([0.35, -0.2, 0.5]), R[:, 1], R[:, 2], (R.T @ (b - p)) * 5, (R.T @ (g - p)) * 3, (g - b) * 5, up, v,
                               jp.array([s["lifted"].astype(jp.float32), s["k"] * K.DT / I.T_MAX - 0.5, s["stage"] / 2, (g[2] - self.rest_z) * 5, (p[2] - top) * 5]), jp.tanh((b[:2] - g[:2]) / 0.010)])

    def _clear(self, d, b, up):
        """smallest gap between the wall of the active cup and every hand part that is not a fingertip link"""
        flat = lambda v: v - (v @ up)[..., None] * up
        Z = d.geom_xmat[self.far].reshape(-1, 3, 3)[:, :, 2]
        A, D = flat(d.geom_xpos[self.far] - b), flat(Z)
        t = jp.clip(-(A * D).sum(1) / jp.maximum((D ** 2).sum(1), 1e-9), -self.far_size[:, 1], self.far_size[:, 1])
        r = jp.sqrt(((A + t[:, None] * D) ** 2).sum(1) + 1e-12) - self.far_size[:, 0]
        F = d.geom_xpos[self.palm_g] + self.palm_pts @ d.geom_xmat[self.palm_g].reshape(3, 3).T
        return jp.minimum(r.min(), jp.sqrt((flat(F - b) ** 2).sum(1) + 1e-12).min()) - S.BOTTLE_R

    def _potential(self, s):
        d = s["d"]
        p, R = self._palm(d)
        P, U, i, b, up, g = self.active(d, s["stage"])
        t = d.sensordata[self.ta:self.ta + 6]
        R0 = jp.asarray(self.g.R0)
        off = jp.linalg.norm(b - R0 @ jp.asarray(self.g.c) - p)
        reach = (0.7 * jp.exp(-8 * off) + 0.3 * jp.exp(-2 * off)) * (0.5 + 0.5 * jp.clip(0.5 * ((R * R0).sum() - 1), 0, 1))
        clean = jp.clip((self._clear(d, b, up) + 0.0005) / 0.001, 0, 1)
        grip = jp.minimum(jp.tanh(t[0] / 2), jp.tanh(jp.sort(t[1:5])[-2])) * (0.3 + 0.7 * clean)
        held = grip > 0.25
        near, rise = jp.linalg.norm(b[:2] - g[:2]), b[2] - g[2]
        need = g[2] + 0.02 - self.rest_z
        up_share = jp.clip((b[2] - self.rest_z) / need, 0, 1) * (up[2] > 0.7)
        before = reach + grip + held * up_share * (2 + 2 * jp.exp(-6 * near))
        over = s["lifted"] & (near < 0.02) & (up[2] > 0.95) & (rise > -0.004)
        lower = 6 + 0.5 * jp.exp(-near / 0.004) + 0.5 * (1 - jp.clip(rise / 0.05, 0, 1))
        rests = s["lifted"] & (near < I.NEAR) & (jp.abs(rise) < 0.003) & (up[2] > 0.995)
        after = 7.2 + jp.exp(-2 * jp.max(t)) + 0.5 * jp.clip(off / 0.08, 0, 1)
        now = jp.where(over, jp.where(rests, after, lower), before)
        clear = 0.6 * jp.clip((jp.linalg.norm(p - b) - 0.08) / 0.12, 0, 1)            # tower complete: back off
        return jp.where(s["stage"] == 2, 2 * FULL + clear, FULL * s["stage"] + now)

    def step(self, s, a):
        a = jp.clip(a, -1, 1)
        key, k1, k2, k3, k4, k5 = jax.random.split(s["rng"], 6)
        d = s["d"]
        P, U, i, b, up, g = self.active(d, s["stage"])
        h0, p0 = b[2] - self.rest_z, self._palm(d)[0]
        t0 = d.sensordata[self.ta:self.ta + 6].max()
        A1, A2, Ab = int(self.adr[2]), int(self.adr[1]), jp.asarray(self.bod)
        # events
        on = s["started"] | ((s["stage"] == 0) & (h0 > s["h1"]))
        m1 = (on & (s["n1"] > 0) & (s["stage"] == 0) & (jp.linalg.norm(b[:2] - g[:2]) > (0.05 if self.gentle else 0.0))).astype(jp.int32)
        m2 = ((s["stage"] == 1) & (s["n2"] > 0) & (h0 < 0.004) & (t0 < 0.01)).astype(jp.int32)
        d = d.replace(qpos=d.qpos.at[A1:A1 + 2].add(m1 * s["v1"]).at[A2:A2 + 2].add(m2 * s["v2"]))
        n, f, up3 = s["pull_n"], s["pull_f"], (h0 > 0.03) & s["lifted"] & (t0 > 0.3) & (s["stage"] < 2)
        if self.gentle:
            start = up3 & (n == 0) & (jax.random.uniform(k1) < 1 / 75)
            f, n, tested = jp.where(start, jax.random.uniform(k2, minval=3., maxval=10.), f), jp.where(start, jax.random.randint(k3, (), 4, 13), n), s["tested"]
            hit, v = (jax.random.uniform(k4) < 1 / 75) & up3, jp.asarray(self.dof)[i] + jp.arange(3)
            d = d.replace(qvel=d.qvel.at[v].add(hit * jax.random.uniform(k5, (3,), minval=-0.2, maxval=0.2)))
        else:
            start = up3 & ~s["tested"] & (s["stage"] == 1)
            f, n, tested = jp.where(start, 8.0, f), jp.where(start, 8, n), s["tested"] | start
        s = {**s, "d": d, "started": on, "n1": s["n1"] - m1, "n2": s["n2"] - m2, "rng": key, "tested": tested, "pull_f": f, "pull_n": jp.maximum(n - 1, 0),
             "moved": s["moved"] + jp.array([m1 * jp.linalg.norm(s["v1"]), m2 * jp.linalg.norm(s["v2"])])}
        s["pot"] = jp.where(m1 + m2 > 0, self._potential(s), s["pot"])
        # control step
        q_t = jp.clip(s["q_t"] + K.Q_STEP * a[:7], self.lo, self.hi)
        q_t = jp.clip(q_t, d.qpos[:7] - 0.25, d.qpos[:7] + 0.25)
        c = jp.clip(s["c"] + K.C_STEP * a[7:12], 0, K.C_MAX)
        x = jp.zeros_like(d.xfrc_applied).at[Ab[i], 2].set(jp.where(n > 0, -f, 0.0))
        d = d.replace(ctrl=self._ctrl(q_t, c), xfrc_applied=x)
        d = jax.lax.scan(lambda y, _: (mjx.step(self.mx, y), None), d, None, self.sub)[0]
        s.update(d=d, q_t=q_t, c=c, k=s["k"] + 1)
        # stages, as in stack.py
        P, U, i, b, up, g = self.active(d, s["stage"])
        t = d.sensordata[self.ta:self.ta + 6]
        tmax, st = t.max(), s["stage"]
        lifted = s["lifted"] | ((b[2] - self.rest_z > 0.04) & (up[2] > 0.8))
        first, second = self._on(P, U, 0, 2), self._on(P, U, 1, 0)
        free = jp.where((st < 2) & jp.where(st == 0, first, second) & (tmax < 0.05), s["free"] + 1, 0)
        new = jp.where((st >= 1) & ~first, 0, jp.where((st == 2) & ~second, 1, jp.where(free >= 5, st + 1, st)))
        s.update(stage=new, free=jp.where(new != st, 0, free), lifted=lifted & (new == st))
        s["ok"] = jp.where((new == 2) & (tmax < 0.05), s["ok"] + 1, 0)
        bad = ~jp.isfinite(d.qpos).all() | ~jp.isfinite(d.qvel).all()
        fell, success = (U[:, 2].min() < 0.6) | (P[:, 2].min() < S.TABLE_Z - 0.02) | bad, s["ok"] >= 10
        pot = self._potential(s)
        r = 2.0 * (pot - s["pot"]) + 0.01 * pot + 20.0 * success - 8.0 * fell - 0.004 * jp.sum(a ** 2) - 0.02 * jp.maximum(tmax - 12, 0) - 0.05
        if self.gentle:
            speed, carried = jp.linalg.norm(self._palm(d)[0] - p0) / K.DT, (b[2] - self.rest_z > 0.02) & s["lifted"] & (new < 2) & (tmax > 0.05)
            other = 1 - jp.clip((self._clear(d, b, up) + 0.0005) / 0.001, 0, 1)
            r = r - 1.5 * jp.maximum(speed - 0.45, 0) - 0.03 * jp.sum((a - s["pa"]) ** 2) - 0.05 * jp.tanh(t[5]) - 0.04 * jp.maximum(tmax - 7, 0) \
                - carried * (0.06 * (t[0] < 0.3) + 0.10 * other + 0.06 * (1 - jp.clip(t[1:5] / 0.5, 0, 1).mean()))
            s["pa"] = a
        s["pot"] = pot
        return s, self.obs(s), jp.nan_to_num(r), success | fell, s["k"] * K.DT >= I.T_MAX, dict(success=success, fell=fell, lifted=s["lifted"] | (new > 0))


if __name__ == "__main__":
    import time
    from stack_skills import StackSkills
    N = int(os.environ.get("MJX_WORLDS", 64))
    env, t = StackMjx(), I.StackTask()
    st, _ = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), N))
    step = jax.jit(jax.vmap(env.step))
    t.reset(3); sk = StackSkills(t); worst = 0
    for i in range(400):
        a, look = sk.act(), i % 15 == 0
        if look:
            D = lambda x: jp.broadcast_to(jp.asarray(x), (N,) + np.shape(x))
            s = {**st, "q_t": D(t.q_t), "c": D(t.c), "k": D(np.int32(t.k)), "lifted": D(bool(t.lifted)), "stage": D(np.int32(t.stage)), "free": D(np.int32(t.free)), "n1": D(np.int32(0)), "n2": D(np.int32(0)), "tested": D(True)}
            s["d"] = st["d"].replace(qpos=D(t.d.qpos).astype(jp.float32), qvel=D(t.d.qvel).astype(jp.float32), qacc_warmstart=D(t.d.qacc_warmstart).astype(jp.float32), ctrl=D(t.d.ctrl).astype(jp.float32))
            s2, o2, r, *_ = step(s, D(a.astype(np.float32)))
        o, done, inf = t.step(a)
        if look:
            e = np.abs(np.array(o2[0]) - o); worst = max(worst, e.max())
            print(i, sk.phase, "stage", t.stage, int(s2["stage"][0]), "observation error", round(float(e.max()), 4), "at", int(e.argmax()), "score", round(float(s2["pot"][0]), 2), flush=True)
        if done:
            break
    t1 = time.time()
    for _ in range(20):
        s2, *_ = step(s2, jp.zeros((N, 12)))
    jax.block_until_ready(s2["pot"]); print("largest error", worst, "control steps per second", round(20 * N / (time.time() - t1)))
