"""Model predictive control: MPPI on the real simulator model. Every 0.12 s it rolls out many action sequences
(cubic-ish knots), scores them with the same task progress the RL reward uses, and executes the start of the best mix.
No training; all the work happens at run time.

Concepts used: model predictive path integral control; predictive sampling with warm-started knots; parallel rollouts.
"""
from __future__ import annotations

import os
import sys
import time

import mujoco
import numpy as np
from mujoco import rollout

import station as S
from task import C_MAX, C_STEP, DT, Q_STEP, SUB, Task, finger_targets


def potential(pp, px, py, pz, b, up, t, goal, lifted, rest_z):
    """Numpy twin of MjxTask._potential, vectorised over the leading axes."""
    h = b[..., 2] - rest_z
    f = -pz
    tgt = b - py * (S.BOTTLE_R + 0.028) - f * 0.018 + np.array([0, 0, 0.012])
    dist = np.linalg.norm(tgt - pp, axis=-1)
    reach = np.exp(-8 * dist) * (0.5 + 0.5 * np.clip(px[..., 2], 0, 1))
    grip = np.minimum(np.tanh(np.maximum(t[..., 0], t[..., 5]) / 2), np.tanh(np.sort(t[..., 1:5], -1)[..., -2] / 2))
    near = np.linalg.norm(b[..., :2] - goal, axis=-1)
    held = grip > 0.2
    before = reach + grip + held * np.clip(h / 0.06, 0, 1) * (up > 0.7) * (2 + 3 * np.exp(-6 * near))
    stand = (near < 0.03) & (np.abs(h) < 0.006) & (up > 0.99)
    after = 7 + np.exp(-4 * t.max(-1)) + np.clip(dist / 0.08, 0, 1)
    lower = 6 + 1 - np.clip(h / 0.08, 0, 1)
    lifted = lifted | ((h > 0.04) & (up > 0.8))
    placing = lifted & (near < 0.03) & (up > 0.9)
    return np.where(placing, np.where(stand, after, lower), before) - 4.0 * (up < 0.6) + 0.5 * up


class MPC:
    def __init__(self, task: Task, samples=128, horizon=20, knots=5, threads=None, every=3, sigma=0.45, lam=0.12, seed=0):
        self.t, self.N, self.H, self.K, self.every, self.sig, self.lam = task, samples, horizon, knots, every, sigma, lam
        self.nth = threads or max(1, (os.cpu_count() or 2) - 2)
        self.datas = [mujoco.MjData(task.m) for _ in range(self.nth)]
        self.rng = np.random.default_rng(seed)
        m = task.m
        self.adr = {k: m.sensor(k).adr[0] for k in ("palm_p", "palm_x", "palm_y", "palm_z")}
        self.ns = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        x = np.linspace(0, knots - 1, horizon)
        self.W = np.maximum(0, 1 - np.abs(x[:, None] - np.arange(knots)))           # linear interpolation of the knots
        self.reset()

    def reset(self):
        self.mu, self.plan, self.i = np.zeros((self.K, 12)), None, 0

    def act(self):
        if self.i % self.every == 0:
            self.replan()
        a = self.plan[self.i % self.every]
        self.i += 1
        return a

    def replan(self):
        t, N, H = self.t, self.N, self.H
        shift = self.every / (H / (self.K - 1))
        kx = np.minimum(np.arange(self.K) + shift, self.K - 1)
        lo = np.floor(kx).astype(int); hi = np.minimum(lo + 1, self.K - 1); w = (kx - lo)[:, None]
        self.mu = (1 - w) * self.mu[lo] + w * self.mu[hi]
        sc = np.r_[np.full(7, self.sig), np.full(5, 0.6)] * self.rng.choice([0.25, 0.6, 1.0], (N, 1, 1))
        eps = self.rng.normal(size=(N, self.K, 12)) * sc
        eps[0] = 0
        half = N // 4                                                       # a quarter moves all fingers together
        eps[1:half, :, 7:] = eps[1:half, :, 7:8]
        kn = np.clip(self.mu + eps, -1, 1)
        A = np.einsum("hk,nka->nha", self.W, kn)                            # (N,H,12)
        q = np.clip(t.q_t + Q_STEP * np.cumsum(A[..., :7], 1), t.lo, t.hi)
        c = np.clip(t.c + C_STEP * np.cumsum(A[..., 7:], 1), 0, C_MAX)
        f = np.moveaxis(finger_targets(np.moveaxis(c, -1, 0)[:, None], _NP), 0, -1)
        ctrl = np.concatenate([q, np.clip(f, t.flo, t.fhi)], -1).repeat(SUB, 1)
        s0 = np.zeros(self.ns)
        mujoco.mj_getState(t.m, t.d, s0, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        st, sd = rollout.rollout(t.m, self.datas, np.tile(s0, (N, 1)), ctrl)
        st, sd = st[:, SUB - 1::SUB], sd[:, SUB - 1::SUB]
        g = lambda k: sd[..., self.adr[k]:self.adr[k] + 3]
        Q = st[..., 1 + t.jb:1 + t.jb + 7]
        up = 1 - 2 * (Q[..., 4] ** 2 + Q[..., 5] ** 2)
        P = potential(g("palm_p"), g("palm_x"), g("palm_y"), g("palm_z"), Q[..., :3], up, sd[..., t.touch_adr:t.touch_adr + 6], t.goal, t.lifted, t.rest_z)
        P = np.nan_to_num(P, nan=-10.0)
        J = P.mean(1) + 1.0 * P[:, -1] - 0.01 * (A ** 2).sum(-1).mean(1)
        w = np.exp((J - J.max()) / self.lam); w /= w.sum()
        self.mu = np.einsum("n,nka->ka", w, kn)
        self.plan = np.einsum("hk,ka->ha", self.W, self.mu)[: self.every]


class _NP:
    """finger_targets for batched closures: stacks along the joint axis."""
    asarray, minimum = staticmethod(lambda x: np.asarray(x).reshape(-1, 1, 1) if np.ndim(x) == 1 else x), staticmethod(np.minimum)
    concatenate = staticmethod(lambda L: np.concatenate(L, 0))


if __name__ == "__main__":
    n0, n1 = int(sys.argv[1]), int(sys.argv[2])
    t = Task(); ok = 0
    for s in range(n0, n1):
        t.reset(s); c = MPC(t, seed=s); done, t0 = False, time.time()
        while not done:
            _, done, i = t.step(c.act())
        ok += i["success"]
        print(s, "OK" if i["success"] else "fail", f"t={i['t']:.1f} maxh={i['max_h']:.3f} goal_err={i['goal_err']:.3f} up={i['up']:.2f} touch={np.round(t.touch(), 1)} wall={time.time() - t0:.0f}s", flush=True)
    print(f"RESULT mpc {ok}/{n1 - n0}")
