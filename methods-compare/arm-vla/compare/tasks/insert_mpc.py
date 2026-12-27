"""Model predictive control on the insertion task: the MPPI loop of ../mpc.py with a potential for this task.

The rollouts use a copy of the simulator in which the hole is where the report says it is (the controller does not know the
error of the report), so contact with the real block and the plan can disagree by up to 3 mm, or 6 mm after a blind knock.
Real contacts still reach the plan through the measured state at every replanning.

    python insert_mpc.py tune OUT.jsonl WORKERS HOURS      random search on tuning seeds 0-39
    python insert_mpc.py 0 4                               tuning seeds 0-3 with SETTINGS

Concepts used: model predictive path integral control; planning on a nominal model with state feedback.
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
from mujoco import rollout

from insert import S, BLOCK_H, InsertTask, wrap4
from registry import read
from task import C_MAX, C_STEP, Q_STEP, SUB

SETTINGS = dict(samples=48, horizon=20, knots=5, every=4, sigma=0.3, lam=0.05, high=20.0, fine=3.0)
CHOSEN = Path(__file__).resolve().with_name("insert_mpc.json")          # result of the tuning, written by choose.py
if CHOSEN.exists():
    SETTINGS.update(json.loads(CHOSEN.read_text()))


def _closure(g, c):
    """Grasp.targets for any leading axes: (..., 5) closures -> (..., 20) joint targets"""
    c = np.repeat(c, 4, -1)
    return np.where(c < 0.7, g.q_open + (g.q_touch - g.q_open) * c / 0.7, g.q_touch + (g.q_squeeze - g.q_touch) * (c - 0.7) / 0.3)


class MPC:
    settings = SETTINGS

    def __init__(self, task, seed=0, threads=1, **kw):
        self.t, self.p = task, {**self.settings, **kw}
        self.model = task.m.__copy__()
        self.datas = [mujoco.MjData(self.model) for _ in range(threads)]
        self.rng, m = np.random.default_rng(seed), task.m
        self.adr = {k: m.sensor(k).adr[0] for k in ("palm_p", "palm_x", "palm_y", "palm_z")}
        self.ns = mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        H, K = self.p["horizon"], self.p["knots"]
        self.W = np.maximum(0, 1 - np.abs(np.linspace(0, K - 1, H)[:, None] - np.arange(K)))
        self.mu, self.plan, self.i = np.zeros((K, 12)), None, 0

    def target(self):
        """goal of the plan; the block of the copied simulator is moved to where the report says it is"""
        goal, yaw = self.t.poses.hole()
        i = self.model.body("block").id
        self.model.body_pos[i], self.model.body_quat[i] = [*goal, S.TABLE_Z], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        return goal, yaw

    def potential(self, pp, R, b, quat, t, goal, yaw):
        q, g = self.p, self.t.g
        w, x, y, z = np.moveaxis(quat, -1, 0)
        up = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
        turn = np.abs(wrap4(yaw - np.arctan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))))
        h, e = b[..., 2] - self.t.rest_z, b - up * S.BOTTLE_H / 2 - [0, 0, S.TABLE_Z]
        off = np.linalg.norm(b - g.R0 @ g.c - pp, axis=-1)
        reach = np.exp(-8 * off) * (0.5 + 0.5 * np.clip(0.5 * ((R * g.R0).sum((-1, -2)) - 1), 0, 1))
        grip = np.minimum(np.tanh(t[..., 0] / 2), np.tanh(np.sort(t[..., 1:5], -1)[..., -2]))
        near = np.linalg.norm(e[..., :2] - goal, axis=-1)
        lifted = self.t.lifted | ((h > 0.04) & (up[..., 2] > 0.8))
        before = reach + grip + (grip > 0.25) * np.clip(h / 0.05, 0, 1) * (up[..., 2] > 0.7) * (2 + 3 * np.exp(-6 * near)) - q["high"] * np.clip(h - 0.08, 0, 0.5)
        above = lifted & (near < 0.02) & (up[..., 2] > 0.9)
        insert = 6 + q["fine"] * (0.5 * np.exp(-near / 0.004) + 0.3 * np.exp(-turn / 0.05)) + 0.4 * (1 - np.clip((e[..., 2] - BLOCK_H) / 0.04, 0, 1)) + 2 * np.clip((BLOCK_H - e[..., 2]) / BLOCK_H, 0, 1)
        after = 9 + q["fine"] + np.exp(-2 * t.max(-1)) + np.clip(off / 0.08, 0, 1)
        seated = lifted & (near < 0.012) & (h < 0.004) & (up[..., 2] > 0.99)
        return np.where(above, np.where(seated, after, insert), before) - 4.0 * (up[..., 2] < 0.6) + 0.5 * up[..., 2]

    def act(self, obs=None):
        if self.i % self.p["every"] == 0:
            self.replan()
        a = self.plan[self.i % self.p["every"]]
        self.i += 1
        return a

    def replan(self):
        t, q, m = self.t, self.p, self.model
        N, H, K = q["samples"], q["horizon"], q["knots"]
        aim = self.target()
        kx = np.minimum(np.arange(K) + q["every"] / (H / (K - 1)), K - 1)
        lo = np.floor(kx).astype(int); hi = np.minimum(lo + 1, K - 1); w = (kx - lo)[:, None]
        self.mu = (1 - w) * self.mu[lo] + w * self.mu[hi]
        eps = self.rng.normal(size=(N, K, 12)) * np.r_[np.full(7, q["sigma"]), np.full(5, 0.6)] * self.rng.choice([0.2, 0.5, 1.0], (N, 1, 1))
        eps[0] = 0
        eps[1:N // 4, :, 7:] = eps[1:N // 4, :, 7:8]
        kn = np.clip(self.mu + eps, -1, 1)
        A = np.einsum("hk,nka->nha", self.W, kn)
        qt = np.clip(t.q_t + Q_STEP * np.cumsum(A[..., :7], 1), t.lo, t.hi)
        c = np.clip(t.c + C_STEP * np.cumsum(A[..., 7:], 1), 0, C_MAX)
        ctrl = np.concatenate([qt, np.clip(_closure(t.g, c), t.flo, t.fhi)], -1).repeat(SUB, 1)
        s0 = np.zeros(self.ns)
        mujoco.mj_getState(t.m, t.d, s0, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        st, sd = rollout.rollout(m, self.datas, np.tile(s0, (N, 1)), ctrl)
        st, sd = st[:, SUB - 1::SUB], sd[:, SUB - 1::SUB]
        g = lambda k: sd[..., self.adr[k]:self.adr[k] + 3]
        R = np.stack([g("palm_x"), g("palm_y"), g("palm_z")], -1)
        Q = st[..., 1 + t.jb:1 + t.jb + 7]
        P = np.nan_to_num(self.potential(g("palm_p"), R, Q[..., :3], Q[..., 3:], sd[..., t.touch_adr:t.touch_adr + 6], *aim), nan=-10.0)
        J = P.mean(1) + P[:, -1] - 0.01 * (A ** 2).sum(-1).mean(1)
        w = np.exp((J - J.max()) / q["lam"]); w /= w.sum()
        self.mu = np.einsum("n,nka->ka", w, kn)
        self.plan = np.einsum("hk,ka->ha", self.W, self.mu)[: q["every"]]


def trial(job):
    global T
    import warnings; warnings.filterwarnings("ignore")
    if "T" not in globals():
        T = InsertTask()
    seed, kw = job
    T.reset(seed); c, done, t0, P = MPC(T, seed=seed, **kw), False, time.time(), []
    while not done:
        a = c.act(); _, done, i = T.step(a)
    return dict(seed=seed, success=i["success"], max_h=round(i["max_h"], 3), h=round(i["h"], 3), off_mm=round(i["goal_err"] * 1000, 1), fell=i["fell"], t=round(i["t"], 1), lifted=bool(T.lifted), wall=round(time.time() - t0), set=kw)


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        out, W, hours, rng, t0 = sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), np.random.default_rng(0), time.time()
        old = read(out) if Path(out).exists() else []             # continue after a stop: same order of settings, time already used counts
        t0 -= sum(r["wall"] for r in old) / W
        pick = lambda: dict(samples=int(rng.choice([32, 48, 64])), horizon=int(rng.choice([15, 20, 25])), sigma=float(rng.choice([.15, .2, .3, .45])), lam=float(rng.choice([.02, .05, .12])),
                            fine=float(rng.choice([1, 3, 6])), high=float(rng.choice([10, 20, 40])))
        with get_context("spawn").Pool(W) as p:
            while time.time() - t0 < hours * 3600:
                kw = pick()
                seen = {r["seed"] for r in old if r["set"] == kw}
                for r in p.imap_unordered(trial, [(int(s), kw) for s in range(W) if s not in seen]):       # the same starts for every setting
                    open(out, "a").write(json.dumps(r) + "\n")
                    print(r, flush=True)
    else:
        for s in range(int(sys.argv[1]), int(sys.argv[2])):
            print(trial((s, {})), flush=True)
