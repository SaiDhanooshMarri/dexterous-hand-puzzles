"""Model predictive control on the pouring task: the MPPI loop of insert_mpc.py with a potential that rolls the water model forward.

The amount of water in the jug is not told to the controller, so the plan assumes the middle of the range minus what has left the jug.

    python pour_mpc.py tune OUT.jsonl WORKERS HOURS      random search on tuning seeds 0-39

Concepts used: model predictive path integral control; planning on a nominal model with state feedback.
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import insert_mpc
from registry import read
import pour as I
from station import TABLE_Z, BOTTLE_H

SETTINGS = dict(samples=48, horizon=20, knots=5, every=4, sigma=0.3, lam=0.05, high=20.0, fine=3.0)
CHOSEN = Path(__file__).resolve().with_name("pour_mpc.json")
if CHOSEN.exists():
    SETTINGS.update(json.loads(CHOSEN.read_text()))


class MPC(insert_mpc.MPC):
    settings = SETTINGS

    def target(self):
        return (self.t.poses.cup(),)

    def potential(self, pp, R, b, quat, t, cup):
        q, g, T = self.p, self.t.g, self.t
        w, x, y, z = np.moveaxis(quat, -1, 0)
        ax = np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
        up, n = ax[..., 2], np.sqrt(ax[..., 0] ** 2 + ax[..., 1] ** 2 + 1e-12)
        th, u = np.arctan2(n, up), ax[..., :2] / n[..., None]
        lip = b + ax * (BOTTLE_H / 2) + np.concatenate([u * np.cos(th)[..., None], -np.sin(th)[..., None]], -1) * I.R_IN
        fall = np.maximum(lip[..., 2] - TABLE_Z - I.CUP_H, 0)
        aim = np.linalg.norm(lip[..., :2] + u * (I.V_JET * np.sqrt(2 * fall / 9.81))[..., None] - cup, axis=-1)
        share = np.clip((I.CUP_IN - aim) / 0.008 + 0.5, 0, 1) * (lip[..., 2] > TABLE_Z + I.CUP_H - 0.002)
        N, H = b.shape[:2]
        V, Q = np.full(N, np.mean(I.FILL) - T.got - T.spilled), np.full(N, T.q)
        got, spilled, G, L = np.full(N, T.got), np.full(N, T.spilled), np.zeros((N, H)), np.zeros((N, H))
        for k in range(H):
            Q = I.flow(V, Q, th[:, k]); dv = Q * I.DT
            V, got, spilled = V - dv, got + share[:, k] * dv, spilled + (1 - share[:, k]) * dv
            G[:, k], L[:, k] = got, spilled
        h, need = b[..., 2] - T.rest_z, T.want - G
        off = np.linalg.norm(b + ax * I.GRIP - np.einsum("...ij,j->...i", R, g.c) - pp, axis=-1)
        turn = np.clip(0.5 * ((R * g.R0).sum((-1, -2)) - 1), 0, 1)
        reach = np.exp(-8 * off) * (1.0 if T.lifted else 0.5 + 0.5 * turn)
        grip = np.minimum(np.tanh(t[..., 0] / 2), np.tanh(np.sort(t[..., 1:5], -1)[..., -2]))
        before = reach + grip + (grip > 0.25) * np.clip(h / 0.06, 0, 1) * (2 + np.exp(-5 * np.linalg.norm(lip[..., :2] - cup, axis=-1)) + np.exp(-aim / 0.03) * (0.5 + 1.5 * np.clip(th / 1.3, 0, 1))) - q["high"] * np.clip(h - 0.13, 0, 0.5)
        back = np.linalg.norm(b[..., :2] - T.home, axis=-1)
        rests = T.lifted & (np.abs(h) < 0.004) & (up > 0.995) & (back < I.MAT)
        carry = reach + grip + 1.5 * np.clip(1 - th / 1.3, 0, 1) + 2 * np.exp(-6 * back) + 0.5 * q["fine"] * np.exp(-back / 0.03) * (up > 0.97) * (1 - np.clip(h / 0.08, 0, 1))
        after = 5.7 + 0.5 * q["fine"] + 1.5 * np.exp(-2 * t.max(-1)) + 0.5 * np.clip(off / 0.08, 0, 1)
        return 8 * np.clip(G / T.want, 0, 1) + np.where(need < 4, 1 + np.where(rests, after, carry), before) - 0.1 * np.minimum(L, 60) - 0.1 * np.clip(-need - 3, 0, 60) - 4.0 * ((up < 0.5) & (h < 0))


def trial(job):
    global T
    import warnings; warnings.filterwarnings("ignore")
    if "T" not in globals():
        T = I.PourTask()
    seed, kw = job
    T.reset(seed); T.pull = 0.0; c, done, t0 = MPC(T, seed=seed, **kw), False, time.time()
    while not done:
        _, done, i = T.step(c.act())
    return dict(seed=seed, success=i["success"], got=round(float(i["got"]), 1), want=round(i["want"], 1), spilled=round(float(i["spilled"]), 1), max_h=round(i["max_h"], 3), off_mm=round(abs(float(i["miss"])), 1), fell=i["fell"], t=round(i["t"], 1), lifted=bool(T.lifted),
                wall=round(time.time() - t0), set=kw)


if __name__ == "__main__":
    out, W, hours, rng, t0 = sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), np.random.default_rng(0), time.time()
    old = read(out) if Path(out).exists() else []             # continue after a stop: same order of settings, time already used counts
    t0 -= sum(r["wall"] for r in old) / W
    pick = lambda: dict(samples=int(rng.choice([32, 48, 64])), horizon=int(rng.choice([15, 20, 25])), sigma=float(rng.choice([.15, .2, .3, .45])), lam=float(rng.choice([.02, .05, .12])),
                        fine=float(rng.choice([1, 3, 6])), high=float(rng.choice([10, 20, 40])))
    with get_context("spawn").Pool(W) as p:
        while time.time() - t0 < hours * 3600:
            kw = pick()
            seen = {r["seed"] for r in old if r["set"] == kw}
            for r in p.imap_unordered(trial, [(int(s), kw) for s in range(W) if s not in seen]):
                open(out, "a").write(json.dumps(r) + "\n"); print(r, flush=True)
