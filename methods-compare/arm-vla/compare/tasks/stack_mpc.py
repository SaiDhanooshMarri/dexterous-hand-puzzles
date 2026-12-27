"""Model predictive control on the stacking task: the MPPI loop of insert_mpc.py with a potential for cups on a tower.

    python stack_mpc.py tune OUT.jsonl WORKERS HOURS      random search on tuning seeds 0-39

Concepts used: model predictive path integral control.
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
from stack import NEAR, StackTask

SETTINGS = dict(samples=48, horizon=20, knots=5, every=4, sigma=0.3, lam=0.05, high=20.0, fine=3.0)
CHOSEN = Path(__file__).resolve().with_name("stack_mpc.json")
if CHOSEN.exists():
    SETTINGS.update(json.loads(CHOSEN.read_text()))


class MPC(insert_mpc.MPC):
    settings = SETTINGS

    def target(self):
        t = self.t
        return np.array([*t.goal, t.goal_z]), t.stage

    def potential(self, pp, R, b, quat, t, goal, stage):
        q, g, z0 = self.p, self.t.g, self.t.rest_z
        w, x, y, z = np.moveaxis(quat, -1, 0)
        up = 1 - 2 * (x * x + y * y)
        off = np.linalg.norm(b - g.R0 @ g.c - pp, axis=-1)
        near, rise = np.linalg.norm(b[..., :2] - goal[:2], axis=-1), b[..., 2] - goal[2]
        if stage == 2:                                                        # done: hands off
            return 10 + 2 * np.clip(off / 0.15, 0, 1) + 2 * np.exp(-2 * t.max(-1)) + 4 * (np.abs(rise) < 0.004) + up
        reach = np.exp(-8 * off) * (0.5 + 0.5 * np.clip(0.5 * ((R * g.R0).sum((-1, -2)) - 1), 0, 1))
        grip = np.minimum(np.tanh(t[..., 0] / 2), np.tanh(np.sort(t[..., 1:5], -1)[..., -2]))
        h, need = b[..., 2] - z0, goal[2] + 0.025 - z0
        lifted = self.t.lifted | ((h > 0.04) & (up > 0.8))
        before = reach + grip + (grip > 0.25) * np.clip(h / need, 0, 1) * (up > 0.7) * (2 + 3 * np.exp(-6 * near)) - q["high"] * np.clip(h - need - 0.05, 0, 0.5)
        above = lifted & (near < 0.02) & (up > 0.95) & (rise > -0.004)
        lower = 6 + q["fine"] * 0.5 * np.exp(-near / 0.004) + 1.5 * (1 - np.clip(rise / 0.05, 0, 1))
        rests = lifted & (near < NEAR) & (np.abs(rise) < 0.003) & (up > 0.995)
        after = 8.5 + 0.5 * q["fine"] + np.exp(-2 * t.max(-1)) + np.clip(off / 0.08, 0, 1)
        return np.where(above, np.where(rests, after, lower), before) - 4.0 * (up < 0.6) + 0.5 * up


def trial(job):
    global T
    import warnings; warnings.filterwarnings("ignore")
    if "T" not in globals():
        T = StackTask()
    seed, kw = job
    T.reset(seed); c, done, t0 = MPC(T, seed=seed, **kw), False, time.time()
    while not done:
        _, done, i = T.step(c.act())
    return dict(seed=seed, success=i["success"], tower=i["tower"], max_h=round(i["max_h"], 3), off_mm=round(1000 * i["off1"], 1), fell=i["fell"], t=round(i["t"], 1), lifted=bool(i["max_h"] > 0.04), wall=round(time.time() - t0), set=kw)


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
