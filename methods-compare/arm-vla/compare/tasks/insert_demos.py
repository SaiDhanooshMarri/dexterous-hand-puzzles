"""Demonstrations of the hand-written insertion controller for PPO and imitation, with the skill each step belongs to.

    python insert_demos.py 240 --workers 4        writes insert_demos.npz; seeds from 110000 on, used for nothing else

A third of the episodes is plain, the others have training-style events. Three of four carry execution noise on the arm; the stored actions stay clean.
Only successful episodes with a clean fingertip hold are kept.
"""
import argparse
from multiprocessing import get_context

import numpy as np


class RandomEvents:
    """CPU twin of the training events in insert_mjx.py; call once before every task.step."""

    def __init__(self, t, rng):
        a, b = rng.uniform(0, 2 * np.pi, 2)
        self.t, self.rng, self.on, self.pn, self.pf = t, rng, False, 0, 0.0
        self.n1 = int(rng.integers(5, 16))
        self.v1 = np.array([np.cos(a), np.sin(a)]) * rng.uniform(.02, .06) / self.n1
        self.v2 = np.array([np.cos(b), np.sin(b)]) * rng.uniform(.001, .004) / 10
        self.n1, self.n2, self.h1 = self.n1 * (rng.random() < .5), 10 * (rng.random() < .5), rng.uniform(.01, .06)

    def __call__(self):
        t, h = self.t, self.t.height()
        self.on = self.on or h > self.h1
        if self.on and (self.n1 > 0 or self.n2 > 0):
            if self.n1 > 0:
                t.hole_xy = t.hole_xy + self.v1; self.n1 -= 1
            if self.n2 > 0:
                t.hole_xy = t.hole_xy + self.v2; t.err = t.err - np.r_[self.v2, 0]; self.n2 -= 1
            t.place_block()
        if self.pn == 0 and h > .03 and self.rng.random() < 1 / 75:
            self.pn, self.pf = int(self.rng.integers(4, 13)), self.rng.uniform(3, 10)
        t.d.xfrc_applied[t.bb] = 0
        if self.pn > 0:
            self.pn -= 1
            t.d.xfrc_applied[t.bb, 2] = -self.pf


def snapshot(t):
    return (t.d.qpos.copy(), t.d.qvel.copy(), t.q_t.copy(), t.c.copy(), np.r_[t.hole_xy, t.hole_yaw, t.err, t.clock], t.lifted)


def ep(seed):
    global T
    import warnings; warnings.filterwarnings("ignore")
    from insert import Events, InsertTask
    from insert_planner import SKILL_OF
    from insert_skills import InsertSkills
    if "T" not in globals():
        T = InsertTask()
    t, rng = T, np.random.default_rng(seed)
    o = t.reset(seed)
    sk, ev = InsertSkills(t), Events(t) if seed % 3 == 0 else RandomEvents(t, rng)
    amp = (0.0, 0.03, 0.06, 0.03)[seed // 3 % 4]
    O, A, X, L, C, done = [], [], [], [], [], False
    while not done:
        ph = sk.phase
        a = np.clip(sk.act(), -1, 1)
        O.append(o); A.append(a); X.append(snapshot(t)); L.append(("fetch", "insert", "let_go").index(SKILL_OF[ph]))
        ev()
        o, done, i = t.step(a + amp * rng.normal(size=12) * (np.arange(12) < 7))
        if t.height() > 0.02:
            C.append(t.contacts() > 0.3)
    t.d.xfrc_applied[:] = 0
    C = np.array(C) if C else np.zeros((1, 8), bool)
    clean = C[:, 0].mean() > 0.9 and C[:, 5:7].any(1).mean() < 0.1
    return seed, bool(i["success"]), bool(clean), O, A, X, L


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("n", type=int); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--first", type=int, default=110000)
    B = ap.parse_args()
    R, tried, s = [], 0, B.first
    with get_context("spawn").Pool(B.workers) as p:
        while len(R) < B.n and tried < 3 * B.n:
            k = max(8, min(B.n - len(R) + 8, 80))
            for r in p.imap(ep, range(s, s + k)):
                tried += 1
                if r[1] and r[2]:
                    R.append(r)
                else:
                    print("left out", r[:3], flush=True)
            s += k; print("kept", len(R), "of", tried, flush=True)
    R = R[:B.n]
    X = [x for r in R for x in r[5][::3]]
    np.savez_compressed("insert_demos.npz", obs=np.concatenate([r[3] for r in R]), act=np.concatenate([r[4] for r in R]), skill=np.concatenate([r[6] for r in R]), seeds=[r[0] for r in R],
                        **{"s_" + k: np.array([x[i] for x in X], np.float32 if k != "lifted" else bool) for i, k in enumerate(("qpos", "qvel", "q_t", "c", "goal", "lifted"))})
    print(f"RESULT kept {len(R)} of {tried} episodes, {sum(len(r[3]) for r in R)} steps, {len(X)} start states")
