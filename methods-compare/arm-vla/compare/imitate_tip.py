"""Imitation for the fingertip grasp: cloning of demos_tip.npz, then DAgger with the fingertip controller as the teacher.
Network, optimiser and schedule are those of imitate.py; the practice episodes contain the same kinds of random events as the
PPO training in mjx_env_tip2.py (moved coaster, moved bottle, pulls), so both learned methods had the same chance to see them.

    python imitate_tip.py --out runs/imitation_tip --iters 8 --eps 160 --workers 3        restartable

Practice seeds 30000+, validation seeds 61000+. Concepts used: behaviour cloning; dataset aggregation (DAgger).
"""
import argparse, json, os, pickle, time
from multiprocessing import get_context

import numpy as np

from imitate import forward, train


class RandomEvents:
    """CPU twin of the training events: call once before every task.step."""

    def __init__(self, t, rng):
        a, b = rng.uniform(0, 2 * np.pi, 2)
        self.t, self.bid = t, t.bb
        self.gn, self.bn = int(rng.integers(4, 16)) * (rng.random() < .5), int(rng.integers(3, 11)) * (rng.random() < .6)
        self.gv = rng.uniform(.02, .08) / max(self.gn, 1) * np.array([np.cos(a), np.sin(a)])
        self.bv = rng.uniform(.02, .07) / max(self.bn, 1) * np.array([np.cos(b), np.sin(b)])
        self.gh, self.bk, self.on = rng.uniform(.01, .06), int(rng.integers(0, 13)), False
        self.pn, self.pf, self.rng = 0, 0.0, rng

    def __call__(self):
        t = self.t
        h = t.bottle()[0][2] - t.rest_z
        self.on = self.on or h > self.gh
        if self.on and self.gn > 0:
            self.gn -= 1
            t.goal = t.goal + self.gv
            t.m.geom_pos[t.m.geom("coaster").id, :2] = t.goal
        if t.k >= self.bk and self.bn > 0 and h < .004 and not t.lifted and t.touch().max() < .01:
            self.bn -= 1
            t.d.qpos[t.jb:t.jb + 2] += self.bv
        if self.pn == 0 and h > .03 and self.rng.random() < 1 / 75:
            self.pn, self.pf = int(self.rng.integers(4, 16)), self.rng.uniform(5, 25)
        t.d.xfrc_applied[self.bid] = 0
        if self.pn > 0:
            self.pn -= 1
            t.d.xfrc_applied[self.bid, 2] = -self.pf


def episode(job):
    """beta: share of steps the controller drives; label: record the controller's action for every visited state."""
    global T
    import warnings; warnings.filterwarnings("ignore")
    from agentic import Disturb
    from skills_tip import TipSkills, TipTask
    if "T" not in globals():
        T = TipTask()
    seed, P, beta, label, test = job
    t, rng = T, np.random.default_rng(seed + 7)
    o = t.reset(seed)
    ev = Disturb(t, test, seed) if test else RandomEvents(t, rng)
    sk = TipSkills(t) if label else None
    O, A, done, mine, hold = [], [], False, True, 0
    while not done:
        if hold == 0:
            mine, hold = rng.random() >= beta, 10
        hold -= 1
        e = sk.act() if label else None
        a = forward(P, o) if mine else e
        if label:
            O.append(o); A.append(np.clip(e, -1, 1))
        ev()
        o, done, i = t.step(a)
    return bool(i["success"]), np.array(O, np.float32), np.array(A, np.float32), test


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="runs/imitation_tip"); ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--eps", type=int, default=160); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--eval", type=int, default=16); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    ck, tests = f"{a.out}/ckpt.pkl", ("none", "goal", "bottle", "slip")
    if os.path.exists(ck):
        c = pickle.load(open(ck, "rb")); print("resumed at iteration", c["it"])
    else:
        z = np.load("demos_tip.npz"); c = dict(O=z["obs"].astype(np.float32), A=np.clip(z["act"], -1, 1).astype(np.float32), P=None, it=0, best=-1.0)
    with get_context("spawn").Pool(a.workers) as pool:
        while c["it"] <= a.iters:
            t0 = time.time(); it = c["it"]
            if it:
                R = pool.map(episode, [(30000 + 1000 * it + k, c["P"], max(0.0, 0.5 - 0.15 * it), True, None) for k in range(a.eps)], chunksize=2)
                c["O"] = np.concatenate([c["O"]] + [r[1] for r in R]); c["A"] = np.concatenate([c["A"]] + [r[2] for r in R])
            c["P"], l = train(c["O"], c["A"], c["P"], a.steps, it)
            E = pool.map(episode, [(61000 + k, c["P"], 0.0, False, q) for q in tests for k in range(a.eval)], chunksize=2)
            v = float(np.mean([e[0] for e in E]))
            rec = dict(it=it, n=len(c["O"]), loss=round(l, 4), val=round(v, 3), **{"val_" + q: round(float(np.mean([e[0] for e in E if e[3] == q])), 3) for q in tests}, s=round(time.time() - t0))
            print(json.dumps(rec), flush=True); open(f"{a.out}/log.jsonl", "a").write(json.dumps(rec) + "\n")
            if v >= c["best"]:
                c["best"] = v; pickle.dump(c["P"], open(f"{a.out}/best.pkl", "wb"))
            c["it"] = it + 1
            pickle.dump(c, open(ck + ".tmp", "wb")); os.replace(ck + ".tmp", ck)
    print("training complete best", c["best"])
