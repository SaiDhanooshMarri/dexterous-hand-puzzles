"""Random search for the hand-written pouring controller, tuning seeds 0-39 only.

    python pour_tune.py OUT.jsonl WORKERS HOURS

Every setting is run on the same 12 starts (3 per test); settings are drawn around the best one so far half of the time.
"""
import json
import sys
import time
from multiprocessing import get_context

import numpy as np

from pour_skills import PAR, trial

RANGE = dict(hold=(1.05, 1.25), firm=(0.0, 0.2), w_flow=(.3, .9), gain=(.006, .03), rate=(.6, 1.8), q_max=(35, 90), q_min=(6, 22), ahead=(.3, .7), stop=(0, 5), up=(1.4, 3.0), yaw=(15, 38), clear=(.02, .05),
             v_pour=(.06, .25), v_lift=(.15, .30), v_carry=(.25, .45))


def job(j):
    global T
    import warnings; warnings.filterwarnings("ignore")
    from pour import PourTask
    if "T" not in globals():
        T = PourTask()
    n, kw, seed, kind = j
    i = trial(T, seed, kind, **kw)
    return n, dict(seed=seed, kind=kind, ok=bool(i["success"]), miss=round(float(i["miss"]), 1), spilled=round(float(i["spilled"]), 1), t=round(i["t"], 1), fell=i["fell"])


if __name__ == "__main__":
    out, W, hours, rng, t0, best, n = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), np.random.default_rng(0), time.time(), (-1, {}), 0
    with get_context("spawn").Pool(W) as p:
        while time.time() - t0 < hours * 3600:
            batch = []
            for _ in range(2):
                kw = {k: float(rng.uniform(*r)) for k, r in RANGE.items()}
                if best[1] and rng.random() < .6:
                    kw = {k: float(np.clip(best[1][k] + rng.normal() * .15 * (r[1] - r[0]), *r)) for k, r in RANGE.items()}
                if n == 0 and not batch:
                    kw = {k: PAR[k] for k in RANGE}
                batch.append(kw)
            J = [(k, kw, s, kind) for k, kw in enumerate(batch) for kind, S in (("none", (1, 2, 8)), ("cup", (2, 9, 12)), ("more", (3, 8, 14)), ("pull", (0, 5, 11))) for s in S]
            R = {0: [], 1: []}
            for k, r in p.imap_unordered(job, J):
                R[k].append(r)
            for k, kw in enumerate(batch):
                score = sum(r["ok"] for r in R[k]) - .02 * np.mean([r["t"] for r in R[k]]) - .02 * np.mean([min(abs(r["miss"]), 50) for r in R[k]])
                n += 1
                if score > best[0]:
                    best = (score, kw)
                open(out, "a").write(json.dumps(dict(n=n, score=round(float(score), 3), ok=sum(r["ok"] for r in R[k]), set=kw, runs=R[k])) + "\n")
                print(n, round(float(score), 2), "ok", sum(r["ok"] for r in R[k]), "best", round(float(best[0]), 2), flush=True)
