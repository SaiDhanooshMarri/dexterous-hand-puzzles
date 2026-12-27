"""Random search over the controller's settings on tuning seeds: 1 worker per core, the same starts for every candidate.

    python insert_tune.py CANDIDATES SEEDS WORKERS OUT.json
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

RANGES = dict(top=(.055, .085), pitch=(.0010, .0024), r0=(0, .0015), r_max=(.006, .011), press=(.002, .012), v_down=(.04, .12), hold=(1.05, 1.22), firm=(.0, .2), v_carry=(.2, .4), v_lift=(.15, .35), dip=(.0006, .003), stay=(3, 14), lean=(0, 1.2), ki=(.05, .4), pull=(.006, .03))
T = None


def run(job):
    global T
    import warnings; warnings.filterwarnings("ignore")
    from insert import InsertTask
    from insert_skills import trial
    T = T or InsertTask()
    c, seed, kind, par = job
    i = trial(T, seed, kind, **par)
    return c, float(i["success"]), i["t"], i["other"], i["push"]


if __name__ == "__main__":
    n, seeds, w, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 0)
    cands = [{}] + [{k: (int if k == "stay" else float)(rng.uniform(*r)) for k, r in RANGES.items()} for _ in range(n - 1)]
    res = {c: [] for c in range(n)}
    with Pool(w) as p:
        jobs = [(c, s, ("none", "blind", "blind", "pull")[s % 4], cands[c]) for c in range(n) for s in range(seeds)]
        for k, (c, *r) in enumerate(p.imap_unordered(run, jobs, chunksize=4)):
            res[c].append(r)
            if len(res[c]) == seeds:
                a = np.mean(res[c], 0)
                print(f"{c:3d} ok={a[0]:.2f} t={a[1]:.1f} other={a[2]:.2f} push={a[3]:.0f}", {k: round(v, 4) for k, v in cands[c].items()}, flush=True)
    best = max(res, key=lambda c: np.mean([r[0] for r in res[c]]) - 0.01 * np.mean([r[1] for r in res[c]]))
    json.dump(dict(par=cands[best], score=np.mean(res[best], 0).tolist()), open(out, "w"), indent=1)
    print("BEST", best, np.mean(res[best], 0), cands[best])
