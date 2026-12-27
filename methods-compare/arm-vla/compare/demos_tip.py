"""Records successful demonstrations of the fingertip-grasp controller (skills_tip.py) for ppo_tip.py, same format as demos.py.

    python demos_tip.py 200 --workers 8          writes demos_tip.npz; seeds from 12000 on, used for nothing else

Half of the episodes are plain, a quarter have a downward pull (10-25 N for 0.16-0.4 s) and a quarter a moved bottle or coaster,
so the recovery is demonstrated too. Three of four episodes carry execution noise on the arm; the stored actions stay clean.
Only clean holds are kept: success, thumb tip on the bottle for at least 90 % of the carry, no palm or thumb base contact in
at least 90 %.

Then, on the GPU machine (about 80 minutes; restarts from runs/ppo_tip/ckpt.pkl):
    MJX_IMPL=warp MJX_WORLDS=4096 XLA_PYTHON_CLIENT_MEM_FRACTION=0.40 python -u ppo_tip.py --out runs/ppo_tip \\
        --demo demos_tip.npz --bc 2.0 --bc_floor 0.3 --gentle 1 --std 0.12 --envs 4096 --max_min 80
"""
import argparse
from multiprocessing import get_context

import numpy as np


def ep(seed):
    global T
    import warnings; warnings.filterwarnings("ignore")
    from agentic import Disturb
    from skills_tip import TipSkills, TipTask
    if "T" not in globals():
        T = TipTask()
    t, rng = T, np.random.default_rng(seed)
    o = t.reset(seed)
    sk, kind = TipSkills(t), ("none", "pull", "none", ("goal", "bottle")[seed // 4 % 2])[seed % 4]
    ev = Disturb(t, kind if kind in ("goal", "bottle") else "none", seed)
    force, left, when = rng.uniform(10, 25), int(rng.integers(4, 11)), rng.uniform(.03, .06)
    amp, started = (0.0, 0.03, 0.06, 0.03)[seed // 4 % 4], False
    O, A, X, C, done = [], [], [], [], False
    while not done:
        a = np.clip(sk.act(), -1, 1)
        O.append(o); A.append(a)
        X.append((t.d.qpos.copy(), t.d.qvel.copy(), t.q_t.copy(), t.c.copy(), t.goal.copy(), t.lifted))
        ev()
        h = t.bottle()[0][2] - t.rest_z
        if kind == "pull" and (started or h > when) and left > 0:
            started, left = True, left - 1
            t.d.xfrc_applied[t.bb, 2] = -force
        o, done, i = t.step(a + amp * rng.normal(size=12) * (np.arange(12) < 7))
        if t.bottle()[0][2] - t.rest_z > 0.02:
            C.append(t.contacts() > 0.3)
    t.d.xfrc_applied[:] = 0
    C = np.array(C) if C else np.zeros((1, 8), bool)
    clean = C[:, 0].mean() > 0.9 and C[:, 5:7].any(1).mean() < 0.1
    return seed, kind, bool(i["success"]), bool(clean), O, A, X


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("n", type=int); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--first", type=int, default=12000)
    B = ap.parse_args()
    R, tried, s = [], 0, B.first
    with get_context("spawn").Pool(B.workers) as p:
        while len(R) < B.n and tried < 3 * B.n:
            k = max(8, min(B.n - len(R) + 8, 120))
            for r in p.map(ep, range(s, s + k), chunksize=2):
                tried += 1
                if r[2] and r[3]:
                    R.append(r)
                else:
                    print("left out", r[:4], flush=True)
            s += k
    R = R[:B.n]
    X = [x for r in R for x in r[6][::3]]
    np.savez_compressed("demos_tip.npz", obs=np.concatenate([r[4] for r in R]), act=np.concatenate([r[5] for r in R]), ep=np.concatenate([[i] * len(r[4]) for i, r in enumerate(R)]),
                        seeds=[r[0] for r in R], kinds=[r[1] for r in R],
                        **{"s_" + k: np.array([x[i] for x in X], np.float32 if k != "lifted" else bool) for i, k in enumerate(("qpos", "qvel", "q_t", "c", "goal", "lifted"))})
    print(f"RESULT kept {len(R)} of {tried} episodes, {sum(len(r[4]) for r in R)} steps, {len(X)} start states, kinds", {k: sum(r[1] == k for r in R) for k in ("none", "pull", "goal", "bottle")})
