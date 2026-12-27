"""Imitation for one task: cloning of <task>_demos.npz, then DAgger with the hand-written controller as the teacher.

    python learn_imitation.py insert --out runs/insert/im_s0 --seed 0 --workers 4                 one network for the whole task
    python learn_imitation.py insert --out runs/insert/sk_s0 --seed 0 --workers 4 --skills        one network per skill, for the planner

Both use the same demonstrations, the same number of practice episodes and the same training steps. In the second form the
planner of the task drives the student during practice, so every network practises where it will be used.
Seeds: see registry.py (practice: base + 20000 + 10000 * seed). Restartable from <out>/ckpt.pkl.

Concepts used: behaviour cloning; dataset aggregation (DAgger).
"""
import argparse, json, os, pickle, time
from multiprocessing import get_context

import numpy as np

from registry import TASKS
from imitate import forward, train


def episode(job):
    """beta: share of 0.4 s blocks driven by the teacher; label: store the teacher's action and skill for every state."""
    global T
    import warnings; warnings.filterwarnings("ignore")
    name, seed, P, beta, label, test = job
    E, M = TASKS[name], TASKS[name].planner_module
    if "T" not in globals():
        T = E.task()
    t, rng = T, np.random.default_rng(seed + 7)
    o = t.reset(seed)
    ev, sk = E.events(t, test, seed) if test else E.random_events(t, rng), E.skills(t) if label else None
    pl = None
    if "fetch" in P:
        pl = E.planner(t, M.LearnedSkills({k: (lambda o, k=k: forward(P[k], o)) for k in E.names})); o = t.obs()
    O, A, L, done, mine, hold = [], [], [], False, True, 0
    while not done:
        if hold == 0:
            mine, hold = rng.random() >= beta, 10
        hold -= 1
        if label:
            aim, t.aim = getattr(t, "aim", None), np.zeros(2)     # the teacher works with the report itself
            L.append(E.names.index(M.SKILL_OF[sk.phase])); O.append(t.obs()); e = np.clip(sk.act(), -1, 1); A.append(e)
            t.aim = aim
        a = pl.act(o) if pl else forward(P, o)
        ev()
        o, done, i = t.step(a if mine else e)
    t.aim = np.zeros(2)
    return bool(i["success"]), np.array(O, np.float32), np.array(A, np.float32), np.array(L, np.int64), test


def fit(c, steps, seed, split, names):
    if not split:
        return train(c["O"], c["A"], c["P"], steps, seed)
    out, ls = {}, []
    for k, n in enumerate(names):
        # a skill is also trained on half a second before and after its own part, so a slightly early or late switch does no harm
        own = c["L"] == k
        wide = np.convolve(own, np.ones(13), "same") > 0.5 if k == 1 else own
        out[n], l = train(c["O"][wide], c["A"][wide], None if c["P"] is None else c["P"][n], steps // 2 if k < 2 else steps // 6, seed + k)
        ls.append(l)
    return out, float(np.mean(ls))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--skills", action="store_true")
    ap.add_argument("--iters", type=int, default=3); ap.add_argument("--eps", type=int, default=160); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--eval", type=int, default=16); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    ck, E0 = f"{a.out}/ckpt.pkl", TASKS[a.task]; tests, base = E0.tests, E0.base
    z = np.load(f"{a.task}_demos.npz"); c = dict(O=z["obs"].astype(np.float32), A=np.clip(z["act"], -1, 1).astype(np.float32), L=z["skill"], P=None, it=0, best=-1.0)
    part = lambda it, j: f"{a.out}/practice_{it}_{j}.npz"                    # practice data in small files, 8 per round
    if os.path.exists(ck):
        c.update(pickle.load(open(ck, "rb"))); print("resumed at iteration", c["it"])
        for it in range(1, c["it"]):
            for j in range(8):
                with np.load(part(it, j)) as q:
                    for k in "OAL":
                        c[k] = np.concatenate([c[k], q[k]])
    with get_context("spawn").Pool(a.workers) as pool:
        while c["it"] <= a.iters:
            t0 = time.time(); it = c["it"]
            if it:
                R = pool.map(episode, [(a.task, base + 20000 + 10000 * a.seed + 1000 * it + k, c["P"], max(0.0, 0.5 - 0.15 * it), True, None) for k in range(a.eps)], chunksize=2)
                for q, j in (("O", 1), ("A", 2), ("L", 3)):
                    new = np.concatenate([r[j] for r in R])
                    c[q] = np.concatenate([c[q], new.astype(c[q].dtype)])
                M = sum(len(r[1]) for r in R)
                for j, i in enumerate(np.array_split(np.arange(len(c["O"]) - M, len(c["O"])), 8)):
                    np.savez_compressed(part(it, j), **{k: c[k][i] for k in "OAL"})
            c["P"], l = fit(c, a.steps, 100 * a.seed + it, a.skills, E0.names)
            E = pool.map(episode, [(a.task, base + 60000 + k, c["P"], 0.0, False, q) for q in tests for k in range(a.eval)], chunksize=2)
            v = float(np.mean([e[0] for e in E]))
            rec = dict(it=it, n=len(c["O"]), loss=round(l, 4), val=round(v, 3), **{"val_" + q: round(float(np.mean([e[0] for e in E if e[4] == q])), 3) for q in tests}, s=round(time.time() - t0))
            print(json.dumps(rec), flush=True); open(f"{a.out}/log.jsonl", "a").write(json.dumps(rec) + "\n")
            if v >= c["best"]:
                c["best"] = v; pickle.dump(c["P"], open(f"{a.out}/best.tmp", "wb")); os.replace(f"{a.out}/best.tmp", f"{a.out}/best.pkl")
            c["it"] = it + 1
            pickle.dump({k: c[k] for k in ("P", "it", "best")}, open(ck + ".tmp", "wb")); os.replace(ck + ".tmp", ck)
    print("training complete best", c["best"])
