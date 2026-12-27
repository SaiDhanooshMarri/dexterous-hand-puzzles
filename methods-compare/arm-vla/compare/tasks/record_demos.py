"""Demonstrations of a hand-written controller for PPO and imitation, with the skill each step belongs to.

    python record_demos.py stack 240 --workers 4        writes stack_demos.npz

A third of the episodes is plain, the others have training-style events. Three of four carry execution noise on the arm; the
stored actions stay clean. Only successful episodes with a clean fingertip hold are kept.
Concepts used: noise injection while recording, so that corrections are demonstrated.
"""
import argparse
from multiprocessing import get_context

import numpy as np

from registry import TASKS, snapshot


def ep(job):
    global T
    import warnings; warnings.filterwarnings("ignore")
    name, seed = job
    E = TASKS[name]
    if "T" not in globals():
        T = E.task()
    t, rng, so = T, np.random.default_rng(seed), E.planner_module.SKILL_OF
    o = t.reset(seed)
    sk, ev = E.skills(t), E.events(t) if seed % 3 == 0 else E.random_events(t, rng)
    amp = ((0.0, 0.02, 0.04, 0.02) if name != "insert" else (0.0, 0.03, 0.06, 0.03))[seed // 3 % 4]
    O, A, X, L, C, done = [], [], [], [], [], False
    while not done:
        snap, ph = snapshot(t), sk.phase
        a = np.clip(sk.act(), -1, 1)
        O.append(o); A.append(a); X.append(snap); L.append(E.names.index(so[sk.phase]))
        ev()
        calm = 0.25 if ph in ("settle", "release", "retreat") else 1.0      # little noise next to a standing tower
        o, done, i = t.step(a + calm * amp * rng.normal(size=12) * (np.arange(12) < 7))
        if t.height() > 0.02 and (ph in ("lift", "carry", "lower", "over", "pour", "home") or name == "insert" and t.touch().max() > 0):
            C.append(t.contacts() > 0.3)
    t.d.xfrc_applied[:] = 0
    C = np.array(C) if C else np.zeros((1, 8), bool)
    return seed, bool(i["success"]), bool(C[:, 0].mean() > 0.9 and C[:, 5:7].any(1).mean() < 0.1), O, A, X, L


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("n", type=int); ap.add_argument("--workers", type=int, default=4)
    B = ap.parse_args()
    R, tried, s = [], 0, TASKS[B.task].base + 10000
    with get_context("spawn").Pool(B.workers) as p:
        while len(R) < B.n and tried < 3 * B.n:
            k = max(8, min(B.n - len(R) + 8, 80))
            for r in p.imap(ep, [(B.task, q) for q in range(s, s + k)]):
                tried += 1
                if r[1] and r[2]:
                    R.append(r)
                else:
                    print("left out", r[:3], flush=True)
            s += k; print("kept", len(R), "of", tried, flush=True)
    R = R[:B.n]
    X = [x for r in R for x in r[5][::3]]
    np.savez_compressed(f"{B.task}_demos.npz", obs=np.concatenate([r[3] for r in R]), act=np.concatenate([r[4] for r in R]), skill=np.concatenate([r[6] for r in R]), seeds=[r[0] for r in R],
                        **{"s_" + k: np.array([x[i] for x in X], np.float32 if k != "lifted" else bool) for i, k in enumerate(("qpos", "qvel", "q_t", "c", "goal", "lifted"))})
    print(f"RESULT kept {len(R)} of {tried} episodes, {sum(len(r[3]) for r in R)} steps, {len(X)} start states")
