"""Physics test of the reachable poses from tip_reach.py: builds an open pose for each, then runs the whole skill on tuning seeds.

    python tip_try.py tip_ok.npz tip_tried.json --seeds 3
"""
import argparse
import json
from multiprocessing import get_context

import numpy as np

import station as S
from tip_search import Hand, seg_line, unpack


def build(x, tau, yaw, rng, H):
    """Grasp from a pose. The open pose must let the bottle in along the palm normal with 8 mm of room all the way."""
    from skills_tip import Grasp
    from tip_reach import pose
    R, c = pose(x, yaw)
    _, a, q = unpack(x)
    n = np.array([0, 1.0, 0]); n = n - (n @ a) * a; n /= np.linalg.norm(n)       # same horizontal direction as R0[:, 1] nearly
    best = None
    for k in range(700):
        o = q.copy()
        o[:4] = np.clip(q[:4] + rng.normal(0, .15 + .55 * rng.random(), 4), H.lo[:4], H.hi[:4])
        u = rng.uniform(0, 1)
        for i in range(4):
            o[4 + 4 * i], o[6 + 4 * i], o[7 + 4 * i] = q[4 + 4 * i] * (1 - u) - .25 * u, q[6 + 4 * i] * (1 - .8 * u), q[7 + 4 * i] * (1 - .8 * u)
        E, rad, _, _ = H.fk(o)
        room = min((seg_line(E, c + n * s, a)[0] - rad).min() - S.BOTTLE_R for s in (0, .015, .03, .045, .06, .085))
        cost = 60 * max(0.008 - room, 0) / 0.008 + np.abs(o[:4] - q[:4]).sum() + .8 * u + 40 * max(0, -.078 - (E @ a - c @ a).min())
        if best is None or cost < best[0]:
            best = (cost, o, room)
    sq = np.clip(q + tau / H.kp, H.lo - .05, H.hi + .05)
    return Grasp(best[1], q, sq, c, R), best[2]


def job(a):
    global H, M
    k, x, tau, yaw, n, dist = a
    if "H" not in globals():
        H = Hand(); M = S.build_spec().compile()
    from skills_tip import TipTask, trial
    g, room = build(x, tau, yaw, np.random.default_rng(k), H)
    t = TipTask(model=M, grasp=g)
    out = dict(k=int(k), room=round(float(room) * 1000, 1), yaw=float(yaw))
    for D in dist:
        I = [trial(t, s, D) for s in range(n)]
        out[D] = dict(ok=sum(i["success"] for i in I), retries=sum(i["retries"] for i in I), **{q: round(float(np.mean([i[q] for i in I])), 2) for q in ("tip", "fingers", "base", "palm", "other", "carry", "t")},
                      force=np.mean([i["force"] for i in I], 0).round(1).tolist())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("f"); ap.add_argument("out"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--dist", nargs="*", default=["none", "slip"])
    A = ap.parse_args()
    z = np.load(A.f)
    jobs = [(k, z["x"][k], z["tau"][k], z["yaw"][k], A.seeds, A.dist) for k in range(len(z["F"]))]
    with get_context("spawn").Pool(8) as p:
        L = list(p.imap_unordered(job, jobs))
    L.sort(key=lambda o: -(sum(o[D]["ok"] for D in A.dist) + 2 * o["none"]["tip"] - o["none"]["base"] - o["none"]["palm"] - .5 * o["none"]["other"]))
    json.dump(L, open(A.out, "w"))
    for o in L[:14]:
        th = np.degrees(np.arctan2(-z["x"][o["k"]][5], z["x"][o["k"]][3]))
        print(o["k"], f"F={z['F'][o['k']]:.1f} nf={z['nf'][o['k']]} tilt={th:.0f} yaw={o['yaw']:.0f} room={o['room']}", *[(D, {q: v for q, v in o[D].items()}) for D in A.dist])
    print("candidates", len(L), "with any plain success", sum(o["none"]["ok"] > 0 for o in L), "all plain", sum(o["none"]["ok"] == A.seeds for o in L))
