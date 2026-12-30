"""Slip study, part 1: the physical episodes.   python slip_collect.py [worker] [workers]

Each episode: pinch the block, lift it 4 cm, hold, then loosen the grip to a random level. In about half of the
episodes that level is too weak and the block starts to slide, in the others it still holds. Loosening alone is therefore
no sign of slip. Friction, weight, grip, loosening speed and all sensor errors are drawn at random per episode.
All sensors record the same episode. One file per episode in cache/slip/; finished ones are skipped.
Seeds 1000-1119 are for choosing features and thresholds, 2000-2199 only for the final numbers."""
import sys

import numpy as np

from grasp import design
from kin import HERE, R_quat
from lab import DT, Station
from tasks import CDT, Hand

TUNE, TEST = range(1000, 1120), range(2000, 2200)
OUT = HERE / "cache" / "slip"
SENS = ("fingertip_force", "tactile_grid", "gel_camera", "joint_position", "joint_torque")


def draw(seed):
    r = np.random.default_rng([seed, 9])
    slip = bool(r.random() < .5)
    return dict(slip=slip, mu=r.uniform(.35, .9), mass=r.uniform(.12, .40), grip=r.uniform(1.7, 2.6),
                end=r.uniform(.4, .85) if slip else r.uniform(1.35, 1.7), ramp=r.uniform(.3, 1.0), hold=r.uniform(.25, .5))


def episode(st, seed):
    p, task = draw(seed), st.task
    st.reset(seed)
    task.reset(st, None, p["mu"], p["mass"])
    for c in st.senses.ch.values():
        c.log = []
    b, n = task.objects["block"], task.need()
    h = Hand(st, design("side", .06, st.kin))
    Q, B, mark = [], [], {}
    for name, moves in (("close", h.wait(.25, gap=(.014, 0))), ("grip", h.wait(.35, force=(0, p["grip"] * n))), ("lift", h.shift([0, 0, .04], .5)),
                        ("hold", h.wait(p["hold"])), ("loosen", h.wait(p["ramp"], force=(p["grip"] * n, p["end"] * n))), ("after", h.wait(.6))):
        mark[name] = st.k
        for a in moves:
            k0 = st.k
            st.step(a)
            x, R = st.pose(b)
            Q.append(st.q()); B.append(np.r_[x, R_quat(R)])
            w, _ = st.kin.fk(Q[-1], "right_wrist")
            if name == "hold" and st.k - mark["hold"] <= 4:
                z0 = x[2] - w[2]
            if name in ("loosen", "after") and z0 - (x[2] - w[2]) > .014:
                break
        else:
            continue
        break
    d = dict(q=np.array(Q, np.float32), obj=np.array(B, np.float32), **{f"p_{k}": v for k, v in p.items()}, **{f"k_{k}": v for k, v in mark.items()})
    a0, pads = mark["hold"] - 20, slice(0, 4)                               # thumb, index, middle, ring; from 0.1 s before the hold
    for s, c in st.senses.ch.items():
        L = [(k, v[34:54] if s == "joint_position" else v[27:54] if s == "joint_torque" else v[pads]) for k, v in c.log if k >= a0]
        d[f"t_{s}"], d[f"v_{s}"] = np.array([k for k, _ in L]), np.array([v for _, v in L], np.float32)
    tmp = OUT / f"{seed}.tmp.npz"
    np.savez_compressed(tmp, **d); tmp.replace(OUT / f"{seed}.npz")


if __name__ == "__main__":
    i, n = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    st = Station("block", SENS)
    for s in [*TUNE, *TEST][i::n]:
        if not (OUT / f"{s}.npz").exists():
            episode(st, s)
    print("ALL_DONE", i)
