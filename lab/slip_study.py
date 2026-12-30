# Concepts used: change detection with one threshold, thresholds fixed on separate episodes, Wilson score interval
# (Wilson 1927), percentile bootstrap (Efron 1979).
"""Slip study, part 3: how early and how reliably does each kind of sensing notice that the block starts to slide?
    python slip_study.py      # needs slip_collect.py and slip_cam.py, writes results/slip.json and results/slip.md

Truth: the sliding speed of the block against the hand, from the physics (starts when it exceeds 4 mm/s).
Every detector is one number compared with one threshold. For each sensor two or three such numbers were candidates.
On the 120 tuning episodes the threshold is the lowest with at most 2 % false alarms, and the candidate that catches
most slides within 5 mm is kept. The 200 test episodes are touched once, with everything fixed."""
import json

import numpy as np

from kin import HERE, RobotKin
from slip_collect import TEST, TUNE

K = RobotKin()
SENSORS = ("Fingertip force", "Tactile grid", "Gel camera", "Wrist camera", "Joint angle and torque")
V = 4.0                                                                    # mm/s


def mean(x, n):
    """causal moving mean over n readings"""
    c = np.cumsum(np.concatenate([np.repeat(x[:1], n, 0), x]), 0)
    return (c[n:] - c[:-n]) / n


def back(x, n):
    """x[t] - x[t - n]"""
    return x - np.concatenate([np.repeat(x[:1], n, 0), x[:-n]])


def episode(seed):
    d = np.load(HERE / "cache" / "slip" / f"{seed}.npz")
    d = {k: d[k] for k in d.files}
    t = (np.arange(len(d["q"])) + 1) * .02
    z = 1000 * (d["obj"][:, 2] - np.array([K.fk(q, "right_wrist")[0][2] for q in d["q"]]))
    hold, loose = d["k_hold"] * .005, d["k_loosen"] * .005
    slid = np.interp(loose, t, z) - z
    sp = np.gradient(-z, t) * (t > hold + .06)
    i = np.flatnonzero((sp > V) & (t > loose))
    on = float(np.interp(V, [sp[i[0] - 1], sp[i[0]]], [t[i[0] - 1], t[i[0]]])) if len(i) else None
    E = dict(seed=seed, on=on, end=float(t[-1]), t=t, slid=slid, start=hold + .10, far=float(slid[-1]), F={})
    base = lambda T, x: x[(T > hold) & (T <= hold + .10)].mean(0)
    # fingertip force: 4 values
    T, x = d["t_fingertip_force"] * .005, d["v_fingertip_force"]
    f = mean(x, 8); tot = f.sum(1)
    E["F"]["Fingertip force"] = (T, dict(drop=-back(tot, 10) / np.maximum(tot, .3), jump=np.abs(back(back(tot, 8), 8)) / np.maximum(tot, .3), low=-tot))
    # tactile grid
    T, x = d["t_tactile_grid"] * .005, d["v_tactile_grid"]
    x = mean(np.maximum(x, 0), 3); n = x / np.maximum(x.sum((2, 3), keepdims=True), .05)
    r = np.arange(8.); w = x.sum((2, 3)) / np.maximum(x.sum((1, 2, 3))[:, None], .05)
    cop = np.stack([(n.sum(3) * r).sum(2), (n.sum(2) * r).sum(2)], -1)
    E["F"]["Tactile grid"] = (T, dict(centre=(np.linalg.norm(back(cop, 5), axis=-1) * w).sum(1), pattern=(np.abs(back(n, 5)).sum((2, 3)) * w).sum(1)))
    # gel camera: drag and dent of the markers
    T, x = d["t_gel_camera"] * .005, d["v_gel_camera"]
    drag, dent = mean(x[..., 1].mean((2, 3)), 3), mean(x[..., 2].mean((2, 3)), 3)
    drag = drag.sum(1); s = np.sign(base(T, drag)); b = abs(base(T, drag))
    E["F"]["Gel camera"] = (T, dict(load=1 - s * drag / b, ratio=s * drag / np.maximum(dent.sum(1), .004), rate=-s * back(drag, 3) / b))
    # joints: the weight the arm feels, finger torque, finger motion
    T, tau, q = d["t_joint_torque"] * .005, d["v_joint_torque"], d["v_joint_position"]
    J = K.fk(d["q"][min(int(hold / .02) + 3, len(d["q"]) - 1)].astype(float), "right_wrist", jac=True)[2][2]
    load = mean(tau[:, :7] @ J / (J @ J), 12); g = mean(tau[:, 7:], 8)
    E["F"]["Joint angle and torque"] = (T, dict(load=-(load - base(T, load)), torque=np.linalg.norm(back(g, 10), axis=1), motion=np.linalg.norm(back(mean(q, 6), 10), axis=1)))
    c = np.load(HERE / "cache" / "slip_cam" / f"{seed}.npz")
    m = np.linalg.norm(c["m"], axis=1); v = c["m"]
    E["F"]["Wrist camera"] = (c["t"] * .005, dict(motion=m, sum3=np.linalg.norm(mean(v, 3), axis=1)))
    return E


def alarm(E, T, x, thr):
    i = np.flatnonzero((x > thr) & (T > E["start"]) & (T <= E["end"]))
    return float(T[i[0]]) if len(i) else None


def judge(E, a):
    """One episode: false alarm, delay [s], block travel at the alarm [mm]."""
    false = a is not None and (E["on"] is None or a < E["on"] - .010)      # 10 ms: resolution of the truth
    if E["on"] is None or false or a is None:
        return dict(false=false, delay=None, slid=None)
    s0 = np.interp(E["on"], E["t"], E["slid"])
    return dict(false=False, delay=max(a - E["on"], 0.0), slid=float(np.interp(a, E["t"], E["slid"]) - s0))


def tune(eps, get):
    """Lowest threshold with at most 2 % false alarms."""
    # highest score of every episode before its slide starts: thresholds below it give a false alarm there
    pre = []
    for E in eps:
        T, x = get(E)
        m = (T > E["start"]) & (T <= (E["end"] if E["on"] is None else E["on"] - .010))
        pre.append(x[m].max() if m.any() else -np.inf)
    pre = np.sort(pre)[::-1]
    thr = float(pre[int(.02 * len(pre))]) + 1e-6
    J = [judge(E, alarm(E, *get(E), thr)) for E in eps if E["on"] is not None]
    return thr, float(np.mean([j["slid"] is not None and j["slid"] <= 5 for j in J]))


def wilson(k, n):
    p, z = k / n, 1.96
    c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return [round(100 * float(c - h), 1), round(100 * float(c + h), 1)]


def boot(x, f=np.median):
    r = np.random.default_rng(0)
    b = [f(r.choice(x, len(x))) for _ in range(4000)]
    return [round(float(v), 1) for v in np.percentile(b, [2.5, 97.5])]


def main():
    A, B = [episode(s) for s in TUNE], [episode(s) for s in TEST]
    drop = lambda L: [E for E in L if (E["on"] is not None and E["far"] >= 5) or E["on"] is None]
    n0 = len(A), len(B)
    A, B = drop(A), drop(B)
    pick, table = {}, []
    for s in SENSORS:
        c = {n: tune(A, lambda E, n=n: (E["F"][s][0], E["F"][s][1][n])) for n in A[0]["F"][s][1]}
        n = max(c, key=lambda k: c[k][1])
        pick[s] = dict(feature=n, threshold=c[n][0], tuning={k: round(v[1], 3) for k, v in c.items()})

    def fused(E):                                                           # alarm when any sensor passes its own, commonly scaled threshold
        P = [(E["F"][s][0], E["F"][s][1][pick[s]["feature"]] / pick[s]["threshold"]) for s in SENSORS if pick[s]["threshold"] > 0]
        T = np.concatenate([p[0] for p in P]); o = np.argsort(T, kind="stable")
        return T[o], np.concatenate([p[1] for p in P])[o]
    pick["All together"] = dict(feature="any", threshold=tune(A, fused)[0], tuning={})
    slides = [E for E in B if E["on"] is not None]
    D = {}
    for s in (*SENSORS, "All together"):
        g = fused if s == "All together" else (lambda E: (E["F"][s][0], E["F"][s][1][pick[s]["feature"]]))
        J = {E["seed"]: judge(E, alarm(E, *g(E), pick[s]["threshold"])) for E in B}
        S = [J[E["seed"]] for E in slides]
        fa, k5, k10 = sum(j["false"] for j in J.values()), sum(j["slid"] is not None and j["slid"] <= 5 for j in S), sum(j["slid"] is not None for j in S)
        dl = np.array([1000 * j["delay"] for j in S if j["delay"] is not None]); sl = np.array([j["slid"] for j in S if j["slid"] is not None])
        D[s] = {E["seed"]: (1000 * j["delay"] if j["delay"] is not None else np.inf) for E, j in zip(slides, S)}
        table.append(dict(sensor=s, feature=pick[s]["feature"], caught_5mm=[k5, len(S), wilson(k5, len(S))], caught=[k10, len(S), wilson(k10, len(S))],
                          delay_ms=[round(float(np.median(dl)), 1), boot(dl)] if len(dl) else None, slid_mm=[round(float(np.median(sl)), 2), boot(sl)] if len(sl) else None,
                          false_alarms=[fa, len(B), wilson(fa, len(B))]))
    # paired against the plain force sensor: who is earlier in the same episode (a miss counts as latest)
    for r in table[1:]:
        a, b = np.array([[D[r["sensor"]][k], D["Fingertip force"][k]] for k in D[r["sensor"]]]).T
        w, l = int((a < b - 2.5).sum()), int((a > b + 2.5).sum())
        r["earlier_than_force"] = [w, l, wilson(w, max(w + l, 1))]
    res = dict(tuning_episodes=len(A), test_episodes=len(B), test_slides=len(slides), left_out_unclear=[n0[0] - len(A), n0[1] - len(B)], choice=pick, table=table)
    (HERE / "results" / "slip.json").write_text(json.dumps(res, indent=1))
    f = lambda k, n, c: f"{k}/{n} = {100 * k / n:.0f} % [{c[0]:.0f}-{c[1]:.0f}]"
    L = ["| Sensing | Noticed before 5 mm of sliding | Noticed at all | Delay, median | Travel at the alarm, median | False alarms |", "|---|---|---|---|---|---|"]
    for r in table:
        dl, sl = r["delay_ms"] or ["-", ["-", "-"]], r["slid_mm"] or ["-", ["-", "-"]]
        L.append(f"| {r['sensor']} | {f(*r['caught_5mm'])} | {f(*r['caught'])} | {dl[0]:.0f} ms [{dl[1][0]:.0f}-{dl[1][1]:.0f}] | {sl[0]:.1f} mm [{sl[1][0]:.1f}-{sl[1][1]:.1f}] | {f(*r['false_alarms'])} |")
    (HERE / "results" / "slip.md").write_text("\n".join(L) + "\n")
    print("\n".join(L)); print({s: (p["feature"], p["tuning"]) for s, p in pick.items()})
    print("tuning", len(A), "test", len(B), "slides", len(slides), "left out", res["left_out_unclear"]); print({r["sensor"]: r.get("earlier_than_force") for r in table[1:]})


if __name__ == "__main__":
    main()
