"""Tunes one grasp per worker by an evolution strategy on tuning seeds 0-39: small changes of the touch pose, squeeze per
finger, bottle position in the hand, hand tilt and a few controller numbers.

    python tip_tune.py tip_ok.npz --pick 54 48 72 68 --minutes 8 --out tune1        resumes from tune1_<pick>.npz
    python tip_tune.py --refine tip_51.npz tip_68.npz --minutes 10 --out tune2      second round: also per-joint squeeze, and
                                              the bottle must not creep down in the hand (first-round grasps lost 30-40 mm)

Score of an episode: success + share of the carry that is a clean fingertip hold (thumb tip and at least two fingertips
touching, nothing else touching) - small costs for retries, uneven bottle and rough motion.
Concepts used: evolution strategy with weighted recombination and per-parameter step sizes (separable CMA-ES idea).
"""
import argparse
import json
import os
import time
from multiprocessing import get_context

import numpy as np

import station as S
from skills import rotvec

CTRL = dict(hold=.06, firm=.1, close=.08, v_near=.03, v_lift=.04, acc=.3, settle=.04, open=.06)
BOUND = dict(hold=(.8, 1.2), firm=(0, .6), close=(.1, .8), v_near=(.06, .25), v_lift=(.1, .35), acc=(.6, 3), settle=(.04, .5), open=(.08, .6))
N = 20 + 5 + 3 + 3 + len(CTRL)


def decode(v, base):
    from skills_tip import SET, Grasp
    g = base
    t = g.q_touch + .05 * v[:20]
    sq = t + (g.q_squeeze - g.q_touch) * np.repeat(np.clip(1 + .15 * v[20:25], .2, 2), 4)
    R = rotvec(.04 * v[28:31]) @ g.R0
    kw = {k: float(np.clip(SET[k] + s * x, *BOUND[k])) for (k, s), x in zip(CTRL.items(), v[31:])}
    return Grasp(g.q_open + .05 * v[:20], t, sq, g.c + .003 * v[25:28], R), kw


CTRL2 = dict(hold=.05, firm=.08, close=.06, v_near=.02, v_lift=.03, v_carry=.04, acc=.3, settle=.03, open=.04, top=.005)
BOUND2 = dict(hold=(.8, 1.25), firm=(0, .45), close=(.1, .8), v_near=(.06, .25), v_lift=(.1, .40), v_carry=(.2, .45), acc=(.6, 3), settle=(.08, .5), open=(.08, .6), top=(.065, .09))
N2 = 48 + len(CTRL2)


def decode2(v, base, lim):
    """lim: joint offset at which the servo reaches its torque limit."""
    from skills_tip import SET, Grasp
    d0 = .04 * v[:20]
    t = base.q_touch + d0
    off = np.clip(base.q_squeeze - base.q_touch + .10 * v[20:40] * lim, -lim, lim)
    kw = {k: float(np.clip({**SET, **base.ctrl}[k] + s * x, *BOUND2[k])) for (k, s), x in zip(CTRL2.items(), v[48:])}
    return Grasp(base.q_open + .04 * v[:20], t, t + off, base.c + .003 * v[40:43], rotvec(.04 * v[43:46]) @ base.R0, kw), kw


def one(task, seed, D, kw):
    """(score, record) of one episode."""
    from agentic import Disturb
    from skills_tip import TipSkills
    from station import palm_frame
    t = task
    t.reset(seed)
    sk, ev, done, C, P = TipSkills(t, **kw), Disturb(t, D, seed), False, [], []
    sink, ref, last, down = 0.0, None, (0, 0), False
    while not done:
        a = sk.act(); ev()
        _, done, i = t.step(a)
        P.append(palm_frame(t.m, t.d, "right")[0].copy())
        b, Rb = t.bottle()
        h, z = b[2] - t.rest_z, b[2] - P[-1][2]
        ref = z if h < 0.004 and sk.phase in ("close", "lift") or ref is None else ref
        if sk.phase in ("lift", "carry", "lower") and h > .004:
            sink = max(sink, ref - z)
        if t.lifted and t.touch().max() > .05:
            last = (h, np.linalg.norm(t.d.qvel[t.vb:t.vb + 3]))
        if b[2] - t.rest_z > 0.02:
            f = t.contacts() > .3
            C.append((f[0] and f[1:5].sum() >= 2 and not f[5:].any(), f[0], f[1:5].sum(), f[5], f[6], f[7], Rb[2, 2]))
    C = np.array(C, float) if C else np.zeros((1, 7))
    jerk = float(np.sqrt((np.diff(P, 3, axis=0) ** 2).sum(1).mean())) / .04 ** 3 if len(P) > 4 else 99
    s = i["success"] + C[:, 0].mean() * min(len(C) / 25, 1) - .08 * sk.retries * (D != "slip") - 2 * (1 - C[:, 6].mean()) * (len(C) > 1) - .002 * min(jerk, 100) - .02 * i["t"]
    early = last[0] > .003 or last[1] > .05
    if "top" in kw:                                          # second round
        s = i["success"] + C[:, 0].mean() * min(len(C) / 25, 1) - (sink / .03 + .3 * early) * (D != "slip") - .15 * sk.retries - .003 * min(jerk, 100) - .02 * i["t"]
    return s, dict(sink=1000 * sink, early=early, ok=i["success"], clean=C[:, 0].mean(), tip=C[:, 1].mean(), nf=C[:, 2].mean(), jerk=jerk, retries=sk.retries, t=i["t"])


def island(a):
    k, x, tau, yaw, minutes, out = a
    import warnings; warnings.filterwarnings("ignore")
    from skills_tip import Grasp, TipTask
    from tip_search import Hand
    from tip_try import build
    f, rng, H = f"{out}_{k}.npz", np.random.default_rng(k), Hand()
    base, _ = build(x, tau, yaw, np.random.default_rng(k), H)
    t = TipTask(grasp=base)
    m, sd, g0, lam = np.zeros(N), np.ones(N) * .6, 0, 14
    if os.path.exists(f):
        z = np.load(f); m, sd, g0 = z["m"], z["sd"], int(z["gen"])
    mu = lam // 2; w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
    t0, g = time.time(), g0
    while time.time() - t0 < 60 * minutes:
        rg = np.random.default_rng(1000 * k + g)
        seeds = rg.choice(40, 5, replace=False); D = ("none", "none", "slip", "goal", "bottle")
        V = m + sd * rg.normal(size=(lam, N)); V[0] = m
        E = []
        for v in V:
            t.g, kw = decode(v, base)
            E.append([one(t, int(s), d, kw) for s, d in zip(seeds, D)])
        sc = np.array([np.mean([e[0] for e in q]) for q in E])
        o = np.argsort(-sc)[:mu]
        new = w @ V[o]
        sd = np.clip(sd * .8 + .2 * np.sqrt(w @ (V[o] - m) ** 2) * 1.12, .12, 1.0)
        m, g = new, g + 1
        np.savez(f, m=m, sd=sd, gen=g, x=x, tau=tau, yaw=yaw)
        c = E[0]
        print(f"k={k} g={g} mean={sc[0]:.2f} best={sc.max():.2f} avg={sc.mean():.2f} | mean policy ok={[int(e[1]['ok']) for e in c]} clean={np.mean([e[1]['clean'] for e in c]):.2f} tip={np.mean([e[1]['tip'] for e in c]):.2f} nf={np.mean([e[1]['nf'] for e in c]):.1f} jerk={np.mean([e[1]['jerk'] for e in c]):.0f}", flush=True)
    return k


def island2(a):
    k, src, minutes, out = a
    import warnings; warnings.filterwarnings("ignore")
    from skills_tip import Grasp, TipTask
    f, base = f"{out}_{k}.npz", Grasp.load(src)
    t = TipTask(grasp=base)
    lim = t.m.actuator_forcerange[7:27, 1] / t.m.actuator_gainprm[7:27, 0]
    m, sd, lam, g = np.zeros(N2), np.ones(N2) * .6, 14, 0
    mu = lam // 2; w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum()
    t0 = time.time()
    while time.time() - t0 < 60 * minutes:
        rg = np.random.default_rng(1000 * (k + 100) + g)
        seeds = rg.choice(40, 5, replace=False); D = ("none", "none", "slip", "goal", "bottle")
        V = m + sd * rg.normal(size=(lam, N2)); V[0] = m
        E = []
        for v in V:
            t.g, kw = decode2(v, base, lim)
            E.append([one(t, int(s), d, kw) for s, d in zip(seeds, D)])
        sc = np.array([np.mean([e[0] for e in q]) for q in E]); o = np.argsort(-sc)[:mu]
        new = w @ V[o]
        sd = np.clip(sd * .8 + .2 * np.sqrt(w @ (V[o] - m) ** 2) * 1.12, .12, 1.0)
        m, g, c = new, g + 1, E[0]
        t.g, _ = decode2(m, base, lim); t.g.save(f)
        q = lambda n: float(np.mean([e[1][n] for e in c]))
        print(f"k={k} {src} g={g} mean={sc[0]:.2f} best={sc.max():.2f} avg={sc.mean():.2f} | ok={[int(e[1]['ok']) for e in c]} clean={q('clean'):.2f} nf={q('nf'):.1f} sink={[round(e[1]['sink']) for e in c]} early={q('early'):.1f} retries={[e[1]['retries'] for e in c]} jerk={q('jerk'):.0f} t={q('t'):.1f}", flush=True)
    return k


def load(f):
    """tuned grasp and controller numbers from a tuning file"""
    from tip_search import Hand
    from tip_try import build
    z = np.load(f)
    if "ctrl" in z.files:
        from skills_tip import Grasp
        g = Grasp.load(f)
        return g, g.ctrl
    k = int(os.path.basename(f).split("_")[-1][:-4])
    return decode(z["m"], build(z["x"], z["tau"], float(z["yaw"]), np.random.default_rng(k), Hand())[0])


def check(a):
    global T, G
    f, s, D = a
    if "T" not in globals():
        import warnings; warnings.filterwarnings("ignore")
        from skills_tip import TipTask
        G = {}
        T = TipTask(grasp=load(f)[0])
    if f not in G:
        G[f] = load(f)
    T.g, kw = G[f]
    return f, D, s, one(T, s, D, kw)[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("f", nargs="?"); ap.add_argument("--refine", nargs="*", default=[]); ap.add_argument("--pick", type=int, nargs="*", default=[]); ap.add_argument("--minutes", type=float, default=8); ap.add_argument("--out", default="tune")
    ap.add_argument("--check", nargs="*", default=[]); ap.add_argument("--seeds", type=int, default=20)
    A = ap.parse_args()
    with get_context("spawn").Pool(8) as p:
        if A.check:
            R = p.map(check, [(f, s, D) for f in A.check for D in ("none", "goal", "bottle", "slip") for s in range(A.seeds)], chunksize=4)
            for f in A.check:
                print(f, " ".join(f"{D}:{sum(r[3]['ok'] for r in R if r[0] == f and r[1] == D)}/{A.seeds}" for D in ("none", "goal", "bottle", "slip")),
                      {q: round(float(np.median([r[3][q] for r in R if r[0] == f and r[1] == 'none'])), 2) for q in ("clean", "tip", "nf", "sink", "jerk", "t")}, "early", sum(r[3]["early"] for r in R if r[0] == f and r[1] == "none"), "retries", sum(r[3]["retries"] for r in R if r[0] == f and r[1] != "slip"), "plain fails", [r[2] for r in R if r[0] == f and r[1] == "none" and not r[3]["ok"]])
        elif A.refine:
            print("done", p.map(island2, [(k, A.refine[k % len(A.refine)], A.minutes, A.out) for k in range(8)], chunksize=1))
        else:
            z = np.load(A.f)
            print("done", p.map(island, [(k, z["x"][k], z["tau"][k], z["yaw"][k], A.minutes, A.out) for k in A.pick], chunksize=1))
