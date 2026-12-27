"""Held-out test of the insertion task: 100 starts, plain and three disturbances, the same for every method.

    python insert_evaluate.py planner im_s0 im_s1 ppo_s0 planner_sk_s0 --workers 4        seeds 170000-170099, resumable
    python insert_evaluate.py ppo_s0 --first 160000 --out runs/val                        validation starts
    python insert_evaluate.py --summary

Method names: planner = rule-based planner with the hand-written motions; script = those motions without the planner;
mpc; im_* and ppo_* = runs/<name>/best.pkl; planner_sk_* = the same planner with the networks of runs/sk_*.
All measures are taken from outside, with simulator values no method can see. Concepts used: Wilson score interval; common random starts.
"""
import argparse, json, pickle, sys, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evaluate import wilson                                                   # noqa: E402

TESTS = ("none", "block", "blind", "pull")


def ppo_policy(f):
    c = pickle.load(open(f, "rb"))
    P, m, sd = c["par"]["params"], np.array(c["st"][0]), np.sqrt(np.array(c["st"][1]) + 1e-6)
    L = [(np.array(P[f"Dense_{i}"]["kernel"]), np.array(P[f"Dense_{i}"]["bias"])) for i in (0, 1, 2, 6)]

    def act(o):
        x = np.clip((o - m) / sd, -8, 8)
        for W, b in L[:-1]:
            x = x @ W + b
            x = np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)
        return np.clip(x @ L[-1][0] + L[-1][1], -1, 1)
    return act


def make(name, t, seed):
    """name -> (policy(obs) -> action, planner or None)"""
    from imitate import forward
    from insert_planner import LearnedSkills, Planner
    if name == "script":
        from insert_skills import InsertSkills
        s = InsertSkills(t)
        return lambda o: s.act(), None
    if name == "mpc":
        from insert_mpc import MPC as InsertMPC
        return InsertMPC(t, seed=seed).act, None
    if name.startswith("planner"):
        ex = None
        if name != "planner":
            P = pickle.load(open(HERE / "runs" / name[8:] / "best.pkl", "rb"))
            ex = LearnedSkills({k: (lambda o, k=k: forward(P[k], o)) for k in P})
        p = Planner(t, ex)
        return p.act, p
    run, _, snap = name.partition(":")                                       # ppo_s0:snap_00400 = one snapshot
    f = HERE / "runs" / run / f"{snap or 'best'}.pkl"
    if name.startswith("im"):
        P = pickle.load(open(f, "rb"))
        return lambda o: forward(P, o), None
    return ppo_policy(f), None


def episode(job):
    global T
    import warnings; warnings.filterwarnings("ignore")
    from insert import Events, InsertTask
    from station import palm_frame
    if "T" not in globals():
        T = InsertTask()
    t, (name, seed, test) = T, job
    t.reset(seed)
    err0 = np.linalg.norm(t.err[:2])
    act, pl = make(name, t, seed)
    ev, done, C, palm, cpu, o, rested = Events(t, test, seed), False, [], [palm_frame(t.m, t.d, "right")[0].copy()], 0.0, t.obs(), 0
    while not done:
        c = time.process_time(); a = act(o); cpu += time.process_time() - c
        ev()
        o, done, i = t.step(a)
        palm.append(palm_frame(t.m, t.d, "right")[0].copy())
        rested += t.clock > 0
        if t.height() > 0.02:
            C.append(t.contacts() > 0.3)
    t.d.xfrc_applied[:] = 0
    C = np.array(C) if C else np.zeros((0, 8), bool)
    r = dict(method=name, seed=seed, test=test, success=bool(i["success"]), fell=bool(i["fell"]), t=round(i["t"], 2), event=round(ev.applied, 3), lifted=bool(t.lifted), seated=bool(i["seated"]),
             off_mm=round(i["goal_err"] * 1000, 1), h_mm=round(i["h"] * 1000, 1), push_N=round(i["push"], 1), force_N=round(i["fmax"], 1), report_err_mm=round(1000 * float(np.linalg.norm(t.err[:2])), 1),
             search_s=round(rested * 0.04, 2), jerk=round(float(np.sqrt((np.diff(palm, 3, axis=0) ** 2).sum(1).mean())) / 0.04 ** 3, 1), cpu_ms=round(1000 * cpu / t.k, 2))
    if len(C):
        r.update(thumb=round(float(C[:, 0].mean()), 3), tips=round(float(C[:, 1:5].sum(1).mean()), 2), other=round(float(C[:, 5:].any(1).mean()), 3))
    if pl:
        r["skills_used"] = dict(pl.count); r["tries"] = pl.tries
    t.aim = np.zeros(2)
    return r


def summary(out):
    S = {}
    for f in sorted(out.glob("*.jsonl")):
        R = [json.loads(x) for x in f.read_text().splitlines()]
        for test in TESTS:
            E = sorted((r for r in R if r["test"] == test), key=lambda r: r["seed"])
            if not E:
                continue
            W = [r for r in E if r["success"]]
            med = lambda k: round(float(np.median([r[k] for r in W if k in r])), 3) if W else None
            S.setdefault(E[0]["method"], {})[test] = dict(n=len(E), successes=len(W), wilson95=wilson(len(W), len(E)), event_full=sum(r["event"] > .99 for r in E), never_lifted=sum(not r["lifted"] for r in E),
                fell=sum(r["fell"] for r in E), time_s=med("t"), search_s=med("search_s"), thumb_tip=med("thumb"), fingertips=med("tips"), other_parts=med("other"), push_N=med("push_N"), force_N=med("force_N"),
                jerk=med("jerk"), cpu_ms=round(float(np.mean([r["cpu_ms"] for r in E])), 2), failed=[r["seed"] for r in E if not r["success"]])
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    for m, v in S.items():
        for k, r in v.items():
            print(f"RESULT {m:16s} {k:5s} {r['successes']}/{r['n']} CI {r['wilson95']} event={r['event_full']} neverlifted={r['never_lifted']} fell={r['fell']} t={r['time_s']} search={r['search_s']} thumb={r['thumb_tip']} tips={r['fingertips']} other={r['other_parts']} push={r['push_N']} jerk={r['jerk']} cpu={r['cpu_ms']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("methods", nargs="*"); ap.add_argument("--first", type=int, default=170000); ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", default="results_insert"); ap.add_argument("--tests", nargs="*", default=TESTS); ap.add_argument("--summary", action="store_true")
    A = ap.parse_args()
    out = HERE / A.out; out.mkdir(parents=True, exist_ok=True)
    if not A.summary:
        name = lambda m: out / f"{m.replace(':', '-')}.jsonl"
        have = {(r["method"], r["seed"], r["test"]) for m in A.methods if name(m).exists() for r in map(json.loads, name(m).read_text().splitlines())}
        jobs = [j for m in A.methods for q in A.tests for s in range(A.first, A.first + A.count) if (j := (m, s, q)) not in have]
        with get_context("spawn").Pool(A.workers) as p:
            for r in p.imap_unordered(episode, jobs):
                with open(name(r["method"]), "a") as f:
                    f.write(json.dumps(r) + "\n")
    summary(out)
