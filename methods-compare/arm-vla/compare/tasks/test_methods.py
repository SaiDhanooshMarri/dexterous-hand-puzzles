"""Held-out test of one task: 100 starts, plain and three disturbances, the same for every method.

    python test_methods.py insert planner im_s0 im_s1 ppo_s0 planner_sk_s0 --workers 4        resumable
    python test_methods.py insert ppo_s0 --validation --out runs/insert/val                      validation starts
    python test_methods.py insert --summary

Method names: planner = rule-based planner with the hand-written motions; script = those motions without the planner;
mpc; im_* and ppo_* = runs/<task>/<name>/best.pkl; planner_sk_* = the same planner with the networks of runs/<task>/sk_*.
All measures are taken from outside, with simulator values no method can see. Concepts used: Wilson score interval; common random starts.
"""
import argparse, json, pickle, time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from registry import HERE, TASKS, read                                               # noqa: E402
from evaluate import wilson                                                   # noqa: E402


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


def make(task, name, t, seed):
    """name -> (policy(obs) -> action, planner or None)"""
    from imitate import forward
    E = TASKS[task]
    if name == "script":
        s = E.skills(t)
        return lambda o: s.act(), None
    if name == "mpc":
        from importlib import import_module
        return import_module(f"{task}_mpc").MPC(t, seed=seed).act, None
    if name.startswith("planner"):
        ex = None
        if name != "planner":
            P = pickle.load(open(HERE / "runs" / task / name[8:] / "best.pkl", "rb"))
            ex = E.planner_module.LearnedSkills({k: (lambda o, k=k: forward(P[k], o)) for k in P})
        p = E.planner(t, ex)
        return p.act, p
    run, _, snap = name.partition(":")                                       # ppo_s0:snap_00400 = one snapshot
    f = HERE / "runs" / task / run / f"{snap or 'best'}.pkl"
    if name.startswith("im"):
        P = pickle.load(open(f, "rb"))
        return lambda o: forward(P, o), None
    return ppo_policy(f), None


def episode(job):
    global T
    import warnings; warnings.filterwarnings("ignore")
    from station import palm_frame
    task, name, seed, test = job
    if "T" not in globals():
        T = TASKS[task].task()
    t = T
    t.reset(seed)
    act, pl = make(task, name, t, seed)
    ev, done, C, palm, cpu, o, rested = TASKS[task].events(t, test, seed), False, [], [palm_frame(t.m, t.d, "right")[0].copy()], 0.0, t.obs(), 0
    while not done:
        c = time.process_time(); a = act(o); cpu += time.process_time() - c
        ev()
        o, done, i = t.step(a)
        palm.append(palm_frame(t.m, t.d, "right")[0].copy())
        rested += getattr(t, "clock", 0) > 0
        if t.height() > 0.02 and (task != "stack" or t.stage < 2):
            C.append(t.contacts() > 0.3)
    t.d.xfrc_applied[:] = 0
    C = np.array(C) if C else np.zeros((0, 8), bool)
    r = dict(method=name, seed=seed, test=test, success=bool(i["success"]), fell=bool(i["fell"]), t=round(i["t"], 2), event=round(ev.applied, 3), lifted=bool(i["max_h"] > 0.04), force_N=round(i["fmax"], 1),
             jerk=round(float(np.sqrt((np.diff(palm, 3, axis=0) ** 2).sum(1).mean())) / 0.04 ** 3, 1), cpu_ms=round(1000 * cpu / t.k, 2))
    if task == "insert":
        r.update(seated=bool(i["seated"]), off_mm=round(i["goal_err"] * 1000, 1), h_mm=round(i["h"] * 1000, 1), push_N=round(i["push"], 1), search_s=round(rested * 0.04, 2))
    if task == "pour":
        r.update(miss_ml=round(float(i["miss"]), 1), spilled_ml=round(float(i["spilled"]), 1))
    if task == "stack":
        r.update(tower=int(i["tower"]), off_mm=round(1000 * max(i["off1"], i["off2"]), 1))
    if len(C):
        r.update(thumb=round(float(C[:, 0].mean()), 3), tips=round(float(C[:, 1:5].sum(1).mean()), 2), other=round(float(C[:, 5:].any(1).mean()), 3))
    if pl:
        r["skills_used"] = dict(pl.count); r["tries"] = getattr(pl, "tries", None)
    if hasattr(t, "aim"):
        t.aim = np.zeros(2)
    return r


def summary(out, tests):
    S = {}
    for f in sorted(out.glob("*.jsonl")):
        R = read(f)
        for test in tests:
            E = sorted((r for r in R if r["test"] == test), key=lambda r: r["seed"])
            if not E:
                continue
            W = [r for r in E if r["success"]]
            med = lambda k: round(float(np.median([r[k] for r in W if k in r])), 3) if any(k in r for r in W) else None
            S.setdefault(E[0]["method"], {})[test] = dict(n=len(E), successes=len(W), wilson95=wilson(len(W), len(E)), event_full=sum(r["event"] > .99 for r in E), never_lifted=sum(not r["lifted"] for r in E),
                fell=sum(r["fell"] for r in E), one_cup_or_more=sum(r["tower"] > 0 for r in E) if "tower" in E[0] else None, off_mm=med("off_mm"), miss_ml=round(float(np.median([abs(r["miss_ml"]) for r in W])), 1) if W and "miss_ml" in W[0] else None, spilled_ml=med("spilled_ml"), time_s=med("t"), search_s=med("search_s"), thumb_tip=med("thumb"), fingertips=med("tips"), other_parts=med("other"), push_N=med("push_N"), force_N=med("force_N"),
                jerk=med("jerk"), cpu_ms=round(float(np.mean([r["cpu_ms"] for r in E])), 2), failed=[r["seed"] for r in E if not r["success"]])
    (out / "summary.json").write_text(json.dumps(S, indent=1))
    for m, v in S.items():
        for k, r in v.items():
            print(f"RESULT {m:16s} {k:5s} {r['successes']}/{r['n']} CI {r['wilson95']} event={r['event_full']} neverlifted={r['never_lifted']} fell={r['fell']} t={r['time_s']} search={r['search_s']} off={r['off_mm']} cups1={r['one_cup_or_more']} miss={r['miss_ml']} spill={r['spilled_ml']} thumb={r['thumb_tip']} tips={r['fingertips']} other={r['other_parts']} push={r['push_N']} jerk={r['jerk']} cpu={r['cpu_ms']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("task", choices=list(TASKS)); ap.add_argument("methods", nargs="*"); ap.add_argument("--first", type=int); ap.add_argument("--validation", action="store_true"); ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", default=""); ap.add_argument("--tests", nargs="*"); ap.add_argument("--summary", action="store_true")
    A = ap.parse_args()
    E = TASKS[A.task]; A.tests = A.tests or E.tests
    A.first = A.first if A.first is not None else E.base + (60000 if A.validation else 70000)
    out = HERE / (A.out or f"results/{A.task}"); out.mkdir(parents=True, exist_ok=True)
    if not A.summary:
        name = lambda m: out / f"{m.replace(':', '-')}.jsonl"
        have = {(r["method"], r["seed"], r["test"]) for m in A.methods if name(m).exists() for r in read(name(m))}
        jobs = [(A.task, m, s, q) for m in A.methods for q in A.tests for s in range(A.first, A.first + A.count) if (m, s, q) not in have]
        with get_context("spawn").Pool(A.workers) as p:
            for r in p.imap_unordered(episode, jobs):
                f = name(r["method"])
                cut = f.exists() and f.stat().st_size and f.read_bytes()[-1:] != b"\n"          # an unfinished last line stays alone
                with open(f, "a") as h:
                    h.write("\n" * cut + json.dumps(r) + "\n")
    summary(out, E.tests)
