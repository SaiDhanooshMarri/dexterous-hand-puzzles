"""Tables from the raw held-out episodes: one per task and the overview tasks x methods.

    python table.py            prints markdown and writes results/tables.md

Plain rules: a method with one version gets a 95 % Wilson interval; a method with several training seeds gets the mean over seeds, the
worst and best seed, and a 95 % interval from resampling the starts (the same 100 starts are shared by its seeds).
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from registry import read

HERE = Path(__file__).resolve().parent
ROWS = (("planner", "Rule-based planner"), ("planner_sk", "Planner + learned skills"), ("im", "Imitation"), ("ppo", "PPO from demonstrations"), ("mpc", "Model predictive control"), ("script", "Hand-written controller (teacher)"), ("scratch", "PPO without demonstrations"))
NAMES = dict(insert="Insertion by touch", stack="Stacking cups", pour="Pouring")
TESTS = dict(insert=dict(none="Undisturbed", block="Block slides", blind="Unreported knock", pull="8 N pull"), stack=dict(none="Undisturbed", base="Base cup slides", cup="Next cup slides", pull="8 N pull"),
             pour=dict(none="Undisturbed", cup="Cup slides", more="More is wanted", pull="4 N pull"))


def group(method):
    return next(k for k in ("scratch", "planner_sk", "planner", "script", "mpc", "ppo", "im") if method.startswith(k))


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / 2 / n) / d, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return max(0, c - h), min(1, c + h)


def rate(E, tests):
    """E: episodes of one group; -> (mean, low, high, worst seed, best seed, starts, versions)"""
    by, runs = defaultdict(list), defaultdict(list)
    for r in E:
        if r["test"] in tests:
            by[r["seed"]].append((r["test"], r["success"])); runs[r["method"]].append(r["success"])
    if not runs:
        return None
    m = [np.mean(v) for v in runs.values()]
    n = sum(map(len, runs.values()))
    if len(runs) == 1 and len(tests) == 1:
        lo, hi = wilson(sum(map(sum, runs.values())), n)
    else:
        s = np.array([np.mean([x[1] for x in v]) for v in by.values()])
        b = np.random.default_rng(0).choice(s, (4000, len(s))).mean(1)
        lo, hi = np.percentile(b, [2.5, 97.5])
        if s.min() == s.max():
            lo, hi = wilson(sum(map(sum, runs.values())) / len(runs), n / len(runs))
    return np.mean(m), lo, hi, min(m), max(m), len(by), len(runs)


def cell(x, seeds=True):
    if x is None:
        return "-"
    p = lambda v: f"{100 * v:.0f}"
    return f"{p(x[0])} % [{p(x[1])}-{p(x[2])}]" + (f", seeds {p(x[3])}-{p(x[4])}" if x[6] > 1 and seeds else "")


def load(task):
    G = defaultdict(list)
    for f in sorted((HERE / "results" / task).glob("*.jsonl")):
        for r in read(f):
            G[group(r["method"])].append(r)
    return G


if __name__ == "__main__":
    out, over = [], {}
    for task, name in NAMES.items():
        G = load(task)
        if not G:
            continue
        T = TESTS[task]; bad = [k for k in T if k != "none"]
        out += [f"## {name}", "", "| Method | " + " | ".join(T.values()) + " | Disturbed, all | Starts per test | Time |", "|" + "---|" * (len(T) + 4)]
        for k, label in ROWS:
            if k in G:
                E = G[k]
                over[task, k] = rate(E, ["none"]), rate(E, bad)
                t = [r["t"] for r in E if r["success"] and r["test"] == "none"]
                out.append(f"| {label} | " + " | ".join(cell(rate(E, [q])) for q in T) + f" | **{cell(rate(E, bad))}** | {len({r['seed'] for r in E if r['test'] == 'none'})} | {np.median(t):.1f} s |" if t else f"| {label} | " + " | ".join(cell(rate(E, [q])) for q in T) + f" | **{cell(rate(E, bad))}** | {len({r['seed'] for r in E if r['test'] == 'none'})} | - |")
        extra = dict(insert=(("push_N", "Peak push on the block (N)"), ("search_s", "Search time (s)")), stack=(("off_mm", "Largest offset (mm)"),), pour=(("miss_ml", "Off the wanted amount (ml)"), ("spilled_ml", "Spilled (ml)")))[task]
        out += ["", "| Handling, undisturbed successes, medians | Thumb tip on it | Fingertips on it | Other hand parts | Peak finger force | Palm jerk | " + " | ".join(b for _, b in extra) + " | Compute per action | Disturbance complete |", "|" + "---|" * (8 + len(extra))]
        for k, label in ROWS:
            W = [r for r in G.get(k, []) if r["success"] and r["test"] == "none"]
            if W:
                m = lambda q: float(np.median([abs(r[q]) for r in W if q in r]))
                D = [r for r in G[k] if r["test"] != "none"]
                out.append(f"| {label} | {100 * m('thumb'):.0f} % | {m('tips'):.1f} of 4 | {100 * m('other'):.0f} % | {m('force_N'):.1f} N | {m('jerk'):.0f} m/s³ | " + " | ".join(f"{m(a):.1f}" for a, _ in extra)
                           + f" | {np.mean([r['cpu_ms'] for r in G[k]]):.1f} ms | {sum(r['event'] > .99 for r in D)}/{len(D)} |")
        out.append("")
        rows = []                                                           # end card of the film
        for k, title in (("im", "Imitation"), ("ppo", "PPO from demonstrations"), ("mpc", "Model predictive control"), ("planner", "Rule-based planner"), ("planner_sk", "Planner + learned skills")):
            v = over.get((task, k))
            n = len({r["method"] for r in G[k]}) if v else 0
            rows.append((title, f"undisturbed {100 * v[0][0]:.0f} %,  disturbed {100 * v[1][0]:.0f} %" + (f"  (mean of {n} trainings)" if n > 1 else "") if v and v[1] else "not run"))
        (HERE / "results" / f"end_{task}.json").write_text(json.dumps(dict(head="100 held-out starts per test, the same for every method (25 for model predictive control)", rows=rows,
                                                               foot=["Rounds in this film were fixed beforehand on tuning starts. Object poses come from the simulator."])))
    done = [t for t in NAMES if any(q[0] == t for q in over)]
    out = ["## Overview: undisturbed / disturbed", "", "| Method | " + " | ".join(NAMES[t] for t in done) + " |", "|" + "---|" * (len(done) + 1)] + \
          [f"| {label} | " + " | ".join(f"{cell(over[t, k][0], False)} / **{cell(over[t, k][1], False)}**" if (t, k) in over else "-" for t in done) + " |" for k, label in ROWS] + [""] + out
    txt = "\n".join(out)
    (HERE / "results" / "tables.md").write_text(txt, encoding="utf-8")
    print(txt)
