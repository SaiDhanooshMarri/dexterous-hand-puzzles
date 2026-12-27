"""Held-out test of the fingertip-grasp controller (skills_tip.py) with exactly the measurements of evaluate.py.

    python evaluate_tip.py --workers 8                    seeds 71000-71099, plain and the three disturbances, both controllers
    python evaluate_tip.py --methods ppo_tip --workers 8  the policy trained by ppo_tip.py (needs JAX to read the file)
    python evaluate_tip.py --first 73000 --methods ppo_tip2 ppo_tip imitation_tip skills_tip skills --out results_tip2 --workers 4
    python evaluate_tip.py --summary

These 100 starts are new: they were used neither for tuning nor in the main comparison. The old skill controller drives the
same starts, so the two can be compared pair by pair. Results go to results_tip/, the published results/ stay untouched.
Extra measure, from the contact list of the simulator: which part of the hand presses on the bottle (more than 0.3 N) while
it is more than 2 cm up. "clean hold" = thumb tip link and at least two fingertip links touch and nothing else does.
"held through the pull" = the bottle was not dropped or put down again between the pull and the coaster.
"""
import argparse
import json
import pickle
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import evaluate as E

OUT = Path(__file__).resolve().parent / "results_tip"
TESTS = dict(plain="none", goal="goal", bottle="bottle", pull="slip")


def episode(job):
    global TASKS
    import warnings; warnings.filterwarnings("ignore")
    from skills import Skills
    from skills_tip import TipSkills, TipTask
    from station import palm_frame
    from task import Task
    if "TASKS" not in globals():
        tip = TipTask()
        plain = TipTask()
        plain._ctrl = Task._ctrl.__get__(plain)              # same model and contact measure, ordinary hand mapping
        TASKS = dict(tip=tip, skills=plain)
    name, seed, test = job
    t, rec = TASKS.get(name, TASKS["tip"]), []

    def make(task, seed):
        if not name.startswith("skills"):                    # a trained policy: runs/<name>/best.pkl, fingertip hand mapping
            if name.startswith("imitation"):
                from imitate import forward
                P = pickle.load(open(E.HERE / "runs" / name / "best.pkl", "rb"))
                pol = lambda o: forward(P, o)
            else:
                pol = E._ppo_from(name)(task, seed)
            sk = SimpleNamespace(retries=0)
            sk.act = lambda: pol(sk.o)
        else:
            sk = (TipSkills if name == "skills_tip" else Skills)(task)
        make.sk = sk

        def act(o):
            z = task.bottle()[0][2]
            rec.append((z - task.rest_z, *task.contacts(), z - palm_frame(task.m, task.d, 'right')[0][2]))
            sk.o = o
            return sk.act()
        return act
    E.METHODS[name], E._TASK = make, t
    r = E.episode((name, seed, TESTS[test]))
    C = np.array(rec); h, F, rel = C[:, 0], C[:, 1:9], C[:, 9]
    up = h > 0.02
    on = F[up] > 0.3
    if up.any():
        r["hold"] = dict(clean=float((on[:, 0] & (on[:, 1:5].sum(1) >= 2) & ~on[:, 5:].any(1)).mean()), thumb_tip=float(on[:, 0].mean()), fingertips=float(on[:, 1:5].sum(1).mean()),
                         thumb_base=float(on[:, 5].mean()), palm=float(on[:, 6].mean()), other=float(on[:, 7].mean()), force=np.median(F[up], 0).round(2).tolist())
    i = np.where(h > 0.004)[0]
    if len(i):                                                # how far the bottle creeps down in the hand, first contact lift to last
        r['creep_mm'] = round(1000 * float(rel[max(i[0] - 1, 0)] - rel[i].min()), 1)
    i = np.where(h > 0.03)[0]
    if len(i):                                                # sank to the bench away from the coaster after it was first 3 cm up
        r["set_down_again"] = bool(((np.diff((h[i[0]:] > 0.01).astype(int)) == 1)).any())
    r.update(test=test, retries=int(make.sk.retries))
    return r


def summary():
    out = {}
    for f in sorted(OUT.glob("*_*.jsonl")):
        R = sorted((json.loads(x) for x in f.read_text().splitlines()), key=lambda e: e["seed"])
        S = [r for r in R if r["success"]]
        med = lambda g, L=S: round(float(np.median([g(r) for r in L])), 3) if L else None
        L = [r for r in S if "hold" in r]
        out.setdefault(R[0]["method"], {})[R[0]["test"]] = dict(
            n=len(R), successes=len(S), wilson95=E.wilson(len(S), len(R)), fell=sum(r["fell"] for r in R), failed_seeds=[r["seed"] for r in R if not r["success"]],
            clean_hold=med(lambda r: r["hold"]["clean"], L), thumb_tip=med(lambda r: r["hold"]["thumb_tip"], L), thumb_tip_p10=round(float(np.percentile([r["hold"]["thumb_tip"] for r in L], 10)), 3) if L else None, fingertips=med(lambda r: r["hold"]["fingertips"], L),
            thumb_base=med(lambda r: r["hold"]["thumb_base"], L), palm=med(lambda r: r["hold"]["palm"], L), other_links=med(lambda r: r["hold"]["other"], L),
            force_parts=np.median([r["hold"]["force"] for r in L], 0).round(1).tolist() if L else None,
            opposition_deg=med(lambda r: r["opposition_deg"], [r for r in L if r["opposition_deg"] is not None]), opposition_n=sum(r["opposition_deg"] is not None for r in L),
            peak_force_N=med(lambda r: r["peak_force_N"]), creep_mm=med(lambda r: r.get('creep_mm', 0)), jerk=med(lambda r: r["jerk"]), peak_palm_speed=med(lambda r: r["peak_palm_speed"]), time_s=med(lambda r: r["t"]),
            goal_err_mm=med(lambda r: r["goal_err_mm"]), early_releases=sum(bool(r["early_release"]) for r in S), stays=sum(bool(r["stays"]) for r in S),
            event_full=sum(r["event"] > .99 for r in R), retried=sum(r["retries"] > 0 for r in R), success_without_setting_down=sum(not r.get("set_down_again", True) for r in S))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    for m, T in out.items():
        for t, r in T.items():
            print("RESULT", m, t, json.dumps(r))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=71000); ap.add_argument("--count", type=int, default=100); ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results_tip"); ap.add_argument("--summary", action="store_true"); ap.add_argument("--methods", nargs="*", default=["skills_tip", "skills"])
    A = ap.parse_args()
    OUT = OUT.parent / A.out; OUT.mkdir(exist_ok=True)
    if not A.summary:
        have = {(r["method"], r["seed"], r["test"]) for f in OUT.glob("*.jsonl") for r in map(json.loads, f.read_text().splitlines())}
        jobs = [(m, s, t) for m in A.methods for t in TESTS for s in range(A.first, A.first + A.count) if (m, s, t) not in have]
        with get_context("spawn").Pool(A.workers) as p:
            for r in p.imap_unordered(episode, jobs):
                with open(OUT / f"{r['method']}_{r['test']}.jsonl", "a") as f:
                    f.write(json.dumps(r) + "\n")
    summary()
