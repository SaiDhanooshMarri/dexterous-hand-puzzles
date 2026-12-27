"""Held-out test: every method drives the same 100 starts (seeds 70000-70099) that no method was tuned or trained on.

    python evaluate.py agentic skills imitation mpc --workers 4        resumable; one line per episode in results/heldout_*.jsonl
    python evaluate.py agentic skills imitation --disturb goal         extra test: the coaster is moved (also: bottle, slip)
    python evaluate.py --summary                                       only rebuild results/heldout.json

Seeds: 0-39 tuning, 20000+ imitation rollouts, 60000+ validation, 70000-70099 this test.
A policy is a function make(task, seed) -> act(obs) -> action; add a method by adding one entry to METHODS.

Per episode: success (the shared rule in task.py), time, placement error, peak fingertip force, slips, planning compute.
A slip is counted when the bottle, more than 1 cm above the bench, sinks over 35 mm in the hand or loses all touch.
The same measurement is applied to every method from outside, so no method reports on itself.

    python evaluate.py --table                                         results/comparison.json + a printed table over all tests

How the methods are compared: the plain test is close to 100 % for several methods, so the main comparison is the three
disturbed tests, then time, force, smoothness, compute and training cost. That choice was made after the first results of
imitation, skills and planner, and before any PPO result. The disturbances were fixed on the tuning seeds before any
held-out run. Smoothness and handling measures were added later; the same episodes were then repeated to measure them.
The first version of "coaster moved" and "bottle moved" came too late for the PPO policies: one never lifted the bottle high
enough to set off the first, and both touched the bottle before the second had finished. Both events were moved earlier and
every method was run again; "event" in each line is the share that was really applied.
ppo = started from demonstrations; ppo_gentle = the same plus calm-handling rewards and random nudges in training;
ppo_scratch = no demonstrations.
"Still placed 1 s later" was added after watching PPO, which lets go while the bottle still rocks; it is a second look
at the successes, not a change of the success rule.
Smoothness = RMS jerk of the palm position (m/s^3, third difference at 25 Hz) and mean change of the 12 actions per step.

Concepts used: Wilson score interval (Wilson 1927) for success rates; common random starts for a paired comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
FIRST, COUNT = 70000, 100
SLIP = 0.035


# ---------------------------------------------------------------- methods
def _agentic(task, seed):
    from agentic import Planner
    p = Planner(task)
    act = lambda o: p.act()
    act.planner = p                                # the film reads its decision log
    return act


def _skills(task, seed):
    from skills import Skills
    s = Skills(task)
    return lambda o: s.act()


MPC_SET = dict(sigma=0.2, lam=0.02, horizon=25)      # chosen on seeds 0-2 out of 4 settings
MPC_HEIGHT = 20.0


def _mpc(task, seed):
    """mpc.py plus one cost term. Its score is flat above 8 cm, so on the tuning seeds it held the bottle 35 cm above the
    coaster and never came down; here every metre above 8 cm costs MPC_HEIGHT points."""
    import mpc
    if not hasattr(mpc, "plain_potential"):
        mpc.plain_potential = base = mpc.potential

        def potential(pp, px, py, pz, b, up, t, goal, lifted, rest_z):
            high = np.clip(b[..., 2] - rest_z - 0.08, 0, 0.5)
            return base(pp, px, py, pz, b, up, t, goal, lifted, rest_z) - MPC_HEIGHT * high
        mpc.potential = potential
    c = mpc.MPC(task, seed=seed, threads=int(os.environ.get("MPC_THREADS", 1)), **MPC_SET)
    return lambda o: c.act()


def _imitation(task, seed):
    from imitate import forward
    P = pickle.load(open(os.environ.get("IMITATION", HERE / "runs" / "imitation" / "best.pkl"), "rb"))
    return lambda o: forward(P, o)


def _ppo_from(run):
    def make(task, seed):
        """Mean action of a ppo.py checkpoint in plain numpy (reading the file still needs JAX installed)."""
        c = pickle.load(open(HERE / "runs" / run / "best.pkl", "rb"))
        P, m, sd = c["par"]["params"], np.array(c["st"][0]), np.sqrt(np.array(c["st"][1]) + 1e-6)
        L = [(np.array(P[f"Dense_{i}"]["kernel"]), np.array(P[f"Dense_{i}"]["bias"])) for i in (0, 1, 2, 6)]

        def act(o):
            x = np.clip((o - m) / sd, -8, 8)
            for W, b in L[:-1]:
                x = x @ W + b
                x = np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)
            return np.clip(x @ L[-1][0] + L[-1][1], -1, 1)
        return act
    return make


METHODS = dict(ppo_gentle=_ppo_from("ppo_gentle"), ppo=_ppo_from("ppo_demo_bc"), ppo_scratch=_ppo_from("ppo_scratch"), imitation=_imitation, mpc=_mpc, agentic=_agentic, skills=_skills)


# ---------------------------------------------------------------- one episode
class SlipMeter:
    def __init__(self, task):
        self.t, self.ref, self.on, self.n = task, None, False, 0

    def update(self):
        from station import palm_frame
        t = self.t
        b = t.bottle()[0]
        dz = b[2] - palm_frame(t.m, t.d, "right")[0][2]
        if b[2] - t.rest_z < 0.010:                # on the bench: start afresh
            self.ref, self.on = None, False
            return
        if self.ref is None:
            self.ref = dz
        bad = self.ref - dz > SLIP or t.touch().max() < 1e-3
        self.n += bad and not self.on
        self.on = self.on or bad


class StyleMeter:
    """How the bottle is handled, measured from outside. "Carrying" = bottle more than 2 cm above the bench.
    opposition: angle seen from the bottle axis between the thumb tip and the middle of the touching fingertips, counted
    only while the thumb tip touches (180 degrees = a true pinch). early release: at the last fingertip contact the
    bottle is still more than 3 mm up, faster than 5 cm/s, or leaning more than 5.7 degrees."""

    def __init__(self, task):
        m = task.m
        self.t, self.C, self.last, self.v = task, [], None, 0.0
        self.sid = [m.site(f"r_{n}_tip").id for n in ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")]

    def update(self):
        t = self.t
        b, Rb = t.bottle()
        f, h = t.touch(), b[2] - t.rest_z
        if f.max() > 0.05 and t.lifted:
            sp = float(np.linalg.norm(t.d.qvel[t.vb:t.vb + 3]))
            self.last = (h * 1000, sp, float(Rb[2, 2]))
        if h > 0.02:
            on = f[:5] > 0.3
            ang = np.nan
            if on[0] and on[1:].any():
                D = (t.d.site_xpos[self.sid] - b) @ Rb[:, :2]           # around the bottle axis
                D /= np.linalg.norm(D, axis=1, keepdims=True)
                g = D[1:][on[1:]].mean(0)
                ang = np.degrees(np.arccos(np.clip(D[0] @ g / max(np.linalg.norm(g), 1e-9), -1, 1)))
            self.C.append((on[1:].sum(), on[0], f[5] > 0.3, ang))

    def result(self):
        out = dict(carry_fingers=None, thumb_tip_share=None, thumb_side_share=None, opposition_deg=None, release=None, early_release=None)
        if self.C:
            C = np.array(self.C, float)
            out.update(carry_fingers=round(float(C[:, 0].mean()), 2), thumb_tip_share=round(float(C[:, 1].mean()), 3),
                       thumb_side_share=round(float(C[:, 2].mean()), 3))
            if np.isfinite(C[:, 3]).any():
                out["opposition_deg"] = round(float(np.nanmean(C[:, 3])), 1)
        if self.last:
            h, v, up = self.last
            out.update(release=[round(h, 1), round(v, 3), round(up, 4)], early_release=bool(h > 3 or v > 0.05 or up < 0.995))
        return out


_TASK = None


def episode(job):
    global _TASK
    from task import Task
    name, seed, disturb = job
    from agentic import Disturb
    _TASK = _TASK or Task()
    t = _TASK
    o = t.reset(seed)
    start = hashlib.sha1(np.round(np.r_[t.d.qpos, t.goal], 9).tobytes()).hexdigest()[:10]
    act, slip, wall, cpu, done = METHODS[name](t, seed), SlipMeter(t), [], [], False
    style = StyleMeter(t)
    event = Disturb(t, disturb, seed)               # same event for every method; not part of the planning time
    from station import palm_frame
    palm, acts = [palm_frame(t.m, t.d, "right")[0].copy()], []
    while not done:
        w, c = time.perf_counter(), time.process_time()
        a = act(o)
        wall.append(time.perf_counter() - w); cpu.append(time.process_time() - c)
        event()
        o, done, i = t.step(a)
        slip.update(); style.update()
        palm.append(palm_frame(t.m, t.d, "right")[0].copy()); acts.append(np.clip(a, -1, 1))
    st, stays = style.result(), None
    st["peak_palm_speed"] = round(float(np.linalg.norm(np.diff(palm, axis=0), axis=1).max()) / 0.04, 3)
    if i["success"]:                               # one more second with the last command held: does the bottle stay there?
        import mujoco
        mujoco.mj_step(t.m, t.d, 250)
        b, Rb = t.bottle()
        stays = bool(np.linalg.norm(b[:2] - t.goal) < 0.03 and Rb[2, 2] > 0.99)
    return dict(method=name, seed=seed, stays=stays, disturb=disturb, event=round(event.applied, 2), start=start, success=i["success"], fell=i["fell"], t=round(i["t"], 2),
                goal_err_mm=round(i["goal_err"] * 1000, 1), max_h_mm=round(i["max_h"] * 1000), peak_force_N=round(i["fmax"], 2),
                slips=int(slip.n),
                jerk=round(float(np.sqrt((np.diff(palm, 3, axis=0) ** 2).sum(1).mean())) / 0.04 ** 3, 2),
                action_change=round(float(np.abs(np.diff(acts, axis=0)).mean()), 4), wall_ms=round(1000 * float(np.mean(wall)), 3), wall_ms_max=round(1000 * float(np.max(wall)), 3),
                cpu_ms=round(1000 * float(np.mean(cpu)), 3), **st)


# ---------------------------------------------------------------- summary
def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(max(0, m - h)), 4), round(float(min(1, m + h)), 4)]


def summarise(prefix):
    import mujoco
    res, starts = {}, {}
    for f in sorted(OUT.glob(f"{prefix}_*.jsonl")):
        E = sorted((json.loads(x) for x in f.read_text().splitlines()), key=lambda e: e["seed"])
        if not E:
            continue
        for e in E:
            assert starts.setdefault(e["seed"], e["start"]) == e["start"], f"seed {e['seed']}: different start for {f.name}"
        S = [e for e in E if e["success"]]
        med = lambda k, L, n=2: round(float(np.median([e[k] for e in L if e.get(k) is not None])), n) if any(e.get(k) is not None for e in L) else None
        style = None
        if "early_release" in E[0]:                # handling, over the successful episodes
            style = dict(peak_palm_speed_m_s=med("peak_palm_speed", S), fingers_touching=med("carry_fingers", S),
                         thumb_tip_share_of_carry=med("thumb_tip_share", S), thumb_side_share_of_carry=med("thumb_side_share", S),
                         thumb_opposition_deg=med("opposition_deg", S, 0), early_releases=sum(bool(e["early_release"]) for e in S),
                         release_speed_m_s=round(float(np.median([e["release"][1] for e in S if e["release"]])), 3) if S else None)
        res[E[0]["method"]] = dict(
            seeds=[E[0]["seed"], E[-1]["seed"]], n=len(E), successes=len(S), success=round(len(S) / len(E), 4), wilson95=wilson(len(S), len(E)),
            time_s_median=med("t", S), placement_error_mm_median=med("goal_err_mm", S),
            placement_error_mm_p90=round(float(np.percentile([e["goal_err_mm"] for e in S], 90)), 1) if S else None,
            peak_force_N_median=med("peak_force_N", E), peak_force_N_max=max(e["peak_force_N"] for e in E),
            slips=sum(e["slips"] for e in E), episodes_with_slip=sum(e["slips"] > 0 for e in E), knocked_over=sum(e["fell"] for e in E),
            event_fully_applied=sum(e["event"] > 0.99 for e in E) if "event" in E[0] else None,
            still_placed_1s_later=sum(bool(e["stays"]) for e in S),
            palm_jerk_rms_median=med("jerk", E), action_change_median=round(float(np.median([e["action_change"] for e in E])), 4),
            handling=style,
            planning_wall_ms_per_step=round(float(np.mean([e["wall_ms"] for e in E])), 3),
            planning_cpu_ms_per_step=round(float(np.mean([e["cpu_ms"] for e in E])), 3), failed_seeds=[e["seed"] for e in E if not e["success"]])
    note = ("time and placement error: successful episodes only; force, slips and compute: all episodes; control step = 40 ms; "
            "planning compute is measured on one CPU core per method (MPC could be spread over several)")
    (OUT / f"{prefix}.json").write_text(json.dumps(dict(mujoco=mujoco.__version__, note=note, methods=res), indent=1))
    for k, r in res.items():
        print(f"RESULT {k:10s} {r['successes']}/{r['n']}  95% CI {r['wilson95']}  event={r['event_fully_applied']} 1s later={r['still_placed_1s_later']} t={r['time_s_median']}s jerk={r['palm_jerk_rms_median']} err={r['placement_error_mm_median']}mm "
              f"force={r['peak_force_N_median']}N slips={r['slips']} wall={r['planning_wall_ms_per_step']}ms cpu={r['planning_cpu_ms_per_step']}ms failed={r['failed_seeds']}")


TRAINED = dict(imitation="imitation", ppo="ppo_demo_bc", ppo_gentle="ppo_gentle", ppo_scratch="ppo_scratch")


def training_cost(method):
    """Read from the training logs, so the numbers cannot drift from what was run."""
    f = HERE / "runs" / TRAINED.get(method, "-") / "log.jsonl"
    if not f.exists():
        return "none (no training)" if method not in TRAINED else "log not available"
    R = [json.loads(x) for x in f.read_text().splitlines()]
    if "steps" in R[-1]:
        return f"{R[-1]['min']:.0f} min on one GPU, {R[-1]['steps'] / 1e6:.0f} million simulated steps"
    return f"{sum(x['s'] for x in R) / 60:.0f} min, {R[-1]['n'] / 1e3:.0f} thousand labelled steps"


def table():
    T, tests = {}, {"plain": "heldout", "coaster moved": "heldout-goal", "bottle moved": "heldout-bottle", "bottle pulled": "heldout-slip"}
    for test, prefix in tests.items():
        f = OUT / f"{prefix}.json"
        for k, r in (json.loads(f.read_text())["methods"] if f.exists() else {}).items():
            T.setdefault(k, {})[test] = r
    out = {}
    for k, t in T.items():
        D = [t[n] for n in tests if n != "plain" and n in t]
        a, n = sum(r["successes"] for r in D), sum(r["n"] for r in D)
        out[k] = dict(disturbed_successes=a, disturbed_n=n, disturbed_wilson95=wilson(a, n), training=training_cost(k), tests=t)
    print("| Method | Peak palm speed m/s | Fingers touching | Thumb tip, share of carry | Thumb side, share of carry | Thumb opposition deg | Early releases | Release speed m/s |")
    print("|---|---|---|---|---|---|---|---|")
    for k, o in out.items():
        y = (o["tests"].get("plain") or {}).get("handling")
        if y and o["tests"]["plain"]["successes"]:
            print(f"| {k} | " + " | ".join(str(y[q]) for q in list(y)[:5]) + f" | {y['early_releases']}/{o['tests']['plain']['successes']} | {y['release_speed_m_s']} |")
    (OUT / "comparison.json").write_text(json.dumps(out, indent=1))
    print("| Method | Disturbed, all | " + " | ".join(tests) + " | Plain, still placed 1 s later | Time s | Peak force N | Palm jerk m/s3 | Compute ms/step | Training |")
    print("|" + "---|" * (len(tests) + 8))
    for k, o in sorted(out.items(), key=lambda x: -x[1]["disturbed_wilson95"][0]):
        p = o["tests"].get("plain") or next(iter(o["tests"].values()))
        c = [f"{o['tests'][n]['successes']}/{o['tests'][n]['n']}" if n in o["tests"] else "-" for n in tests]
        lo, hi = o["disturbed_wilson95"]
        print(f"| {k} | {o['disturbed_successes']}/{o['disturbed_n']} ({lo * 100:.0f}-{hi * 100:.0f}%) | " + " | ".join(c) +
              f" | {p['still_placed_1s_later']}/{p['n']} | {p['time_s_median']} | {p['peak_force_N_median']} | {p['palm_jerk_rms_median']} | {p['planning_cpu_ms_per_step']} | {o['training']} |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="*", choices=[[], *METHODS])
    ap.add_argument("--first", type=int, default=FIRST); ap.add_argument("--count", type=int, default=COUNT)
    ap.add_argument("--workers", type=int, default=1); ap.add_argument("--summary", action="store_true"); ap.add_argument("--table", action="store_true")
    ap.add_argument("--name", default="heldout", help="file prefix; use another one for tuning seeds")
    ap.add_argument("--disturb", default="none", choices=["none", "goal", "bottle", "slip"])
    A = ap.parse_args()
    if A.disturb != "none":
        A.name += "-" + A.disturb
    OUT.mkdir(exist_ok=True)
    if A.table:
        table(); raise SystemExit
    for name in ([] if A.summary else A.methods):
        f = OUT / f"{A.name}_{name}.jsonl"
        have = {json.loads(x)["seed"] for x in f.read_text().splitlines()} if f.exists() else set()
        jobs = [(name, s, A.disturb) for s in range(A.first, A.first + A.count) if s not in have]
        with get_context("spawn").Pool(A.workers) as pool, open(f, "a") as out:
            for e in pool.imap_unordered(episode, jobs):
                out.write(json.dumps(e) + "\n"); out.flush()
    summarise(A.name)
