"""Rule-based planner for the insertion task. It picks one of three skills, checks the effect with measured numbers and retries.

    fetch    take the plug and bring it upright and turned above the reported hole (also: put it down and take a new grip)
    insert   lower it, feel for the hole, push it in
    let_go   open the hand and back off

The planner does not know who carries a skill out. HandSkills runs the motions of insert_skills.py; LearnedSkills runs one
trained network per skill (insert_imitate.py --skills). So "rule-based planner" and "planner + learned skills" share every rule below.
What a retry changes: when the peg has not dropped in after a while, the planner lifts it and aims a few millimetres beside the
reported hole, on a ring of tries, because the report may be wrong. Nothing here is learned and no language model is used.

    python insert_planner.py 10 [none|block|blind|pull] [--log] [--learned runs/NAME]

Concepts used: observe-decide-check loop; preconditions and effects of classical planning; options (temporally extended skills).
"""
from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass

import numpy as np

from insert import BLOCK_H, DT, Events, InsertTask, palm_frame
from insert_skills import InsertSkills

RULES = dict(patience=4.4, near=0.006, turn=0.05, ring=0.0035, lean=0.94, give_up=2.4)
PHASES = dict(fetch=("pre", "reach", "close", "lift", "carry", "down", "open"), insert=("lower", "search", "seat"), let_go=("release", "retreat"))
SKILL_OF = {p: k for k, v in PHASES.items() for p in v}


@dataclass
class Look:
    t: float
    tip: np.ndarray        # lower face of the peg, height above the bench
    up: float
    off: float             # peg to the aimed point, horizontally
    turn: float
    touch: np.ndarray
    held: bool
    speed: float
    goal: np.ndarray       # reported hole, without the aim offset

    @property
    def deep(self):
        return self.tip[2] < BLOCK_H - 0.006 and np.linalg.norm(self.tip[:2] - self.goal) < 0.016 and self.up > 0.97

    @property
    def seated(self):
        return self.tip[2] < 0.004 and np.linalg.norm(self.tip[:2] - self.goal) < 0.016 and self.up > 0.985

    def text(self):
        where = "in the hole" if self.seated else "partly in" if self.deep else f"{self.tip[2] * 1000:.0f} mm up, {self.off * 1000:.0f} mm off"
        return f"plug {where}, {int((self.touch[:5] > .3).sum())}/5 fingertips"


class HandSkills:
    """The motions of the hand-written controller, started skill by skill."""

    def __init__(self, task, **kw):
        self.sk = InsertSkills(task, **kw)

    def reset(self):
        self.sk.reset(); self.sk.rel = None

    def start(self, name, look):
        sk, t = self.sk, self.sk.t
        if SKILL_OF[sk.phase] == name and name != "fetch":
            return
        if name == "fetch":
            if look.held and look.tip[2] > 0.004:
                if sk.rel is None:
                    sk.begin_hold(t.poses.plug()[0], palm_frame(t.m, t.d, "right")[0])
                sk.go("carry")
            else:
                sk.corr = np.zeros(3); sk.go("open" if look.touch.max() > 0.3 else "pre")
        else:
            sk.go("lower" if name == "insert" else "release")

    def act(self, name, obs):
        a = self.sk.act()
        if name == "fetch" and SKILL_OF[self.sk.phase] == "insert":     # wait above the hole for the planner's word
            self.sk.go("carry")
        return a

    @property
    def now(self):
        return SKILL_OF[self.sk.phase]


class LearnedSkills:
    """One trained network per skill; the planner's word is the only thing that switches between them."""

    def __init__(self, nets):
        self.nets, self.now = nets, "fetch"

    def reset(self):
        self.now = "fetch"

    def start(self, name, look):
        self.now = name

    def act(self, name, obs):
        return self.nets[name](obs)


class Planner:
    def __init__(self, task: InsertTask, skills=None, **kw):
        self.t, self.ex, self.p = task, skills or HandSkills(task), {**RULES, **kw}
        self.reset()

    def reset(self):
        self.ex.reset()
        self.skill, self.k0, self.log, self.count, self.tries = None, 0, [], Counter(), 0
        self.t.aim = np.zeros(2)

    def look(self) -> Look:
        t = self.t
        b, R = t.poses.plug()
        f, e = t.touch(), t.tip()
        return Look(t.k * DT, e, float(R[2, 2]), float(np.linalg.norm(e[:2] - t.goal)), abs(t.turn()), f,
                    bool(f[0] > 0.3 and (f[1:5] > 0.3).sum() >= 1), float(np.linalg.norm(t.d.qvel[t.vb:t.vb + 3])), t.goal - t.aim)

    # ---- rules: first match wins
    def choose(self, o: Look):
        if o.seated:
            return "let_go", "the plug is at the bottom of the hole"
        if o.held and o.deep:
            return "insert", "the peg is in the hole, push on"
        if o.held and o.tip[2] > BLOCK_H - 0.003 and o.off < self.p["near"] and o.turn < self.p["turn"] and o.up > 0.99:
            return "insert", "held right above the hole and turned to it"
        return "fetch", "bring it above the hole" if o.held else "the plug is not in the hand"

    def check(self, o: Look):
        """None = carry on, else (worked, what happened)."""
        s, T = self.skill, (self.t.k - self.k0) * DT
        if s == "fetch":
            if self.choose(o)[0] == "insert" and T > 0.2 and o.tip[2] > BLOCK_H + 0.02 and o.speed < 0.12 or o.held and o.deep:
                return True, "above the hole"
            return (False, "took too long") if T > 7 else None
        if s == "insert":
            if o.seated:
                return True, "it is in"
            if np.linalg.norm(o.goal - self.goal0) > 0.01:
                return False, "the block moved"
            if T > 0.4 and o.touch[:5].max() < 0.05:
                return False, "lost the plug"
            if o.up < self.p["lean"]:
                return False, "the plug leans too far"
            if o.off > 0.018:
                return False, "slid away from the hole"
            if T > self.p["patience"] and not o.deep:
                return False, "no hole found here"
            if T > self.p["patience"] + self.p["give_up"]:
                return False, "stuck half way"
            return None
        if T > 1.0 and not o.seated:
            return False, "it did not stay in"
        return (True, "done") if T > 4 else None

    def act(self, obs):
        o = self.look()
        if self.skill is not None:
            r = self.check(o)
            if r is None and self.skill == "insert" and self.ex.now != "insert" and not o.seated:
                r = False, "the skill gave up"
            if r is not None:
                self.log[-1].update(ok=r[0], result=r[1])
                if not r[0] and r[1] in ("no hole found here", "the plug leans too far", "slid away from the hole", "stuck half way", "the skill gave up"):
                    self.tries += 1                                  # look a little beside the reported place next time
                    a = 2.4 * self.tries
                    self.t.aim = self.p["ring"] * np.array([np.cos(a), np.sin(a)])
                elif r[1] == "the block moved":
                    self.t.aim, self.tries = np.zeros(2), 0
                failed, self.skill = not r[0], None
                name, why = self.choose(self.look())
                if failed and self.log[-1]["skill"] == "insert" and name == "insert":
                    name, why = "fetch", "lift it off and aim again"
                self.begin(name, why, o)
        else:
            self.begin(*self.choose(o), o)
        return self.ex.act(self.skill, obs)

    def begin(self, name, why, o):
        self.skill, self.k0, self.goal0 = name, self.t.k, o.goal.copy()
        self.count[name] += 1
        self.ex.start(name, self.look())
        self.log.append(dict(t=round(o.t, 2), sees=o.text(), skill=name, reason=why, ok=None, result=""))


def run(t, seed, kind="none", planner=None):
    o = t.reset(seed)
    pl, ev, done = planner or Planner(t), Events(t, kind, seed), False
    pl.reset()
    o = t.obs()
    while not done:
        a = pl.act(o); ev()
        o, done, i = t.step(a)
    i.update(log=pl.log, tries=pl.tries)
    t.aim = np.zeros(2)
    return i


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    A = sys.argv[1:]
    kinds = [k for k in A if k in Events.KINDS] or ["none"]
    t, ex = InsertTask(), None
    if "--learned" in A:
        import pickle
        from imitate import forward
        P = pickle.load(open(A[A.index("--learned") + 1] + "/best.pkl", "rb"))
        ex = LearnedSkills({k: (lambda o, k=k: forward(P[k], o)) for k in P})
    pl = Planner(t, ex)
    for kind in kinds:
        ok = []
        for s in range(int(A[0])):
            i = run(t, s, kind, pl); ok.append(i["success"])
            if "--log" in A or not i["success"]:
                print(kind, s, "OK" if i["success"] else "FAIL", f"t={i['t']:.1f} err={i['goal_err'] * 1000:.1f}mm h={i['h'] * 1000:.0f}", *(f"\n    {e['t']:5.2f} {e['skill']:7s}{e['sees']} | {e['reason']} -> {e['result']}" for e in i["log"][-7:]))
        print("RESULT planner", kind, sum(ok), "/", len(ok), flush=True)
