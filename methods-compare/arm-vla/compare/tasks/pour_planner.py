"""Rule-based planner for pouring: four skills, chosen and checked by measured numbers.

    fetch        grasp the jug and lift it
    pour         bring the lip over the cup and let water run until the amount is nearly there
    bring_back   straighten up, carry the jug back to its mat and set it down
    let_go       open the hand and back off

    python pour_planner.py 10 [none|cup|more|pull] [--log] [--learned runs/NAME]

Concepts used: observe-decide-check loop; preconditions and effects of classical planning; options (temporally extended skills).
"""
from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass

import numpy as np

from pour import DT, MAT, Events, PourTask
from pour_skills import PourSkills

PHASES = dict(fetch=("pre", "reach", "close", "lift", "open"), pour=("over", "pour"), bring_back=("upright", "home", "lower", "settle"), let_go=("release", "retreat"))
SKILL_OF = {p: k for k, v in PHASES.items() for p in v}
RULES = dict(short=8.0, ahead=0.30, stop=0.64, patience=13.0)


@dataclass
class Look:
    t: float
    h: float
    lean: float            # degrees
    up: float
    home: float            # horizontal distance to the mat
    need: float
    flow: float
    spilled: float
    touch: np.ndarray
    held: bool

    @property
    def rests(self):
        return abs(self.h) < 0.004 and self.up > 0.995

    def text(self):
        return f"jug {self.h * 100:.0f} cm up, leaning {self.lean:.0f} deg, {self.need:.0f} ml missing, {self.flow:.0f} ml/s, {int((self.touch[:5] > .3).sum())}/5 fingertips"


class HandSkills:
    def __init__(self, task, **kw):
        self.sk = PourSkills(task, **kw)

    def reset(self):
        self.sk.reset()

    def start(self, name, look):
        sk = self.sk
        if name == "fetch" and sk.phase not in PHASES["fetch"]:
            sk.th = sk.yaw = 0.0
            sk.go("open" if look.touch.max() > 0.3 else "pre")
        elif name != "fetch" and SKILL_OF[sk.phase] != name:
            sk.go(dict(pour="over", bring_back="upright", let_go="release")[name])

    def act(self, name, obs):
        before = self.sk.phase
        a = self.sk.act()
        if SKILL_OF[self.sk.phase] != name:                                 # changes between skills are up to the planner
            if name == "fetch" and SKILL_OF[self.sk.phase] == "pour" or name != "fetch" and self.sk.phase != "open":
                self.sk.phase = before
        return a


class Planner:
    def __init__(self, task: PourTask, skills=None, **kw):
        self.t, self.ex, self.p = task, skills or HandSkills(task), {**RULES, **kw}
        self.reset()

    def reset(self):
        self.ex.reset()
        self.skill, self.k0, self.log, self.count = None, 0, [], Counter()

    def look(self) -> Look:
        t = self.t
        b, R = t.poses.jug()
        f = t.touch()
        return Look(t.k * DT, float(b[2] - t.rest_z), float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), float(R[2, 2]), float(np.linalg.norm(b[:2] - t.home)), float(t.want - t.got), float(t.q), float(t.spilled), f,
                    bool(f[0] > 0.3 and (f[1:5] > 0.3).sum() >= 1))

    def choose(self, o: Look):
        enough = o.need - self.p["ahead"] * o.flow < self.p["short"]
        if o.rests and enough and o.home < MAT:
            return "let_go", "the amount is right and the jug stands on its mat"
        if o.held and o.h > 0.03:
            return ("bring_back", "enough water is in the cup") if enough else ("pour", f"{o.need:.0f} ml are still missing")
        return "fetch", "the jug is not in the hand" if not o.held else "lift the jug"

    def check(self, o: Look):
        s, T = self.skill, (self.t.k - self.k0) * DT
        lost = T > 0.4 and o.touch[:5].max() < 0.05
        if s == "fetch":
            if o.held and o.h > 0.055 and o.up > 0.95:
                return True, "the jug is up"
            return (False, "took too long") if T > 8 else None
        if s == "pour":
            if o.need - self.p["ahead"] * o.flow < self.p["stop"]:
                return True, "the amount is reached with what still runs out"
            if lost:
                return False, "lost the jug"
            return (False, "took too long") if T > self.p["patience"] else None
        if s == "bring_back":
            if o.rests and o.home < MAT and T > 0.5:
                self.rest += 1
                if self.rest >= 5:
                    return True, "it stands on the mat"
            if lost and not o.rests:
                return False, "lost the jug"
            if o.need > self.p["short"] and o.flow == 0 and o.up > 0.9 and o.h > 0.03:
                return False, "too little in the cup"
            return (False, "took too long") if T > 7 else None
        if T > 0.8 and o.touch.max() < 0.02 and o.need > 10:
            return False, "too little in the cup"
        return (True, "done") if T > 4 else None

    def act(self, obs):
        o = self.look()
        r = (True, "") if self.skill is None else self.check(o)
        if r is not None:
            if self.log:
                self.log[-1].update(ok=r[0], result=r[1])
            name, why = self.choose(o)
            self.skill, self.k0, self.rest = name, self.t.k, 0
            self.count[name] += 1
            self.ex.start(name, o)
            self.log.append(dict(t=round(o.t, 2), sees=o.text(), skill=name, reason=why, ok=None, result=""))
        return self.ex.act(self.skill, obs)


class LearnedSkills:
    """One trained network per skill; only the planner switches between them."""

    def __init__(self, nets):
        self.nets, self.now = nets, "fetch"

    def reset(self):
        self.now = "fetch"

    def start(self, name, look):
        self.now = name

    def act(self, name, obs):
        return self.nets[name](obs)


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    A = sys.argv[1:]
    t, ex = PourTask(), None
    if "--learned" in A:
        import pickle
        from imitate import forward
        P = pickle.load(open(A[A.index("--learned") + 1] + "/best.pkl", "rb"))
        ex = LearnedSkills({k: (lambda o, k=k: forward(P[k], o)) for k in P})
    pl = Planner(t, ex)
    for kind in [k for k in A if k in Events.KINDS] or ["none"]:
        ok = []
        for s in range(int(A[0])):
            t.reset(s); pl.reset(); o, ev, done = t.obs(), Events(t, kind, s), False
            while not done:
                a = pl.act(o); ev(); o, done, i = t.step(a)
            ok.append(i["success"])
            if "--log" in A or not i["success"]:
                print(kind, s, "OK" if i["success"] else "FAIL", f"t={i['t']:.1f} miss={i['miss']:.0f} spilled={i['spilled']:.0f} fell={i['fell']}", *(f"\n    {e['t']:5.2f} {e['skill']:10s}{e['sees']} | {e['reason']} -> {e['result']}" for e in pl.log[-7:]))
        print("RESULT planner", kind, sum(ok), "/", len(ok), flush=True)
