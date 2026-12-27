"""Rule-based planner for the cup tower: three skills, chosen and checked by measured numbers, repeated until the tower stands.

    fetch    go to the next cup (over whatever is in the way), grasp it, lift it above the tower
    place    carry it over the cup below, lower it, let it rest
    let_go   open the hand and back off

HandSkills runs the motions of stack_skills.py, LearnedSkills one trained network per skill; the rules are the same.

    python stack_planner.py 10 [none|base|cup|pull] [--log] [--learned runs/NAME]

Concepts used: observe-decide-check loop; preconditions and effects of classical planning; options (temporally extended skills).
"""
from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass

import numpy as np

from stack import DT, NEAR, Events, StackTask, palm_frame
from stack_skills import StackSkills

PHASES = dict(fetch=("pre", "reach", "close", "lift", "down", "open"), place=("carry", "lower", "settle"), let_go=("release", "retreat"))
SKILL_OF = {p: k for k, v in PHASES.items() for p in v}


@dataclass
class Look:
    t: float
    stage: int
    cup: np.ndarray
    up: float
    rise: float            # cup above its own place on the tower
    off: float             # horizontal distance to the cup below
    touch: np.ndarray
    held: bool
    goal: np.ndarray
    palm: np.ndarray

    @property
    def rests(self):
        return self.off < NEAR and abs(self.rise) < 0.003 and self.up > 0.995

    def text(self):
        where = "standing on the tower" if self.rests else f"{self.off * 100:.0f} cm from the tower, {self.rise * 100:+.0f} cm in height"
        return f"{self.stage} of 2 cups placed, cup {min(self.stage, 1) + 1} {where}, {int((self.touch[:5] > .3).sum())}/5 fingertips"


class HandSkills:
    def __init__(self, task, **kw):
        self.sk = StackSkills(task, **kw)

    def reset(self):
        self.sk.reset()

    def start(self, name, look):
        sk = self.sk
        if name == "fetch":
            if look.held and look.touch.max() > 0.3 and sk.lift_from is not None and SKILL_OF[sk.phase] == "place":
                sk.lift_from = look.cup.copy(); sk.go("lift")
            elif SKILL_OF[sk.phase] != "fetch":
                sk.corr = np.zeros(3); sk.go("open" if look.touch.max() > 0.3 else "pre")
        elif SKILL_OF[sk.phase] != name:
            sk.go("carry" if name == "place" else "release")

    def act(self, name, obs):
        a = self.sk.act()
        if name == "fetch" and SKILL_OF[self.sk.phase] == "place":        # hold it up and wait for the planner's word
            self.sk.go("lift")
        return a

    @property
    def now(self):
        return SKILL_OF[self.sk.phase]


class Planner:
    def __init__(self, task: StackTask, skills=None):
        self.t, self.ex = task, skills or HandSkills(task)
        self.reset()

    def reset(self):
        self.ex.reset()
        self.skill, self.k0, self.log, self.count, self.tries = None, 0, [], Counter(), 0

    def look(self) -> Look:
        t = self.t
        b, up = t.poses.cup(t.act_i)
        f, g = t.touch(), t.goal
        pc, _ = palm_frame(t.m, t.d, "right")
        return Look(t.k * DT, t.stage, b, float(up[2]), float(b[2] - t.goal_z), float(np.linalg.norm(b[:2] - g)), f, bool(f[0] > 0.3 and (f[1:5] > 0.3).sum() >= 1), g.copy(), pc.copy())

    def choose(self, o: Look):
        if o.stage == 2:
            return "let_go", "the tower is complete, keep clear"
        if o.rests:
            return "let_go", "the cup stands on the tower"
        if o.held and o.rise > 0.018 and o.up > 0.95:
            return "place", "the cup is in the hand and higher than the tower"
        return "fetch", ("lift it above the tower" if o.held else f"cup {o.stage + 1} has to go on the tower")

    def check(self, o: Look):
        s, T = self.skill, (self.t.k - self.k0) * DT
        if s == "fetch":
            if o.held and o.rise > 0.022 and o.up > 0.95:
                return True, "the cup is up"
            return (False, "took too long") if T > 9 else None
        if s == "place":
            if o.rests and T > 0.3:
                self.rest += 1
                if self.rest >= 5:
                    return True, "it stands"
            if T > 0.3 and o.touch[:5].max() < 0.05:
                return False, "lost the cup"
            if o.rise < -0.006 and o.off > 0.012:
                return False, "too low beside the tower"
            return (False, "took too long") if T > 5 else None
        if o.stage > self.stage0 and o.stage < 2 and (np.linalg.norm(o.palm - self.left) > 0.202 or T > 2.0):
            return True, "the hand is clear"
        if o.stage < 2 and T > 0.8 and o.touch.max() < 0.02 and not o.rests and o.stage == self.stage0:
            return False, "the cup did not stay"
        return (False, "still in contact") if T > 3 and o.stage < 2 else None

    def act(self, obs):
        o = self.look()
        r = (True, "") if self.skill is None else self.check(o)
        if r is not None:
            if self.log:
                self.log[-1].update(ok=r[0], result=r[1])
                self.tries += not r[0]
            name, why = self.choose(o)
            if r[1] in ("the hand is clear", "the cup did not stay") and name == "let_go" and o.stage < 2:
                name, why = "fetch", f"cup {o.stage + 1} has to go on the tower"
            self.skill, self.k0, self.stage0, self.rest, self.left = name, self.t.k, o.stage, 0, o.cup.copy()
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
    t, ex = StackTask(), None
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
                print(kind, s, "OK" if i["success"] else "FAIL", f"t={i['t']:.1f} tower={i['tower']} fell={i['fell']}", *(f"\n    {e['t']:5.2f} {e['skill']:7s}{e['sees']} | {e['reason']} -> {e['result']}" for e in pl.log[-7:]))
        print("RESULT planner", kind, sum(ok), "/", len(ok), f"t={i['t']:.1f}", flush=True)
