"""Agentic planner: looks at the state, picks the next skill from a small tool list, checks the result, and replans.

What it is: a rule-based, tool-using planner. Every decision is a readable `if` over measured quantities (bottle pose,
finger touch, goal position), so it runs offline, costs nothing and always gives the same answer for the same state.
What it is not: a language model. No text model is called and nothing here is learned.

How it differs from the fixed sequence in skills.py: there is no phase order. After each skill (or as soon as something
unexpected happens) the planner looks again and chooses from what it sees, so a missed grasp, a slip, a moved bottle
or a moved coaster all lead to a new choice instead of a broken script. A repeated miss also changes the grasp itself.

    python agentic.py 0 20                     seeds 0..19
    python agentic.py 0 20 --disturb goal      the coaster is moved during the carry (also: bottle, slip)
    python agentic.py 3 4 --log                print the decision log

Concepts used: observe-decide-act-check loop of tool-using agents; preconditions and effects from classical task
planning; reactive (behaviour-tree style) rule priority. The motions come from our own skills.py.
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np

import station as S
from skills import GRASP, Skills, grasp_frame, rotvec
from station import palm_frame
from task import DT, Task

CARRY_H = 0.085                                    # bottle height above the bench while travelling
TILT_MAX = 0.25                                    # most the wrist may turn to level the bottle (more loosens the thumb)
CARRY_YAWS = (-10.0, -25.0)                         # wrist turns tried when the coaster is out of reach as gripped
MIN_FINGERS = 3
LEAN = 0.96                                        # bottle leaning more than about 16 degrees in the hand: bad grip
YAWS = (8.0, 0.0, 16.0, 4.0)                       # grasp directions, tried in this order after misses
TOOLS = {
    "align": "open the hand and move it beside the bottle",
    "reach": "bring the palm to the bottle",
    "grasp": "close the fingers until the thumb and at least two fingers feel it",
    "lift": "raise the bottle to travel height, keeping it upright",
    "carry": "move the held bottle above the coaster",
    "lower": "lower the bottle until the bench carries it",
    "set_down": "lower the bottle straight down where it is, to take a new grip",
    "release": "open the fingers until no touch is left",
    "retreat": "back the hand away from the bottle",
    "wait": "hold still and watch",
}


@dataclass
class Obs:
    """What the planner sees; all of it is measured, nothing is remembered from the plan."""
    t: float
    bottle: np.ndarray
    up: float                # 1 = upright
    h: float                 # bottle height above its resting height
    goal: np.ndarray
    near: float              # horizontal distance bottle to coaster
    tips: np.ndarray         # touch per finger, thumb first
    held: bool
    hand: np.ndarray         # palm error to the grasp pose: along the palm normal, along the fingers, up
    turn: float              # palm rotation error to the grasp pose
    drop: float              # how far the bottle has sunk in the hand since the grasp

    def text(self):
        where = "tipped over" if self.up < 0.5 else f"{self.h * 100:.0f} cm up" if self.h > 0.006 else "on bench"
        return f"bottle {where}, {self.near * 100:.0f} cm from coaster, {int((self.tips > 0.3).sum())}/5 fingers touching"


class Planner:
    def __init__(self, task: Task):
        self.t, self.sk = task, Skills(task)
        self.reset()

    def reset(self):
        self.sk.reset()
        self.sk.yaw = YAWS[0]
        self.skill, self.k0, self.log = None, 0, []
        self.tries, self.misses, self.grip_z = Counter(), 0, None
        self.goal_prev, self.goal_v, self.b_v = self.t.goal.copy(), 0.0, 0.0
        self.yaw_goal = YAWS[0]
        self.look = None                           # observation at the time of the last decision

    # ---------------------------------------------------------------- observe
    def observe(self) -> Obs:
        t = self.t
        b, Rb = t.bottle()
        f = t.touch()
        tips = f[:5].copy(); tips[0] = max(f[0], f[5])
        pc, Rc = palm_frame(t.m, t.d, "right")
        p, R = self.sk.hand_goal(b)
        e = p - pc
        fingers = int((tips[1:] > 0.3).sum())
        drop = 0.0 if self.grip_z is None else self.grip_z - (b[2] - pc[2])
        h = float(b[2] - t.rest_z)
        self.goal_v, self.goal_prev = float(np.linalg.norm(t.goal - self.goal_prev)), t.goal.copy()
        self.b_v = float(np.linalg.norm(t.d.qvel[t.vb:t.vb + 2]))
        return Obs(t.k * DT, b, float(Rb[2, 2]), h, t.goal.copy(), float(np.linalg.norm(b[:2] - t.goal)),
                   tips, fingers >= 2 and bool(tips[0] > 0.3 or h > 0.012), np.array([e @ R[:, 1], e @ R[:, 2], e[2]]),
                   float(np.linalg.norm(np.cross(Rc[:, 2], R[:, 2]))), float(drop))

    # ---------------------------------------------------------------- decide
    def choose(self, o: Obs):
        """Rules in order of priority; the first one that matches the observation wins."""
        off = abs(o.hand[1]) > 0.02 or abs(o.hand[2]) > 0.02 or o.turn > 0.15
        standing = abs(o.h) < 0.006 and o.up > 0.985
        if o.up < 0.5:
            return "wait", "bottle has fallen over, no skill can stand it up"
        if self.t.lifted and standing and o.near < 0.022:                      # job done, let go
            if o.tips.max() > 0.02:
                return "release", f"standing on the coaster, {o.near * 1000:.0f} mm off centre"
            return ("retreat", "released, clear the hand") if o.hand[0] < 0.05 else ("wait", "task complete")
        if o.held and o.h > 0.006 and (o.drop > 0.035 or bool(self.log) and self.log[-1]["result"] == "bottle leans in the grip"):
            return "set_down", f"{'it slipped in the hand' if o.drop > 0.035 else 'poor grip'}, set it down and take a new one"
        if o.held and o.drop < 0.035 and not self.last_failed("lift", "set_down"):
            if o.near > 0.010 and o.h < CARRY_H - 0.025:
                return "lift", "firm grip, raise it before moving" if not self.t.lifted else "still off target, raise it again"
            if o.near > 0.010:
                return "carry", f"held, coaster is {o.near * 100:.0f} cm away"
            return "lower", "held right above the coaster"
        # the bottle is not in the hand: get it
        if off or o.hand[0] > 0.085 or o.tips.max() > 0.3 or self.last_failed("grasp", "lift", "carry", "lower"):
            return "align", self.why_align(o)
        if o.hand[0] > 0.010:
            return "reach", "hand is lined up beside the bottle"
        return "grasp", "bottle is between thumb and fingers"

    def last_failed(self, *names):
        return bool(self.log) and self.log[-1]["skill"] in names and self.log[-1]["ok"] is False

    def why_align(self, o):
        if not self.log:
            return "bottle found, line the hand up with it"
        note = self.log[-1]["result"]
        return f"{note}: open and try again" if self.log[-1]["ok"] is False else "hand is not lined up with the bottle"

    def decide(self, o: Obs):
        if self.last_failed("grasp", "lift"):                                    # same grasp failed: change it
            self.misses += 1
            self.yaw_goal = self.sk.yaw = YAWS[self.misses % len(YAWS)]
            o = self.observe()
        name, why = self.choose(o)
        if name == "align":
            self.sk.corr[:] = 0
        if name in ("lift", "carry", "lower") and self.sk.rel is None or name == "lift":
            pc, _ = palm_frame(self.t.m, self.t.d, "right")
            self.sk.rel, self.lift_xy = o.bottle - pc, o.bottle[:2].copy()
            if self.grip_z is None or o.h < 0.01:
                self.grip_z = self.sk.rel[2]
        if name in ("carry", "lower"):
            turn = self.reachable_yaw(o)
            if turn != self.yaw_goal:
                why += f"; out of reach as gripped, turn the wrist {abs(turn - self.sk.yaw):.0f} deg"
                self.yaw_goal = turn
        elif name == "align":
            self.yaw_goal = self.sk.yaw = YAWS[self.misses % len(YAWS)]
        self.tries[name] += 1
        self.skill, self.k0, self.look = name, self.t.k, o
        self.log.append(dict(t=round(o.t, 2), obs=o.text(), skill=name, reason=why, ok=None, result=""))

    def reachable_yaw(self, o):
        """Tool: inverse kinematics on the coaster pose. Returns the first wrist direction that gets there within 3 mm."""
        best = (np.inf, self.yaw_goal)
        pc, Rc = palm_frame(self.t.m, self.t.d, "right")
        rel = Rc.T @ (o.bottle - pc)
        for yaw in (self.yaw_goal, *CARRY_YAWS):
            R = grasp_frame(yaw)
            p, q = np.array([*o.goal, self.t.rest_z]) - R @ rel, self.t.q_t.copy()
            for _ in range(4):
                q, err = self.sk.ik.solve(q, p, R)
            best = min(best, (err, yaw))
            if err < 0.003:
                return yaw
        return best[1]

    # ---------------------------------------------------------------- act + check
    def act(self):
        o = self.observe()
        if self.skill is not None:
            r = self.surprise(o) or self.check(o)
            if r:
                self.finish(*r)
                o = self.observe()
        if self.skill is None:
            self.decide(o)
        arm, fingers = self.motion(o)
        return np.concatenate([arm, fingers])

    def finish(self, ok, note):
        self.log[-1].update(ok=ok, result=note)
        if self.skill == "align":
            self.grip_z = None
        self.skill = None

    def surprise(self, o: Obs):
        """Things that make the running skill pointless, checked at every control step."""
        s, T = self.skill, (self.t.k - self.k0) * DT
        if s in ("carry", "lower", "release") and np.linalg.norm(o.goal - self.look.goal) > 0.01 and self.goal_v < 1e-6:
            return False, "coaster moved"
        if s == "reach" and np.linalg.norm(o.bottle[:2] - self.look.bottle[:2]) > 0.015 and self.b_v < 0.02:
            return False, "bottle moved"
        if s in ("lift", "carry", "lower") and T > 0.2 and o.drop > 0.035:
            return False, "bottle slipped"
        if s in ("lift", "carry") and T > 0.3 and o.up < LEAN and self.tries["set_down"] < 2:
            return False, "bottle leans in the grip"
        if s in ("lift", "carry") and T > 0.4 and o.tips.max() < 0.1:
            return False, "lost touch"
        return None

    def check(self, o: Obs):
        """Did the running skill reach its effect? None = keep going, else (ok, note)."""
        s, T = self.skill, (self.t.k - self.k0) * DT
        n = float(np.linalg.norm(o.hand))
        if s == "align":
            e = np.linalg.norm(o.hand - [0.07, 0, 0])
            return (True, "aligned") if e < 0.015 and o.turn < 0.08 else (False, "could not line up") if T > 2.5 else None
        if s == "reach":
            return (True, "at the bottle") if n < 0.007 or o.tips.max() > 1.0 or T > 1.6 else None
        if s == "grasp":
            if (o.tips > 1.0).sum() >= MIN_FINGERS and o.tips[0] > 1.0 and T > 0.5:
                return True, f"{int((o.tips > 0.3).sum())} fingers feel it"
            return (o.held, "light grip" if o.held else "missed grasp") if T > 1.8 else None
        if s == "lift":
            if o.h > CARRY_H - 0.02:
                return True, "in the air"
            return (False, "lift stalled") if T > 2.0 else None
        if s == "carry":
            if o.near < 0.008:
                return True, "above the coaster"
            return (False, "carry stalled") if T > 3.0 else None
        if s == "lower":
            if o.h < 0.0025 and o.up > 0.985:
                return True, "standing on the bench"
            return (False, "bottle is not standing") if T > 2.0 else None
        if s == "set_down":
            return (True, "back on the bench") if o.h < 0.0025 or T > 1.5 else None
        if s == "release":
            return (True, "hand is off") if o.tips.max() < 0.02 and T > 0.3 else (True, "opened") if T > 1.2 else None
        if s == "retreat":
            return (True, "clear") if o.hand[0] > 0.06 or T > 0.8 else None
        return (True, "watched") if T > 1.0 else None

    # ---------------------------------------------------------------- motions (one control step of each skill)
    def motion(self, o: Obs):
        sk, t, s = self.sk, self.t, self.skill
        still, b = np.zeros(7), o.bottle
        if s in ("align", "retreat"):
            if t.c.max() > 0.45 and s == "align":                                # let go completely before moving away
                return still, -np.ones(5)
            p, R = sk.hand_goal(b, dn=0.07)
            return sk.track(p, R, v=0.35 if s == "align" and o.tips.max() < 0.1 else 0.2)[0], -np.ones(5)
        if s == "reach":
            return sk.track(*sk.hand_goal(b), v=0.14)[0], np.zeros(5)
        if s == "grasp":
            arm = sk.track(*sk.hand_goal(b), v=0.05)[0] if o.h < 0.01 else still
            return arm, np.where(o.tips < 2.5, 0.55, 0.0)
        if s in ("lift", "carry", "lower", "set_down"):
            _, Rb = t.bottle()
            sk.tilt = 0.8 * sk.tilt + 0.2 * np.cross(Rb[:, 2], [0, 0, 1.0])       # undo the measured tilt
            sk.corr = np.clip(sk.corr + 0.12 * sk.tilt, -TILT_MAX, TILT_MAX)
            top = t.rest_z + CARRY_H
            sk.yaw += float(np.clip(self.yaw_goal - sk.yaw, -1.5, 1.5))
            xyz = {"lift": [*self.lift_xy, top], "carry": [*o.goal, top], "lower": [*o.goal, t.rest_z - 0.004],
                   "set_down": [*self.look.bottle[:2], t.rest_z - 0.004]}[s]
            pc, _ = palm_frame(t.m, t.d, "right")
            arm = sk.track(np.array(xyz) - sk.rel_now(b, pc), rotvec(sk.corr) @ grasp_frame(sk.yaw), v=0.30 if s == "carry" else 0.18)[0]
            return arm, np.clip((np.array([6.0, 4, 4, 4, 4]) - o.tips) / 6.0, -0.15, 0.5)
        if s == "release":
            return still, np.full(5, -0.5)
        return still, np.zeros(5)


class Disturb:
    """Test events, the same for any method. Call once before every task.step, after the policy has acted.
    goal: the coaster is slid 5 cm in 0.4 s, starting when the bottle is 3 cm up. bottle: the bottle is slid 5 cm in the first
    0.16 s, before any hand can reach it. slip: the bottle is pulled down in the hand with 25 N for 0.16 s, 3 cm up.
    `applied` is the share of the event that really happened, so a method that is too quick or too low is noticed."""

    def __init__(self, task, kind="none", seed=0):
        a = np.random.default_rng(10_000 + seed).uniform(0, 2 * np.pi)
        self.t, self.kind, self.n, self.v = task, kind, 0, 0.05 * np.array([np.cos(a), np.sin(a)])
        self.bid, self.applied = task.m.body("bottle").id, 0.0

    def __call__(self):
        t, kind = self.t, self.kind
        t.d.xfrc_applied[self.bid] = 0
        if kind == "none":
            return
        h = t.bottle()[0][2] - t.rest_z
        go = self.n > 0 or (kind == "bottle" or h > 0.03)
        if not go:
            return
        self.n += 1
        if kind == "goal" and self.n <= 10:
            t.goal = t.goal + self.v / 10
            self.applied += 0.1
            t.m.geom_pos[t.m.geom("coaster").id, :2] = t.goal
        elif kind == "bottle" and self.n <= 4 and t.touch().max() < 0.01:
            t.d.qpos[t.jb:t.jb + 2] += self.v / 4
            self.applied += 0.25
        elif kind == "slip" and self.n <= 4:
            t.d.xfrc_applied[self.bid, 2] = -25.0
            self.applied += 0.25


def run(seed, task=None, disturb="none"):
    t = task or Task()
    t.reset(seed)
    pl, ev, done = Planner(t), Disturb(t, disturb, seed), False
    while not done:
        ev()
        _, done, info = t.step(pl.act())
    return info, pl


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=int); ap.add_argument("b", type=int)
    ap.add_argument("--disturb", default="none", choices=["none", "goal", "bottle", "slip"])
    ap.add_argument("--log", action="store_true")
    A = ap.parse_args()
    t0, task, ok = time.time(), Task(), 0
    for s in range(A.a, A.b):
        i, pl = run(s, task, A.disturb)
        ok += i["success"]
        fails = [e["result"] for e in pl.log if e["ok"] is False]
        print(s, "OK  " if i["success"] else "FAIL", f"t={i['t']:.1f}s err={i['goal_err'] * 1000:.0f}mm maxh={i['max_h'] * 1000:.0f}mm up={i['up']:.2f} "
              f"fmax={i['fmax']:.1f}N decisions={len(pl.log)} replans={len(fails)} {fails if fails else ''}", flush=True)
        if A.log:
            for e in pl.log:
                print(f"   {e['t']:5.2f}s  {e['obs']}\n           -> {e['skill']}: {e['reason']}  [{e['result'] or 'running'}]")
    print(f"RESULT agentic disturb={A.disturb} seeds {A.a}-{A.b - 1}: {ok}/{A.b - A.a} in {time.time() - t0:.0f}s")
