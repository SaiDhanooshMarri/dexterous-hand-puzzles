"""Hand-written controller for the insertion task: the teacher of the learned methods and the motions of the planner.

grasp with the fingertips, lift, carry, turn the peg to the reported angle, lower; if the peg rests on the block, slide it in a
growing spiral under light pressure until it drops into the hole; push down, let go, back off.

    python insert_skills.py 8 [block|blind|pull]                 tuning seeds, prints phases

Concepts used: spiral search for peg-in-hole assembly; compliant position control as force control.
"""
from __future__ import annotations

import sys

import numpy as np

from insert import BEAT, BLOCK_H, DT, Events, InsertTask, palm_frame, wrap4
from skills import rotvec
from skills_tip import TipSkills

# setting 3 of 34 tried by insert_tune.py on tuning seeds 0-23, confirmed on 24-39
PAR = dict(top=0.0662, pitch=0.0011, r0=0.001, r_max=0.0107, press=0.0041, seat=0.010, v_down=0.0904, hold=1.1007, firm=0.1484, v_carry=0.3444, v_lift=0.1937,
           dip=0.0026, stay=10, lean=0.8194, ki=0.337, pull=0.0163)


class InsertSkills(TipSkills):
    def __init__(self, task, **kw):
        super().__init__(task, **{**PAR, **kw})

    def reset(self):
        super().reset()
        self.r, self.sweeps, self.turned = 0.0, 0, 0.0

    # ---- pieces shared with the planner
    def hold_pose(self, tgt, b, Rb, yaw=True):
        """Palm pose that brings the held plug to tgt, upright and (yaw) turned to the hole."""
        t = self.t
        self.tilt = 0.8 * self.tilt + 0.2 * np.cross(Rb[:, 2], [0, 0, 1.0])
        self.corr[:2] = np.clip(self.corr[:2] + 0.10 * self.tilt[:2], -0.35, 0.35)
        if yaw:
            self.turned = float(np.clip(self.turned + np.clip(0.15 * t.turn(), -0.03, 0.03), -0.6, 0.6))
        R = rotvec(np.array([self.corr[0], self.corr[1], 0])) @ rotvec(np.array([0, 0, self.turned])) @ t.g.R0
        pc, Rc = palm_frame(t.m, t.d, "right")
        rel = Rc.T @ (b - pc)
        self.rel = rel if self.rel is None else 0.7 * self.rel + 0.3 * rel
        return tgt - R @ self.rel, R

    def freeze(self, pc, e):
        """Called when the peg rests on the block: from here the hand moves relative to this pose, so it cannot walk away."""
        self.hand0, self.tip0, self.pull = pc.copy(), e.copy(), np.zeros(2)

    def press_pose(self, e, T):
        """Hand pose for sliding (search) or pushing in (seat): grip and tilt stay frozen, only position and turn change."""
        t, q = self.t, self.p
        self.pull = np.clip(self.pull + q["ki"] * (self.at - e[:2]), -q["pull"], q["pull"])
        self.turned = float(np.clip(self.turned + np.clip(0.1 * t.turn(), -0.02, 0.02), -0.6, 0.6))
        R = rotvec(np.array([self.corr[0], self.corr[1], 0])) @ rotvec(np.array([0, 0, self.turned])) @ t.g.R0
        deep = q["press"] + (0.04 * min(T / 0.5, 1.0) if self.phase == "seat" else 0.0)
        return self.hand0 + np.r_[self.at - self.tip0[:2] + self.pull, -deep], R

    def grip(self, sunk):
        q = self.p
        return np.clip((np.clip(q["hold"] + q["firm"] * np.clip(sunk / 0.01, 0, 1), 0, 1.25) - self.t.c) / 0.08, -0.3, 0.6)

    def spiral(self):
        """Next offset from the reported hole centre: a pure function of the contact clock, so a policy can imitate it."""
        q = self.p
        turns = BEAT * self.t.clock * DT
        r = q["r0"] + q["pitch"] * turns
        n = int(r / q["r_max"])
        self.sweeps = max(self.sweeps, n)
        self.r = r - n * q["r_max"]
        return self.r * np.array([np.cos(2 * np.pi * turns), np.sin(2 * np.pi * turns)])

    def sunk(self, b, pc):
        return self.rel0 - (b[2] - pc[2])

    def begin_hold(self, b, pc):
        self.rel, self.rel0, self.lift_from = None, b[2] - pc[2], b.copy()
        self.lean, self.stay, self.rest, self.at = np.zeros(2), 0, 0, self.t.goal.copy()
        self.turned = 0.0; self.corr = np.zeros(3); self.tilt = np.zeros(3); self.v = 0.0

    def act(self):
        t, q, ph = self.t, self.p, self.phase
        if ph in ("pre", "reach", "open"):
            a = super().act()
            return a
        b, Rb = t.poses.plug()
        f, T = t.touch(), (t.k - self.t0) * 0.04
        pc, _ = palm_frame(t.m, t.d, "right")
        if ph == "close":
            a = super().act()
            if self.phase == "lift":
                self.begin_hold(b, pc)
            return a
        a, close, h = np.zeros(12), np.zeros(5), b[2] - t.rest_z
        goal = np.array([*t.goal, t.rest_z])
        near = np.linalg.norm(b[:2] - t.goal)
        if ph in ("lift", "carry", "lower", "search", "seat", "down"):
            sunk = self.sunk(b, pc)
            close = self.grip(sunk)
            z, e = goal[2], t.tip()
            self.lean = 0.8 * self.lean + 0.2 * np.clip(q["lean"] * (b[:2] - e[:2]), -0.006, 0.006)
            lean = np.r_[self.lean, 0]                           # steer the lower face of the peg, not its middle
            if ph == "search":
                dip = e[2] < BLOCK_H - q["dip"]
                self.stay = q["stay"] if dip and not self.stay and self.rest <= 0 else max(self.stay - 1, 0)
                self.rest = 15 if self.stay == 1 else self.rest - 1
                if not self.stay:                                # a corner fell in: stop there and push, else go on
                    o = self.spiral()
                    self.at = goal[:2] + o
                elif dip and self.stay == q["stay"]:
                    self.at = e[:2].copy()
            tgt, v = {"lift": (np.array([*self.lift_from[:2], z + q["top"]]), q["v_lift"]), "carry": (goal + [0, 0, q["top"]], q["v_carry"]),
                      "lower": (goal + lean + [0, 0, BLOCK_H - q["press"]], q["v_down"]), "search": (np.array([*self.at, z]) + lean, q["v_down"]),
                      "seat": (np.array([*self.at, z]) + lean, q["v_down"]), "down": (np.array([*self.lift_from[:2], z - 0.004]), q["v_down"])}[ph]
            if ph == "carry" and e[2] < BLOCK_H + 0.010 and np.linalg.norm(e[:2] - t.goal) < 0.08:
                tgt[:2] = b[:2]                                  # still touching the block: up first, then sideways
            p, R = self.press_pose(e, T) if ph in ("search", "seat") else self.hold_pose(tgt, b, Rb)
            a[:7], n, r = self.move(p, R, v)
            if ph in ("lift", "carry") and sunk > 0.030 and f[:5].max() > 0.05:
                self.lift_from = b.copy(); self.go("down")       # slid far in the hand: stand it on the bench, take a new grip
            elif ph == "down" and (h < 0.002 or T > 2.5):
                self.retries += 1; self.go("open")
            elif ph in ("lift", "carry") and T > 0.4 and f[:5].max() < 0.05 or ph in ("lower", "search") and T > 0.3 and f[:5].max() < 0.05:
                self.retries += 1; self.go("open")
            elif ph == "lift" and h > q["top"] - 0.015:
                self.go("carry")
            elif ph == "carry" and near < 0.004 and abs(t.turn()) < 0.03 and T > 0.2:
                self.go("lower")
            elif ph in ("lower", "search") and e[2] < BLOCK_H - 0.005 and Rb[2, 2] > 0.985:
                self.freeze(pc, e); self.at = e[:2].copy(); self.go("seat")
            elif ph == "lower" and near > 0.025:
                self.go("carry")
            elif ph == "lower" and T > 0.25 and e[2] < BLOCK_H + 0.0015 and abs(t.d.qvel[t.vb + 2]) < 0.02:
                self.freeze(pc, e); self.at = e[:2].copy(); self.go("search")
            elif ph == "search" and np.linalg.norm(e[:2] - t.goal) > 0.018:
                self.go("carry")
            elif ph == "seat" and (h < 0.002 or T > 2.0):
                self.go("release") if h < 0.004 else self.go("carry" if self.sweeps < 3 else "release")
        elif ph == "release":
            close[:] = -q["open"]
            if f.max() < 0.02 and T > 0.4 and t.c.max() < 0.45 or T > 2.0:
                self.go("retreat"); self.v = 0.0
        else:
            close[:] = -0.5
            p, R = self.goal_pose(b, q["back"])
            a[:7], n, r = self.move(p, R, q["v_near"])
            if T > 0.7 and h > 0.004:
                self.retries += 1; self.corr = np.zeros(3); self.go("pre")
        a[7:] = close
        return a


def trial(t, seed, kind="none", policy=None, **kw):
    o = t.reset(seed)
    sk, ev, done, C = InsertSkills(t, **kw), Events(t, kind, seed), False, []
    while not done:
        a = sk.act(); ev()
        o, done, i = t.step(a)
        if t.height() > 0.02:
            C.append(t.contacts())
    C = np.array(C) if C else np.zeros((1, 8))
    i.update(retries=sk.retries, phases=sk.log, event=ev.applied, tip=float((C[:, 0] > .3).mean()), fingers=float((C[:, 1:5] > .3).sum(1).mean()), other=float((C[:, 5:] > .3).any(1).mean()))
    return i


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    t, kind = InsertTask(), sys.argv[2] if len(sys.argv) > 2 else "none"
    ok = 0
    for s in range(int(sys.argv[1])):
        i = trial(t, s, kind); ok += i["success"]
        print(s, "OK  " if i["success"] else "FAIL", f"t={i['t']:.1f} seated={i['seated']} err={i['goal_err'] * 1000:.1f}mm h={i['h'] * 1000:.1f} up={i['up']:.3f} push={i['push']:.0f}N fmax={i['fmax']:.1f} ev={i['event']:.1f} retries={i['retries']} tip={i['tip']:.2f} fing={i['fingers']:.1f} other={i['other']:.2f}", i["phases"][-9:])
    print("RESULT", kind, ok)
