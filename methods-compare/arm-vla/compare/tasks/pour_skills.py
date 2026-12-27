"""Hand-written controller for pouring: teacher of the learned methods and motions of the planner.

grasp with the fingertips, lift, bring the lip over the cup, lean the jug until water flows, regulate the flow by the lean,
straighten up before the amount is reached, bring the jug back to its mat, let go.

    python pour_skills.py 8 [cup|more|pull]                     tuning seeds, prints phases

Concepts used: see ../skills_tip.py; flow regulation by tilt speed.
"""
from __future__ import annotations

import sys

import numpy as np

from pour import CUP_H, DT, GRIP, S, V_JET, Events, PourTask, lean, lip, palm_frame
from skills import rotvec
from skills_tip import TipSkills

# setting 38 of 40 of the random search in pour_tune.py
PAR = dict(w_fast=1.3, v_free=0.45, v_near=0.16, v_lift=0.2811, v_carry=0.3112, v_pour=0.1478, v_down=0.1, hold=1.0764, firm=0.1371, settle=0.16, open=0.35, back=0.085,
           clear=0.0237, near=0.055, press=0.002, w_flow=0.5921, gain=0.0124, rate=1.3295, q_max=61.58, q_min=22.0, ahead=0.3, stop=0.638, up=1.4, yaw=29.87)


class PourSkills(TipSkills):
    def __init__(self, task, **kw):
        super().__init__(task, **{**PAR, **kw})

    def reset(self):
        super().reset()
        self.th, self.yaw, self.rel, self.rel0, self.corr, self.poured = 0.0, 0.0, None, 0.0, np.zeros(3), 0

    def goal_pose(self, b, dn=0.0):
        R, b = self.t.g.R0, b + [0, 0, GRIP]
        return b - R @ self.t.g.c - R[:, 1] * dn, R

    def grip(self, sunk):
        q = self.p
        return np.clip((np.clip(q["hold"] + q["firm"] * np.clip(sunk / 0.01, 0, 1), 0, 1.25) - self.t.c) / 0.08, -0.3, 0.6)

    def leaned(self, th):
        """turn that leans the jug by th toward +y, with the wrist turned by self.yaw (keeps the forearm away from its joint limit)"""
        return rotvec(np.array([0, 0, self.yaw])) @ rotvec(np.array([-th, 0, 0]))

    def hold_pose(self, tgt, b, Rb):
        """palm pose that brings the jug centre to tgt with lean self.th toward the cup; the measured lean corrects a turn in the hand"""
        t = self.t
        T = self.leaned(self.th)
        want = T[:, 2]                      # wanted jug axis
        self.corr = np.clip(self.corr + 0.10 * np.cross(Rb[:, 2], want) * (self.th < 0.1), -0.30, 0.30)
        R = rotvec(np.array([self.corr[0], self.corr[1], 0])) @ T @ t.g.R0
        pc, Rc = palm_frame(t.m, t.d, "right")
        rel = Rc.T @ (b - pc)
        self.rel = rel if self.rel is None else 0.7 * self.rel + 0.3 * rel
        return tgt - R @ self.rel, R

    def over_cup(self, th):
        """jug centre for which the stream lands in the middle of the cup at lean th"""
        t = self.t
        g = t.poses.cup()
        Rw = self.leaned(th)
        u = rotvec(np.array([0, 0, self.yaw])) @ np.array([0, 1.0, 0])
        l0 = lip(np.zeros(3), Rw, th, u)[0]
        z = S.TABLE_Z + CUP_H + self.p["clear"]
        run = V_JET * np.sqrt(2 * self.p["clear"] / 9.81)
        c = np.array([*(g - run * u[:2]), z]) - l0
        return np.array([c[0], c[1], max(c[2], t.rest_z + 0.075)])

    def aim(self, b, Rb, th):
        """as over_cup, from the measured jug pose, so that a turn in the hand does not move the stream"""
        land = lip(b, Rb, *lean(Rb))[1]
        return np.array([*(b[:2] + self.t.poses.cup() - land), self.over_cup(th)[2]])

    def act(self):
        t, q, ph = self.t, self.p, self.phase
        b, Rb = t.poses.jug()
        f, T = t.touch(), (t.k - self.t0) * DT
        pc, _ = palm_frame(t.m, t.d, "right")
        a, close = np.zeros(12), np.zeros(5)
        need, h = t.want - t.got, b[2] - t.rest_z
        if ph == "pre":
            p, R = self.goal_pose(b, q["back"])
            a[:7], n, r = self.move(p, R, q["v_free"])
            close[:] = -1
            if n < 0.012 and r < 0.06 or T > 3:
                self.go("reach")
        elif ph == "reach":
            p, R = self.goal_pose(b)
            a[:7], n, r = self.move(p, R, q["v_near"])
            if n < 0.005 and r < 0.05 or T > 1.8:
                self.go("close"); self.n_ok = 0
        elif ph == "close":
            a[:7] = self.track(*self.goal_pose(b), v=0.03)[0] if f.max() < 0.3 else 0
            close = np.clip((q["hold"] - t.c) / 0.08, -0.35, 0.35)
            good = f[0] > 0.8 and (f[1:5] > 0.4).sum() >= 2 and t.c.min() > 0.9 * q["hold"]
            self.n_ok = self.n_ok + 1 if good else 0
            if self.n_ok >= 3 or T > 2.0:
                self.rel, self.rel0, self.corr, self.v, self.from_ = None, b[2] - pc[2], np.zeros(3), 0.0, b.copy()
                self.go("lift")
        elif ph in ("lift", "over", "pour", "upright", "home", "lower", "settle"):
            close = self.grip(self.rel0 - (b[2] - pc[2]) if self.th < 0.1 else 0.005)
            th = lean(Rb)[0]
            top = t.rest_z + 0.075
            yaw = np.radians(q["yaw"]) if ph in ("over", "pour", "upright") else 0.0
            self.yaw += float(np.clip(yaw - self.yaw, -0.035, 0.035))
            if ph == "lift":
                tgt, v = np.array([*self.from_[:2], top + 0.01]), q["v_lift"]
                if h > 0.055:
                    self.go("over")
            elif ph == "over":
                self.th = min(self.th + q["w_fast"] * DT, np.radians(38)) if np.linalg.norm(b[:2] - self.over_cup(self.th)[:2]) < 0.12 else self.th
                tgt, v = self.over_cup(self.th), q["v_carry"]
                if np.linalg.norm(b - tgt) < 0.02 and self.th > np.radians(37):
                    self.go("pour")
            elif ph == "pour":
                tgt, v = self.aim(b, Rb, th), q["v_pour"]
                off = np.linalg.norm((b - tgt)[:2])
                left = need - q["ahead"] * t.q                               # what still runs out after straightening up
                if left < q["stop"]:
                    self.poured += 1; self.go("upright")
                else:
                    wish = np.clip(q["rate"] * left, q["q_min"], q["q_max"]) * (off < 0.015)
                    w = np.clip(q["gain"] * (wish - t.q), -0.8, q["w_flow"] if t.q < 0.5 else 0.30)
                    self.th = float(np.clip(self.th + w * DT, 0.5, np.radians(125)))
                    self.th = min(self.th, th + 0.6)
            elif ph == "upright":
                self.th = max(self.th - q["up"] * DT, 0.0)
                tgt, v = self.aim(b, Rb, th) if th > 0.6 else self.over_cup(self.th), q["v_pour"] * 1.5
                if self.th < np.radians(25) and t.q == 0:
                    self.go("over" if need > 8 and self.poured < 4 else "home")
            elif ph == "home":
                self.th = max(self.th - q["up"] * DT, 0.0)
                near = np.linalg.norm(b[:2] - t.home)
                if need > 8 and self.poured < 4:                             # more was asked for
                    self.go("over")
                tgt, v = np.array([*t.home, top]), q["v_carry"]
                if near < 0.012 and Rb[2, 2] > 0.997 and self.th == 0 and self.yaw == 0:
                    self.go("lower")
            else:
                tgt, v = np.array([*t.home, t.rest_z - q["press"]]), q["v_down"]
                if ph == "lower" and (h < 0.0015 or T > 3):
                    self.go("settle")
                elif ph == "settle" and T > q["settle"]:
                    self.go("release")
            p, R = self.hold_pose(tgt, b, Rb)
            a[:7], n, r = self.move(p, R, v)
            if self.phase in ("lift", "over") and T > 0.4 and f[:5].max() < 0.05 and h < 0.02:
                self.retries += 1; self.th = 0.0; self.go("open")
        elif ph == "release":
            close[:] = -q["open"]
            if f.max() < 0.02 and T > 0.4 and t.c.max() < 0.45 or T > 2.0:
                self.go("retreat"); self.v = 0.0; self.left = b.copy()
        else:
            close[:] = -1 if ph == "open" else -0.6
            if ph == "open":
                self.left = b.copy()
            p, R = self.goal_pose(self.left, 0.11 if ph == "retreat" else q["back"])
            a[:7], n, r = self.move(p if ph == "retreat" or T > 0.35 else pc, R, q["v_near"])
            if ph == "open" and T > 1.0:
                self.go("pre")
        a[7:] = close
        return a


def trial(t, seed, kind="none", **kw):
    t.reset(seed)
    sk, ev, done, C = PourSkills(t, **kw), Events(t, kind, seed), False, []
    while not done:
        a = sk.act(); ev()
        _, done, i = t.step(a)
        if t.height() > 0.02:
            C.append(t.contacts())
    C = np.array(C) if C else np.zeros((1, 8))
    i.update(retries=sk.retries, phases=sk.log, event=ev.applied, tip=float((C[:, 0] > .3).mean()), fingers=float((C[:, 1:5] > .3).sum(1).mean()), other=float((C[:, 5:] > .3).any(1).mean()))
    return i


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    t, kind, ok = PourTask(), sys.argv[2] if len(sys.argv) > 2 else "none", 0
    for s in range(int(sys.argv[1])):
        i = trial(t, s, kind); ok += i["success"]
        print(s, "OK  " if i["success"] else "FAIL", f"t={i['t']:.1f} want={i['want']:.0f} miss={i['miss']:.1f} spilled={i['spilled']:.1f} back={i['back']} h={i['h']:.3f} fell={i['fell']} fmax={i['fmax']:.1f} ev={i['event']:.1f} tip={i['tip']:.2f} fing={i['fingers']:.1f} other={i['other']:.2f}", i["phases"][-12:])
    print("RESULT", kind, ok)
