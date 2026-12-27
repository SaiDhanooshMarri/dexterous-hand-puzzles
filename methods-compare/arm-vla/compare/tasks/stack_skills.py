"""Hand-written controller for the cup tower: teacher of the learned methods and motions of the planner.

for each cup: go over the tower to it, grasp with the fingertips, lift above the tower, carry, lower, let go, back off.

    python stack_skills.py 8 [base|cup|pull]                     tuning seeds, prints phases

Concepts used: see ../skills_tip.py; travel height above obstacles.
"""
from __future__ import annotations

import sys

import numpy as np

from stack import CUP_H, DT, GRIP, S, Events, StackTask, palm_frame
from skills import rotvec
from skills_tip import TipSkills

PAR = dict(clear=0.035, hop=0.11, yaw_l=15.0, yaw_r=20.0, away=0.13, v_free=0.45, v_near=0.16, v_lift=0.24, v_carry=0.34, v_down=0.09, press=0.003, hold=1.10, firm=0.15, settle=0.16, near=0.004, open=0.35, back=0.085)


class StackSkills(TipSkills):
    def __init__(self, task, **kw):
        super().__init__(task, **{**PAR, **kw})

    def reset(self):
        super().reset()
        self.turned, self.k_yaw = 0.0, -1
        self.stage0, self.rel, self.rel0, self.lift_from = 0, None, 0.0, None

    def yaw_at(self, y):
        """Wrist direction (rad) that the arm can reach best at this side of the bench."""
        return np.radians(np.interp(y, [-.40, -.30, -.10, 0.0], [-self.p["yaw_r"], 0, 0, self.p["yaw_l"]]))

    def goal_pose(self, b, dn=0.0):
        if self.t.k != self.k_yaw:                                    # turn the wrist steadily, never in a jump
            self.k_yaw = self.t.k
            self.turned += float(np.clip(self.yaw_at(b[1]) - self.turned, -0.03, 0.03))
        R = rotvec(np.array([0, 0, self.turned])) @ self.t.g.R0
        return b - R @ self.t.g.c - R[:, 1] * dn, R

    def grip(self, sunk):
        q = self.p
        return np.clip((np.clip(q["hold"] + q["firm"] * np.clip(sunk / 0.01, 0, 1), 0, 1.25) - self.t.c) / 0.08, -0.3, 0.6)

    def begin_hold(self, b, pc):
        self.rel, self.rel0, self.lift_from = None, b[2] - pc[2], b.copy()
        self.corr, self.tilt, self.v, self.turned = np.zeros(3), np.zeros(3), 0.0, self.turned

    def hold_pose(self, tgt, b, up):
        t = self.t
        self.tilt = 0.8 * self.tilt + 0.2 * np.cross(up, [0, 0, 1.0])
        self.corr[:2] = np.clip(self.corr[:2] + 0.10 * self.tilt[:2], -0.35, 0.35)
        want = self.yaw_at(tgt[1])
        self.turned += float(np.clip(want - self.turned, -0.03, 0.03))
        R = rotvec(np.array([self.corr[0], self.corr[1], 0])) @ rotvec(np.array([0, 0, self.turned])) @ t.g.R0
        pc, Rc = palm_frame(t.m, t.d, "right")
        rel = Rc.T @ (b - pc)
        self.rel = rel if self.rel is None else 0.7 * self.rel + 0.3 * rel
        return tgt - R @ self.rel, R

    def route(self, p):
        """On the way to a cup, from the tower side or past the other cup: up, across, down. A smooth function of the hand position."""
        pc, _ = palm_frame(self.t.m, self.t.d, "right")
        safe, far = S.TABLE_Z + CUP_H + self.p["hop"], np.linalg.norm(p[:2] - pc[:2])
        if pc[1] < p[1] + 0.03 or far < 0.04:
            return p
        go = np.clip((pc[2] - safe + 0.05) / 0.03, 0, 1)              # sideways only when high enough
        z = safe if far > 0.10 else p[2] + (safe - p[2]) * np.clip((far - 0.04) / 0.06, 0, 1)
        return np.array([*(pc[:2] + go * (p[:2] - pc[:2])), z])

    def act(self):
        t, q, ph = self.t, self.p, self.phase
        if t.stage != self.stage0:                                    # the next cup (or the fallen one) is now the target
            self.stage0 = t.stage
            self.corr = np.zeros(3)
            ph = self.phase
            if t.stage < 2 and ph not in ("retreat", "release"):
                self.go("pre"); ph = "pre"
        b, up = t.poses.cup(t.act_i)
        f, T = t.touch(), (t.k - self.t0) * DT
        pc, _ = palm_frame(t.m, t.d, "right")
        a, close = np.zeros(12), np.zeros(5)
        goal, h = np.array([*t.goal, t.goal_z]), b[2] - t.rest_z
        near = np.linalg.norm(b[:2] - goal[:2])
        if ph == "pre":
            p, R = self.goal_pose(b, q["back"])
            w = self.route(p)
            a[:7], n, r = self.move(w, R, q["v_free"])
            close[:] = -1
            if np.linalg.norm(p - pc) < 0.012 and r < 0.06 or T > 6:
                self.go("reach")
        elif ph == "reach":
            p, R = self.goal_pose(b)
            a[:7], n, r = self.move(p, R, q["v_near"])
            if n < 0.005 and r < 0.05 or T > 1.8:
                self.go("close"); self.n_ok = 0
            elif n > 0.13:
                self.go("pre")
        elif ph == "close":
            a[:7] = self.track(*self.goal_pose(b), v=0.03)[0] if f.max() < 0.3 else 0
            close = np.clip((q["hold"] - t.c) / 0.08, -0.35, 0.35)
            good = f[0] > 0.8 and (f[1:5] > 0.4).sum() >= 2 and t.c.min() > 0.9 * q["hold"]
            self.n_ok = self.n_ok + 1 if good else 0
            if self.n_ok >= 3 or T > 2.0:
                self.begin_hold(b, pc); self.go("lift")
        elif ph in ("lift", "carry", "lower", "settle", "down"):
            sunk = self.rel0 - (b[2] - pc[2])
            close = self.grip(sunk)
            top = goal[2] + q["clear"]
            tgt, v = {"lift": (np.array([*self.lift_from[:2], top]), q["v_lift"]), "carry": (np.array([*goal[:2], top]), q["v_carry"]), "lower": (goal - [0, 0, q["press"]], q["v_down"]),
                      "settle": (goal - [0, 0, q["press"]], 0.05), "down": (np.array([*self.lift_from[:2], t.rest_z - 0.004]), q["v_down"] * 2)}[ph]
            if ph == "carry" and near > 0.03 and h < goal[2] - t.rest_z + 0.012:
                tgt[:2] = b[:2]                                       # too low to pass over the edge
            p, R = self.hold_pose(tgt, b, up)
            a[:7], n, r = self.move(p, R, v)
            if ph in ("lift", "carry") and T > 0.4 and f[:5].max() < 0.05:
                self.retries += 1; self.go("open")
            elif ph in ("lift", "carry") and sunk > 0.030 and near > 0.09:
                self.lift_from = b.copy(); self.go("down")
            elif ph == "down" and (h < 0.002 or T > 3):
                self.retries += 1; self.go("open")
            elif ph == "lift" and b[2] > top - 0.012:
                self.go("carry")
            elif ph == "carry" and near < q["near"] and up[2] > 0.998 and T > 0.2:
                self.go("lower")
            elif ph == "lower" and near > 0.015:
                self.go("carry")
            elif ph == "lower" and (b[2] - goal[2] < 0.0015 or T > 2.5):
                self.go("settle")
            elif ph == "settle" and T > q["settle"]:
                self.go("release")
        elif ph == "release":
            close[:] = -q["open"]
            if f.max() < 0.02 and T > 0.4 and t.c.max() < 0.45 or T > 2.0:
                self.go("retreat"); self.v = 0.0; self.left = b.copy()
        else:                                                         # retreat from the tower, or open and try again
            close[:] = -1 if ph == "open" else -0.6
            if ph == "open":
                self.left = b.copy()
            R = rotvec(np.array([0, 0, self.turned])) @ t.g.R0
            p = self.left - R @ t.g.c - R[:, 1] * q["away" if ph == "retreat" else "back"]
            if ph == "open" and T < 0.35:
                p = pc
            a[:7], n, r = self.move(p, R, q["v_near"])
            if ph == "retreat" and (n < 0.02 or T > 1.0) and t.stage < 2 and T > 0.4 or ph == "open" and T > 1.0:
                self.corr = np.zeros(3); self.go("pre")
        a[7:] = close
        return a


def trial(t, seed, kind="none", **kw):
    t.reset(seed)
    sk, ev, done, C = StackSkills(t, **kw), Events(t, kind, seed), False, []
    while not done:
        a = sk.act(); ev()
        _, done, i = t.step(a)
        if t.height() > 0.02 and t.stage < 2:
            C.append(t.contacts())
    C = np.array(C) if C else np.zeros((1, 8))
    i.update(retries=sk.retries, phases=sk.log, event=ev.applied, tip=float((C[:, 0] > .3).mean()), fingers=float((C[:, 1:5] > .3).sum(1).mean()), other=float((C[:, 5:] > .3).any(1).mean()))
    return i


if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    t, kind, ok = StackTask(), sys.argv[2] if len(sys.argv) > 2 else "none", 0
    for s in range(int(sys.argv[1])):
        i = trial(t, s, kind); ok += i["success"]
        print(s, "OK  " if i["success"] else "FAIL", f"t={i['t']:.1f} tower={i['tower']} off={i['off1'] * 1000:.1f},{i['off2'] * 1000:.1f}mm fell={i['fell']} fmax={i['fmax']:.1f} ev={i['event']:.1f} retries={i['retries']} tip={i['tip']:.2f} fing={i['fingers']:.1f} other={i['other']:.2f}", i["phases"][-12:])
    print("RESULT", kind, ok)
