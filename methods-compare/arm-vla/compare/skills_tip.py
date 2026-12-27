"""A second skill controller that holds the bottle like a person holds a glass: thumb tip against the opposing fingertips,
palm and thumb base clear of it. Same station, 12 actions, observation, control rate and success test as task.py; only the
meaning of "closure 0..1" changes, because the hand opens and closes between two other poses (tip_grasp.npz).

    python skills_tip.py 8                               tuning seeds 0-7, prints phases and what touched the bottle

Concepts used: the grasp comes from tip_search.py; squeeze set by joint-target offsets (torque / servo gain); touch-gated
closing; retry when the bottle stayed behind; speed-limited motion with limited acceleration.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import mujoco
import numpy as np

import station as S
from skills import Skills, rotvec
from station import palm_frame
from task import C_MAX, Task

HERE = Path(__file__).resolve().parent
GRASP_FILE = os.environ.get("TIP_GRASP", HERE / "tip_grasp.npz")


class Grasp:
    """hand poses (20 joint targets each) and the bottle centre / hand orientation of one grasp."""

    def __init__(self, q_open, q_touch, q_squeeze, c, R0, ctrl=None):
        self.ctrl = ctrl or {}                         # controller numbers tuned together with this grasp
        self.q_open, self.q_touch, self.q_squeeze, self.c, self.R0 = map(np.asarray, (q_open, q_touch, q_squeeze, c, R0))

    @classmethod
    def load(cls, f=GRASP_FILE):
        z = np.load(f)
        return cls(*(z[k] for k in ("q_open", "q_touch", "q_squeeze", "c", "R0")), json.loads(str(z["ctrl"])) if "ctrl" in z.files else None)

    def save(self, f):
        np.savez(f, q_open=self.q_open, q_touch=self.q_touch, q_squeeze=self.q_squeeze, c=self.c, R0=self.R0, ctrl=json.dumps(self.ctrl))

    def targets(self, c, xp=np):
        """closure 0 = open, 0.7 = tips on the bottle, 1 = planned squeeze, up to 1.25 = firmer."""
        c = xp.repeat(c, 4)
        a, b, s = map(xp.asarray, (self.q_open, self.q_touch, self.q_squeeze))
        return xp.where(c < 0.7, a + (b - a) * c / 0.7, b + (s - b) * (c - 0.7) / 0.3)


class TipTask(Task):
    def __init__(self, jitter=0.04, model=None, grasp=None):
        self.g = grasp or Grasp.load()
        super().__init__(jitter, model)
        m = self.m
        self.bb, self.group = m.body("bottle").id, np.full(m.nbody, -1)
        for i in range(m.nbody):                       # 0 thumb tip link, 1-4 fingertip links, 5 thumb base, 6 palm, 7 other finger links
            n = m.body(i).name
            if n.startswith("r_"):
                self.group[i] = 5 if "thumb" in n else 7 if any(f in n for f in S.FINGERS) else 6
        for k, f in enumerate(S.FINGERS):
            self.group[m.body(f"r_{f}_distal").id] = k

    def _ctrl(self):
        self.d.ctrl[:7] = self.q_t
        self.d.ctrl[7:27] = np.clip(self.g.targets(self.c), self.flo, self.fhi)

    def contacts(self):
        """Normal force on the bottle from each hand part (see group above)."""
        out, f, d = np.zeros(8), np.zeros(6), self.d
        for k in range(d.ncon):
            b = self.m.geom_bodyid[d.contact[k].geom]
            if self.bb in b:
                g = self.group[b[0] + b[1] - self.bb]
                if g >= 0:
                    mujoco.mj_contactForce(self.m, d, k, f)
                    out[g] += f[0]
        return out


SET = dict(back=0.085, v_free=0.40, v_near=0.16, v_lift=0.22, v_carry=0.34, v_lower=0.13, acc=1.6, close=0.30, hold=1.0, firm=0.4, settle=0.16, open=0.30, over=0.0, top=0.075)


class TipSkills(Skills):
    def __init__(self, task, **kw):
        self.p = {**SET, **task.g.ctrl, **kw}
        super().__init__(task)

    def reset(self):
        super().reset()
        self.v, self.n_ok = 0.0, 0

    def goal_pose(self, b, dn=0.0):
        R = self.t.g.R0
        return b - R @ self.t.g.c - R[:, 1] * dn, R

    def move(self, p, R, v):
        """track() with limited acceleration and a soft stop."""
        pc, _ = palm_frame(self.t.m, self.t.d, "right")
        n = np.linalg.norm(p - pc)
        self.v = min(v, self.v + self.p["acc"] * 0.04, max(np.sqrt(self.p["acc"] * n), 0.02))
        return self.track(p, R, v=self.v)

    def act(self):
        t, q = self.t, self.p
        b, Rb = t.bottle()
        f = t.touch()
        T = (t.k - self.t0) * 0.04
        a, close, ph = np.zeros(12), np.zeros(5), self.phase
        pc, _ = palm_frame(t.m, t.d, "right")
        goal = np.array([*t.goal, t.rest_z])
        if ph == "pre":
            p, R = self.goal_pose(b, q["back"])
            a[:7], n, r = self.move(p, R, q["v_free"])
            close[:] = -1
            if n < 0.012 and r < 0.06 or T > 2.5:
                self.go("reach")
        elif ph == "reach":
            p, R = self.goal_pose(b)
            a[:7], n, r = self.move(p, R, q["v_near"])
            if n < 0.005 and r < 0.05 or T > 1.8:
                self.go("close"); self.n_ok = 0
        elif ph == "close":
            a[:7] = self.track(*self.goal_pose(b), v=0.03)[0] if f.max() < 0.3 else 0
            close = np.clip((q["hold"] - t.c) / 0.08, -q["close"], q["close"])
            good = f[0] > 0.8 and (f[1:5] > 0.4).sum() >= 2 and t.c.min() > 0.9 * q["hold"]
            self.n_ok = self.n_ok + 1 if good else 0
            if self.n_ok >= 3 or T > 2.2:
                self.rel = self.rel0 = b - pc
                self.lift_from = b.copy()
                self.go("lift")
        elif ph in ("lift", "carry", "lower", "settle"):
            z = Rb[:, 2]
            self.tilt = 0.8 * self.tilt + 0.2 * np.cross(z, [0, 0, 1.0])
            self.corr = np.clip(self.corr + 0.10 * self.tilt, -0.35, 0.35)
            R = rotvec(self.corr) @ t.g.R0
            sunk = self.rel0[2] - (b[2] - pc[2])                     # firmer when the bottle slides in the hand
            want = np.clip(q["hold"] + q["firm"] * np.clip(sunk / 0.01, 0, 1), 0, C_MAX)
            close = np.clip((want - t.c) / 0.08, -0.3, 0.6)
            top = t.rest_z + q["top"]
            tgt = {"lift": np.array([*self.lift_from[:2], top]), "carry": np.array([*goal[:2], top])}.get(ph, goal - [0, 0, 0.003])
            v = {"lift": q["v_lift"], "carry": q["v_carry"]}.get(ph, q["v_lower"])
            a[:7], n, r = self.move(tgt - self.rel_now(b, pc), R, v)
            if ph in ("lift", "carry") and T > 0.4 and (sunk > 0.035 or f[:5].max() < 0.05):
                self.retries += 1
                self.go("open")
            elif ph == "lift" and b[2] > top - 0.015:
                self.go("carry")
            elif ph == "carry" and np.linalg.norm(b[:2] - goal[:2]) < 0.008:
                self.go("lower")
            elif ph == "lower" and (b[2] - t.rest_z < 0.002 or T > 2.5):
                self.go("settle")
            elif ph == "settle" and T > q["settle"]:
                self.go("release")
        elif ph == "release":
            close[:] = -q["open"]
            if f.max() < 0.02 and T > 0.4 and t.c.max() < 0.45 or T > 2.0:
                self.go("retreat"); self.v = 0.0
        else:                                                        # retreat after placing, or open and try again
            close[:] = -1 if ph == "open" else -0.5
            p, R = self.goal_pose(b, q["back"])
            if ph == "open" and T < 0.35:
                p = pc
            a[:7], n, r = self.move(p, R, q["v_near"])
            off = np.linalg.norm(b[:2] - goal[:2]) > 0.028
            if ph == "open" and T > 1.0 or ph == "retreat" and T > 0.7 and off and b[2] < t.rest_z + 0.01:
                self.corr = np.zeros(3)
                self.retries += ph == "retreat"
                self.go("pre")
        a[7:] = close
        return a


def trial(t, seed, disturb="none", **kw):
    """One episode; returns success, what touched the bottle while carrying it, and how it was held."""
    from agentic import Disturb
    t.reset(seed)
    sk, ev, done, C = TipSkills(t, **kw), Disturb(t, disturb, seed), False, []
    while not done:
        a = sk.act(); ev()
        _, done, i = t.step(a)
        if t.bottle()[0][2] - t.rest_z > 0.02:
            C.append(t.contacts())
    C = np.array(C) if C else np.zeros((1, 8))
    i.update(retries=sk.retries, phases=sk.log, tip=float((C[:, 0] > .3).mean()), fingers=float((C[:, 1:5] > .3).sum(1).mean()),
             base=float((C[:, 5] > .3).mean()), palm=float((C[:, 6] > .3).mean()), other=float((C[:, 7] > .3).mean()), force=C.mean(0).round(1), carry=len(C))
    return i


if __name__ == "__main__":
    import sys
    import warnings; warnings.filterwarnings("ignore")
    t, D = TipTask(), sys.argv[2] if len(sys.argv) > 2 else "none"
    for s in range(int(sys.argv[1])):
        i = trial(t, s, D)
        print(s, "OK  " if i["success"] else "FAIL", f"t={i['t']:.1f} retries={i['retries']} tip={i['tip']:.2f} fingers={i['fingers']:.1f} base={i['base']:.2f} palm={i['palm']:.2f} other={i['other']:.2f} f={i['force']}", i["phases"][-6:])
