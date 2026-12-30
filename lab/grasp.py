# Concepts used: precision grips (Napier 1956; Feix et al. 2016), grasp design as a least-squares inverse kinematics
# problem, joint offsets from the Jacobian transpose (Salisbury and Craig 1982), so that spring-like finger servos press
# with a wanted fingertip force.
"""Fingertip grasps for the Wuji Hand 2: thumb pad on one side, finger pads on the other, palm never touching.

    g = design("side", width=0.06)          # solved once per width, cached in cache/grasps.json
    q20 = g.joints(gap, force)              # finger targets for an opening gap [m] or, at gap 0, a squeeze force [N]

"side": hand horizontal, thumb side up, three fingers above each other on the far face (bottles, tall blocks).
"top":  hand over the object, thumb against index and middle finger (cubes, small parts)."""
from __future__ import annotations

import json

import numpy as np

from kin import CFG, FINGERS, HAND, HERE, RobotKin, rot, rotvec

CACHE = HERE / "cache" / "grasps.json"
TOUCH_PT = {"thumb": np.array([0, .0106, -.016]), "finger": np.array([0, .0077, -.016])}      # middle of the soft pad, link frame
TOUCH_N = {"thumb": np.array([0, .950, -.312]), "finger": np.array([0, .963, -.270])}
KIND = {"side": dict(fingers=("index", "middle", "ring"), at=(.026, 0., -.026)),
        "top": dict(fingers=("index", "middle"), at=(.012, -.012))}
OPEN_GAPS = np.array([0.0, 0.006, 0.014, 0.024])           # extra opening per side, metres
NICE = np.array([.55, -.5, .2, .3] + [.75, 0, .6, .3] * 4)  # relaxed, slightly curled hand


def _key(f):
    return "thumb" if f == "thumb" else "finger"


def _solve(kin, kind, width):
    from scipy.optimize import least_squares
    spec = KIND[kind]
    ids, fs = HAND["right"], ("thumb",) + spec["fingers"]
    Mw = kin.M["right_wrist"]                              # arm joints at zero: wrist frame is fixed
    lo, hi = kin.lo[ids] + .03, kin.hi[ids] - .03
    use = np.concatenate([np.arange(4 * FINGERS.index(f), 4 * FINGERS.index(f) + 4) for f in fs])

    def pads(q20):
        q = np.zeros(54); q[ids] = q20
        out = []
        for f in fs:
            x, R = kin.fk(q, f"right_{f}", TOUCH_PT[_key(f)])
            out.append((Mw[1].T @ (x - Mw[0]), Mw[1].T @ (R @ TOUCH_N[_key(f)])))
        return out

    def frame(v):
        """object axes in the wrist frame: a = towards the thumb, u = up, d = a x u"""
        R = rot(v, np.linalg.norm(v)) if np.linalg.norm(v) > 1e-9 else np.eye(3)
        return R @ R0

    # start guess: side: up = thumb side (+x); top: up = towards the wrist (+z)
    a0 = np.array([0, -.35, .94]) if kind == "side" else np.array([.35, .45, .1])
    u0 = np.array([1., 0, 0]) if kind == "side" else np.array([0., 0, 1])
    a0 = a0 - u0 * (a0 @ u0); a0 /= np.linalg.norm(a0)
    R0 = np.column_stack([a0, u0, np.cross(a0, u0)])
    spread = 1 if kind == "side" else 2

    def res(z, gap, c_fix=None, R_fix=None, q_ref=None):
        q20 = q_full(z[:len(use)])
        c, R = (z[-6:-3], frame(z[-3:])) if c_fix is None else (c_fix, R_fix)
        a, s = R[:, 0], R[:, spread]
        P = pads(q20)
        r = [(P[0][0] - (c + a * (width / 2 + gap))) * 400, (P[0][1] + a) * (1.6 if gap == 0 else .5)]
        for (x, n), h in zip(P[1:], spec["at"]):
            sgn = np.sign(R[:, spread] @ [1, 0, 0]) or 1
            r += [(x - (c - a * (width / 2 + gap) + s * sgn * h)) * 400, (n - a) * (1.6 if gap == 0 else .5)]
        r.append((z[:len(use)] - (NICE[use] if q_ref is None else q_ref[use])) * .10)
        if c_fix is None:
            r += [z[-3:] * .25, np.maximum(0, [.052 - c[1] if kind == "side" else .035 - c[1]]) * 100]
        return np.concatenate(r)

    def q_full(x):
        q = NICE.copy(); q[use] = x
        if kind == "top":                                  # spare fingers curl away from the bench
            q[12:20] = [-.45, -.1, .9, .5, -.45, -.1, .9, .5]
        return q

    best = None
    for y in (.05, .065, .08):
        for zc in (-.10, -.12, -.14):
            z0 = np.r_[NICE[use], .01, y, zc, 0, 0, 0]
            z0[:len(use)] = np.clip(z0[:len(use)], lo[use], hi[use])
            s = least_squares(res, z0, args=(0.0,), bounds=(np.r_[lo[use], [-1] * 6], np.r_[hi[use], [1] * 6]), max_nfev=80)
            if best is None or s.cost < best.cost:
                best = s
    z, qs = best.x, [q_full(best.x[:len(use)])]
    c, R = z[-6:-3], frame(z[-3:])
    for g in OPEN_GAPS[1:]:
        s = least_squares(res, qs[-1][use], args=(g, c, R, qs[-1]), bounds=(lo[use], hi[use]), max_nfev=60)
        qs.append(q_full(s.x))
    P = pads(qs[0])
    err = [1000 * abs((x - c) @ R[:, 0] - (width / 2 if i == 0 else -width / 2)) for i, (x, n) in enumerate(P)]
    ang = [np.degrees(np.arccos(np.clip(n @ R[:, 0] * (-1 if i == 0 else 1), -1, 1))) for i, (x, n) in enumerate(P)]
    return dict(kind=kind, width=width, centre=c.tolist(), axes=R.tolist(), q=[q.tolist() for q in qs],
                pad_mm=np.round(err, 2).tolist(), pad_deg=np.round(ang, 1).tolist(), cost=float(best.cost))


class Grasp:
    def __init__(self, d, kin):
        self.d, self.kin = d, kin
        self.kind, self.width = d["kind"], d["width"]
        self.fingers = ("thumb",) + KIND[self.kind]["fingers"]
        self.centre, self.axes, self.q = np.array(d["centre"]), np.array(d["axes"]), np.array(d["q"])
        self.k = CFG["control"]["finger_stiffness"]
        q = np.zeros(54); q[HAND["right"]] = self.q[0]
        Mw, self.tau1 = kin.M["right_wrist"], np.zeros(20)
        share = 1 / (len(self.fingers) - 1)
        for f in self.fingers:                              # joint torques for 1 N of squeeze (fingers share the thumb's force)
            i = FINGERS.index(f)
            _, _, J = kin.fk(q, f"right_{f}", TOUCH_PT[_key(f)], jac=True)
            n = Mw[1] @ self.axes[:, 0] * (-1 if f == "thumb" else share)
            self.tau1[4 * i:4 * i + 4] = J[:3, 7:].T @ n

        if self.kind == "side":                             # the little finger stays as open as the ring finger ever gets
            self.q[:, 16:20] = self.q[-1, 12:16] - [.12, 0, 0, 0]

    def way_out(self, R, dist=.10):
        """World vector along which the open hand can leave the object without touching it."""
        if self.kind == "top":
            return np.array([0, 0, .07])
        d = R @ self.axes[:, 2]
        return dist * d * np.sign(d @ (R @ -self.centre))

    def joints(self, gap=0.0, force=0.0):
        q = np.array([np.interp(gap, OPEN_GAPS, self.q[:, j]) for j in range(20)])
        return q + self.tau1 * force / self.k

    def wrist(self, obj_xyz, pinch_dir):
        """Wrist pose that puts the grasp centre on obj_xyz with the object upright and the thumb on the side `pinch_dir`."""
        a = np.array([pinch_dir[0], pinch_dir[1], 0.0]); a /= np.linalg.norm(a)
        W = np.column_stack([a, [0, 0, 1.0], np.cross(a, [0, 0, 1.0])])
        R = W @ self.axes.T
        return np.asarray(obj_xyz, float) - R @ self.centre, R


def design(kind, width, kin=None):
    kin = kin or RobotKin()
    key, book = f"{kind}_{1000 * width:.0f}", {}
    if CACHE.exists():
        book = json.loads(CACHE.read_text())
    if key not in book:
        book[key] = _solve(kin, kind, width)
        CACHE.write_text(json.dumps(book, indent=1))
    return Grasp(book[key], kin)


if __name__ == "__main__":
    K = RobotKin()
    for kind, w in (("side", .062), ("side", .060), ("top", .050)):
        g = design(kind, w, K)
        print(kind, w, "pad position error mm", g.d["pad_mm"], "pad angle deg", g.d["pad_deg"], "centre", np.round(g.centre, 3),
              "a", np.round(g.axes[:, 0], 2), "u", np.round(g.axes[:, 1], 2), "cost", round(g.d["cost"], 3))
        print("  q", np.round(g.q[0], 2).tolist())
        best = []
        for az in range(0, 360, 10):
            p, R = g.wrist([.38, -.13, .75 + (.06 if kind == "side" else .03)], [np.cos(np.radians(az)), np.sin(np.radians(az))])
            q, mm, deg = K.ik("right", p, R, K.q_home, iters=80)
            best.append((mm + deg, az, round(mm, 1), round(deg, 1), np.round(q[27:34], 2).tolist()))
        for b in sorted(best)[:5]: print("  ", b[1:])
