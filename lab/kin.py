# Concepts used: product of exponentials (Brockett 1984; Lynch and Park, Modern Robotics), damped least squares inverse
# kinematics (Nakamura and Hanafusa 1986; Wampler 1986).
"""Forward and inverse kinematics of the two arms and two hands in plain NumPy.

The joint screws are measured once from the SuperDex model (turn one joint, look where the link went) and cached in
cache/kin.npz. After that no second "kinematic twin" of the robot is needed, which saves memory per station."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMVLA = HERE.parent
for p in (ARMVLA, ARMVLA / "puzzles", ARMVLA / "bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", str(ARMVLA.parents[1] / "superdex" / "project_superdex" / "assets"))
CFG = json.loads((HERE / "config" / "station.json").read_text())
SIDES = ("left", "right")
ARM = {"left": np.arange(0, 7), "right": np.arange(27, 34)}
HAND = {"left": np.arange(7, 27), "right": np.arange(34, 54)}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PAD = {"thumb": "link_07_thumb_pad", "index": "link_14_index_finger_pad", "middle": "link_21_middle_finger_pad",
       "ring": "link_28_ring_finger_pad", "pinky": "link_35_pinky_pad"}
CACHE = HERE / "cache" / "kin.npz"


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def rot(axis, a):
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = skew(k)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-7:
        return v / 2
    if np.pi - a < 1e-4:                                   # near a half turn: take the axis from R + I
        B = (R + np.eye(3)) / 2
        k = B[np.argmax(np.diag(B))]
        return a * k / np.linalg.norm(k)
    return a / (2 * np.sin(a)) * v


def quat_R(q):                                            # x y z w
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_quat(R):
    v = rotvec(R)
    a = np.linalg.norm(v)
    return np.r_[v / a * np.sin(a / 2), np.cos(a / 2)] if a > 1e-9 else np.array([0, 0, 0, 1.0])


def _measure():
    """Zero pose of every tool link and the screw (axis w, point p) of every joint, all in the station frame."""
    from arm_kin import Kin
    k = Kin(base_xyz=(0, 0, CFG["base_z"]))
    tools = {f"{s}_wrist": f"{s}_link_01_wrist" for s in SIDES}
    tools |= {f"{s}_{f}": f"{s}_{n}" for s in SIDES for f, n in PAD.items()}
    z = np.zeros(54)
    M = k.fk(z, tools.values())
    out = {f"M_{t}": np.c_[M[n][1], M[n][0]] for t, n in tools.items()}
    w, p, a = np.zeros((54, 3)), np.zeros((54, 3)), 0.6
    for s in SIDES:
        for j in np.r_[ARM[s], HAND[s]]:
            i = j - HAND[s][0]
            tool = tools[f"{s}_wrist"] if i < 0 else tools[f"{s}_{FINGERS[i // 4]}"]
            q = z.copy(); q[j] = a
            k.set(q)
            t1, R1 = k.pose(tool)
            t0, R0 = M[tool]
            R = R1 @ R0.T
            w[j] = rotvec(R) / a
            # fixed point of the motion x -> R x + (t1 - R t0): solve with the free direction along the axis removed
            p[j] = np.linalg.lstsq(np.eye(3) - R, t1 - R @ t0, rcond=None)[0]
    q = np.random.default_rng(0).uniform(np.maximum(k.lo, -1), np.minimum(k.hi, 1))
    chk = k.fk(q, tools.values())
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, w=w, p=p, lo=k.lo, hi=k.hi, q_home=k.q0, q_chk=q, **out,
             **{f"C_{t}": np.c_[chk[n][1], chk[n][0]] for t, n in tools.items()})


class RobotKin:
    def __init__(self):
        if not CACHE.exists():
            _measure()
        z = np.load(CACHE)
        self.w, self.p, self.lo, self.hi, self.q_home = z["w"], z["p"], z["lo"], z["hi"], z["q_home"]
        for s in SIDES:                                    # beyond this the wrist housing touches the forearm (measured)
            self.lo[ARM[s][5]], self.hi[ARM[s][5]] = -.60, .60
        self.M = {k[2:]: (z[k][:, 3], z[k][:, :3]) for k in z.files if k.startswith("M_")}
        self.chk = z["q_chk"], {k[2:]: (z[k][:, 3], z[k][:, :3]) for k in z.files if k.startswith("C_")}
        self.surf = {}

    def chain(self, tool):
        s, t = tool.split("_", 1)
        return ARM[s] if t == "wrist" else np.r_[ARM[s], HAND[s][4 * FINGERS.index(t):4 * FINGERS.index(t) + 4]]

    def fk(self, q, tool, point=None, jac=False):
        """Position (of `point`, given in the link frame) and rotation; with jac also the (6, n) Jacobian over chain(tool)."""
        ids = self.chain(tool)
        R, t, ax, pt = np.eye(3), np.zeros(3), [], []
        for j in ids:
            if jac:
                ax.append(R @ self.w[j]); pt.append(R @ self.p[j] + t)
            E = rot(self.w[j], q[j])
            t = R @ (self.p[j] - E @ self.p[j]) + t
            R = R @ E
        p0, R0 = self.M[tool]
        if point is not None:
            p0 = p0 + R0 @ point
        x, Rx = R @ p0 + t, R @ R0
        if not jac:
            return x, Rx
        A, P = np.array(ax), np.array(pt)
        return x, Rx, np.vstack([np.cross(A, x - P).T, A.T])

    def ik(self, side, pos, R, q, iters=8, nominal=None, w_rot=0.12):
        """Arm joints that bring the wrist link to (pos, R), starting from q (54). Returns (q54, mm, degrees)."""
        q, ids = q.copy(), ARM[side]
        nom = self.q_home[ids] if nominal is None else nominal
        for _ in range(iters):
            x, Rx, J = self.fk(q, f"{side}_wrist", jac=True)
            e = np.r_[pos - x, w_rot * rotvec(R @ Rx.T)]
            if np.abs(e).max() < 2e-5:
                break
            J = np.vstack([J[:3], w_rot * J[3:]])
            G = J.T @ np.linalg.inv(J @ J.T + 1e-5 * np.eye(6))
            dq = G @ e + (np.eye(7) - G @ J) @ (0.05 * (nom - q[ids]))      # the spare joint drifts to the nominal pose
            n = np.abs(dq).max()
            q[ids] = np.clip(q[ids] + dq * min(1, 0.3 / max(n, 1e-9)), self.lo[ids] + .01, self.hi[ids] - .01)
        x, Rx = self.fk(q, f"{side}_wrist")
        return q, 1000 * float(np.linalg.norm(pos - x)), float(np.degrees(np.linalg.norm(rotvec(R @ Rx.T))))


if __name__ == "__main__":
    k = RobotKin()
    q, ref = k.chk
    for t, (p, R) in ref.items():
        x, Rx = k.fk(q, t)
        assert np.linalg.norm(x - p) < 1e-4 and np.abs(Rx - R).max() < 1e-3, (t, x, p)
    print("numpy kinematics agrees with SuperDex on a random pose, 12 links, < 0.1 mm")
