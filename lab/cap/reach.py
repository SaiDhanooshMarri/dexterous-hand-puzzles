"""Reach study: bottle positions where the left hand can hold the body (side grasp) and the right hand can turn the cap
(top grasp) through the widest range of wrist turn about the bottle axis."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grasp import design  # noqa: E402
from kin import ARM, RobotKin, rot  # noqa: E402

M = np.diag([1., -1, 1])
Z0, BH, CH = .75, .14, .022            # bench top, bottle body height, cap height
K = RobotKin()
side, top = design("side", .062, K), design("top", .032, K)


def left_pose(b, az, h=.07):
    """Left wrist for a side grasp at height h on the bottle at b (x, y), thumb towards azimuth az (seen from the left arm)."""
    p, R = side.wrist(M @ np.r_[b, Z0 + h], [np.cos(np.radians(az)), np.sin(np.radians(az))])
    return M @ p, M @ R @ M


def right_pose(b, az, turn):
    c = np.r_[b, Z0 + BH + CH / 2 + .002]
    p, R = top.wrist(c, [np.cos(np.radians(az)), np.sin(np.radians(az))])
    T = rot([0, 0, 1.], np.radians(turn))
    return c + T @ (p - c), T @ R


def solve(side_, p, R, q):
    best = None
    for seed in (q, K.q_home):
        x, mm, deg = K.ik(side_, p, R, seed, iters=120)
        if best is None or mm + deg < best[1] + best[2]:
            best = (x, mm, deg)
    return best


if __name__ == "__main__":
    out = []
    for bx in (.34, .37, .40):
        for by in (.06, .09, .12):
            b = np.array([bx, by])
            L = min((solve("left", *left_pose(b, az), K.q_home)[1:] + (az,) for az in range(60, 181, 15)), key=lambda r: r[0] + r[1])
            for az in range(150, 271, 15):
                q, ok, turns = K.q_home.copy(), [], []
                for t in range(0, 181, 10):                       # walk the turn up from 0 while the arm can follow
                    q, mm, deg = solve("right", *right_pose(b, az, t), q)
                    if mm > 3 or deg > 3:
                        break
                    turns.append(t)
                q, back = K.q_home.copy(), []
                for t in range(0, -181, -10):
                    q, mm, deg = solve("right", *right_pose(b, az, t), q)
                    if mm > 3 or deg > 3:
                        break
                    back.append(t)
                if turns and back:
                    out.append((max(turns) - min(back), bx, by, az, min(back), max(turns), round(L[0], 1), round(L[1], 1), L[2]))
    out.sort(reverse=True)
    print("range deg, bottle x, y, right az, from, to, left mm, deg, left az")
    for r in out[:12]:
        print(r)
