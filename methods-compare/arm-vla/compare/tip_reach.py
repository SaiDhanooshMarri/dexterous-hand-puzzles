"""Which poses from tip_search.py can the arm take to every bottle and coaster position? Tries hand yaw angles in 10 degree steps."""
import sys
from multiprocessing import get_context

import numpy as np

import station as S
from skills import IK
from tip_search import unpack


def pose(x, yaw):
    """Palm rotation (columns in the world) for a bottle standing upright, and the bottle centre in the palm frame."""
    c, a, _ = unpack(x)
    e = np.array([0, 1.0, 0]) - a[1] * a; e /= np.linalg.norm(e)             # palm normal made horizontal
    B = np.column_stack([np.cross(a, e), e, a])                              # palm -> frame with a up (palm_frame is left-handed)
    w = np.radians(yaw)
    W = np.array([[np.cos(w), -np.sin(w), 0], [np.sin(w), np.cos(w), 0], [0, 0, 1]])
    return W @ B.T, c


def job(a):
    global ik
    k, x = a
    if "ik" not in globals():
        import warnings; warnings.filterwarnings("ignore")
        ik = IK(S.build_spec().compile())
    z = S.TABLE_Z + S.BOTTLE_H / 2
    P = [np.r_[S.BOTTLE_XY + np.array([i, j]) * .04, z + h] for i in (-1, 1) for j in (-1, 1) for h in (0.0, .085)]
    P += [np.r_[S.COASTER_XY + np.array([i, j]) * .03, z + h] for i in (-1, 1) for j in (-1, 1) for h in (0.0, .085)]
    best = (9, 0)
    for yaw in range(-180, 180, 10):
        R, c = pose(x, yaw)
        q, worst = S.HOME_READY, 0
        for b in P:
            q, e = ik.solve(q, b - R @ c, R, iters=60)
            from station import palm_frame
            import mujoco
            ik.d.qpos[:7] = q; mujoco.mj_kinematics(ik.m, ik.d)
            Rc = palm_frame(ik.m, ik.d, "right")[1]
            worst = max(worst, e + 0.05 * np.arccos(np.clip((np.trace(Rc.T @ R) - 1) / 2, -1, 1)))
            if worst > min(best[0], .05):
                break
        best = min(best, (worst, yaw))
    return k, *best


if __name__ == "__main__":
    z = np.load(sys.argv[1]); n = int(sys.argv[2])
    x, F = z["x"], z["F"]
    th = np.degrees(np.arctan2(-x[:, 5], x[:, 3]))
    pick = np.concatenate([np.where((th >= lo) & (th < lo + 20) & (z["cost"] < .15) & (z["nf"] == nf))[0][:n] for lo in range(-60, 130, 20) for nf in (2, 3, 4)])
    with get_context("spawn").Pool(8) as p:
        R = np.array(p.map(job, [(k, x[k]) for k in pick], chunksize=2))
    ok = R[R[:, 1] < 0.006]
    i = ok[:, 0].astype(int)
    np.savez(sys.argv[3], yaw=ok[:, 2], reach=ok[:, 1], **{k: z[k][i] for k in z.files})
    print("checked", len(pick), "reachable", len(ok))
    for lo in range(-60, 130, 20):
        s = (th[i] >= lo) & (th[i] < lo + 20); a = (th[pick] >= lo) & (th[pick] < lo + 20)
        print(f"tilt {lo}..{lo + 20}: {s.sum()}/{a.sum()} reachable", "best F by fingers", [(int(f), round(float(F[i][s & (z['nf'][i] == f)].max()), 1)) for f in (2, 3, 4) if (s & (z['nf'][i] == f)).any()],
              "yaws", sorted(set(ok[s, 2].astype(int)))[:12])
