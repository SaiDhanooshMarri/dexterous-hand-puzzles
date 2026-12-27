"""Search for a true fingertip grasp of the bottle: thumb tip against the opposing fingertips, palm and thumb base clear.

    python tip_search.py 60 --workers 8 --out tip_poses.npz        60 s per worker, no physics, seeds are search seeds only

Step 1 (geometry): random hand poses are pulled by least squares onto "every tip pad touches the bottle, nothing else does".
Step 2 (statics): a linear program gives the largest steady downward pull the pose can hold inside the friction cones and
the real joint torque limits, and the finger joint torques of a firm squeeze without load.

Concepts used: grasp synthesis as nonlinear least squares; force closure with linearised friction cones and joint torque
limits (linear programming).
"""
import argparse
import time
from multiprocessing import get_context

import mujoco
import numpy as np
from scipy.optimize import least_squares, linprog

import station as S
from station import palm_frame

MU, WEIGHT = 1.2, 0.255 * 9.81
R0 = S.BOTTLE_R


class Hand:
    def __init__(self):
        import warnings; warnings.filterwarnings("ignore")
        self.m = m = S.build_spec().compile(); self.d = mujoco.MjData(m)
        self.d.qpos[:7] = S.HOME_READY
        mujoco.mj_forward(m, self.d)
        self.lo, self.hi = m.jnt_range[7:27, 0] + 0.05, m.jnt_range[7:27, 1] - 0.05
        self.tau = m.actuator_forcerange[7:27, 1].copy(); self.kp = m.actuator_gainprm[7:27, 0].copy()
        g = [i for i in range(m.ngeom) if m.geom_contype[i] == 2 and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE]
        self.dist = np.array([m.geom(f"r_{f}_distal_col").id for f in S.FINGERS])
        self.rest = np.array([i for i in g if i not in set(self.dist)])
        self.all = np.r_[self.dist, self.rest]
        self.palm = m.geom("r_palm_col").id
        u = np.linspace(-1, 1, 5)
        A, B = np.meshgrid(u, u)
        s = m.geom_size[self.palm]
        self.face = np.c_[A.ravel() * s[0], np.full(25, s[1]), B.ravel() * s[2]]

    def fk(self, q):
        """Capsules in the palm frame: ends (n, 2, 3), radii; pad directions; palm face points."""
        m, d = self.m, self.d
        d.qpos[7:27] = q
        mujoco.mj_kinematics(m, d)
        p, R = palm_frame(m, d, "right")
        X = (d.geom_xpos[self.all] - p) @ R
        Z = d.geom_xmat[self.all].reshape(-1, 3, 3)[:, :, 2] @ R
        h = m.geom_size[self.all, 1][:, None]
        pad = d.xmat[m.geom_bodyid[self.dist]].reshape(-1, 3, 3)[:, :, 1] @ R
        tip = (d.xpos[m.geom_bodyid[self.dist]] - p) @ R
        s = np.sign(((X[:5] - tip) * Z[:5]).sum(1)); Z[:5] *= s[:, None]          # distal capsules point to the tip
        F = (d.geom_xpos[self.palm] + self.face @ d.geom_xmat[self.palm].reshape(3, 3).T - p) @ R
        return np.stack([X - h * Z, X + h * Z], 1), m.geom_size[self.all, 0], pad, F


def seg_line(E, c, a):
    """Closest approach of segments E (n,2,3) to the line c + s a: distance, parameter 0..1, direction to the line, height."""
    A = E[:, 0] - c
    D = E[:, 1] - E[:, 0]
    Ap, Dp = A - (A @ a)[:, None] * a, D - (D @ a)[:, None] * a
    t = np.clip(-(Ap * Dp).sum(1) / np.maximum((Dp ** 2).sum(1), 1e-12), 0, 1)
    P = Ap + t[:, None] * Dp
    r = np.linalg.norm(P, axis=1)
    return r, t, -P / np.maximum(r, 1e-9)[:, None], (A + t[:, None] * D) @ a


def unpack(x):
    a = x[3:6] / np.linalg.norm(x[3:6])
    return x[:3], a, x[6:26]


def residual(x, H, use):
    c, a, q = unpack(x)
    E, rad, pad, F = H.fk(q)
    r, t, n, h = seg_line(E, c, a)
    pos = lambda v: np.maximum(v, 0)
    k = np.r_[0, use]
    u = n[use].mean(0); u /= max(np.linalg.norm(u), 1e-9)
    f = F - c; fr = np.linalg.norm(f - (f @ a)[:, None] * a, axis=1)
    off = np.setdiff1d(np.arange(5), k)
    P = E[1:5].mean(1); near = np.linalg.norm(np.diff(P, axis=0), axis=1)
    al = (pad[:5] * n[:5]).sum(1)
    return np.concatenate([
        (r[k] - R0 - rad[k] + 0.0005) / 0.001,                               # tips touch
        pos(0.75 - al[k]) * 6, pos(0.35 - t[k]) * 4,                         # with the pad, near the tip
        pos(R0 + rad[off] + 0.006 - r[off]) / 0.002,
        pos(R0 + rad[5:] + 0.006 - r[5:]) / 0.0015, pos(R0 + 0.008 - fr) / 0.0015,       # everything else is clear
        [pos(0.94 + n[0] @ u) * 12, pos(abs(h[0] - h[use].mean()) - 0.008) / 0.003],     # thumb opposite the fingers
        pos(np.abs(h[k] - 0.005) - 0.055) / 0.004, pos(-0.070 - (E @ a - c @ a).min(1) + rad) / 0.004,  # on the wall, above the bench
        pos(0.017 - near) / 0.003, 0.15 * (q[[7, 11, 15, 19]] - 0.6 * q[[6, 10, 14, 18]]), [np.linalg.norm(x[3:6]) - 1],
        0.1 * q[[5, 9, 13, 17]]])


def statics(H, x, use, mu=MU):
    """(largest pull N beside the weight, tip normal forces and joint torques of the firmest unloaded squeeze)."""
    c, a, q = unpack(x)
    m, d = H.m, H.d
    E, rad, _, _ = H.fk(q)
    mujoco.mj_comPos(m, d)
    p, R = palm_frame(m, d, "right")
    r, t, n, h = seg_line(E, c, a)
    k = np.r_[0, use]
    G, T, N = [], [], []
    for i in k:
        P = E[i, 0] + t[i] * (E[i, 1] - E[i, 0]) + n[i] * rad[i]
        s = np.cross(a, n[i])
        J = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, J, None, p + R @ P, int(m.geom_bodyid[H.dist[i]]))
        J = (R.T @ J)[:, 7:27]
        for w in np.arange(4) * np.pi / 2:                                   # pyramidal cone, as in the simulator
            f = n[i] + mu * (np.cos(w) * a + np.sin(w) * s)
            G.append(np.r_[f, np.cross(P - c, f) / 0.03]); T.append(J.T @ f); N.append(i)
    G, T, N = np.array(G).T, np.array(T).T, np.array(N)
    lim = 0.95 * H.tau
    W = np.r_[-a, 0, 0, 0]
    A = np.vstack([np.c_[T, np.zeros(20)], np.c_[-T, np.zeros(20)]])
    s1 = linprog(np.r_[np.zeros(G.shape[1]), -1], A_ub=A, b_ub=np.r_[lim, lim], A_eq=np.c_[G, W], b_eq=np.zeros(6), method="highs")
    s2 = linprog(-(N == 0).astype(float), A_ub=np.vstack([T, -T]), b_ub=np.r_[lim, lim] * 0.8, A_eq=G, b_eq=-W * WEIGHT, method="highs")
    if s1.status or s2.status:
        return 0.0, None, None
    return float(s1.x[-1] - WEIGHT), np.array([s2.x[N == i].sum() for i in range(5)]), T @ s2.x


def work(job):
    seed, secs, use = job
    H, rng, out, n = Hand(), np.random.default_rng(seed), [], 0
    lo = np.r_[[-.10, .02, -.06], [-1.2] * 3, H.lo]; hi = np.r_[[.12, .16, .20], [1.2] * 3, H.hi]
    t0 = time.time()
    while time.time() - t0 < secs:
        n += 1
        th = rng.uniform(-0.4, 2.0)                                          # 0 = side grasp, pi/2 = from above
        a = np.array([np.cos(th), rng.normal(0, .25), -np.sin(th)]); a /= np.linalg.norm(a)
        q = np.zeros(20)
        q[:4] = rng.uniform(H.lo[:4], H.hi[:4])
        for i in range(4):
            q[4 + 4 * i:8 + 4 * i] = [rng.uniform(0, 1.2), rng.normal(0, .15), rng.uniform(0, 1.3), rng.uniform(0, .8)]
        x0 = np.clip(np.r_[rng.uniform([-.03, .05, .02], [.06, .09, .12]), a, q], lo + 1e-3, hi - 1e-3)
        s = least_squares(residual, x0, bounds=(lo, hi), args=(H, use), max_nfev=40, x_scale=np.r_[[.02] * 3, [.3] * 3, [.3] * 20])
        if s.cost > 0.6:
            continue
        F, sq, tau = statics(H, s.x, use)
        if sq is not None:
            out.append((F, s.cost, np.r_[s.x], sq, tau))
    return n, use, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("secs", type=float); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--out", default="tip_poses.npz")
    ap.add_argument("--seed", type=int, default=0)
    A = ap.parse_args()
    sets = [np.array([1, 2, 3, 4]), np.array([1, 2, 3]), np.array([1, 2, 3, 4]), np.array([1, 2])]
    with get_context("spawn").Pool(A.workers) as p:
        Rr = p.map(work, [(A.seed + i, A.secs, sets[i % 4]) for i in range(A.workers)])
    L = [(F, c, x, sq, tau, len(u)) for _, u, o in Rr for F, c, x, sq, tau in o]
    L.sort(key=lambda v: -v[0])
    np.savez(A.out, F=[v[0] for v in L], cost=[v[1] for v in L], x=[v[2] for v in L], squeeze=[v[3] for v in L], tau=[v[4] for v in L], nf=[v[5] for v in L])
    print("tried", sum(r[0] for r in Rr), "valid", len(L))
    np.set_printoptions(precision=2, suppress=True, linewidth=170)
    for nf in (2, 3, 4):
        M = [v for v in L if v[5] == nf]
        print(nf, "fingers:", len(M), "valid; max steady pull N, percentiles 50/90/100:", np.percentile([v[0] for v in M], [50, 90, 100]) if M else "-")
        for lo_, hi_ in ((-60, 20), (20, 50), (50, 80), (80, 130)):
            Q = [v for v in M if lo_ <= np.degrees(np.arctan2(-v[2][5], v[2][3])) < hi_]
            if Q:
                v = Q[0]; print(f"  tilt {lo_}..{hi_}: n={len(Q)} best pull {v[0]:.1f} N cost {v[1]:.2f} squeeze {v[3]} c {v[2][:3]} a {v[2][3:6]} thumb {v[2][6:10]}")
