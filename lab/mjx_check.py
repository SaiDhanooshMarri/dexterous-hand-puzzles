"""Could the MuJoCo / MJX station of ../compare share this lab's geometry file? Compares the two robot models:
same arm joint angles in both, how far apart are the hands?   python mjx_check.py"""
import json
import sys

import mujoco
import numpy as np

from kin import ARMVLA, CFG, HERE, RobotKin, rotvec

sys.path.insert(0, str(ARMVLA / "compare"))
import station as S                                                        # noqa: E402

m, d = S.make()
k, r = RobotKin(), np.random.default_rng(0)
ids, A, B, RA, RB = np.arange(27, 34), [], [], [], []
lim = np.array([m.joint(n).range for n in S.ARM])
print("joint limits compare/", np.round(lim, 2).tolist(), "\njoint limits lab     ", np.round(np.c_[k.lo, k.hi][ids], 2).tolist())
lo, hi = np.maximum(lim[:, 0], k.lo[ids]), np.minimum(lim[:, 1], k.hi[ids])
for _ in range(60):
    q = np.zeros(54); q[ids] = r.uniform(lo, hi)
    for n, x in zip(S.ARM, q[ids]):
        d.joint(n).qpos[0] = x
    mujoco.mj_forward(m, d)
    b = d.body("r_wrist")
    A.append(b.xpos.copy()); RA.append(b.xmat.reshape(3, 3).copy())
    p, R = k.fk(q, "right_wrist"); B.append(p); RB.append(R)
A, B = np.array(A), np.array(B)
# best rigid alignment of the base and of the hand frame: p_lab = Q (p_cmp + R_cmp h) + t
from scipy.optimize import least_squares                                   # noqa: E402
from kin import rot                                                        # noqa: E402

E = lambda v: rot(v, np.linalg.norm(v)) if np.linalg.norm(v) > 1e-9 else np.eye(3)
f = lambda z: np.concatenate([E(z[:3]) @ (a + Ra @ z[6:9]) + z[3:6] - b for a, Ra, b in zip(A, RA, B)])
s = min((least_squares(f, np.r_[0, 0, a, np.zeros(6)]) for a in (0, 1.57, 3.1)), key=lambda s: s.cost)
e = np.linalg.norm(s.fun.reshape(-1, 3), axis=1) * 1000
rel = [RB[i].T @ E(s.x[:3]) @ RA[i] for i in range(60)]
spread = max(np.degrees(np.linalg.norm(rotvec(rel[0].T @ x))) for x in rel)
out = dict(position_error_mm=dict(median=float(np.median(e)), max=float(e.max())), hand_orientation_spread_deg=float(spread),
           base_offset_m=np.round(s.x[3:6], 4).tolist(), base_turn_rad=np.round(s.x[:3], 4).tolist(), hand_frame_offset_m=np.round(s.x[6:9], 4).tolist(),
           hand_mount_turn_deg=float(np.degrees(np.linalg.norm(rotvec(rel[0])))),
           bench_height_above_base_m=dict(lab=CFG["bench"]["top_z"] - CFG["base_z"], compare=S.TABLE_Z))
(HERE / "results" / "mjx_check.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
