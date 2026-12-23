"""Geometric grasp design for the bottle body: from the fingertip forward-kinematics sweep (bottle_probe.py fk_sweep),
find a thumb pose + finger pose + cylinder axis (in the wrist frame) such that the thumb, index, middle and ring pad
centres lie on a 6.5 cm cylinder with their pad normals pointing at its axis and the palm clear of it."""
import itertools
import json
import os
import sys

import numpy as np

R_CYL = 0.0325
UPRIGHT = float(os.environ.get("UPRIGHT", 0))   # max |axis . finger direction| for the v2 upright grip (0 = off)
FK = sys.argv[1] if len(sys.argv) > 1 else "runs/bottle/fk_L.json"
if not os.path.exists(FK):
    sys.exit(f"{FK} not found: run  python bottle_probe.py fk_sweep  in this folder first")
d = json.load(open(FK))


SIGN = -1.0 if "fk_L" in (sys.argv[1] if len(sys.argv) > 1 else "fk_L") else 1.0   # left-hand pads: palmar side is pad -y


def centre(p, side):
    P, ny, nz = np.array(p[:3]), np.array(p[3:6]), np.array(p[6:9])
    off = (0.010, -0.020) if side == "thumb" else (0.008, -0.017)
    return P + SIGN * ny * off[0] + nz * off[1], SIGN * ny


thumbs, fingers = {}, {}
for r in d:
    q = r["q"]
    thumbs[tuple(q[:4])] = centre(r["pads"][0], "thumb")
    fingers[tuple(q[4:8])] = [centre(r["pads"][i], "f") for i in (1, 2, 3)]
palm = np.array(d[0]["pads"][5][:3])
# directions on a hemisphere
n = 400
k = np.arange(n) + 0.5
phi = np.arccos(1 - k / n)
th = np.pi * (1 + 5 ** 0.5) * k
D = np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
Bs = np.array([np.linalg.svd(np.eye(3) - np.outer(dd, dd))[0][:, :2] for dd in D])     # (n, 3, 2)
best = []
for tq, (tp, tn) in thumbs.items():
    for fq, fl in fingers.items():
        P = np.array([tp] + [f[0] for f in fl])                 # 4 x 3
        N = np.array([tn] + [f[1] for f in fl])
        p2 = np.einsum("kj,njm->nkm", P, Bs)                    # (n, 4, 2)
        c = p2.mean(1)
        for _ in range(10):
            v = p2 - c[:, None]
            r = np.linalg.norm(v, axis=2) + 1e-9
            J = -v / r[..., None]
            res = r - R_CYL
            JTJ = np.einsum("nki,nkj->nij", J, J) + 1e-9 * np.eye(2)
            JTr = np.einsum("nki,nk->ni", J, res)
            c = c - np.linalg.solve(JTJ, JTr[..., None])[..., 0]
        v = p2 - c[:, None]
        r = np.linalg.norm(v, axis=2)
        rms = np.sqrt(((r - R_CYL) ** 2).mean(1))
        n2 = np.einsum("kj,njm->nkm", N, Bs)
        cosn = ((n2 * (-v)).sum(2) / (np.linalg.norm(n2, axis=2) * r + 1e-9)).min(1)
        pal = np.linalg.norm(np.einsum("j,njm->nm", palm, Bs) - c, axis=1) - R_CYL
        ang = np.arctan2(v[..., 1], v[..., 0])
        fmean = np.angle(np.exp(1j * ang[:, 1:]).mean(1))
        opp = np.abs(np.angle(np.exp(1j * (ang[:, 0] - fmean))))
        ax = np.abs((P[0] - P[1:].mean(0)) @ D.T)              # thumb vs fingers along the axis [m]
        ok = (rms < 0.006) & (cosn > 0.5) & (pal > 0.012) & (opp > np.radians(130)) & (ax < 0.03)
        if UPRIGHT:      # v2 upright wrap: bottle axis across the fingers (not along them), so the fingers wrap round it
            ok &= np.abs(D[:, 2]) < UPRIGHT
        for i in np.flatnonzero(ok):
            score = rms[i] + 0.01 * (1 - cosn[i]) + 0.01 * (np.pi - opp[i]) + 0.1 * ax[i]
            best.append((float(score), float(rms[i]), float(cosn[i]), float(np.degrees(opp[i])), float(pal[i]), tq, fq,
                         D[i].tolist(), (Bs[i] @ c[i]).tolist(), float(ax[i])))
best.sort(key=lambda x: x[0])
print(len(best))
for b in best[:12]:
    print(f"score {b[0]:.4f} rms {b[1]*1000:.1f} mm cos {b[2]:.2f} opp {b[3]:.0f} palm gap {b[4]*100:.1f} cm thumb {b[5]} fingers {b[6]} axis {np.round(b[7], 2)} c {np.round(np.array(b[8]) * 100, 1)} ax {b[9]*100:.1f} cm")
json.dump(best[:50], open("runs/bottle/grasp_design" + ("_upright" if UPRIGHT else "") + ".json", "w"))
