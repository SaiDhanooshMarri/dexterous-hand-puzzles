# Concepts used: phase correlation for image shift (Kuglin and Hines 1975), through OpenCV.
"""Slip study, part 2: what the wrist camera sees.   python slip_cam.py
Draws the wrist camera at its real rate for every recorded episode and stores the image motion of the block between
the fingers in cache/slip_cam/. Finished episodes are skipped."""
import cv2
import numpy as np

from kin import HERE
from sensors import SPEC

ROI = (16, 48, 120, 90)                                                   # x, y, width, height: here the block fills the picture in every episode
OUT = HERE / "cache" / "slip_cam"


def shift(a, b):
    """Image motion (dx, dy) in pixels from a to b inside the window."""
    x, y, w, h = ROI
    g = [cv2.cvtColor(i, cv2.COLOR_RGB2GRAY)[y:y + h, x:x + w].astype(np.float32) for i in (a, b)]
    (dx, dy), _ = cv2.phaseCorrelate(g[0], g[1], cv2.createHanningWindow((w, h), cv2.CV_32F))
    return dx, dy


def flow(frames, gap=1):
    """Size of the image motion over `gap` frames, per frame (the first ones are 0)."""
    return np.array([0.0] * gap + [float(np.hypot(*shift(frames[i - gap], frames[i]))) for i in range(gap, len(frames))])


def main():
    from film import cool
    from view import LabView
    OUT.mkdir(parents=True, exist_ok=True)
    s = SPEC["wrist_camera"]
    v = LabView(1, "block", (640, 480))
    for n, f in enumerate(sorted((HERE / "cache" / "slip").glob("[0-9]*.npz"))):
        if f.name.endswith(".tmp.npz") or (OUT / f.name).exists():
            continue
        if n % 20 == 0:
            cool()
        d = np.load(f)
        q, obj, r = d["q"], d["obj"], np.random.default_rng([int(f.stem), 5])
        k = np.arange(int(d["k_hold"]) - 20 + r.integers(0, 7), 4 * len(q) + 1, 200 / s["rate_hz"])      # exposure times, physics steps
        prev, T, M = None, [], []
        for x in k:
            u = np.clip(x / 4 - 1, 0, len(q) - 1)                           # poses are stored every 20 ms: interpolate
            i = min(int(u), len(q) - 2); w = u - i
            o = obj[i] * (1 - w) + obj[i + 1] * w
            o[3:] /= np.linalg.norm(o[3:])
            v.pose(0, q[i] * (1 - w) + q[i + 1] * w, {"block": o})
            img = v.shot(cam="wrist0", size=tuple(s["pixels"]), post=False)
            img = np.clip(img + r.normal(0, s["noise"], img.shape), 0, 255).astype(np.uint8)
            if prev is not None:
                T.append(x + s["delay_s"] * 200); M.append(shift(prev, img))
            prev = img
        np.savez(OUT / f.name, t=np.array(T), m=np.array(M, np.float32))
    print("ALL_DONE")


if __name__ == "__main__":
    main()
