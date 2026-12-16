# Concepts used: inverse perspective mapping onto a known plane (pinhole camera model), threshold segmentation and
# connected components, normalised cross-correlation template matching (character reading), RANSAC fit of a 2-D
# similarity transform (Fischler and Bolles 1981; closed-form similarity after Umeyama 1991) to check labels
# against the keyboard layout.
"""Find the laptop's keys in the head-camera image.

1. Render the head camera (MuJoCo mirror of the SuperDex scene, render_laptop.py) at 1280 x 960.
2. Inverse perspective mapping: resample the image onto the key-cap plane (its height above the desk is assumed
   known: desk height + a standard laptop deck) at 3 px/mm, a top-down view.
3. Key caps are dark on the silver deck: threshold, open, connected components; keep cap-sized, rectangular blobs.
   The blob centroid is the key centre.
4. Read the white letter on each cap: rotate the patch by the keyboard's measured tilt, crop the glyph, normalise
   it and compare it with templates drawn in a DIFFERENT font (DejaVu Sans Mono, the caps use DejaVu Sans Bold) by
   normalised cross-correlation. Wide keys: space by size, enter / backspace by their word legend.
5. Layout check: RANSAC-fit a similarity transform from the standard QWERTY layout to the read keys; a blob whose
   read letter disagrees with the layout position it sits on is relabelled; keys not found are predicted.

Output: world xy of every key (what the hands aim at), plus a report against the ground truth.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

IMG_W, IMG_H = 1280, 960
PX_MM = 3.0
X_RANGE, Y_RANGE = (0.24, 0.62), (-0.22, 0.22)
TEMPLATE_FONT = "DejaVuSansMono-Bold.ttf"


def render_head(env):
    """Head-camera image of the live scene (hands included)."""
    import laptop_typing_env as lt
    import render_laptop as rl
    old = env.on_step
    rec = lt.Recorder(env, every=10 ** 9)
    env.on_step = old
    fr = rec.snap()
    ep = {k: np.asarray(fr[k])[None] for k in ("Lpos", "Lquat", "Lforce", "Rpos", "Rquat", "Rforce", "travel")}
    meta = rec.meta()
    meta["texts"] = [""]
    scene = rl.Scene(meta, env.lap_xy, env.lap_yaw, with_hands=True)
    scene.set(ep, meta, 0)
    scene.renderer(IMG_W, IMG_H)
    scene.set_screen("", 0.0)
    cam = scene.mj.MjvCamera()
    cam.type = scene.mj.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = scene.model.camera("head").id
    img = scene.render(cam, IMG_W, IMG_H)
    for r in scene.renderers.values():
        r.close()
    return img


def head_intrinsics():
    import render_laptop as rl
    hc = rl.HEAD_CAM
    r, u, f = rl.cam_xyaxes(hc["pos"], hc["look"])
    F = (IMG_H / 2) / np.tan(np.radians(hc["fovy"]) / 2)
    return hc["pos"], r, u, f, F


def project(P, cam=None):
    pos, r, u, f, F = cam or head_intrinsics()
    d = np.asarray(P, float) - pos
    zc = d @ f
    return np.stack([IMG_W / 2 + F * (d @ r) / zc, IMG_H / 2 - F * (d @ u) / zc], -1)


def ipm(img, z_plane):
    """Top-down view of the plane z = z_plane: row 0 = far edge (x max), column 0 = left (y max)."""
    import cv2
    nr = int(round((X_RANGE[1] - X_RANGE[0]) * 1000 * PX_MM))
    nc = int(round((Y_RANGE[1] - Y_RANGE[0]) * 1000 * PX_MM))
    xs = X_RANGE[1] - (np.arange(nr) + 0.5) / (1000 * PX_MM)
    ys = Y_RANGE[1] - (np.arange(nc) + 0.5) / (1000 * PX_MM)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    P = np.stack([X, Y, np.full_like(X, z_plane)], -1)
    uv = project(P.reshape(-1, 3)).reshape(nr, nc, 2).astype(np.float32)
    top = cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return top


def rc_to_xy(r, c):
    return np.array([X_RANGE[1] - (r + 0.5) / (1000 * PX_MM), Y_RANGE[1] - (c + 0.5) / (1000 * PX_MM)])


def xy_to_rc(xy):
    xy = np.asarray(xy, float)
    return np.stack([(X_RANGE[1] - xy[..., 0]) * 1000 * PX_MM - 0.5, (Y_RANGE[1] - xy[..., 1]) * 1000 * PX_MM - 0.5], -1)


# ---------------------------------------------------------------- glyph templates
_TPL = None


def glyph_vec(mask, n=24):
    """Crop a binary glyph to its bounding box, pad to a square (keeps the aspect), resize to n x n, zero-mean unit
    vector; also the aspect ratio (h / w)."""
    import cv2
    ys, xs = np.nonzero(mask)
    if len(ys) < 4:
        return None, 0.0
    g = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = g.shape
    s = max(h, w)
    pad = np.zeros((s, s), np.float32)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = g
    v = cv2.resize(pad, (n, n), interpolation=cv2.INTER_AREA).ravel()
    v = v - v.mean()
    nv = np.linalg.norm(v)
    return (v / nv if nv > 0 else None), h / max(1, w)


def templates():
    global _TPL
    if _TPL is not None:
        return _TPL
    from PIL import Image, ImageDraw
    import render_laptop as rl
    f = rl.mpl_font(TEMPLATE_FONT, 64)
    out = {}
    for lab in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789") + ["enter", "back"]:
        im = Image.new("L", (64 * max(1, len(lab)) + 40, 110), 0)
        ImageDraw.Draw(im).text((20, 15), lab, fill=255, font=f)
        v, asp = glyph_vec(np.asarray(im) > 128)
        out[lab] = (v, asp)
    _TPL = out
    return out


def read_glyph(mask, words=False):
    """Best label for a binary glyph and its score; letters / digits or the two word legends."""
    v, asp = glyph_vec(mask)
    if v is None:
        return None, 0.0
    best, bs = None, -9.0
    for lab, (tv, tasp) in templates().items():
        if (len(lab) > 1) != words:
            continue
        s = float(v @ tv) - 0.6 * abs(np.log(max(asp, 1e-3) / max(tasp, 1e-3)))
        if s > bs:
            best, bs = lab, s
    return best, bs


# ---------------------------------------------------------------- similarity fit
def fit_sim(A, B):
    """Least-squares 2-D similarity B ~ s R A + t (no reflection)."""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    C = b.T @ a / len(A)
    U, S, Vt = np.linalg.svd(C)
    D = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / max(1e-12, (a ** 2).sum() / len(A))
    return s, R, mb - s * R @ ma


def ransac_sim(A, B, thr=0.003, iters=400, rng=None):
    rng = rng or np.random.default_rng(0)
    n = len(A)
    best = np.zeros(n, bool)
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        if np.linalg.norm(A[i] - A[j]) < 0.02:
            continue
        s, R, t = fit_sim(A[[i, j]], B[[i, j]])
        if not 0.8 < s < 1.25:
            continue
        inl = np.linalg.norm((s * (R @ A.T)).T + t - B, axis=1) < thr
        if inl.sum() > best.sum():
            best = inl
    s, R, t = fit_sim(A[best], B[best])
    return s, R, t, best


# ---------------------------------------------------------------- main entry
def detect_keys(env, save=None, img=None):
    import cv2
    import laptop_typing_env as lt
    if img is None:
        img = render_head(env)
    z = lt.cap_top_z()
    top = ipm(img, z)
    if save is not None:
        Path(save).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(save) / "topdown.png"), cv2.cvtColor(top, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(Path(save) / "head_camera.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    gray = cv2.cvtColor(top, cv2.COLOR_RGB2GRAY)
    # dark caps on the silver deck (and on the wooden desk outside the laptop: the area filter removes that)
    dark = (gray < 75).astype(np.uint8)
    bright = (gray > 150).astype(np.uint8)
    # legends are bright holes inside the caps: fill them back in
    # the white legends are holes inside each dark cap: fill every outer contour
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cap = np.zeros_like(dark)
    cv2.drawContours(cap, cnts, -1, 1, thickness=cv2.FILLED)
    cap = cv2.morphologyEx(cap, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    del bright
    n, lab, stats, cents = cv2.connectedComponentsWithStats(cap, 8)
    unit = (lt.CAP * 1000 * PX_MM) ** 2
    blobs = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if not 0.5 * unit < area < 7.0 * unit:
            continue
        x0, y0, bw, bh = stats[i, :4]
        if x0 <= 1 or y0 <= 1 or x0 + bw >= cap.shape[1] - 1 or y0 + bh >= cap.shape[0] - 1:
            continue                                     # touches the edge of the camera footprint
        ys, xs = np.nonzero(lab == i)
        rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        (cx, cy), (rw, rh), ang = rect
        if area / max(1.0, rw * rh) < 0.80:
            continue
        if rw < rh:
            rw, rh, ang = rh, rw, ang + 90.0
        ang = (ang + 45.0) % 90.0 - 45.0
        blobs.append(dict(id=i, rc=np.array([cy, cx]), w_mm=rw / PX_MM, h_mm=rh / PX_MM, ang=ang, area=area))
    if not blobs:
        raise RuntimeError("no key caps found")
    units = [b for b in blobs if b["w_mm"] < 1.3 * lt.CAP * 1000]
    yaw_img = float(np.median([b["ang"] for b in units])) if units else 0.0
    # read the legend on every cap: patch rotated upright, bright pixels inside the cap
    for b in blobs:
        best = (None, -9.0)
        for sgn in (1.0, -1.0):
            M = cv2.getRotationMatrix2D((float(b["rc"][1]), float(b["rc"][0])), sgn * yaw_img, 1.0)
            rot = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]), flags=cv2.INTER_LINEAR)
            hw = int(b["w_mm"] * PX_MM / 2 - 2.0 * PX_MM)
            hh = int(b["h_mm"] * PX_MM / 2 - 2.0 * PX_MM)
            r0, c0 = int(round(b["rc"][0])), int(round(b["rc"][1]))
            patch = rot[max(0, r0 - hh):r0 + hh, max(0, c0 - hw):c0 + hw]
            if patch.size == 0:
                continue
            m = patch > 140
            wide = b["w_mm"] > 1.3 * lt.CAP * 1000
            if wide and b["w_mm"] > 3.0 * lt.CAP * 1000:
                res = ("space", 1.0)
            elif m.sum() < 3:
                res = (None, -9.0)
            else:
                ys, xs = np.nonzero(m)
                hgt = (ys.max() - ys.min() + 1) / PX_MM
                res = read_glyph(m, words=wide)
                b["glyph_h"] = hgt
            if res[1] > best[1]:
                best = res
        b["ocr"], b["score"] = best
    # punctuation: a small glyph (far shorter than the typical letter) is a comma or a period
    hs = [b.get("glyph_h", 0) for b in blobs if b.get("glyph_h")]
    h_med = float(np.median(hs)) if hs else 5.0
    for b in blobs:
        if b.get("glyph_h") and b["glyph_h"] < 0.5 * h_med and b["w_mm"] < 1.3 * lt.CAP * 1000:
            b["ocr"] = "," if b["glyph_h"] > 0.25 * h_med else "."
    lab_to_name = {k["label"] if k["label"] else "space": k["name"] for k in lt.KEYS}
    for b in blobs:
        b["xy"] = rc_to_xy(*b["rc"])
        b["name"] = lab_to_name.get(b["ocr"]) if b["ocr"] else None
    # layout check: RANSAC similarity from layout (u, v) to the read blobs
    named = [b for b in blobs if b["name"]]
    A = np.array([[lt.KEYS[lt.KEY_BY_NAME[b["name"]]]["u"], lt.KEYS[lt.KEY_BY_NAME[b["name"]]]["v"]] for b in named])
    B = np.array([b["xy"] for b in named])
    s, R, t, inl = ransac_sim(A, B)
    UV = np.array([[k["u"], k["v"]] for k in lt.KEYS])
    pred = (s * (R @ UV.T)).T + t
    xy = pred.copy()
    taken = {}
    corrected = 0
    for b in blobs:
        d = np.linalg.norm(pred - b["xy"], axis=1)
        j = int(np.argmin(d))
        if d[j] > 0.007:
            b["final"] = None
            continue
        b["final"] = lt.KEYS[j]["name"]
        corrected += b["final"] != b["name"]
        if j not in taken or d[j] < taken[j][0]:
            taken[j] = (d[j], b)
    for j, (_, b) in taken.items():
        xy[j] = b["xy"]
    # report against the ground truth
    gt = np.array([env.key_centre(i)[:2] for i in range(len(lt.KEYS))])
    err = np.linalg.norm(xy - gt, axis=1) * 1000
    ocr_ok = lab_ok = 0
    for i in range(len(lt.KEYS)):
        d = [np.linalg.norm(b["xy"] - gt[i]) for b in blobs]
        k = int(np.argmin(d))
        if d[k] < 0.008:
            ocr_ok += blobs[k]["name"] == lt.KEYS[i]["name"]
            lab_ok += blobs[k].get("final") == lt.KEYS[i]["name"]
    yaw_fit = float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))) + 90.0
    report = dict(n_keys=len(lt.KEYS), n_blobs=len(blobs), found=len(taken), ocr_acc=ocr_ok / len(lt.KEYS),
                  label_acc=lab_ok / len(lt.KEYS), relabelled=int(corrected), err_mean_mm=float(err.mean()),
                  err_max_mm=float(err.max()), err_found_mean_mm=float(np.mean([err[j] for j in taken])) if taken else float("nan"),
                  ransac_inliers=int(inl.sum()), scale=float(s), yaw_fit_deg=yaw_fit, yaw_true_deg=float(np.degrees(env.lap_yaw)))
    if save is not None:
        save = Path(save)
        save.mkdir(parents=True, exist_ok=True)
        _save_overlay(img, blobs, xy, save, z)
        cv2.imwrite(str(save / "topdown.png"), cv2.cvtColor(top, cv2.COLOR_RGB2BGR))
        (save / "detection.json").write_text(json.dumps(dict(report=report, xy=xy.tolist(), gt=gt.tolist(),
                                                             blobs=[dict(xy=b["xy"].tolist(), ocr=b["ocr"], final=b.get("final"),
                                                                         score=b["score"]) for b in blobs]), indent=1))
    return dict(xy=xy, report=report, blobs=blobs)


def _save_overlay(img, blobs, xy, folder, z):
    from PIL import Image, ImageDraw
    import laptop_typing_env as lt
    import render_laptop as rl
    im = Image.fromarray(img).convert("RGB")
    Image.fromarray(img).save(folder / "head_camera.png")
    d = ImageDraw.Draw(im)
    f = rl.ui_font(15, True)
    for b in blobs:
        c = project(np.r_[b["xy"], z])
        col = (40, 215, 75) if b.get("final") and b.get("final") == b.get("name") else (255, 170, 0) if b.get("final") else (240, 40, 25)
        hw = b["w_mm"] / 2 * 0.0026 * 1000
        d.rectangle([c[0] - hw, c[1] - 14, c[0] + hw, c[1] + 14], outline=col, width=2)
        lab = b.get("final") or "?"
        lab = {"comma": ",", "period": ".", "backspace": "bksp"}.get(lab, lab)
        d.text((c[0] - 6, c[1] - 34), lab, fill=col, font=f)
    im.save(folder / "detection.png")
