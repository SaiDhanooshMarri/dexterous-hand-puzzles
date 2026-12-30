"""Live sensor panels (384 x 540) and wall-screen pictures (768 x 432) for the showroom."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from room import font
from sensors import SPEC, force_from_torque, gel_image

W, H, LV = 384, 540, 216                                                   # panel size, height of the live view
BG, CARD, INK, DIM, GRID = (18, 25, 33), (26, 36, 47), (236, 240, 242), (150, 164, 176), (46, 59, 72)
C1, C2, HOT = (95, 190, 202), (238, 172, 92), (232, 96, 78)
NAMES = ("thumb", "index", "middle", "ring")
TITLE = ("1  Fingertip force", "2  Tactile grid", "3  Gel camera (approximation)", "4  Wrist and head camera", "5  Joint angle and torque")
SAYS = (("Sees: how hard each finger presses", "Misses: place, shape, direction"),
        ("Sees: pressure map, place, rolling", "Misses: sideways drag"),
        ("Sees: dent and sideways drag of the skin", "Misses: anything before touch"),
        ("Sees: object before touch, visible sliding", "Misses: forces, hidden sides"),
        ("Sees: force without any skin sensor", "Misses: light touch, contact place"))
UNIT = ("force in N", "thumb: centre of pressure in mm", "thumb: marker shift in pixels", "sideways image motion, pixels per 0.1 s", "thumb force from torque, N")
F = {k: font(*k) for k in ((13, False), (14, False), (15, False), (17, True), (12, False), (19, True))}


def ramp(x):
    """dark to light, one hue path (reads without colour vision too)"""
    s = np.array([[22, 32, 44], [24, 74, 98], [36, 130, 146], [120, 190, 170], [246, 236, 176]], float)
    t = np.clip(x, 0, 1) * 4
    i = np.minimum(t.astype(int), 3)
    return (s[i] + (s[i + 1] - s[i]) * (t - i)[..., None]).astype(np.uint8)


class Show:
    """The recorded showroom episode and everything the panels need from it."""

    def __init__(self, path, kin):
        z = np.load(path)
        self.z = {k: z[k] for k in z.files}
        self.n, self.kin = len(z["q"]), kin
        self.t = (np.arange(self.n) + 1) * .02
        end = np.cumsum(self.z["index"][:, 2])
        self.c = {(j, p): self.z["contacts"][e - k:e] for (j, p, k), e in zip(self.z["index"], end)}
        w = np.array([kin.fk(q, "right_wrist")[0][2] for q in self.z["q"]])
        rel = self.z["obj"][:, 2] - w
        self.speed = np.abs(np.gradient(rel, .02))
        self.sliding = self.speed > .004
        # a light 3-reading mean for the traces, the live numbers stay raw
        sm = lambda a: np.convolve(np.pad(a, 1, mode="edge"), np.ones(3) / 3, "valid")
        f, g, m = self.z["s_fingertip_force"], self.z["s_tactile_grid"], self.z["s_gel_camera"]
        s = np.maximum(g[:, 0] - .02, 0).sum(2)
        rows = 24.7 / 8 * (np.arange(8) + .5)                               # thumb pad: 24.7 mm long
        cop = np.where(s.sum(1) > .15, (s * rows).sum(1) / np.maximum(s.sum(1), 1e-6), np.nan)
        self.est = np.array([[np.linalg.norm(force_from_torque(kin, "right", q, tau, x)) for x in NAMES]
                             for q, tau in zip(self.z["s_joint_position"].astype(float), self.z["s_joint_torque"].astype(float))])
        drag = m[:, 0, :, :, 1].mean((1, 2))
        self.trace = [[sm(f[:, 0]), sm(f[:, 1:4].sum(1))], [cop], [sm(drag)], [np.zeros(self.n)], [sm(self.est[:, 0])]]
        self.gmax = float(np.percentile(g[:, :4], 99.95))

    def frames(self, cams):
        """camera pictures: dict j -> (wrist rgb, wrist depth, head rgb, head depth)"""
        self.cam = cams


def live(k, S, j):
    im = Image.new("RGB", (W, LV), CARD); d = ImageDraw.Draw(im)
    x0 = lambda i: 14 + i * 92
    if k in (0, 4):
        v = S.z["s_fingertip_force"][j, :4] if k == 0 else S.est[j]
        for i in range(4):
            x, h = x0(i) + 14, 140
            d.rectangle([x, 28, x + 52, 28 + h], fill=GRID)
            b = float(np.clip(v[i] / 5, 0, 1)) * h
            d.rectangle([x, 28 + h - b, x + 52, 28 + h], fill=C1 if k == 0 else C2)
            d.text((x + 26, 14), f"{v[i]:.1f} N", font=F[15, False], fill=INK, anchor="mm")
            d.text((x + 26, 184), NAMES[i], font=F[14, False], fill=DIM, anchor="mm")
        if k == 4:
            d.text((W / 2, 204), "estimated from motor torque", font=F[13, False], fill=DIM, anchor="mm")
        else:
            d.text((W / 2, 204), "scale 0 to 5 N", font=F[13, False], fill=DIM, anchor="mm")
    elif k in (1, 2):
        for i in range(4):
            if k == 1:
                a = Image.fromarray(ramp(np.maximum(S.z["s_tactile_grid"][j, i], 0) / S.gmax)).resize((84, 136), Image.NEAREST)
            else:
                m = S.z["s_gel_camera"][j, i, :, :, :2].astype(float)
                a = Image.fromarray(gel_image(S.c[j, i], "thumb" if i == 0 else "finger", m, np.random.default_rng(j * 4 + i))).resize((84, 136), Image.BICUBIC)
            im.paste(a, (x0(i) - 2, 26))
            d.text((x0(i) + 40, 13), NAMES[i], font=F[14, False], fill=DIM, anchor="mm")
        if k == 1:
            im.paste(Image.fromarray(ramp(np.tile(np.linspace(0, 1, 160), (8, 1)))), (112, 178))
            d.text((106, 182), "0", font=F[13, False], fill=DIM, anchor="rm"); d.text((278, 182), f"{S.gmax:.2f} N", font=F[13, False], fill=DIM, anchor="lm")
            d.text((W / 2, 203), "force per taxel, 8 x 8 per finger", font=F[13, False], fill=DIM, anchor="mm")
        else:
            d.text((W / 2, 182), "camera behind the soft pad; dots are printed markers", font=F[13, False], fill=DIM, anchor="mm")
            d.text((W / 2, 201), "approximation drawn from contact points", font=F[13, False], fill=DIM, anchor="mm")
    else:
        wr, wd, hr, hd = S.cam[j]
        for x, r, z, far, n in ((6, wr, wd, (.05, .30), "wrist"), (195, hr, hd, (.6, 1.3), "head")):
            im.paste(Image.fromarray(r).resize((183, 137), Image.LANCZOS), (x, 24))
            g = Image.fromarray(ramp(1 - np.clip((z - far[0]) / (far[1] - far[0]), 0, 1))).resize((68, 51), Image.BILINEAR)
            im.paste(g, (x, 162)); d.text((x + 74, 187), "depth", font=F[13, False], fill=DIM, anchor="lm")
            d.text((x + 2, 12), n, font=F[14, False], fill=DIM, anchor="lm")
    return im


def panel(k, S, j):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    d.text((14, 22), TITLE[k], font=F[19, True], fill=INK, anchor="lm")
    im.paste(live(k, S, j), (0, 44))
    y0, y1, a, b = 300, 440, 40, W - 12
    d.text((14, 276), UNIT[k], font=F[14, False], fill=INK, anchor="lm")
    if k == 0:
        d.text((b, 276), "fingers together", font=F[13, False], fill=C2, anchor="rm"); d.text((b - 122, 276), "thumb", font=F[13, False], fill=C1, anchor="rm")
    T = S.trace[k]
    lo, hi = min(np.nanmin(x) for x in T), max(np.nanmax(x) for x in T)
    lo, hi = (min(lo, 0), hi * 1.08) if k != 1 else (lo - .5, hi + .5)
    X = lambda i: a + (b - a) * i / (S.n - 1)
    Y = lambda v: y1 - (y1 - y0) * (v - lo) / max(hi - lo, 1e-6)
    on = np.flatnonzero(S.sliding & (np.arange(S.n) <= j))
    for r in np.split(on, np.flatnonzero(np.diff(on) > 3) + 1) if len(on) else []:      # when the block really slides
        d.rectangle([X(r[0]), y0, X(r[-1]) + 1, y1], fill=(74, 46, 46))
    for g in np.linspace(lo, hi, 4):
        d.line([a, Y(g), b, Y(g)], fill=GRID); d.text((a - 5, Y(g)), f"{g:.1f}" if hi - lo < 8 else f"{g:.0f}", font=F[12, False], fill=DIM, anchor="rm")
    for x, c in zip(T, (C1, C2)):
        p = [(X(i), Y(v)) for i, v in enumerate(x[:j + 1]) if np.isfinite(v)]
        if len(p) > 1:
            d.line(p, fill=c, width=2)
    d.line([X(j), y0, X(j), y1], fill=INK)
    d.rectangle([a, 449, a + 12, 459], fill=(120, 66, 62)); d.text((a + 18, 454), "block really slides", font=F[13, False], fill=DIM, anchor="lm")
    d.text((b, 454), f"{S.t[j]:.1f} s", font=F[13, False], fill=DIM, anchor="rm")
    d.text((14, 487), SAYS[k][0], font=F[15, False], fill=INK, anchor="lm")
    d.text((14, 512), SAYS[k][1], font=F[15, False], fill=DIM, anchor="lm")
    return im
