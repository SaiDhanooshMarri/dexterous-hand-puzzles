# Concepts used: baked lighting (soft contact shadows and light falloff painted into the wall and floor textures),
# procedural textures from value noise (Perlin 1985 style). Reuses our own generators from ../bench and ../puzzles.
"""The furnished lab room around the stations, as MuJoCo XML. Only for pictures: no geom here takes part in physics,
except that the bench tops are drawn exactly where the simulated ones are (config/station.json).

Everything is boxes, cylinders and generated textures; no downloaded assets."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from kin import CFG, HERE
import bench_scene as bs                                                    # noqa: E402  (path set in kin)
import scene_style as ss                                                    # noqa: E402

TEX = HERE / "cache" / "tex"
SP, B = CFG["row"]["spacing"], CFG["bench"]
XB, XF, ZC = -1.55, 6.0, 3.05                                               # back wall, front wall, ceiling
BZ = B["top_z"]


def extent(n):
    """Room limits along the row."""
    h = n * SP / 2
    return -h - 1.35, h + 1.35


def offset(i, n):
    return np.array([0.0, (i - (n - 1) / 2) * SP, 0.0])


def font(px, bold=False):
    import matplotlib                                                       # ships DejaVu Sans (free licence)
    f = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(matplotlib.get_data_path()) + "/fonts/ttf/" + f, px)


# ---------------------------------------------------------------------- textures
def _blur(a, px):
    return np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(px)), float) / 255


def _save(name, rgb):
    TEX.mkdir(parents=True, exist_ok=True)
    im = rgb if isinstance(rgb, Image.Image) else Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    im.save(TEX / f"{name}.png")


def _tile(rgb, w, h):
    k = (h // rgb.shape[0] + 1, w // rgb.shape[1] + 1, 1)
    return np.tile(rgb, k)[:h, :w]


def floor_texture(n):
    """Whole floor in one picture: epoxy, station markings, soft shadows under the furniture, daylight from the window side."""
    y0, y1 = extent(n)
    W, H, ppm = 4096, 2048, None
    X = lambda x: (np.asarray(x) - XB) / (XF - XB) * W                      # image x = world x, image row 0 = y1
    Y = lambda y: (y1 - np.asarray(y)) / (y1 - y0) * H
    m = W / (XF - XB)
    v = ss._noise(H, W, 420, 31) * .6 + ss._noise(H, W, 60, 32) * .4
    img = np.array([171, 176, 178.]) * (.95 + .08 * v)[..., None]
    r = np.random.default_rng(3)
    for col, d in (((120, 126, 130), .0025), ((214, 216, 214), .003)):
        fl = _blur((r.random((H, W)) < d).astype(float), .8) * 2.2
        img = img * (1 - np.minimum(fl, .75))[..., None] + np.array(col, float) * np.minimum(fl, .75)[..., None]
    occ, mark = np.zeros((H, W)), Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mark)
    for i in range(n):
        o = offset(i, n)[1]
        def rect(a, x0, x1, ya, yb, s):
            a[int(Y(yb)):int(Y(ya)), int(X(x0)):int(X(x1))] = s
        rect(occ, -.24, .92, o - .55, o + .55, .62)
        rect(occ, -.30, .06, o - .22, o + .22, 1.0)
        x0, x1, ya, yb = X(-.62), X(1.12), Y(o + .86), Y(o - .86)
        d.rounded_rectangle([x0, ya, x1, yb], radius=40, outline=255, width=int(.045 * m * .6))
    mk = np.asarray(mark.filter(ImageFilter.GaussianBlur(1)), float)[..., None] / 255
    img = img * (1 - mk * .85) + np.array([64, 122, 132.]) * mk * .85
    occ[:, :int(X(XB + .45))] = np.maximum(occ[:, :int(X(XB + .45))], .55)
    occ[:int(H * .02)] = .8; occ[-int(H * .012):] = .8
    img *= (1 - .55 * _blur(occ, 34) - .16 * _blur(occ, 110))[..., None]
    g = np.linspace(0, 1, H)[:, None]                                        # brighter towards the window (y0)
    img *= (.93 + .12 * g ** 2)[..., None]
    _save(f"floor_{n}", img)


def wall_texture(name, wpx, hpx, seed, low=(142, 160, 158), high=(229, 228, 222), split=.37, skirting=True, panels=6):
    """Painted plaster in two colours, lit from the ceiling panels above, darker in the corners."""
    p = _tile(ss._plaster(seed, (255, 255, 255), 512), wpx, hpx) / 255
    y, x = np.mgrid[0:hpx, 0:wpx] / np.array([hpx, wpx]).reshape(2, 1, 1)
    up = 1 - y
    img = np.where((up < split)[..., None], np.array(low, float), np.array(high, float)) * p
    img[np.abs(up - split) < .006] = (236, 236, 232)
    if skirting:
        img[up < .035] = (92, 98, 102)
    light = .86 + .13 * np.exp(-((up - .86) / .33) ** 2) * (.8 + .2 * np.cos(x * panels * 2 * np.pi) ** 2)
    e = np.minimum.reduce([x * 6, (1 - x) * 6, up * 3.2, (1 - up) * 5])
    light *= 1 - .22 * np.exp(-(e * 7))
    _save(name, img * light[..., None])


def window_texture():
    """A soft view outside: sky, a few cloud streaks, distant trees out of focus."""
    h, w = 768, 768
    y, x = np.mgrid[0:h, 0:w] / h
    sky = np.array([168, 204, 238.]) * (1 - y)[..., None] + np.array([240, 245, 248.]) * y[..., None]
    c = np.clip(ss._noise(h, w, 260, 5) - .45, 0, 1)[..., None] * 1.3
    img = sky * (1 - c) + 252 * c
    line = .74 + .09 * ss._noise(1, w, 90, 8, 3)[0] - .04
    tr = _blur((y > line[None]).astype(float), 7)[..., None]
    leaf = np.array([118, 150, 112.]) * (.8 + .4 * ss._noise(h, w, 40, 9))[..., None]
    _save("window", img * (1 - tr) + leaf * tr)


def screen_graphs(seed, w=768, h=432):
    """A neutral monitor picture: a few traces, bars and a dial. No text that pretends to be data."""
    r = np.random.default_rng(seed)
    im = Image.new("RGB", (w, h), (19, 27, 36)); d = ImageDraw.Draw(im)
    pal = [(88, 178, 190), (232, 170, 92), (146, 196, 126), (190, 200, 210)]
    for k in range(2):
        x0, y0, x1, y1 = 28, 30 + k * 200, 500, 200 + k * 200
        d.rectangle([x0, y0, x1, y1], fill=(26, 36, 47))
        for g in range(1, 5):
            d.line([x0, y0 + g * 34, x1, y0 + g * 34], fill=(42, 54, 67))
        for j in range(2):
            t = np.linspace(0, 1, 160)
            s = np.cumsum(r.normal(0, 1, 160)); s = (s - s.min()) / np.ptp(s)
            v = .5 * s + .5 * (np.sin(t * r.uniform(6, 16) + r.uniform(0, 6)) + 1) / 2
            d.line([(x0 + a * (x1 - x0), y1 - 12 - b * (y1 - y0 - 28)) for a, b in zip(t, v)], fill=pal[(j + k * 2) % 4], width=3)
    d.rectangle([528, 30, 740, 200], fill=(26, 36, 47))
    for j in range(7):
        b = r.uniform(.2, .95) * 140
        d.rectangle([544 + j * 27, 188 - b, 562 + j * 27, 188], fill=pal[j % 2])
    d.ellipse([560, 238, 708, 386], outline=(52, 66, 80), width=14)
    d.arc([560, 238, 708, 386], -90, r.uniform(20, 220), fill=pal[1], width=14)
    return im


def sign(i, w=512, h=160):
    im = Image.new("RGB", (w, h), (40, 62, 70)); d = ImageDraw.Draw(im)
    d.text((30, h / 2), f"{i + 1:02d}", font=font(110, True), fill=(240, 240, 236), anchor="lm")
    d.rectangle([215, 40, 220, 120], fill=(110, 170, 178))
    d.text((245, h / 2), "STATION", font=font(52), fill=(214, 224, 224), anchor="lm")
    return im


def rubber(seed=41, n=512):
    y, x = np.mgrid[0:n, 0:n]
    s = ((x // 16 + y // 16) % 2) * .05
    return np.array([46, 50, 53.]) * (.92 + .1 * ss._noise(n, n, 30, seed) + s)[..., None]


def corrugated(col, seed, n=256):
    y, x = np.mgrid[0:n, 0:n] / n
    img = np.array(col, float) * (.92 + .1 * np.cos(x * 2 * np.pi * 8))[..., None]
    lab = (np.abs(x - .5) < .22) & (np.abs(y - .5) < .16)
    img[lab] = (236, 234, 226)
    return img


def make_textures(n, force=False):
    jobs = {f"floor_{n}": lambda: floor_texture(n), "back": lambda: wall_texture("back", 3072, 768, 21),
            "side": lambda: wall_texture("side", 1536, 768, 22, panels=2), "window": window_texture,
            "rubber": lambda: _save("rubber", rubber()), "bin_a": lambda: _save("bin_a", corrugated((62, 104, 124), 1)),
            "bin_b": lambda: _save("bin_b", corrugated((186, 134, 72), 2)), "bin_c": lambda: _save("bin_c", corrugated((112, 118, 124), 3))}
    jobs |= {f"screen{i}": (lambda i=i: _save(f"screen{i}", screen_graphs(100 + i))) for i in range(5)}
    jobs |= {f"sign{i}": (lambda i=i: _save(f"sign{i}", sign(i))) for i in range(5)}
    for name, fn in jobs.items():
        if force or not (TEX / f"{name}.png").exists():
            fn()


# ---------------------------------------------------------------------- geometry helpers (all visual)
FREE = 'contype="0" conaffinity="0"'


def box(p, s, m, extra=""):
    return f'<geom type="box" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" size="{s[0]:.4f} {s[1]:.4f} {s[2]:.4f}" material="{m}" {FREE} {extra}/>'


def face(p, w, h, m, look="+x", t=.004):
    """A thin picture whose front looks along `look`; textures sit upright."""
    ax = {"+x": "0 1 0 0 0 1", "-x": "0 -1 0 0 0 1", "+y": "-1 0 0 0 0 1", "-y": "1 0 0 0 0 1", "+z": "1 0 0 0 1 0", "-z": "1 0 0 0 -1 0"}[look]
    return f'<geom type="box" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" size="{w / 2:.4f} {h / 2:.4f} {t:.4f}" xyaxes="{ax}" material="{m}" {FREE}/>'


def rod(a, b, r, m):
    f = lambda v: " ".join(f"{x:.4f}" for x in v)
    return f'<geom type="cylinder" fromto="{f(a)} {f(b)}" size="{r:.4f}" material="{m}" {FREE}/>'


def cable(pts, r, m):
    f = lambda v: " ".join(f"{x:.4f}" for x in v)
    return [f'<geom type="capsule" fromto="{f(a)} {f(b)}" size="{r:.4f}" material="{m}" {FREE}/>' for a, b in zip(pts[:-1], pts[1:])]


def assets(n):
    make_textures(n)
    t = lambda k: (TEX / f"{k}.png").as_posix()
    out = [bs.assets()]
    pic = lambda k, name, extra: out.append(f'<texture name="lr_{k}" type="2d" file="{t(name)}"/><material name="lr_{k}" texture="lr_{k}" {extra}/>')
    pic("floor", f"floor_{n}", 'reflectance="0.075" specular="0.35" shininess="0.75"')
    pic("back", "back", 'specular="0.02"')
    pic("side", "side", 'specular="0.02"')
    pic("window", "window", 'emission="0.9" specular="0"')
    pic("rubber", "rubber", 'specular="0.08" shininess="0.2" texrepeat="6 6" texuniform="true"')
    for k in "abc":
        pic(f"bin_{k}", f"bin_{k}", 'specular="0.25" shininess="0.4"')
    for i in range(n):
        pic(f"screen{i}", f"screen{i}", 'emission="0.75" specular="0.2" shininess="0.9"')
        pic(f"sign{i}", f"sign{i}", 'emission="0.12" specular="0.1"')
    solid = dict(alu=("0.76 0.77 0.79 1", .75, .8), dark=("0.17 0.18 0.20 1", .4, .6), black=("0.07 0.07 0.08 1", .5, .7), white=("0.90 0.90 0.88 1", .2, .4),
                 ceil=("0.86 0.86 0.85 0.996", 0, .1), cable1=("0.13 0.14 0.16 1", .3, .4), cable2=("0.24 0.42 0.50 1", .3, .4), cable3=("0.72 0.46 0.20 1", .3, .4),
                 powder=("0.30 0.36 0.39 1", .35, .5), red=("0.66 0.20 0.15 1", .4, .5), seat=("0.20 0.30 0.34 1", .15, .3), foam=("0.22 0.25 0.27 1", .02, .1))
    for k, (c, sp, sh) in solid.items():
        out.append(f'<material name="lr_{k}" rgba="{c}" specular="{sp}" shininess="{sh}" emission="{.38 if k == "ceil" else 0}"/>')
    out.append('<material name="lr_panel" rgba="1 0.99 0.96 0.996" emission="1"/><material name="lr_glow" rgba="0.62 0.90 0.95 1" emission="0.9"/>')
    # the ceiling is drawn slightly transparent so that it does not shade the room
    # robot finishes: painted shell, machined metal, rubber
    out.append('<material name="rb_metal" specular="0.85" shininess="0.75"/><material name="rb_paint" specular="0.45" shininess="0.6"/>'
               '<material name="rb_rubber" specular="0.10" shininess="0.2"/>')
    return "\n".join(out)


def lights(n):
    y0, y1 = extent(n)
    L = ['<light name="sun" directional="true" pos="3.5 0 2.95" dir="-0.45 0.22 -1.0" diffuse="0.34 0.33 0.30" specular="0.25 0.25 0.24" castshadow="true"/>',
         '<light name="top" directional="true" pos="0.8 0 3" dir="-0.10 -0.05 -1" diffuse="0.24 0.24 0.24" specular="0.18 0.18 0.18" castshadow="true"/>']
    for k, y in enumerate(np.linspace(y0 + 1.6, y1 - 1.6, 3 if n > 2 else 2)):
        L.append(f'<light name="fill{k}" pos="2.6 {y:.2f} 2.7" dir="-0.75 0 -0.65" diffuse="0.15 0.15 0.155" specular="0.10 0.10 0.10" cutoff="80" exponent="1" castshadow="false"/>')
    return "\n".join(L)


def station(i, n):
    """One workstation around its origin; shared with the physics: the bench top."""
    o, g = offset(i, n), []
    c, (hx, hy) = ((B["x"][0] + B["x"][1]) / 2, 0), ((B["x"][1] - B["x"][0]) / 2, (B["y"][1] - B["y"][0]) / 2)
    t = B["thickness"]
    P = lambda x, y, z: (x + o[0], y + o[1], z)
    g.append(box(P(c[0], 0, BZ - t / 2), (hx, hy, t / 2), "bs_top"))
    for sx in (-1, 1):                                                      # steel frame with feet
        for sy in (-1, 1):
            x, y = c[0] + sx * (hx - .06), sy * (hy - .06)
            g += [box(P(x, y, (BZ - t) / 2 + .02), (.025, .025, (BZ - t) / 2 - .02), "lr_powder"), rod(P(x, y, 0), P(x, y, .025), .032, "lr_black")]
        g.append(box(P(c[0] + sx * (hx - .06), 0, BZ - t - .035), (.014, hy - .085, .035), "lr_powder"))
        g.append(box(P(c[0], sx * (hy - .06), BZ - t - .035), (hx - .085, .014, .035), "lr_powder"))
    g.append(box(P(c[0] + .10, 0, .17), (hx - .17, hy - .085, .011), "bs_shelf"))
    for k, (y, m) in enumerate(((-.30, "a"), (0, "c"), (.30, "b"))):
        g += [box(P(c[0] + .10, y, .283), (.20, .125, .10), "lr_powder"), face(P(c[0] + .302, y, .283), .25, .20, f"lr_bin_{m}"),
              box(P(c[0] + .10, y, .388), (.206, .131, .006), "lr_dark")]
    # working mat: drawn flush with the wood, so the simulated height is right
    g.append(box(P(.46, 0, BZ - .0009), (.33, .44, .0010), "lr_foam"))
    g.append(face(P(hx * 2 + .0015, -.30, BZ - t / 2 - .001), .26, .040, f"lr_sign{i}"))
    # pedestal under the torso
    top = CFG["base_z"] - .004
    g += [box(P(-.11, 0, top / 2), (.115, .14, top / 2), "lr_dark"), box(P(-.11, 0, .012), (.18, .20, .012), "lr_powder"),
          box(P(-.11, 0, top - .008), (.135, .16, .008), "lr_alu")]
    for sx in (-1, 1):
        for sy in (-1, 1):
            g.append(rod(P(-.11 + sx * .15, sy * .17, .024), P(-.11 + sx * .15, sy * .17, .036), .012, "lr_alu"))
    # aluminium frame behind the robot: light bar and head camera above, power box, monitor arm
    for sy in (-1, 1):
        g += [box(P(-.42, sy * .74, .92), (.022, .022, .92), "lr_alu"), box(P(-.42, sy * .74, .010), (.07, .07, .010), "lr_powder"),
              box(P(-.16, sy * .74, 1.82), (.26, .020, .020), "lr_alu")]
        g.append(rod(P(-.42, sy * .74, 1.56), P(-.16, sy * .74, 1.81), .010, "lr_alu"))
    g += [box(P(-.42, 0, 1.82), (.020, .74, .020), "lr_alu"), box(P(.10, 0, 1.82), (.020, .76, .020), "lr_alu"),
          box(P(.10, 0, 1.790), (.030, .55, .010), "lr_dark"), box(P(.10, 0, 1.7785), (.022, .53, .0025), "lr_panel")]
    g += [box(P(.055, 0, 1.72), (.012, .012, .08), "lr_alu"), box(P(.030, 0, 1.635), (.020, .055, .020), "lr_black"),
          rod(P(.050, -.030, 1.625), P(.058, -.030, 1.618), .011, "bs_steel"), rod(P(.050, .030, 1.625), P(.058, .030, 1.618), .011, "bs_steel")]
    g += [box(P(-.44, .52, .85), (.05, .13, .20), "lr_white"), box(P(-.388, .52, .95), (.002, .08, .012), "lr_glow"),
          rod(P(-.39, .47, .80), P(-.375, .47, .80), .018, "lr_red")]
    # anti-fatigue mat for the person in front of the bench
    g.append(box(P(1.34, 0, .007), (.24, .48, .007), "lr_rubber"))
    # cables: tray -> frame -> power box -> pedestal
    for k, m in enumerate(("lr_cable1", "lr_cable2", "lr_cable3")):
        d = .022 * k
        g += cable([P(-.95, .70 + d, 2.60), P(-.62, .70 + d, 2.30), P(-.455, .70 + d, 1.90), P(-.455, .70 + d, 1.10), P(-.455, .56 + d, 1.03)], .007, m)
        g += cable([P(-.44, .46 + d, .65), P(-.44, .40 + d, .18), P(-.38, .28 + d, .03), P(-.24, .06 + d, .03), P(-.23, .03 + d, .20)], .006, m)
    # wall screen above and behind the robot
    g += [box(P(XB + .06, 0, 2.20), (.03, .10, .10), "lr_dark"), box(P(XB + .105, 0, 2.20), (.018, .57, .33), "lr_black"),
          face(P(XB + .1245, 0, 2.20), 1.10, .62, f"lr_screen{i}", t=.001)]
    return g


def tool_wall(y):
    """Pegboard with hand tools between two stations."""
    g, x = [box((XB + .015, y, 1.52), (.008, .36, .34), "bs_peg"), box((XB + .02, y, 1.87), (.014, .37, .012), "lr_alu"), box((XB + .02, y, 1.17), (.014, .37, .012), "lr_alu")], XB + .045
    for k in range(4):                                                      # screwdrivers
        a = y - .29 + .05 * k
        g += [rod((x, a, 1.76), (x, a, 1.68), .011, "lr_red" if k % 2 else "lr_cable2"), rod((x, a, 1.68), (x, a, 1.57 - .015 * k), .0035, "bs_tool_metal")]
    for k in range(6):                                                      # spanners
        a, l = y - .04 + .045 * k, .11 + .015 * k
        g += [box((x, a, 1.75 - l / 2), (.003, .006, l / 2), "bs_tool_metal"), rod((x - .003, a, 1.75), (x + .004, a, 1.75), .013, "bs_tool_metal"),
              rod((x - .003, a, 1.75 - l), (x + .004, a, 1.75 - l), .010, "bs_tool_metal")]
    g += [rod((x, y - .24, 1.45), (x, y - .24, 1.26), .012, "bs_shelf"), box((x, y - .24, 1.46), (.014, .050, .016), "bs_tool_metal")]
    for s in (-1, 1):                                                       # pliers
        g += [rod((x, y - .06 + s * .006, 1.42), (x, y - .06 + s * .030, 1.28), .007, "lr_red"), rod((x, y - .06, 1.42), (x, y - .06 + s * .008, 1.47), .006, "bs_tool_metal")]
    g += [box((x + .02, y + .19, 1.36), (.04, .12, .05), "lr_powder"), box((x + .061, y + .19, 1.36), (.001, .10, .035), "lr_white")]
    for k, m in enumerate(("lr_cable1", "lr_cable3")):                      # coiled leads
        for q in range(12):
            a, b = q / 12 * 2 * np.pi, (q + 1) / 12 * 2 * np.pi
            c = (y + .10 + .15 * k, 1.27)
            r = .045
            g += cable([(x, c[0] + r * np.cos(a), c[1] + r * np.sin(a) - .02), (x, c[0] + r * np.cos(b), c[1] + r * np.sin(b) - .02)], .005, m)
    # low cabinet under it
    g += [box((XB + .22, y, .45), (.21, .40, .42), "lr_white"), box((XB + .22, y, .885), (.225, .415, .015), "bs_shelf"), box((XB + .22, y, .015), (.19, .38, .015), "lr_dark")]
    for s in (-1, 1):
        g += [box((XB + .432, y + s * .20, .46), (.003, .190, .39), "lr_powder"), rod((XB + .45, y + s * .04, .60), (XB + .45, y + s * .04, .74), .006, "lr_alu")]
    return g


def shelf_rack(x, y, seed):
    """Open steel shelf with labelled boxes, against the +y side wall."""
    r, g, W = np.random.default_rng(seed), [], .62
    for sx in (-1, 1):
        for sy in (-1, 1):
            g.append(box((x + sx * W, y + sy * .19, 1.05), (.016, .016, 1.05), "lr_powder"))
    for z in (.14, .62, 1.10, 1.58, 2.06):
        g.append(box((x, y, z), (W + .015, .205, .012), "lr_alu"))
        if z > 2:
            break
        cx = x - W + .06
        while cx < x + W - .22:
            w, h = r.uniform(.13, .19), r.uniform(.20, .34)
            m = "abc"[r.integers(3)]
            g += [box((cx + w / 2, y, z + .013 + h / 2), (w / 2 - .006, .165, h / 2), "lr_powder"), face((cx + w / 2, y - .166, z + .013 + h / 2), w - .014, h - .004, f"lr_bin_{m}", "-y", .002)]
            cx += w + r.uniform(.01, .05)
    return g


def world(n):
    y0, y1 = extent(n)
    cy, hy, cx, hx = (y0 + y1) / 2, (y1 - y0) / 2, (XB + XF) / 2, (XF - XB) / 2
    g = [f'<geom type="plane" pos="{cx} {cy} 0" size="{hx} {hy} 0.1" material="lr_floor" {FREE}/>']
    g += [face((XB - .02, cy, ZC / 2), 2 * hy + .3, ZC, "lr_back", "+x", .02), face((XF + .02, cy, ZC / 2), 2 * hy + .3, ZC, "lr_back", "-x", .02),
          face((cx, y1 + .02, ZC / 2), 2 * hx + .3, ZC, "lr_side", "-y", .02), box((cx, cy, ZC + .02), (hx + .15, hy + .15, .02), "lr_ceil")]
    # window wall at the far end: wall pieces around two large windows
    wx, ww, wz, wh = (cx - 1.42, cx + 1.42), 2.2, 1.72, 1.75
    g.append(face((cx, y0 - .02, ZC / 2), 2 * hx + .3, ZC, "lr_side", "+y", .02))
    for x in wx:
        g.append(face((x, y0 + .004, wz), ww, wh, "lr_window", "+y", .006))
        for s in (-1, 0, 1):
            g.append(box((x + s * ww / 2, y0 + .012, wz), (.028 if s else .018, .035, wh / 2 + .028), "lr_white"))
        for s in (-1, 1):
            g.append(box((x, y0 + .012, wz + s * wh / 2), (ww / 2 + .028, .035, .028), "lr_white"))
        g.append(box((x, y0 + .012, wz + .42), (ww / 2, .028, .015), "lr_white"))
        g.append(box((x, y0 + .06, wz - wh / 2 - .035), (ww / 2 + .08, .10, .014), "lr_white"))
        g += [box((x, y0 + .06, .36), (ww / 2 - .1, .045, .24), "lr_white")] + [box((x - ww / 2 + .2 + .09 * k, y0 + .107, .36), (.004, .003, .21), "lr_ceil") for k in range(21)]
    # ceiling light panels and cable tray
    for i in range(n):
        o = offset(i, n)[1]
        for x in (.15, 1.75, 3.35):
            g += [box((x, o, ZC - .018), (.32, .64, .018), "lr_ceil"), box((x, o, ZC - .0375), (.30, .62, .002), "lr_panel")]
    for s in (-1, 1):
        g.append(box((-.95 + s * .13, cy, 2.62), (.006, hy, .030), "lr_alu"))
    for y in np.arange(y0 + .15, y1, .30):
        g.append(box((-.95, y, 2.597), (.13, .010, .006), "lr_alu"))
    for y in np.arange(y0 + .9, y1, 2.0):
        g += [rod((-.95 + s * .13, y, 2.64), (-.95 + s * .13, y, ZC), .005, "lr_alu") for s in (-1, 1)]
    for k, m in enumerate(("lr_cable1", "lr_cable2", "lr_cable1", "lr_cable3", "lr_cable1")):
        g.append(rod((-1.03 + .038 * k, y0, 2.617), (-1.03 + .038 * k, y1, 2.617), .012, m))
    for i in range(n):
        g += station(i, n)
    for i in range(n - 1):
        g += tool_wall((offset(i, n)[1] + offset(i + 1, n)[1]) / 2)
    g += shelf_rack(-.75, y1 - .24, 4) + shelf_rack(.75, y1 - .24, 5)
    # plant beside the window
    r = np.random.default_rng(2)
    px, py = XB + .42, y0 + .55
    g += [rod((px, py, 0), (px, py, .36), .15, "bs_pot"), rod((px, py, .355), (px, py, .365), .135, "bs_dark")]
    for k in range(34):
        a, el, l = k * 2.4, r.uniform(.5, 1.25), r.uniform(.30, .62)
        d = np.array([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)])
        c = np.array([px, py, .40]) + d * l
        X = d; Y = np.cross([0, 0, 1.0], d); Y /= np.linalg.norm(Y)
        g += [rod((px, py, .36), c - d * .08, .003, "bs_leaf"),
              f'<geom type="ellipsoid" pos="{c[0]:.3f} {c[1]:.3f} {c[2]:.3f}" size=".13 .036 .004" xyaxes="{X[0]:.3f} {X[1]:.3f} {X[2]:.3f} {Y[0]:.3f} {Y[1]:.3f} 0" material="bs_leaf" {FREE}/>']
    # a stool and a tool trolley in the aisle
    sx, sy = 2.0, offset(n - 1, n)[1] - .55
    g += [rod((sx, sy, .56), (sx, sy, .61), .17, "lr_seat"), rod((sx, sy, .10), (sx, sy, .56), .022, "lr_alu")]
    for k in range(5):
        a = k * 2 * np.pi / 5
        e = (sx + .24 * np.cos(a), sy + .24 * np.sin(a), .065)
        g += [rod((sx, sy, .11), e, .014, "lr_alu"), rod((e[0], e[1] - .012, .028), (e[0], e[1] + .012, .028), .028, "lr_black")]
    return "\n".join(g)
