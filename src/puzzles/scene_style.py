# Concepts used: procedural textures from value noise and sine-warped grain (Perlin 1985 style), three-point lighting.
"""Shared, nicer-looking room for the MuJoCo renders: wood-grain table on legs, plank floor, painted walls with a
skirting board, a window, a framed picture, a shelf with books and a potted plant. All textures are generated here
with NumPy (no downloaded assets), cached as PNG files in scene_tex/.

    import scene_style as ss
    assets = ss.assets()                                   # goes inside <asset>
    world = ss.room(table_z=0.75, table_c=(0.45, 0), table_half=(0.48, 0.62), wall_x=1.45)   # inside <worldbody>
"""
from pathlib import Path

import numpy as np
from PIL import Image

TEX = Path(__file__).resolve().parent / "scene_tex"


def _noise(h, w, scale, seed, octaves=4):
    """Smooth value noise in [0, 1]: bilinear-upsampled random grids summed over octaves."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gh, gw = max(2, int(h / scale * 2 ** o)), max(2, int(w / scale * 2 ** o))
        g = rng.random((gh, gw))
        img = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        out += amp * np.asarray(img, float) / 255
        tot += amp
        amp *= 0.5
    return out / tot


def _save(name, rgb):
    TEX.mkdir(exist_ok=True)
    p = TEX / f"{name}.png"
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(p)
    return p


def _wood(seed, base, dark, n=1024, rings=22, planks=0):
    """Long wood grain along x; planks > 0 adds board seams and per-board tint (for the floor)."""
    y, x = np.mgrid[0:n, 0:n] / n
    warp = _noise(n, n, 160, seed) - 0.5
    fine = _noise(n, n, 12, seed + 1, 2)
    streak = np.asarray(Image.fromarray((np.random.default_rng(seed + 2).random((n, n // 32)) * 255).astype(np.uint8))
                        .resize((n, n), Image.BICUBIC), float) / 255      # long thin fibres along x
    t = np.sin((y + 0.025 * warp + 0.004 * np.sin(x * 7)) * rings * 2 * np.pi) * 0.5 + 0.5
    t = 0.45 * t ** 3 + 0.35 * streak + 0.20 * fine
    base, dark = np.array(base, float), np.array(dark, float)
    rgb = base + (dark - base) * t[..., None]
    if planks:
        board = np.floor(y * planks)
        rng = np.random.default_rng(seed + 7)
        tint = rng.uniform(0.88, 1.08, planks)[board.astype(int)]
        rgb *= tint[..., None]
        off = rng.random(planks)[board.astype(int)]
        seam = (np.abs((y * planks) % 1 - 0.0) < 0.012) | (np.abs(((x + off) * 2) % 1) < 0.004)
        rgb[seam] *= 0.55
    return rgb


def _plaster(seed, colour, n=512):
    v = _noise(n, n, 60, seed) * 0.6 + _noise(n, n, 6, seed + 3, 2) * 0.4
    return np.array(colour, float) * (0.93 + 0.1 * v)[..., None]


def _fabric(seed, a, b, n=512, period=16):
    y, x = np.mgrid[0:n, 0:n]
    weave = ((x // 2 + y // 2) % 2) * 0.06
    stripe = ((x // period) % 2)[..., None]
    rgb = np.where(stripe, np.array(a, float), np.array(b, float))
    return rgb * (0.94 + weave + 0.05 * _noise(n, n, 20, seed))[..., None]


def _painting(seed, n=512):
    """A soft abstract landscape: sky, hills, a sun."""
    y, x = np.mgrid[0:n, 0:n] / n
    sky = np.array([250, 200, 150.]) * (1 - y[..., None]) + np.array([120, 170, 220.]) * y[..., None]
    rgb = sky.copy()
    for k, (c, h, f) in enumerate([((70, 120, 90), 0.42, 3), ((50, 95, 75), 0.30, 5), ((40, 70, 60), 0.18, 7)]):
        hill = h + 0.06 * np.sin(x * f * 2 + k) + 0.04 * (_noise(n, n, 90, seed + k) - 0.5)
        rgb[y < hill] = c
    sun = (x - 0.7) ** 2 + (y - 0.75) ** 2 < 0.006
    rgb[sun] = (255, 235, 180)
    return rgb * (0.95 + 0.08 * _noise(n, n, 4, seed + 9, 1))[..., None]


def make_textures(force=False):
    jobs = {
        "table_wood": lambda: _wood(1, (170, 120, 76), (132, 88, 52), rings=70),
        "floor_planks": lambda: _wood(2, (196, 160, 118), (150, 112, 74), rings=60, planks=8),
        "wall_paint": lambda: _plaster(3, (232, 226, 214)),
        "wall_accent": lambda: _plaster(4, (120, 150, 160)),
        "placemat": lambda: _fabric(5, (205, 92, 70), (232, 220, 200)),
        "painting": lambda: _painting(6),
        "pot": lambda: _plaster(7, (196, 110, 72), 256),
    }
    for name, fn in jobs.items():
        if force or not (TEX / f"{name}.png").exists():
            _save(name, fn())


def assets():
    make_textures()
    t = lambda n: (TEX / f"{n}.png").as_posix()
    return f"""
    <texture name="ss_sky" type="skybox" builtin="gradient" rgb1="0.80 0.86 0.94" rgb2="0.98 0.96 0.92" width="256" height="1536"/>
    <texture name="ss_table" type="2d" file="{t('table_wood')}"/>
    <material name="ss_table" texture="ss_table" texrepeat="0.8 0.8" texuniform="true" specular="0.35" shininess="0.55" reflectance="0.05"/>
    <texture name="ss_floor" type="2d" file="{t('floor_planks')}"/>
    <material name="ss_floor" texture="ss_floor" texrepeat="3 3" texuniform="true" specular="0.25" shininess="0.4" reflectance="0.08"/>
    <texture name="ss_wall" type="2d" file="{t('wall_paint')}"/>
    <material name="ss_wall" texture="ss_wall" texrepeat="2 2" texuniform="true" specular="0.04"/>
    <texture name="ss_accent" type="2d" file="{t('wall_accent')}"/>
    <material name="ss_accent" texture="ss_accent" texrepeat="2 2" texuniform="true" specular="0.04"/>
    <texture name="ss_mat" type="2d" file="{t('placemat')}"/>
    <material name="ss_mat" texture="ss_mat" texrepeat="2 2" texuniform="true" specular="0.05"/>
    <texture name="ss_paint" type="2d" file="{t('painting')}"/>
    <material name="ss_paint" texture="ss_paint" specular="0.1"/>
    <texture name="ss_pot" type="2d" file="{t('pot')}"/>
    <material name="ss_pot" texture="ss_pot" texuniform="true" specular="0.2"/>
    <material name="ss_white" rgba="0.95 0.94 0.91 1" specular="0.2"/>
    <material name="ss_leg" rgba="0.36 0.24 0.14 1" specular="0.3" shininess="0.5"/>
    <material name="ss_leaf" rgba="0.22 0.52 0.26 1" specular="0.3" shininess="0.6"/>
    <material name="ss_window" rgba="0.92 0.96 1.0 1" emission="0.9"/>
    <material name="ss_metal" rgba="0.75 0.76 0.78 1" specular="0.9" shininess="0.9" reflectance="0.2"/>
"""


def lights():
    return """
    <light pos="0.0 -0.9 2.4" dir="0.35 0.45 -1" diffuse="0.58 0.56 0.52" castshadow="true"/>
    <light pos="-0.4 0.9 2.2" dir="0.4 -0.4 -1" diffuse="0.26 0.27 0.30" castshadow="false"/>
    <light pos="-0.8 0.0 1.4" dir="1 0 -0.2" diffuse="0.20 0.20 0.21" castshadow="false"/>
"""


def _wall(x_or_y, along, sign, length=4.0):
    """A painted wall with an accent band and skirting. along='x': wall plane at x = x_or_y, facing sign*-x."""
    t = 0.02
    def box(off, z, hz, thick, mat):
        c = x_or_y - sign * off
        if along == "x":
            return f'<geom type="box" pos="{c:.3f} 0 {z}" size="{thick} {length} {hz}" material="{mat}"/>'
        return f'<geom type="box" pos="0 {c:.3f} {z}" size="{length} {thick} {hz}" material="{mat}"/>'
    return [box(-t, 1.5, 1.5, t, "ss_wall"), box(0.005, 0.45, 0.45, 0.005, "ss_accent"),
            box(0.012, 0.05, 0.05, 0.012, "ss_white"), box(0.012, 0.905, 0.012, 0.012, "ss_white")]


def _decor(wx, sign):
    """Window, framed picture, book shelf and a potted plant against the wall at x = wx (room side: -sign)."""
    X = lambda d: wx - sign * d                          # d metres into the room from the wall
    g = [f'<geom type="box" pos="{X(0.01):.3f} -1.1 1.55" size="0.004 0.55 0.42" material="ss_window"/>',
         f'<geom type="box" pos="{X(0.02):.3f} -1.1 1.55" size="0.01 0.58 0.025" material="ss_white"/>',
         f'<geom type="box" pos="{X(0.02):.3f} -1.1 1.55" size="0.01 0.025 0.45" material="ss_white"/>',
         f'<geom type="box" pos="{X(0.02):.3f} -1.1 1.98" size="0.012 0.6 0.03" material="ss_white"/>',
         f'<geom type="box" pos="{X(0.04):.3f} -1.1 1.12" size="0.04 0.62 0.02" material="ss_white"/>',
         f'<geom type="box" pos="{X(0.01):.3f} 0.25 1.45" size="0.008 0.34 0.25" material="ss_leg"/>',
         f'<geom type="box" pos="{X(0.02):.3f} 0.25 1.45" size="0.003 0.31 0.22" material="ss_paint"/>',
         f'<geom type="box" pos="{X(0.11):.3f} 1.25 1.20" size="0.11 0.45 0.012" material="ss_table"/>']
    rng = np.random.default_rng(3)
    y = 0.85
    cols = [(0.70, 0.18, 0.16), (0.16, 0.34, 0.60), (0.86, 0.68, 0.24), (0.20, 0.46, 0.34), (0.48, 0.24, 0.46),
            (0.90, 0.88, 0.82), (0.24, 0.24, 0.28)]
    while y < 1.55:
        w, h = rng.uniform(0.012, 0.024), rng.uniform(0.08, 0.12)
        c = cols[rng.integers(len(cols))]
        g.append(f'<geom type="box" pos="{X(0.1):.3f} {y + w:.3f} {1.212 + h:.3f}" size="0.075 {w:.3f} {h:.3f}" '
                 f'rgba="{c[0]} {c[1]} {c[2]} 1"/>')
        y += 2 * w + 0.003
    px, py = X(0.35), 1.45
    g += [f'<geom type="cylinder" pos="{px:.3f} {py} 0.16" size="0.13 0.16" material="ss_pot"/>',
          f'<geom type="cylinder" pos="{px:.3f} {py} 0.315" size="0.12 0.008" rgba="0.25 0.17 0.10 1"/>']
    for k in range(16):
        a = k * 2.4
        r = 0.04 + 0.011 * k
        z = 0.40 + 0.035 * (k % 5)
        g.append(f'<geom type="ellipsoid" pos="{px + r * np.cos(a):.3f} {py + r * np.sin(a):.3f} {z:.3f}" '
                 f'size="0.11 0.035 0.012" euler="0 {0.5 + 0.1 * (k % 3):.2f} {a:.2f}" material="ss_leaf"/>')
    return g


def room(table_z, table_c=(0.45, 0.0), table_half=(0.48, 0.62), wall_x=1.45, back_x=-1.5, side_y=2.3,
         mat=True, decor=True):
    """Floor, four walls, a table on legs and decoration. The table top's upper face is at table_z.
    Decoration goes on the wall at back_x (behind the table as the default cameras see it) and a picture on wall_x."""
    cx, cy = table_c
    hx, hy = table_half
    leg_h = (table_z - 0.04) / 2
    g = ['<geom type="plane" size="6 6 0.1" material="ss_floor"/>']
    g += _wall(wall_x, "x", 1) + _wall(back_x, "x", -1) + _wall(side_y, "y", 1) + _wall(-side_y, "y", -1)
    g += [f'<geom type="box" pos="{cx} {cy} {table_z - 0.02}" size="{hx} {hy} 0.02" material="ss_table"/>',
          f'<geom type="box" pos="{cx} {cy} {table_z - 0.055}" size="{hx - 0.04} {hy - 0.04} 0.015" material="ss_leg"/>']
    for sx in (-1, 1):
        for sy in (-1, 1):
            g.append(f'<geom type="cylinder" pos="{cx + sx * (hx - 0.06)} {cy + sy * (hy - 0.06)} {leg_h}" '
                     f'size="0.025 {leg_h}" material="ss_leg"/>')
    if mat:
        g.append(f'<geom type="box" pos="{cx + 0.17} {cy + 0.24} {table_z + 0.0015}" size="0.13 0.09 0.0015" material="ss_mat"/>')
    if decor:
        g += _decor(back_x, -1)
        g += [f'<geom type="box" pos="{wall_x - 0.01} 0 1.55" size="0.008 0.34 0.25" material="ss_leg"/>',
              f'<geom type="box" pos="{wall_x - 0.02} 0 1.55" size="0.003 0.31 0.22" material="ss_paint"/>']
    return "\n    ".join(g)
