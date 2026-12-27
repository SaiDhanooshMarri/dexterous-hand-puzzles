"""Side-by-side film: four stations in one workshop, each replaying a recorded episode of one method.

    python render_compare.py record DIR SEED [--disturb goal] [--methods imitation skills mpc agentic]
    python render_compare.py video OUT.mp4 DIR1 [DIR2 ...]         each directory is one round
    python render_compare.py endcard OUT.mp4 DIR1 [DIR2 ...]       redo only the last 6 s from results/heldout.json
    python render_compare.py still OUT.png DIR --at 2.0            one frame, time in simulated seconds

Trajectory format (.npz, one file per station, 25 samples per second, first sample = state after reset):
    t      (T,)     seconds              qpos  (T,34)  station.py joint positions: 7 arm, 20 hand, 7 bottle
    goal   (T,2)    coaster centre       touch (T,6)   N: thumb, index, middle, ring, little, thumb middle pad
    The result is decided at meta.info.t; one more second is stored with the last command held, so a tipped bottle
    is seen landing instead of freezing in the air.
    meta   json text: method, title, seed, disturb, success, info, log = [{t, obs, skill, reason, ok, result}, ...]
Any policy can be recorded: record(make, seed, path, title) with make(task, seed) -> act(obs) -> action(12).

The film only replays recorded states (mj_kinematics, no physics), so it cannot change a result. All stations are the
same model; the drawn bottle has the outline of the simulated one. Playback speed is written on screen.

Concepts used: picture-in-picture close-ups; surface of revolution for the bottle; key, fill and rim lighting.
Models: OpenArm v2 (enactic/openarm_mujoco, Apache-2.0), Wuji Hand 2 (wuji-description, MIT).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import station as S

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CMP_ROOT", HERE.parents[1]))
TEX = ROOT / "arm-vla" / "bench" / "tex"           # our own generated textures (bench/bench_scene.py)
ORDER = ("imitation", "ppo", "ppo_gentle", "mpc", "agentic")
TITLES = dict(imitation="Imitation learning", ppo_gentle="PPO with gentle handling", ppo="PPO, started from demonstrations", mpc="Model predictive control",
              agentic="Agentic planner", skills="Skill controller")
SUBS = dict(imitation="cloned from demonstrations + DAgger", ppo_gentle="cloned first, then trial and error, rewarded for calm motion",
            ppo="cloned first, then improved by trial and error", mpc="plans by simulating ahead, no training",
            agentic="rules choose, check and retry skills", skills="fixed hand-written sequence")
COLORS = [(232, 146, 52), (72, 150, 232), (170, 112, 224), (52, 178, 122)]
PITCH, LIFT = 0.94, 0.42                           # distance between stations; bench raised to standing height
W, H = 1920, 1080
STATION_GROUPS = (1, 2, 4, 5)                      # geom groups of the four robots; 0 = shared scene
MAIN = (0, 74, 1920, 566)                          # x, y, w, h of the wide view
CARD_Y, CARD_H = 652, 316
ZOOM = (300, 256)


# ================================================================ recording
def record(make, seed, path, title=None, method="", disturb="none", task=None):
    """Run any policy once and store what the film needs. Returns the info dict of the last step."""
    from agentic import Disturb
    from task import DT, Task
    t = task or Task()
    o, done, info = t.reset(seed), False, {}
    act = make(t, seed)
    planner = getattr(act, "planner", None)
    ev = Disturb(t, disturb, seed)
    R = dict(t=[], qpos=[], goal=[], touch=[])

    def snap():
        for k, v in (("t", t.k * DT), ("qpos", t.d.qpos.copy()), ("goal", np.array(t.goal)), ("touch", t.touch())):
            R[k].append(v)
    snap()
    while not done:
        a = act(o)
        ev()
        o, done, info = t.step(a)
        snap()
    for i in range(25):                                                 # after the verdict: hold the command, let things settle
        mujoco.mj_step(t.m, t.d, 10)
        t.k += 1
        snap()
    info = {k: (v.item() if hasattr(v, "item") else v) for k, v in info.items()}
    meta = dict(method=method, title=title or TITLES.get(method, method), seed=seed, disturb=disturb, success=info["success"],
                info=info, log=planner.log if planner else [])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=json.dumps(meta), **{k: np.asarray(v, np.float64) for k, v in R.items()})
    return info


class Track:
    def __init__(self, path):
        z = np.load(path)
        self.t, self.q, self.goal, self.touch, self.meta = z["t"], z["qpos"], z["goal"], z["touch"], json.loads(str(z["meta"]))
        self.last, self.end = float(self.t[-1]), float(self.meta["info"]["t"])       # last sample, moment of the verdict

    def at(self, t):
        """State at time t, linear between samples (the bottle quaternion is renormalised)."""
        x = np.clip(t, 0, self.last) / (self.t[1] - self.t[0])
        i = min(int(x), len(self.t) - 2); f = x - i
        q0, q1 = self.q[i], self.q[i + 1].copy()
        if q0[30:34] @ q1[30:34] < 0:
            q1[30:34] *= -1
        q = (1 - f) * q0 + f * q1
        q[30:34] /= np.linalg.norm(q[30:34])
        return q, (1 - f) * self.goal[i] + f * self.goal[i + 1], (1 - f) * self.touch[i] + f * self.touch[i + 1]


# ================================================================ scene
BOX, CYL, ELL = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_ELLIPSOID


def _lathe(spec, name, prof, n=48):
    """Closed surface of revolution from (radius, z) points."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = [[r * np.cos(x), r * np.sin(x), z] for r, z in prof for x in a]
    V += [[0, 0, prof[0][1]], [0, 0, prof[-1][1]]]
    F, m, c0 = [], len(prof), len(V) - 2
    for i in range(m - 1):
        for j in range(n):
            k = (j + 1) % n
            p, q, r, s = i * n + j, i * n + k, (i + 1) * n + j, (i + 1) * n + k
            F += [[p, q, s], [p, s, r]]
    for j in range(n):
        k = (j + 1) % n
        F += [[c0, k, j], [c0 + 1, (m - 1) * n + j, (m - 1) * n + k]]
    spec.add_mesh(name=name, uservert=np.array(V, np.float32).ravel(), userface=np.array(F, np.int32).ravel())


def _mat(s, name, tex=None, rep=(1, 1), rgba=(1, 1, 1, 1), spec=0.2, shin=0.4, refl=0.0, emis=0.0):
    m = s.add_material(name=name, rgba=rgba, specular=spec, shininess=shin, reflectance=refl, emission=emis)
    if tex:
        s.add_texture(name="t_" + name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(TEX / f"{tex}.png"))
        t = list(m.textures); t[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "t_" + name; m.textures = t
        m.texrepeat, m.texuniform = rep, True


def _workshop(s):
    w = s.worldbody
    box = lambda p, h, m, **k: w.add_geom(type=BOX, pos=p, size=h, material=m, contype=0, conaffinity=0, **k)
    cyl = lambda p, r, h, m, **k: w.add_geom(type=CYL, pos=p, size=[r, h, 0], material=m, contype=0, conaffinity=0, **k)
    xb, L = -0.82, 3.6
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[6, 6, 0.1], material="floor", contype=0, conaffinity=0)
    box([xb - .02, 0, 1.5], [.02, L, 1.5], "wall")
    box([xb - .004, 0, .50], [.006, L, .50], "sage")
    box([xb + .004, 0, 1.005], [.012, L, .014], "white")
    box([xb + .006, 0, .05], [.012, L, .05], "white")
    rng = np.random.default_rng(3)
    # pegboards with hung tools, between shelves with storage boxes
    for yc in (-1.41, 0.47):
        x, zc = xb + .012, 1.36
        box([x, yc, zc], [.006, .40, .26], "peg")
        for sz in (-1, 1):
            box([x + .002, yc, zc + sz * .265], [.010, .41, .010], "shelf")
        for sy in (-1, 1):
            box([x + .002, yc + sy * .405, zc], [.010, .010, .27], "shelf")
        xt = x + .02
        for k in range(3):                                                    # screwdrivers
            y, ln = yc - .33 + .05 * k, .08 + .015 * k
            cyl([xt, y, zc + .13], .011, .042, ("red", "ink", "blue")[k])
            cyl([xt, y, zc + .088 - ln / 2], .0035, ln / 2, "metal")
        for k in range(6):                                                    # spanners
            y, ln = yc - .15 + .042 * k, .07 + .017 * k
            box([xt, y, zc + .13 - ln / 2], [.003, .007, ln / 2], "metal")
            for e in (0, 1):
                cyl([xt, y, zc + .13 - e * ln], .012, .003, "metal", quat=[.7071, 0, .7071, 0])
        box([xt, yc + .17, zc + .05], [.010, .011, .11], "shelf")            # hammer
        box([xt, yc + .17, zc + .165], [.014, .048, .017], "metal")
        for sg in (-1, 1):                                                    # pliers
            box([xt, yc + .29 + sg * .017, zc + .03], [.007, .009, .065], "red", quat=[np.cos(.11), sg * np.sin(.11), 0, 0])
        box([xt, yc + .29, zc + .125], [.007, .013, .035], "metal")
        w.add_geom(type=CYL, pos=[xt, yc + .02, zc - .14], size=[.055, .010, 0], material="tape", quat=[.7071, 0, .7071, 0], contype=0, conaffinity=0)
        w.add_geom(type=CYL, pos=[xt + .002, yc + .02, zc - .14], size=[.032, .010, 0], material="peg", quat=[.7071, 0, .7071, 0], contype=0, conaffinity=0)
    for yc in (-0.47, 1.41):
        for zs in (1.20, 1.44):
            box([xb + .09, yc, zs], [.08, .42, .010], "shelf")
            for sy in (-1, 1):
                box([xb + .04, yc + sy * .33, zs - .03], [.03, .006, .02], "black")
            y = yc - .36
            while y < yc + .30:
                kind, bw = rng.integers(4), rng.uniform(.050, .075)
                if kind < 3:
                    bh = rng.uniform(.045, .075)
                    box([xb + .09, y + bw, zs + .010 + bh], [.07, bw, bh], ("boxb", "boxg", "card")[kind])
                    box([xb + .1605, y + bw, zs + .010 + bh], [.001, bw * .55, .016], "white")
                else:
                    cyl([xb + .11, y + .04, zs + .065], .037, .055, "jar"); cyl([xb + .11, y + .04, zs + .126], .038, .008, "black")
                    bw = .04
                y += 2 * bw + rng.uniform(.012, .03)
    # floor: a painted safety line in front of the stations
    box([1.02, 0, .001], [.025, 2.2, .001], "yellow")


def _bench(s, yc, k):
    w = s.worldbody
    box = lambda p, h, m, **q: w.add_geom(type=BOX, pos=p, size=h, material=m, contype=0, conaffinity=0, **q)
    z = S.TABLE_Z + LIFT
    x0, x1, hy = .10, .76, .43
    cx, hx = (x0 + x1) / 2, (x1 - x0) / 2
    box([cx, yc, z - .02], [hx, hy, .02], "top")
    box([x1 + .002, yc, z - .02], [.002, hy, .020], f"accent{k}")
    for sx in (-1, 1):
        for sy in (-1, 1):
            box([cx + sx * (hx - .05), yc + sy * (hy - .05), (z - .04) / 2], [.022, .022, (z - .04) / 2], "black")
        box([cx + sx * (hx - .05), yc, z - .075], [.012, hy - .05, .035], "black")
    box([cx, yc, .20], [hx - .06, hy - .06, .012], "shelf")
    box([cx, yc - .16, .20 + .11], [.2, .17, .10], "boxb"); box([cx, yc + .20, .20 + .09], [.2, .15, .08], "boxg")
    # controller box and parts tray at the free left side of the arm
    y = yc + .32
    box([.30, y, z + .035], [.085, .06, .035], "case"); box([.386, y, z + .045], [.001, .04, .014], "ink")
    w.add_geom(type=ELL, pos=[.387, y - .045, z + .015], size=[.002, .005, .005], material=f"accent{k}", contype=0, conaffinity=0)
    box([.55, y, z + .004], [.09, .065, .004], "tray")
    for dx, dy, hx2, hy2 in ((.09, 0, .004, .065), (-.09, 0, .004, .065), (0, .065, .09, .004), (0, -.065, .09, .004)):
        box([.55 + dx, y + dy, z + .012], [hx2, hy2, .012], "tray")
    r = np.random.default_rng(20 + k)
    for _ in range(9):
        w.add_geom(type=CYL, pos=[.55 + r.uniform(-.07, .07), y + r.uniform(-.045, .045), z + .012], size=[.007, .004, 0],
                   material="metal", contype=0, conaffinity=0)
    # plinth under the robot column
    box([-.02, yc + .20, LIFT / 2], [.12, .15, LIFT / 2], "case"); box([-.02, yc + .20, LIFT - .008], [.13, .16, .008], "black")


def build():
    s = mujoco.MjSpec()
    s.compiler.degree = False
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                  rgb1=[.86, .89, .93], rgb2=[.97, .96, .94], width=256, height=1536)
    _mat(s, "floor", "floor_epoxy", (1, 1), spec=.3, shin=.6, refl=.08)
    _mat(s, "wall", "wall_warm", (2, 2), spec=.03); _mat(s, "sage", "wall_sage", (2, 2), spec=.03)
    _mat(s, "peg", "pegboard", (1.6, 1.6), spec=.05); _mat(s, "shelf", "shelf_wood", (.8, .8), spec=.25)
    _mat(s, "top", "bench_top", (2.4, 2.4), spec=.22, shin=.45, refl=.04)
    for n, c, sp in (("white", (.94, .93, .90), .2), ("black", (.10, .10, .11), .4), ("ink", (.13, .14, .17), .5), ("red", (.70, .15, .12), .5),
                     ("blue", (.16, .32, .60), .5), ("metal", (.70, .71, .74), .9), ("tape", (.20, .20, .22), .3), ("boxb", (.20, .36, .56), .3),
                     ("boxg", (.42, .44, .48), .3), ("card", (.70, .55, .38), .05), ("case", (.30, .32, .35), .4),
                     ("tray", (.24, .28, .33), .3), ("yellow", (.92, .74, .16), .1), ("cork", (.66, .47, .30), .05), ("label", (.97, .97, .95), .3),
                     ("cap", (.93, .94, .96), .5)):
        _mat(s, n, rgba=(*c, 1), spec=sp, shin=.6)
    _mat(s, "jar", rgba=(.72, .82, .86, .55), spec=.8, shin=.9)
    _mat(s, "pet", rgba=(.78, .90, .96, .34), spec=1, shin=.95); _mat(s, "water", rgba=(.36, .66, .86, .62), spec=.4, shin=.8)
    for k, c in enumerate(COLORS):
        _mat(s, f"accent{k}", rgba=(*(np.array(c) / 255), 1), spec=.3, emis=.25)
    _workshop(s)
    # bottle drawn inside the simulated cylinder (radius 31 mm, bottom at -85 mm)
    r, h = S.BOTTLE_R, S.BOTTLE_H / 2
    _lathe(s, "m_pet", [(.026, -h), (r, -h + .006), (r, -.030), (r - .0015, -.028), (r - .0015, .030), (r, .032), (r, .045), (.027, .060), (.019, .072), (.0135, .079), (.0135, h)])
    _lathe(s, "m_water", [(.024, -h + .003), (r - .003, -h + .009), (r - .003, .044), (.025, .057), (.025, .0572)])
    _lathe(s, "m_label", [(r - .0008, -.026), (r - .0008, .028)])
    _lathe(s, "m_cap", [(.0145, h - .004), (.0150, h - .003), (.0150, h + .016), (.0135, h + .019)])
    for k in range(4):
        yc = (k - 1.5) * PITCH
        _bench(s, yc, k)
        st = S.build_spec()
        for l in list(st.lights): st.delete(l)
        for a in list(st.actuators): st.delete(a)
        for x in list(st.sensors): st.delete(x)
        for g in list(st.geoms):
            if g.group == 3 or g.name in ("bench", "coaster", "bottle_col", "bottle_cap") or g.type == mujoco.mjtGeom.mjGEOM_PLANE:
                st.delete(g)
        for g in st.geoms:
            g.group = STATION_GROUPS[k]                                       # lets a close-up draw only its own station
        b = st.body("bottle"); b.mass, b.inertia, b.explicitinertial = .25, [1e-3] * 3, True
        s.attach(st, prefix=f"s{k}_", frame=s.worldbody.add_frame(pos=[0, yc + .20, LIFT]))
        b = s.body(f"s{k}_bottle")
        kw = dict(type=mujoco.mjtGeom.mjGEOM_MESH, contype=0, conaffinity=0, mass=0, group=STATION_GROUPS[k])
        b.add_geom(meshname="m_water", material="water", **kw); b.add_geom(meshname="m_label", material="label", **kw)
        b.add_geom(type=CYL, size=[r - .0004, .006, 0], pos=[0, 0, -.012], material=f"accent{k}", contype=0, conaffinity=0, mass=0)
        b.add_geom(meshname="m_cap", material="cap", **kw); b.add_geom(meshname="m_pet", material="pet", **kw)
        c = s.worldbody.add_body(name=f"coaster{k}", mocap=True, pos=[0, yc, S.TABLE_Z + LIFT])
        c.add_geom(type=CYL, size=[.050, .0015, 0], pos=[0, 0, .0015], material=f"accent{k}", contype=0, conaffinity=0)
        c.add_geom(type=CYL, size=[.043, .0012, 0], pos=[0, 0, .0021], material="cork", contype=0, conaffinity=0)
    L = s.worldbody.add_light
    D = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    L(name="key", type=D, pos=[1.6, -1.2, 3.2], dir=[-.85, .42, -1], diffuse=[.60, .58, .54], specular=[.25] * 3, castshadow=True)
    L(name="fill", type=D, pos=[2.5, 1.5, 2.0], dir=[-1, -.35, -.45], diffuse=[.26, .27, .30], specular=[.06] * 3, castshadow=False)
    L(name="rim", type=D, pos=[-1, 0, 3.0], dir=[.5, 0, -1], diffuse=[.14, .14, .16], specular=[.1] * 3, castshadow=False)
    dist, el, look = 8.0, np.radians(15), np.array([.30, 0, 1.06])               # long lens: four stations at the same scale
    cp = look + dist * np.array([np.cos(el), 0, np.sin(el)])
    s.worldbody.add_camera(name="wide", pos=cp, xyaxes=[0, 1, 0, -np.sin(el), 0, np.cos(el)],
                           fovy=float(np.degrees(2 * np.arctan(PITCH / 477 * MAIN[3] / 2 / dist))))
    g = s.visual
    g.global_.fovy = 24
    g.global_.offwidth, g.global_.offheight = 1920, 1080
    g.quality.shadowsize, g.quality.offsamples = 4096, 4
    g.headlight.ambient, g.headlight.diffuse, g.headlight.specular = [.30] * 3, [.08] * 3, [0] * 3
    s.stat.extent, s.stat.center = 2.15, [.2, 0, .9]
    g.map.znear, g.map.zfar, g.map.shadowclip = .01, 20, 1.0
    return _thin(s.compile())


def _thin(m, cell=0.0018):
    """Merge mesh vertices closer than 2 mm (about a pixel here) and drop the faces that vanish. Shading normals are kept.
    Only the drawing changes: the film never runs physics on this model."""
    for i in range(m.nmesh):
        va, vn, fa, fn = m.mesh_vertadr[i], m.mesh_vertnum[i], m.mesh_faceadr[i], m.mesh_facenum[i]
        if fn < 2000:
            continue
        _, first, inv = np.unique(np.round(m.mesh_vert[va:va + vn] / cell).astype(np.int64), axis=0, return_index=True, return_inverse=True)
        f = first[inv.ravel()][m.mesh_face[fa:fa + fn]]
        keep = np.nonzero((f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2]))[0]
        _, u = np.unique(np.sort(f[keep], 1), axis=0, return_index=True)
        keep = keep[np.sort(u)]
        n = len(keep)
        m.mesh_face[fa:fa + n] = f[keep]
        for a in (m.mesh_facenormal, m.mesh_facetexcoord):
            a[fa:fa + n] = a[fa:fa + fn][keep]
        m.mesh_facenum[i] = n
    return m


# ================================================================ drawing
def _font(size, bold=False):
    for f in (("segoeuib.ttf", "Inter-SemiBold.otf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf") if bold else ("segoeui.ttf", "Inter-Regular.otf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")):
        for d in (os.environ.get("CMP_FONTS", ""), "C:/Windows/Fonts", "/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation"):
            if d and (Path(d) / f).exists():
                return ImageFont.truetype(str(Path(d) / f), size)
    return ImageFont.load_default(size)


INK, PAPER, DIM, MUTE = (18, 22, 28), (244, 246, 248), (150, 160, 172), (62, 70, 82)
OK, BAD = (64, 200, 120), (236, 92, 80)


class Film:
    def __init__(self, rounds):
        self.m = build(); self.d = mujoco.MjData(self.m)
        self.adr = []
        for k in range(4):
            j = [i for i in range(self.m.njnt) if self.m.joint(i).name.startswith(f"s{k}_")]
            self.adr.append(self.m.jnt_qposadr[j[0]])
        self.pads = [[self.m.site(f"s{k}_r_{n}_touch").id for n in ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")] for k in range(4)]
        self.wide = mujoco.Renderer(self.m, MAIN[3], MAIN[2]); self.zoom = mujoco.Renderer(self.m, ZOOM[1], ZOOM[0])
        self.opt = mujoco.MjvOption(); self.opt.geomgroup[:] = 1; self.opt.geomgroup[3] = 0; self.opt.sitegroup[:] = 0; self.opt.sitegroup[4] = 1
        self.near = []
        for g in STATION_GROUPS:
            o = mujoco.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[[0, g]] = 1; o.sitegroup[:] = 0; o.sitegroup[4] = 1
            self.near.append(o)
        for i in range(self.m.nsite):
            self.m.site_rgba[i, 3] = 0
        for p in self.pads:
            self.m.site_size[p, 0] = .0095                            # smaller than the sensor area, so the finger stays visible
        self.rounds = rounds
        self.F = {k: _font(*k) for k in ((30, True), (24, True), (21, True), (19, True), (17, True), (22, False), (19, False), (17, False), (15, False), (15, True), (54, True), (26, False))}

    def pose(self, tracks, t):
        out = []
        for k, tr in enumerate(tracks):
            q, goal, f = tr.at(t)
            yc = (k - 1.5) * PITCH + .20
            q = q.copy(); q[27:30] += [0, yc, LIFT]
            self.d.qpos[self.adr[k]:self.adr[k] + 34] = q
            self.d.mocap_pos[self.m.body(f"coaster{k}").mocapid[0]] = [goal[0], goal[1] + yc, S.TABLE_Z + LIFT]
            tips = f[:5].copy(); tips[0] = max(f[0], f[5])
            for i, sid in enumerate(self.pads[k]):
                self.m.site_rgba[sid] = [.25, .95, .50, .62 * min(1, tips[i] / 2) if tips[i] > .1 else 0]
            out.append((q[27:30], tips))
        mujoco.mj_forward(self.m, self.d)
        return out

    def frame(self, tracks, t, label, speed):
        P = self.pose(tracks, t)
        im = Image.new("RGB", (W, H), INK); dr = ImageDraw.Draw(im)
        self.wide.update_scene(self.d, "wide", self.opt)
        im.paste(Image.fromarray(self.wide.render()), MAIN[:2])
        F = self.F
        dr.text((22, 36), "One task, four ways to decide", font=F[30, True], fill=PAPER, anchor="lm")
        dr.text((W / 2 + 60, 36), label, font=F[22, False], fill=(206, 214, 222), anchor="mm")
        dr.text((W - 22, 36), f"{t:4.1f} s    playback {speed:g}x", font=F[22, False], fill=DIM, anchor="rm")
        cw, gap = 463, 14
        for k, tr in enumerate(tracks):
            x, y, c = 12 + k * (cw + gap), CARD_Y, COLORS[k]
            M = tr.meta
            dr.rounded_rectangle([x, y, x + cw, y + CARD_H], 10, fill=(30, 36, 44))
            dr.rounded_rectangle([x, y, x + cw, y + 6], 3, fill=c)
            dr.text((x + 14, y + 27), M["title"], font=F[21, True], fill=PAPER, anchor="lm")
            zx, zy = x + 6, y + 54
            b = P[k][0]
            cam = mujoco.MjvCamera(); cam.lookat[:] = [.36 * .5 + b[0] * .5, b[1] - .015, max(S.TABLE_Z + LIFT + .075, b[2] - .005)]
            cam.distance, cam.azimuth, cam.elevation = .86, 208, -17
            self.zoom.update_scene(self.d, cam, self.near[k])
            im.paste(Image.fromarray(self.zoom.render()), (zx, zy))
            # touch bars, 0-8 N
            bx, by, bh = zx + ZOOM[0] + 18, zy + 162, 124
            dr.text((bx - 2, zy + 10), "Fingertip force (N)", font=F[15, False], fill=DIM, anchor="lm")
            for i, (n, v) in enumerate(zip(("Th", "In", "Mi", "Ri", "Li"), P[k][1])):
                X = bx + i * 27
                dr.rounded_rectangle([X, by - bh, X + 17, by], 4, fill=MUTE)
                v = min(v, 8.0)
                if v > .1:
                    dr.rounded_rectangle([X, by - max(6, bh * v / 8), X + 17, by], 4, fill=c)
                dr.text((X + 9, by + 14), n, font=F[15, False], fill=DIM, anchor="mm")
            end, good = t >= tr.end - 1e-6, M["success"]
            sy = zy + 214
            if end:
                col = OK if good else BAD
                dr.ellipse([bx, sy - 17, bx + 34, sy + 17], fill=col)
                if good:
                    dr.line([(bx + 9, sy + 1), (bx + 15, sy + 8), (bx + 26, sy - 7)], fill="white", width=4, joint="curve")
                else:
                    for s1 in (-1, 1):
                        dr.line([(bx + 11, sy - 6 * s1), (bx + 23, sy + 6 * s1)], fill="white", width=4)
                why = "Placed" if good else "Tipped over" if M["info"].get("fell") else "Out of time"
                dr.text((bx + 41, sy - 9), why, font=F[15, True], fill=PAPER, anchor="lm")
                dr.text((bx + 42, sy + 12), f"{tr.end:.1f} s", font=F[17, False], fill=DIM, anchor="lm")
            else:
                dr.text((bx, sy), "Working...", font=F[17, False], fill=DIM, anchor="lm")
        self.caption(dr, tracks, t)
        return im

    def caption(self, dr, tracks, t):
        y0 = CARD_Y + CARD_H + 10
        for k, tr in enumerate(tracks):
            L = [e for e in tr.meta["log"] if e["t"] <= t + 1e-6]
            if not L:
                continue
            F, c = self.F, COLORS[k]
            dr.rounded_rectangle([12, y0, W - 12, H - 10], 10, fill=(30, 36, 44))
            dr.rounded_rectangle([12, y0, 18, H - 10], 3, fill=c)
            dr.text((34, y0 + 19), f"{tr.meta['title']}: decision {len(L)}", font=F[17, True], fill=c, anchor="lm")
            dr.text((34, y0 + 41), "rule-based planner,", font=F[15, False], fill=DIM, anchor="lm")
            dr.text((34, y0 + 60), "not a language model", font=F[15, False], fill=DIM, anchor="lm")
            e, x = L[-1], 300
            dr.text((x, y0 + 24), f"{e['t']:.1f} s   sees: {e['obs']}", font=F[19, False], fill=(206, 214, 222), anchor="lm")
            name = e["skill"].replace("_", " ").upper()
            dr.text((x, y0 + 57), name, font=F[24, True], fill=PAPER, anchor="lm")
            dr.text((x + dr.textlength(name, font=F[24, True]) + 14, y0 + 58), e["reason"], font=F[22, False], fill=PAPER, anchor="lm")
            if len(L) > 1:
                p = L[-2]
                txt = f"last: {p['skill'].replace('_', ' ')}, {p['result'] or 'done'}"
                dr.text((W - 34, y0 + 24), txt, font=F[19, True], fill=BAD if p["ok"] is False else OK, anchor="rm")
            return

    def card(self, im, lines):
        im = Image.blend(im, Image.new("RGB", (W, H), (12, 16, 22)), .80); dr = ImageDraw.Draw(im)
        tall = sum(h for _, _, h, _ in lines)
        y = H / 2 - tall / 2
        dr.rounded_rectangle([W / 2 - 560, y - 34, W / 2 + 560, y + tall + 34], 16, fill=(20, 25, 32), outline=(52, 60, 72), width=2)
        for txt, f, h, col in lines:
            y += h / 2; dr.text((W / 2, y), txt, font=self.F[f], fill=col, anchor="mm"); y += h / 2
        return im


LABEL = dict(none="Round {n}: nothing goes wrong", goal="Round {n}: the coaster is moved during the carry",
             bottle="Round {n}: the bottle is moved before the grasp", slip="Round {n}: the bottle is pulled down in the hand")


END_S = 6.0


def timeline(rounds, fps, speed):
    """List of (round, time, speed, card) per output frame. With one station left running, playback is three times faster."""
    out = [(0, 0.0, speed, "title")] * int(4.0 * fps)
    for n, R in enumerate(rounds):
        ends = sorted(tr.end for tr in R)
        out += [(n, 0.0, speed, None)] * int(1.0 * fps)
        t = 0.0
        stop = ends[-1] + 1.0
        while t < stop:
            v = speed * (3 if ends[-2] + 1.0 < t < ends[-1] - .5 else 1)
            t = min(t + v / fps, stop); out.append((n, t, v, None))
        out += [(n, stop, speed, None)] * int(1.5 * fps)
    return out + [(len(rounds) - 1, max(tr.end for tr in rounds[-1]) + 1.0, speed, "end")] * int(END_S * fps)


def end_lines(rounds):
    f = HERE / "results" / "comparison.json"
    if not f.exists():
        return [("Same robot, same sensors, same start, same success rule", (30, True), 60, PAPER)]
    C = json.loads(f.read_text())
    L = [("Held-out test: bottles placed, starts no method was tuned on", (30, True), 64, PAPER)]
    names = {"plain": "undisturbed", "coaster moved": "coaster moved", "bottle moved": "bottle moved", "bottle pulled": "bottle pulled"}
    for k, tr in enumerate(rounds[0]):
        o = C.get(tr.meta["method"])
        if o:
            L.append((tr.meta["title"], (24, True), 40, COLORS[k]))
            L.append(("     ".join(f"{names[n]} {r['successes']}/{r['n']}" for n, r in o["tests"].items()), (22, False), 44, PAPER))
    return L + [("The three rounds shown use tuning starts 3, 7 and 8. Simulation: MuJoCo.", (19, False), 60, DIM)]


def load(d):
    F = {p.stem: p for p in Path(d).glob("*.npz")}
    names = [n for n in ORDER if n in F]
    names += [n for n in sorted(F) if n not in names]
    if "ppo" not in F and "skills" in F:                                # without a PPO recording the skill controller takes its place
        names.remove("skills"); names.insert(1, "skills")
    assert len(names) >= 4, f"{d}: need 4 recordings, found {names}"
    return [Track(F[n]) for n in names[:4]]


def draw(film, rounds, item):
    n, t, v, card = item
    kind = rounds[n][0].meta["disturb"]
    im = film.frame(rounds[n], t, LABEL[kind].format(n=n + 1), v)
    if card == "title":
        im = film.card(im, [("One task, four ways to decide", (54, True), 90, PAPER),
                            ("Pick up a bottle by touch and stand it on the coaster", (26, False), 52, (206, 214, 222)),
                            ("Same arm (OpenArm v2), same hand (Wuji Hand 2), same touch sensors, same start", (22, False), 44, DIM), ("", (22, False), 24, DIM)]
                       + [(f"{tr.meta['title']}: {SUBS.get(tr.meta['method'], '')}", (26, False), 46, COLORS[k]) for k, tr in enumerate(rounds[n])])
    elif card == "end":
        im = film.card(im, end_lines(rounds))
    return im


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def encoder(out, fps):
    return subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                             "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)


def join(parts, out):
    lst = out.with_suffix(".txt"); lst.write_text("".join(f"file '{q.name}'\n" for q in parts))
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    for q in (*parts, lst): q.unlink()


def endcard(out, rounds, fps, speed):
    T = timeline(rounds, fps, speed); n = int(END_S * fps)
    body, tail = out.with_suffix(".body.mp4"), out.with_suffix(".tail.mp4")
    subprocess.run([ffmpeg(), "-y", "-loglevel", "error", "-i", str(out), "-c", "copy", "-frames:v", str(len(T) - n), str(body)], check=True)
    buf, p = draw(Film(rounds), rounds, T[-1]).tobytes(), encoder(tail, fps)
    for _ in range(n): p.stdin.write(buf)
    p.stdin.close(); assert p.wait() == 0
    join([body, tail], out)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("record"); p.add_argument("dir"); p.add_argument("seed", type=int); p.add_argument("--disturb", default="none")
    p.add_argument("--methods", nargs="+", default=["imitation", "ppo", "mpc", "agentic"])
    p = sub.add_parser("video"); p.add_argument("out"); p.add_argument("dirs", nargs="+"); p.add_argument("--fps", type=int, default=25)
    p.add_argument("--speed", type=float, default=.5); p.add_argument("--workers", type=int, default=1); p.add_argument("--part", type=int, default=-1)
    p = sub.add_parser("endcard"); p.add_argument("out"); p.add_argument("dirs", nargs="+"); p.add_argument("--fps", type=int, default=25)
    p.add_argument("--speed", type=float, default=.5)
    p = sub.add_parser("still"); p.add_argument("out"); p.add_argument("dirs", nargs="+"); p.add_argument("--at", type=float, default=2.0); p.add_argument("--card")
    A = ap.parse_args()
    if A.cmd == "record":
        from evaluate import METHODS
        for n in A.methods:
            i = record(METHODS[n], A.seed, Path(A.dir) / f"{n}.npz", method=n, disturb=A.disturb)
            print(n, "success" if i["success"] else "FAIL", f"t={i['t']:.1f}", flush=True)
        return
    rounds = [load(d) for d in A.dirs]
    if A.cmd == "still":
        draw(Film(rounds), rounds, (0, A.at, .5, A.card)).save(A.out)
        return
    if A.cmd == "endcard":
        endcard(Path(A.out), rounds, A.fps, A.speed)
        return
    T = timeline(rounds, A.fps, A.speed)
    out = Path(A.out); out.parent.mkdir(parents=True, exist_ok=True)
    if A.part < 0:                                                      # split over processes, then join the pieces
        ps = [subprocess.Popen([sys.executable, __file__, "video", A.out, *A.dirs, "--fps", str(A.fps), "--speed", str(A.speed),
                                "--workers", str(A.workers), "--part", str(i)]) for i in range(A.workers)]
        assert all([q.wait() == 0 for q in ps]), "a render process failed"
        join([out.with_suffix(f".{i}.mp4") for i in range(A.workers)], out)
        print(f"{out}: {len(T) / A.fps:.1f} s, {len(T)} frames")
        return
    n = len(T); mine = T[n * A.part // A.workers: n * (A.part + 1) // A.workers]
    film, last, buf = Film(rounds), None, None
    p = encoder(out.with_suffix(f".{A.part}.mp4"), A.fps)
    for i, it in enumerate(mine):
        if it != last:
            buf, last = draw(film, rounds, it).tobytes(), it
        p.stdin.write(buf)
        if i % 100 == 0:
            print(f"part {A.part}: {i}/{len(mine)}", flush=True)
    p.stdin.close(); assert p.wait() == 0


if __name__ == "__main__":
    main()
