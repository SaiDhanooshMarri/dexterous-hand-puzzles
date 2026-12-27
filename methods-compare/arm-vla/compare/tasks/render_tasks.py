"""Films of the task comparison: five stations side by side, one per method, in the style of ../render_compare.py.

    python render_tasks.py record insert rec/insert/none 3 --test none --methods im_s0 ppo_s0 mpc planner planner_sk_s0
    python render_tasks.py still OUT.png rec/insert/none --at 5
    python render_tasks.py video OUT.mp4 rec/insert/none rec/insert/block ... --workers 4 --end rec/insert/end.json

The film replays recorded states without physics, so it cannot change a result. Every recorded episode is one of the tuning
starts fixed before the final test. Concepts used: picture-in-picture close-ups; see ../render_compare.py for models and scene.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import render_compare as V                                                    # noqa: E402
import station as S                                                          # noqa: E402
from registry import TASKS as TASKS_                                          # noqa: E402

N = 5
V.COLORS = [(232, 146, 52), (72, 150, 232), (170, 112, 224), (52, 178, 122), (226, 92, 128)]
GROUPS = (1, 2, 3, 4, 5)
W, H, MAIN, CARD_Y, CARD_H, ZOOM = 1920, 1080, (0, 74, 1920, 470), 556, 332, (236, 262)
TITLES = dict(im="Imitation", ppo="PPO from demonstrations", mpc="Model predictive control", planner="Rule-based planner", planner_sk="Planner + learned skills")
SUBS = dict(im="one network, cloned from demonstrations + DAgger", ppo="one network, cloned first, then trial and error", mpc="simulates ahead, no training",
            planner="rules choose, check and retry hand-written motions", planner_sk="the same rules, the motions are trained networks")
BOX, CYL = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
F = V._font


def kind(method):
    return next(k for k in ("planner_sk", "planner", "mpc", "ppo", "im") if method.startswith(k))


# ================================================================ tasks: how to make them, what to record, how to draw them
class Insert:
    title = "Task: find the hole by touch"
    line = "Pick up a plug and push it into a hole that is 1.5 mm wider on each side. The reported position is up to 3 mm wrong."
    chips = dict(block="block moving", blind="block knocked, report is now wrong", pull="8 N pull")
    names = dict(none="nothing goes wrong", block="the block slides during the carry", blind="the block is knocked and nobody is told", pull="the plug is pulled down in the hand")
    done, nq = "Inserted", 34

    @staticmethod
    def extra(t):
        return np.r_[t.hole_xy, t.hole_yaw, t.err]

    @staticmethod
    def draw(s, prefix, k, group):
        """plug on the station's free body, block as a mocap body"""
        import insert as I
        b = s.body(prefix + "bottle")
        kw = dict(contype=0, conaffinity=0, mass=0, group=group)
        top, low = S.BOTTLE_H / 2, -S.BOTTLE_H / 2 + I.PEG_L
        b.add_geom(type=BOX, size=[I.PEG, I.PEG, I.PEG_L / 2], pos=[0, 0, -S.BOTTLE_H / 2 + I.PEG_L / 2], material="brass", **kw)
        b.add_geom(type=CYL, size=[S.BOTTLE_R, (top - low) / 2 - .003, 0], pos=[0, 0, (top + low) / 2], material=f"accent{k}", **kw)
        for z in (low + .003, top - .003):
            b.add_geom(type=CYL, size=[S.BOTTLE_R - .0012, .003, 0], pos=[0, 0, z], material="black", **kw)
        c = s.worldbody.add_body(name=f"extra{k}", mocap=True, pos=[0, 0, -5])
        a = I.PEG + I.GAP
        w = (I.BLOCK_W - a) / 2
        for p, h in (((a + w, 0), (w, I.BLOCK_W)), ((-a - w, 0), (w, I.BLOCK_W)), ((0, a + w), (a, w)), ((0, -a - w), (a, w))):
            c.add_geom(type=BOX, size=[*h, I.BLOCK_H / 2], pos=[*p, I.BLOCK_H / 2], material="blockm", **kw)
        c.add_geom(type=BOX, size=[a, a, .0005], pos=[0, 0, .0006], material="black", **kw)

    @staticmethod
    def place(d, mocap, x, off):
        d.mocap_pos[mocap] = [x[0] + off[0], x[1] + off[1], S.TABLE_Z + V.LIFT]
        d.mocap_quat[mocap] = [np.cos(x[2] / 2), 0, 0, np.sin(x[2] / 2)]

    @staticmethod
    def inset(dr, box, q, x, col):
        """plan view of the last millimetres: true hole, reported hole and the lower face of the peg, 6 px per mm"""
        import insert as I
        X, Y, w, h = box
        cx, cy, K = X + w / 2, Y + h / 2, 2900.0
        dr.rounded_rectangle([X, Y, X + w, Y + h], 6, fill=(52, 58, 68))

        def square(p, yaw, r, **kw):
            c, s = np.cos(yaw), np.sin(yaw)
            P = [(cx - K * (p[1] + s * u + c * v), cy - K * (p[0] + c * u - s * v)) for u, v in ((-r, -r), (r, -r), (r, r), (-r, r))]
            P = [(float(np.clip(a, X, X + w)), float(np.clip(b, Y, Y + h))) for a, b in P]
            dr.polygon(P, **kw)
        square((0, 0), x[2], I.PEG + I.GAP, fill=(12, 15, 20))
        square(x[3:5], x[2] + x[5], I.PEG + I.GAP, outline=(250, 206, 80), width=2)
        w_, a, b, c = q[30:34]
        up = np.array([2 * (a * c + w_ * b), 2 * (b * c - w_ * a), 1 - 2 * (a * a + b * b)])
        e = q[27:30] - up * S.BOTTLE_H / 2
        if np.linalg.norm(e[:2] - x[:2]) < 0.045:
            square(e[:2] - x[:2], np.arctan2(2 * (a * b + w_ * c), 1 - 2 * (b * b + c * c)), I.PEG, outline=col, width=4)


class Stack:
    title = "Task: stack three cups"
    line = "Put two cups on top of a third, one after the other, and let go without knocking the tower over."
    chips = dict(base="base cup moving", cup="next cup moving", pull="8 N pull")
    names = dict(none="nothing goes wrong", base="the base cup slides during the first carry", cup="the second cup slides away", pull="the second cup is pulled down in the hand")
    done, nq = "Tower stands", 48
    lookat = (.22, .055, .84)                                                # close view: how far it follows the cup in y, extra height, distance

    @staticmethod
    def extra(t):
        return np.r_[t.act_i, t.stage]

    @staticmethod
    def draw(s, prefix, k, group):
        import stack as C
        kw = dict(contype=0, conaffinity=0, mass=0, group=group)
        for n, mat in zip(C.CUPS, (f"accent{k}", f"accent{k}", "blockm")):
            b = s.body(prefix + n)
            lo, hi = -C.GRIP, C.CUP_H - C.GRIP
            b.add_geom(type=CYL, size=[S.BOTTLE_R, (hi - lo) / 2 - .0045, 0], pos=[0, 0, (hi + lo) / 2 + .001], material=mat, **kw)
            b.add_geom(type=CYL, size=[S.BOTTLE_R + .0012, .003, 0], pos=[0, 0, hi - .003], material="white", **kw)
            b.add_geom(type=CYL, size=[S.BOTTLE_R - .004, .0022, 0], pos=[0, 0, lo + .0022], material="black", **kw)
        s.worldbody.add_body(name=f"extra{k}", mocap=True, pos=[0, 0, -5])

    @staticmethod
    def place(d, mocap, x, off):
        pass

    @staticmethod
    def inset(dr, box, q, x, col):
        """plan view of the tower: base cup, cup 1, cup 2 and the 10 mm that are allowed, 1.45 px per mm"""
        X, Y, w, h = box
        dr.rounded_rectangle([X, Y, X + w, Y + h], 6, fill=(12, 15, 20))
        cx, cy, K = X + w / 2, Y + h / 2, 1450.0
        base = q[41:43]

        def ring(p, r, **kw):
            u, v = cx - K * (p[1] - base[1]), cy - K * (p[0] - base[0])
            if X + r * K < u < X + w - r * K and Y + r * K < v < Y + h - r * K:
                dr.ellipse([u - r * K, v - r * K, u + r * K, v + r * K], **kw)
        ring(base, S.BOTTLE_R, fill=(90, 96, 106))
        ring(base, .010, outline=(250, 206, 80), width=2)
        for a in (27, 34):
            ring(q[a:a + 2], S.BOTTLE_R, outline=col, width=3)
            ring(q[a:a + 2], .003, fill=col)


class Pour:
    title = "Task: pour a wanted amount"
    line = "Pick up a jug with an unknown filling, pour the wanted amount into the cup within 10 ml, put the jug back. The water is a flow model."
    chips = dict(cup="cup moving", more="30 ml more are wanted", pull="4 N pull")
    names = dict(none="nothing goes wrong", cup="the cup slides away during the pour", more="more water is wanted while pouring", pull="the jug is pulled down in the hand")
    done, nq = "Poured", 34
    BEADS = 12                                                               # capsules that draw the stream

    @staticmethod
    def extra(t):
        return np.r_[t.goal, t.V, t.q, t.got, t.want, t.spilled]

    @staticmethod
    def draw(s, prefix, k, group):
        import pour as P
        kw = dict(contype=0, conaffinity=0, mass=0, group=group)
        b, h, r = s.body(prefix + "bottle"), S.BOTTLE_H / 2, S.BOTTLE_R
        n = 20
        for i in range(n):                                                   # open jug: a ring of staves with a coloured band
            a = 2 * np.pi * i / n
            q = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
            b.add_geom(type=BOX, size=[.0011, np.pi * r / n * 1.05, h - .001], pos=[(r - .0011) * np.cos(a), (r - .0011) * np.sin(a), .001], quat=q, material="glass", **kw)
            b.add_geom(type=BOX, size=[.0014, np.pi * r / n * 1.06, .006], pos=[(r - .0011) * np.cos(a), (r - .0011) * np.sin(a), h - .007], quat=q, material=f"accent{k}", **kw)
        b.add_geom(type=CYL, size=[r - .001, .003, 0], pos=[0, 0, -h + .003], material=f"accent{k}", **kw)
        c = s.worldbody.add_body(name=f"extra{k}", mocap=True, pos=[0, 0, -5])
        for i in range(n):
            a = 2 * np.pi * i / n
            c.add_geom(type=BOX, size=[.0018, np.pi * P.CUP_R / n * 1.05, P.CUP_H / 2], pos=[(P.CUP_R - .0018) * np.cos(a), (P.CUP_R - .0018) * np.sin(a), P.CUP_H / 2], quat=[np.cos(a / 2), 0, 0, np.sin(a / 2)], material="glass", **kw)
        c.add_geom(type=CYL, size=[P.CUP_R - .001, .002, 0], pos=[0, 0, .002], material="white", **kw)
        for name in ("level", *[f"drop{i}" for i in range(Pour.BEADS)], *[f"slab{i}" for i in range(14)]):
            m = s.worldbody.add_body(name=f"{name}_{k}", mocap=True, pos=[0, 0, -5])
            m.add_geom(name=f"{name}_{k}", type=CYL if name[0] in "ls" else mujoco.mjtGeom.mjGEOM_CAPSULE, size=[P.CUP_IN - .001, .001, 0] if name[0] == "l" else [P.R_IN, .0058, 0] if name[0] == "s" else [.004, .006, 0], material="water", **kw)

    @staticmethod
    def place(d, mocap, x, off):
        d.mocap_pos[mocap] = [x[0] + off[0], x[1] + off[1], S.TABLE_Z + V.LIFT]

    @staticmethod
    def fluid(m, d, k, q, x, off):
        """level in the cup, stream, and the water in the jug as slices cut by the level surface"""
        import pour as P
        up3 = np.array([off[0], off[1], V.LIFT])
        put = lambda n, p, quat=(1, 0, 0, 0): (d.mocap_pos.__setitem__(m.body(f"{n}_{k}").mocapid[0], p), d.mocap_quat.__setitem__(m.body(f"{n}_{k}").mocapid[0], quat))
        lev = max(x[4], 0) * 1e-6 / (np.pi * P.CUP_IN ** 2)
        g = m.geom(f"level_{k}").id
        m.geom_size[g, 1] = max(lev / 2, 1e-4)
        put("level", np.array([x[0], x[1], S.TABLE_Z + .004 + lev / 2]) + up3 if lev > 2e-4 else [0, 0, -5])
        R = np.zeros(9); mujoco.mju_quat2Mat(R, q[30:34]); R = R.reshape(3, 3); b = q[27:30]
        th, u = P.lean(R); lip, land = P.lip(b, R, th, u)
        # stream
        w = float(np.clip(np.sqrt(max(x[3], 0) / 45) * .0048, 0, .007))
        z1 = S.TABLE_Z + max(.006, lev + .004) if np.linalg.norm(land - x[:2]) < P.CUP_IN else S.TABLE_Z + .002
        T = np.sqrt(max(2 * (lip[2] - z1) / 9.81, 1e-4)); at = lambda s: lip + np.array([*(u[:2] * P.V_JET * s), -4.905 * s * s])
        for i in range(Pour.BEADS):
            if w < .0012:
                put(f"drop{i}", [0, 0, -5]); continue
            a, c = at(T * i / Pour.BEADS), at(T * (i + 1) / Pour.BEADS)
            quat = np.zeros(4); mujoco.mju_quatZ2Vec(quat, (c - a) / np.linalg.norm(c - a))
            m.geom_size[m.geom(f"drop{i}_{k}").id, :2] = [w * (1 - .35 * i / Pour.BEADS), np.linalg.norm(c - a) / 2]
            put(f"drop{i}", (a + c) / 2 + up3, quat)
        # jug: slices across its axis, each cut by the level plane; drawn as shifted, smaller discs
        lo, hi = -.12, .12
        e = np.cross(np.cross(R[:, 2], [0, 0, 1.0]), R[:, 2]); ne = np.linalg.norm(e); e = e / ne if ne > 1e-6 else np.array([1.0, 0, 0])
        zs = (np.arange(14) + .5) / 14 * P.H_IN - S.BOTTLE_H / 2 + .006
        def chord(c):                                                        # height of the surface across each slice, in units along e
            return np.clip((c - zs * R[2, 2]) / max(ne, 1e-3), -P.R_IN, P.R_IN)
        area = lambda s: P.R_IN ** 2 * (np.arccos(-s / P.R_IN) + s / P.R_IN * np.sqrt(np.maximum(1 - (s / P.R_IN) ** 2, 0)))
        for _ in range(24):
            c = (lo + hi) / 2
            lo, hi = (c, hi) if area(chord(c)).sum() * P.H_IN / 14 * 1e6 < x[2] else (lo, c)
        s = chord(c)
        quat = np.zeros(4); mujoco.mju_mat2Quat(quat, R.ravel())
        for i in range(14):
            r = (s[i] + P.R_IN) / 2
            m.geom_size[m.geom(f"slab{i}_{k}").id, 0] = max(r, 1e-4)
            put(f"slab{i}", b + R[:, 2] * zs[i] + e * (s[i] - P.R_IN) / 2 + up3 if r > .002 else [0, 0, -5], quat)

    @staticmethod
    def inset(dr, box, q, x, col):
        """amount in the cup against the wanted band"""
        X, Y, w, h = box
        dr.rounded_rectangle([X, Y, X + w, Y + h], 6, fill=(12, 15, 20))
        y = lambda ml: Y + h - 20 - (h - 34) * np.clip(ml, 0, 180) / 180
        dr.rectangle([X + 12, y(x[5] + 10), X + 52, y(x[5] - 10)], fill=(84, 74, 34))
        dr.rectangle([X + 18, y(x[4]), X + 46, y(0)], fill=col)
        dr.line([X + 8, y(x[5]), X + 56, y(x[5])], fill=(250, 206, 80), width=2)
        dr.text((X + 82, Y + 24), f"{x[4]:.0f}", font=F(20, True), fill=V.PAPER, anchor="mm")
        dr.text((X + 82, Y + 46), f"of {x[5]:.0f}", font=F(15), fill=(250, 206, 80), anchor="mm")
        dr.text((X + 82, Y + 64), "ml", font=F(14), fill=V.DIM, anchor="mm")
        if x[6] > 1:
            dr.text((X + w / 2, Y + h - 9), f"spilled {x[6]:.0f} ml", font=F(13), fill=V.BAD, anchor="mm")


TASKS = dict(insert=Insert, stack=Stack, pour=Pour)


# ================================================================ recording
def record(task, out, seed, test, methods):
    import warnings; warnings.filterwarnings("ignore")
    from task import DT
    A = TASKS[task]
    from test_methods import make
    Path(out).mkdir(parents=True, exist_ok=True)
    for name in methods:
        if (Path(out) / f"{kind(name)}.npz").exists():                       # already recorded before a stop
            continue
        E = TASKS_[task]; t = E.task()
        t.reset(seed)
        act, pl = make(task, name, t, seed)
        ev, done, o = E.events(t, test, seed), False, t.obs()
        R = dict(t=[], qpos=[], extra=[], touch=[], event=[])

        def snap(e=0.0):
            for k, v in (("t", t.k * DT), ("qpos", t.d.qpos.copy()), ("extra", A.extra(t)), ("touch", t.contacts()), ("event", e)):
                R[k].append(v)
        snap()
        while not done:
            a, before = act(o), ev.applied
            ev()
            o, done, i = t.step(a)
            snap(float(ev.applied > before))
        for _ in range(25):                                                  # one more second with the last command held
            mujoco.mj_step(t.m, t.d, 10); t.k += 1; snap()
        meta = dict(task=task, method=name, test=test, seed=seed, success=bool(i["success"]), fell=bool(i["fell"]), end=float(i["t"]), log=pl.log if pl else [])
        np.savez_compressed(Path(out) / f"{kind(name)}.npz", meta=json.dumps(meta), **{k: np.asarray(v, float) for k, v in R.items()})
        print(name, test, seed, "success" if meta["success"] else "FAIL", f"t={meta['end']:.1f} event={ev.applied:.2f}", flush=True)


class Track:
    def __init__(self, f):
        z = np.load(f)
        self.t, self.q, self.x, self.f, self.e, self.meta = z["t"], z["qpos"], z["extra"], z["touch"], z["event"], json.loads(str(z["meta"]))
        self.end = self.meta["end"]
        self.f = np.stack([np.convolve(np.pad(c, 1, "edge"), [.25, .5, .25], "valid") for c in self.f.T], 1)
        self.quats = [i for i in range(30, self.q.shape[1], 7)]               # every free object after the 27 robot joints

    def at(self, t):
        x = np.clip(t, 0, self.t[-1]) / (self.t[1] - self.t[0]); i = min(int(x), len(self.t) - 2); w = x - i
        q0, q1 = self.q[i], self.q[i + 1].copy()
        for a in self.quats:
            if q0[a:a + 4] @ q1[a:a + 4] < 0:
                q1[a:a + 4] *= -1
        q = (1 - w) * q0 + w * q1
        for a in self.quats:
            q[a:a + 4] /= np.linalg.norm(q[a:a + 4])
        return q, (1 - w) * self.x[i] + w * self.x[i + 1], (1 - w) * self.f[i] + w * self.f[i + 1], bool(self.e[max(i - 2, 0):i + 8].any())


# ================================================================ scene
def build(task, station_spec):
    s = mujoco.MjSpec(); s.compiler.degree = False
    s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[.86, .89, .93], rgb2=[.97, .96, .94], width=256, height=1536)
    M = V._mat
    M(s, "floor", "floor_epoxy", (1, 1), spec=.3, shin=.6, refl=.08)
    M(s, "wall", "wall_warm", (2, 2), spec=.03); M(s, "sage", "wall_sage", (2, 2), spec=.03)
    M(s, "peg", "pegboard", (1.6, 1.6), spec=.05); M(s, "shelf", "shelf_wood", (.8, .8), spec=.25); M(s, "top", "bench_top", (2.4, 2.4), spec=.22, shin=.45, refl=.04)
    for n, c, sp in (("white", (.94, .93, .90), .2), ("black", (.10, .10, .11), .4), ("ink", (.13, .14, .17), .5), ("red", (.70, .15, .12), .5), ("blue", (.16, .32, .60), .5), ("metal", (.70, .71, .74), .9),
                     ("tape", (.20, .20, .22), .3), ("boxb", (.20, .36, .56), .3), ("boxg", (.42, .44, .48), .3), ("card", (.70, .55, .38), .05), ("case", (.30, .32, .35), .4), ("tray", (.24, .28, .33), .3),
                     ("yellow", (.92, .74, .16), .1), ("brass", (.86, .66, .28), .8), ("blockm", (.62, .65, .70), .5)):
        M(s, n, rgba=(*c, 1), spec=sp, shin=.6)
    M(s, "glass", rgba=(.80, .90, .95, .22), spec=.9, shin=.9); M(s, "water", rgba=(.25, .58, .92, .85), spec=.8, shin=.9)
    M(s, "jar", rgba=(.72, .82, .86, .55), spec=.8, shin=.9)
    for k, c in enumerate(V.COLORS):
        M(s, f"accent{k}", rgba=(*(np.array(c) / 255), 1), spec=.3, emis=.18)
    V._workshop(s)
    for k in range(N):
        yc = (k - (N - 1) / 2) * V.PITCH
        V._bench(s, yc, k)
        st = station_spec()
        for L in (list(st.lights), list(st.actuators), list(st.sensors)):
            for x in L: st.delete(x)
        for b in list(st.bodies):
            if b.name in ("block", "cup") or b.name.startswith("fix_"):
                st.delete(b)
        for g in list(st.geoms):
            if g.group == 3 or g.type == mujoco.mjtGeom.mjGEOM_PLANE or g.name in ("bench", "coaster", "peg", "handle", "jug") or g.name.startswith(("obj_", "bottle_", "foot", "rim")):
                st.delete(g)
        for g in st.geoms:
            g.group = GROUPS[k]
        for b in st.bodies:
            if b.name in ("bottle",) or b.name.startswith("free_"):
                b.mass, b.inertia, b.explicitinertial = .25, [1e-3] * 3, True
        s.attach(st, prefix=f"s{k}_", frame=s.worldbody.add_frame(pos=[0, yc + .20, V.LIFT]))
        task.draw(s, f"s{k}_", k, GROUPS[k])
    D = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    for n, p, dr, c, sp, sh in (("key", [1.6, -1.2, 3.2], [-.85, .42, -1], [.60, .58, .54], .25, True), ("fill", [2.5, 1.5, 2.0], [-1, -.35, -.45], [.26, .27, .30], .06, False), ("rim", [-1, 0, 3.0], [.5, 0, -1], [.14, .14, .16], .1, False)):
        s.worldbody.add_light(name=n, type=D, pos=p, dir=dr, diffuse=c, specular=[sp] * 3, castshadow=sh)
    dist, el, look = 8.0, np.radians(15), np.array([.30, 0, 1.04])
    s.worldbody.add_camera(name="wide", pos=look + dist * np.array([np.cos(el), 0, np.sin(el)]), xyaxes=[0, 1, 0, -np.sin(el), 0, np.cos(el)],
                           fovy=float(np.degrees(2 * np.arctan(V.PITCH / (W / N - 1) * MAIN[3] / 2 / dist))))
    g = s.visual
    g.global_.fovy, g.global_.offwidth, g.global_.offheight = 24, W, H
    g.quality.shadowsize, g.quality.offsamples = 4096, 4
    g.headlight.ambient, g.headlight.diffuse, g.headlight.specular = [.30] * 3, [.08] * 3, [0] * 3
    s.stat.extent, s.stat.center = 2.4, [.2, 0, .9]
    g.map.znear, g.map.zfar, g.map.shadowclip = .01, 20, 1.0
    return V._thin(s.compile())


class Film:
    def __init__(self, task):
        self.A = A = TASKS[task]
        from importlib import import_module
        self.m = m = build(A, import_module(task).build_spec); self.d = mujoco.MjData(m)
        self.adr = [m.jnt_qposadr[[i for i in range(m.njnt) if m.joint(i).name.startswith(f"s{k}_")][0]] for k in range(N)]
        self.mocap = [m.body(f"extra{k}").mocapid[0] for k in range(N)]
        self.pads = [[m.site(f"s{k}_r_{n}_touch").id for n in S.FINGERS] for k in range(N)]
        self.wide, self.zoom = mujoco.Renderer(m, MAIN[3], MAIN[2]), mujoco.Renderer(m, ZOOM[1], ZOOM[0])
        self.opt = mujoco.MjvOption(); self.opt.geomgroup[:] = 1; self.opt.sitegroup[:] = 0; self.opt.sitegroup[4] = 1
        self.near = []
        for g in GROUPS:
            o = mujoco.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[[0, g]] = 1; o.sitegroup[:] = 0; o.sitegroup[4] = 1; self.near.append(o)
        for i in range(m.nsite):
            m.site_rgba[i, 3] = 0
        for p in self.pads:
            m.site_size[p, 0] = .0095

    def frame(self, T, t, n, speed):
        A, m, d = self.A, self.m, self.d
        P = []
        for k, tr in enumerate(T):
            q, x, f, ev = tr.at(t)
            yc = (k - (N - 1) / 2) * V.PITCH + .20
            w = q.copy()
            for a in range(27, len(q), 7):
                w[a:a + 3] += [0, yc, V.LIFT]
            d.qpos[self.adr[k]:self.adr[k] + len(w)] = w
            A.place(d, self.mocap[k], x, (0, yc))
            if A is Pour:
                A.fluid(m, d, k, q, x, (0, yc))
            for i, sid in enumerate(self.pads[k]):
                m.site_rgba[sid] = [.25, .95, .50, .62 * min(1, f[i] / 2) if f[i] > .1 else 0]
            P.append((q, w, x, f, ev))
        mujoco.mj_forward(m, d)
        im = Image.new("RGB", (W, H), V.INK); dr = ImageDraw.Draw(im)
        self.wide.update_scene(d, "wide", self.opt); im.paste(Image.fromarray(self.wide.render()), MAIN[:2])
        test = T[0].meta["test"]
        dr.text((22, 36), A.title, font=F(30, True), fill=V.PAPER, anchor="lm")
        dr.text((W / 2 + 60, 36), f"Round {n + 1}: {A.names[test]}", font=F(22), fill=(206, 214, 222), anchor="mm")
        dr.text((W - 22, 36), f"{t:4.1f} s    playback {speed:g}x", font=F(22), fill=V.DIM, anchor="rm")
        cw, gap = 370, 11.5
        for k, tr in enumerate(T):
            x0, c, M = 12 + k * (cw + gap), V.COLORS[k], tr.meta
            y, (q, w, x, f, ev) = CARD_Y, P[k]
            dr.rounded_rectangle([x0, y, x0 + cw, y + CARD_H], 10, fill=(30, 36, 44)); dr.rounded_rectangle([x0, y, x0 + cw, y + 6], 3, fill=c)
            dr.text((x0 + 14, y + 27), TITLES[kind(M["method"])], font=F(20, True), fill=V.PAPER, anchor="lm")
            zx, zy = int(x0 + 6), y + 50
            b = w[27 + 7 * int(round(x[0])):][:3] if A is Stack else w[27:30]
            cam = mujoco.MjvCamera(); cam.lookat[:] = [.18 + b[0] * .5, b[1] - .01, max(S.TABLE_Z + V.LIFT + .07, b[2] - .015)]
            cam.distance, cam.azimuth, cam.elevation = .84, 208, -20
            self.zoom.update_scene(d, cam, self.near[k]); im.paste(Image.fromarray(self.zoom.render()), (zx, zy))
            bx, by, bh = zx + ZOOM[0] + 10, zy + 108, 74
            dr.text((bx, zy + 8), "Force (N)", font=F(14), fill=V.DIM, anchor="lm")
            for i, (nm, v) in enumerate(zip(("Th", "In", "Mi", "Ri", "Li"), f[:5])):
                X = bx + i * 22
                dr.rounded_rectangle([X, by - bh, X + 15, by], 4, fill=V.MUTE)
                if v > .1:
                    dr.rounded_rectangle([X, by - max(6, bh * min(v, 8) / 8), X + 15, by], 4, fill=c)
                dr.text((X + 8, by + 12), nm, font=F(13), fill=V.DIM, anchor="mm")
            A.inset(dr, (bx, by + 26, 107, 107), q, x, c)
            end, good = t >= tr.end - 1e-6, M["success"]
            dr.text((x0 + cw - 14, y + 27), (f"{A.done}, {tr.end:.1f} s" if good else "Dropped" if M["fell"] else "Out of time") if end else "", font=F(16, True), fill=V.OK if good else V.BAD, anchor="rm") if cw - dr.textlength(TITLES[kind(M["method"])], font=F(20, True)) > 150 else None
            if end:
                dr.rounded_rectangle([zx + 8, zy + ZOOM[1] - 36, zx + 150, zy + ZOOM[1] - 8], 8, fill=V.OK if good else V.BAD)
                dr.text((zx + 79, zy + ZOOM[1] - 22), f"{A.done}, {tr.end:.1f} s" if good else "Dropped" if M["fell"] else "Out of time", font=F(16, True), fill="white", anchor="mm")
            if ev:
                dr.rounded_rectangle([x0 + 8, y - 40, x0 + cw - 8, y - 10], 8, fill=(250, 206, 80)); dr.text((x0 + cw / 2, y - 25), A.chips[test], font=F(18, True), fill=(30, 24, 8), anchor="mm")
        self.caption(dr, T, t)
        return im

    def caption(self, dr, T, t):
        """last decision of the two planners"""
        y0, hh = CARD_Y + CARD_H + 10, 84
        for k, tr in enumerate(T):
            L = [e for e in tr.meta["log"] if e["t"] <= t + 1e-6]
            if not L:
                continue
            e, c = L[-1], V.COLORS[k]
            dr.rounded_rectangle([12, y0, W - 12, y0 + hh - 6], 10, fill=(30, 36, 44)); dr.rounded_rectangle([12, y0, 18, y0 + hh - 6], 3, fill=c)
            dr.text((34, y0 + 25), TITLES[kind(tr.meta["method"])], font=F(18, True), fill=c, anchor="lm")
            dr.text((34, y0 + 52), f"decision {len(L)}", font=F(15), fill=V.DIM, anchor="lm")
            dr.text((330, y0 + 25), f"{e['t']:.1f} s   sees: {e['sees']}", font=F(18), fill=(206, 214, 222), anchor="lm")
            name = e["skill"].replace("_", " ").upper()
            dr.text((330, y0 + 53), name, font=F(21, True), fill=V.PAPER, anchor="lm")
            dr.text((330 + dr.textlength(name, font=F(21, True)) + 14, y0 + 53), e["reason"], font=F(20), fill=V.PAPER, anchor="lm")
            if len(L) > 1:
                p = L[-2]; dr.text((W - 34, y0 + 25), f"last: {p['skill'].replace('_', ' ')}, {p['result']}", font=F(17, True), fill=V.BAD if p["ok"] is False else V.OK, anchor="rm")
            y0 += hh


def card(im, lines):
    im = Image.blend(im, Image.new("RGB", (W, H), (12, 16, 22)), .84); dr = ImageDraw.Draw(im)
    tall = sum(l[2] for l in lines); y = H / 2 - tall / 2
    dr.rounded_rectangle([W / 2 - 700, y - 34, W / 2 + 700, y + tall + 34], 16, fill=(20, 25, 32), outline=(52, 60, 72), width=2)
    for txt, f, h, col in lines:
        y += h / 2; dr.text((W / 2, y), txt, font=F(*f), fill=col, anchor="mm"); y += h / 2
    return im


def draw(film, rounds, item, end):
    n, t, v, c = item
    im, A = film.frame(rounds[n], t, n, v), film.A
    if c == "title":
        im = card(im, [(A.title.replace("Task: ", "").capitalize(), (52, True), 88, V.PAPER), (A.line, (23, False), 46, (206, 214, 222)),
                       ("Same arm (OpenArm v2), same hand (Wuji Hand 2), same sensors, same start, five ways to decide", (21, False), 50, V.DIM)]
                  + [(f"{TITLES[kind(tr.meta['method'])]}: {SUBS[kind(tr.meta['method'])]}", (24, False), 44, V.COLORS[k]) for k, tr in enumerate(rounds[n])])
    elif c == "end":
        L = json.loads(Path(end).read_text()) if end else dict(head="", rows=[], foot=[])
        im = card(im, [(L["head"], (30, True), 66, V.PAPER)] + [x for k, (a, b) in enumerate(L["rows"]) for x in ((a, (23, True), 38, V.COLORS[k]), (b, (22, False), 46, V.PAPER))] + [(x, (18, False), 34, V.DIM) for x in L["foot"]])
    return im


def timeline(rounds, fps, speed):
    out = [(0, 0.0, speed, "title")] * int(4.5 * fps)
    for n, R in enumerate(rounds):
        ends, t = sorted(tr.end for tr in R), 0.0
        stop = ends[-1] + .8
        out += [(n, 0.0, speed, None)] * int(.8 * fps)
        while t < stop:
            v = speed * (3 if ends[-2] + .8 < t < ends[-1] - .5 else 1)
            t = min(t + v / fps, stop); out.append((n, t, v, None))
        out += [(n, stop, speed, None)] * int(1.2 * fps)
    return out + [(len(rounds) - 1, max(tr.end for tr in rounds[-1]) + .8, speed, "end")] * int(7 * fps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["record", "still", "video"]); ap.add_argument("a"); ap.add_argument("b", nargs="+")
    ap.add_argument("--test", default="none"); ap.add_argument("--methods", nargs="*"); ap.add_argument("--at", type=float, default=4.0); ap.add_argument("--card"); ap.add_argument("--end", default="")
    ap.add_argument("--fps", type=int, default=25); ap.add_argument("--speed", type=float, default=.75); ap.add_argument("--workers", type=int, default=1); ap.add_argument("--part", type=int, default=-1)
    A = ap.parse_args()
    if A.cmd == "record":
        record(A.a, A.b[0], int(A.b[1]), A.test, A.methods); raise SystemExit
    rounds = [[Track(Path(d) / f"{k}.npz") for k in ("im", "ppo", "mpc", "planner", "planner_sk")] for d in A.b]
    task = rounds[0][0].meta["task"]
    if A.cmd == "still":
        draw(Film(task), rounds, (0, A.at, A.speed, A.card), A.end).save(A.a); raise SystemExit
    L, out = timeline(rounds, A.fps, A.speed), Path(A.a)
    out.parent.mkdir(parents=True, exist_ok=True)
    if A.part < 0:
        ps = [subprocess.Popen([sys.executable, *sys.argv, "--part", str(i)]) for i in range(A.workers)]
        assert all([p.wait() == 0 for p in ps]), "a render process failed"
        V.join([out.with_suffix(f".{i}.mp4") for i in range(A.workers)], out)
        print(f"{out}: {len(L) / A.fps:.1f} s, {len(L)} frames"); raise SystemExit
    film, last = Film(task), None
    p = V.encoder(out.with_suffix(f".{A.part}.mp4"), A.fps)
    for i, it in enumerate(L[len(L) * A.part // A.workers: len(L) * (A.part + 1) // A.workers]):
        if it != last:
            buf, last = draw(film, rounds, it, A.end).tobytes(), it
        p.stdin.write(buf)
        if i % 100 == 0:
            print(f"part {A.part}: {i}", flush=True)
    p.stdin.close(); assert p.wait() == 0
