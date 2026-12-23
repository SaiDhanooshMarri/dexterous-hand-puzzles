# Concepts used: human precision grasps (Napier 1956; Feix et al. 2016), grip force scaled to the load with a safety
# margin and raised on slip (Johansson and Westling 1984), position-based particle dynamics (Mueller et al. 2007),
# Coulomb friction as a saturated spring with a dragged anchor (stick-slip "bristle" models, Dahl 1968).
"""BOTTLE: open a plastic water bottle and pour a glass of water. Two floating Wuji Hand 2 hands, SuperDex physics.

Scene (solids in SuperDex; MuJoCo only draws it, see render_bottle_pour.py):
  * a table, a 500 mL PET water bottle (6.5 cm diameter, 20.4 cm with the cap), an empty drinking glass
  * the screw cap is its own rigid body on a THREAD: two pivots on the cap axis hold it on the bottle's neck axis at the
    height pitch x turn angle (3 mm per turn, it rises as it turns), and a third, off-axis pivot whose force saturates
    gives the thread friction torque (a stick-slip spring whose anchor is dragged when it saturates). After 1.5 turns
    the thread lets go and the cap is free. The reaction torque goes back into the bottle (the holding hand feels it).
  * water: NOT SuperDex bodies (rigid spheres were 4x slower than real time at 200 particles and tunnelled through the
    thin glass wall, see BOTTLE_POUR_NOTES.md). It is our own position-based particle fluid (NumPy + a k-d tree):
    300-500 drops of 5 mm radius with non-overlap constraints, boundaries = the bottle's inner profile (moving with
    the bottle's SuperDex pose), the glass, the table. Its weight and centre of mass are applied back to the bottle as
    an external force, so the grip feels the water and the load drops as it is poured.
  * squeeze model of the thin PET wall: each fingertip's measured normal force on the bottle dents the wall locally
    (dent = F / K_WALL, a Gaussian patch around the contact); the dents shrink the inner profile the drops see, so a
    hard squeeze pushes water up the neck and out of an open bottle. Above F_CRUSH a finger buckles the wall
    (a permanent dent). The SuperDex body stays rigid: the coupling is force -> dent -> water (one way).

LEFT hand: fingertip grip on the bottle body (thumb tip on one side, index / middle / ring tips on the other; the
  palm stays off the bottle), holds it while the cap is unscrewed, lifts, carries it over the glass, tilts and pours.
  Grip force is regulated from the fingertip touch (tactile.py): see GripController (modes "reflex", "weak", "strong").
RIGHT hand: fingertip tripod (thumb, index, middle) on the cap from above, twists it ~90 deg, lets go, turns back and
  regrips (like a person), until the thread is free; then lifts the cap off and sets it down on the table.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))

from grasp_carry_env import DT, SUB, quat_to_R, smooth  # noqa: E402
from two_hand_wipe_env import LEFT_ASSET, RIGHT_ASSET, Hand, mat_to_quat, rot_blend, rot_x, rot_y, rot_z  # noqa: E402
from whiteboard_env import lathe_mesh  # noqa: E402

E = os.environ.get
TABLE_Z = 0.75
CDT = DT * SUB                                          # control step 0.05 s
# ---------------------------------------------------------------- bottle (z, r) [cm], z from the bottom
BOTTLE_OUT = [(0.0, 0.0), (0.0, 2.85), (0.35, 3.25), (13.6, 3.25), (14.8, 3.05), (16.2, 2.2), (17.3, 1.45),
              (17.6, 1.40), (18.9, 1.40), (18.9, 0.0)]
BOTTLE_IN = [(0.25, 3.19), (13.6, 3.19), (14.8, 2.99), (16.2, 2.14), (17.3, 1.10), (18.9, 1.10)]   # inner wall
Z_MOUTH = 0.189                                         # top of the neck (the mouth)
R_OUT = 0.0325
BOTTLE_SHELL_G = 22.0                                   # empty PET bottle [g]
BOTTLE_FRICTION = float(E("BP_BOTTLE_MU", 0.9))         # PET with condensation-free label; fingertip rubber
CAP_R, CAP_H = 0.0150, 0.0150
CAP_GAP = 0.0005                                        # cap bottom above the neck top when screwed on
CAP_MASS = 0.004
CAP_FRICTION = float(E("BP_CAP_MU", 1.3))               # knurled cap
PITCH = 0.003                                           # thread pitch [m / turn]
TURNS_FREE = 1.5
TAU_THREAD = float(E("BP_TAU", 0.035))                  # running thread friction torque [N m]
TAU_BREAK = float(E("BP_TAU_BREAK", 0.055))             # first 30 deg (break-away)
TH_K, TH_D = 2000.0, 2.0
STICK_MU = float(E("BP_STICK_MU", 0.5))                 # fingertip-on-PET static friction for the stick model
STICK_K, STICK_D = float(E("BP_STICK_K", 2000.0)), 40.0
STICK_KR, STICK_DR = 8.0, 0.12


def rotvec(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    a = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-6:
        return 0.5 * v
    return a / (2.0 * np.sin(a)) * v                                # thread pivots: stiffness [N/m], damping
SPIN_R = 0.010                                          # radius of the friction pivot
# ---------------------------------------------------------------- squeeze model of the PET wall
K_WALL = float(E("BP_KWALL", 3000.0))                   # local wall stiffness under a fingertip [N/m]
F_CRUSH = float(E("BP_FCRUSH", 25.0))                    # a fingertip force that buckles the wall [N]
DENT_CRUSH = 0.008                                      # permanent dent after buckling [m]
SIG_Z, SIG_PHI = 0.016, 0.45                            # dent patch size (height [m], azimuth [rad])
# ---------------------------------------------------------------- glass (z, r) [cm]
GLASS_OUT = [(0.0, 0.0), (0.0, 3.45), (10.0, 3.85), (10.0, 0.0)]
G_H, G_BASE, G_WALL = 0.100, 0.006, 0.0025
G_R0, G_R1 = 0.0345 - G_WALL, 0.0385 - G_WALL           # inner radius at the base / at the rim
GLASS_XY = np.array([float(x) for x in E("BP_GLASS", "0.47,-0.13").split(",")])
BOTTLE_XY = np.array([float(x) for x in E("BP_BOTTLE", "0.40,0.06").split(",")])
# ---------------------------------------------------------------- water particles
RP = float(E("BP_RP", 0.005))                           # drop radius [m]
V_DROP = float(E("BP_VDROP", 0.83e-6))                  # water volume one drop stands for [m^3] (calibrated, notes)
G_CAP_DROPS = int(E("BP_GCAP", 410))                    # drops that fill the glass to the rim (calibrated)
SUBSTEPS = 2                                            # particle steps per physics step (2.5 ms)
PBD_ITERS = 2
VISC = float(E("BP_VISC", 0.15))                     # velocity smoothing per pair per particle step
Q_MAX = float(E("BP_QMAX", 120.0))                    # air-limited outflow: drops per second (~100 mL/s)
V_GLUG = float(E("BP_VGLUG", 0.45))                   # exit speed limit of a glugging stream [m/s]
V_MAX = float(E("BP_VMAX", 1.2))                    # drops faster than this are slowed (PBD pressure would jet them)
TOUCH_N = 0.3
SLIP_DRIFT = float(E("BP_SLIP_DRIFT", 1.5))             # fingertip centre-of-pressure creep that counts as slip [mm]
SLIP_RATIO = float(E("BP_SLIP_RATIO", 0.80))            # shear / normal on a pad that counts as incipient slip
FSL = {"thumb": slice(0, 4), "index": slice(4, 8), "middle": slice(8, 12), "ring": slice(12, 16), "pinky": slice(16, 20)}
FI = {"thumb": 0, "index": 1, "middle": 2, "ring": 3, "pinky": 4}


def r_of(profile, z):
    zz = np.array([p[0] for p in profile]) / 100
    rr = np.array([p[1] for p in profile]) / 100
    return np.interp(z, zz, rr)


def bottle_mesh():
    return lathe_mesh(BOTTLE_OUT, n=24)


def cap_mesh():
    r, h = CAP_R * 100, CAP_H * 100
    return lathe_mesh([(0.0, 0.0), (0.0, r - 0.05), (0.05, r), (h - 0.1, r), (h, r - 0.15), (h, 0.0)], n=24)


def glass_mesh():
    return lathe_mesh(GLASS_OUT, n=24)


# ====================================================================== water
class Water:
    """Position-based particle water. x, v: (N, 3) world. inb: inside the bottle; the rest is free (falling, in the
    glass, or spilled on the table)."""

    def __init__(self, n, rng):
        self.n = n
        self.rng = rng
        self.x = np.zeros((n, 3))
        self.v = np.zeros((n, 3))
        self.inb = np.ones(n, bool)
        self.ing = np.zeros(n, bool)
        self.dents = []                                   # (z_local, phi_local, depth [m]) in the bottle frame
        self.cap_on = True
        self.left_mouth = np.zeros(n, bool)               # has left the bottle at least once

    def seed(self, pb, Rb):
        """Fill the bottle from the bottom on a jittered hexagonal-ish lattice."""
        pts = []
        z = 0.0025 + RP + 0.0002
        d = 2 * RP * 1.03                                 # square lattice, layers offset by half a cell
        layer = 0
        while len(pts) < self.n:
            rmax = r_of(BOTTLE_IN, z) - RP - 0.0003
            k = int(rmax / d) + 1
            off = 0.5 * d * (layer % 2)
            for i in range(-k, k + 1):
                for j in range(-k, k + 1):
                    x, y = i * d + off, j * d + off
                    if x * x + y * y <= rmax * rmax:
                        pts.append((x, y, z))
            z += d * 0.72                                 # offset layers nest: centre distance sqrt(2 (d/2)^2 + (0.72 d)^2) > d
            layer += 1
            if z > Z_MOUTH - RP:
                break
        pts = np.array(pts[:self.n])
        self.n = len(pts)
        pts[:, :2] += self.rng.normal(0, 0.0003, (self.n, 2))
        self.x = pb + pts @ Rb.T
        self.v = np.zeros((self.n, 3))
        self.inb = np.ones(self.n, bool)
        self.ing = np.zeros(self.n, bool)
        self.left_mouth = np.zeros(self.n, bool)

    # ---------------------------------------------------------------- boundaries
    def _bottle(self, x, pb, Rb, vb=None):
        loc = (x - pb) @ Rb                               # bottle frame
        rr = np.hypot(loc[:, 0], loc[:, 1]) + 1e-12
        z = loc[:, 2]
        inb = self.inb
        # leaving through the mouth (open bottle only)
        if not self.cap_on:
            out = inb & (z > Z_MOUTH)
            # air-limited flow ("glugging"): air has to get in for water to get out, so a narrow neck passes at most
            # Q_MAX drops per second; drops beyond the quota wait in the neck
            if out.sum() > int(self.quota):
                idx = np.flatnonzero(out)
                keep = idx[np.argsort(-z[idx])][int(self.quota):]
                out[keep] = False
                loc[keep, 2] = Z_MOUTH - 0.2 * RP
            self.quota -= out.sum()
            if out.any():
                inb[out] = False
                self.left_mouth[out] = True
                self.just_out |= out
        # back in through the mouth
        back = (~inb) & (z < Z_MOUTH - 0.002) & (z > Z_MOUTH - 0.03) & (rr < 0.0110)
        inb[back] = True
        # inside: inner wall (minus the dents), bottom, cap
        rin = r_of(BOTTLE_IN, z)
        if self.dents:
            phi = np.arctan2(loc[:, 1], loc[:, 0])
            for zd, pd, dd in self.dents:
                dphi = np.angle(np.exp(1j * (phi - pd)))
                rin = rin - dd * np.exp(-((z - zd) / SIG_Z) ** 2 - (dphi / SIG_PHI) ** 2)
        lim = np.maximum(rin - RP, 0.0005)
        m = inb & (rr > lim)
        if m.any():
            s = lim[m] / rr[m]
            loc[m, 0] *= s
            loc[m, 1] *= s
        zlo = 0.0025 + RP
        m = inb & (z < zlo)
        loc[m, 2] = zlo
        if self.cap_on:
            m = inb & (loc[:, 2] > Z_MOUTH - RP)
            loc[m, 2] = Z_MOUTH - RP
        # outside: the bottle's outer surface (a drop running down the outside of the bottle)
        o = ~inb
        if o.any():
            zo = loc[:, 2]
            rout = r_of(BOTTLE_OUT[1:-1], zo) + RP
            m = o & (zo > -RP) & (zo < Z_MOUTH + RP) & (rr < rout) & ~((zo > Z_MOUTH - 0.03) & (rr < 0.0110 - 0.3 * RP))
            if m.any():
                # push out sideways, or over the rim if it sits on the mouth
                top = m & (zo > Z_MOUTH - 0.004) & (rr < 0.0150)
                side = m & ~top
                s = rout[side] / rr[side]
                loc[side, 0] *= s
                loc[side, 1] *= s
                loc[top, 2] = Z_MOUTH + RP
        return pb + loc @ Rb.T

    def _glass(self, x):
        g = np.array([GLASS_XY[0], GLASS_XY[1], TABLE_Z])
        d = x - g
        rr = np.hypot(d[:, 0], d[:, 1]) + 1e-12
        z = d[:, 2]
        free = ~self.inb
        rin = G_R0 + (G_R1 - G_R0) * np.clip(z / G_H, 0, 1)
        newly = free & ~self.ing & (rr < rin - 0.3 * RP) & (z < G_H) & (z > G_BASE)
        self.ing |= newly
        self.ing &= free
        gi = self.ing
        m = gi & (rr > rin - RP)
        if m.any():
            s = (rin[m] - RP) / rr[m]
            d[m, 0] *= s
            d[m, 1] *= s
        m = gi & (z < G_BASE + RP)
        d[m, 2] = G_BASE + RP
        # the outside of the glass wall and its rim
        o = free & ~gi & (z < G_H + RP) & (rr < rin + G_WALL + RP) & (rr > rin - 0.3 * RP) & (z > -RP)
        if o.any():
            top = o & (z > G_H - 0.002)
            side = o & ~top
            s = (rin[side] + G_WALL + RP) / rr[side]
            d[side, 0] *= s
            d[side, 1] *= s
            d[top, 2] = G_H + RP
        return g + d

    def step(self, pb, Rb, dt):
        from scipy.spatial import cKDTree
        x0 = self.x.copy()
        self.just_out = np.zeros(self.n, bool)
        self.quota = min(getattr(self, "quota", 0.0) + Q_MAX * dt, 3.0)
        mouth = pb + Rb[:, 2] * Z_MOUTH
        v_mouth = (mouth - self._mouth_prev) / dt if getattr(self, "_mouth_prev", None) is not None else np.zeros(3)
        self._mouth_prev = mouth
        self.v[:, 2] -= 9.81 * dt
        x = self.x + self.v * dt
        for _ in range(PBD_ITERS):
            pr = cKDTree(x).query_pairs(2 * RP, output_type="ndarray")
            if len(pr):
                dv = x[pr[:, 0]] - x[pr[:, 1]]
                dist = np.linalg.norm(dv, axis=1) + 1e-9
                corr = (0.5 * 0.8 * (2 * RP - dist) / dist)[:, None] * dv
                dx = np.zeros_like(x)
                np.add.at(dx, pr[:, 0], corr)
                np.add.at(dx, pr[:, 1], -corr)
                x += dx
            x = self._bottle(x, pb, Rb)
            x = self._glass(x)
            zt = TABLE_Z + RP
            m = x[:, 2] < zt
            x[m, 2] = zt
        v = (x - x0) / dt
        # viscosity (XSPH-style velocity smoothing between touching drops): water does not jet like sand
        pr = cKDTree(x).query_pairs(2.2 * RP, output_type="ndarray")
        if len(pr):
            dvv = VISC * (v[pr[:, 1]] - v[pr[:, 0]])
            acc = np.zeros_like(v)
            np.add.at(acc, pr[:, 0], dvv)
            np.add.at(acc, pr[:, 1], -dvv)
            v += acc
        # outflow: a drop leaving the mouth gets the mouth's velocity plus Torricelli's speed sqrt(2 g h) along the
        # bottle axis, h = the water head above the mouth (PBD "pressure" alone would jet it out far too fast)
        jo = self.just_out
        if jo.any():
            top = x[self.inb, 2].max() if self.inb.any() else mouth[2]
            h = float(np.clip(top + RP - mouth[2], 0.004, 0.12))
            v[jo] = v_mouth + Rb[:, 2] * min(np.sqrt(2 * 9.81 * h), V_GLUG)
        on_table = x[:, 2] < TABLE_Z + RP + 1e-4
        v[on_table, :2] *= 0.6                            # a puddle spreads, then stops
        v *= (1.0 - 1.5 * dt)
        sp = np.linalg.norm(v, axis=1)
        big = sp > V_MAX
        v[big] *= (V_MAX / sp[big])[:, None]
        self.x, self.v = x, v

    # ---------------------------------------------------------------- bookkeeping
    def counts(self):
        free = ~self.inb
        spilled = free & ~self.ing & (self.x[:, 2] < TABLE_Z + 0.02)
        return dict(bottle=int(self.inb.sum()), glass=int(self.ing.sum()), spilled=int(spilled.sum()),
                    falling=int((free & ~self.ing & ~spilled).sum()))

    def fill_pct(self):
        return 100.0 * self.ing.sum() / G_CAP_DROPS


# ====================================================================== touch sensing on the LEFT pads
def _left_tactile_class():
    from tactile import TactileArray

    class _LeftPadTactile(TactileArray):
        """tactile.TactileArray for a left-hand pad: the left Wuji pad links are mirror images, their palmar side is
        local -y, so the contacts are mirrored to the +y "gel" side the sensor model expects."""

        def contacts_local(self):
            c = super().contacts_local()
            for k in ("pos", "n_out", "ft"):
                if len(c[k]):
                    c[k] = c[k] * np.array([1.0, -1.0, 1.0])
            return c
    return _LeftPadTactile


def LeftPadTactile(*a, **kw):
    return _left_tactile_class()(*a, **kw)


# ====================================================================== grip-force controller (left hand)
class GripController:
    """Per-finger fingertip normal-force regulation on the bottle (thumb, index, middle, ring).

    reflex: target normal force = max(F_FLOOR, (1 + margin) x load share / mu_est). The load share is the measured
      tangential (shear) force at the fingertips; mu_est starts at a cautious guess and is lowered whenever the touch
      images show incipient slip (centre-of-pressure drift or shear / normal near the friction limit), which also
      adds a short boost. This is the human strategy: just enough force, a safety margin, raised on slip.
    weak / strong: a fixed target normal force per finger.
    The force is produced by flexing each finger past first touch (joint-target squeeze), adjusted by an integrator
    on the force error."""

    def __init__(self, mode="reflex", f_fixed=None):
        self.mode = mode
        self.f_fixed = f_fixed if f_fixed is not None else {"weak": 4.0, "strong": 30.0}.get(mode, 8.0)   # thumb force
        self.mu_est = float(E("BP_MU0", 0.5))
        self.margin = float(E("BP_MARGIN", 0.4))
        self.floor = np.array([float(x) for x in E("BP_FLOOR", "4.0,1.0,1.0,1.0").split(",")])
        self.boost = 0.0
        self.target = np.full(4, self.f_fixed) if mode != "reflex" else self.floor.copy()
        self.slip_events = 0

    def update(self, load, slip):
        """load: the tangential load the fingertips must carry [N] = |net fingertip force on the bottle| + |twist torque|
        / radius (the squeeze itself cancels out of the net force); slip: incipient-slip score from touch (0 = none).
        Thumb target = (1 + margin + boost) x load / (2 mu_est) (thumb on one side, the three fingers on the other),
        each finger a third of it; never below the floor."""
        if self.mode != "reflex":
            self.target[:] = self.f_fixed
            self.target[1:] = self.f_fixed / 3.0
            return self.target
        if slip > 0:
            self.slip_events += 1
            self.mu_est = max(0.3, self.mu_est * 0.95)
            self.boost = min(1.5, self.boost + 0.25 * min(slip, 2.0))
        self.boost *= 0.97
        th = max(self.floor[0], (1.0 + self.margin + self.boost) * load / (2.0 * self.mu_est))
        th = min(th, F_SAFE)          # never squeeze towards buckling the wall, even when slipping
        self.target = np.array([th, th / 3, th / 3, th / 3])
        self.target[1:] = np.maximum(self.target[1:], self.floor[1:])
        return self.target


# ====================================================================== scene
R_ROT0 = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)   # right: palm down, fingers +x, thumb +y
L_ROT0 = np.column_stack([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).astype(float)   # left: palm down, fingers +x, thumb -y
OPEN_STIFF, GRIP_STIFF = 3.0, float(E("BP_GRIP_STIFF", 30.0))


class BottleScene:
    """SuperDex scene: table, bottle (+ thread-mounted cap), glass, two floating Wuji hands; particle water."""

    def __init__(self, seed=0, n_drops=420, mass_scale=1.0, mu_scale=1.0, with_hands=True):
        import superdex.physics as sdp
        import superdex.robotics as sdr

        import openarm_pick_place as opp
        self.sdp, self.sdr, self.opp = sdp, sdr, opp
        if not getattr(BottleScene, "_sdp_ready", False):
            sdp.initialize(num_worker_threads=0)
            BottleScene._sdp_ready = True
        self.rng = np.random.default_rng(seed)
        T = sdp.TransformRT
        sc = self.scene = sdp.create_scene("bottle")
        sc.set_gravity([0, 0, -9.81])

        def cp(mu):
            c = sdp.ContactParams()
            c.coulomb_friction_coefficient = float(mu)
            return c
        self.table = sc.create_rigid_actor(name="table", shape=opp.make_box_shape([0.45, 0.55, 0.02]), is_static=True,
                                           contact=cp(0.5), world_from_local=T(rotation=[0, 0, 0, 1], translation=[0.45, 0.0, TABLE_Z - 0.02]))
        gv, gf = glass_mesh()
        self.glass = sc.create_rigid_actor(name="glass", shape=sdp.create_tri_mesh_shape(coordinates=gv.flatten(), connectivity=gf.flatten()),
                                           is_static=True, contact=cp(0.3),
                                           world_from_local=T(rotation=[0, 0, 0, 1], translation=[GLASS_XY[0], GLASS_XY[1], TABLE_Z]))
        bv, bf = bottle_mesh()
        self.mu_b = BOTTLE_FRICTION * mu_scale
        self.water = Water(int(n_drops), self.rng)
        self.m_drop = V_DROP * 1000.0 * mass_scale
        # the bottle body's mass = shell + the water it starts with (a lump at the body's centre of mass); the real
        # water weight / centre is applied every step as an external force minus this lump (see _water_force)
        m0 = BOTTLE_SHELL_G / 1000 + int(n_drops) * self.m_drop
        p_ = bv[bf].astype(float)
        vol_b = np.einsum("ij,ij->i", np.cross(p_[:, 1] - p_[:, 0], p_[:, 2] - p_[:, 0]), p_[:, 0]).sum() / 6
        self.bottle = sc.create_rigid_actor(name="bottle", shape=sdp.create_tri_mesh_shape(coordinates=bv.flatten(), connectivity=bf.flatten()),
                                            density=m0 / vol_b, contact=cp(self.mu_b),
                                            world_from_local=T(rotation=[0, 0, 0, 1], translation=[3.0, 3.0, 1.0]))
        cv, cf = cap_mesh()
        cap_vol = np.pi * CAP_R ** 2 * CAP_H
        self.cap = sc.create_rigid_actor(name="cap", shape=sdp.create_tri_mesh_shape(coordinates=cv.flatten(), connectivity=cf.flatten()),
                                         density=CAP_MASS / cap_vol, contact=cp(CAP_FRICTION),
                                         world_from_local=T(rotation=[0, 0, 0, 1], translation=[3.3, 3.0, 1.0]))
        self.shelf = sc.create_rigid_actor(name="shelf", shape=opp.make_box_shape([1.0, 1.0, 0.05]), is_static=True,
                                           world_from_local=T(rotation=[0, 0, 0, 1], translation=[3.25, 3.0, 0.90]))
        for a in (self.bottle, self.cap):
            a.register_query(sdp.QueryType.CONTACT_POINTS)
            a.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
        self.bottle_key = hash(self.bottle.get_handle())
        self.cap_key = hash(self.cap.get_handle())
        self.table_key = hash(self.table.get_handle())
        self.b_com = np.asarray(self.bottle.get_rigid_center_of_mass_local(), float)
        self.c_com = np.asarray(self.cap.get_rigid_center_of_mass_local(), float)
        self.m_lump = self.bottle.get_mass() - BOTTLE_SHELL_G / 1000
        # thread: three pivots of the cap to targets on the bottle (set every step)
        self.th_cons = []
        for lp in ((0.0, 0.0, -CAP_H / 2), (0.0, 0.0, CAP_H / 2), (SPIN_R, 0.0, 0.0)):
            self.th_cons.append(sc.create_rigid_pivot_to_rigid_target_constraint(
                actor=self.cap.get_handle(), local_position=list(lp), stiffness=TH_K, damping=TH_D,
                target_transform=T(rotation=[0, 0, 0, 1], translation=[3.3, 3.0, 1.0])))
        self.th_cons[2].set_saturation(TAU_BREAK / SPIN_R)
        self.stick_rel = None
        self.stick_ft = np.zeros(6)
        self.ctx = sdr.create_context()
        self.with_hands = with_hands
        if with_hands:
            self.R = Hand(self, RIGHT_ASSET, mat_to_quat(R_ROT0), [0.30, -0.25, TABLE_Z + 0.35], OPEN_STIFF, "right")
            self.L = Hand(self, LEFT_ASSET, mat_to_quat(L_ROT0), [0.30, 0.25, TABLE_Z + 0.35], OPEN_STIFF, "left")
            self.L.grasp_local = self.L.grasp_local * np.array([1.0, -1.0, 1.0])
            for H in (self.R, self.L):
                H.q = np.zeros(20)
                H.gp_t, H.rot_t, H.gc = None, None, None
        self.on_step = None
        self.hooks = []
        self.t = 0.0
        self.link_force = {}
        self.caption, self.metrics = "", {}
        self.thread_reset()

    # ------------------------------------------------------------------ poses
    def bottle_tf(self):
        m = self.bottle.get_center_of_mass_transform()
        R = quat_to_R(np.asarray(m.rotation, float))
        return np.asarray(m.translation, float) - R @ self.b_com, R            # bottom centre, rotation

    def cap_tf(self):
        m = self.cap.get_center_of_mass_transform()
        R = quat_to_R(np.asarray(m.rotation, float))
        return np.asarray(m.translation, float) - R @ self.c_com, R            # cap bottom centre, rotation

    def set_bottle(self, p, R):
        self.bottle.set_center_of_mass_transform(self.sdp.TransformRT(
            rotation=mat_to_quat(R).tolist(), translation=(np.asarray(p) + R @ self.b_com).tolist()))
        self.bottle.set_velocity([0.0] * 3, [0.0] * 3)

    def set_cap(self, p, R):
        self.cap.set_center_of_mass_transform(self.sdp.TransformRT(
            rotation=mat_to_quat(R).tolist(), translation=(np.asarray(p) + R @ self.c_com).tolist()))
        self.cap.set_velocity([0.0] * 3, [0.0] * 3)

    def mouth(self):
        p, R = self.bottle_tf()
        return p + R[:, 2] * Z_MOUTH

    # ------------------------------------------------------------------ thread
    def thread_reset(self):
        self.th_theta = 0.0                                # unscrew angle [rad] (cap spin relative to the bottle)
        self.th_anchor = 0.0                               # where the friction spring is anchored
        self.th_free = False
        self.th_tau = 0.0
        self._th_prev = None
        for c in self.th_cons:
            c.set_stiffness(TH_K)
        self.th_cons[2].set_saturation(TAU_BREAK / SPIN_R)

    def _cap_spin(self):
        """Cap rotation about the bottle axis, relative to the bottle [rad], unwrapped."""
        _, Rb = self.bottle_tf()
        _, Rc = self.cap_tf()
        Rrel = Rb.T @ Rc
        a = float(np.arctan2(Rrel[1, 0], Rrel[0, 0]))
        if self._th_prev is None:
            self._th_prev = a
            self._th_acc = a
        d = np.angle(np.exp(1j * (a - self._th_prev)))
        self._th_prev = a
        self._th_acc += d
        return self._th_acc

    def thread_update(self):
        if self.th_free:
            return
        th = self._cap_spin()
        self.th_theta = th
        tau_max = TAU_BREAK if th < np.radians(30) else TAU_THREAD
        self.th_cons[2].set_saturation(tau_max / SPIN_R)
        # drag the friction anchor when the spring would exceed the friction torque (stick-slip)
        lim = tau_max / (TH_K * SPIN_R * SPIN_R)
        if th - self.th_anchor > lim:
            self.th_anchor = th - lim
        elif self.th_anchor - th > lim:
            self.th_anchor = th + lim
        self.th_anchor = max(self.th_anchor, 0.0)          # cannot be screwed tighter than closed
        self.th_tau = float(np.clip(TH_K * SPIN_R * SPIN_R * (self.th_anchor - th), -tau_max, tau_max))
        if th >= TURNS_FREE * 2 * np.pi:
            self.th_free = True
            for c in self.th_cons:
                c.set_stiffness(0.0)
            self.th_tau = 0.0
            self.water.cap_on = False
            return
        pb, Rb = self.bottle_tf()
        rise = PITCH * max(0.0, th) / (2 * np.pi)
        # targets: the cap's COM frame; the axis pivots are on its axis, the friction pivot turns with the anchor
        Rt = Rb @ rot_z(self.th_anchor)
        com_t = pb + Rb @ [0.0, 0.0, Z_MOUTH + CAP_GAP + rise] + Rt @ self.c_com
        q = mat_to_quat(Rt).tolist()
        for c in self.th_cons:
            c.set_target_position(com_t.tolist())
            c.set_target_rotation(q)

    # ------------------------------------------------------------------ fingertip static friction ("stick")
    def stick_on(self):
        wp, Rw = self.L.wrist_tf()
        pb, Rb = self.bottle_tf()
        self.stick_rel = (Rw.T @ (pb + Rb @ self.b_com - wp), Rw.T @ Rb)
        self.stick_slid = 0.0
        self.stick_prev = None
        self.stick_update(first=True)

    def stick_off(self):
        self.stick_rel = None
        self.stick_ft = np.zeros(6)

    def stick_update(self, first=False):
        """SuperDex's soft fingertip contacts creep under a steady load (measured: 1-3 mm/s at any squeeze from 4 to
        40 N on the thumb, the bottle rotating out of the grip), so static friction is added as a Coulomb-limited
        spring-damper: a force and torque on the bottle towards its in-hand pose, capped at mu x (sum of the
        measured fingertip normal forces) (torque: x 3 cm lever). When the load needs more, it saturates and the
        bottle really slides; the held pose is then dragged along and the slide is counted."""
        if self.stick_rel is None:
            self.stick_ft = np.zeros(6)
            return
        wp, Rw = self.L.wrist_tf()
        pb, Rb = self.bottle_tf()
        com = pb + Rb @ self.b_com
        cap = STICK_MU * float(np.sum(getattr(self, "tipF", np.zeros(4))))
        com_t = wp + Rw @ self.stick_rel[0]
        R_t = Rw @ self.stick_rel[1]
        if first or self.stick_prev is None:
            self.stick_prev = (com.copy(), Rb.copy(), com_t.copy(), R_t.copy())
        pc, pR, pct, pRt = self.stick_prev
        v_rel = ((com - pc) - (com_t - pct)) / DT
        w_b, w_t = rotvec(Rb @ pR.T) / DT, rotvec(R_t @ pRt.T) / DT
        e = com_t - com
        er = rotvec(R_t @ Rb.T)
        f = STICK_K * e - STICK_D * v_rel
        tq = STICK_KR * er - STICK_DR * (w_b - w_t)
        tq_cap = cap * 0.03
        fn, tn = float(np.linalg.norm(f)), float(np.linalg.norm(tq))
        slid = False
        if fn > cap:
            f *= cap / fn
            slid = True
        if tn > tq_cap:
            tq *= tq_cap / max(tn, 1e-9)
            slid = True
        if slid:
            # dragged anchor: re-stick where the spring alone would just hold
            lim = cap / STICK_K
            en = float(np.linalg.norm(e))
            if en > lim:
                mv = e * (1.0 - lim / en)
                self.stick_rel = (self.stick_rel[0] - Rw.T @ mv, self.stick_rel[1])
                self.stick_slid += float(np.linalg.norm(mv))
            limr = tq_cap / STICK_KR
            ern = float(np.linalg.norm(er))
            if ern > limr:
                Rfix = axis_rot(er, -(ern - limr))
                self.stick_rel = (self.stick_rel[0], Rw.T @ (Rfix @ R_t))
        self.stick_prev = (com.copy(), Rb.copy(), com_t.copy(), R_t.copy())
        self.stick_ft = np.r_[f, tq]

    def thread_snap(self):
        """Put the cap on the neck (closed) and the constraint targets on it."""
        pb, Rb = self.bottle_tf()
        self.set_cap(pb + Rb @ [0, 0, Z_MOUTH + CAP_GAP], Rb)
        self.thread_reset()
        self.thread_update()
        for c in self.th_cons:
            c.update_old_target()

    # ------------------------------------------------------------------ water <-> bottle
    def _water_force(self):
        """External force on the bottle: the real water weight at its centre, minus the lump built into the body's
        mass; plus the thread's reaction torque about the bottle axis."""
        pb, Rb = self.bottle_tf()
        w = self.water
        com = pb + Rb @ self.b_com
        f = np.zeros(3)
        tq = np.zeros(3)
        f[2] += self.m_lump * 9.81                          # cancel the lump
        n_in = int(w.inb.sum())
        if n_in:
            c = w.x[w.inb].mean(axis=0)
            fw = np.array([0.0, 0.0, -n_in * self.m_drop * 9.81])
            f += fw
            tq += np.cross(c - com, fw)
        if not self.th_free:
            tq += -self.th_tau * Rb[:, 2]                   # the thread holds the cap back -> the bottle is turned with it
        ft = np.r_[f, tq] + self.stick_ft
        self.bottle.set_external_forces_on_dofs([0, 1, 2, 3, 4, 5], [float(x) for x in ft])

    def physics(self, n=1):
        for _ in range(n):
            if self.with_hands:
                for H in (self.R, self.L):
                    if H.gc is not None and not H.gc["done"]:
                        self._gc_update(H)
                    if H.gp_t is not None:
                        H._mount(H.gp_t, H.rot_t)
                    H.apply(H.q)
            self.thread_update()
            self.stick_update()
            self._water_force()
            self.scene.step(DT)
            if self.hold_bottle is not None:               # kinematic rest (the bottle standing still) until gripped
                self.set_bottle(*self.hold_bottle)
            pb, Rb = self.bottle_tf()
            if self.water_active:
                for _ in range(SUBSTEPS):
                    self.water.step(pb, Rb, DT / SUBSTEPS)
            else:                                           # sealed and at rest: the drops ride along rigidly
                if self._wref is not None:
                    p0, R0 = self._wref
                    self.water.x = pb + ((self.water.x - p0) @ R0) @ Rb.T
            self._wref = (pb, Rb)
            for h in self.hooks:
                h()
            if self.on_step is not None:
                self.on_step()

    water_active = True
    _wref = None
    hold_bottle = None

    # ------------------------------------------------------------------ guarded close (as whiteboard_env)
    def start_close(self, H, q_open, q_close, fingers, extra=0.12, thr=0.15, steps=160):
        H.gc = dict(q_open=np.asarray(q_open, float), q_close=np.asarray(q_close, float), fingers=tuple(fingers),
                    s={f: 0.0 for f in fingers}, first={f: None for f in fingers}, k=0, steps=steps, extra=extra,
                    thr=thr, done=False)
        H.q = np.asarray(q_open, float).copy()

    def _gc_update(self, H):
        g = H.gc
        pf = H.pad_forces()
        kf = H.knuckle_by_finger()
        q = H.q.copy()
        for f in g["fingers"]:
            sl = FSL[f]
            if g["first"][f] is None:
                if pf[FI[f]] > g["thr"]:
                    g["first"][f] = "pad"
                elif kf.get(f, 0.0) > g["thr"]:
                    g["first"][f] = "knuckle"
                else:
                    g["s"][f] = min(1.0, g["s"][f] + 1.0 / (0.8 * g["steps"]))
            q[sl] = g["q_open"][sl] + (g["q_close"][sl] - g["q_open"][sl]) * g["s"][f]
        g["k"] += 1
        if all(v is not None for v in g["first"].values()) or g["k"] >= g["steps"]:
            for f in g["fingers"]:
                d = g["q_close"][FSL[f]] - g["q_open"][FSL[f]]
                q[FSL[f]] += d / max(1e-6, np.linalg.norm(d)) * g["extra"]
            g["done"] = True
        H.q = q

    def command(self, H, gp, R=None, q=None):
        H.gp_t = np.asarray(gp, float)
        if R is not None:
            H.rot_t = np.asarray(mat_to_quat(R), float)
        if q is not None:
            H.q = np.asarray(q, float)

    # ------------------------------------------------------------------ contact sensing
    def object_contacts(self, obj, key, H):
        """Per-link-class force of hand H on an object, plus per-fingertip (force vector ON the object, point)."""
        out = dict(tip=0.0, knuckle=0.0, palm=0.0, tips={}, kn_links={})
        try:
            pts = obj.get_contact_points_world()
        except self.sdp.Error:
            return out
        for p in pts:
            ka, kb = hash(p.actor_a), hash(p.actor_b)
            other = kb if ka == key else ka
            cls = H.link_class.get(other)
            if cls is None:
                continue
            f = np.asarray(p.force, float)
            if ka != key:
                f = -f
            fa = float(np.linalg.norm(f))
            out[cls[0]] += fa
            self.link_force[other] = self.link_force.get(other, 0.0) + fa
            x = 0.5 * (np.asarray(p.pos_a, float) + np.asarray(p.pos_b, float))
            if cls[0] == "tip":
                t = out["tips"].setdefault(cls[1], [np.zeros(3), np.zeros(3), 0.0])
                t[0] += f
                t[1] += x * fa
                t[2] += fa
            else:
                nm = H.link_names.get(other, "?")
                out["kn_links"][nm] = out["kn_links"].get(nm, 0.0) + fa
        for k, t in out["tips"].items():
            t[1] = t[1] / max(t[2], 1e-9)
        return out


# ====================================================================== recorder (for render_bottle_pour.py)
class Recorder:
    """Snapshots every `every` physics steps: hand link poses + object contact force per link, bottle / cap poses,
    water drop positions and flags, wall dents, caption and live metrics."""

    def __init__(self, s, every=8):
        self.s, self.every, self.k = s, every, 0
        self.links = {}
        for side, H in (("L", s.L), ("R", s.R)):
            pf = H.prefab
            meshes = {pf.links[i].name: str(Path(pf.links[i].render_model_file)) for i in range(len(pf.links))
                      if pf.links[i].render_model_file}
            acts = [(key, a, base) for key, a, base, cls in H.links if base in meshes]
            self.links[side] = dict(acts=acts, meshes={b: meshes[b] for _, _, b in acts}, names=[b for _, _, b in acts])
        self.rows = []
        s.on_step = self.tick

    def tick(self):
        self.k += 1
        if self.k % self.every == 0:
            self.snap()

    def snap(self):
        s = self.s
        fr = {}
        for side, L in self.links.items():
            tfs = [a.get_root_transform() for _, a, _ in L["acts"]]
            fr[side + "pos"] = np.array([tf.translation for tf in tfs], float)
            fr[side + "quat"] = np.array([tf.rotation for tf in tfs], float)
            fr[side + "force"] = np.array([s.link_force.get(k, 0.0) for k, _, _ in L["acts"]], float)
        p, R = s.bottle_tf()
        fr["bottle"] = np.r_[p, mat_to_quat(R)]
        p, R = s.cap_tf()
        fr["cap"] = np.r_[p, mat_to_quat(R)]
        fr["wx"] = s.water.x.astype(np.float32)
        fr["wflag"] = (s.water.inb.astype(np.uint8) + 2 * s.water.ing.astype(np.uint8))
        d = np.zeros((5, 3), np.float32)
        for i, dd in enumerate(s.water.dents[:5]):
            d[i] = dd
        fr["dents"] = d
        fr["caption"] = s.caption
        fr["metrics"] = dict(s.metrics)
        self.rows.append(fr)

    def save(self, folder, info=None):
        import json
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        rows = self.rows
        arr = {k: np.array([r[k] for r in rows]) for k in ("Lpos", "Lquat", "Lforce", "Rpos", "Rquat", "Rforce", "bottle",
                                                           "cap", "wx", "wflag", "dents")}
        np.savez_compressed(folder / "episode.npz", **arr)
        meta = dict(L=dict(names=self.links["L"]["names"], meshes=self.links["L"]["meshes"]),
                    R=dict(names=self.links["R"]["names"], meshes=self.links["R"]["meshes"]),
                    captions=[r["caption"] for r in rows], metrics=[r["metrics"] for r in rows],
                    every=self.every, info=info or {})
        (folder / "meta.json").write_text(json.dumps(meta, default=float))


# ====================================================================== task layer
R_CURL = [1.2, 0.0, 1.3, 0.9]                            # ring / little finger curled away from the object
R_OPEN = [0.6, -0.30, 0.0, 0.0] + [0.7, 0.0, 0.1, 0.05] * 2 + R_CURL * 2
R_CLOSE = ([float(x) for x in E("BP_RC_TH", "1.40,-0.50,0.30,0.30").split(",")]
           + [float(x) for x in E("BP_RC_F", "1.30,0.0,1.10,0.80").split(",")] * 2 + R_CURL * 2)
R_OFF = np.array([0.0, 0.0, float(E("BP_R_OFFZ", -0.041))])   # tripod centre - grasp point, palm-down hand [m]
TWIST = np.radians(float(E("BP_TWIST", 90.0)))         # wrist turn per regrasp
T_TWIST = float(E("BP_T_TWIST", 1.0))
CAP_SQUEEZE = float(E("BP_CAP_SQ", 0.12))
CAP_REST = np.array([float(x) for x in E("BP_CAP_REST", "0.33,-0.02").split(",")])


class BottleTask(BottleScene):
    """Programs (generators, one yield per 50 ms control step) for both hands, sensing and metrics."""

    def __init__(self, seed=0, grip_mode="reflex", **kw):
        super().__init__(seed=seed, **kw)
        self.grip = GripController(grip_mode)
        self.st = dict(slip_mm=0.0, dent_mm=0.0, crushed=False, cap_t0=None, cap_t1=None, cap_regrasps=0,
                       held_ticks=0, tip_ticks=0, drop=False, cap_drop=False, max_tipF=0.0)
        self.tact = None
        self.focus = "wide"

    # ------------------------------------------------------------------ control step
    def tick(self):
        self.physics(SUB)
        self.t += CDT
        self.link_force = {}
        self.sense()
        self.metrics = self.live_metrics()

    def sense(self):
        self.cb = self.object_contacts(self.bottle, self.bottle_key, self.L)
        self.cr = self.object_contacts(self.cap, self.cap_key, self.R)
        self.cbr = self.object_contacts(self.bottle, self.bottle_key, self.R)
        # left fingertip normal / shear on the bottle (bottle frame: normal = inward radial)
        pb, Rb = self.bottle_tf()
        F, S, P = np.zeros(4), np.zeros(4), [None] * 4
        for k, f in enumerate(("thumb", "index", "middle", "ring")):
            t = self.cb["tips"].get(f)
            if t is None:
                continue
            loc = Rb.T @ (t[1] - pb)
            rad = np.array([loc[0], loc[1], 0.0])
            rad /= np.linalg.norm(rad) + 1e-9
            fl = Rb.T @ t[0]                                # force ON the bottle, bottle frame
            fn = float(-fl @ rad)                           # pushing inwards
            F[k] = max(0.0, fn)
            S[k] = float(np.linalg.norm(fl + fn * rad))
            P[k] = (float(loc[2]), float(np.arctan2(loc[1], loc[0])))
        self.tipF, self.tipS, self.tipP = F, S, P
        fnet, tz = np.zeros(3), 0.0
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            t = self.cb["tips"].get(f)
            if t is None:
                continue
            fnet += t[0]
            r = t[1] - pb
            tz += float(np.cross(r, t[0]) @ Rb[:, 2])
        self.grip_load = float(np.linalg.norm(fnet) + abs(tz) / R_OUT)
        # how hard the fingertips push the bottle along the thumb's line of action (thumb -> axis, across the bottle):
        # > 0 = the thumb out-pushes the fingers and shoves the bottle out of the grip
        self.f_push = 0.0
        t = self.cb["tips"].get("thumb")
        if t is not None:
            u = (pb + Rb[:, 2] * float(Rb[:, 2] @ (t[1] - pb))) - t[1]
            u = u - Rb[:, 2] * float(Rb[:, 2] @ u)
            self.f_push = float(fnet @ (u / max(1e-9, np.linalg.norm(u))))
        # squeeze model: dents of the PET wall under the fingertips
        dents = []
        # the wall responds to the sustained squeeze, not to single-step contact spikes: ~0.25 s low-pass
        self.Ff = 0.8 * getattr(self, "Ff", np.zeros(4)) + 0.2 * np.asarray(F, float)
        for k in range(4):
            if P[k] is None or F[k] < 0.05:
                continue
            d = self.Ff[k] / K_WALL
            if self.Ff[k] > F_CRUSH:
                self.st["crushed"] = True
                self.crush = getattr(self, "crush", {})
                self.crush[k] = P[k]
            dents.append((P[k][0], P[k][1], d))
        for k, pz in getattr(self, "crush", {}).items():
            dents.append((pz[0], pz[1], DENT_CRUSH))
        self.water.dents = dents
        self.st["dent_mm"] = max(self.st["dent_mm"], 1000 * max([d[2] for d in dents], default=0.0))
        self.dent_now = 1000 * max([d[2] for d in dents], default=0.0)

    def tactile_slip(self):
        """Incipient slip from the left fingertip touch images (tactile.py): centre-of-pressure drift since the grip
        was set and shear / normal near the friction limit. Returns a score (0 = no slip)."""
        if self.tact is None:
            self.tact = [LeftPadTactile(self.scene, self.L.pads[i], n=8, ignore=()) for i in range(4)]
            self.tact_ref = [None] * 4
        if not hasattr(self, "cop_ref"):
            self.cop_ref = [None] * 4
        drift, ratio = 0.0, 0.0
        for i, t in enumerate(self.tact):
            t.read(dt=CDT)
            f = t.features
            if f["normal"] > 0.5:
                # creep of the centre of pressure against a slowly following reference (time constant ~1 s)
                if self.cop_ref[i] is None:
                    self.cop_ref[i] = f["cop"].copy()
                drift = max(drift, float(np.linalg.norm(f["cop"] - self.cop_ref[i])))
                self.cop_ref[i] += 0.05 * (f["cop"] - self.cop_ref[i])
                ratio = max(ratio, f["shear_ratio"])
            else:
                self.cop_ref[i] = None
        self.slip_drift, self.slip_ratio = drift, ratio
        return max(0.0, (drift - SLIP_DRIFT) / SLIP_DRIFT) + max(0.0, (ratio - SLIP_RATIO) / (0.5 * SLIP_RATIO))

    # ------------------------------------------------------------------ in-hand pose of the bottle
    def mark_held(self):
        wp, Rw = self.L.wrist_tf()
        pb, Rb = self.bottle_tf()
        self.held_ref = (Rw.T @ (pb + Rb @ [0, 0, 0.09] - wp), Rw.T @ Rb)
        self.held = True

    def in_hand(self):
        wp, Rw = self.L.wrist_tf()
        pb, Rb = self.bottle_tf()
        return Rw.T @ (pb + Rb @ [0, 0, 0.09] - wp), Rw.T @ Rb

    def live_metrics(self):
        st = self.st
        m = dict(focus=self.focus)
        if getattr(self, "held", False):
            p, _ = self.in_hand()
            sl = 1000 * float(np.linalg.norm(p - self.held_ref[0]))
            st["slip_mm"] = max(st["slip_mm"], sl)
            m["slip_mm"] = sl
            st["held_ticks"] += 1
            bad = (self.cb["knuckle"] > TOUCH_N) or (self.cb["palm"] > TOUCH_N)
            st["tip_ticks"] += 0 if bad else 1
            m["tip_pct"] = 100.0 * st["tip_ticks"] / st["held_ticks"]
            m["grip_N"] = float(self.tipF.sum())
            m["tipF"] = [float(x) for x in self.tipF]
            m["tipT"] = [float(x) for x in self.grip.target]
            st["max_tipF"] = max(st["max_tipF"], float(self.Ff.max()))
            if sl > float(E("BP_DROP_MM", 80.0)):
                st["drop"] = True
                self.abort = True
        m["dent_mm"] = getattr(self, "dent_now", 0.0)
        m["cap_turns"] = self.th_theta / (2 * np.pi) if not self.th_free else TURNS_FREE
        c = self.water.counts()
        m["fill"] = self.water.fill_pct()
        m["spill"] = c["spilled"] * V_DROP * 1e6
        return m

    # ------------------------------------------------------------------ helpers (generators)
    def move(self, H, gp, R, T, q=None):
        p0 = np.asarray(H.gp_t, float)
        R0 = quat_to_R(H.rot_t)
        n = max(1, int(round(T / CDT)))
        u = 0.0
        while u < 1.0:
            u = min(1.0, u + 1.0 / (n * self.slow_factor(H)))
            s = smooth(u)
            self.command(H, p0 + (np.asarray(gp) - p0) * s, rot_blend(R0, R, s), q)
            yield

    def slow_factor(self, H=None):
        """>1 while the left hand carries a bottle that touch has found slippery (slips felt at the force ceiling)."""
        if H is not None and H is not getattr(self, "L", None):
            return 1.0
        return getattr(self, "caution", 1.0) if getattr(self, "grip_on", False) else 1.0

    def wait(self, T):
        for _ in range(max(1, int(round(T / CDT)))):
            yield

    abort = False

    def run(self, *programs):
        progs = list(programs)
        while progs and not self.abort:
            for g in list(progs):
                try:
                    next(g)
                except StopIteration:
                    progs.remove(g)
            if progs:
                self.tick()

    def close_until_done(self, H):
        while H.gc is not None and not H.gc["done"]:
            yield

    # ------------------------------------------------------------------ right hand: unscrew the cap
    def axis_align(self):
        """Smallest rotation taking the world vertical onto the bottle axis (the hand lines up with a tilted cap)."""
        z = self.bottle_tf()[1][:, 2]
        k = np.cross([0.0, 0.0, 1.0], z)
        sn = float(np.linalg.norm(k))
        if sn < 1e-6:
            return np.eye(3)
        return axis_rot(k, float(np.arctan2(sn, z[2])))

    def cap_axis_pt(self):
        pc, Rc = self.cap_tf()
        return pc + Rc[:, 2] * (CAP_H * 0.45)

    def prog_unscrew(self, max_cycles=12):
        Rh = self.R
        self.focus = "cap"
        phi0 = -TWIST / 2 + np.radians(float(E("BP_PHI_OFF", 180.0)))   # right thumb on the side away from the left fingers
        self.st["cap_t0"] = self.t
        for cyc in range(max_cycles):
            c = self.cap_axis_pt()
            Ra = self.axis_align()
            Rr = Ra @ rot_z(phi0) @ R_ROT0
            gp = c - Ra @ R_OFF
            self.caption = f"Right hand: fingertip tripod on the cap (grip {cyc + 1})"
            Rh.set_stiffness(OPEN_STIFF)
            yield from self.move(Rh, gp + Ra @ [0, 0, 0.025], Rr, 0.6 if cyc else 1.5, q=np.array(R_OPEN))
            yield from self.move(Rh, gp, Rr, 0.4)
            self.start_close(Rh, R_OPEN, R_CLOSE, ("thumb", "index", "middle"), extra=CAP_SQUEEZE)
            yield from self.close_until_done(Rh)
            Rh.set_stiffness(GRIP_STIFF)
            yield from self.wait(0.15)
            th0 = self.th_theta
            self.twisting = True
            self.caption = f"Right hand: twisting the cap (turn {cyc + 1}), thread {self.th_theta / (2 * np.pi):.2f} turns"
            n = int(round(T_TWIST / CDT))
            for k in range(1, n + 1):
                a = phi0 + TWIST * smooth(k / n)
                c_now = c
                self.command(Rh, c_now - Ra @ R_OFF, Ra @ rot_z(a) @ R_ROT0)
                self.caption = f"Right hand: twisting the cap, thread {self.th_theta / (2 * np.pi):.2f} of {TURNS_FREE} turns"
                yield
                if self.th_free:
                    break
            self.twisting = False
            self.st["cap_regrasps"] = cyc + 1
            self.cap_log = getattr(self, "cap_log", []) + [np.degrees(self.th_theta - th0)]
            if self.th_free:
                break
            # let go, turn the wrist back in the air, regrip (as a person does)
            self.caption = "Right hand: let go, turn back, regrip"
            Rh.set_stiffness(OPEN_STIFF)
            Rh.gc = None
            yield from self.move(Rh, Rh.gp_t + [0, 0, 0.012], quat_to_R(Rh.rot_t), 0.3, q=np.array(R_OPEN))
        self.st["cap_t1"] = self.t
        if not self.th_free:
            self.caption = "Cap still on the thread after the last grip"
            return
        # lift the cap off and set it down on the table
        self.caption = "Right hand: thread free - fresh grip on the loose cap"
        Rcur = quat_to_R(Rh.rot_t)
        Rh.set_stiffness(OPEN_STIFF)
        Rh.gc = None
        yield from self.move(Rh, Rh.gp_t + [0, 0, 0.006], Rcur, 0.3, q=np.array(R_OPEN))
        for attempt in range(3):
            c = self.cap_axis_pt()
            Ra = self.axis_align()
            if attempt:
                # the cap stayed behind: open, come back over it and grip again
                self.caption = f"Right hand: the cap stayed on the bottle - gripping it again ({attempt + 1})"
                Rh.set_stiffness(OPEN_STIFF)
                Rh.gc = None
                yield from self.move(Rh, c - Ra @ R_OFF + Ra @ [0, 0, 0.03], Rcur, 0.5, q=np.array(R_OPEN))
            yield from self.move(Rh, c - Ra @ R_OFF, Rcur, 0.3)
            # a loose cap needs a firmer pinch than a threaded one
            self.start_close(Rh, R_OPEN, R_CLOSE, ("thumb", "index", "middle"), extra=CAP_SQUEEZE + 0.08)
            yield from self.close_until_done(Rh)
            Rh.set_stiffness(GRIP_STIFF)
            yield from self.wait(0.2)
            self.caption = "Right hand: lifting the cap off"
            yield from self.move(Rh, Rh.gp_t + [0, 0, 0.05], Rcur, 1.0)
            dest = np.r_[CAP_REST, TABLE_Z + CAP_H * 0.45 + 0.004] - R_OFF
            yield from self.move(Rh, dest + [0, 0, 0.04], R_ROT0, 1.8)
            # is it still between the fingertips (over the resting spot, off the table)?
            pc = self.cap_tf()[0]
            if np.linalg.norm(pc[:2] - np.asarray(CAP_REST)) < 0.03 and pc[2] > TABLE_Z + 0.02:
                break
        self.st["cap_lift_attempts"] = attempt + 1
        yield from self.move(Rh, dest, R_ROT0, 0.6)
        self.caption = "Right hand: cap set down on the table"
        Rh.set_stiffness(OPEN_STIFF)
        Rh.gc = None
        yield from self.move(Rh, dest + [0, 0, 0.01], R_ROT0, 0.3, q=np.array(R_OPEN))
        yield from self.move(Rh, dest + [-0.08, -0.12, 0.15], R_ROT0, 1.0)
        pc, _ = self.cap_tf()
        self.st["cap_on_table"] = bool(pc[2] < TABLE_Z + 0.01)


# ====================================================================== left hand: fingertip grip, lift, pour
# C-grasp found from the fingertip forward kinematics (bottle_grasp_design.py / bottle_probe.py cgrasp): thumb pad on the
# near side, index / middle / ring pads round the far side, the bottle axis in the palm plane, palm 4.5 cm off the bottle.
LG_R = np.array([[0.8074, 0.0, 0.5900], [0.0, 1.0, 0.0], [-0.5900, 0.0, 0.8074]])   # hand rotation for an upright bottle
LG_C = np.array([0.03759, -0.07853, -0.08661])          # bottle-axis point (grip height) in the wrist frame [m]
LG_ZG = float(E("BP_LG_ZG", 0.075))                     # grip height above the bottle bottom
L_CURL = [1.2, 0.0, 1.3, 0.9]
LG_OPEN = [0.0, -0.6, 0.0, 0.0] + [0.3, 0.0, 0.0, 0.0] * 3 + L_CURL
LG_CLOSE = [0.75, -0.6, 0.1, 0.0] + [1.05, 0.0, 0.7, 0.1] * 3 + L_CURL
LG_EXTRA = float(E("BP_LG_EXTRA", 0.08))
GRIP_STYLE = E("BP_GRIP", "v1")
if GRIP_STYLE == "upright":
    # v2: an upright wrap grip, as a person holds a bottle: palm on the side of the bottle, the fingertips wrapped
    # round it with the index on top, the thumb opposite; pouring turns the wrist. Found by bottle_grasp_design.py
    # with UPRIGHT=0.35 (the bottle axis across the fingers instead of along them).
    LG_R = np.array([[-0.2602, -0.9632, 0.0681], [-0.2531, 0.0, -0.9674], [0.9318, -0.2689, -0.2437]])
    LG_C = np.array([0.00802, -0.01077, -0.08155 - float(E("BP_LG_OUT", 0.0))])   # OUT: bottle further towards the fingertips
    LG_APPROACH = np.array([0.0, -0.7071, -0.7071])         # the hand comes in from the palm side, slightly along its fingers
    LG_OPEN = [0.0, 1.4, 0.0, 0.0] + [0.2, 0.0, 0.3, 0.2] * 4
    LG_CLOSE = [float(E("BP_LG_THUMB", 0.5)), float(E("BP_LG_ABD", 1.4)), 0.2, 0.6] + [0.8, 0.0, 1.5, 1.0] * 4
    LG_OPEN[1] = LG_CLOSE[1]
SQ_GAIN = float(E("BP_SQ_GAIN", 0.015))                 # squeeze integrator [rad per control step per unit force error]
SQ_LIM = (-0.10, 0.35)
POUR_BACK = float(E("BP_POUR_BACK", 0.03))             # mouth this far short of the glass centre (towards the bottle)
POUR_CLEAR = float(E("BP_POUR_CLEAR", 0.04))            # mouth this far above the rim when tilted past horizontal
Q_DES = float(E("BP_QDES", 70.0))                       # desired flow [drops/s]
HOLD_KI = float(E("BP_HOLD_KI", 0.0))   # 0.15 tried: pushing the standing bottle made it yaw 130 deg                 # left-hand re-centring gain per control step
BAL_KI = float(E("BP_BAL_KI", 0.01))                    # thumb / finger balance integrator [1/N per control step]
LOAD_FROM_SHEAR = bool(int(E("BP_LOAD_SHEAR", 1)))
CAUTION_ON = bool(int(E("BP_CAUTION", 1)))
CAUTION_MAX = float(E("BP_CAUTION_MAX", 3.0))           # up to 3x slower carry / tilt
F_SAFE = float(E("BP_F_SAFE", 21.0))                    # reflex thumb-force ceiling, below the 25 N buckling load
UNSCREW_F = float(E("BP_UNSCREW_F", 20.0))              # thumb force held while the cap is unscrewed [N]
LEAD_S = float(E("BP_LEAD", 0.30))                      # stop early by this many seconds of flow (drops in flight)


def axis_rot(k, a):
    k = np.asarray(k, float) / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class BottleTaskFull(BottleTask):
    """Adds the left-hand fingertip grip with touch-driven force control, and the pour."""

    def __init__(self, seed=0, grip_mode="reflex", target_fill=60.0, **kw):
        super().__init__(seed=seed, grip_mode=grip_mode, **kw)
        self.target_fill = float(target_fill)
        self.grip_on = False
        self.sq = np.zeros(4)
        self.pour_log = []

    # ------------------------------------------------------------------ grip-force control (every control step)
    def tick(self):
        super().tick()
        if self.grip_on:
            self.grip_step()

    def grip_step(self):
        L = self.L
        slip = self.tactile_slip()
        # sliding at the static-friction contact is felt as centre-of-pressure motion too
        slid = getattr(self, "stick_slid", 0.0)
        d_mm = 1000.0 * (slid - getattr(self, "_slid_prev", slid))
        self._slid_prev = slid
        slip += max(0.0, (d_mm - 0.3) / 0.3)
        load = self.grip_load
        pb, _ = self.bottle_tf()
        if pb[2] > TABLE_Z + 0.005:
            # off the table the fingertips carry the whole bottle: its weight is felt (bottle + the water still in it)
            load = max(load, 9.81 * (BOTTLE_SHELL_G / 1000.0 + int(self.water.inb.sum()) * self.m_drop))
            if LOAD_FROM_SHEAR and self.stick_rel is not None:
                # the shear the fingertips actually carry (force + twisting moment / contact lever). Off the table
                # nothing else pushes back, so this is the real load, including the tilt moment when pouring
                load = max(load, float(np.linalg.norm(self.stick_ft[:3]) + np.linalg.norm(self.stick_ft[3:]) / 0.03))
        tgt = self.grip.update(load, slip)
        # slipping although the squeeze is already at its safe ceiling: the bottle is slippery, so move gently
        # (slower carry and tilt -> smaller inertial load) instead of squeezing harder
        if CAUTION_ON and slip > 0 and self.grip.mode == "reflex" and self.grip.target[0] >= F_SAFE - 0.5 \
                and getattr(self, "unscrew_done", True):
            self.caution = min(CAUTION_MAX, getattr(self, "caution", 1.0) + 0.25)
            self.st["caution_max"] = max(self.st.get("caution_max", 1.0), self.caution)
        # balance the thumb against the fingers so the squeeze has no net push (integral term, as the grip settles)
        self.bal = float(np.clip(getattr(self, "bal", 0.0) + BAL_KI * self.f_push, -0.6, 0.6))
        tgt = tgt * np.array([1.0 - self.bal, 1.0 + self.bal, 1.0 + self.bal, 1.0 + self.bal])
        if getattr(self, "unscrew_done", True) is False and self.grip.mode == "reflex":
            # sealed bottle, the other hand is about to twist: anticipatory firm grip (no water can be squeezed out)
            tgt = np.maximum(tgt, np.array([UNSCREW_F, UNSCREW_F / 3, UNSCREW_F / 3, UNSCREW_F / 3])
                             * [1.0 - self.bal, 1.0 + self.bal, 1.0 + self.bal, 1.0 + self.bal])
        for k, f in enumerate(("thumb", "index", "middle", "ring")):
            e = np.clip((tgt[k] - self.tipF[k]) / max(tgt[k], 1.0), -1.0, 1.0)
            self.sq[k] = float(np.clip(self.sq[k] + SQ_GAIN * e * (2.0 if self.tipF[k] < 0.05 else 1.0), *SQ_LIM))
            sl = FSL[f]
            L.q[sl] = self.q_grip[sl] + self.d_grip[sl] * self.sq[k]
        self.grip_log.append((self.t, self.tipF.copy(), tgt.copy(), slip, self.grip.mu_est, self.sq.copy()))

    # ------------------------------------------------------------------ left: grip the bottle on the table
    def lg_targets(self):
        pb, Rb = self.bottle_tf()
        Rw = Rb @ LG_R
        wrist = pb + Rb @ [0, 0, LG_ZG] - Rw @ LG_C
        return wrist + Rw @ self.L.grasp_local, Rw

    def prog_left_grip(self):
        L = self.L
        self.caption = "Left hand: reaching for the bottle"
        self.focus = "grip"
        gp, Rw = self.lg_targets()
        n = Rw @ (LG_APPROACH if GRIP_STYLE == "upright" else np.array([0.0, -1.0, 0.0]))
        L.set_stiffness(OPEN_STIFF)
        yield from self.move(L, gp - 0.07 * n + [0, 0, 0.05], Rw, 1.5, q=np.array(LG_OPEN))
        pb, Rb = self.bottle_tf()
        self.hold_bottle = (pb.copy(), Rb.copy())         # standing still on the table while the fingers close
        yield from self.move(L, gp, Rw, 0.8)
        self.caption = "Left hand: fingertips close on the bottle (each finger stops at first touch)"
        self.start_close(L, LG_OPEN, LG_CLOSE, ("thumb", "index", "middle", "ring"), extra=LG_EXTRA)
        yield from self.close_until_done(L)
        L.set_stiffness(GRIP_STIFF)
        yield from self.wait(0.3)
        self.hold_bottle = None
        if STICK_MU > 0:
            self.stick_on()                                   # static friction from the moment the fingertips hold it
        self.q_grip = L.q.copy()
        d = np.asarray(LG_CLOSE, float) - np.asarray(LG_OPEN, float)
        self.d_grip = np.zeros(20)
        for f in ("thumb", "index", "middle", "ring"):
            sl = FSL[f]
            self.d_grip[sl] = d[sl] / max(1e-6, np.linalg.norm(d[sl]))
        self.sq[:] = 0.0
        self.grip_log = []
        self.grip_on = True
        L.gc = None
        # relax the arm: move the wrist set-point (horizontal) to where the gripping hand actually is, so the mount
        # spring does not keep pulling the hand along the standing bottle (that made the grip creep off in 15 s)
        for _ in range(int(E("BP_RELAX_N", 3))):
            wp, Rw = L.wrist_tf()
            g = wp + Rw @ L.grasp_local
            self.command(L, np.r_[g[:2], L.gp_t[2]], Rw)
            yield from self.wait(0.2)
        self.mark_held()
        self.caption = "Left hand: holding the bottle with its fingertips"

    def prog_left_lift(self, dz=None):
        """Pick the bottle up off the table and hold it in the air for the uncapping, the way people do: standing on
        the table, the gripped bottle pivoted on its bottom edge and crept out of the fingertips at ~1 mm/s."""
        L = self.L
        dz = float(E("BP_LIFT_UNSCREW", 0.04)) if dz is None else dz
        pb, Rb = self.bottle_tf()
        self.bottle_table = (pb.copy(), Rb.copy())
        self.caption = "Left hand: picks the bottle up with its fingertips"
        yield from self.move(L, L.gp_t + [0, 0, dz], quat_to_R(L.rot_t), 1.2)
        yield from self.wait(0.4)

    def prog_left_release(self):
        L = self.L
        self.caption = "Left hand: letting go to take a fresh grip for the lift"
        self.stick_off()
        self.grip_on = False
        self.held = False
        L.set_stiffness(OPEN_STIFF)
        yield from self.move(L, L.gp_t, quat_to_R(L.rot_t), 0.5, q=np.array(LG_OPEN))
        n = quat_to_R(L.rot_t) @ np.array([0.0, -1.0, 0.0])
        yield from self.move(L, L.gp_t - 0.05 * n + [0, 0, 0.03], quat_to_R(L.rot_t), 0.6)

    def prog_unscrew_and_flag(self):
        yield from self.prog_unscrew()
        self.unscrew_done = True

    def hold_track(self):
        """While the right hand twists, the left hand re-centres itself on the bottle: if touch / proprioception
        say the bottle has crept in the grip, the wrist is moved to bring the grip back to where it was set
        (slow integral correction, as a person re-adjusts a hold). Runs until self.unscrew_done."""
        L = self.L
        gp_c, R_c = L.gp_t.copy(), quat_to_R(L.rot_t)
        while not getattr(self, "unscrew_done", False):
            wp, Rw = L.wrist_tf()
            pb, Rb = self.bottle_tf()
            Rh_des = Rb @ self.held_ref[1].T
            wp_des = pb + Rb @ [0, 0, 0.09] - Rh_des @ self.held_ref[0]
            e = wp_des - wp
            if HOLD_KI > 0:
                gp_c = gp_c + np.clip(HOLD_KI * e, -0.002, 0.002)
                self.command(L, gp_c, R_c)
            yield

    # ------------------------------------------------------------------ left: lift, pour, put back
    def mouth_in_hand(self):
        wp, Rw = self.L.wrist_tf()
        pb, Rb = self.bottle_tf()
        return Rw.T @ (pb + Rb[:, 2] * Z_MOUTH - wp), Rw.T @ Rb

    def hand_for_bottle(self, mouth_w, Rb_w):
        """Hand grasp-point target + rotation that put the bottle's mouth at mouth_w with rotation Rb_w, using the
        measured in-hand pose of the bottle (re-estimated every step, as a person corrects by eye)."""
        m_h, Rrel = self.mouth_in_hand()
        Rh = Rb_w @ Rrel.T
        wrist = mouth_w - Rh @ m_h
        return wrist + Rh @ self.L.grasp_local, Rh

    def prog_pour(self):
        L = self.L
        w = self.water
        self.water_active = True
        self.st["slip_mm"] = 0.0
        self.mark_held()                                          # pour-phase slip is measured from here
        g = np.array([GLASS_XY[0], GLASS_XY[1], TABLE_Z])
        pb0, Rb0 = self.bottle_tf()
        self.bottle_home = getattr(self, "bottle_table", None) or (pb0.copy(), Rb0.copy())
        u = g[:2] - pb0[:2]
        u = np.r_[u / np.linalg.norm(u), 0.0]
        k = np.cross([0, 0, 1.0], u)

        def mouth_target(th):
            return g + [0, 0, G_H + POUR_CLEAR + 0.17 * max(0.0, np.cos(th))] - u * POUR_BACK

        self.caption = "Left hand: lifting the open bottle"
        self.focus = "grip"
        gp, Rh = self.hand_for_bottle(pb0 + Rb0[:, 2] * Z_MOUTH + [0, 0, 0.10], Rb0)
        yield from self.move(L, gp, Rh, 1.5)
        self.caption = "Left hand: carrying the bottle over the glass"
        gp, Rh = self.hand_for_bottle(mouth_target(0.0), np.eye(3) @ Rb0)
        yield from self.move(L, gp, Rh, 2.0)
        # tilt: fast until the water starts to flow, then flow control; stop early by the drops in flight
        self.focus = "pour"
        th, phase = 0.0, "tilt"
        target_drops = self.target_fill / 100.0 * G_CAP_DROPS
        hist = []
        th_onset = None
        t_pour0 = self.t
        while True:
            n_out = int((~w.inb).sum())
            hist.append(n_out)
            q_meas = (hist[-1] - hist[-11]) / (10 * CDT) if len(hist) > 10 else 0.0
            c = w.counts()
            pred = c["glass"] + c["falling"]
            if phase == "tilt":
                th += np.radians(30.0 if th < np.radians(60.0) else 8.0) * CDT / self.slow_factor()    # creep up to the onset
                if n_out > 2:
                    phase, th_onset = "flow", th
            elif phase == "flow":
                th += np.radians(float(np.clip(0.25 * (Q_DES - q_meas), -15.0, 12.0))) * CDT
                if pred >= target_drops - LEAD_S * max(q_meas, 20.0):
                    phase = "stop"
                    t_stop = self.t
            if phase == "stop":
                th = max(0.0, th - np.radians(float(E("BP_BACK_RATE", 45.0))) * CDT / self.slow_factor())
                if th <= np.radians(30.0) and self.t - t_stop > 1.0:
                    break
            th = float(np.clip(th, 0.0, np.radians(150.0)))
            self.caption = (f"Left hand: pouring - tilt {np.degrees(th):.0f} deg, flow {q_meas * V_DROP * 1e6:.0f} mL/s, "
                            f"glass {w.fill_pct():.0f} % (target {self.target_fill:.0f} %)")
            if phase == "stop":
                self.caption = f"Left hand: target reached - tilting back (glass {w.fill_pct():.0f} %)"
            gp, Rh = self.hand_for_bottle(mouth_target(th), axis_rot(k, th) @ Rb0)
            self.command(L, gp, Rh)
            self.pour_log.append((self.t, th, q_meas, c["glass"], c["falling"], c["spilled"]))
            yield
            if self.t - t_pour0 > 25.0:
                break
        self.st["pour_time"] = self.t - t_pour0
        self.st["th_onset_deg"] = float(np.degrees(th_onset)) if th_onset is not None else None
        # upright, back to the table, let go
        self.caption = "Left hand: bottle upright, putting it back down"
        gp, Rh = self.hand_for_bottle(mouth_target(0.0), Rb0)
        yield from self.move(L, gp, Rh, 1.2)
        yield from self.wait(0.8)                           # let the last drops land
        pbh, Rbh = self.bottle_home
        gp, Rh = self.hand_for_bottle(pbh + Rbh[:, 2] * Z_MOUTH + [0, 0, 0.03], Rbh)
        yield from self.move(L, gp, Rh, 2.0)
        # lower slowly until the bottle touches the table, then let go at once (do not press it into the table:
        # the table's push would be read as load and squeezed against)
        for k in range(int(2.0 / CDT)):
            pb, _ = self.bottle_tf()
            if pb[2] < TABLE_Z + 0.003:
                break
            gp, Rh = self.hand_for_bottle(pbh + Rbh[:, 2] * Z_MOUTH + [0, 0, 0.03 - 0.03 * min(1.0, k * CDT / 1.5)], Rbh)
            self.command(L, gp, Rh)
            yield
        self.st["spill_pour_drops"] = int(self.water.counts()["spilled"])
        # stand it upright on the table and let it settle before opening
        self.caption = "Left hand: bottle standing on the table, settling"
        for _ in range(int(1.5 / CDT)):
            gp, Rh = self.hand_for_bottle(self.bottle_tf()[0] + Rbh[:, 2] * Z_MOUTH, Rbh)
            self.command(L, gp, Rh)
            yield
            if np.degrees(np.arccos(min(1.0, self.bottle_tf()[1][2, 2]))) < 3.0 and _ > int(0.4 / CDT):
                break
        self.caption = "Left hand: let go - easing the fingertips off"
        self.grip_on = False
        self.held = False
        sq0 = self.sq.copy()
        n_e = int(0.8 / CDT)
        for k in range(1, n_e + 1):
            sq = sq0 + (np.array([-0.25] * 4) - sq0) * (k / n_e)
            for j, f in enumerate(("thumb", "index", "middle", "ring")):
                sl = FSL[f]
                L.q[sl] = self.q_grip[sl] + self.d_grip[sl] * sq[j]
            yield
        self.stick_off()
        self.caption = "Left hand: let go"
        L.set_stiffness(OPEN_STIFF)
        yield from self.move(L, L.gp_t, quat_to_R(L.rot_t), 1.0, q=np.array(LG_OPEN))
        n = quat_to_R(L.rot_t) @ np.array([0.0, -1.0, 0.0])
        yield from self.move(L, L.gp_t - 0.02 * n + [0, 0, 0.05], quat_to_R(L.rot_t), 0.8)
        yield from self.move(L, L.gp_t - 0.08 * n + [0, 0, 0.03], quat_to_R(L.rot_t), 0.8)
        self.caption = "Done"
        yield from self.wait(0.8)

    # ------------------------------------------------------------------ the whole task
    def episode(self):
        self.run(self.prog_left_grip())
        self.run(self.prog_left_lift())
        self.st["cap_t0"] = self.t
        self.unscrew_done = False
        self.run(self.prog_unscrew_and_flag(), self.hold_track())
        if not self.th_free or self.abort:
            return self.summary()
        # the grip crept on the standing bottle during the twisting: let go and take a fresh grip before lifting
        self.st["slip_unscrew_mm"] = self.st["slip_mm"]
        self.run(self.prog_pour())
        return self.summary()

    def summary(self):
        c = self.water.counts()
        st = self.st
        out = dict(cap_open=bool(self.th_free), cap_time=(st["cap_t1"] - st["cap_t0"]) if st.get("cap_t1") else None,
                   cap_grips=st["cap_regrasps"], fill_pct=self.water.fill_pct(), target_pct=self.target_fill,
                   fill_err_pct=self.water.fill_pct() - self.target_fill, spilled_mL=c["spilled"] * V_DROP * 1e6,
                   spilled_drops=c["spilled"], spill_pour_mL=self.st.get("spill_pour_drops", c["spilled"]) * V_DROP * 1e6,
                   bottle_upright_end=bool(self.bottle_tf()[1][2, 2] > 0.9), in_glass_mL=c["glass"] * V_DROP * 1e6, slip_mm=st["slip_mm"],
                   slip_unscrew_mm=st.get("slip_unscrew_mm"), dent_mm=st["dent_mm"], crushed=st["crushed"], tip_pct=100.0 * st["tip_ticks"] / max(1, st["held_ticks"]),
                   drop=bool(st["drop"]), max_tipF=st["max_tipF"], pour_time=st.get("pour_time"),
                   caution_max=self.st.get("caution_max", 1.0), cap_lift_attempts=self.st.get("cap_lift_attempts"),
                   cap_on_table=bool(self.cap_tf()[0][2] < TABLE_Z + 0.02), mu_est=self.grip.mu_est, slip_events=self.grip.slip_events, sim_time=self.t)
        if getattr(self, "grip_log", None):
            F = np.array([r[1] for r in self.grip_log])
            out["grip_F_mean"] = float(F.sum(1).mean())
            out["thumb_F_mean"] = float(F[:, 0].mean())
        return out
