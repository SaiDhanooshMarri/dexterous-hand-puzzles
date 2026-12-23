"""WHITEBOARD: write, erase, rewrite. Two floating Wuji Hand 2 hands (SuperDex physics) at a desk easel whiteboard.

Concepts used: precision / tripod grasp from the human grasp taxonomies (Napier 1956; Cutkosky 1989; Feix et al.
2016), force control of the contact force by a PI loop on the commanded depth (impedance / hybrid force-position
control: Hogan 1985; Raibert and Craig 1981), a tactile slip reflex (grip force raised when the touch image shows
incipient slip, after Johansson and Westling 1984), residual RL on top of a scripted controller (Johannink et al.
2019; Silver et al. 2018) trained with PPO (Schulman et al. 2017; Stable-Baselines3). Wuji Hand 2 model and
SuperDex physics: see THIRD_PARTY_NOTICES.md.

Scene (all physics in SuperDex, MuJoCo only draws it, see render_whiteboard.py):
  * a whiteboard (56 x 38 cm, melamine) on a desk easel, leaning back 25 deg, static, with a pen tray
  * a whiteboard marker (13.5 cm, 1.7 cm barrel, posted cap 1.86 cm, felt nib), standing tip-down in a pen cup
  * a board eraser (12 x 5 x 3 cm: felt pad + wooden top with a finger groove along both long sides), on the table

RIGHT hand: fingertip tripod on the marker's back end (thumb pad behind it, index + middle fingertip pads in front,
  ring and little finger curled away), lifts it out of the cup, turns it to the board and writes with force control
  of the measured nib force.
LEFT hand: thumb pad in the near groove, index / middle / ring fingertip pads in the far groove (how a person holds a
  board eraser, without the palm), turns it flat to the board, presses with force + flatness control and rubs.

Ink is task state, not physics: when the nib presses on the board above INK_F, a dot of ink is laid at the nib's
contact point (board frame); consecutive dots of one stroke are joined. Ink under the eraser's loaded felt contact
points fades with (local pressure x sliding distance). The renderer draws every dot / segment as a thin flat geom.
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

import grasp_carry_env as gce  # noqa: E402
from grasp_carry_env import DT, SUB, quat_to_R, smooth  # noqa: E402
from two_hand_wipe_env import (LEFT_ASSET, RIGHT_ASSET, Hand, mat_to_quat, rot_angle_deg, rot_blend,  # noqa: E402
                               rot_x, rot_y, rot_z)
import whiteboard_strokes as wbs  # noqa: E402

E = os.environ.get
TABLE_Z = 0.75
# ---------------------------------------------------------------- board (static, on an easel)
BETA = np.radians(float(E("WB_BETA", 25.0)))          # lean back from vertical
BW, BH, BT = 0.56, 0.38, 0.012                          # surface width (u), height (v), thickness
B_BOTTOM = np.array([0.58, 0.0, TABLE_Z + 0.07])        # centre of the surface's bottom edge (above the pen tray)
U_AX = np.array([0.0, -1.0, 0.0])                       # board u: to the right as seen from the robot
V_AX = np.array([np.sin(BETA), 0.0, np.cos(BETA)])      # board v: up the surface
N_AX = np.cross(U_AX, V_AX)                             # out of the surface, towards the robot
RB = np.column_stack([U_AX, V_AX, N_AX])
B_O = B_BOTTOM + V_AX * BH / 2                          # surface centre = board frame origin
BOARD_FRICTION = 0.25                                   # melamine
# ---------------------------------------------------------------- marker (local frame: origin at the nib tip, +z to the cap end)
MK_CAP_R = float(E("WB_CAP_R", 0.93))                   # posted cap radius [cm] (the tripod holds the cap)
MK_RING_Z = [float(x) for x in E("WB_RING", "").split(",")] if E("WB_RING", "") else []
MK_RING_R = float(E("WB_RING_R", 1.10))
# a raised grip ring on the cap just below the tripod: the fingertips rest on its top, so the writing force cannot push
# the marker up through the fingers (without it the marker crept 8 mm into the hand over one word)
MK_RING = ([(MK_RING_Z[0], MK_CAP_R), (MK_RING_Z[0] + 0.1, MK_RING_R), (MK_RING_Z[1] - 0.05, MK_RING_R), (MK_RING_Z[1], MK_CAP_R)]
           if MK_RING_Z else [])
MK_PROFILE = [(0.0, 0.18), (0.12, 0.23), (0.55, 0.25), (0.60, 0.42), (1.30, 0.62), (1.60, 0.80), (1.70, 0.85),
              (10.0, 0.85), (10.0, MK_CAP_R)] + MK_RING + [(13.2, MK_CAP_R), (13.5, MK_CAP_R - 0.23), (13.5, 0.0)]       # (z, r) [cm]
MK_LEN = 0.135
MK_GRIP = float(E("WB_MK_GRIP", 0.110))                 # tripod height on the marker (2.5 cm from its end; at 0.121 the grip was marginal and the marker dropped in some runs)
MK_DENSITY = float(E("WB_MK_DENSITY", 550.0))
MK_FRICTION = float(E("WB_MK_FRICTION", 1.2))           # soft-touch barrel / cap
NIB_PENALTY = float(E("WB_NIB_PENALTY", 5e10))           # felt nib on the board: a softer penalty contact
NIB_FRICTION = 0.22
# ---------------------------------------------------------------- eraser (local: origin at the felt face centre, x = length, z = up)
ER_L = 0.12
# right half of the cross-section (y, z) [cm]: felt + wooden base 5 cm wide, and a grip bar along the top (2.2 cm wide,
# chamfered), like the handle of many whiteboard erasers. A groove-and-lip body held across its 5 cm width failed:
# the fingertips landed on the top face or the lip in every probe (see WHITEBOARD_NOTES.md)
ER_PROFILE_R = [(2.5, 0.0), (2.5, 1.6), (1.1, 1.75), (1.1, 3.85), (0.75, 4.1)]
ER_FELT_Z = 0.009                                       # felt layer thickness (drawn darker)
ER_GROOVE_Z = float(E("WB_ER_GRIP_Z", 0.032))          # grip height on the bar (0.9 cm below its top)
ER_DENSITY = float(E("WB_ER_DENSITY", 150.0))
ER_FRICTION = float(E("WB_ER_FRICTION", 1.0))           # lacquered wood + fingertip skin
FELT_PENALTY = float(E("WB_FELT_PENALTY", 5e7))
FELT_FRICTION = float(E("WB_FELT_MU", 0.45))
ER_KT = float(E("WB_ER_KT", 0.15))                      # flatness feedback gain per control step
# ---------------------------------------------------------------- props on the table
CUP_XY = np.array([0.30, -0.24])                       # pen holder (the marker stands tip-down in its bore)
CUP_H = 0.075
CUP_PHYS = int(E("WB_CUP_PHYS", 0))                    # 1: a real bore collider (jammed / tilted the marker in 5 of 5 probes);
                                                       # 0: the holder is a kinematic hold until the hand lifts the marker
CUP_PROFILE = [(0.0, 0.0), (0.0, 3.2), (7.5, 3.2), (7.5, 1.1), (0.5, 1.1), (0.5, 0.0)]   # (z, r) cm: a block with a bore
ER_XY = np.array([0.30, 0.20])                         # eraser start (felt down, length along y)
# ---------------------------------------------------------------- hands
R_ROT0 = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)   # palm down, fingers +x, thumb +y
L_ROT0 = np.column_stack([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).astype(float)   # palm down, fingers +x, thumb -y
GRIP_STIFF = float(E("WB_GRIP_STIFF", 30.0))
OPEN_STIFF = 3.0
# right tripod (20 joints: thumb cmc flex, cmc abd, mcp, ip; then index, middle, ring, pinky: mcp, abd, pip, dip)
CURL_AWAY = [1.2, 0.0, 1.3, 0.9]                        # ring / little finger curled into the palm, away from the object
R_OPEN = [0.6, -0.30, 0.0, 0.0] + [0.7, 0.0, 0.1, 0.05] * 2 + CURL_AWAY * 2
R_CLOSE = ([float(x) for x in E("WB_RC_TH", "1.40,-0.50,0.30,0.30").split(",")]
           + [float(x) for x in E("WB_RC_IX", "1.20,0.0,1.30,1.00").split(",")]
           + [float(x) for x in E("WB_RC_MD", "1.30,0.0,1.10,0.80").split(",")] + CURL_AWAY * 2)
R_OFF = np.array([float(x) for x in E("WB_R_OFF", "0,0,-0.041").split(",")])                   # tripod point - grasp point when closed [m] (as the duster v3)
# left eraser grip: thumb in the near groove, index / middle / ring in the far groove, little finger curled away
L_OPEN = ([float(x) for x in E("WB_L_OPEN_TH", "0.6,-0.30,0.0,0.0").split(",")]
          + [float(x) for x in E("WB_L_OPEN_F", "0.7,0.0,0.1,0.05").split(",")] * 3 + CURL_AWAY)
L_CLOSE = [float(x) for x in E("WB_L_CLOSE_TH", "1.40,-0.50,0.30,0.30").split(",")] + \
    [float(x) for x in E("WB_L_CLOSE_F", "1.30,0.0,1.10,0.80").split(",")] * 3 + CURL_AWAY
L_OFF = np.array([float(x) for x in E("WB_L_OFF", "0.0,0.0,-0.033").split(",")])   # grip point - grasp point [m]
SQUEEZE = float(E("WB_SQUEEZE", 0.12))
L_RING = int(E("WB_L_RING", 0))
ER_HOLD = int(E("WB_ER_HOLD", 1))                       # kinematic rest while the fingers close (as the pen holder)
ER_BRACE = int(E("WB_ER_BRACE", 1))
BRACE_Q = [float(x) for x in E("WB_BRACE_Q", "1.10,0.0,0.80,0.60").split(",")]
BRACE_EXTRA = float(E("WB_BRACE_EXTRA", 0.10))
L_PITCH = np.radians(float(E("WB_L_PITCH", 0.0)))                         # the ring finger joins index + middle in the far groove
TH_FIRST = int(E("WB_TH_FIRST", 0))                     # place the thumb first, then close index + middle onto it                  # past first touch [rad]
# ---------------------------------------------------------------- writing / erasing
INK_F = 0.15                                            # nib force that leaves ink [N]
PEN_F = float(E("WB_PEN_F", 1.0))                       # nib force target [N]
PEN_BAND = (0.3, 2.5)
ER_F = float(E("WB_ER_F", 2.5))                         # eraser press target [N]
ER_D0, ER_KP, ER_KI = 0.004, 0.0015, 0.006               # eraser press depth: nominal [m], PI gains [m/N, m/(N s)]
ER_LANES = [float(x) for x in E("WB_ER_LANES", "-0.013,0.002").split(",")]   # eraser-centre heights (board v) of the strokes
ER_REESTIMATE = int(E("WB_ER_REEST", 1))
ER_U = float(E("WB_ER_U", 0.115))                      # stroke half-length of the eraser centre [m]
ER_REPS = int(E("WB_ER_REPS", 2))                       # strokes per lane
ER_V = float(E("WB_ER_V", 0.07))                        # rubbing speed [m/s]
ER_SCRUB_R, ER_SCRUB_HZ = float(E("WB_SCRUB", 0.006)), 1.2                    # small circles on top of the strokes
ER_K = float(E("WB_ER_K", 40.0))                                           # erase rate: d(alpha) = slide [m] x (pressure - P0) [Pa] / ER_K
ER_P0 = 80.0
ER_R = 0.006                                            # pressure footprint radius per ink dot [m]
LETTER_H = float(E("WB_LETTER_H", 0.05))
WORD_OLD, WORD_NEW = E("WB_OLD", "HELLO"), E("WB_NEW", "ROBOT")
# baseline of the new word: lower on the board, the height every writing probe used. At the old word's height
# (v0 = -0.03) the turn of the marker towards the board knocked it out of the grip in two full runs.
NEW_V0 = float(E("WB_NEW_V0", -0.12))
WB_OVERLAP = int(E("WB_OVERLAP", 0))                    # 1: take the marker while the left hand parks the eraser
TOUCH_N = 0.3
N_INK_MAX = 3000


def lathe_mesh(profile, n=16):
    """Closed surface of revolution about z: profile = [(z, r) cm], first / last r may be 0 (pole) or > 0 (flat cap)."""
    v, f = [], []
    rings = []
    ang = 2 * np.pi * np.arange(n) / n
    for z, r in profile:
        z, r = z / 100, r / 100
        if r <= 0:
            rings.append(("pole", len(v)))
            v.append((0.0, 0.0, z))
        else:
            rings.append(("ring", len(v)))
            v += [(r * np.cos(a), r * np.sin(a), z) for a in ang]
    if rings[0][0] == "ring":                                  # flat start cap
        c = len(v)
        v.append((0.0, 0.0, profile[0][0] / 100))
        rings.insert(0, ("pole", c))
    if rings[-1][0] == "ring":
        c = len(v)
        v.append((0.0, 0.0, profile[-1][0] / 100))
        rings.append(("pole", c))
    vv = np.array(v)
    zr = [(profile[0][0] / 100, 0.0)] + [(z / 100, r / 100) for z, r in profile]
    if profile[0][1] <= 0:
        zr = zr[1:]
    if profile[-1][1] > 0:
        zr.append((profile[-1][0] / 100, 0.0))
    for (ka, a), (kb, b), (z0, r0), (z1, r1) in zip(rings[:-1], rings[1:], zr[:-1], zr[1:]):
        for i in range(n):
            j = (i + 1) % n
            if ka == "pole" and kb == "ring":
                tri = [(a, b + i, b + j)]
            elif ka == "ring" and kb == "pole":
                tri = [(a + i, b, a + j)]
            elif ka == "ring" and kb == "ring":
                tri = [(a + i, a + j, b + j), (a + i, b + j, b + i)]
            else:
                tri = []
            am = 0.5 * (ang[i] + ang[i] + 2 * np.pi / n)
            want = (z1 - z0) * np.array([np.cos(am), np.sin(am), 0.0]) + np.array([0.0, 0.0, -(r1 - r0)])
            for t in tri:
                p = vv[list(t)]
                nrm = np.cross(p[1] - p[0], p[2] - p[0])
                f.append(t if nrm @ want > 0 else (t[0], t[2], t[1]))
    v, f = np.array(v, np.float32), np.array(f, np.int32)
    p = v[f]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 0]).sum() / 6
    assert vol > 0, vol
    return v, f


ER_W = 0.05                                             # eraser width
ER_BASE_H = 0.016                                       # felt (0.9 cm) + wooden base
ER_HANDLE = [float(x) for x in E("WB_ER_HANDLE", "0.036,0.022,0.041").split(",")]   # handle block: length, width, top height


def eraser_mesh(nx=24, ny=10):
    """Board eraser: a 12 x 5 x 1.6 cm base (fine felt grid on the bottom, z = 0) with a handle block on top (5 cm long,
    2.2 cm wide, top at 4.1 cm with a 3 mm chamfer). One closed, outward-oriented surface."""
    L2, W2, h1 = ER_L / 2, ER_W / 2, ER_BASE_H
    hl, hw, h2 = ER_HANDLE[0] / 2, ER_HANDLE[1] / 2, ER_HANDLE[2]
    ch = 0.003
    v, f = [], []
    idx = {}
    for i in range(nx + 1):
        for j in range(ny + 1):
            idx[i, j] = len(v)
            v.append((-L2 + 2 * L2 * i / nx, -W2 + 2 * W2 * j / ny, 0.0))
    O = [len(v) + k for k in range(4)]
    v += [(-L2, -W2, h1), (L2, -W2, h1), (L2, W2, h1), (-L2, W2, h1)]
    I = [len(v) + k for k in range(4)]
    v += [(-hl, -hw, h1), (hl, -hw, h1), (hl, hw, h1), (-hl, hw, h1)]
    T = [len(v) + k for k in range(4)]
    v += [(-hl, -hw, h2 - ch), (hl, -hw, h2 - ch), (hl, hw, h2 - ch), (-hl, hw, h2 - ch)]
    C = [len(v) + k for k in range(4)]
    v += [(-hl + ch, -hw + ch, h2), (hl - ch, -hw + ch, h2), (hl - ch, hw - ch, h2), (-hl + ch, hw - ch, h2)]
    vv = np.array(v)
    cen = np.array([0.0, 0.0, h1 / 2])

    def tri(a, b, c, want=None):
        nrm = np.cross(vv[b] - vv[a], vv[c] - vv[a])
        if want is None:
            want = vv[[a, b, c]].mean(0) - cen
        f.append((a, b, c) if nrm @ np.asarray(want, float) > 0 else (a, c, b))
    for i in range(nx):                                          # felt bottom grid
        for j in range(ny):
            tri(idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], (0, 0, -1))
            tri(idx[i, j], idx[i + 1, j + 1], idx[i, j + 1], (0, 0, -1))
    sides = [([idx[i, 0] for i in range(nx + 1)], O[0], O[1], (0, -1, 0)),
             ([idx[nx, j] for j in range(ny + 1)], O[1], O[2], (1, 0, 0)),
             ([idx[i, ny] for i in range(nx, -1, -1)], O[2], O[3], (0, 1, 0)),
             ([idx[0, j] for j in range(ny, -1, -1)], O[3], O[0], (-1, 0, 0))]
    for e, ta, tb, want in sides:                                # base sides: fans from the two top corners
        m = len(e) - 1
        for k in range(m):
            tri(e[k], e[k + 1], tb if k >= m // 2 else ta, want)
        tri(e[m // 2], tb, ta, want)
    for k in range(4):                                           # base top: annulus round the handle
        a, b = k, (k + 1) % 4
        tri(O[a], O[b], I[b], (0, 0, 1))
        tri(O[a], I[b], I[a], (0, 0, 1))
        nrm = [(0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0)][k]
        tri(I[a], I[b], T[b], nrm)                               # handle sides
        tri(I[a], T[b], T[a], nrm)
        tri(T[a], T[b], C[b], np.r_[nrm[:2], 1.0])                # chamfer
        tri(T[a], C[b], C[a], np.r_[nrm[:2], 1.0])
    tri(C[0], C[1], C[2], (0, 0, 1))
    tri(C[0], C[2], C[3], (0, 0, 1))
    v, f = np.array(v, np.float32), np.array(f, np.int32)
    p = v[f]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 0]).sum() / 6
    assert vol > 0, vol
    return v, f


def board_uv(p):
    """World point -> board (u, v, height above the surface)."""
    return RB.T @ (np.asarray(p, float) - B_O)


def board_pt(u, v, h=0.0):
    return B_O + RB @ np.array([u, v, h])


def rot_between(a, b):
    """Smallest rotation taking unit vector a to unit vector b."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    w = np.cross(a, b)
    s, c = np.linalg.norm(w), float(a @ b)
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / s
    ang = np.arctan2(s, c)
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


class Ink:
    """Ink dots on the board, in board (u, v) [m]. link[i]: dot i is joined to dot i - 1 by a stroke segment."""

    def __init__(self):
        self.u = np.zeros(N_INK_MAX)
        self.v = np.zeros(N_INK_MAX)
        self.a = np.zeros(N_INK_MAX)
        self.link = np.zeros(N_INK_MAX, bool)
        self.kind = np.zeros(N_INK_MAX, np.int8)               # 0 = pre-written (to erase), 1 = written now
        self.n = 0

    def add(self, u, v, joined, kind):
        if self.n >= N_INK_MAX:
            return
        i = self.n
        if joined and i > 0 and np.hypot(u - self.u[i - 1], v - self.v[i - 1]) < 0.0008:
            return                                              # nib barely moved: no new dot
        self.u[i], self.v[i], self.a[i], self.link[i], self.kind[i] = u, v, 1.0, joined and i > 0, kind
        self.n += 1

    def prewrite(self, strokes, rng, step=0.003, jitter=0.0004):
        for s in strokes:
            p = wbs.resample(s, step)
            p = p + rng.normal(0, jitter, p.shape)
            for k, (u, v) in enumerate(p):
                self.add(u, v, k > 0, 0)

    def erase(self, cu, cv, f, slide):
        """Contact points (board uv, normal force [N]) of the loaded felt, eraser in-plane slide this step [m]."""
        n = self.n
        if n == 0 or len(f) == 0 or slide <= 0:
            return
        live = np.nonzero(self.a[:n] > 0)[0]
        if len(live) == 0:
            return
        du = self.u[live, None] - cu[None, :]
        dv = self.v[live, None] - cv[None, :]
        near = (du * du + dv * dv) < ER_R * ER_R
        P = (near * f[None, :]).sum(1) / (np.pi * ER_R * ER_R)    # local pressure [Pa]
        self.a[live] = np.clip(self.a[live] - slide * np.maximum(0.0, P - ER_P0) / ER_K, 0.0, 1.0)

    def points(self, kind, dense=0.001):
        """Ink as dense points (segments sampled every `dense` m), alpha-weighted visibility > 0.5."""
        n = self.n
        out = []
        for i in range(n):
            if self.kind[i] != kind or self.a[i] < 0.5:
                continue
            out.append((self.u[i], self.v[i]))
            if self.link[i] and self.a[i - 1] >= 0.5 and self.kind[i - 1] == kind:
                d = np.hypot(self.u[i] - self.u[i - 1], self.v[i] - self.v[i - 1])
                for s in np.arange(dense, d, dense) / max(d, 1e-9):
                    out.append((self.u[i - 1] + s * (self.u[i] - self.u[i - 1]), self.v[i - 1] + s * (self.v[i] - self.v[i - 1])))
        return np.array(out).reshape(-1, 2)


def writing_metrics(ink, strokes, tol=0.003):
    """Accuracy of the written ink against the target strokes: mean / 95th pct distance of ink to the target path
    [mm], coverage = % of the target path with ink within `tol`."""
    tgt = np.vstack([wbs.resample(s, 0.001) for s in strokes])
    pts = ink.points(1)
    if len(pts) == 0:
        return dict(ink_err_mm=float("nan"), ink_err95_mm=float("nan"), coverage=0.0, ink_cm=0.0)
    d_ink = np.sqrt(((pts[:, None, :] - tgt[None, :, :]) ** 2).sum(-1)).min(1)
    d_tgt = np.sqrt(((tgt[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).min(1)
    return dict(ink_err_mm=float(d_ink.mean() * 1000), ink_err95_mm=float(np.percentile(d_ink, 95) * 1000),
                coverage=float((d_tgt < tol).mean()), ink_cm=len(pts) * 0.1)


class WhiteboardScene:
    """SuperDex scene: table, easel board, marker, eraser, two floating hands; sensing; ink. No task logic."""

    def __init__(self, seed=0):
        import superdex.physics as sdp
        import superdex.robotics as sdr

        import openarm_pick_place as opp
        from materials import box_tri_mesh, contact_params
        self.sdp, self.sdr, self.opp = sdp, sdr, opp
        if not getattr(WhiteboardScene, "_sdp_ready", False):
            sdp.initialize(num_worker_threads=0)
            WhiteboardScene._sdp_ready = True
        self.rng = np.random.default_rng(seed)
        sc = self.scene = sdp.create_scene("whiteboard")
        sc.set_gravity([0, 0, -9.81])
        T = sdp.TransformRT
        self.table = sc.create_rigid_actor(name="table", shape=opp.make_box_shape([0.45, 0.55, 0.02]), is_static=True,
                                           world_from_local=T(rotation=[0, 0, 0, 1], translation=[0.45, 0.0, TABLE_Z - 0.02]))
        v, f = box_tri_mesh([BW / 2, BH / 2, BT / 2])
        c = contact_params(type("M", (), {"friction": BOARD_FRICTION})())
        self.board = sc.create_rigid_actor(
            name="board", shape=sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten()), is_static=True,
            contact=c, world_from_local=T(rotation=mat_to_quat(RB).tolist(), translation=(B_O - N_AX * BT / 2).tolist()))
        cv, cf = lathe_mesh(CUP_PROFILE, n=20)
        self.cup = sc.create_rigid_actor(
            name="cup", shape=sdp.create_tri_mesh_shape(coordinates=cv.flatten(), connectivity=cf.flatten()), is_static=True,
            contact=contact_params(type("M", (), {"friction": 0.15})()),
            world_from_local=T(rotation=[0, 0, 0, 1], translation=[CUP_XY[0], CUP_XY[1], TABLE_Z - (0.0 if CUP_PHYS else 1.0)]))
        self.shelf = sc.create_rigid_actor(name="shelf", shape=opp.make_box_shape([1.0, 1.0, 0.05]), is_static=True,
                                           world_from_local=T(rotation=[0, 0, 0, 1], translation=[3.25, 3.0, 0.90]))
        mv, mf = lathe_mesh(MK_PROFILE)
        mc = contact_params(type("M", (), {"friction": MK_FRICTION})())
        self.marker = sc.create_rigid_actor(
            name="marker", shape=sdp.create_tri_mesh_shape(coordinates=mv.flatten(), connectivity=mf.flatten()),
            density=MK_DENSITY, contact=mc, world_from_local=T(rotation=[0, 0, 0, 1], translation=[3.0, 3.0, 1.0]))
        ev, ef = eraser_mesh()
        ec = contact_params(type("M", (), {"friction": ER_FRICTION})())
        self.eraser = sc.create_rigid_actor(
            name="eraser", shape=sdp.create_tri_mesh_shape(coordinates=ev.flatten(), connectivity=ef.flatten()),
            density=ER_DENSITY, contact=ec, world_from_local=T(rotation=[0, 0, 0, 1], translation=[3.4, 3.0, 1.0]))
        for a in (self.marker, self.eraser):
            a.register_query(sdp.QueryType.CONTACT_POINTS)
            a.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
        self.board_key = hash(self.board.get_handle())
        self.marker_key = hash(self.marker.get_handle())
        self.eraser_key = hash(self.eraser.get_handle())
        self.table_key = hash(self.table.get_handle())
        self.mk_com = np.asarray(self.marker.get_rigid_center_of_mass_local(), float)
        self.er_com = np.asarray(self.eraser.get_rigid_center_of_mass_local(), float)
        for obj, pen, fr in ((self.marker, NIB_PENALTY, NIB_FRICTION), (self.eraser, FELT_PENALTY, FELT_FRICTION)):
            pc = sdp.ContactPairParamsOverride()
            pc.penalty_coefficient = float(pen)
            pc.coulomb_friction_coefficient = float(fr)
            sc.set_contact_pair_params_override(obj.get_handle(), self.board.get_handle(), pc)
        self.ctx = sdr.create_context()
        self.R = Hand(self, RIGHT_ASSET, mat_to_quat(R_ROT0), [0.30, -0.25, TABLE_Z + 0.30], OPEN_STIFF, "right")
        self.L = Hand(self, LEFT_ASSET, mat_to_quat(L_ROT0), [0.30, 0.25, TABLE_Z + 0.30], OPEN_STIFF, "left")
        self.L.grasp_local = self.L.grasp_local * np.array([1.0, -1.0, 1.0])   # the left palm faces local -y
        for H in (self.R, self.L):
            H.q = np.zeros(20)
            H.gp_t, H.rot_t = None, None
        self.ink = Ink()
        self.on_step = None
        self.sense_zero()

    # ------------------------------------------------------------------ poses
    def marker_tf(self):
        m = self.marker.get_center_of_mass_transform()
        R = quat_to_R(np.asarray(m.rotation, float))
        return np.asarray(m.translation, float) - R @ self.mk_com, R          # nib tip, rotation

    def eraser_tf(self):
        m = self.eraser.get_center_of_mass_transform()
        R = quat_to_R(np.asarray(m.rotation, float))
        return np.asarray(m.translation, float) - R @ self.er_com, R          # felt face centre, rotation

    def set_marker(self, tip, R):
        self.marker.set_center_of_mass_transform(self.sdp.TransformRT(
            rotation=mat_to_quat(R).tolist(), translation=(np.asarray(tip) + R @ self.mk_com).tolist()))
        self.marker.set_velocity([0.0] * 3, [0.0] * 3)

    def set_eraser(self, p, R):
        self.eraser.set_center_of_mass_transform(self.sdp.TransformRT(
            rotation=mat_to_quat(R).tolist(), translation=(np.asarray(p) + R @ self.er_com).tolist()))
        self.eraser.set_velocity([0.0] * 3, [0.0] * 3)

    def mk_grip_pt(self):
        p, R = self.marker_tf()
        return p + R[:, 2] * MK_GRIP

    def er_grip_pt(self):
        p, R = self.eraser_tf()
        return p + R[:, 2] * ER_GROOVE_Z

    # ------------------------------------------------------------------ stepping
    def physics(self, n=1, hook=None):
        for _ in range(n):
            for H in (self.R, self.L):
                if getattr(H, "gc", None) is not None and not H.gc["done"]:
                    self._gc_update(H)
                if H.gp_t is not None:
                    H._mount(H.gp_t, H.rot_t)
                H.apply(H.q)
            self.scene.step(DT)
            if hook is not None:
                hook()
            if getattr(self, "hold_eraser", None) is not None:
                self.set_eraser(*self.hold_eraser)
            if getattr(self, "hold_marker", None) is not None:        # the pen holder (kinematic hold, see CUP_PHYS)
                self.set_marker(*self.hold_marker)
            if self.on_step is not None:
                self.on_step()

    def command(self, H, gp, R=None, q=None):
        H.gp_t = np.asarray(gp, float)
        if R is not None:
            H.rot_t = np.asarray(mat_to_quat(R), float)
        if q is not None:
            H.q = np.asarray(q, float)

    # ------------------------------------------------------------------ sensing (once per control step)
    def sense_zero(self):
        self.pen_F, self.pen_uv, self.pen_on = 0.0, np.zeros(2), False
        self.er_F, self.er_cop, self.er_pts = 0.0, np.zeros(2), (np.zeros(0), np.zeros(0), np.zeros(0))
        self.contact = {k: dict(tip=0.0, knuckle=0.0, palm=0.0, fingers=set()) for k in ("marker", "eraser")}
        self.link_force = {}

    def _object_contacts(self, obj, key, hand):
        """Hand-link classes touching the object, and the object's contact points with the board (force ON the
        object along the board normal, position in board uv)."""
        out = dict(tip=0.0, knuckle=0.0, palm=0.0, fingers=set())
        bu, bv, bf = [], [], []
        try:
            pts = obj.get_contact_points_world()
        except self.sdp.Error:
            return out, (np.zeros(0), np.zeros(0), np.zeros(0))
        for p in pts:
            ka, kb = hash(p.actor_a), hash(p.actor_b)
            other = kb if ka == key else ka
            f = np.asarray(p.force, float)
            if ka != key:
                f = -f                                       # force ON the object
            if other == self.board_key:
                fn = float(f @ N_AX)
                if fn > 1e-5:
                    x = 0.5 * (np.asarray(p.pos_a, float) + np.asarray(p.pos_b, float))
                    q = board_uv(x)
                    bu.append(q[0])
                    bv.append(q[1])
                    bf.append(fn)
                continue
            cls = hand.link_class.get(other)
            if cls is None:
                continue
            fa = float(np.linalg.norm(f))
            self.link_force[other] = self.link_force.get(other, 0.0) + fa
            out[cls[0]] += fa
            if cls[0] != "tip":
                kn = out.setdefault("kn_links", {})
                nm = hand.link_names.get(other, "?")
                kn[nm] = kn.get(nm, 0.0) + fa
            if cls[0] == "tip":
                out["fingers"].add(cls[1])
                out.setdefault("pts", []).append((cls[1], 0.5 * (np.asarray(p.pos_a, float) + np.asarray(p.pos_b, float)), fa))
        return out, (np.array(bu), np.array(bv), np.array(bf))

    def sense(self):
        self.link_force = {}
        cm, (pu, pv, pf) = self._object_contacts(self.marker, self.marker_key, self.R)
        ce, (eu, ev, ef) = self._object_contacts(self.eraser, self.eraser_key, self.L)
        self.contact = dict(marker=cm, eraser=ce)
        self.pen_F = float(pf.sum())
        self.pen_uv = np.array([(pu * pf).sum(), (pv * pf).sum()]) / self.pen_F if self.pen_F > 1e-6 else board_uv(self.marker_tf()[0])[:2]
        self.er_F = float(ef.sum())
        self.er_pts = (eu, ev, ef)
        self.er_cop = np.array([(eu * ef).sum(), (ev * ef).sum()]) / self.er_F if self.er_F > 1e-6 else np.zeros(2)

FSL = {"thumb": slice(0, 4), "index": slice(4, 8), "middle": slice(8, 12), "ring": slice(12, 16), "pinky": slice(16, 20)}
FI = {"thumb": 0, "index": 1, "middle": 2, "ring": 3, "pinky": 4}
CDT = SUB * DT                                           # control step: 0.05 s
D0 = float(E("WB_D0", 0.004))                           # nominal nib depth below the surface [m]
KP_PEN, KI_PEN = float(E("WB_KP", 0.002)), float(E("WB_KI", 0.010))
K_POS = float(E("WB_KPOS", 0.25))                        # nib position feedback (measured nib vs target), per step
V_WRITE = float(E("WB_V", 0.05))                         # writing speed [m/s]
HOVER_PEN = 0.012
T_TURN = float(E("WB_T_TURN", 3.0))
RES_UV, RES_DEPTH = 0.002, 0.002                         # RL residual ranges: nib target offset, extra depth [m]
REESTIMATE = int(E("WB_REEST", 1))                       # re-measure the in-hand marker pose before every stroke
PEN_FINT_LIM = float(E("WB_FINT_LIM", 0.5))             # nib force PI: integrator limit [N s]
PEN_DEPTH_LIM = [float(x) for x in E("WB_DEPTH_LIM", "-0.002,0.008").split(",")]   # commanded nib depth range [m]
PEN_TILT = np.radians(float(E("WB_PEN_TILT", 10.0)))    # the cap leans this far down from the board normal


class WhiteboardTask(WhiteboardScene):
    """Task layer: guarded fingertip closes, per-hand scripted programs (generators, one yield per control step),
    force / position control, ink and erase updates, metrics."""

    def __init__(self, seed=0):
        super().__init__(seed)
        for H in (self.R, self.L):
            H.gc = None
        self.reset_scene()

    def reset_scene(self, word_old=WORD_OLD):
        self.t = 0.0
        self.ink = Ink()
        self.old_strokes = word_layout(word_old)
        self.ink.prewrite(self.old_strokes, self.rng)
        self.n_old = self.ink.n
        self.set_marker(np.r_[CUP_XY, TABLE_Z + 0.0055], np.eye(3))
        # the pen holder keeps the marker upright from the start (kinematic hold, CUP_PHYS = 0): standing free on its
        # nib it tipped over while the left hand erased, and the tripod then took it crooked and lost it on the turn
        self.hold_marker = None if CUP_PHYS else (np.r_[CUP_XY, TABLE_Z + 0.0055], np.eye(3))
        self.set_eraser(np.r_[ER_XY, TABLE_Z + 0.0005], rot_z(np.pi / 2))
        for H, rot, p in ((self.R, R_ROT0, [0.26, -0.26, TABLE_Z + 0.30]), (self.L, L_ROT0, [0.26, 0.26, TABLE_Z + 0.30])):
            H.set_stiffness(OPEN_STIFF)
            q = np.asarray(R_OPEN if H is self.R else L_OPEN, float)
            H.teleport_wrist(np.asarray(p) - rot @ H.grasp_local, mat_to_quat(rot))
            self.command(H, p, rot, q)
            H.gc = None
        self.physics(60)
        self.pen_on = False
        self.er_prev = None
        self.mk_ref = self.er_ref = None
        self.mk_held = self.er_held = False
        self.st = dict(mk_ticks=0, mk_bad=0, er_ticks=0, er_bad=0, mk_slip=0.0, mk_rot=0.0, er_slip=0.0, er_rot=0.0,
                       pen_F=[], er_F=[], breaks=0, strokes=0, mk_drop=False, er_drop=False, write_t=0.0, erase_t=0.0)
        self.sense()

    # ------------------------------------------------------------------ guarded close
    def start_close(self, H, q_open, q_close, fingers, extra=SQUEEZE, thr=0.15, steps=160, after=None):
        """after: {finger: other finger that must touch first} (e.g. the thumb is placed first, as the anvil)."""
        H.gc = dict(q_open=np.asarray(q_open, float), q_close=np.asarray(q_close, float), fingers=tuple(fingers),
                    after=dict(after or {}),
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
            dep = g["after"].get(f)
            if dep is not None and g["first"][dep] is None and g["k"] < g["steps"] // 2:
                pass                                         # waits for the anvil finger
            elif g["first"][f] is None:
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

    # ------------------------------------------------------------------ control step
    def tick(self):
        self.physics(SUB)
        self.t += CDT
        self.sense()
        st = self.st
        # ink: the nib leaves a dot where it presses; joined to the previous dot while the nib stays down
        on = self.pen_F > INK_F
        if on:
            self.ink.add(self.pen_uv[0], self.pen_uv[1], self.pen_on, 1)
        if self.mk_held and getattr(self, "writing", False):
            if self.pen_on and not on and getattr(self, "stroke_active", False):
                st["breaks"] += 1
            if self.pen_F > 0.02:
                st["pen_F"].append(self.pen_F)
        self.pen_on = on
        # erase: ink under the loaded felt fades with pressure x sliding distance
        p, _ = self.eraser_tf()
        cur = board_uv(p)[:2]
        if self.er_prev is not None and self.er_F > 0.05:
            self.ink.erase(*self.er_pts, float(np.linalg.norm(cur - self.er_prev)))
            if getattr(self, "erasing", False):
                st["er_F"].append(self.er_F)
        self.er_prev = cur
        # grip quality while held
        for name, held, H, ref in (("mk", self.mk_held, self.R, self.mk_ref), ("er", self.er_held, self.L, self.er_ref)):
            if not held or ref is None:
                continue
            c = self.contact["marker" if name == "mk" else "eraser"]
            st[name + "_ticks"] += 1
            st[name + "_bad"] += (c["knuckle"] > TOUCH_N) or (c["palm"] > TOUCH_N)
            kl = st.setdefault(name + "_kn_links", {})               # which non-fingertip links touch (step counts)
            for nm, fv in c.get("kn_links", {}).items():
                if fv > TOUCH_N:
                    kl[nm] = kl.get(nm, 0) + 1
            sl, rt = self.in_hand_slip(name)
            st[name + "_slip"] = max(st[name + "_slip"], sl)
            st[name + "_rot"] = max(st[name + "_rot"], rt)
            if sl > 30.0:
                st[name + "_drop"] = True
        self.metrics = self.live_metrics()

    def in_hand_pose(self, name):
        H = self.R if name == "mk" else self.L
        wp, Rw = H.wrist_tf()
        if name == "mk":
            gp, (_, Ro) = self.mk_grip_pt(), self.marker_tf()
        else:
            gp, (_, Ro) = self.er_grip_pt(), self.eraser_tf()
        return Rw.T @ (gp - wp), Rw.T @ Ro

    def mark_held(self, name):
        ref = self.in_hand_pose(name)
        if name == "mk":
            self.mk_ref, self.mk_held = ref, True
        else:
            self.er_ref, self.er_held = ref, True

    def in_hand_slip(self, name):
        """Displacement [mm] and rotation [deg] of the object in the hand (wrist frame) since the grip was set."""
        ref = self.mk_ref if name == "mk" else self.er_ref
        p, R = self.in_hand_pose(name)
        return float(np.linalg.norm(p - ref[0]) * 1000), rot_angle_deg(R @ ref[1].T)

    def live_metrics(self):
        st = self.st
        a0 = self.ink.a[:self.n_old]
        m = dict(erased=100 * float((a0 < 0.1).mean()) if self.n_old else 0.0)
        if self.mk_held and self.mk_ref is not None:
            m["slip"] = self.in_hand_slip("mk")[0]
        bad = st["mk_bad"] + st["er_bad"]
        n = st["mk_ticks"] + st["er_ticks"]
        if n:
            m["purity"] = 100.0 * (1 - bad / n)
        if getattr(self, "new_strokes", None) is not None and (int(round(self.t / CDT)) % 10 == 0 or not hasattr(self, "_wcov")):
            self._wcov = 100 * writing_metrics(self.ink, self.new_strokes)["coverage"] if (self.ink.kind[:self.ink.n] == 1).any() else 0.0
        if hasattr(self, "_wcov"):
            m["written"] = self._wcov
        m["focus"] = getattr(self, "focus", "")
        return m

    # ------------------------------------------------------------------ motion helpers (generators)
    def move(self, H, gp, R, T, q=None):
        """Smooth straight-line move of the grasp point (and a geodesic turn of the hand) over T seconds."""
        p0 = np.asarray(H.gp_t, float)
        R0 = quat_to_R(H.rot_t)
        n = max(1, int(round(T / CDT)))
        for k in range(1, n + 1):
            s = smooth(k / n)
            self.command(H, p0 + (np.asarray(gp) - p0) * s, rot_blend(R0, R, s), q)
            yield

    def wait(self, T):
        for _ in range(max(1, int(round(T / CDT)))):
            yield

    def run(self, *programs):
        """Run hand programs side by side (each yields once per control step) until all have finished."""
        progs = list(programs)
        while progs:
            for g in list(progs):
                try:
                    next(g)
                except StopIteration:
                    progs.remove(g)
            if progs:
                self.tick()

    # ------------------------------------------------------------------ left hand: eraser
    def prog_pick_eraser(self):
        L = self.L
        g0 = self.er_grip_pt()
        at = g0 - L_OFF
        Rg = rot_y(L_PITCH) @ L_ROT0                         # fingers pitched down: they reach the far groove
        self.caption = "Left hand: reaching for the board eraser"
        self.focus = "eraser"
        if ER_HOLD:
            self.hold_eraser = self.eraser_tf()               # the eraser sits still on its rest until lifted
        L.set_stiffness(OPEN_STIFF)
        yield from self.move(L, at + [0, 0, 0.07], Rg, 1.0, q=L_OPEN)
        yield from self.move(L, at, Rg, 0.6)
        self.caption = "Left hand: fingertip tripod on the eraser's grip bar (thumb behind, index + middle in front)"
        self.start_close(L, L_OPEN, L_CLOSE, ("thumb", "index", "middle", "ring") if L_RING else ("thumb", "index", "middle"))
        while not L.gc["done"]:
            yield
        self.er_first = dict(L.gc["first"])
        L.set_stiffness(GRIP_STIFF)
        if ER_BRACE:
            # ring + little fingertips come down onto the base top beside the handle: a second support below the pinch
            # line, so the eraser cannot pivot about the line through the thumb / index / middle contacts
            self.caption = "Left hand: ring and little fingertips brace on the eraser's back"
            q0 = L.q.copy()
            q1 = q0.copy()
            for f in ("ring", "pinky"):
                q1[FSL[f]] = BRACE_Q
            self.start_close(L, q0, q1, ("ring", "pinky"), extra=BRACE_EXTRA, steps=120)
            while not L.gc["done"]:
                yield
            self.er_brace = dict(L.gc["first"])
        yield from self.wait(0.3)
        self.hold_eraser = None
        self.caption = "Left hand: lifting the eraser"
        yield from self.move(L, at + [0, 0, 0.10], Rg, 1.0)
        yield from self.wait(0.2)
        self.mark_held("er")

    def eraser_pose_for_board(self):
        """Measured in-hand eraser pose -> hand orientation that lays the felt flat on the board, length along u."""
        L = self.L
        wp, Rw = L.wrist_tf()
        p, Re = self.eraser_tf()
        self.R_he = Rw.T @ Re
        self.off_er = Rw.T @ (p - L.grasp_point())
        best = None
        for yaw in (0.0, np.pi):
            Rd = RB @ rot_z(yaw)
            ang = rot_angle_deg(Rd @ Re.T)
            if best is None or ang < best[0]:
                best = (ang, Rd)
        self.Re_des = best[1]

    def gp_for_eraser(self, felt_w, Rh):
        return felt_w - Rh @ self.off_er

    def erase_path(self):
        """Eraser-centre path (board u, v): two lanes over the old word, back-and-forth strokes with a small circular
        scrub on top (how people rub a board)."""
        pts = []
        u0, u1 = -ER_U, ER_U
        for lane, v in enumerate(ER_LANES):
            for rep in range(ER_REPS):
                a, b = (u0, u1) if rep % 2 == 0 else (u1, u0)
                n = int(abs(b - a) / (ER_V * CDT))
                for k in range(n):
                    u = a + (b - a) * k / n
                    ph = 2 * np.pi * ER_SCRUB_HZ * len(pts) * CDT
                    pts.append((u + ER_SCRUB_R * np.cos(ph), v + 0.5 * ER_SCRUB_R * np.sin(ph)))
        return np.array(pts)

    def prog_erase(self):
        L = self.L
        self.focus = "eraser"
        self.caption = "Left hand: turning the eraser flat to the board"
        self.eraser_pose_for_board()
        path = self.erase_path()
        Rh = self.Re_des @ self.R_he.T
        yield from self.move(L, self.gp_for_eraser(board_pt(path[0][0], path[0][1], 0.05), Rh), Rh, T_TURN)
        for _ in range(2):
            self.eraser_pose_for_board()
            Rh = self.Re_des @ self.R_he.T
            yield from self.move(L, self.gp_for_eraser(board_pt(path[0][0], path[0][1], 0.03), Rh), Rh, 0.8)
        self.er_depth, self.er_int, self.er_tilt = ER_D0, 0.0, np.zeros(2)
        self.caption = "Left hand: pressing the felt flat on the board (force + flatness control)"
        n = int(0.8 / CDT)
        for k in range(1, n + 1):
            h = 0.03 * (1 - smooth(k / n)) - self.er_depth * smooth(k / n)
            self.command(L, self.gp_for_eraser(board_pt(path[0][0], path[0][1], h), Rh), Rh)
            yield
            if self.er_F > 0.5 * ER_F:
                break
        self.caption = "Left hand: erasing with back-and-forth, circular rubbing strokes"
        self.erasing = True
        self.erase_done = False
        t0 = self.t
        for k, uv in enumerate(path):
            if ER_REESTIMATE and k and k % int(1.0 / CDT) == 0:              # re-estimate the eraser's pose in the hand once a second
                yaw_des = self.Re_des.copy()
                self.eraser_pose_for_board()
                self.Re_des = yaw_des
            Rh = yield from self._erase_step(uv)
        self.st["erase_t"] = self.t - t0
        self.erasing = False
        self.erase_done = True
        self.caption = "Left hand: lifting the eraser off the board"
        top = self.gp_for_eraser(board_pt(path[-1][0], path[-1][1], 0.05), Rh)
        yield from self.move(L, top, Rh, 0.6)

    def _erase_step(self, uv, residual=None):
        """One control step of erasing: force PI on the press depth, flatness feedback (felt normal vs board normal,
        measured), optional RL residual (d_uv, d_depth, d_tilt)."""
        L = self.L
        err = ER_F - self.er_F
        self.er_int = float(np.clip(self.er_int + err * CDT, -1.0, 1.0))
        self.er_depth = float(np.clip(ER_D0 + ER_KP * err + ER_KI * self.er_int, -0.003, 0.012))
        _, Re = self.eraser_tf()
        nb = RB.T @ Re[:, 2]                                # felt normal (out of the back) in the board frame
        tilt = np.array([-np.arctan2(nb[1], nb[2]), np.arctan2(nb[0], nb[2])])
        if self.er_F > 0.3:
            self.er_tilt = np.clip(self.er_tilt - ER_KT * tilt, -np.radians(8), np.radians(8))
        d_uv, d_h, d_t = np.zeros(2), 0.0, np.zeros(2)
        if residual is not None:
            d_uv, d_h, d_t = residual
        Rd = RB @ rot_x(self.er_tilt[0] + d_t[0]) @ rot_y(self.er_tilt[1] + d_t[1]) @ (RB.T @ self.Re_des)
        Rh = Rd @ self.R_he.T
        self.command(L, self.gp_for_eraser(board_pt(uv[0] + d_uv[0], uv[1] + d_uv[1], -self.er_depth - d_h), Rh), Rh)
        self.er_tilt_now = tilt
        yield
        return Rh

    def prog_park_eraser(self):
        """Put the eraser back on the table where it was and let go."""
        L = self.L
        self.caption = "Left hand: putting the eraser down"
        Rg = rot_y(L_PITCH) @ L_ROT0
        _, Rw = L.wrist_tf()
        p, Re = self.eraser_tf()
        R_he = Rw.T @ Re
        off = Rw.T @ (p - L.grasp_point())
        Rdown = rot_z(np.pi / 2)
        Rh = Rdown @ R_he.T
        above = np.r_[ER_XY, TABLE_Z + 0.06] - Rh @ off
        yield from self.move(L, above, Rh, T_TURN)
        yield from self.move(L, above - [0, 0, 0.055], Rh, 0.8)
        self.er_held = False
        self.caption = "Left hand: releasing the eraser"
        L.set_stiffness(OPEN_STIFF)
        yield from self.move(L, above - [0, 0, 0.055], Rh, 0.4, q=L_OPEN)
        yield from self.move(L, above + [0, 0, 0.10], Rh, 0.8)
        yield from self.move(L, np.array([0.22, 0.30, TABLE_Z + 0.30]), L_ROT0, 1.0)

    # ------------------------------------------------------------------ the whole task
    def prog_left(self):
        yield from self.prog_pick_eraser()
        yield from self.prog_erase()
        yield from self.prog_park_eraser()
        self.left_done = True

    def prog_right(self, word=WORD_NEW, delay=1.5):
        yield from self.wait(delay)
        # wait (hand open, beside the pen holder) until the left hand has finished erasing, then take the marker
        # while the left hand parks the eraser. Holding the marker through the whole erase (about 20 s) let it creep
        # out of the tripod and drop (first full run, 2026-12-15).
        while not getattr(self, "erase_done" if WB_OVERLAP else "left_done", False):
            yield
        yield from self.prog_pick_marker()
        # the first letter is on the left of the board, where the left hand is still parking the eraser: wait until
        # it is clear (second full run: the hands met there and the marker was knocked out of the grip)
        while not getattr(self, "left_done", False):
            yield
        strokes = word_layout(word, v0=NEW_V0)
        yield from self.prog_write(strokes, caption=f'Right hand: writing "{word}" (nib force control, fingertip tripod)')
        self.focus = "pen"
        self.caption = f'Done: "{WORD_OLD}" erased, "{word}" written'

    def episode(self, word=WORD_NEW):
        self.erase_done = False
        self.left_done = False
        self.run(self.prog_left(), self.prog_right(word))
        return self.summary(word)

    def summary(self, word=WORD_NEW):
        st = self.st
        wm = writing_metrics(self.ink, word_layout(word, v0=NEW_V0)) if hasattr(self, "new_strokes") else {}
        pf, ef = np.array(st["pen_F"] or [np.nan]), np.array(st["er_F"] or [np.nan])
        a0 = self.ink.a[:self.n_old]
        n_mk, n_er = max(1, st["mk_ticks"]), max(1, st["er_ticks"])
        return dict(erased=float((a0 < 0.1).mean()), erase_t=st["erase_t"], er_F_mean=float(ef.mean()), er_F_std=float(ef.std()),
                    write_t=st["write_t"], pen_F_mean=float(pf.mean()), pen_F_std=float(pf.std()), breaks=st["breaks"],
                    ink_err_mm=wm.get("ink_err_mm", np.nan), ink_err95_mm=wm.get("ink_err95_mm", np.nan),
                    coverage=wm.get("coverage", 0.0), mk_slip_mm=st["mk_slip"], mk_rot_deg=st["mk_rot"],
                    er_slip_mm=st["er_slip"], er_rot_deg=st["er_rot"], mk_bad=st["mk_bad"] / n_mk, er_bad=st["er_bad"] / n_er,
                    mk_drop=bool(st["mk_drop"]), er_drop=bool(st["er_drop"]), t=self.t,
                    mk_kn_links={k: round(v / n_mk, 2) for k, v in sorted(st.get("mk_kn_links", {}).items(), key=lambda x: -x[1])[:4]},
                    er_kn_links={k: round(v / n_er, 2) for k, v in sorted(st.get("er_kn_links", {}).items(), key=lambda x: -x[1])[:4]})

    # ------------------------------------------------------------------ right hand: marker
    def prog_pick_marker(self):
        R = self.R
        tip0, _ = self.marker_tf()
        trip = tip0 + np.array([0, 0, MK_GRIP])
        at = trip - R_OFF
        self.caption = "Right hand: reaching for the marker in the pen holder"
        self.focus = "pen"
        if not CUP_PHYS:
            self.hold_marker = self.marker_tf()              # the pen holder keeps the marker upright and still
        R.set_stiffness(OPEN_STIFF)
        yield from self.move(R, at + [0, 0, 0.07], R_ROT0, 1.0, q=R_OPEN)
        yield from self.move(R, at, R_ROT0, 0.6)
        self.caption = "Right hand: fingertip tripod grasp (thumb, index, middle; guarded close, stop at first touch)"
        self.start_close(R, R_OPEN, R_CLOSE, ("thumb", "index", "middle"),
                         after={"index": "thumb", "middle": "thumb"} if TH_FIRST else None)
        while not R.gc["done"]:
            yield
        self.mk_first = dict(R.gc["first"])
        yield from self.wait(0.3)
        self.hold_marker = None                              # the holder lets go: the fingertips carry the marker
        R.set_stiffness(GRIP_STIFF)
        yield from self.wait(0.3)
        self.caption = "Right hand: lifting the marker out of the holder"
        yield from self.move(R, at + [0, 0, 0.11], R_ROT0, 0.9)
        yield from self.wait(0.2)
        self.mk_settle = self.in_hand_pose("mk")
        self.mark_held("mk")                                 # slip is measured from here (grip settled after the lift)

    def pen_pose_for_writing(self):
        """Measured in-hand marker pose -> the hand orientation that points the nib into the board (cap leaning
        PEN_TILT down) with the smallest turn from now, and the nib offset from the grasp point in the hand frame."""
        R = self.R
        wp, Rw = R.wrist_tf()
        tip, Rm = self.marker_tf()
        self.R_hp = Rw.T @ Rm
        self.off_tip = Rw.T @ (tip - R.grasp_point())
        axis = N_AX * np.cos(PEN_TILT) - V_AX * np.sin(PEN_TILT)
        Rm_des = rot_between(Rm[:, 2], axis) @ Rm
        self.Rh_write = Rm_des @ self.R_hp.T

    def gp_for_tip(self, tip_w, Rh):
        return tip_w - Rh @ self.off_tip

    def prog_write(self, strokes, caption="Right hand: writing"):
        """Turn the marker to the board, then write the strokes (prog_turn_pen + prog_strokes)."""
        yield from self.prog_turn_pen(strokes[0][0])
        yield from self.prog_strokes(strokes, caption)

    def prog_turn_pen(self, start):
        R = self.R
        self.depth, self.f_int, self.corr = D0, 0.0, np.zeros(2)
        self.pen_pose_for_writing()
        Rh = self.Rh_write
        self.focus = "pen"
        self.caption = "Right hand: turning the marker to the board"
        # a slow turn: a fast one (1.2 s) swung the marker 42 deg about the tripod's pinch axis, 3 s only 9 deg
        yield from self.move(R, self.gp_for_tip(board_pt(start[0], start[1], 0.04), Rh), Rh, T_TURN)
        yield from self.wait(0.3)
        for _ in range(2):                                   # re-measure the in-hand pose (camera) and correct the hand
            self.pen_pose_for_writing()
            Rh = self.Rh_write
            yield from self.move(R, self.gp_for_tip(board_pt(start[0], start[1], 0.04), Rh), Rh, 0.8)
            yield from self.wait(0.2)

    def prog_strokes(self, strokes, caption="Right hand: writing"):
        """Write the strokes: hover to each stroke start, touch down, follow it with nib-force PI control and nib
        position feedback, lift. The nib force is measured at the nib-board contact. self.res_action (RL residual,
        3 numbers in [-1, 1]) is applied on the contact steps when set."""
        R = self.R
        Rh = self.Rh_write
        self.new_strokes = strokes
        self.focus = "pen"
        self.caption = caption
        self.writing = True
        t0 = self.t
        tip, _ = self.marker_tf()
        cur = board_uv(tip)
        for k, s in enumerate(strokes):
            # between strokes: re-estimate the marker's pose in the hand (it creeps in the grip under the writing
            # friction; a person re-adjusts by eye) and turn the hand so the nib points into the board again
            Rh_old = Rh
            if REESTIMATE and k > 0:
                self.pen_pose_for_writing()
                Rh = self.Rh_write
                self.corr *= 0.5
            self.pen_target = np.asarray(s[0], float)
            yield from self._pen_move(cur, np.r_[s[0], HOVER_PEN], 0.10, Rh, contact=False, Rh_from=Rh_old)
            yield from self._pen_touch(s[0], Rh)
            self.stroke_active = True
            self.st["strokes"] += 1
            pts = wbs.resample(s, V_WRITE * CDT)
            for p in pts[1:]:
                self.pen_target = p
                yield from self._pen_step(p, Rh, residual=self.pen_residual())
            self.stroke_active = False
            yield from self._pen_move(np.r_[pts[-1], 0.0], np.r_[pts[-1], HOVER_PEN], 0.08, Rh, contact=False)
            cur = np.r_[pts[-1], HOVER_PEN]
        self.st["write_t"] = self.t - t0
        self.writing = False
        yield from self._pen_move(cur, np.r_[cur[:2], 0.05], 0.15, Rh, contact=False)

    def pen_residual(self):
        a = getattr(self, "res_action", None)
        if a is None:
            return None
        a = np.clip(np.asarray(a, float), -1, 1)
        return a[:2] * RES_UV, a[2] * RES_DEPTH

    def _pen_move(self, a, b, v, Rh, contact=False, Rh_from=None):
        d = np.linalg.norm(np.asarray(b[:2]) - np.asarray(a[:2])) + abs(b[2] - a[2])
        n = max(4 if Rh_from is not None else 2, int(np.ceil(d / v / CDT)))
        for k in range(1, n + 1):
            s = smooth(k / n)
            p = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * s
            Rk = Rh if Rh_from is None else rot_blend(Rh_from, Rh, s)
            self.command(self.R, self.gp_for_tip(board_pt(p[0], p[1], p[2]) + RB @ np.r_[self.corr, 0.0], Rk), Rk)
            yield

    def _pen_touch(self, uv, Rh, T=0.3):
        n = int(round(T / CDT))
        for k in range(1, n + 1):
            h = HOVER_PEN * (1 - smooth(k / n)) - self.depth * smooth(k / n)
            if self.pen_F > INK_F and k > 2:
                break
            self.command(self.R, self.gp_for_tip(board_pt(uv[0], uv[1], h) + RB @ np.r_[self.corr, 0.0], Rh), Rh)
            yield

    def _pen_step(self, uv, Rh, residual=None):
        """One control step of writing: force PI on the depth, nib position feedback, optional RL residual."""
        err = PEN_F - self.pen_F
        self.f_int = float(np.clip(self.f_int + err * CDT, -PEN_FINT_LIM, PEN_FINT_LIM))
        self.depth = float(np.clip(D0 + KP_PEN * err + KI_PEN * self.f_int, *PEN_DEPTH_LIM))
        tip, _ = self.marker_tf()
        meas = board_uv(tip)[:2]
        if self.pen_F > INK_F:                       # nib position feedback (what a camera on the board gives)
            self.corr = np.clip(self.corr + K_POS * (np.asarray(uv) - meas), -0.015, 0.015)
        d_uv, d_h = np.zeros(2), 0.0
        if residual is not None:
            d_uv, d_h = residual
        tgt = board_pt(uv[0] + d_uv[0], uv[1] + d_uv[1], -self.depth - d_h) + RB @ np.r_[self.corr, 0.0]
        self.command(self.R, self.gp_for_tip(tgt, Rh), Rh)
        yield


class Recorder:
    """Snapshots for the renderer every `every` physics steps: hand link poses, object poses, ink alphas, the
    per-link object contact force (green / red tint), captions and live metrics set by the task script."""

    def __init__(self, ws, every=8):
        self.ws, self.every, self.k = ws, every, 0
        self.links = {}
        for side, H in (("L", ws.L), ("R", ws.R)):
            pf = H.prefab
            meshes = {pf.links[i].name: str(Path(pf.links[i].render_model_file)) for i in range(len(pf.links))
                      if pf.links[i].render_model_file}
            acts = [(key, a, base) for key, a, base, cls in H.links if base in meshes]
            self.links[side] = dict(acts=acts, meshes={b: meshes[b] for _, _, b in acts}, names=[b for _, _, b in acts])
        self.rows = []
        ws.caption, ws.metrics = "", {}
        ws.on_step = self.tick

    def tick(self):
        self.k += 1
        if self.k % self.every:
            return
        self.snap()

    def snap(self):
        ws = self.ws
        fr = {}
        for side, L in self.links.items():
            tfs = [a.get_root_transform() for _, a, _ in L["acts"]]
            fr[side + "pos"] = np.array([tf.translation for tf in tfs], float)
            fr[side + "quat"] = np.array([tf.rotation for tf in tfs], float)
            fr[side + "force"] = np.array([ws.link_force.get(k, 0.0) for k, _, _ in L["acts"]], float)
        p, R = ws.marker_tf()
        fr["marker"] = np.r_[p, mat_to_quat(R)]
        p, R = ws.eraser_tf()
        fr["eraser"] = np.r_[p, mat_to_quat(R)]
        fr["ink_n"] = ws.ink.n
        fr["ink_a"] = ws.ink.a[:ws.ink.n].astype(np.float16).copy()
        fr["caption"] = ws.caption
        fr["metrics"] = dict(ws.metrics)
        fr["pen_F"], fr["er_F"] = ws.pen_F, ws.er_F
        self.rows.append(fr)

    def save(self, folder, info=None):
        import json
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        ws, rows = self.ws, self.rows
        arr = {k: np.array([r[k] for r in rows]) for k in ("Lpos", "Lquat", "Lforce", "Rpos", "Rquat", "Rforce", "marker",
                                                           "eraser", "ink_n", "pen_F", "er_F")}
        n = ws.ink.n
        alpha = np.zeros((len(rows), n), np.float16)
        for i, r in enumerate(rows):
            alpha[i, :r["ink_n"]] = r["ink_a"]
        np.savez_compressed(folder / "episode.npz", ink_u=ws.ink.u[:n], ink_v=ws.ink.v[:n], ink_link=ws.ink.link[:n],
                            ink_kind=ws.ink.kind[:n], ink_alpha=alpha, **arr)
        meta = dict(L=dict(names=self.links["L"]["names"], meshes=self.links["L"]["meshes"]),
                    R=dict(names=self.links["R"]["names"], meshes=self.links["R"]["meshes"]),
                    captions=[r["caption"] for r in rows], metrics=[r["metrics"] for r in rows],
                    every=self.every, info=info or {})
        (folder / "meta.json").write_text(json.dumps(meta, default=float))


def word_layout(word, height=LETTER_H, v0=-0.03):
    """Strokes of a word centred on the board (u) with its baseline at v0."""
    w = wbs.word_width(word, height)
    return wbs.word_strokes(word, height, origin=(-w / 2, v0))


if __name__ == "__main__":
    # M1 probe: scene builds, meshes are closed, ink deposit and erase mechanics with kinematically moved objects
    import time
    t0 = time.time()
    s = WhiteboardScene()
    print(f"built in {time.time() - t0:.1f} s; marker {s.marker.get_mass() * 1000:.1f} g, eraser {s.eraser.get_mass() * 1000:.1f} g", flush=True)
    s.ink.prewrite(word_layout(WORD_OLD), s.rng)
    n0 = s.ink.n
    rec = Recorder(s, every=4)
    s.set_marker(np.r_[CUP_XY, TABLE_Z + 0.002], np.eye(3))
    s.set_eraser(np.r_[ER_XY, TABLE_Z + 0.001], rot_z(np.pi / 2))
    s.physics(40)
    # 1) marker held kinematically, nib pressed 1.5 mm into the board, dragged along a wavy line under the word
    Rm = rot_between([0, 0, 1], N_AX)
    for k in range(120):
        u = -0.12 + 0.002 * k
        s.set_marker(board_pt(u, -0.08 + 0.01 * np.sin(k / 8), -0.0015), Rm)
        s.physics(1)
        s.sense()
        if s.pen_F > INK_F:
            s.ink.add(*s.pen_uv, True, 1)
        if k % 30 == 0:
            print(f"pen u {u * 100:5.1f} cm  F {s.pen_F:6.2f} N  uv {np.round(s.pen_uv * 100, 2)}", flush=True)
    print("ink dots written", s.ink.n - n0)
    # 2) eraser pressed flat (2 mm) and rubbed back and forth over the left half of the word
    Re = RB @ rot_z(0.0)
    prev = None
    for k in range(240):
        u = -0.09 + 0.04 * np.sin(k / 240 * 3 * 2 * np.pi)
        s.set_eraser(board_pt(u, 0.0, -0.002), Re)
        s.physics(1)
        s.sense()
        cur = board_uv(s.eraser_tf()[0])[:2]
        if prev is not None:
            s.ink.erase(*s.er_pts, float(np.linalg.norm(cur - prev)))
        prev = cur
        if k % 60 == 0:
            print(f"eraser u {u * 100:5.1f} cm  F {s.er_F:6.2f} N  felt contact points {len(s.er_pts[2])}", flush=True)
    a = s.ink.a[:n0]
    left = s.ink.u[:n0] < -0.05
    print(f"pre-written ink: left part (u < -5 cm) erased {(a[left] < 0.05).mean() * 100:.0f} %, "
          f"right part untouched {(a[~left] > 0.99).mean() * 100:.0f} %")
    s.set_eraser(board_pt(-0.09, 0.0, 0.03), Re)
    s.physics(8)
    rec.save(HERE / "render_cache" / "whiteboard_probe", info=dict(probe=True))
    print("saved probe recording", len(rec.rows), "frames")
