# Concepts used: tripod precision grasp (human grasp taxonomies, e.g. Feix et al. 2016), grip-force slip reflex (Johansson & Westling 1984), force/impedance control (Hogan 1985), residual RL (Johannink et al. 2019; Silver et al. 2018).
"""Gymnasium env: TWO-HAND WIPING. The left Wuji hand holds a light board in a fingertip grasp, the
right Wuji hand picks up a duster by its knob and wipes "dirt" off the board's top face.

Both hands float on the same compliant 3-pivot wrist mounts as grasp_carry_env.py (no arms), and both
use the same SuperDex physics, hand model and pose controller.

LEFT HAND (board holder), palm up, fingers pointing away from the robot (+x):
    The board (20 x 14 x 1 cm, light wood) rests on the four fingertips, which sit under the board's
    centre line, and the thumb pad presses down on the top face 2-3 cm in from the near edge.
    This is the "tray" grip a person uses for a clipboard or a plate: fingertips below, thumb above.
    The wrist pose is scripted (it presents the board with a random tilt), the policy may add a small
    extra tilt and squeeze the grip.

RIGHT HAND (wiper), palm down:
    v2 (default): takes the duster (7 x 7 x 2 cm felt pad, vertical octagonal handle with a collar, 27 g) from a
    stand with a scripted fingertip TRIPOD grasp (thumb pad against the index + middle pads; guarded close, each
    finger stops at first touch), lifts it and carries it over the board, then wipes a scripted zig-zag.
    v1 (TW_HANDLE=v1): a cube knob picked up with the learned grasp of grasp_carry_env.py.
    v3 grip (default, TW_GRIP=v3; TW_GRIP=v2 restores the v2 closing pose): the same duster, but the guarded close
    targets a real force-closure tripod: the thumb comes round behind the handle (cmc abduction -0.5) and the index +
    middle fingers are curled (mcp 1.3, pip 1.1, dip 0.8), so only the fingertip pads touch it. TW_HANDLE=v3 +
    TW_H_PROFILE give a free handle profile (ferrule / flange experiments), TW_REFLEX=1 a tactile grip-force reflex
    (both tried in v3 and left off: see WIPING_NOTES.md).

DIRT: a 9 x 20 grid of 1 cm cells on the board top beyond the fingertip line. A cell is cleaned when a LOADED
    contact point between the duster pad and the board lies in it while the total pad normal force is inside
    the band [F_LO, F_HI]. The force is measured from the pad's contact points (CONTACT_POINTS, as in tactile.py).

The RL policy is a RESIDUAL on the scripted controller ("align": zig-zag + force PI on the press depth + pad
tilt feedback on the wrist; "pcontrol" = the v1 force-P controller):
  action (9, in [-1, 1], low-pass filtered):
      pad offset along the board u / v (+-1 cm), press depth (+-3 mm), pad roll / pitch via the wrist (+-8 deg),
      path speed (+-40 %), board tilt by the left wrist (+-3 deg), left squeeze, right tripod squeeze
  observation (75): time / phase / progress, region, pad pose in the board frame, scripted target, pad force,
      centre of pressure, loaded area, pad + knuckle forces of both hands, board tilt and slip, duster slip
      (grip point, hand frame), 3 x 5 remaining-dirt map, depth, force integral, pad tilt, wrist tilt
      correction, previous action
  reward: + 10 x newly cleaned fraction (most of the return), force band, tilt alignment, penalties for board
      slip, knuckle contact ON the object, palm contact, jerk; -5 and the episode ends on a drop.

Episode: the right-hand pickup and carry happen in reset() (scripted or learned grasp policy); the
RL steps cover the wipe: approach 0.6 s, zig-zag 6.0 s, lift 0.4 s (140 steps at 20 Hz).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))

import grasp_carry_env as gce  # noqa: E402
from grasp_carry_env import (DT, MOUNT_DAMP, MOUNT_STIFF, PIVOTS, POWER, SUB, axis_quat,  # noqa: E402
                             command_for, finger_targets, qmul, quat_to_R, smooth)
from fingertip_slide_env import hand_link_class  # noqa: E402

LEFT_ASSET = "bots/hands/wuji_hand2_beta1/left/wuji_hand2_beta1_left.superdex_bot"
RIGHT_ASSET = gce.HAND_ASSET

# ---------------------------------------------------------------- geometry [m]
BOARD = np.array([0.16, 0.20, 0.010])           # u (depth, away from the robot), v (left-right), thickness
BOARD_DENSITY = float(os.environ.get("TW_BOARD_DENSITY", 300.0))   # light wood (paulownia / basswood)
BOARD_C = np.array([0.45, 0.0])                 # nominal board centre (x, y)
DUSTER_BASE = np.array([0.07, 0.07, 0.02])      # square pad block: 7 x 7 x 2 cm (felt bottom)
PAD_N = 14                                      # pad bottom mesh resolution (0.5 cm quads)
KNOB = 0.05                                     # v1: cube knob on top (the learned grasp's training object)
DUSTER_DENSITY = float(os.environ.get("TW_DUSTER_DENSITY", 450.0 if os.environ.get("TW_HANDLE", "v2") == "v1" else 200.0))
# v2 duster: a vertical octagonal handle, slightly tapered (wider at the base, like a brush handle), held
# like a pen by the thumb tip against the index + middle tips. Across-flats widths [m]:
HANDLE = os.environ.get("TW_HANDLE", "v2")      # "v3" (profiled handle, flange), "v2" (tapered handle) or "v1" (cube knob)
H_BOT, H_TOP = float(os.environ.get("TW_H_BOT", 0.028)), float(os.environ.get("TW_H_TOP", 0.022))
H_COLLAR = float(os.environ.get("TW_H_COLLAR", 0.030))   # a collar just below the fingertips: they rest on its top
H_CHAMFER = float(os.environ.get("TW_H_CHAMFER", 0.012))   # >0: top-face width of a chamfered handle top
H_COLLAR_GAP = float(os.environ.get("TW_H_COLLAR_GAP", 0.010))   # collar top this far below the tripod height
H_LEN = float(os.environ.get("TW_H_LEN", 0.062))  # handle length above the pad top
H_FRICTION = float(os.environ.get("TW_H_FRICTION", 1.5))                               # rubberised grip (the pad <-> board pair keeps felt friction)
H_GRASP = float(os.environ.get("TW_H_GRASP", 0.048))   # tripod centre height above the pad top (1.2 cm below the handle top)
# v3 handle profile: (height above the pad top, across-flats width) in cm, bottom to top; the last ring is the flat top.
H_PROFILE = [tuple(map(float, r.split(":"))) for r in os.environ.get("TW_H_PROFILE", "0:2.8;0.8:2.2;6.2:2.2").split(";")]
CELL = 0.01
GRID_U = (-0.01, 0.08)                          # dirty rows: beyond the fingertip support line (u > -1 cm)
GRID_V = (-0.10, 0.10)
NU, NV = 9, 20
PAD_HU, PAD_HV = DUSTER_BASE[0] / 2, DUSTER_BASE[1] / 2
REGIONS = ("all", "left", "right")              # left = +y (the robot's left), right = -y
# left hand placement, in the "palm-up" frame (side = +y, up = +z, forward = +x) [m]
L_TRAY = [0.15, 0.0, 0.20, 0.14]                # per finger: mcp flex, abd, pip, dip (flat-ish, fingertips up)
L_SPREAD = (-0.3, -0.1, 0.15, 0.3)              # abduction of index, middle, ring, pinky (left hand: - = toward the thumb)
L_THUMB_OPEN = [1.1, -1.0, 0.3, 0.3]            # thumb raised above the board
L_THUMB_PRESS = [1.1, 0.4, 0.3, 0.3]            # thumb lowered through the board: the sweep stops at first touch
L_FWD_EDGE = float(os.environ.get("TW_FWD_EDGE", 0.075))   # board near edge this far forward of the wrist
L_THUMB_EXTRA = float(os.environ.get("TW_THUMB_EXTRA", 0.03))   # thumb target this far [rad] past first touch
L_SIDE = -0.01                                  # board centre this far to the thumb side of the wrist
L_FINGER_STIFF = float(os.environ.get("TW_L_STIFF", 60.0))
L_MOUNT_STIFF = float(os.environ.get("TW_L_MOUNT", 15000.0))   # left wrist mount: 5x the other envs (a braced wrist)
R_FINGER_STIFF = 3.0                            # what the grasp policy was trained with
R_WIPE_STIFF = float(os.environ.get("TW_R_WIPE_STIFF", 30.0 if os.environ.get("TW_HANDLE", "v2") != "v1" else 10.0))   # right finger stiffness while wiping (grip firmed up)
TILT_MAX = np.radians(float(os.environ.get("TW_TILT", 7.0)))
# ---------------------------------------------------------------- forces [N]
F_LO, F_HI = 1.0, 6.0
F_TARGET = float(os.environ.get("TW_FTARGET", 1.8 if os.environ.get("TW_HANDLE", "v2") != "v1" else 2.5))
D0 = float(os.environ.get("TW_D0", 0.002))      # scripted press depth below the board surface [m]
KP = float(os.environ.get("TW_KP", 0.004))      # P-controller: m of extra depth per N of force error
KI = float(os.environ.get("TW_KI", 0.004))      # v2 "align" base: + integral term [m per N s]
K_ALIGN = float(os.environ.get("TW_KALIGN", 0.10))   # v2 "align" base: pad tilt feedback gain (per control step)
ALIGN_MAX = np.radians(float(os.environ.get("TW_ALIGN_MAX", 4.0)))                     # limit of the accumulated wrist tilt correction
PAD_PENALTY = float(os.environ.get("TW_PAD_PENALTY", 2e7))   # duster pad <-> board contact stiffness ("soft-ish" pad)
PAD_FRICTION = 0.40                             # felt on wood
# ---------------------------------------------------------------- timeline [s]
T_PICK_END = gce.T_CARRY                        # 3.6: pickup (2.2) + carry over the board (1.4)
T_APP, T_WIPE, T_LIFTW = 0.6, 6.0, 0.4
T_EP = T_APP + T_WIPE + T_LIFTW
N_STEPS = int(round(T_EP / (DT * SUB)))
HOVER = 0.04
# ---------------------------------------------------------------- residual ranges
# v2 residual ranges (the trainer no longer halves the actions): pad u / v, press depth, pad roll / pitch (wrist),
# path speed, board tilt, grip squeezes
RES_UV, RES_DEPTH, RES_TILT, RES_SPEED = 0.010, 0.003, np.radians(8), 0.4
RES_BOARD_TILT, RES_SQUEEZE = np.radians(3), 0.3
N_ACT = 9
KN_STEP = float(os.environ.get("TW_KN_STEP", 0.02))   # v3 reward: per step with a right knuckle on the duster
TOUCH_N = 0.3                                   # knuckle / palm "touching" threshold (summed link force) [N]
# tripod (pen) grasp candidates, 20 joints: thumb (cmc flex, cmc abd, mcp, ip), then index, middle, ring, pinky
# (mcp flex, abd, pip, dip). Ring + pinky stay extended, out of the way.
TRIPOD_OPEN = [0.6, -0.30, 0.0, 0.0] + [0.7, 0.0, 0.1, 0.05] * 2 + [0.0] * 8
# search grid for duster_grasp_probe.py: fingers point down (mcp ~1.3), little pip curl so the PADS face back
TRIPOD_SEARCH = [
    th + ix * 2 + [0.0] * 8
    for th in ([1.30, -0.10, 0.10, 0.20], [1.45, 0.10, 0.00, 0.20])
    for ix in ([1.10, 0.0, 0.70, 0.50], [1.25, 0.0, 0.55, 0.35], [0.95, 0.0, 0.95, 0.65])
]
SEARCH_OFFS = ([-2, -1, 0, 1], [0.0, 1.0, 2.0], [-3.0, -4.0, -5.0])   # handle tripod point - grasp point [cm]
_TH = ([1.30, -0.10, 0.10, 0.20], [1.45, 0.10, 0.00, 0.20])
_IX = ([1.10, 0.0, 0.70, 0.50], [1.25, 0.0, 0.55, 0.35], [0.95, 0.0, 0.95, 0.65])
# Guarded-close target of the tripod. v2: thumb abduction -0.3, fingers [1.6, 0.4, 0.3] (mcp, pip, dip): the thumb
# closed on the SIDE of the handle (contact azimuths thumb 99 deg, index 46, middle -69: no contact on the wrist side,
# so the handle squirted out of a thumb-middle pinch), and the straight index lay along the handle (middle segment on
# the rim). v3: thumb abduction -0.5 (the thumb comes round behind the handle: 143 deg, a real tripod) and curled
# fingers [1.3, 1.1, 0.8] (fingertip pads on the handle, middle segments angled away from it).
GRIP = os.environ.get("TW_GRIP", "v3")
_IXC = [float(x) for x in os.environ.get("TW_IX_CLOSE", "1.30,1.10,0.80" if GRIP == "v3" else "1.60,0.40,0.30").split(",")]
TRIPOD_POSE = ([1.40, float(os.environ.get("TW_TH_ABD", -0.50 if GRIP == "v3" else -0.30)), 0.30, 0.30]
               + [_IXC[0], 0.0, _IXC[1], _IXC[2]] * 2 + [0.0] * 8)
TRIPOD_OFF = [0.0, 0.0, float(os.environ.get("TW_OFF_Z", -4.0))]                  # handle tripod point - grasp point when closed [cm]
TRIPOD_STAND = int(os.environ.get("TW_STAND", 1))   # 1: the duster waits in a stand (held still) while the fingers close
REFLEX = int(os.environ.get("TW_REFLEX", 0))   # 1: fingertip-tactile grip-force regulation (slip reflex) while wiping
RF_GAIN = float(os.environ.get("TW_RF_GAIN", 0.02))        # rad per control step per unit of relative force error
RF_TARGET = float(os.environ.get("TW_RF_TARGET", 12.0))   # index / middle normal-force target [N]
RF_DRIFT = float(os.environ.get("TW_RF_DRIFT", 2.0))       # CoP drift [mm] that counts as incipient slip
RF_RATIO = float(os.environ.get("TW_RF_RATIO", 0.5))       # shear / normal that counts as incipient slip
RF_MAX = float(os.environ.get("TW_RF_MAX", 0.20))          # limit of the reflex flexion per finger [rad]
SQ_BIAS = float(os.environ.get("TW_SQ_BIAS", 0.0))   # constant extra tripod squeeze while wiping [rad]
TRIPOD_EXTRA = float(os.environ.get("TW_TRIPOD_EXTRA", 0.12))   # squeeze past first touch [rad]
GUARD_POSES = [                                 # closing targets for the guarded close (fingers stop at first touch)
    [1.45, -0.05, 0.45, 0.45] + [1.05, 0.0, 0.85, 0.60] * 2 + [0.0] * 8,     # the v1 3-finger pinch
    [1.40, -0.30, 0.30, 0.30] + [1.60, 0.0, 0.40, 0.30] * 2 + [0.0] * 8,     # claw: fingers sweep back to the thumb
]
GUARD_OFFS = ([-4, -3, -2, -1, 0], [-1, 0, 1, 2], [-4, -3, -2])
TRIPOD_CANDIDATES = [
    [1.45, -0.05, 0.45, 0.45] + [1.05, 0.0, 0.85, 0.60] * 2 + [0.0] * 8,
    [1.45, -0.05, 0.20, 0.20] + [1.05, 0.0, 0.85, 0.60] * 2 + [0.0] * 8,
    [1.60, 0.10, 0.10, 0.10] + [1.05, 0.0, 0.85, 0.60] * 2 + [0.0] * 8,
    [1.30, -0.20, 0.10, 0.30] + [0.90, 0.0, 1.00, 0.70] * 2 + [0.0] * 8,
    [1.45, 0.20, 0.00, 0.20] + [1.20, 0.0, 0.70, 0.50] * 2 + [0.0] * 8,
    [1.20, 0.35, 0.00, 0.10] + [1.00, 0.0, 0.90, 0.60] * 2 + [0.0] * 8,
]
PICK_GRID = [(GUARD_POSES[1], o + [e]) for o in ([-1, 0, -4], [0, 0, -4]) for e in (0.2, 0.3)]


def opp_table_z():
    import openarm_pick_place as opp
    return opp.TABLE_Z


def mat_to_quat(R):
    import openarm_pick_place as opp
    return np.asarray(opp.mat_to_quat(np.asarray(R, float)), float)


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_blend(R0, R1, s):
    """Rotation s of the way from R0 to R1 (geodesic)."""
    D = R0.T @ R1
    ang = np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return R1.copy()
    w = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / (2 * np.sin(ang))
    a = ang * s
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return R0 @ (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K)


def rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def duster_mesh_closed():
    """Closed triangle mesh of the duster: a square pad block with a cube knob on top (a box on a box).
    Local frame: origin at the CENTRE OF THE PAD'S BOTTOM FACE, z up. The pad sticks out 1 cm beyond the knob
    on every side, so fingertips wrapped round the knob sit just above a shoulder they can press down on."""
    bx, by, zb = DUSTER_BASE[0] / 2, DUSTER_BASE[1] / 2, DUSTER_BASE[2]
    k, zt = KNOB / 2, DUSTER_BASE[2] + KNOB
    sq = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    v = ([(bx * a, by * b, 0.0) for a, b in sq] + [(bx * a, by * b, zb) for a, b in sq]
         + [(k * a, k * b, zb) for a, b in sq] + [(k * a, k * b, zt) for a, b in sq])
    B, T, K, KT = 0, 4, 8, 12
    f = [(KT + 0, KT + 1, KT + 2), (KT + 0, KT + 2, KT + 3)] if HANDLE == "v1" else []
    # pad bottom: a fine grid (PAD_N x PAD_N quads), so the contact solver samples the whole felt face and the
    # per-point forces form a real pressure map (2 triangles gave only ~6 contact samples)
    n = PAD_N
    idx = {}
    for i in range(n + 1):
        for j in range(n + 1):
            if (i in (0, n)) and (j in (0, n)):
                idx[i, j] = B + {(0, 0): 0, (n, 0): 1, (n, n): 2, (0, n): 3}[i, j]
            else:
                idx[i, j] = len(v)
                v.append((bx * (2 * i / n - 1), by * (2 * j / n - 1), 0.0))
    for i in range(n):
        for j in range(n):
            a_, b_, c_, d_ = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            f += [(a_, c_, b_), (a_, d_, c_)]              # facing -z
    side_pts = {0: [], 1: [], 2: [], 3: []}                     # bottom-edge vertices of each side (for the grid)
    for (i, j), k_ in idx.items():
        if j == 0: side_pts[0].append((i, k_))
        if i == n: side_pts[1].append((j, k_))
        if j == n: side_pts[2].append((n - i, k_))
        if i == 0: side_pts[3].append((n - j, k_))
    for i in range(4):
        j = (i + 1) % 4
        e = [k_ for _, k_ in sorted(side_pts[i])]                  # B+i ... B+j along the bottom edge
        for m in range(len(e) - 1):                                # fan from the two top corners
            f.append((e[m], e[m + 1], T + j if m >= len(e) // 2 else T + i))
        f.append((e[len(e) // 2], T + j, T + i))
        if HANDLE == "v1":
            f += [(T + i, T + j, K + j), (T + i, K + j, K + i)]          # shoulder ring
            f += [(K + i, K + j, KT + j), (K + i, KT + j, KT + i)]       # knob sides
    if HANDLE != "v1":
        # v2: octagonal handle, wide at the base, a shallow waist (finger groove) at the tripod height, a slightly
        # wider top. Octagon vertices at 0, 45, ... deg (circumradius from the across-flats width)
        c8 = np.cos(np.radians(22.5))
        zc = zb + H_GRASP - H_COLLAR_GAP
        rings = [(zb, H_BOT), (zc - 0.004, H_COLLAR), (zc, H_COLLAR), (zc + 0.002, H_TOP)]
        if H_CHAMFER > 0:                                            # chamfered top edge: the finger middle segments slide off it
            rings += [(zb + H_LEN - 0.005, H_TOP), (zb + H_LEN, H_CHAMFER)]
        else:
            rings += [(zb + H_LEN, H_TOP)]
        if HANDLE == "v3":                                           # v3: free profile (height above the pad top, width) [cm]
            rings = [(zb + z_ / 100, w_ / 100) for z_, w_ in H_PROFILE]
        ang = np.radians(45 * np.arange(8))
        ring_idx = []
        for z_, w_ in rings:
            ring_idx.append(len(v))
            v += [(w_ / 2 / c8 * np.cos(a_), w_ / 2 / c8 * np.sin(a_), z_) for a_ in ang]
        O0, O1 = ring_idx[0], ring_idx[-1]
        CT = len(v)
        v.append((0.0, 0.0, rings[-1][0]))
        vv = np.array(v)

        def tri(a_, b_, c_, want):                                   # add with the outward normal along `want`
            n_ = np.cross(vv[b_] - vv[a_], vv[c_] - vv[a_])
            f.append((a_, b_, c_) if n_ @ np.asarray(want, float) > 0 else (a_, c_, b_))
        corner = {45: T + 2, 135: T + 3, 225: T + 0, 315: T + 1}     # pad top corners (+,+) (-,+) (-,-) (+,-)
        for kk in range(8):                                          # annulus between the pad top square and the octagon
            a0, a1 = 45 * kk, 45 * (kk + 1)
            cdeg = a0 if a0 % 90 == 45 else a1
            tri(O0 + kk, O0 + (kk + 1) % 8, corner[cdeg % 360], (0, 0, 1))
        for cdeg, vdeg in ((45, 90), (135, 180), (225, 270), (315, 0)):
            tri(corner[cdeg], O0 + vdeg // 45, corner[(cdeg + 90) % 360], (0, 0, 1))
        for lo, hi in zip(ring_idx[:-1], ring_idx[1:]):              # handle sides, ring to ring
            for kk in range(8):
                j_ = (kk + 1) % 8
                mid = np.array([np.cos(ang[kk]) + np.cos(ang[j_]), np.sin(ang[kk]) + np.sin(ang[j_]), 0.0])
                tri(lo + kk, lo + j_, hi + j_, mid)
                tri(lo + kk, hi + j_, hi + kk, mid)
        for kk in range(8):                                          # handle top
            tri(CT, O1 + kk, O1 + (kk + 1) % 8, (0, 0, 1))
    v, f = np.array(v, np.float32), np.array(f, np.int32)
    if HANDLE != "v1":                                               # drop the unused knob vertices (K .. KT+3)
        used = np.zeros(len(v), bool)
        used[f.ravel()] = True
        remap = np.cumsum(used) - 1
        v, f = v[used], remap[f].astype(np.int32)
    p = v[f]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 0]).sum() / 6
    assert vol > 0, vol
    return v, f


class Hand:
    """One floating Wuji hand on the compliant 3-pivot mount (the grasp_carry_env construction)."""

    def __init__(self, env, asset, rot, pos, stiff, name, mount_stiff=MOUNT_STIFF):
        import openarm_pick_place as opp
        from openarm_touch import TOUCH_LINKS
        sdp, sdr = env.sdp, env.sdr
        from superdex.physics.paths import resolve_asset
        sc = env.scene
        self.sdp, self.name = sdp, name
        pf = sdr.load_bot_prefab_from_file(str(resolve_asset(asset)))
        for i in range(len(pf.links)):
            pf.links[i].has_gravity = False
        pf.world_from_root = sdp.TransformRT(rotation=list(map(float, rot)), translation=list(map(float, pos)))
        self.prefab, self.bot = pf, sdr.create_bot(sc, pf, env.ctx)
        self.art = self.bot.get_articulated_actor()
        self.ndof = self.art.get_num_dofs()
        self.pose_buf = sdp.DynamicArrayReal(self.ndof)
        opp.FINGER_STIFF = float(stiff)
        self.ctrl = self.bot.create_controller("MOCHI_ARTICULATED_POSE")
        self.ctrl.set_params(opp.pose_params(pf))
        self.ctrl.initialize(True)
        self.obsv = sdr.ControllerMochiArticulatedPoseObsv()
        self.target = sdr.ControllerMochiArticulatedPoseTarget()
        self.fidx = np.arange(self.ndof - 20, self.ndof)
        self.wrist_h, self.wrist = opp.link_actor(sc, self.art, "link_01_wrist")
        self.grasp_local = np.asarray(opp.GRASP_LOCAL, float)
        self.com_local = np.asarray(self.wrist.get_rigid_center_of_mass_local(), float)
        self.cons = [sc.create_rigid_pivot_to_rigid_target_constraint(
            actor=self.wrist_h, local_position=list(lp), stiffness=float(mount_stiff),
            damping=MOUNT_DAMP * float(np.sqrt(mount_stiff / MOUNT_STIFF)),
            target_transform=sdp.TransformRT(rotation=list(map(float, rot)), translation=list(map(float, pos))))
            for lp in PIVOTS]
        self.pads = [opp.link_actor(sc, self.art, s.replace("right_", ""))[1] for s in TOUCH_LINKS.values()]
        for a in self.pads:
            a.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
        pad_names = {s.replace("right_", "") for s in TOUCH_LINKS.values()}
        self.knuckles, self.knuckle_finger, self.link_class, self.link_names = [], [], {}, {}
        self.links = []
        for h in self.art.get_nested_link_actors():
            a = sc.get_actor(h)
            base = a.get_name().rsplit("/", 1)[-1]
            cls = hand_link_class(base)
            self.link_class[hash(h)] = cls
            self.link_names[hash(h)] = base
            self.links.append((hash(h), a, base, cls))
            if cls[0] == "knuckle" and base not in pad_names:
                try:
                    a.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
                    self.knuckles.append(a)
                    self.knuckle_finger.append(cls[1])
                except sdp.Error:
                    pass
        self.cmd = np.zeros(14)
        self.prev_a = np.zeros(14, np.float32)
        self.mount_target = np.zeros(3)
        self.hand_rot = np.asarray(rot, float)
        self.t = 0.0

    # the grasp env's helpers, shared (grasp_carry_env.GraspCarryEnv methods work on this object)
    _joints = gce.GraspCarryEnv._joints
    _mount = gce.GraspCarryEnv._mount
    grasp_point = gce.GraspCarryEnv.grasp_point
    _hand_R = gce.GraspCarryEnv._hand_R
    _force_vecs = gce.GraspCarryEnv._force_vecs
    _phase = gce.GraspCarryEnv._phase
    grasp_obs = gce.GraspCarryEnv._obs

    def wrist_tf(self):
        tf = self.wrist.get_root_transform()
        return np.asarray(tf.translation, float), quat_to_R(np.asarray(tf.rotation, float))

    def apply(self, q20=None):
        q = finger_targets(self.cmd[:11]) if q20 is None else q20
        self.target.pose_dofs = self.sdp.DynamicArrayReal([float(x) for x in q])
        self.target.world_from_root = self.art.get_root_transform()
        self.ctrl.compute_output(self.obsv, self.target)

    def mount_wrist(self, wrist_pos, rot):
        """Drive the mount so the wrist link frame goes to (wrist_pos, rot)."""
        R = quat_to_R(rot)
        com = np.asarray(wrist_pos, float) + R @ self.com_local
        for c in self.cons:
            c.set_target_position(com.tolist())
            c.set_target_rotation([float(x) for x in rot])
        self.mount_target = np.asarray(wrist_pos, float) + R @ self.grasp_local

    def teleport_wrist(self, wrist_pos, rot):
        self.mount_wrist(wrist_pos, rot)
        self.art.set_root_transform(self.sdp.TransformRT(rotation=[float(x) for x in rot], translation=[float(x) for x in wrist_pos]))

    def set_stiffness(self, k):
        import openarm_pick_place as opp
        if getattr(self, "stiff_now", None) == k:
            return
        opp.FINGER_STIFF = float(k)
        self.ctrl.set_params(opp.pose_params(self.prefab))
        self.stiff_now = k

    def pad_forces(self):
        return np.linalg.norm(self._force_vecs(), axis=1)          # thumb, index, middle, ring, pinky, palm

    def knuckle_on(self, key):
        """Summed contact force [N] of this hand's knuckle links (proximal / middle segments) ON one object
        (actor hash). Self-contact between the fingers does not count."""
        if not getattr(self, "_kn_points", False):
            for a in self.knuckles:
                a.register_query(self.sdp.QueryType.CONTACT_POINTS)
            self._kn_points = True
        f = 0.0
        for a in self.knuckles:
            try:
                pts = a.get_contact_points_world()
            except self.sdp.Error:
                continue
            for p in pts:
                if hash(p.actor_a) == key or hash(p.actor_b) == key:
                    f += float(np.linalg.norm(np.asarray(p.force, float)))
        return f

    def knuckle_by_finger(self):
        out = {}
        for a, fing in zip(self.knuckles, self.knuckle_finger):
            try:
                out[fing] = out.get(fing, 0.0) + float(np.linalg.norm(np.asarray(a.get_contact_force_world(), float)))
            except self.sdp.Error:
                pass
        return out

    def knuckle_force(self):
        f = np.zeros(3)
        for a in self.knuckles:
            try:
                f += np.asarray(a.get_contact_force_world(), float)
            except self.sdp.Error:
                pass
        return f


class TwoHandWipeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seed=0, grasp=None, region=None, cache=None, base="pcontrol"):
        import superdex.physics as sdp
        import superdex.robotics as sdr

        import openarm_pick_place as opp
        from materials import MATERIALS, box_tri_mesh, contact_params
        self.sdp, self.sdr, self.opp = sdp, sdr, opp
        if not getattr(TwoHandWipeEnv, "_sdp_ready", False):
            sdp.initialize(num_worker_threads=0)
            TwoHandWipeEnv._sdp_ready = True
        self.rng = np.random.default_rng(seed)
        self.grasp_mode = grasp or os.environ.get("TW_GRASP", "tripod" if HANDLE != "v1" else "learned")
        self.region_fixed = region
        self.base_mode = base                     # residual base: "pcontrol" (force P-controller) or "fixed"
        self.n_cache = int(os.environ.get("TW_CACHE", 0) if cache is None else cache)
        self.cache = []
        self.n_obs = len(self._obs_layout())
        self.observation_space = gym.spaces.Box(-10, 10, (self.n_obs,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (N_ACT,), np.float32)

        sc = self.scene = sdp.create_scene("two-hand-wipe")
        sc.set_gravity([0, 0, -9.81])
        self.table = sc.create_rigid_actor(
            name="table", shape=opp.make_box_shape([0.4, 0.5, 0.02]), is_static=True,
            world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0.4, -0.1, opp.TABLE_Z - 0.02]))
        self.shelf = sc.create_rigid_actor(                # parking shelf: parked bodies must not free-fall
            name="shelf", shape=opp.make_box_shape([1.0, 1.0, 0.05]), is_static=True,
            world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[3.25, 3.0, 0.90]))
        v, f = box_tri_mesh((BOARD / 2).tolist())
        self.board = sc.create_rigid_actor(
            name="board", shape=sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten()),
            density=BOARD_DENSITY, contact=contact_params(MATERIALS["wood"]),
            world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[3.0, 3.0, 1.0]))
        dv, df = duster_mesh_closed()
        dc = contact_params(MATERIALS["wood"])
        dc.coulomb_friction_coefficient = PAD_FRICTION if HANDLE == "v1" else H_FRICTION
        self.duster = sc.create_rigid_actor(
            name="duster", shape=sdp.create_tri_mesh_shape(coordinates=dv.flatten(), connectivity=df.flatten()),
            density=DUSTER_DENSITY, contact=dc,
            world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[3.5, 3.0, 1.0]))
        self.board.register_query(sdp.QueryType.CONTACT_POINTS)
        self.board.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
        self.duster.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
        self.board_key = hash(self.board.get_handle())
        self.duster_key = hash(self.duster.get_handle())
        self.duster_com = np.asarray(self.duster.get_rigid_center_of_mass_local(), float)
        try:                                       # "soft-ish" pad: a softer penalty contact between the duster and the board
            pc = sdp.ContactPairParamsOverride()
            pc.penalty_coefficient = PAD_PENALTY
            pc.coulomb_friction_coefficient = float(np.sqrt(PAD_FRICTION * MATERIALS["wood"].friction))
            sc.set_contact_pair_params_override(self.duster.get_handle(), self.board.get_handle(), pc)
            self.soft_pad = True
        except Exception:                          # noqa: BLE001
            self.soft_pad = False

        self.ctx = sdr.create_context()
        # right hand: palm down, exactly as in grasp_carry_env
        self.R = Hand(self, RIGHT_ASSET, opp.hand_down_quat(opp.FINGER_TILT_DEG), [0.33, -0.25, opp.TABLE_Z + 0.25],
                      R_FINGER_STIFF, "right")
        # left hand: palm up, fingers +x, thumb +y (local X->+y, local Y->-z, local Z->-x)
        self.RL0 = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)
        self.L = Hand(self, LEFT_ASSET, mat_to_quat(self.RL0), [0.30, 0.0, opp.TABLE_Z + 0.12], L_FINGER_STIFF, "left",
                      mount_stiff=L_MOUNT_STIFF)
        self.grasp_policy = None
        self.scripted_pose = POWER
        self.grip_local = None                     # board pose in the left wrist frame after the grip (calibrated once)

    # ================================================================== geometry helpers
    def board_tf(self):
        m = self.board.get_center_of_mass_transform()
        R = quat_to_R(np.asarray(m.rotation, float))
        c = np.asarray(m.translation, float)
        return c + R @ [0, 0, BOARD[2] / 2], R            # top-face centre, rotation (u, v, normal)

    def grip_point(self):
        """World position of the duster's handle at the tripod height (v2) / the knob centre (v1): the point whose
        displacement in the hand frame is the in-hand slip (pad-bottom displacement would mix in pivoting)."""
        dp, dR = self.duster_tf()
        h = DUSTER_BASE[2] + (H_GRASP if HANDLE != "v1" else KNOB / 2)
        return dp + dR @ [0.0, 0.0, h]

    def duster_tf(self):
        m = self.duster.get_center_of_mass_transform()
        R = quat_to_R(np.asarray(m.rotation, float))
        return np.asarray(m.translation, float) - R @ self.duster_com, R      # pad bottom centre, rotation

    def _set_duster(self, pos, R):
        q = mat_to_quat(R)
        self.duster.set_center_of_mass_transform(self.sdp.TransformRT(rotation=q.tolist(), translation=(np.asarray(pos) + R @ self.duster_com).tolist()))
        self.duster.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    def _set_board(self, top_c, R):
        q = mat_to_quat(R)
        self.board.set_center_of_mass_transform(self.sdp.TransformRT(rotation=q.tolist(), translation=(np.asarray(top_c) - R @ [0, 0, BOARD[2] / 2]).tolist()))
        self.board.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    def _physics(self, n=1, left_q=None, right_q=None, hook=None):
        for _ in range(n):
            self.L.apply(left_q)
            self.R.apply(right_q)
            self.scene.step(DT)
            if hook is not None:
                hook()
            cb = getattr(self, "on_step", None)
            if cb is not None:                        # recorder for the renderer (render_two_hand_wipe.py)
                cb()

    # ================================================================== left hand: board grip
    def _left_pose(self, roll, pitch):
        """Left wrist pose that presents the board centre at the nominal spot with the given tilt."""
        Rt = rot_x(roll) @ rot_y(pitch)
        R = Rt @ self.RL0
        c = np.r_[BOARD_C, self.board_z]
        w0 = c - np.array([L_FWD_EDGE + BOARD[0] / 2, L_SIDE, self.up_bottom + BOARD[2] / 2])
        return c + Rt @ (w0 - c), mat_to_quat(R), Rt

    def _left_q(self, thumb, squeeze=0.0):
        q = np.array(list(thumb) + list(L_TRAY) * 4, float)
        for f, abd in zip(range(1, 5), L_SPREAD):              # spread the fingertips under the board
            q[4 * f + 1] = abd
        if squeeze:                                            # thumb presses down a little more, fingertips push up
            q[1] += 0.08 * squeeze
            for f in range(1, 5):
                q[4 * f] += 0.05 * squeeze
        return q

    def _grip_board(self, roll, pitch):
        """Put the board on the left fingertips and close the thumb on it. Returns True if it holds."""
        opp = self.opp
        if not hasattr(self, "up_bottom"):
            self.board_z = opp.TABLE_Z + 0.17
            self.up_bottom = 0.045                   # first guess; refined below from the real contact height
        wp, rot, Rt = self._left_pose(roll, pitch)
        self.L.teleport_wrist(wp, rot)
        q_open = self._left_q(L_THUMB_OPEN)
        self._physics(60, left_q=q_open)
        # lower the board (held kinematically) from 2 cm above until the fingertips carry it
        Rb = Rt
        c = np.r_[BOARD_C, self.board_z]
        top0 = c + Rb @ [0, 0, BOARD[2] / 2 + 0.02]
        hit = None
        for k in range(120):
            top = top0 - Rb[:, 2] * (0.0005 * k)
            self._set_board(top, Rb)
            self._physics(1, left_q=q_open)
            F = self.L.pad_forces()
            if F[1:5].sum() > 0.15:
                hit = top
                break
        if hit is None:
            return False
        # sweep the thumb down onto the top face while the board is still held; stop at first touch
        # (the thumb is a positional stop on top, the fingertips are the supports below: a tray grip)
        q_th = np.array(L_THUMB_OPEN, float)
        stop = None
        for k in range(160):
            s = min(1.0, k / 140)
            q_th = np.array(L_THUMB_OPEN) * (1 - s) + np.array(L_THUMB_PRESS) * s
            self._set_board(hit, Rb)
            self._physics(1, left_q=self._left_q(q_th))
            if self.L.pad_forces()[0] > 0.2:
                stop = q_th.copy()
                break
        if stop is None:
            return False
        d = np.array(L_THUMB_PRESS) - np.array(L_THUMB_OPEN)
        self.thumb_stop = stop + d / np.linalg.norm(d) * L_THUMB_EXTRA
        for k in range(20):
            self._set_board(hit, Rb)
            self._physics(1, left_q=self._left_q(self.thumb_stop))
        self.L.cmd[:11] = command_for(self._left_q(self.thumb_stop))
        b0 = self.board_in_left()
        self._physics(80, left_q=self._left_q(self.thumb_stop))
        b1 = self.board_in_left()
        F = self.L.pad_forces()
        return bool(F[0] > 0.03 and F[1:5].sum() > 0.3 and np.linalg.norm(b1[0] - b0[0]) < 0.003
                    and np.linalg.norm(self.L.knuckle_force()) < TOUCH_N and F[5] < TOUCH_N)

    def board_in_left(self):
        wp, Rw = self.L.wrist_tf()
        top, Rb = self.board_tf()
        return Rw.T @ (top - wp), Rw.T @ Rb

    # ================================================================== right hand: pickup + carry
    def _right_path(self, t):
        """grasp_carry_env path for the pickup, then a carry to above the start of the wipe."""
        R = self.R
        if t < gce.T_LIFT:
            return gce.GraspCarryEnv._path(R, t)
        up = R.at_lift
        s = smooth((t - gce.T_LIFT) / (T_PICK_END - gce.T_LIFT))
        return up + (self.carry_goal - up) * s

    def guarded_close(self, q_open, q_close, hold_duster=None, steps=160, extra=0.10, thr=0.15):
        """Close thumb, index and middle from q_open towards q_close; each finger stops at its first touch (pad or
        knuckle) and its target is then set `extra` rad further along its closing direction (a gentle squeeze).
        Returns the final 20-joint target and {finger: 'pad' | 'knuckle' | None} (what touched first)."""
        R = self.R
        q_open, q_close = np.asarray(q_open, float), np.asarray(q_close, float)
        fingers = {"thumb": (0, slice(0, 4)), "index": (1, slice(4, 8)), "middle": (2, slice(8, 12))}
        s = {f: 0.0 for f in fingers}
        first = {f: None for f in fingers}
        q = q_open.copy()
        for k in range(steps):
            pf = R.pad_forces()
            kf = R.knuckle_by_finger()
            for f, (i, sl) in fingers.items():
                if first[f] is None:
                    if pf[i] > thr:
                        first[f] = "pad"
                    elif kf.get(f, 0.0) > thr:
                        first[f] = "knuckle"
                    else:
                        s[f] = min(1.0, s[f] + 1.0 / (0.8 * steps))
                q[sl] = q_open[sl] + (q_close[sl] - q_open[sl]) * s[f]
            if hold_duster is not None:
                self._set_duster(*hold_duster)
            self._physics(1, right_q=q)
            self._gc_steps = k + 1
            if all(v is not None for v in first.values()):
                break
        for f, (i, sl) in fingers.items():                   # squeeze past the touch point
            d = q_close[sl] - q_open[sl]
            q[sl] = q[sl] + d / max(1e-6, np.linalg.norm(d)) * extra
        return q, first

    def _pickup_tripod(self):
        """v2: scripted tripod (pen) grasp of the vertical handle, then lift and carry over the board.
        The hand comes down open over the handle, then the thumb, index and middle close one by one until each
        first touches (guarded close; the pads reach the handle near its top end), squeeze a little further,
        the grip firms up and the hand lifts and carries the duster over the board."""
        R = self.R
        R.t = 0.0
        q_open, q_close = np.asarray(TRIPOD_OPEN, float), np.asarray(TRIPOD_POSE, float)
        rot = R.hand_rot
        at = self.handle_pt - np.asarray(TRIPOD_OFF) / 100           # grasp point when closed on the handle
        above = at + [0, 0, 0.10]
        up = at + [0, 0, gce.LIFT]
        R.set_stiffness(R_FINGER_STIFF)
        R.teleport_wrist(above - quat_to_R(rot) @ R.grasp_local, rot)
        R._mount(above, rot)
        dp0, dR0 = self.duster_tf()
        stand = (dp0.copy(), dR0.copy()) if TRIPOD_STAND else None   # the duster stands in a holder until lifted
        hook = (lambda: self._set_duster(*stand)) if stand else None
        self._physics(20, right_q=q_open, hook=hook)
        t_desc, t_firm, t_lift = 0.6, 0.3, 0.7
        kn, n_kn = 0, 0
        while R.t < t_desc - 1e-9:                                   # descend, open
            for _ in range(SUB):
                R.t += DT
                R._mount(above + (at - above) * smooth(R.t / t_desc), rot)
                self._physics(1, right_q=q_open, hook=hook)
        q, self.first_touch = self.guarded_close(q_open, q_close, extra=TRIPOD_EXTRA, hold_duster=stand)
        R.t += self._gc_steps * DT
        R.set_stiffness(R_WIPE_STIFF)
        t0 = R.t
        while R.t < t0 + t_firm + t_lift + (T_PICK_END - 2.2) - 1e-9:
            t = R.t - t0
            if t < t_firm:
                p = at
            elif t < t_firm + t_lift:
                p = at + (up - at) * smooth((t - t_firm) / t_lift)
            else:
                p = up + (self.carry_goal - up) * smooth((t - t_firm - t_lift) / (T_PICK_END - 2.2))
            for _ in range(SUB):
                R.t += DT
                R._mount(p, rot)
                self._physics(1, right_q=q, hook=hook if t < t_firm else None)
            n_kn += 1
            kn += R.knuckle_on(self.duster_key) > TOUCH_N
        self.pick_kn_frac = kn / max(1, n_kn)
        self.tripod_q = q
        return rot

    def _pickup(self, policy):
        """Right hand: descend, fingertip grasp, lift, carry over the board (t = 0 .. 3.6 s)."""
        R, opp = self.R, self.opp
        R.t, R.steps = 0.0, 0
        R.cmd = np.zeros(14)
        R.cmd[:11] = command_for(np.zeros(20))
        R.prev_a = R.cmd.astype(np.float32)
        R._open_cmd, R._power_cmd = command_for(np.zeros(20)), command_for(self.scripted_pose)
        R.set_stiffness(R_FINGER_STIFF)
        z_g = R.c0[2] + R.aim_up
        R.at_lift = np.array([R.aim[0], R.aim[1], z_g + gce.LIFT])
        wrist_pos = R._mount(gce.GraspCarryEnv._path(R, 0.0), R.hand_rot)
        R.art.set_root_transform(self.sdp.TransformRT(rotation=R.hand_rot.tolist(), translation=wrist_pos.tolist()))
        self._physics(30)
        rot = R.hand_rot
        while R.t < T_PICK_END - 1e-9:
            if policy is not None:
                a = np.clip(policy(R, R.grasp_obs()), -1, 1)
            else:
                a = np.zeros(14)
                a[:11] = R._open_cmd if R.t < gce.T_DESC else R._power_cmd
                a = np.clip((a - self._grasp_base(R)) / gce.RESIDUAL, -1, 1)
            goal = np.clip(self._grasp_base(R) + gce.RESIDUAL * a, -1, 1)
            R.cmd = 0.7 * R.cmd + 0.3 * goal
            roll, pitch, dz = R.cmd[11] * np.radians(15), R.cmd[12] * np.radians(15), R.cmd[13] * 0.015
            # during the carry the wrist corrections fade out and the hand turns to the wiping orientation
            fade = 1.0 - smooth((R.t - gce.T_LIFT) / (T_PICK_END - gce.T_LIFT))
            rot = qmul(qmul(axis_quat([1, 0, 0], roll * fade), axis_quat([0, 1, 0], pitch * fade)), R.hand_rot)
            for _ in range(SUB):
                R.t += DT
                R._mount(self._right_path(R.t) + [0, 0, dz * fade], rot)
                self._physics(1)
            R.prev_a = a.astype(np.float32)
        return rot

    @staticmethod
    def _grasp_base(R):
        b = np.zeros(14)
        b[:11] = R._open_cmd if R.t < gce.T_DESC else R._power_cmd
        return b

    def _load_grasp_policy(self):
        if self.grasp_policy is None and self.grasp_mode == "learned":
            from train_grasp import rl_policy
            pol = rl_policy(HERE / "runs" / "grasp" / "best")
            self.grasp_policy = lambda R, obs: pol(None, obs)
        return self.grasp_policy

    # ================================================================== zig-zag path (board frame)
    def _make_path(self, region):
        v0, v1 = {"all": GRID_V, "left": (0.0, GRID_V[1]), "right": (GRID_V[0], 0.0)}[region]
        u0, u1 = GRID_U
        n_lanes = int(np.ceil((u1 - u0 - 2 * PAD_HU) / (1.2 * PAD_HU))) + 1
        lanes = np.linspace(u0 + PAD_HU, u1 - PAD_HU, n_lanes)
        va, vb = v0 + PAD_HV, v1 - PAD_HV
        pts = []
        for i, u in enumerate(lanes):
            a, b = (va, vb) if i % 2 == 0 else (vb, va)
            pts += [(u, a), (u, b)]
        pts = np.array(pts)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self.path_pts, self.path_cum = pts, np.r_[0, np.cumsum(seg)]
        self.path_len = float(self.path_cum[-1])

    def _path_at(self, s):
        s = float(np.clip(s, 0, self.path_len))
        i = int(np.clip(np.searchsorted(self.path_cum, s, side="right") - 1, 0, len(self.path_pts) - 2))
        seg = self.path_cum[i + 1] - self.path_cum[i]
        a = 0.0 if seg <= 0 else (s - self.path_cum[i]) / seg
        return self.path_pts[i] + a * (self.path_pts[i + 1] - self.path_pts[i])

    # ================================================================== gym API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        o = options or {}
        self.region = o.get("region", self.region_fixed or REGIONS[self.rng.integers(3)])
        fresh = not self.cache or len(self.cache) < self.n_cache or self.rng.random() < 0.25 or o.get("fresh")
        ok = False
        if not fresh:
            ok = self._restore(int(self.rng.integers(len(self.cache))))
        tries = 0
        while not ok:
            ok = self._full_reset(o)
            tries += 1
            if tries >= 4 and not ok:
                break
        self.reset_ok = ok
        if ok and self.n_cache > 0 and fresh and not o.get("no_cache"):
            self._store()
        return self._start_wipe(o)

    def _full_reset(self, o):
        sdp, opp, R = self.sdp, self.opp, self.R
        # park the duster, choose the board presentation tilt and grip the board with the left hand
        self._set_duster([3.5, 3.0, 1.0], np.eye(3))
        self.tilt = (np.array(o["tilt"]) if "tilt" in o else self.rng.uniform(-TILT_MAX, TILT_MAX, 2))
        if not self._grip_board(*self.tilt):
            return False
        # duster on the table at a random spot / yaw; the right hand picks it up by the knob
        yaw = float(o.get("duster_yaw", self.rng.uniform(-0.35, 0.35)))
        xy = np.array([0.33, -0.25]) + self.rng.uniform(-0.03, 0.03, 2)
        self._set_duster([xy[0], xy[1], opp.TABLE_Z + 0.0005], rot_z(yaw))
        R.c0 = np.array([xy[0], xy[1], opp.TABLE_Z + DUSTER_BASE[2] + KNOB / 2])      # knob centre = "cube" centre
        R.aim_up = 0.018
        self.handle_pt = np.array([xy[0], xy[1], opp.TABLE_Z + DUSTER_BASE[2] + H_GRASP])     # v2 tripod point
        R.aim = R.c0[:2] + (self.rng.uniform(-0.008, 0.008, 2) if o.get("aim_noise", True) else 0)
        R.carry_dir = np.array([1.0, 0.0])
        # carry goal: grasp point such that the pad would hover HOVER above the first zig-zag point (nominal geometry)
        top, Rb = self.board_tf()
        p_first = top + Rb @ [GRID_U[0] + PAD_HU, 0.0, 0.0]
        if self.grasp_mode == "tripod":
            self.carry_goal = p_first + [0, 0, HOVER + DUSTER_BASE[2] + H_GRASP] - np.asarray(TRIPOD_OFF) / 100
        else:
            knob_off = R.aim_up + DUSTER_BASE[2] + KNOB / 2
            self.carry_goal = p_first + [0, 0, HOVER + knob_off]
        self.duster_yaw0 = yaw
        if self.grasp_mode == "tripod":
            self.carry_rot = self._pickup_tripod()
        else:
            policy = self._load_grasp_policy() if self.grasp_mode == "learned" else None
            self.carry_rot = self._pickup(policy)
        # in-hand duster pose (what the robot would estimate once after the pickup)
        dp, dR = self.duster_tf()
        # held: still near the hand and above the board (v1 only checked the height above the table, which also
        # passed for a duster dropped ONTO the board)
        held = np.linalg.norm(dp - self.R.grasp_point()) < 0.12 and dp[2] > self.board_tf()[0][2] + 0.015
        return bool(held)

    def _snapshot_py(self):
        R, L = self.R, self.L
        return dict(tilt=self.tilt.copy(), carry_rot=np.array(self.carry_rot), Rcmd=R.cmd.copy(), Lcmd=L.cmd.copy(),
                    Rt=R.t, Rmount=R.mount_target.copy(), thumb_stop=self.thumb_stop.copy(), duster_yaw0=self.duster_yaw0,
                    carry_goal=self.carry_goal.copy(), pick_kn_frac=getattr(self, "pick_kn_frac", float("nan")),
                    tripod_q=np.array(getattr(self, "tripod_q", np.zeros(20))))

    def _store(self):
        h = self.scene.capture_state()
        if len(self.cache) >= self.n_cache:
            old = self.cache.pop(int(self.rng.integers(len(self.cache))))
            self.scene.release_state(old[0])
        self.cache.append((h, self._snapshot_py()))

    def _restore(self, i):
        h, py = self.cache[i]
        try:
            self.scene.restore_state(h, False)
        except self.sdp.Error:
            return False
        self.tilt, self.carry_rot = py["tilt"].copy(), py["carry_rot"].copy()
        self.R.cmd, self.L.cmd, self.R.t = py["Rcmd"].copy(), py["Lcmd"].copy(), py["Rt"]
        self.duster_yaw0, self.carry_goal = py["duster_yaw0"], py["carry_goal"].copy()
        self.thumb_stop = py["thumb_stop"].copy()
        self.pick_kn_frac = py["pick_kn_frac"]
        self.tripod_q = py["tripod_q"].copy()
        return True

    def _start_wipe(self, o):
        R, L = self.R, self.L
        self._make_path(self.region)
        # dirt: random blobs, at least 35 % of the cells
        self.dirt0 = self._dirt_pattern(o.get("dirt_seed"))
        self.dirt = self.dirt0.copy()
        self.mask = self._region_mask(self.region)
        self.n_region = max(1, int((self.dirt0 & self.mask).sum()))
        # in-hand duster estimate (measured once, then the scripted controller trusts it)
        wp, Rw = R.wrist_tf()
        dp, dR = self.duster_tf()
        gp = R.grasp_point()
        self.R_hd = Rw.T @ dR
        top, Rb = self.board_tf()
        rel = Rb.T @ dR                                   # square pad: line it up with the board's nearest axis
        psi = np.arctan2(rel[1, 0], rel[0, 0])
        self.pad_yaw = float(np.round(psi / (np.pi / 2)) * (np.pi / 2))
        self.off_h = Rw.T @ (dp - gp)
        # duster pose in the hand (wrist) frame at the start of the wipe: the reference for the slip metric
        self.duster_in_hand0 = Rw.T @ (self.grip_point() - wp)
        self.board_in_hand0 = self.board_in_left()
        if self.grasp_mode == "tripod":
            self.Rq_hold = np.asarray(self.tripod_q, float)       # where the guarded close stopped (+ squeeze)
        else:
            self.Rq_hold = finger_targets(R.cmd[:11])
        R.set_stiffness(R_WIPE_STIFF)
        if REFLEX and self.grasp_mode == "tripod":
            self._reflex_start()
        self.Lq_base = self._left_q(self.thumb_stop)
        self.tau, self.steps, self.s = 0.0, 0, 0.0
        self.act = np.zeros(N_ACT)
        self.prev_a = np.zeros(N_ACT, np.float32)
        self.depth, self.f_int = D0, 0.0
        self.tcorr = np.zeros(2)                          # accumulated wrist tilt correction (board u / v axes) [rad]
        self.Fn, self.cop, self.area, self.tilt_pad = 0.0, np.zeros(2), 0.0, np.zeros(2)
        top, Rb = self.board_tf()
        self.pad_start = top + Rb @ [*self.path_pts[0], 0.0]
        self.app_from = dp.copy()
        self.app_R = Rw.copy()
        self.st = dict(in_band=0, contact=0, over=0, wipe_steps=0, F_sum=0.0, F_max=0.0, board_slip=0.0, board_rot=0.0,
                       duster_slip=0.0, R_knuckle=0, R_kn_N=0.0, R_tip_N=0.0, R_palm=0, L_knuckle=0, L_palm=0, R_tips_ok=0,
                       outside=0, tilt_sum=0.0, tilt_n=0, ret=0.0)
        self.dropped = None
        if not self.reset_ok:
            self.dropped = "reset failed"
        return self._obs(), {}

    def _dirt_pattern(self, seed=None):
        rng = self.rng if seed is None else np.random.default_rng(seed)
        while True:
            d = np.zeros((NU, NV), bool)
            for _ in range(rng.integers(3, 7)):
                cu, cv = rng.uniform(0, NU), rng.uniform(0, NV)
                ru, rv = rng.uniform(1.5, 4.0), rng.uniform(2.0, 6.0)
                uu, vv = np.meshgrid(np.arange(NU) + 0.5, np.arange(NV) + 0.5, indexing="ij")
                d |= ((uu - cu) / ru) ** 2 + ((vv - cv) / rv) ** 2 < 1
            if d.mean() > 0.35 and (d[:, NV // 2:].sum() > 15) and (d[:, :NV // 2].sum() > 15):
                return d

    @staticmethod
    def _region_mask(region):
        m = np.zeros((NU, NV), bool)
        vc = GRID_V[0] + (np.arange(NV) + 0.5) * CELL
        cols = {"all": np.ones(NV, bool), "left": vc > 0, "right": vc < 0}[region]
        m[:, cols] = True
        return m

    # ------------------------------------------------------------------ sensing
    def _pad_contact(self):
        """Normal force of the board on the duster pad, centre of pressure (pad frame, cm), and the board cells
        under loaded contact points."""
        top, Rb = self.board_tf()
        dp, dR = self.duster_tf()
        n = Rb[:, 2]
        try:
            pts = self.board.get_contact_points_world()
        except self.sdp.Error:
            return 0.0, np.zeros(2), 0.0, []
        Fn, acc, cells, area, w = 0.0, np.zeros(3), set(), 0.0, 0.0
        for p in pts:
            ka, kb = hash(p.actor_a), hash(p.actor_b)
            if self.duster_key not in (ka, kb):
                continue
            f = np.asarray(p.force, float)
            if ka == self.board_key:            # force on the board from the duster -> flip to "on the duster"
                f = -f
            fn = float(f @ n)
            if fn <= 1e-4:
                continue
            x = 0.5 * (np.asarray(p.pos_a, float) + np.asarray(p.pos_b, float))
            Fn += fn
            acc += fn * x
            area += float(p.int_weight)
            q = Rb.T @ (x - top)
            iu, iv = int(np.floor((q[0] - GRID_U[0]) / CELL)), int(np.floor((q[1] - GRID_V[0]) / CELL))
            if 0 <= iu < NU and 0 <= iv < NV:
                cells.add((iu, iv))
        cop = np.zeros(2)
        if Fn > 1e-3:
            c = dR.T @ (acc / Fn - dp)
            cop = c[:2] * 100
        return Fn, cop, area, list(cells)

    # ------------------------------------------------------------------ the scripted base + residual
    def base_targets(self, a):
        """Pad target in the board frame (u, v, height) for the current time (residual not included)."""
        tau = self.tau
        if tau < T_APP:
            uv = self.path_pts[0]
            h = HOVER * (1 - smooth(tau / (0.85 * T_APP))) - self.depth * smooth((tau - 0.3) / 0.3)
        elif tau < T_APP + T_WIPE:
            uv = self._path_at(self.s)
            h = -self.depth
        else:
            uv = self._path_at(self.s)
            h = -self.depth + (HOVER + self.depth) * smooth((tau - T_APP - T_WIPE) / T_LIFTW)
        return uv, h

    def _reflex_start(self):
        """Reference touch at the start of the wipe: per-finger normal force and centre of pressure (tactile.py)."""
        from tactile import TactileArray
        if not hasattr(self, "tact"):
            self.tact = [TactileArray(self.scene, self.R.pads[i], n=8) for i in range(3)]   # thumb, index, middle
        for t in self.tact:
            t._prev_cop = None
            t.read()
        self.tact_ref = [(max(0.5, t.features["normal"]), t.features["cop"].copy()) for t in self.tact]
        self.reflex_q = np.zeros(3)
        self.rf_boost = 0.0
        self.reflex_log = []

    def _reflex_update(self):
        """Grip-force regulation from the fingertip tactile images (a slip reflex). The thumb is the positional anvil;
        the index and middle fingers flex or relax until each feels the target normal force, so the tripod stays
        balanced (an unloaded index lets the handle squirt out sideways from the thumb-middle pinch). A drifting
        centre of pressure or a high shear / normal ratio (incipient slip) raises the force target for a while."""
        drift, F, ratio = 0.0, np.zeros(3), 0.0
        for i, (t, (f0, c0)) in enumerate(zip(self.tact, self.tact_ref)):
            t.read(dt=SUB * DT)
            f = t.features
            F[i] = f["normal"]
            if f["normal"] > 0.5:
                drift = max(drift, float(np.linalg.norm(f["cop"] - c0)))
                ratio = max(ratio, f["shear_ratio"])
        slip = max(0.0, (drift - RF_DRIFT) / RF_DRIFT) + max(0.0, (ratio - RF_RATIO) / RF_RATIO)
        self.rf_boost = float(np.clip(0.97 * self.rf_boost + 0.2 * slip, 0.0, 1.0))
        target = RF_TARGET * (1.0 + self.rf_boost)
        for i in (1, 2):                                   # index, middle
            e = np.clip((target - F[i]) / target, -1.0, 1.0)
            self.reflex_q[i] = float(np.clip(self.reflex_q[i] + RF_GAIN * e, -RF_MAX / 2, RF_MAX))
        self.reflex_log.append((F.copy(), drift, ratio, self.rf_boost, self.reflex_q.copy()))

    def pad_tilt(self):
        """Pad tilt against the board [rad]: rotation about the board's u and v axes that would make the pad's
        bottom face parallel to the board top (what a camera / the in-hand pose estimate gives)."""
        _, Rb = self.board_tf()
        _, dR = self.duster_tf()
        n = Rb.T @ dR[:, 2]                               # pad normal in the board frame
        return np.array([-np.arctan2(n[1], n[2]), np.arctan2(n[0], n[2])])   # (about u, about v)

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        R, L = self.R, self.L
        self.act = 0.6 * self.act + 0.4 * a
        ac = self.act
        dt = DT * SUB
        wiping = T_APP <= self.tau < T_APP + T_WIPE
        if wiping:                                         # path progress (speed residual)
            self.s = min(self.path_len, self.s + self.path_len / T_WIPE * dt * (1.0 + RES_SPEED * ac[5]))
        # press depth: force P (v1 base) or force PI (v2 "align" base) on the measured pad force
        if self.base_mode in ("pcontrol", "align") and self.tau >= T_APP - 0.15:
            err = F_TARGET - self.Fn
            if self.base_mode == "align" and self.Fn > 0.05:
                self.f_int = float(np.clip(self.f_int + err * dt, -1.0, 1.0))
            ki = KI if self.base_mode == "align" else 0.0
            self.depth = float(np.clip(D0 + KP * err + ki * self.f_int, -0.003, 0.012))
        else:
            self.depth = D0
        # pad tilt feedback (v2 "align" base): turn the wrist until the pad lies flat on the board
        tilt = self.pad_tilt()
        self.tilt_pad = tilt
        if self.base_mode == "align" and self.tau >= T_APP - 0.2 and self.tau < T_APP + T_WIPE:
            self.tcorr = np.clip(self.tcorr - K_ALIGN * tilt, -ALIGN_MAX, ALIGN_MAX)
        if REFLEX and self.grasp_mode == "tripod":
            self._reflex_update()
        uv, h = self.base_targets(a)
        uv = uv + np.array([ac[0], ac[1]]) * RES_UV
        h = h - ac[2] * RES_DEPTH
        # board pose (measured) -> desired pad pose -> hand pose
        top, Rb = self.board_tf()
        rx, ry = self.tcorr[0] + ac[3] * RES_TILT, self.tcorr[1] + ac[4] * RES_TILT
        R_dd = Rb @ rot_x(rx) @ rot_y(ry) @ rot_z(self.pad_yaw)
        Rh = R_dd @ self.R_hd.T
        pad_w = top + Rb @ [uv[0], uv[1], h]
        if self.tau < T_APP:                                  # approach: blend from where the duster is
            s = smooth(self.tau / (0.7 * T_APP))
            pad_w = self.app_from + (pad_w - self.app_from) * s
            Rh = rot_blend(self.app_R, Rh, s)                  # and turn the hand gradually (v1 turned it at once)
        gp_target = pad_w - Rh @ self.off_h
        rot_h = mat_to_quat(Rh)
        # left hand: presentation tilt + residual tilt, grip squeeze
        wp_l, rot_l, _ = self._left_pose(self.tilt[0] + ac[6] * RES_BOARD_TILT, self.tilt[1])
        ql = self._left_q(self.thumb_stop, squeeze=max(0.0, ac[7]) * RES_SQUEEZE / 0.3)
        qr = self.Rq_hold.copy()
        if self.grasp_mode == "tripod":                      # squeeze: thumb, index, middle flex a little more / less
            for j in (0, 4, 6, 8, 10):
                qr[j] += 0.08 * ac[8] + SQ_BIAS
            if REFLEX:                                       # touch-driven grip regulation (slip reflex), per finger
                for i, js in enumerate(((0, 2), (4, 6), (8, 10))):
                    for j in js:
                        qr[j] += self.reflex_q[i]
        else:
            qr = finger_targets(np.clip(command_for(self.Rq_hold) + np.r_[np.full(5, 1), np.full(5, 1), 0] * ac[8] * 0.15, -1, 1))
        L.mount_wrist(wp_l, rot_l)
        for _ in range(SUB):
            R._mount(gp_target, rot_h)
            self._physics(1, left_q=ql, right_q=qr)
        self.tau += dt
        self.steps += 1
        return self._after_step(a, wiping)

    def _after_step(self, a, wiping):
        R, L, st = self.R, self.L, self.st
        Fn, cop, area, cells = self._pad_contact()
        self.Fn, self.cop, self.area = Fn, cop, area
        in_band = F_LO <= Fn <= F_HI
        new_in, new_out = 0, 0
        if in_band:
            for iu, iv in cells:
                if self.dirt[iu, iv]:
                    self.dirt[iu, iv] = False
                    if self.mask[iu, iv]:
                        new_in += 1
                    else:
                        new_out += 1
        # contacts of the wrong parts of the hands (summed link forces)
        rF, lF = R.pad_forces(), L.pad_forces()
        # knuckle contact = proximal / middle finger segments touching the OBJECT (duster / board); v1 counted every
        # knuckle contact, including the fingers touching each other
        r_kn, l_kn = R.knuckle_on(self.duster_key), L.knuckle_on(self.board_key)
        r_palm, l_palm = rF[5] > TOUCH_N, lF[5] > TOUCH_N
        r_knk, l_knk = r_kn > TOUCH_N, l_kn > TOUCH_N
        # slips: board in the left-hand frame, duster in the right-hand (wrist) frame [cm]
        bp, bR = self.board_in_left()
        b_slip = float(np.linalg.norm(bp - self.board_in_hand0[0])) * 100
        b_rot = rot_angle_deg(bR @ self.board_in_hand0[1].T)
        wp, Rw = R.wrist_tf()
        dp, _ = self.duster_tf()
        d_slip = float(np.linalg.norm(Rw.T @ (self.grip_point() - wp) - self.duster_in_hand0)) * 100
        tilt_deg = float(np.degrees(np.linalg.norm(self.tilt_pad)))
        if self.dropped is None:                           # stats only while both objects are held
            if wiping:
                st["wipe_steps"] += 1
                st["in_band"] += in_band
                st["contact"] += Fn > 0.05
                st["over"] += Fn > F_HI
                st["F_sum"] += Fn
                if Fn > 0.05:
                    st["tilt_sum"] += tilt_deg
                    st["tilt_n"] += 1
            st["F_max"] = max(st["F_max"], Fn)
            st["board_slip"] = max(st["board_slip"], b_slip)
            st["board_rot"] = max(st["board_rot"], b_rot)
            st["duster_slip"] = max(st["duster_slip"], min(d_slip, 3.0))   # a drop ends the episode at 3 cm
            st["R_knuckle"] += r_knk
            st["R_kn_N"] += r_kn
            st["R_tip_N"] += float(rF[:5].sum())
            st["R_palm"] += r_palm
            st["L_knuckle"] += l_knk
            st["L_palm"] += l_palm
            st["R_tips_ok"] += bool(rF[0] > 0.05 and (rF[1:5] > 0.05).any() and not r_palm)
            st["outside"] += new_out
        # reward: dense newly-cleaned cells carry most of the weight (sum over an episode = 10 x cleaned fraction)
        r = 10.0 * new_in / self.n_region - 2.0 * new_out / self.n_region
        if wiping:
            r += 0.01 * in_band - 0.02 * max(0.0, Fn - F_HI)
            if Fn > 0.05:                                  # tilt alignment: pad flat on the board
                r += 0.01 * float(np.clip(1.0 - tilt_deg / 4.0, -1.0, 1.0))
        r -= 0.01 * b_slip + 0.001 * b_rot
        r -= 0.005 * min(r_kn, 10.0) + 0.02 * r_palm + 0.02 * (l_knk or l_palm)
        r -= KN_STEP * r_knk                               # v3: also a per-step penalty for any knuckle touching the duster
        r -= 0.002 * float(np.square(a - self.prev_a).sum())
        done = False
        if self.dropped is None:
            if d_slip > 3.0 or dp[2] < self.board_tf()[0][2] - 0.04:
                self.dropped = "duster"
            elif b_slip > 3.0 or b_rot > 20:
                self.dropped = "board"
            if self.dropped is not None:
                r -= 5.0
        if self.dropped is not None:
            done = True
        if self.steps >= N_STEPS:
            done = True
        self.prev_a = a.astype(np.float32)
        st["ret"] += r
        info = {}
        if done:
            info = self.summary()
        return self._obs(), float(r), done, False, info

    def summary(self):
        st = self.st
        cleaned = 1.0 - (self.dirt & self.mask).sum() / self.n_region
        ws = max(1, st["wipe_steps"])
        n = max(1, self.steps)
        ok = bool(self.reset_ok)
        return dict(cleaned=float(cleaned), region=self.region, in_band=st["in_band"] / ws, contact=st["contact"] / ws,
                    over=st["over"] / ws, F_mean=st["F_sum"] / max(1, st["contact"]), F_max=st["F_max"],
                    tilt_deg=st["tilt_sum"] / max(1, st["tilt_n"]),
                    board_slip_cm=st["board_slip"], board_rot_deg=st["board_rot"],
                    duster_slip_cm=st["duster_slip"] if ok else float("nan"),
                    dropped=self.dropped or "", duster_drop=self.dropped == "duster", board_drop=self.dropped == "board",
                    R_knuckle=st["R_knuckle"], R_knuckle_frac=st["R_knuckle"] / n, R_palm=st["R_palm"],
                    L_knuckle=st["L_knuckle"], L_palm=st["L_palm"], R_tips_frac=st["R_tips_ok"] / n,
                    R_knuckle_share=st["R_kn_N"] / max(1e-6, st["R_kn_N"] + st["R_tip_N"]), outside_cells=st["outside"],
                    steps=self.steps, ret=st["ret"], reset_ok=ok, pick_knuckle_frac=getattr(self, "pick_kn_frac", float("nan")))

    # ------------------------------------------------------------------ observation
    def _obs_layout(self):
        return (["t", "ph0", "ph1", "ph2", "prog"] + ["reg0", "reg1", "reg2"] + ["pu", "pv", "ph", "nx", "ny", "ys", "yc"]
                + ["tu", "tv", "th"] + ["Fn", "cu", "cv", "area"] + [f"rf{i}" for i in range(6)] + ["rkn"]
                + [f"lf{i}" for i in range(6)] + ["lkn"] + ["broll", "bpitch", "bsx", "bsy", "bsz", "brot"]
                + ["dsx", "dsy", "dsz"] + [f"dirt{i}" for i in range(15)] + ["depth", "fint", "tiltu", "tiltv", "corru", "corrv"]
                + [f"pa{i}" for i in range(N_ACT)])

    def _obs(self):
        R, L = self.R, self.L
        top, Rb = self.board_tf()
        dp, dR = self.duster_tf()
        rel = Rb.T @ (dp - top)
        Rrel = Rb.T @ dR
        ph = np.zeros(3)
        ph[0 if self.tau < T_APP else (1 if self.tau < T_APP + T_WIPE else 2)] = 1
        reg = np.zeros(3)
        reg[REGIONS.index(self.region)] = 1
        uv, h = self.base_targets(np.zeros(N_ACT))
        bp, bR = self.board_in_left()
        bs = (bp - self.board_in_hand0[0]) * 100
        wp, Rw = R.wrist_tf()
        ds = (Rw.T @ (self.grip_point() - wp) - self.duster_in_hand0) * 100
        coarse = (self.dirt & self.mask).reshape(3, 3, 5, 4).mean(axis=(1, 3)).ravel()      # 3 x 5 coarse map
        roll = np.arctan2(Rb[2, 1], Rb[2, 2])
        pitch = -np.arcsin(np.clip(Rb[2, 0], -1, 1))
        yaw = np.arctan2(Rrel[1, 0], Rrel[0, 0])
        o = np.concatenate([[self.tau / T_EP], ph, [self.s / max(1e-6, self.path_len)], reg,
                            rel * [20, 20, 50], Rrel[:2, 2] * 5, [np.sin(yaw) * 5, np.cos(yaw)],
                            np.r_[uv * 20, h * 50], [self.Fn / 3.0], self.cop / 3.0, [self.area * 1e4],
                            np.clip(R.pad_forces() / 3.0, 0, 5), [np.linalg.norm(R.knuckle_force()) / 3.0],
                            np.clip(L.pad_forces() / 3.0, 0, 5), [np.linalg.norm(L.knuckle_force()) / 3.0],
                            np.degrees([roll, pitch]) / 10, bs, [rot_angle_deg(bR @ self.board_in_hand0[1].T) / 5], ds,
                            coarse * 3, [self.depth * 300, self.f_int], np.degrees(self.tilt_pad) / 4, np.degrees(self.tcorr) / 4,
                            self.prev_a])
        return np.clip(np.nan_to_num(o), -10, 10).astype(np.float32)


# ====================================================================== scripted baselines
def scripted_fixed():
    """Zig-zag at a fixed press depth below the (measured) board surface, no force feedback."""
    def act(env, obs):
        return np.zeros(N_ACT, np.float32)
    act.base = "fixed"
    return act


def scripted_align():
    """v2 improved scripted controller: zig-zag + force PI on the press depth + pad tilt feedback on the wrist."""
    def act(env, obs):
        return np.zeros(N_ACT, np.float32)
    act.base = "align"
    return act


def scripted_pcontrol():
    """Zig-zag with the force P-controller on the press depth (the RL residual's base)."""
    def act(env, obs):
        return np.zeros(N_ACT, np.float32)
    act.base = "pcontrol"
    return act


if __name__ == "__main__":
    import time
    t0 = time.time()
    env = TwoHandWipeEnv(seed=0, grasp=os.environ.get("TW_GRASP", "learned"))
    print(f"built in {time.time() - t0:.1f} s, obs {env.n_obs}, soft pad {env.soft_pad}", flush=True)
    for base in ("fixed", "pcontrol"):
        env.base_mode = base
        for ep in range(2):
            t1 = time.time()
            o, _ = env.reset(seed=ep, options=dict(region="all"))
            t2 = time.time()
            done = False
            while not done:
                o, r, done, _, info = env.step(np.zeros(N_ACT, np.float32))
            print(f"{base:9s} ep {ep}: reset {t2 - t1:.1f} s, wipe {time.time() - t2:.1f} s  " +
                  "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in info.items()), flush=True)
