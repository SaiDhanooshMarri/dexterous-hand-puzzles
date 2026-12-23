# Concepts used: touch-typing finger zones (QWERTY home-row method), guarded fingertip keystrokes with a touch-based
# click detection, feedforward + integral fingertip positioning, keyboard firmware debouncing with hysteresis.
"""LAPTOP TYPING: two floating Wuji Hand 2 hands type an email on a laptop keyboard (SuperDex physics).

Scene (physics in SuperDex, MuJoCo only draws it, see render_laptop.py):
  * a desk with an open laptop: base (deck) 30 x 21 x 1.5 cm, lid on a hinge at the back, opened 110 deg, with a
    screen. The laptop's position and yaw on the desk are randomised per episode (the hands are not told: they
    use the key positions found in the camera image, see laptop_perception.py).
  * a 41-key keyboard: number row, QWERTY letters, comma, period, space bar, enter and backspace. Keycaps are 16 mm
    (19.05 mm pitch, wide keys scaled), each a separate rigid body on a prismatic joint (2.0 mm of travel) with a
    preloaded return spring. The keyboard "firmware" registers a key when it travels past 1.2 mm and releases it
    below 0.6 mm (hysteresis), as a real switch does.

Typing (scripted controller, no learning):
  * each character is mapped to a key and a finger by touch-typing zones (left hand: q a z 1 ... t g b 5 columns,
    right hand: y h n 6 ... p 0 enter backspace; space with a thumb). Option `fingers="index"`: index fingers only.
  * keystroke: move the chosen fingertip 16 mm above the key (feedforward from the calibrated fingertip offset plus
    a slowly learned per-finger correction from the measured fingertip position), settle there, then press the
    hand straight down with that finger curled and the others lifted. The click is felt: the fingertip has sunk
    1.8 mm since first touch, or the contact force stays above 2.5 N. Then lift. If the screen shows no new
    character, the key is pressed once more (a retry). Only fingertip links should touch the keys; knuckle or palm
    contacts are counted.
  * the two hands take turns. The idle hand pre-positions over its next key only if the other hand works more than
    9 cm away; otherwise it waits raised beside the keyboard. A hand hands over the turn only after it has left.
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

from grasp_carry_env import DT, quat_to_R, smooth  # noqa: E402
from two_hand_wipe_env import LEFT_ASSET, RIGHT_ASSET, Hand, mat_to_quat, rot_z  # noqa: E402

E = os.environ.get
TABLE_Z = 0.75
# ---------------------------------------------------------------- laptop (keyboard frame: u right, v away from the user, w up)
DECK = np.array([0.300, 0.210, 0.015])                 # width (u), depth (v), thickness
LID = np.array([0.300, 0.200, 0.006])
LID_OPEN = np.radians(110.0)                            # lid angle from the deck
KB_V = 0.028                                            # keyboard centre: this far behind the deck centre (palm rest in front)
LAP_XY0 = np.array([0.40, 0.0])                         # nominal deck centre on the desk
PITCH = 0.01905
CAP = 0.016                                             # 1u keycap size
CAP_T = 0.003                                           # keycap thickness
CAP_GAP = 0.0035                                        # keycap bottom above the deck when released
TRAVEL = float(E("LT_TRAVEL", 0.0020))
ACT, REL = 0.0012, 0.0006                               # switch actuation / release points [m of travel]
KEY_DENSITY = float(E("LT_KEY_DENSITY", 3000.0))        # 2.3 g for a 1u cap
KEY_K = float(E("LT_KEY_K", 1.0))                       # spring stiffness scale (see laptop_probe.py keyspring)
KEY_PRELOAD = float(E("LT_KEY_PRELOAD", 0.004))         # spring rest point above the released key [m]
KEY_FRICTION = 0.7
DECK_DENSITY = 2000.0                                   # 1.9 kg base
# ---------------------------------------------------------------- hands
R_ROT0 = np.column_stack([[0, 1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)   # palm down, fingers +x, thumb +y
L_ROT0 = np.column_stack([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]).astype(float)   # palm down, fingers +x, thumb -y
TYPE_STIFF = float(E("LT_STIFF", 12.0))
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FSL = {"thumb": slice(0, 4), "index": slice(4, 8), "middle": slice(8, 12), "ring": slice(12, 16), "pinky": slice(16, 20)}
FI = {f: i for i, f in enumerate(FINGERS)}
# finger postures (per finger: mcp, abd, pip, dip; thumb: cmc flex, cmc abd, mcp, ip)
Q_THUMB_REST = [float(x) for x in E("LT_TH_REST", "0.80,0.60,0.60,0.40").split(",")]    # tucked up over the index (a thumb sticking out sideways hit the other hand)
Q_THUMB_READY = [float(x) for x in E("LT_TH_READY", "0.30,-0.15,0.30,0.20").split(",")]  # thumb abducted down (space bar)
Q_THUMB_PRESS = [float(x) for x in E("LT_TH_PRESS", "0.30,-0.50,0.30,0.20").split(",")]
Q_F_LIFT = [float(x) for x in E("LT_F_LIFT", "0.0,0.0,0.40,0.30").split(",")]      # idle fingers, raised
Q_F_READY = [float(x) for x in E("LT_F_READY", "0.30,0.0,0.85,0.60").split(",")]    # the striking finger, ready
Q_F_PRESS = [float(x) for x in E("LT_F_PRESS", "0.75,0.0,0.85,0.60").split(",")]    # the striking finger, end of the stroke
CDT = 4 * DT                                            # control step 0.02 s (50 Hz)
HOVER = float(E("LT_HOVER", 0.016))                     # fingertip above the keycap before a stroke [m] (at 8 mm the
#                                                         fingertip model error after a finger change pressed keys on the way in)
F_TOUCH, F_CLICK, F_LIFTED = 0.08, float(E("LT_F_CLICK", 2.5)), 0.05
STROKE = E("LT_STROKE", "wrist")                         # "wrist": hand moves the curled finger straight down; "finger": finger flex
V_PRESS = float(E("LT_V_PRESS", 0.10))                  # wrist stroke speed [m/s] (stroke phase 0..1 covers PRESS_RATE)
WAIT_UP = float(E("LT_WAIT_UP", 0.012))                 # a waiting fingertip stays this much higher than the hover point
CLICK_TRAVEL = float(E("LT_CLICK_TRAVEL", 0.0018))        # fingertip sink since first touch that counts as the key bottoming out (wrist stroke: the finger pose is fixed, so this is reliable)
PRESS_RATE = float(E("LT_PRESS_RATE", 4.0))             # stroke progress per second (0 -> 1 = ready -> press)
LIFT_RATE = float(E("LT_LIFT_RATE", 6.0))
V_MOVE = float(E("LT_V", 0.35))                         # fingertip transfer speed [m/s]
K_TIP = float(E("LT_KTIP", 0.5))                        # fingertip xy feedback gain per control step
TOUCH_N = 0.3
REST_OUT = float(E("LT_REST_OUT", 0.035))
SEP_Y = float(E("LT_SEP", 0.09))                       # hands keep this far apart sideways
DEBUG = int(E("LT_DEBUG", 0))


# ---------------------------------------------------------------- keyboard layout
def layout():
    """Keys of the keyboard, in the keyboard frame [m] (u right, v away; centre of the cap). `w`, `d`: cap size."""
    keys = []

    def add(name, label, char, u, row, wu=1.0):
        keys.append(dict(name=name, label=label, char=char, u=u * PITCH, v=(2 - row) * PITCH, row=row,
                         w=wu * PITCH - (PITCH - CAP), d=CAP))

    for i, c in enumerate("1234567890"):
        add(c, c, c, 1.5 + i, 0)
    add("backspace", "back", "\b", 11.75, 0, 1.5)
    for i, c in enumerate("qwertyuiop"):
        add(c, c.upper(), c, 2.0 + i, 1)
    for i, c in enumerate("asdfghjkl"):
        add(c, c.upper(), c, 2.25 + i, 2)
    add("enter", "enter", "\n", 11.625, 2, 1.75)
    for i, c in enumerate("zxcvbnm"):
        add(c, c.upper(), c, 2.75 + i, 3)
    add("comma", ",", ",", 9.75, 3)
    add("period", ".", ".", 10.75, 3)
    add("space", "", " ", 6.75, 4, 5.0)
    us = [k["u"] for k in keys]
    uc = 0.5 * (min(us) + max(us))
    for k in keys:
        k["u"] -= uc
    return keys


KEYS = layout()
KEY_BY_NAME = {k["name"]: i for i, k in enumerate(KEYS)}
KEY_BY_CHAR = {k["char"]: i for i, k in enumerate(KEYS)}
# touch-typing zones: (hand, finger) per key column (standard QWERTY fingering)
ZONE = {}
for _c in "1qaz":
    ZONE[_c] = ("L", "pinky")
for _c in "2wsx":
    ZONE[_c] = ("L", "ring")
for _c in "3edc":
    ZONE[_c] = ("L", "middle")
for _c in "45rtfgvb":
    ZONE[_c] = ("L", "index")
for _c in "67yuhjnm":
    ZONE[_c] = ("R", "index")
ZONE.update({"8": ("R", "middle"), "i": ("R", "middle"), "k": ("R", "middle"), "comma": ("R", "middle")})
ZONE.update({"9": ("R", "ring"), "o": ("R", "ring"), "l": ("R", "ring"), "period": ("R", "ring")})
ZONE.update({"0": ("R", "pinky"), "p": ("R", "pinky"), "enter": ("R", "pinky"), "backspace": ("R", "pinky")})
ZONE["space"] = ("R", E("LT_SPACE_FINGER", "thumb"))
# rest spots of an idle hand (index fingertip over A / L, raised): the Wuji hands are wider than human hands, and with
# the idle hand at F / J the other hand ran into it whenever it typed a centre key
HOME = {"L": ("a", "index"), "R": ("l", "index")}


def kb_frame(xy, yaw):
    """Keyboard frame origin (key-cap top plane over the keyboard centre) and rotation, for a deck centre / yaw."""
    Rk = rot_z(yaw) @ rot_z(-np.pi / 2)                 # u = -y (right as seen by the robot), v = +x (away)
    O = np.r_[xy, TABLE_Z + DECK[2]] + Rk @ np.array([0.0, KB_V, 0.0])
    return O, Rk


def cap_top_z():
    return TABLE_Z + DECK[2] + CAP_GAP + CAP_T


# ---------------------------------------------------------------- scene
def grid_box_mesh(half, n=6):
    """Closed box surface with every face split into an n x n grid. The plain 8-vertex box let a fingertip sink 3 mm
    into the middle of a thin key cap without pushing it (contact is found from the vertices, and the cap top had
    only its 4 corners)."""
    hx, hy, hz = half
    verts, index, faces = [], {}, []

    def vid(p):
        k = tuple(np.round(p, 7))
        if k not in index:
            index[k] = len(verts)
            verts.append(p)
        return index[k]

    for ax in range(3):
        for sgn in (-1.0, 1.0):
            u, v = [i for i in range(3) if i != ax]
            g = np.linspace(-1.0, 1.0, n + 1)
            ids = np.zeros((n + 1, n + 1), int)
            for i, a in enumerate(g):
                for j, b in enumerate(g):
                    p = np.zeros(3)
                    p[ax], p[u], p[v] = sgn * half[ax], a * half[u], b * half[v]
                    ids[i, j] = vid(p)
            for i in range(n):
                for j in range(n):
                    q = [ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]]
                    tri = [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                    # outward winding: (u x v) points along +ax for the cyclic axis order
                    for t in tri:
                        a_, b_, c_ = (np.array(verts[t[0]]), np.array(verts[t[1]]), np.array(verts[t[2]]))
                        nrm = np.cross(b_ - a_, c_ - a_)
                        faces.append(t if nrm[ax] * sgn > 0 else [t[0], t[2], t[1]])
    return np.array(verts, np.float32), np.array(faces, np.int32)


class LaptopScene:
    """SuperDex scene: desk, laptop (deck + static lid), 41 sprung keys, two floating hands. No task logic."""

    def __init__(self, seed=0, pose=None):
        import superdex.physics as sdp
        import superdex.robotics as sdr

        import openarm_pick_place as opp
        from materials import box_tri_mesh, contact_params
        self.sdp, self.sdr, self.opp = sdp, sdr, opp
        if not getattr(LaptopScene, "_sdp_ready", False):
            sdp.initialize(num_worker_threads=0)
            LaptopScene._sdp_ready = True
        self.rng = np.random.default_rng(seed)
        if pose is None:
            pose = (LAP_XY0 + self.rng.uniform([-0.02, -0.03], [0.02, 0.03]), np.radians(self.rng.uniform(-8, 8)))
        self.lap_xy, self.lap_yaw = np.asarray(pose[0], float), float(pose[1])
        self.KO, self.RK = kb_frame(self.lap_xy, self.lap_yaw)
        sc = self.scene = sdp.create_scene("laptop")
        sc.set_gravity([0, 0, -9.81])
        T = sdp.TransformRT
        self.table = sc.create_rigid_actor(name="table", shape=opp.make_box_shape([0.45, 0.60, 0.02]), is_static=True,
                                           world_from_local=T(rotation=[0, 0, 0, 1], translation=[0.45, 0.0, TABLE_Z - 0.02]))
        # deck: static box, local frame = keyboard axes
        qk = mat_to_quat(self.RK).tolist()
        dc = np.r_[self.lap_xy, TABLE_Z + DECK[2] / 2]
        v, f = box_tri_mesh(DECK / 2)
        # the deck is a dynamic body resting on the desk (1.3 kg): SuperDex's prismatic joint needs two dynamic actors
        self.deck = sc.create_rigid_actor(name="deck", shape=sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten()),
                                          density=DECK_DENSITY, contact=contact_params(type("M", (), {"friction": 1.0})()),   # rubber feet
                                          world_from_local=T(rotation=qk, translation=dc.tolist()))
        # lid: static, hinged at the back edge of the deck, opened LID_OPEN from the deck
        self.hinge = np.r_[self.lap_xy, TABLE_Z + DECK[2]] + self.RK @ np.array([0.0, DECK[1] / 2, 0.0])
        a = LID_OPEN
        lid_dir = self.RK @ np.array([0.0, -np.cos(a), np.sin(a)])           # from the hinge to the lid's top edge
        lid_n = self.RK @ np.array([0.0, -np.sin(a), -np.cos(a)])             # screen normal (towards the user)
        self.R_lid = np.column_stack([self.RK[:, 0], lid_dir, lid_n])        # lid local: x = u, y = up the screen, z = out
        self.lid_c = self.hinge + lid_dir * (LID[1] / 2 + 0.004) - lid_n * LID[2] / 2   # 4 mm clear of the deck
        v, f = box_tri_mesh(LID / 2)
        self.lid = sc.create_rigid_actor(name="lid", shape=sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten()),
                                         is_static=True, world_from_local=T(rotation=mat_to_quat(self.R_lid).tolist(),
                                                                            translation=self.lid_c.tolist()))
        # keys
        self.keys, self.key_rest, self.key_springs, self.key_joints = [], [], [], []
        kc = contact_params(type("M", (), {"friction": KEY_FRICTION})())
        z_rest = TABLE_Z + DECK[2] + CAP_GAP + CAP_T / 2
        for k in KEYS:
            half = [k["w"] / 2, k["d"] / 2, CAP_T / 2]
            v, f = grid_box_mesh(half, int(max(4, round(k["w"] / 0.004))) if k["w"] > 0.03 else 4)
            p = self.KO + self.RK @ np.array([k["u"], k["v"], 0.0])
            p[2] = z_rest
            act = sc.create_rigid_actor(name="key_" + k["name"], shape=sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten()),
                                        density=KEY_DENSITY, contact=kc, world_from_local=T(rotation=qk, translation=p.tolist()))
            act.register_query(sdp.QueryType.CONTACT_POINTS)
            mass = KEY_DENSITY * k["w"] * k["d"] * CAP_T
            self.keys.append(act)
            self.key_rest.append(p.copy())
            # prismatic joint to the deck (vertical travel, stops at 0 and -TRAVEL) + rotation locked to the deck
            self.key_joints.append(sc.create_rigid_prismatic_joint_constraint(
                actor_a=self.deck.get_handle(), actor_b=act.get_handle(), free_axis=[0.0, 0.0, 1.0],
                min=-TRAVEL, max=0.0, stiffness=float(E("LT_JOINT_K", 1e6)), damping=float(E("LT_JOINT_D", 0.0))))
            self.key_joints.append(sc.create_joint_rotation_tracking_constraint(
                actor_a=self.deck.get_handle(), actor_b=act.get_handle(), stiffness=float(E("LT_ROT_K", 1e6))))
            del mass
            # return spring: a soft pull towards a point KEY_PRELOAD above the released position (preloaded spring);
            # the joint's upper stop holds the key up, so a finger needs about k * preload to start moving it
            ks = 120.0 * KEY_K                                               # [N/m]; wide keys: stabilisers keep the same feel
            # (a soft spherical joint between the key and a deck point KEY_PRELOAD above it: an internal spring, so
            # the deck carries the reaction; world-anchored springs lifted the whole laptop off the desk)
            deck_local = self.RK.T @ (p + [0, 0, KEY_PRELOAD] - dc)
            self.key_springs.append(sc.create_rigid_spherical_joint_constraint(
                actor_a=self.deck.get_handle(), actor_b=act.get_handle(), local_pos_a=deck_local.tolist(),
                local_pos_b=[0.0, 0.0, 0.0], stiffness=ks, damping=0.6 * KEY_K))
        self.key_rest = np.array(self.key_rest)
        self.key_hash = {hash(a.get_handle()): i for i, a in enumerate(self.keys)}
        self.ctx = sdr.create_context()
        # the asset root frame is the wrist frame turned 180 deg (measured: wrist R = spawn R @ M); spawn with R @ M so the
        # wrist starts in the commanded orientation (spawned unrotated, the mount had to swing the hand round by 180
        # deg, and the right hand sometimes jammed half-way, 77 deg off)
        M_R = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
        M_L = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)
        self.R = Hand(self, RIGHT_ASSET, mat_to_quat(R_ROT0 @ M_R), [0.25, -0.12, TABLE_Z + 0.15], TYPE_STIFF, "right")
        self.L = Hand(self, LEFT_ASSET, mat_to_quat(L_ROT0 @ M_L), [0.25, 0.12, TABLE_Z + 0.15], TYPE_STIFF, "left")
        self.L.grasp_local = self.L.grasp_local * np.array([1.0, -1.0, 1.0])
        self.hands = {"R": self.R, "L": self.L}
        for H in (self.R, self.L):
            H.q = np.zeros(20)
            H.gp_t, H.rot_t = None, None
            H.corr = {f: np.zeros(2) for f in FINGERS}
            H.finger_now = None
            H.pad_actor = {}
            for f in FINGERS:
                H.pad_actor[f] = H.pads[FI[f]]
        self.on_step = None
        self.travel = np.zeros(len(KEYS))
        self.tip_F = {s: np.zeros(5) for s in "RL"}
        self.bad_F = {s: 0.0 for s in "RL"}
        self.link_force = {}
        self.tip_local = load_tip_offsets()
        self.r_model = load_r_model()

    # ------------------------------------------------------------------ stepping
    def physics(self, n=1):
        for _ in range(n):
            for H in (self.R, self.L):
                if H.gp_t is not None:
                    H._mount(H.gp_t, H.rot_t)
                H.apply(H.q)
            self.scene.step(DT)
            if self.on_step is not None:
                self.on_step()

    def command(self, H, gp, R=None, q=None):
        H.gp_t = np.asarray(gp, float)
        if R is not None:
            H.rot_t = np.asarray(mat_to_quat(R), float)
        if q is not None:
            H.q = np.asarray(q, float)

    # ------------------------------------------------------------------ sensing
    def key_travel(self):
        out = np.zeros(len(self.keys))
        for i, a in enumerate(self.keys):
            out[i] = self.key_rest[i][2] - float(a.get_center_of_mass_transform().translation[2])
        return out

    def key_centre(self, i):
        """Ground-truth key-cap top centre (world)."""
        t = self.keys[i].get_center_of_mass_transform()
        return np.asarray(t.translation, float) + np.array([0, 0, CAP_T / 2])

    def sense(self):
        """Key travel, and every hand-link contact on the keys: fingertip force per finger, knuckle / palm force."""
        self.travel = self.key_travel()
        self.link_force = {}
        tipF = {s: np.zeros(5) for s in "RL"}
        bad = {s: 0.0 for s in "RL"}
        key_by, key_links = {}, {}
        self._cp = {}
        for i, a in enumerate(self.keys):
            try:
                pts = a.get_contact_points_world()
            except self.sdp.Error:
                continue
            kh = hash(a.get_handle())
            for p in pts:
                ka, kb = hash(p.actor_a), hash(p.actor_b)
                other = kb if ka == kh else ka
                fa = float(np.linalg.norm(np.asarray(p.force, float)))
                for s, H in self.hands.items():
                    cls = H.link_class.get(other)
                    if cls is None:
                        continue
                    self.link_force[other] = self.link_force.get(other, 0.0) + fa
                    if cls[0] == "tip":
                        tipF[s][FI[cls[1]]] += fa
                        if fa > 0.02:
                            cp = 0.5 * (np.asarray(p.pos_a, float) + np.asarray(p.pos_b, float))
                            acc = self._cp.setdefault((s, cls[1]), [np.zeros(3), 0.0])
                            acc[0] += cp * fa
                            acc[1] += fa
                        key_by.setdefault((s, cls[1]), {}).setdefault(i, 0.0)
                        key_by[(s, cls[1])][i] += fa
                    else:
                        bad[s] += fa
                    if DEBUG:
                        key_links.setdefault(i, []).append((s, H.link_names.get(other, "?"), round(fa, 2)))
        # knuckle / palm contact with the deck or the lid (not with the other fingers)
        for s, H in self.hands.items():
            bad[s] += self._knuckle_on_laptop(H)
        self.tip_F, self.bad_F, self.key_by, self.key_links = tipF, bad, key_by, key_links

    def dbg_contacts(self, H):
        """(debug) every contact of this hand's links with anything except its own links: (link, other, force)."""
        if not getattr(H, "_dbg_q", False):
            for _, a, _, _ in H.links:
                try:
                    a.register_query(self.sdp.QueryType.CONTACT_POINTS)
                except Exception:
                    pass
            H._dbg_q = True
        names = {hash(self.deck.get_handle()): "deck", hash(self.lid.get_handle()): "lid", hash(self.table.get_handle()): "table"}
        names.update({hash(k.get_handle()): "key_" + KEYS[i]["name"] for i, k in enumerate(self.keys)})
        for s2, H2 in self.hands.items():
            for hsh, nm in H2.link_names.items():
                names[hsh] = s2 + ":" + nm
        out = {}
        for _, a, _, _ in H.links:
            try:
                pts = a.get_contact_points_world()
            except self.sdp.Error:
                continue
            me = hash(a.get_handle())
            for p in pts:
                o = hash(p.actor_b) if hash(p.actor_a) == me else hash(p.actor_a)
                nm = names.get(o, "?")
                if nm.startswith(("R:", "L:")) and nm[0] == ("R" if H is self.R else "L"):
                    continue
                k = (a.get_name().rsplit("/", 1)[-1][-18:], nm)
                out[k] = round(out.get(k, 0.0) + float(np.linalg.norm(np.asarray(p.force, float))), 2)
        out = {k: v for k, v in out.items() if v > 0.02}
        H2 = self.L if H is self.R else self.R
        P1 = [(n, np.asarray(a.get_root_transform().translation, float)) for _, a, n, _ in H.links]
        P2 = [(n, np.asarray(a.get_root_transform().translation, float)) for _, a, n, _ in H2.links]
        d, n1, n2 = min((np.linalg.norm(p - q), a, b) for a, p in P1 for b, q in P2)
        out["closest other-hand link"] = (round(d * 1000, 1), n1, n2)
        out["other grasp pt"] = np.round(H2.grasp_point() * 1000).astype(int).tolist()
        out["other gp_t"] = np.round(H2.gp_t * 1000).astype(int).tolist()
        return out

    def _knuckle_on_laptop(self, H):
        if not getattr(H, "_kn_q", False):
            for a in H.knuckles:
                a.register_query(self.sdp.QueryType.CONTACT_POINTS)
            H._kn_q = True
        keys = {hash(self.deck.get_handle()), hash(self.lid.get_handle())}
        f = 0.0
        for a in H.knuckles + [H.wrist]:
            try:
                pts = a.get_contact_points_world()
            except self.sdp.Error:
                continue
            for p in pts:
                if hash(p.actor_a) in keys or hash(p.actor_b) in keys:
                    fa = float(np.linalg.norm(np.asarray(p.force, float)))
                    f += fa
                    if DEBUG and fa > 0.1:
                        self.dbg_laptop = getattr(self, "dbg_laptop", {})
                        cp = 0.5 * (np.asarray(p.pos_a, float) + np.asarray(p.pos_b, float))
                        what = "deck" if hash(self.deck.get_handle()) in (hash(p.actor_a), hash(p.actor_b)) else "lid"
                        self.dbg_laptop[a.get_name().rsplit("/", 1)[-1]] = (round(fa, 2), what, np.round(cp * 1000).astype(int).tolist(),
                                                                            np.round(np.asarray(self.deck.get_center_of_mass_transform().translation) * 1000).astype(int).tolist())
        return f

    # ------------------------------------------------------------------ fingertips
    def r_of(self, side, finger, s):
        """Fingertip offset from the grasp point (hand frame) at stroke phase s, from the in-air calibration."""
        tab = self.r_model[side][finger]
        x = s * (len(tab) - 1)
        i = int(min(len(tab) - 2, np.floor(x)))
        return tab[i] + (tab[i + 1] - tab[i]) * (x - i)

    def tip_pos(self, side, finger):
        """Fingertip contact point (world): the pad link pose applied to the calibrated pad-local tip offset."""
        a = self.hands[side].pad_actor[finger]
        tf = a.get_root_transform()
        return np.asarray(tf.translation, float) + quat_to_R(np.asarray(tf.rotation, float)) @ self.tip_local[side][finger]


TIP_FILE = HERE / "render_cache" / "laptop_tip_offsets.json"


def load_tip_offsets():
    import json
    if TIP_FILE.exists():
        d = json.loads(TIP_FILE.read_text())
        return {s: {f: np.asarray(d[s][f], float) for f in FINGERS} for s in "RL"}
    return {s: {f: np.zeros(3) for f in FINGERS} for s in "RL"}


def load_r_model():
    import json
    if TIP_FILE.exists():
        d = json.loads(TIP_FILE.read_text()).get("r_model")
        if d:
            return {s: {f: np.asarray(d[s][f], float) for f in FINGERS} for s in "RL"}
    return {s: {f: np.zeros((2, 3)) for f in FINGERS} for s in "RL"}


# ---------------------------------------------------------------- keyboard firmware + text box
class Keyboard:
    """Registers key presses from key travel (actuation ACT, release REL), and edits the text buffer."""

    DEBOUNCE = 0.03                                        # [s] a key must stay released this long before it can fire again

    def __init__(self):
        self.down = np.zeros(len(KEYS), bool)
        self.t_up = np.full(len(KEYS), -1.0)
        self.text = ""
        self.events = []                                   # (t, key index)

    def update(self, travel, t):
        new = []
        for i in np.nonzero((travel > ACT) & ~self.down & (t - self.t_up > self.DEBOUNCE))[0]:
            self.down[i] = True
            new.append(int(i))
            self.events.append((t, int(i)))
            c = KEYS[i]["char"]
            if c == "\b":
                self.text = self.text[:-1]
            else:
                self.text += c
        up = self.down & (travel < REL)
        self.t_up[up] = t
        self.down &= ~up
        return new


def cer(hyp, ref):
    """Character error rate: Levenshtein distance / len(ref)."""
    n, m = len(ref), len(hyp)
    d = np.arange(m + 1)
    for i in range(1, n + 1):
        prev, d[0] = d[0], i
        for j in range(1, m + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev, d[j] = d[j], cur
    return float(d[m]) / max(1, n)


# ---------------------------------------------------------------- task
class TypingTask(LaptopScene):
    """Scripted two-hand typing. `key_xy`: world xy of every key centre that the hands aim at (from perception, or
    the ground truth). Per-hand programs are generators that yield once per control step."""

    def __init__(self, seed=0, pose=None, fingers="zones"):
        super().__init__(seed, pose)
        self.fingers = fingers
        self.kb = Keyboard()
        self.t = 0.0
        self.caption, self.metrics, self.focus = "", {}, None
        self.key_xy = np.array([self.key_centre(i)[:2] for i in range(len(KEYS))])      # default: ground truth
        self.gt_xy = self.key_xy.copy()
        self.cap_z = cap_top_z()
        self.st = dict(steps=0, contact_steps=0, tip_only_steps=0, wrong=0, missed=0, strokes=0, retries=0,
                       stroke_F=[], typed_t=[], log=[], touch_err=[])
        self.reset_hands()

    def reset_hands(self):
        """Hands start parked in front of the laptop (out of the head camera's view of the keyboard)."""
        for s, H in self.hands.items():
            rot = R_ROT0 if s == "R" else L_ROT0
            p = np.array([0.12, -0.16 if s == "R" else 0.16, self.cap_z + 0.10])
            H.set_stiffness(TYPE_STIFF)
            # (teleporting the articulation root flipped the hand 180 deg: the root frame is not the wrist frame)
            self.command(H, p, rot, self.posture(s, None, 0.0))
            H.rot0 = rot
        self.physics(160)
        self.sense()

    def posture(self, side, finger, s):
        """20 joint targets: `finger` blends from ready (s = 0) to press (s = 1); the other fingers are lifted."""
        q = np.zeros(20)
        q[FSL["thumb"]] = Q_THUMB_REST
        for f in FINGERS[1:]:
            q[FSL[f]] = Q_F_LIFT
        if finger == "thumb":
            q[FSL["thumb"]] = np.asarray(Q_THUMB_READY) + (np.asarray(Q_THUMB_PRESS) - np.asarray(Q_THUMB_READY)) * s
        elif finger is not None:
            q[FSL[finger]] = np.asarray(Q_F_READY) + (np.asarray(Q_F_PRESS) - np.asarray(Q_F_READY)) * s
        return q

    # ------------------------------------------------------------------ control step
    def tick(self):
        new = []
        for k in range(int(round(CDT / DT))):          # the switches are scanned at the physics rate (200 Hz)
            self.physics(1)
            new += self.kb.update(self.key_travel(), self.t + (k + 1) * DT)
        self.t += CDT
        self.sense()
        for i in new:
            self.st["log"].append((self.t, KEYS[i]["name"]))
            if DEBUG:
                lk = sorted({(sd, n.split("_")[2]) for sd, n, f in self.key_links.get(i, []) if n.count("_") >= 2})
                print(f"    t {self.t:.2f} key {KEYS[i]['name']} by {lk} phase {getattr(self, 'phase', {})}", flush=True)
        if DEBUG and sum(self.bad_F.values()) > TOUCH_N:
            print(f"    t {self.t:.2f} knuckle/palm: {[(i, l) for i, l in self.key_links.items() if any(not n.endswith(('pad', 'distal', 'tip', 'nail')) for _, n, _ in l)]} "
                  f"laptop R {self.bad_F['R']:.2f} L {self.bad_F['L']:.2f} {getattr(self, 'dbg_laptop', {})}", flush=True)
            self.dbg_laptop = {}
        self.new_keys = new
        st = self.st
        st["steps"] += 1
        tip = sum(float(v.sum()) for v in self.tip_F.values())
        bad = sum(self.bad_F.values())
        if tip + bad > TOUCH_N:
            st["contact_steps"] += 1
            st["tip_only_steps"] += bad <= TOUCH_N
        self.metrics = self.live_metrics()

    def live_metrics(self):
        st = self.st
        m = dict(chars=len(self.kb.text), wrong=st["wrong"], missed=st["missed"])
        if st["contact_steps"]:
            m["tip_only"] = 100.0 * st["tip_only_steps"] / st["contact_steps"]
        if len(st["typed_t"]) >= 2:
            m["wpm"] = (len(st["typed_t"]) - 1) / 5.0 / max(1e-6, (st["typed_t"][-1] - st["typed_t"][0]) / 60.0)
        if getattr(self, "target", None):
            m["cer"] = 100 * cer(self.kb.text, self.target[:max(1, len(self.kb.text))])
        return m

    def run(self, *programs, t_max=400.0):
        progs = list(programs)
        while progs and self.t < t_max:
            for g in list(progs):
                try:
                    next(g)
                except StopIteration:
                    progs.remove(g)
            if progs:
                self.tick()

    # ------------------------------------------------------------------ fingertip motion
    def rest_spot(self, side):
        """Where an idle hand waits: index fingertip 25 mm above the A / L key, shifted REST_OUT outwards (along the
        keyboard rows). Even with the thumbs tucked, two Wuji hands side by side need about a hand's width."""
        k = self.key_xy[KEY_BY_NAME[HOME[side][0]]]
        row = rot_z(self.lap_yaw) @ np.array([0.0, 1.0, 0.0])
        return np.r_[k + row[:2] * REST_OUT * (1.0 if side == "L" else -1.0), self.cap_z + 0.025]

    def _cmd_for_tip(self, side, finger, tip_des, s=0.0):
        """Hand grasp-point command that puts `finger`'s tip at tip_des: feedforward from the in-air calibration of
        the fingertip offset in this posture, plus the hand's slow integral correction H.corr. (Commanding 'actual
        position + error' every step made the compliant mount oscillate by +-20 mm.)"""
        H = self.hands[side]
        return np.asarray(tip_des, float) - H.rot0 @ self.r_of(side, finger, s) + np.r_[H.corr[finger], 0.0]

    def _learn(self, side, finger, target_xy, gain):
        H = self.hands[side]
        e = np.asarray(target_xy, float)[:2] - self.tip_pos(side, finger)[:2]
        H.corr[finger] = np.clip(H.corr[finger] + gain * e, -0.025, 0.025)      # per finger: each finger has its own model error
        return e

    def move_tip(self, side, finger, goal, T=None):
        H = self.hands[side]
        goal = np.asarray(goal, float)
        prev = getattr(H, "finger_now", None) or finger
        self.phase = dict(getattr(self, "phase", {}), **{side: f"move {finger}"})
        if prev != finger and H.gp_t is not None:
            # switching the striking finger: first lift the hand 25 mm with the old posture (lowering the new finger
            # while the hand is down at the keys pressed whatever was under it)
            g0 = np.asarray(H.gp_t, float).copy()
            for k in range(1, 9):
                self.command(H, g0 + np.array([0.0, 0.0, 0.025 * smooth(k / 8)]), H.rot0)
                yield
        # start: where the new finger's tip would be in its ready posture with the hand where it is commanded now
        p0 = (np.asarray(H.gp_t, float) + H.rot0 @ self.r_of(side, finger, 0.0) - np.r_[H.corr[finger], 0.0]) if H.gp_t is not None \
            else self.tip_pos(side, finger)
        if T is None:
            T = 0.12 + np.linalg.norm(goal - p0) / V_MOVE
        n = max(1, int(round(T / CDT)))
        clear = 0.0 if (np.linalg.norm(goal[:2] - p0[:2]) < 0.008 and prev == finger) else 0.012
        q_prev = self.posture(side, prev, 0.0)
        q_new = self.posture(side, finger, 0.0)
        for k in range(1, n + 1):
            a = smooth(k / n)
            want = p0 + (goal - p0) * a + np.array([0.0, 0.0, clear * np.sin(np.pi * a)])
            b = float(np.clip((a - 0.15) / 0.5, 0.0, 1.0))
            H.q = q_prev + (q_new - q_prev) * b
            if k > n // 2 and b >= 1.0:
                self._learn(side, finger, want, 0.05)
            self.command(H, self._cmd_for_tip(side, finger, want), H.rot0)
            yield
            if DEBUG and k % 5 == 0 and self.t < 1.5:
                tw = np.degrees(np.arccos(np.clip((np.trace(H._hand_R() @ H.rot0.T) - 1) / 2, -1, 1)))
                print(f"    move [{side}] t {self.t:.2f} twist {tw:.1f} lag {np.round((H.gp_t - H.grasp_point()) * 1000).astype(int)} gp_t {np.round(H.gp_t * 1000).astype(int)}", flush=True)
        H.finger_now = finger
    def keystroke(self, side, finger, ki, char_idx):
        """One fingertip keystroke on key ki (aim: self.key_xy[ki]). Returns via self.st; yields per control step."""
        H = self.hands[side]
        aim = np.r_[self.key_xy[ki], self.cap_z]
        st = self.st
        for attempt in range(2):
            hover = aim + np.array([0, 0, HOVER])
            # wait for our turn. Pre-position over the key only if the other hand is working more than SEP_Y away
            # (sideways); otherwise wait raised over the home key, out of its way
            home = self.rest_spot(side)
            spot = None
            kw = 0
            while self.next_char < char_idx:
                o_side, _, o_ki = self.plan_list[self.next_char]
                clear = o_side == side or abs(self.key_xy[o_ki][1] - aim[1]) > SEP_Y
                want, fw = (hover + [0, 0, WAIT_UP], finger) if clear else (home, "index")
                if spot is None or np.linalg.norm(want - spot) > 1e-4:
                    spot, spot_f = want, fw
                    yield from self.move_tip(side, fw, spot)
                    continue
                self.command(H, self._cmd_for_tip(side, spot_f, spot), H.rot0)
                yield

                kw += 1
                if DEBUG and kw % 10 == 0:
                    tp = self.tip_pos(side, spot_f)
                    print(f"    wait [{side} {finger}] tip-spot {np.round((tp - spot) * 1000, 1)} mm, tipF {np.round(self.tip_F[side], 2)}", flush=True)
            if spot is None or np.linalg.norm(spot - hover) > 1e-4:
                yield from self.move_tip(side, finger, hover, T=0.16 if (spot is not None and spot_f == finger and np.linalg.norm(spot[:2] - hover[:2]) < 0.002) else None)
            # settle over the key: closed loop on the measured fingertip until it is within 1.5 mm (max 0.24 s)
            for _ in range(30):
                self.command(H, self._cmd_for_tip(side, finger, hover), H.rot0)
                yield
                e = self._learn(side, finger, hover, 0.2)
                if np.linalg.norm(e) < 0.0015:
                    break
            if DEBUG:
                e = (hover - self.tip_pos(side, finger)) * 1000
                print(f"    settled [{side} {finger}] tipF {np.round(self.tip_F[side], 2)} on {[(KEYS[i]["name"], f) for (sd, f), d in self.key_by.items() if sd == side for i in d]} err {np.round(e, 1)} mm, corr {np.round(H.corr[finger] * 1000, 1)}, mount lag {np.round((H.gp_t - H.grasp_point()) * 1000, 1)} mm, contacts {self.dbg_contacts(H)}", flush=True)
            # stroke: flex the finger down; hold the hand so the fingertip stays over the key centre (xy)
            self.phase = dict(getattr(self, "phase", {}), **{side: f"stroke {KEYS[ki]['name']}"})
            s, touched, z_touch, clicked, Fmax, n_high = 0.0, False, None, False, 0.0, 0
            xy_touch, on_keys = None, {}
            gz = self._cmd_for_tip(side, finger, hover)[2]          # the hand keeps its height: the finger does the stroke
            n_before = len(self.kb.events)
            trav_max = 0.0
            z_cmd = gz
            while s < 1.0:
                # wrist stroke: s is the commanded descent as a fraction of (hover height + 12 mm); finger stroke: phase
                s = min(1.0, s + (V_PRESS * CDT / (HOVER + 0.012) if STROKE != "finger" else PRESS_RATE * CDT))
                if not touched:
                    self._learn(side, finger, aim, 0.1)

                if STROKE == "finger":
                    # finger-flex stroke (tried first): feedforward of where the fingertip will be (hand frame) at the
                    # next stroke phase, from the in-air calibration, so the hand moves forward as the finger sweeps back
                    H.q = self.posture(side, finger, s)
                    r = self.r_of(side, finger, min(1.0, s + PRESS_RATE * CDT))
                    g = np.r_[aim[:2], 0.0] - H.rot0 @ r + np.r_[H.corr[finger], 0.0]
                else:
                    # wrist stroke (default): the striking finger stays in its curled pose, the others lifted, and the
                    # hand moves straight down at V_PRESS; the fingertip path is vertical
                    z_cmd -= V_PRESS * CDT
                    g = self._cmd_for_tip(side, finger, hover)
                self.command(H, np.r_[g[:2], z_cmd if STROKE != "finger" else gz], H.rot0)
                yield
                F = float(self.tip_F[side][FI[finger]])
                Fmax = max(Fmax, F)
                trav_max = max(trav_max, float(self.travel[ki]))
                if DEBUG and F >= Fmax:
                    self._dbg_links = (self.key_links.get(ki, []), np.round(self.tip_pos(side, finger) * 1000, 1), np.round(self.key_centre(ki) * 1000, 1))
                if not touched and F > F_TOUCH:
                    touched, z_touch = True, float(self.tip_pos(side, finger)[2])
                    xy_touch = self.tip_pos(side, finger)[:2].copy()
                    st["touch_err"].append(float(np.linalg.norm(xy_touch - self.gt_xy[ki])) * 1000)   # vs the TRUE key centre
                    c = self._cp.get((side, finger))
                    cp_err = (c[0] / c[1] - self.tip_pos(side, finger)) * 1000 if c else None
                    if DEBUG:
                        print(f"    contact point - estimated tip: {np.round(cp_err, 1) if cp_err is not None else None} mm", flush=True)
                    on_keys = {KEYS[i]["name"]: round(v, 2) for i, v in self.key_by.get((side, finger), {}).items()}
                if touched:
                    # the click is felt: the fingertip has sunk with the key since first touch while pushing, or the
                    # key has bottomed out (force above F_CLICK for three control steps, 60 ms; a short spike can be the impact)
                    dz = z_touch - float(self.tip_pos(side, finger)[2])
                    n_high = n_high + 1 if F > F_CLICK else 0
                    if n_high >= 3 or (CLICK_TRAVEL > 0 and dz > CLICK_TRAVEL and F > 0.3):
                        clicked = True
                        break
            st["strokes"] += 1
            st["stroke_F"].append(Fmax)
            self.phase = dict(self.phase, **{side: f"lift {KEYS[ki]['name']}"})
            # lift: the same feedforward, so the fingertip comes straight up instead of sweeping into the next row
            while s > 0.0:
                s = max(0.0, s - LIFT_RATE * CDT)
                if STROKE == "finger":
                    H.q = self.posture(side, finger, s)
                    r = self.r_of(side, finger, max(0.0, s - LIFT_RATE * CDT))
                    g = np.r_[aim[:2], 0.0] - H.rot0 @ r + np.r_[H.corr[finger], 0.0]
                    self.command(H, np.r_[g[:2], gz + 0.004 * (1.0 - s)], H.rot0)
                else:
                    z_cmd = gz + (z_cmd - gz) * (s / max(1e-6, s + LIFT_RATE * CDT)) + 0.003 * (1.0 - s)
                    g = self._cmd_for_tip(side, finger, hover)
                    self.command(H, np.r_[g[:2], z_cmd], H.rot0)
                yield
            for _ in range(3):
                yield
            reg = [i for _, i in self.kb.events[n_before:]]
            if DEBUG and getattr(self, "_dbg_links", None):
                print(f"    at Fmax: {self._dbg_links}", flush=True)
            if DEBUG:
                e_mm = (xy_touch - aim[:2]) * 1000 if touched else [np.nan, np.nan]
                print(f"  [{side} {finger}] {KEYS[ki]['name']}: touch {touched} at {np.round(e_mm, 1)} mm from aim, on {on_keys if touched else {}}, "
                      f"Fmax {Fmax:.2f}, travel {trav_max * 1000:.2f} mm, key moved {np.round((self.key_centre(ki) - np.r_[self.key_xy[ki], self.cap_z]) * 1000, 1)}, click {clicked}, s {s:.2f}, registered {[KEYS[i]['name'] for i in reg]}, "
                      f"bad {self.bad_F[side]:.2f}, hand twist {np.degrees(np.arccos(np.clip((np.trace(H._hand_R() @ H.rot0.T) - 1) / 2, -1, 1))):.1f} deg", flush=True)
            if reg:
                if ki not in reg:
                    st["wrong"] += 1
                else:
                    st["typed_t"].append(self.t)
                break
            st["retries"] += 1
            st["log"].append((self.t, f"no click on {KEYS[ki]['name']} (touched {touched}, F {Fmax:.2f}, clicked {clicked})"))
        else:
            st["missed"] += 1
        # hand over the turn only once this hand is out of the way: if the next key is the other hand's and close by,
        # first retreat to the raised rest spot (both hands moving at once collided and pushed the other off its key)
        if char_idx + 1 < len(self.plan_list):
            o_side, _, o_ki = self.plan_list[char_idx + 1]
            if o_side != side and abs(self.key_xy[o_ki][1] - aim[1]) <= SEP_Y:
                rest = self.rest_spot(side)
                yield from self.move_tip(side, "index", rest)
        self.next_char = char_idx + 1

    def plan(self, text):
        out = []
        for c in text:
            ki = KEY_BY_CHAR.get(c)
            if ki is None:
                continue
            name = KEYS[ki]["name"]
            side, finger = ZONE[name]
            if self.fingers == "index" and finger != "thumb":
                finger = "index"
            out.append((side, finger, ki))
        return out

    def prog_hand(self, side, plan):
        # from the parked pose to the home row (index fingertip 2 cm above F / J)
        home = np.r_[self.key_xy[KEY_BY_NAME[HOME[side][0]]], self.cap_z + 0.02]
        self.caption = "Moving both hands over the keyboard"
        yield from self.move_tip(side, "index", home, T=1.2)
        for j, (s, f, ki) in enumerate(plan):
            if s != side:
                continue
            self.caption = f'typing "{KEYS[ki]["label"] or "space"}" with the {"left" if side == "L" else "right"} {f}'
            self.focus = (side, f)
            yield from self.keystroke(side, f, ki, j)
        # done: back to the home row, fingers lifted
        home = np.r_[self.key_xy[KEY_BY_NAME[HOME[side][0]]], self.cap_z + 0.02]
        yield from self.move_tip(side, "index", home, T=0.6)

    def type_text(self, text, t_max=400.0):
        self.target = text
        self.next_char = 0
        plan = self.plan_list = self.plan(text)
        self.run(self.prog_hand("L", plan), self.prog_hand("R", plan), t_max=t_max)
        return self.summary()

    def summary(self):
        st = self.st
        self.typing_t = (st["typed_t"][-1] - st["typed_t"][0]) if len(st["typed_t"]) >= 2 else 0.0
        tt = st["typed_t"]
        n_ok = len(tt)
        wpm = (n_ok - 1) / 5.0 / ((tt[-1] - tt[0]) / 60.0) if n_ok >= 2 else 0.0
        return dict(target=self.target, typed=self.kb.text, cer=cer(self.kb.text, self.target), wpm=wpm,
                    wrong=st["wrong"], missed=st["missed"], retries=st["retries"], strokes=st["strokes"],
                    tip_only=st["tip_only_steps"] / max(1, st["contact_steps"]),
                    stroke_F_mean=float(np.mean(st["stroke_F"])) if st["stroke_F"] else 0.0, t=self.t,
                    touch_err_mm=float(np.mean(st["touch_err"])) if st["touch_err"] else 0.0,
                    touch_err_p95_mm=float(np.percentile(st["touch_err"], 95)) if st["touch_err"] else 0.0,
                    aim_err_mm=float(np.mean(np.linalg.norm(self.key_xy - self.gt_xy, axis=1)) * 1000))


# ---------------------------------------------------------------- language instruction (scripted interface)
_INSTR = [r'^\s*(?:please\s+)?(?:type|write|enter)\s*(?:an?\s+(?:email|message|note)\s*)?(?:saying|that says)?\s*[:\-]?\s*["\u201c](.+?)["\u201d]\s*\.?\s*$',
          r'^\s*(?:please\s+)?(?:type|write|enter)\s*:\s*(.+?)\s*$']


def parse_instruction(instr):
    """Instruction text -> the string to type, or None. This is a hand-written pattern matcher, not a learned
    language model: it accepts 'type: "..."', 'type "..."', 'write an email saying "..."' and 'type: ...', and
    lower-cases the text (the keyboard has no shift key). Characters the keyboard does not have are dropped and
    reported."""
    import re
    for pat in _INSTR:
        m = re.match(pat, instr, flags=re.IGNORECASE)
        if m:
            text = m.group(1).lower()
            ok = "".join(c for c in text if c in KEY_BY_CHAR)
            dropped = sorted(set(text) - set(ok))
            return dict(text=ok, dropped=dropped)
    return None


# ---------------------------------------------------------------- recorder (for render_laptop.py)
class Recorder:
    """Snapshots every `every` physics steps: hand link poses and contact forces, key travel, screen text, captions
    and live metrics. Saved as episode.npz + meta.json."""

    def __init__(self, env, every=4):
        self.env, self.every, self.k = env, every, 0
        self.links = {}
        for side, H in (("L", env.L), ("R", env.R)):
            pf = H.prefab
            meshes = {pf.links[i].name: str(Path(pf.links[i].render_model_file)) for i in range(len(pf.links))
                      if pf.links[i].render_model_file}
            acts = [(key, a, base) for key, a, base, cls in H.links if base in meshes]
            self.links[side] = dict(acts=acts, meshes={b: meshes[b] for _, _, b in acts}, names=[b for _, _, b in acts])
        self.rows = []
        env.on_step = self.tick

    def tick(self):
        self.k += 1
        if self.k % self.every == 0:
            self.rows.append(self.snap())

    def snap(self):
        env = self.env
        fr = {}
        for side, L in self.links.items():
            tfs = [a.get_root_transform() for _, a, _ in L["acts"]]
            fr[side + "pos"] = np.array([tf.translation for tf in tfs], float)
            fr[side + "quat"] = np.array([tf.rotation for tf in tfs], float)
            fr[side + "force"] = np.array([env.link_force.get(k, 0.0) for k, _, _ in L["acts"]], float)
        fr["travel"] = np.asarray(env.travel, np.float32).copy()
        fr["text"] = env.kb.text if hasattr(env, "kb") else ""
        fr["caption"] = getattr(env, "caption", "")
        fr["metrics"] = dict(getattr(env, "metrics", {}))
        foc = getattr(env, "focus", None)
        fr["focus"] = env.tip_pos(*foc) if foc else np.full(3, np.nan)
        fr["t"] = getattr(env, "t", 0.0)
        return fr

    def meta(self):
        return dict(L=dict(names=self.links["L"]["names"], meshes=self.links["L"]["meshes"]),
                    R=dict(names=self.links["R"]["names"], meshes=self.links["R"]["meshes"]))

    def save(self, folder, info=None):
        import json
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        rows, env = self.rows, self.env
        arr = {k: np.array([r[k] for r in rows]) for k in ("Lpos", "Lquat", "Lforce", "Rpos", "Rquat", "Rforce", "travel", "focus", "t")}
        np.savez_compressed(folder / "episode.npz", **arr)
        meta = self.meta()
        meta.update(texts=[r["text"] for r in rows], captions=[r["caption"] for r in rows], metrics=[r["metrics"] for r in rows],
                    every=self.every, lap_xy=env.lap_xy.tolist(), lap_yaw=env.lap_yaw,
                    info={k: v for k, v in (info or {}).items() if not isinstance(v, np.ndarray)})
        (folder / "meta.json").write_text(json.dumps(meta, default=float))
        print("saved", folder, len(rows), "frames")
