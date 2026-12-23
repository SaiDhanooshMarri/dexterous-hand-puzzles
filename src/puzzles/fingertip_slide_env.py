"""Gymnasium env: slide ONE puzzle tile one cell with the FINGERTIP, using touch.

This replaces the fist-pushing used in sliding_puzzle.py. The hand does what a person does to draw a
tile towards themselves: it points the index finger down just beyond the tile's far face, hooks the
fingertip pad against that face and draws the tile one cell towards the palm. The other fingers are
curled out of the way and must never touch the tile. The knuckles and palm must not touch it either.

The Wuji Hand 2 floats on the same compliant 3-pivot mount as grasp_carry_env.py, following a
scripted wrist path:
    descend  (tip goes down just beyond the tile's far face)
    pull     (the tip is drawn one cell + approach gap towards the palm)
    hold
    release  (back off a few mm, then lift away)
The policy acts as a RESIDUAL on that path and on the finger pose. Like the grasp env, it never sees
the tile. It feels it through the fingertip pads.

  action (10, in [-1, 1], low-pass filtered):
      tip correction along the pull (+-2 cm), across it (+-1.5 cm), height (+-1 cm), wrist yaw (+-20 deg)
      index flex / curl, middle flex / curl, thumb flex / opposition (residuals on the pointing pose)
  observation (81), touch + proprioception only:
      time, phase one-hot (4), progress of the scripted pull, 20 finger joint angles, 11 finger commands,
      contact force VECTOR on each fingertip pad and the palm in the hand frame (6 x 3),
      summed contact force on all knuckle / proximal links (3)  <- "this is the wrong part of the hand",
      contact-patch centre on the index and middle pads in the pad frame [cm] (2 x 3),
      felt mount load (3), wrist corrections (4), previous action (10)
  reward (uses the true tile state, which the policy never observes):
      + progress of the tile towards the target cell (potential-based)
      + small bonus each step the tile is touched by a fingertip and nothing else of the hand
      - knuckle / proximal-link contact with the tile (0.5 per step), palm contact (1.0 per step)
      - tile yaw, - pushing the neighbouring tiles, - excess fingertip force, - jerky actions
      tile tipped over / knocked out of its lane: -5, episode ends
      end: +10 if the tile is in the target cell (< 8 mm), yaw < 8 deg, flat, the neighbours unmoved,
           and ONLY fingertips (distal segment: pad, nail, tip) ever touched it

Tile contacts are classified exactly: the tile's own contact points say which actor touched it, and
every hand link is labelled fingertip / knuckle / palm by its name in the Wuji model.

Episode randomisation: pull direction (one of 4), tile position, tile yaw (+-4 deg), perception error
of the tile position (+-4 mm), tile density. Options: pose="index" | "index_middle", neighbours on/off.

Physics: SuperDex (the same engine and hand model as the rest of Project 2; MuJoCo is only used for
rendering in this repo).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))

from grasp_carry_env import (DT, HAND_ASSET, MOUNT_DAMP, MOUNT_STIFF, PADS, PIVOTS, SUB,  # noqa: E402
                             axis_quat, command_for, cube_tilt, finger_targets, qmul, quat_to_R, smooth)

# ---------------------------------------------------------------- task geometry
TILE = np.array([0.045, 0.045, 0.020])      # low tile: the pad meets its face, the PIP knuckle stays above it
CELL = float(os.environ.get("FS_CELL", 0.050))   # cell pitch: 5 mm between neighbouring tiles
DENSITIES = (450.0, 650.0, 900.0)
GAP = 0.012                                  # the tip comes down this far beyond the far face (pad surface to face)
PAD_R = 0.007                                # finger axis to pad surface (Wuji distal segment ~14 mm thick)
TIP_Z = float(os.environ.get("FS_TIP_Z", 0.005))     # fingertip end height above the table while pulling
HOVER = 0.07                                 # start this high above the pull start
TILT_DEG = float(os.environ.get("FS_TILT", 50.0))    # fingers pitched down: the hand looks down at the tile
FINGER_STIFF = float(os.environ.get("FS_FINGER_STIFF", 10.0))
# timeline [s]
T_DESC, T_PULL, T_HOLD, T_END = 0.7, 2.9, 3.2, 3.8
BACKOFF, LIFT = 0.006, 0.06
# limits of the residual corrections
ALONG_MAX, LAT_MAX, DZ_MAX, YAW_MAX = 0.020, 0.015, 0.010, np.radians(20)
RES_FINGER = float(os.environ.get("FS_RESIDUAL", 0.4))   # finger residual scale (command units)
# success
POS_TOL, YAW_TOL, TILT_TOL, NEIGH_TOL = 0.008, 8.0, 5.0, 0.004
TOUCH_N = 0.05
N_ACT, N_OBS = 10, 81

# finger poses, 20 joints: per finger (flex, abduction, pip, dip); thumb (cmc_flex, cmc_abd, mcp, ip)
THUMB_TUCK = [0.9, -0.30, 0.60, 0.60]
POINT = [0.20, 0.0, 0.35, 0.245]             # pointing down, slightly hooked: the pad faces the palm
POINT_MID = [0.20, 0.0, 0.40, 0.28]          # middle sits 4 mm further out: a little more curl evens the tips
FIST = [1.50, 0.0, 1.40, 0.98]
POSES = {
    "index": np.array(THUMB_TUCK + POINT + FIST * 3),
    "index_middle": np.array(THUMB_TUCK + POINT + POINT_MID + FIST * 2),
}
CONTROL_FINGERS = {"index": ("index",), "index_middle": ("index", "middle")}
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


def tile_yaw_deg(q):
    """Yaw of a square tile in degrees, folded into [-45, 45)."""
    x, y, z, w = q
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return (yaw + 45) % 90 - 45


def hand_link_class(name):
    """'tip' / 'knuckle' / 'palm' for a Wuji link name, plus which finger."""
    base = name.rsplit("/", 1)[-1]
    for pre in ("left_", "right_"):                 # arm-mounted hands carry a side prefix
        if base.startswith(pre):
            base = base[len(pre):]
    parts = base.split("_")                      # link_32_pinky_middle -> "pinky" (not "middle")
    finger = parts[2] if len(parts) > 2 and parts[2] in FINGER_NAMES else None
    if finger is None:
        return "palm", None                      # wrist (palm) and mount
    if any(k in base for k in ("distal", "nail", "pad", "tip")):
        return "tip", finger
    return "knuckle", finger                     # proximal, proximal_abd, middle segments


class FingertipSlideEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seed=0, pose="index", neighbours=None):
        import superdex.physics as sdp
        import superdex.robotics as sdr
        from superdex.physics.paths import resolve_asset

        import openarm_pick_place as opp
        from materials import MATERIALS, box_tri_mesh, contact_params
        from openarm_touch import TOUCH_LINKS
        self.sdp, self.sdr, self.opp = sdp, sdr, opp
        if not getattr(FingertipSlideEnv, "_sdp_ready", False):
            sdp.initialize(num_worker_threads=0)
            FingertipSlideEnv._sdp_ready = True
        self.rng = np.random.default_rng(seed)
        self.pose_name = pose
        self.neighbours_on = (os.environ.get("FS_NEIGHBOURS", "1") == "1") if neighbours is None else neighbours
        self.observation_space = gym.spaces.Box(-10, 10, (N_OBS,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (N_ACT,), np.float32)

        sc = self.scene = sdp.create_scene("fingertip-slide")
        sc.set_gravity([0, 0, -9.81])
        self.table = sc.create_rigid_actor(
            name="table", shape=opp.make_box_shape([0.4, 0.5, 0.02]), is_static=True,
            world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0.4, -0.1, opp.TABLE_Z - 0.02]))
        v, f = box_tri_mesh((TILE / 2).tolist())
        self.tiles = {}
        park = np.array([5.0, 5.0, 0.5])
        for k, rho in enumerate(DENSITIES):
            shape = sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten())
            self.tiles[k] = sc.create_rigid_actor(
                name=f"tile_{k}", shape=shape, density=float(rho), contact=contact_params(MATERIALS["wood"]),
                world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=(park + [k * 0.2, 0, 0]).tolist()))
        self.neigh = []
        for k in range(2):
            shape = sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten())
            self.neigh.append(sc.create_rigid_actor(
                name=f"neighbour_{k}", shape=shape, density=650.0, contact=contact_params(MATERIALS["wood"]),
                world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=(park + [0, 0.3 + k * 0.2, 0]).tolist())))
        self.tile_query_ok = True
        for a in self.tiles.values():
            try:
                a.register_query(sdp.QueryType.CONTACT_POINTS)
            except sdp.Error:
                self.tile_query_ok = False

        # floating hand on a compliant mount (same as grasp_carry_env)
        self.ctx = sdr.create_context()
        pf = sdr.load_bot_prefab_from_file(str(resolve_asset(HAND_ASSET)))
        for i in range(len(pf.links)):
            pf.links[i].has_gravity = False
        self.hand_rot0 = np.asarray(opp.hand_down_quat(TILT_DEG), float)
        pf.world_from_root = sdp.TransformRT(rotation=self.hand_rot0.tolist(), translation=[0.4, -0.1, opp.TABLE_Z + 0.3])
        self.prefab, self.bot = pf, sdr.create_bot(sc, pf, self.ctx)
        self.art = self.bot.get_articulated_actor()
        self.ndof = self.art.get_num_dofs()
        self.pose_buf = sdp.DynamicArrayReal(self.ndof)
        opp.FINGER_STIFF = FINGER_STIFF                  # stiffer than the grasp env: a pushing finger must not buckle
        self.ctrl = self.bot.create_controller("MOCHI_ARTICULATED_POSE")
        self.ctrl.set_params(opp.pose_params(pf))
        self.ctrl.initialize(True)
        self.obsv = sdr.ControllerMochiArticulatedPoseObsv()
        self.target = sdr.ControllerMochiArticulatedPoseTarget()
        self.fidx = np.arange(self.ndof - 20, self.ndof)
        self.wrist_h, self.wrist = opp.link_actor(sc, self.art, "link_01_wrist")
        self.com_local = np.asarray(self.wrist.get_rigid_center_of_mass_local(), float)
        self.cons = [sc.create_rigid_pivot_to_rigid_target_constraint(
            actor=self.wrist_h, local_position=list(lp), stiffness=MOUNT_STIFF, damping=MOUNT_DAMP,
            target_transform=sdp.TransformRT(rotation=self.hand_rot0.tolist(), translation=[0.4, -0.1, opp.TABLE_Z + 0.3]))
            for lp in PIVOTS]

        # touch: force vectors on the 5 pads + palm (as in the grasp env), contact patches on index / middle pads
        self.pads = [opp.link_actor(sc, self.art, s.replace("right_", ""))[1] for s in TOUCH_LINKS.values()]
        for a in self.pads:
            a.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
        self.patch_pads = [self.pads[PADS.index("index")], self.pads[PADS.index("middle")]]
        for a in self.patch_pads:
            a.register_query(sdp.QueryType.CONTACT_POINTS)
        # every hand link, labelled; knuckle links also get a force query (the "wrong part of the hand" sensor)
        self.link_class, self.knuckles, self.link_names = {}, [], {}
        pad_names = {s.replace("right_", "") for s in TOUCH_LINKS.values()}
        for h in self.art.get_nested_link_actors():
            a = sc.get_actor(h)
            name = a.get_name()
            self.link_class[hash(h)] = hand_link_class(name)
            self.link_names[hash(h)] = name.rsplit("/", 1)[-1]
            if self.link_class[hash(h)][0] == "knuckle" and name.rsplit("/", 1)[-1] not in pad_names:
                try:
                    a.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
                    self.knuckles.append(a)
                except sdp.Error:
                    pass
        self.link_actors = [(hash(h), sc.get_actor(h)) for h in self.art.get_nested_link_actors()]
        self.table_key = hash(self.table.get_handle())
        self.neigh_keys = {hash(a.get_handle()) for a in self.neigh}

        # fingertip end offsets along each distal segment, read from the hand model (tip links carry no collision)
        self.tip_len = {f: 0.0247 for f in FINGER_NAMES}
        try:
            bot = json.loads(Path(str(resolve_asset(HAND_ASSET))).read_text())
            for j in bot["joints"]:
                if j["name"].endswith("_tip_fixed"):
                    f = j["name"].split("_")[2]
                    self.tip_len[f] = -float(j["parentLinkFromJoint"]["translation"][2])
        except Exception:                                     # noqa: BLE001 - fall back to the measured 24.7 mm
            pass
        self.cp_local = {}                                    # pose -> control point in the wrist frame (calibrated)
        self.clearance = {}

    # ---------------------------------------------------------------- helpers
    def _joints(self):
        self.art.get_articulated_pose(self.pose_buf)
        return np.asarray(self.pose_buf, float)

    def _wrist_tf(self):
        tf = self.wrist.get_root_transform()
        return np.asarray(tf.translation, float), quat_to_R(np.asarray(tf.rotation, float))

    def tip_point(self, finger):
        """World position of the END of a fingertip (distal frame + segment length along -z)."""
        pad = self.pads[PADS.index(finger)]
        tf = pad.get_root_transform()
        return np.asarray(tf.translation, float) + quat_to_R(np.asarray(tf.rotation, float)) @ [0, 0, -self.tip_len[finger]]

    def control_point(self):
        return np.mean([self.tip_point(f) for f in CONTROL_FINGERS[self.pose_name]], axis=0)

    def _mount(self, cp_target, rot):
        """Drive the compliant mount so the fingertip control point goes to cp_target."""
        R = quat_to_R(rot)
        wrist_pos = cp_target - R @ self.cp_local[self.pose_name]
        com = wrist_pos + R @ self.com_local
        for c in self.cons:
            c.set_target_position(com.tolist())
            c.set_target_rotation(rot.tolist())
        self.mount_target = np.asarray(cp_target, float)
        return wrist_pos

    def _apply_hand(self):
        self.target.pose_dofs = self.sdp.DynamicArrayReal(finger_targets(self.cmd[:11]).tolist())
        self.target.world_from_root = self.art.get_root_transform()
        self.ctrl.compute_output(self.obsv, self.target)

    def _settle(self, n):
        for _ in range(n):
            self._apply_hand()
            self.scene.step(DT)

    def _hand_rot(self, extra_yaw=0.0):
        return qmul(axis_quat([0, 0, 1], self.hand_yaw + extra_yaw), self.hand_rot0)

    def _tile_state(self):
        m = self.tile.get_center_of_mass_transform()
        return np.asarray(m.translation, float), np.asarray(m.rotation, float)

    def _force_vecs(self):
        try:
            return np.array([np.asarray(a.get_contact_force_world(), float) for a in self.pads])
        except self.sdp.Error:
            return np.zeros((len(self.pads), 3))

    def _knuckle_force(self):
        f = np.zeros(3)
        for a in self.knuckles:
            try:
                f += np.asarray(a.get_contact_force_world(), float)
            except self.sdp.Error:
                pass
        return f

    def _patches(self):
        """Force-weighted contact-patch centre on the index / middle pad, in the pad frame [cm]."""
        out = np.zeros((2, 3))
        for i, a in enumerate(self.patch_pads):
            try:
                pts = a.get_contact_points_world()
            except self.sdp.Error:
                continue
            w, acc = 0.0, np.zeros(3)
            for p in pts:
                fm = float(np.linalg.norm(np.asarray(p.force, float)))
                acc += fm * 0.5 * (np.asarray(p.pos_a, float) + np.asarray(p.pos_b, float))
                w += fm
            if w > 1e-6:
                tf = a.get_root_transform()
                out[i] = quat_to_R(np.asarray(tf.rotation, float)).T @ (acc / w - np.asarray(tf.translation, float)) * 100
        return out

    def tile_contacts(self):
        """Contact force [N] on the tile by: tip, knuckle, palm, table, neighbour; and per-finger tip force."""
        cat = dict(tip=0.0, knuckle=0.0, palm=0.0, table=0.0, neighbour=0.0)
        per_finger = dict.fromkeys(FINGER_NAMES, 0.0)
        if not self.tile_query_ok:
            return cat, per_finger
        try:
            pts = self.tile.get_contact_points_world()
        except self.sdp.Error:
            return cat, per_finger
        for p in pts:
            ka, kb = hash(p.actor_a), hash(p.actor_b)
            other = kb if ka == self.tile_key else ka
            fm = float(np.linalg.norm(np.asarray(p.force, float)))
            if other == self.table_key:
                cat["table"] += fm
            elif other in self.neigh_keys:
                cat["neighbour"] += fm
            elif other in self.link_class:
                c, finger = self.link_class[other]
                cat[c] += fm
                if c == "tip":
                    per_finger[finger] += fm
        return cat, per_finger

    # ---------------------------------------------------------------- scripted wrist path
    def base_s(self, t):
        """Scripted pull distance [m] of the control point along the pull direction."""
        if t < T_DESC:
            return 0.0
        return self.s_end * smooth((t - T_DESC) / (T_PULL - T_DESC))

    def _path(self, t):
        """Scripted control-point target (before the policy's corrections)."""
        d = self.d
        start = np.r_[self.p_pre, self.z_tip]
        if t < T_DESC:
            return start + [0, 0, HOVER * (1 - smooth(t / (0.85 * T_DESC)))]
        p = start + np.r_[d * self.base_s(t), 0]
        if t < T_HOLD:
            return p
        u = (t - T_HOLD) / (T_END - T_HOLD)
        back = -np.r_[d, 0] * BACKOFF * smooth(u / 0.25)                 # come off the face first ...
        return p + back + [0, 0, LIFT * smooth((u - 0.25) / 0.75)]        # ... then lift away

    def _phase(self, t):
        return int(np.searchsorted([T_DESC, T_PULL, T_HOLD], t, side="right"))

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        o = options or {}
        sdp, opp = self.sdp, self.opp
        self.pose_name = o.get("pose", self.pose_name)
        park = np.array([5.0, 5.0, 0.5])
        for k, a in enumerate(self.tiles.values()):
            a.set_center_of_mass_transform(sdp.TransformRT(rotation=[0, 0, 0, 1], translation=(park + [k * 0.2, 0, 0]).tolist()))
            a.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        for k, a in enumerate(self.neigh):
            a.set_center_of_mass_transform(sdp.TransformRT(rotation=[0, 0, 0, 1], translation=(park + [0, 0.3 + k * 0.2, 0]).tolist()))
            a.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        self.tile = self.tiles[int(o.get("density_idx", self.rng.integers(len(DENSITIES))))]
        self.tile_key = hash(self.tile.get_handle())

        # pull direction d (the tile moves along d); the fingers point the other way, the palm is on the +d side
        k = int(o.get("dir", self.rng.integers(4)))
        self.d = np.round(np.array([np.cos(k * np.pi / 2 + np.pi), np.sin(k * np.pi / 2 + np.pi)]))
        self.hand_yaw = k * np.pi / 2                  # k=0: fingers point +x (away from the robot), tile comes -x
        self.perp = np.array([-self.d[1], self.d[0]])
        z_t = opp.TABLE_Z + TILE[2] / 2 + 0.0005
        self.c0 = np.r_[np.array([0.40, -0.15]) + self.rng.uniform(-0.03, 0.03, 2), z_t]
        self.goal = self.c0[:2] + self.d * CELL
        yaw0 = np.radians(self.rng.uniform(-4, 4))
        self.tile.set_center_of_mass_transform(sdp.TransformRT(rotation=axis_quat([0, 0, 1], yaw0).tolist(), translation=self.c0.tolist()))
        self.neigh_xy0 = []
        for s, a in zip((1, -1), self.neigh):
            xy = self.c0[:2] + s * self.perp * CELL if self.neighbours_on else park[:2] + [0, 0.3 + 0.2 * (s < 0)]
            zz = z_t if self.neighbours_on else park[2]
            a.set_center_of_mass_transform(sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[float(xy[0]), float(xy[1]), float(zz)]))
            self.neigh_xy0.append(np.asarray(xy, float))

        # perceived tile position (vision error) -> where the scripted path puts the fingertip
        aim = self.c0[:2] + (self.rng.uniform(-0.004, 0.004, 2) if o.get("aim_noise", True) else 0)
        self.p_pre = aim - self.d * (TILE[0] / 2 + GAP + PAD_R)
        self.z_tip = opp.TABLE_Z + TIP_Z
        self.s_end = GAP + CELL                        # close the gap, then one cell

        self.t, self.steps = 0.0, 0
        self.cmd = np.zeros(15)                        # 11 finger commands + along, lat, dz, yaw
        self.base_fingers = command_for(POSES[self.pose_name])
        self.cmd[:11] = self.base_fingers
        self.prev_a = np.zeros(N_ACT, np.float32)
        rot = self._hand_rot()
        if self.pose_name not in self.cp_local:        # calibrate the fingertip control point once per pose
            self.cp_local[self.pose_name] = np.asarray(opp.GRASP_LOCAL, float)
            self._teleport(np.r_[self.p_pre, self.z_tip + 0.25], rot)
            self._settle(120)
            wp, R = self._wrist_tf()
            self.cp_local[self.pose_name] = R.T @ (self.control_point() - wp)
            self.clearance[self.pose_name] = self._clearance()
        self._teleport(self._path(0.0), rot)
        self._settle(40)
        self.stats = dict(tip_steps=0, knuckle_steps=0, palm_steps=0, max_tip_force=0.0,
                          finger_steps=dict.fromkeys(FINGER_NAMES, 0), max_yaw=0.0)
        self.yaw0_deg = tile_yaw_deg(self._tile_state()[1])
        self.phi = self._potential()
        return self._obs(), {}

    def _teleport(self, cp_target, rot):
        wrist_pos = self._mount(cp_target, rot)
        if hasattr(self.art, "set_root_transform"):
            self.art.set_root_transform(self.sdp.TransformRT(rotation=rot.tolist(), translation=wrist_pos.tolist()))

    def _clearance(self):
        """Diagnostic: how far above the fingertip control point the lowest NON-fingertip link origin sits [cm]."""
        cp = self.control_point()
        best, who = np.inf, ""
        allowed = set(CONTROL_FINGERS[self.pose_name])
        for key, a in self.link_actors:
            c, finger = self.link_class[key]
            if c == "tip" and finger in allowed:
                continue
            z = float(np.asarray(a.get_root_transform().translation, float)[2]) - cp[2]
            if z < best:
                best, who = z, self.link_names[key]
        return best * 100, who

    def _potential(self):
        p, _ = self._tile_state()
        return -np.linalg.norm(p[:2] - self.goal) / CELL

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        goal = np.zeros(15)
        goal[:11] = self.base_fingers
        for ai, ci in zip(range(4, 10), (1, 6, 2, 7, 0, 10)):     # index flex/curl, middle flex/curl, thumb flex/abd
            goal[ci] += RES_FINGER * a[ai]
        goal[:11] = np.clip(goal[:11], -1, 1)
        goal[11:15] = a[:4]
        self.cmd = 0.7 * self.cmd + 0.3 * goal
        along, lat, dz, yaw = self.cmd[11] * ALONG_MAX, self.cmd[12] * LAT_MAX, self.cmd[13] * DZ_MAX, self.cmd[14] * YAW_MAX
        rot = self._hand_rot(yaw)
        off = np.r_[self.d * along + self.perp * lat, dz]
        bad = dict(tip=False, knuckle=False, palm=False)
        tipf = 0.0
        fingers_touching = set()
        for _ in range(SUB):
            self.t += DT
            self._mount(self._path(self.t) + off, rot)
            self._apply_hand()
            self.scene.step(DT)
            cat, per = self.tile_contacts()
            for c in bad:
                bad[c] |= cat[c] > TOUCH_N
            tipf = max(tipf, cat["tip"])
            fingers_touching |= {f for f, v in per.items() if v > TOUCH_N}
        self.steps += 1
        st = self.stats
        st["tip_steps"] += bad["tip"]
        st["knuckle_steps"] += bad["knuckle"]
        st["palm_steps"] += bad["palm"]
        st["max_tip_force"] = max(st["max_tip_force"], tipf)
        for f in fingers_touching:
            st["finger_steps"][f] += 1

        p, q = self._tile_state()
        yaw = tile_yaw_deg(q)
        st["max_yaw"] = max(st["max_yaw"], abs(yaw))
        tilt = np.degrees(cube_tilt(q))
        neigh_move = max([np.linalg.norm(np.asarray(n.get_center_of_mass_transform().translation, float)[:2] - xy0)
                          for n, xy0 in zip(self.neigh, self.neigh_xy0)]) if self.neighbours_on else 0.0
        phi = self._potential()
        r = 5.0 * (phi - self.phi) - 0.01
        self.phi = phi
        clean = bad["tip"] and not (bad["knuckle"] or bad["palm"])
        r += 0.03 * clean - 0.5 * bad["knuckle"] - 1.0 * bad["palm"]
        r -= 0.05 * abs(yaw) / 10.0 + 20.0 * neigh_move + 0.01 * max(0.0, tipf - 8.0)
        r -= 0.01 * float(np.square(a - self.prev_a).sum())
        lat_err = float((p[:2] - self.c0[:2]) @ self.perp)
        done, info = False, {}
        if tilt > 25 or abs(lat_err) > 0.025 or float((p[:2] - self.goal) @ self.d) > 0.02:
            r, done = r - 5.0, True
            info["failed"] = "tipped" if tilt > 25 else "out of lane"
        if not done and self.t >= T_END - 1e-6:
            done = True
        if done:
            err = p[:2] - self.goal
            only_tips = st["knuckle_steps"] == 0 and st["palm_steps"] == 0
            ok = (not info.get("failed") and np.linalg.norm(err) < POS_TOL and abs(yaw) < YAW_TOL and tilt < TILT_TOL
                  and only_tips and st["tip_steps"] > 0 and neigh_move < NEIGH_TOL)
            r += 10.0 if ok else 0.0
            info.update(success=bool(ok), pos_err_cm=float(np.linalg.norm(err)) * 100,
                        along_err_cm=float(err @ self.d) * 100, lat_err_cm=float(err @ self.perp) * 100,
                        yaw_deg=float(yaw), yaw_change_deg=float(yaw - self.yaw0_deg), max_yaw_deg=float(st["max_yaw"]),
                        tilt_deg=float(tilt), only_fingertips=bool(only_tips), tip_steps=int(st["tip_steps"]),
                        knuckle_steps=int(st["knuckle_steps"]), palm_steps=int(st["palm_steps"]),
                        fingers={f: v for f, v in st["finger_steps"].items() if v}, max_tip_force=float(st["max_tip_force"]),
                        neighbour_moved_mm=float(neigh_move) * 1000, dir=self.d.tolist())
        self.prev_a = a.astype(np.float32)
        return self._obs(), float(r), done, False, info

    def _obs(self):
        wp, Rh = self._wrist_tf()
        fv = self._force_vecs() @ Rh
        kn = self._knuckle_force() @ Rh
        load = (self.control_point() - self.mount_target) @ Rh
        ph = np.zeros(4)
        ph[min(3, self._phase(self.t))] = 1
        o = np.concatenate([[self.t / T_END], ph, [self.base_s(self.t) / self.s_end], self._joints()[self.fidx], self.cmd[:11],
                            np.clip(fv / 3.0, -5, 5).ravel(), np.clip(kn / 3.0, -5, 5), np.clip(self._patches(), -5, 5).ravel(),
                            load * 100, self.cmd[11:15], self.prev_a])
        return np.clip(o, -10, 10).astype(np.float32)


if __name__ == "__main__":
    env = FingertipSlideEnv(seed=0)
    o, _ = env.reset(seed=0)
    assert o.shape == (N_OBS,), o.shape
    done = False
    while not done:
        o, r, done, _, info = env.step(np.zeros(N_ACT, np.float32))
    print(info)
