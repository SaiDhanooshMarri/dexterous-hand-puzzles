"""Gymnasium env: learn a FINGERTIP grasp by touch that keeps a cube firm and upright through a
shaky carry.

The Wuji Hand 2 floats on a compliant mount (3 spring pivots on the wrist link) that follows a
scripted arm motion:  approach -> descend -> grasp window -> lift -> fast, shaky carry -> hold.
The policy controls the fingers and small wrist corrections. It does NOT see the cube: it only
feels it.

  action (14, in [-1, 1], low-pass filtered):
      per finger (thumb, index, middle, ring, pinky): base flexion, curl (middle + tip joints together)
      thumb opposition (abduction)
      wrist roll / pitch correction (+-15 deg), wrist height correction (+-1.5 cm)
  observation (75), touch + proprioception only:
      time, phase one-hot (5), the 20 finger joint angles, the 11 finger commands,
      contact force VECTOR on each fingertip pad and the palm, in the hand's frame (6 x 3),
      how far the wrist mount is pulled from its target (felt load, 3), wrist commands (3),
      previous action (14)
  reward (uses the true cube state, which the policy never observes):
      grasp window: + thumb pad touching, + up to 3 finger pads touching, - palm touching
      after the lift, per step:
        + 1 if the cube is held between the thumb and at least one other fingertip, no palm contact
          (+0.2 if held some other way), - tilt, - in-hand slip, - palm contact, - excess squeeze
      dropped: -10, episode ends
      end: +10 if held by the fingertips, upright (<10 deg), slipped < 1.5 cm, palm not touching

Cube size (4.6-5.8 cm), yaw, density and the grasp aim (perception error) change every episode.
The hand model is the one on the OpenArm, so a trained policy transfers by replaying its finger
and wrist commands on the full robot.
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

HAND_ASSET = "bots/hands/wuji_hand2_beta1/right/wuji_hand2_beta1_right.superdex_bot"
DT, SUB = 0.005, 10                          # physics 200 Hz, control 20 Hz
SIZES = (0.046, 0.050, 0.054, 0.058)
DENSITIES = (450.0, 650.0, 900.0)            # light wood .. dense plastic
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PADS = ("thumb", "index", "middle", "ring", "pinky", "palm")
PIVOTS = ((0.03, 0.0, 0.0), (0.0, 0.03, 0.0), (0.0, 0.0, 0.03))
MOUNT_STIFF, MOUNT_DAMP = 3000.0, 60.0
# phase boundaries [s]: descend, grasp window, lift, carry, hold
T_DESC, T_GRASP, T_LIFT, T_CARRY, T_END = 0.6, 1.4, 2.2, 3.6, 4.2
LIFT, CARRY = 0.15, 0.25
SHAKE_AMP, SHAKE_HZ = 0.012, 2.0
PARK = np.array([5.0, 5.0, 0.5])
# joint ranges the actions map to [rad]: per finger (flex, abduction, pip, dip); thumb (cmc_flex, cmc_abd, mcp, ip)
FLEX_MAX = np.array([1.6, 1.6, 1.6, 1.6, 1.6])
CURL_MAX = np.array([0.9, 1.4, 1.4, 1.4, 1.4])
DIP_RATIO = 0.7
THUMB_ABD = (-0.45, 0.35)
TOUCH_N = 0.05                               # a pad "touches" above this force [N]
RESIDUAL = float(os.environ.get("GC_RESIDUAL", 0.5))   # >0: actions are corrections (x this scale) to the hand-tuned grasp
N_ACT, N_OBS = 14, 75


def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def axis_quat(axis, ang):
    axis = np.asarray(axis, float)
    return np.concatenate([axis * np.sin(ang / 2), [np.cos(ang / 2)]])


def cube_tilt(q):
    """Tilt of a cube [rad]: angle between world up and its most-vertical face normal."""
    R = quat_to_R(q)
    return float(np.arccos(np.clip(np.abs(R[2]).max(), -1, 1)))


def smooth(s):
    s = np.clip(s, 0, 1)
    return s * s * s * (10 - 15 * s + 6 * s * s)


def finger_targets(cmd):
    """Map the 11 finger commands in [-1, 1] to the 20 joint targets."""
    u = (np.asarray(cmd[:11], float) + 1.0) / 2.0             # 0 .. 1
    flex, curl, abd = u[0:5] * FLEX_MAX, u[5:10] * CURL_MAX, u[10]
    q = np.zeros(20)
    for f in range(5):
        q[4 * f + 0] = flex[f]
        q[4 * f + 2] = curl[f]
        q[4 * f + 3] = curl[f] * (DIP_RATIO if f else 1.0)
    q[1] = THUMB_ABD[0] + abd * (THUMB_ABD[1] - THUMB_ABD[0])
    return q


def command_for(q20):
    """Inverse of finger_targets for a desired hand pose (used by the scripted baselines)."""
    c = np.zeros(11)
    for f in range(5):
        c[f] = 2 * np.clip(q20[4 * f] / FLEX_MAX[f], 0, 1) - 1
        c[5 + f] = 2 * np.clip(q20[4 * f + 2] / CURL_MAX[f], 0, 1) - 1
    c[10] = 2 * np.clip((q20[1] - THUMB_ABD[0]) / (THUMB_ABD[1] - THUMB_ABD[0]), 0, 1) - 1
    return c


class GraspCarryEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seed=0):
        import superdex.physics as sdp
        import superdex.robotics as sdr
        from superdex.physics.paths import resolve_asset

        import openarm_pick_place as opp
        from materials import MATERIALS, box_tri_mesh, contact_params
        from openarm_touch import TOUCH_LINKS
        self.sdp, self.sdr, self.opp = sdp, sdr, opp
        if not getattr(GraspCarryEnv, "_sdp_ready", False):
            sdp.initialize(num_worker_threads=0)
            GraspCarryEnv._sdp_ready = True
        self.rng = np.random.default_rng(seed)
        self.observation_space = gym.spaces.Box(-10, 10, (N_OBS,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (N_ACT,), np.float32)

        sc = self.scene = sdp.create_scene("grasp-carry")
        sc.set_gravity([0, 0, -9.81])
        sc.create_rigid_actor(name="table", shape=opp.make_box_shape([0.4, 0.5, 0.02]), is_static=True,
                              world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0.4, -0.1, opp.TABLE_Z - 0.02]))
        self.cubes = {}
        for s in SIZES:
            v, f = box_tri_mesh([s / 2] * 3)
            for k, rho in enumerate(DENSITIES):
                shape = sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten())
                self.cubes[(s, k)] = sc.create_rigid_actor(
                    name=f"cube_{s}_{k}", shape=shape, density=float(rho), contact=contact_params(MATERIALS["wood"]),
                    world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=(PARK + [len(self.cubes) * 0.2, 0, 0]).tolist()))

        # floating hand on a compliant mount
        self.ctx = sdr.create_context()
        pf = sdr.load_bot_prefab_from_file(str(resolve_asset(HAND_ASSET)))
        for i in range(len(pf.links)):
            pf.links[i].has_gravity = False
        self.hand_rot = np.asarray(opp.hand_down_quat(opp.FINGER_TILT_DEG), float)
        pf.world_from_root = sdp.TransformRT(rotation=self.hand_rot.tolist(), translation=[0.33, -0.2, opp.TABLE_Z + 0.25])
        self.prefab, self.bot = pf, sdr.create_bot(sc, pf, self.ctx)
        self.art = self.bot.get_articulated_actor()
        self.ndof = self.art.get_num_dofs()
        self.pose_buf = sdp.DynamicArrayReal(self.ndof)
        opp.FINGER_STIFF = float(os.environ.get("GC_FINGER_STIFF", 3.0))
        self.ctrl = self.bot.create_controller("MOCHI_ARTICULATED_POSE")
        self.ctrl.set_params(opp.pose_params(pf))
        self.ctrl.initialize(True)
        self.obsv = sdr.ControllerMochiArticulatedPoseObsv()
        self.target = sdr.ControllerMochiArticulatedPoseTarget()
        self.fidx = np.arange(self.ndof - 20, self.ndof)          # the 20 finger joints follow the 6 floating-base dofs
        self.wrist_h, self.wrist = opp.link_actor(sc, self.art, "link_01_wrist")
        self.grasp_local = np.asarray(opp.GRASP_LOCAL, float)
        self.com_local = np.asarray(self.wrist.get_rigid_center_of_mass_local(), float)
        self.cons = [sc.create_rigid_pivot_to_rigid_target_constraint(
            actor=self.wrist_h, local_position=list(lp), stiffness=MOUNT_STIFF, damping=MOUNT_DAMP,
            target_transform=sdp.TransformRT(rotation=self.hand_rot.tolist(), translation=[0.33, -0.2, opp.TABLE_Z + 0.25]))
            for lp in PIVOTS]
        self.pads = [opp.link_actor(sc, self.art, suffix.replace("right_", ""))[1] for suffix in TOUCH_LINKS.values()]
        for a in self.pads:
            a.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
        self.mount_target = np.zeros(3)
        self._open_cmd, self._power_cmd = command_for(np.zeros(20)), command_for(POWER)

    # ---------------------------------------------------------------- helpers
    def _joints(self):
        self.art.get_articulated_pose(self.pose_buf)
        return np.asarray(self.pose_buf, float)

    def _mount(self, grasp_target, rot):
        R = quat_to_R(rot)
        wrist_pos = grasp_target - R @ self.grasp_local
        com = wrist_pos + R @ self.com_local
        for c in self.cons:
            c.set_target_position(com.tolist())
            c.set_target_rotation(rot.tolist())
        self.mount_target = grasp_target
        return wrist_pos

    def grasp_point(self):
        tf = self.wrist.get_root_transform()
        return np.asarray(tf.translation, float) + quat_to_R(np.asarray(tf.rotation, float)) @ self.grasp_local

    def _hand_R(self):
        return quat_to_R(np.asarray(self.wrist.get_root_transform().rotation, float))

    def _cube_state(self):
        m = self.cube.get_center_of_mass_transform()
        return np.asarray(m.translation, float), np.asarray(m.rotation, float)

    def _force_vecs(self):
        try:
            return np.array([np.asarray(a.get_contact_force_world(), float) for a in self.pads])
        except self.sdp.Error:
            return np.zeros((len(self.pads), 3))

    def _path(self, t):
        z_g = self.c0[2] + self.aim_up
        above = np.array([self.aim[0], self.aim[1], z_g + 0.12])
        at = np.array([self.aim[0], self.aim[1], z_g])
        if t < T_DESC:
            return above + (at - above) * smooth(t / T_DESC)
        if t < T_GRASP:
            return at
        up = at + [0, 0, LIFT]
        if t < T_LIFT:
            return at + (up - at) * smooth((t - T_GRASP) / (T_LIFT - T_GRASP))
        far = up + np.r_[self.carry_dir * CARRY, 0]
        if t < T_CARRY:
            s = (t - T_LIFT) / (T_CARRY - T_LIFT)
            shake = SHAKE_AMP * np.sin(2 * np.pi * SHAKE_HZ * (t - T_LIFT)) * np.array([-self.carry_dir[1], self.carry_dir[0], 0.6])
            return up + (far - up) * smooth(s) + shake * np.sin(np.pi * s)
        return far

    def _phase(self, t):
        return int(np.searchsorted([T_DESC, T_GRASP, T_LIFT, T_CARRY], t, side="right"))

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        o = options or {}
        sdp = self.sdp
        for k, a in enumerate(self.cubes.values()):
            a.set_center_of_mass_transform(sdp.TransformRT(rotation=[0, 0, 0, 1], translation=(PARK + [k * 0.2, 0, 0]).tolist()))
            a.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        self.size = o.get("size", SIZES[self.rng.integers(len(SIZES))])
        self.cube = self.cubes[(self.size, int(o.get("density_idx", self.rng.integers(len(DENSITIES)))))]
        yaw = self.rng.uniform(-0.35, 0.35)
        xy = np.array([0.33, -0.25]) + self.rng.uniform(-0.03, 0.03, 2)
        self.c0 = np.array([xy[0], xy[1], self.opp.TABLE_Z + self.size / 2 + 0.0005])
        self.cube.set_center_of_mass_transform(sdp.TransformRT(rotation=axis_quat([0, 0, 1], yaw).tolist(), translation=self.c0.tolist()))
        self.aim_up = 0.018
        self.aim = self.c0[:2] + (self.rng.uniform(-0.008, 0.008, 2) if o.get("aim_noise", True) else 0)
        ang = self.rng.uniform(0, 2 * np.pi) if "carry_angle" not in o else o["carry_angle"]
        self.carry_dir = np.array([np.cos(ang), np.sin(ang)])
        self.t, self.steps = 0.0, 0
        self.cmd = np.zeros(N_ACT)
        self.cmd[:11] = command_for(np.zeros(20))              # open hand
        self.prev_a = self.cmd.astype(np.float32)
        wrist_pos = self._mount(self._path(0.0), self.hand_rot)
        if hasattr(self.art, "set_root_transform"):
            self.art.set_root_transform(sdp.TransformRT(rotation=self.hand_rot.tolist(), translation=wrist_pos.tolist()))
        self._apply_hand()
        for _ in range(30):
            self.ctrl.compute_output(self.obsv, self.target)
            self.scene.step(DT)
        self.grasp_offset = None
        return self._obs(), {}

    def _apply_hand(self):
        self.target.pose_dofs = self.sdp.DynamicArrayReal(finger_targets(self.cmd).tolist())
        self.target.world_from_root = self.art.get_root_transform()
        self.ctrl.compute_output(self.obsv, self.target)

    def contacts(self):
        F = np.linalg.norm(self._force_vecs(), axis=1)
        return F, F > TOUCH_N

    def base_command(self):
        """Residual mode: the hand-tuned grasp the policy's corrections are added to (open while descending)."""
        b = np.zeros(N_ACT)
        b[:11] = self._open_cmd if self.t < T_DESC else self._power_cmd
        return b

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        goal = np.clip(self.base_command() + RESIDUAL * a, -1, 1) if RESIDUAL > 0 else a
        self.cmd = 0.7 * self.cmd + 0.3 * goal
        roll, pitch, dz = self.cmd[11] * np.radians(15), self.cmd[12] * np.radians(15), self.cmd[13] * 0.015
        rot = qmul(qmul(axis_quat([1, 0, 0], roll), axis_quat([0, 1, 0], pitch)), self.hand_rot)
        for _ in range(SUB):
            self.t += DT
            self._mount(self._path(self.t) + [0, 0, dz], rot)
            self._apply_hand()
            self.scene.step(DT)
        self.steps += 1
        ph = self._phase(self.t)
        cp, cq = self._cube_state()
        rel = cp - self.grasp_point()
        tilt = cube_tilt(cq)
        F, touch = self.contacts()
        thumb, fingers, palm = bool(touch[0]), int(touch[1:5].sum()), bool(F[5] > 0.3)
        tip_grasp = thumb and fingers >= 1 and not palm
        r, done, info = -0.01, False, {}
        if self.grasp_offset is None and self.t >= T_LIFT:
            self.grasp_offset = rel.copy()
        held = cp[2] > self.c0[2] + 0.03
        if ph == 1:                                              # grasp window: shape the fingertip contact
            r += 0.08 * thumb + 0.04 * min(3, fingers) - 0.1 * palm
        if ph >= 2 and self.t > T_GRASP + 0.5:
            if not held:
                r, done = -10.0, True
                info["dropped"] = True
            else:
                drift = np.linalg.norm(rel - self.grasp_offset) if self.grasp_offset is not None else 0.0
                r += (1.0 if tip_grasp else 0.2) - np.degrees(tilt) / 30 - 20 * drift - 0.5 * palm \
                    - 0.02 * max(0.0, F[:5].sum() - 15)
        r -= 0.01 * float(np.square(a - self.prev_a).sum())
        if not done and self.t >= T_END - 1e-6:
            done = True
            drift = np.linalg.norm(rel - self.grasp_offset) if self.grasp_offset is not None else 1.0
            ok = held and tip_grasp and np.degrees(tilt) < 10 and drift < 0.015
            r += 10.0 if ok else 0.0
            info.update(success=ok, held=held, tip_grasp=tip_grasp, tilt_deg=np.degrees(tilt), drift_cm=drift * 100,
                        fingers=fingers + thumb)
        if done and "success" not in info:
            info.update(success=False, held=False, tip_grasp=False, tilt_deg=np.degrees(tilt), drift_cm=np.nan, fingers=0)
        self.prev_a = a.astype(np.float32)
        return self._obs(), float(r), done, False, info

    def _obs(self):
        Rh = self._hand_R()
        fv = self._force_vecs() @ Rh                             # contact forces in the hand's own frame
        load = (self.grasp_point() - self.mount_target) @ Rh       # felt load: how far the mount is pulled
        ph = np.zeros(5)
        ph[min(4, self._phase(self.t))] = 1
        o = np.concatenate([[self.t / T_END], ph, self._joints()[self.fidx], self.cmd[:11],
                            np.clip(fv / 3.0, -5, 5).ravel(), load * 100, self.cmd[11:], self.prev_a])
        return np.clip(o, -10, 10).astype(np.float32)


POWER = np.array([1.25, -0.19, 0.30, 0.30] + [1.0, 0.0, 1.0, 0.7] * 4)            # the hand-tuned power grasp
PINCH = np.array([1.45, -0.05, 0.45, 0.45] + [1.05, 0.0, 0.85, 0.60] * 2 + [0.0] * 8)  # hand-tuned 3-finger pinch


def scripted(pose):
    """Baseline: open while descending, then close to a fixed hand-tuned pose; no wrist corrections."""
    c = command_for(pose)
    o = command_for(np.zeros(20))

    def act(env, obs):
        a = np.zeros(N_ACT, np.float32)
        a[:11] = o if env.t < T_DESC else c
        if RESIDUAL > 0:                                       # express it as a correction to the base grasp
            a = np.clip((a - env.base_command()) / RESIDUAL, -1, 1).astype(np.float32)
        return a
    return act


if __name__ == "__main__":
    import time
    env = GraspCarryEnv(seed=0)
    t0 = time.time()
    for name, pose in (("power grasp", POWER), ("3-finger pinch", PINCH)):
        pol = scripted(pose)
        for ep in range(3):
            o, _ = env.reset(seed=ep)
            done, R = False, 0.0
            while not done:
                o, r, done, _, info = env.step(pol(env, o))
                R += r
            print(f"{name:15s} ep {ep}: size {env.size * 100:.1f} cm  return {R:6.1f}  {'OK' if info['success'] else 'fail'}  "
                  f"held {info['held']}  fingertips-only {info['tip_grasp']}  touching {info['fingers']}  "
                  f"tilt {info['tilt_deg']:.0f} deg  slip {info['drift_cm']:.1f} cm", flush=True)
    print(f"{time.time() - t0:.1f} s, obs dim {o.shape[0]}")
