"""Project 2 (v2): OpenArm v2.0 (two arms on a torso) + Wuji Hand 2 picks a cube and places it.

The right arm/hand does the task; the left arm holds still for now (two-hand tasks come next).

Hand control: the Wuji hand has 20 joints per hand. A scripted demo can't sensibly
drive 20 numbers, so we use one "grasp synergy" g in [0, 1]:
    hand_joints = OPEN + g * (CLOSED - OPEN)
That is a power grasp: palm on top of the cube, fingers curl over the far side,
the thumb presses the near side. (Later, a learned policy can output all 20 joints.)

Scene (SuperDex, Z-up, metres): table top at TABLE_Z, the robot's torso stands behind
the table at the origin, a 5 cm cube (SuperDex block scaled x2).

Usage (from this folder, with the SuperDex environment):
  python openarm_pick_place.py                 # 1 episode, prints result
  python openarm_pick_place.py --episodes 50   # record demos to data_openarm/
  python openarm_pick_place.py --debugger      # watch in the SuperDex Physics Debugger
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../superdex/project_superdex/assets")))

import numpy as np  # noqa: E402
import superdex.physics as sdp  # noqa: E402
import superdex.robotics as sdr  # noqa: E402
from superdex.physics.paths import get_assets_root, resolve_asset  # noqa: E402

BOT_ASSET = "bots/arm_hand_combos/openarm_v20_wuji2_beta1/openarm_v20_wuji2_beta1.superdex_bot"
BLOCK_PREFAB = "prefabs/box_and_blocks/block_red.mochi_prefab"
WRIST_LINK = "right_link_01_wrist"

# DOF layout (54): left arm 0-6, left hand 7-26, right arm 27-33, right hand 34-53
L_ARM, L_HAND, R_ARM, R_HAND = slice(0, 7), slice(7, 27), slice(27, 34), slice(34, 54)

TABLE_Z = 0.75
TABLE_X = (0.12, 0.90)
TABLE_Y = (-0.55, 0.55)
TABLE_THICK = 0.04
SHOULDER_ABOVE_TABLE = 0.40
BASE_Z = TABLE_Z + SHOULDER_ABOVE_TABLE - 0.697     # torso origin height (shoulders at +0.697)

BLOCK_SCALE = 2.0
BLOCK = 0.025 * BLOCK_SCALE                         # 5 cm cube; prefab origin is its min corner

# Grasp point in the wrist frame (fingers point along -Z, palm faces +Y, thumb on +X).
GRASP_LOCAL = np.array([0.010, 0.040, -0.100])
FINGER_TILT_DEG = 0.0       # 0 = fingers horizontal (pointing forward); >0 tilts them down

# Hand synergy (per hand, 20 joints: thumb cmc_flex, cmc_abd, mcp, ip, then
# index/middle/ring/pinky each mcp_flex, mcp_abd, pip, dip).
HAND_OPEN = np.zeros(20)
HAND_CLOSED = np.array([1.25, -0.19, 0.30, 0.30] + [1.0, 0.0, 1.0, 0.7] * 4)

ARM_STIFF = np.array([400, 400, 300, 300, 120, 120, 120], float)
ARM_DAMP = ARM_STIFF / 15.0
FINGER_STIFF, FINGER_DAMP = 1.5, 0.03

DT = 1.0 / 200.0
CONTROL_EVERY = 10          # 20 Hz log / decision rate
HOVER = 0.12


@dataclass
class Phase:
    name: str
    duration: float
    target: np.ndarray        # grasp-point position at the END of the phase (world)
    grip: float               # hand synergy command


def make_box_shape(half):
    hx, hy, hz = half
    v = np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                  [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], np.float32)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], np.int32)
    return sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten())


def mat_to_quat(R):
    """3x3 rotation matrix -> quaternion XYZW."""
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
        elif i == 1:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def hand_down_quat(tilt_deg):
    """Wrist orientation: palm (+Y) down, fingers (-Z) forward (+X world), thumb (+X) inward (+Y world).
    tilt_deg rotates the fingers downward about world Y."""
    X, Y, Z = np.array([0, 1.0, 0]), np.array([0, 0, -1.0]), np.array([-1.0, 0, 0])
    R = np.column_stack([X, Y, Z])
    a = np.radians(tilt_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return mat_to_quat(Ry @ R)


def load_bot(scene, ctx):
    prefab = sdr.load_bot_prefab_from_file(str(resolve_asset(BOT_ASSET)))
    for i in range(len(prefab.links)):     # the pose controller doesn't compensate gravity
        prefab.links[i].has_gravity = False
    prefab.world_from_root = sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0, 0, BASE_Z])
    return prefab, sdr.create_bot(scene, prefab, ctx)


def pose_params(prefab):
    """Per-joint PD gains (SuperDex ships none for OpenArm, so these are hand-tuned)."""
    tracks, arm_i = [], 0
    for i in range(len(prefab.joints)):
        j = prefab.joints[i]
        if j.type != sdp.ArticulatedJointType.REVOLUTE:
            tracks.append(sdp.PoseTrackingParams())
        elif "openarm" in j.name:
            k = ARM_STIFF[arm_i % 7]
            tracks.append(sdp.PoseTrackingParams(stiffness=float(k), damping=float(ARM_DAMP[arm_i % 7])))
            arm_i += 1
        else:
            tracks.append(sdp.PoseTrackingParams(stiffness=FINGER_STIFF, damping=FINGER_DAMP))
    return sdr.ControllerMochiArticulatedPoseParams(
        pose_controller_params=sdp.PoseControllerParams(
            joint_tracking=sdp.DynamicArrayPoseTrackingParams(tracks)))


def link_actor(scene, articulated, suffix):
    for h in articulated.get_nested_link_actors():
        a = scene.get_actor(h)
        if a.get_name().endswith("/" + suffix):
            return h, a
    raise KeyError(suffix)


class OpenArmPickPlace:
    def __init__(self, rng, debugger=False, tilt=FINGER_TILT_DEG, grasp_local=GRASP_LOCAL,
                 hand_closed=HAND_CLOSED):
        self.rng = rng
        self.grasp_local = np.asarray(grasp_local, float)
        self.hand_closed = np.asarray(hand_closed, float)
        self.scene = sdp.create_scene("OpenArm + Wuji hands + table + cube")
        self.scene.set_gravity([0, 0, -9.81])
        self.scene.create_rigid_actor(name="floor", shape=sdp.create_plane_shape(normal=[0, 0, 1], distance=0),
                                      is_static=True)
        half = [(TABLE_X[1] - TABLE_X[0]) / 2, (TABLE_Y[1] - TABLE_Y[0]) / 2, TABLE_THICK / 2]
        centre = [(TABLE_X[0] + TABLE_X[1]) / 2, (TABLE_Y[0] + TABLE_Y[1]) / 2, TABLE_Z - TABLE_THICK / 2]
        self.scene.create_rigid_actor(name="table_top", shape=make_box_shape(half), is_static=True,
                                      world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=centre))

        self.ctx = sdr.create_context()
        self.prefab, self.bot = load_bot(self.scene, self.ctx)
        self.arm = self.bot.get_articulated_actor()
        self.ndof = self.arm.get_num_dofs()
        self.pose_buf = sdp.DynamicArrayReal(self.ndof)
        self.q0 = self.joints()                              # start pose (left arm holds this)

        self.ctrl = self.bot.create_controller("MOCHI_ARTICULATED_POSE")
        self.ctrl.set_params(pose_params(self.prefab))
        self.ctrl.initialize(True)
        self.obsv = sdr.ControllerMochiArticulatedPoseObsv()
        self.target = sdr.ControllerMochiArticulatedPoseTarget()
        self.target.world_from_root = self.arm.get_root_transform()

        # IK on a kinematic twin: grasp point position + wrist orientation (palm down).
        self.ik_scene = sdp.create_scene("IK twin")
        _, self.ik_bot = load_bot(self.ik_scene, self.ctx)
        self.ik_arm = self.ik_bot.get_articulated_actor()
        self.ik_wrist, _ = link_actor(self.ik_scene, self.ik_arm, WRIST_LINK)
        _, self.wrist = link_actor(self.scene, self.arm, WRIST_LINK)
        rot = sdp.TransformRT(rotation=hand_down_quat(tilt).tolist(), translation=[0, 0, 0]).rotation
        self.ik = sdp.experimental.create_ik_solver(self.ik_scene)
        self.ik_pos = self.ik.create_position_target(self.ik_wrist, self.grasp_local.tolist(),
                                                     [0.35, -0.25, TABLE_Z + 0.2], 1.0e4)
        self.ik_rot = self.ik.create_rotation_target(self.ik_wrist, [0, 0, 0], rot.to_rotation_vector(), 1.0e2)
        self.ik_out = sdp.DynamicArrayReal(self.ndof)
        self._last_q, self._last_target, self.ik_reseeds = None, None, 0

        self.setup_objects(rng)

        self.debugger = debugger
        if debugger:
            sdp.get_debug_server().set_coordinate_space(sdp.CoordinateSpace(axes=sdp.CoordinateSpaceAxes.FLU))
            sdp.debugger.attach()

    # ---- task hooks (override in subclasses) ------------------------------------
    def setup_objects(self, rng):
        """Randomised pick and place spots in front of the right arm; one cube."""
        self.pick = np.array([rng.uniform(0.36, 0.46), rng.uniform(-0.30, -0.18), TABLE_Z + BLOCK / 2])
        self.place = np.array([rng.uniform(0.36, 0.46), rng.uniform(-0.10, 0.00), TABLE_Z + BLOCK / 2])
        self.block = self.spawn_block(BLOCK_PREFAB, "cube", self.pick)

    def spawn_block(self, prefab, name, centre):
        res = sdp.prefab.add_to_scene(
            prefab_path=str(resolve_asset(prefab)), root_path=str(get_assets_root()), scene=self.scene,
            params=sdp.prefab.PrefabParams(name=name, scale=BLOCK_SCALE,
                                           translation=(np.asarray(centre) - BLOCK / 2 + [0, 0, 0.001]).tolist()))
        return res.actors[0]

    def extra_log(self):
        """Extra per-frame values to record (dict of arrays)."""
        return {}

    def extra_info(self):
        """Extra per-episode values to record."""
        return {}

    # ---- helpers -----------------------------------------------------------
    def grasp_point(self):
        tf = self.wrist.get_root_transform() * sdp.TransformRT(rotation=[0, 0, 0, 1],
                                                               translation=self.grasp_local.tolist())
        return np.asarray(tf.translation, dtype=float)

    def block_pos(self):
        return np.asarray(self.block.get_center_of_mass_transform().translation, dtype=float)

    def joints(self):
        self.arm.get_articulated_pose(self.pose_buf)
        return np.asarray(self.pose_buf, dtype=float)

    def solve(self, target):
        self.ik_pos.set_target_position(target.tolist())
        self.ik.solve_ik()
        self.ik_arm.get_articulated_pose(self.ik_out)
        q = np.asarray(self.ik_out, dtype=float)
        if not np.all(np.isfinite(q)) or self._ik_stuck(q, target):
            self.ik_reseeds += 1
            self.ik_arm.set_articulated_pose_from_joints(self.joints().tolist())
            self.ik.solve_ik()
            self.ik_arm.get_articulated_pose(self.ik_out)
            q = np.asarray(self.ik_out, dtype=float)
        self._last_q, self._last_target = q, target.copy()
        return q

    def _ik_stuck(self, q, target):
        if self._last_q is None:
            return False
        moved = np.linalg.norm(target - self._last_target) > 2e-4
        return moved and np.max(np.abs(q[R_ARM] - self._last_q[R_ARM])) < 1e-7

    def command(self, q_ik, grip):
        q = self.q0.copy()                     # left arm + left hand hold the start pose
        q[R_ARM] = q_ik[R_ARM]
        q[R_HAND] = HAND_OPEN + grip * (self.hand_closed - HAND_OPEN)
        return q

    def phases(self, hold=np.zeros(3)):
        """hold = cube centre minus grasp point while carried (measured after the lift):
        the fingers pull the cube toward the palm, so the place targets are corrected."""
        up = np.array([0, 0, HOVER])
        lift = np.array([0, 0, 0.15])
        drop = self.place - hold + [0, 0, 0.004]
        return [
            Phase("approach", 2.0, self.pick + up, 0.0),
            Phase("descend", 1.2, self.pick + [0, 0, 0.002], 0.0),
            Phase("close", 1.2, self.pick + [0, 0, 0.002], 1.0),
            Phase("lift", 1.2, self.pick + lift, 1.0),
            Phase("carry", 1.6, drop - [0, 0, 0.004] + lift, 1.0),
            Phase("lower", 1.2, drop, 1.0),
            Phase("release", 0.8, drop, 0.0),
            Phase("retreat", 1.2, drop + up, 0.0),
        ]

    # ---- main loop -----------------------------------------------------------
    def run(self, verbose=True):
        log = {k: [] for k in ("t", "phase", "joints", "grasp_pt", "wrist_quat", "block", "block_origin",
                               "block_quat", "act_pos", "act_grip", "act_joints")}
        start = self.grasp_point()
        grip, step, names, lifted_ok = 0.0, 0, [], False
        plan, pi, self.hold = self.phases(), 0, np.zeros(3)
        while pi < len(plan):
            ph = plan[pi]
            names.append(ph.name)
            n = int(round(ph.duration / DT))
            for k in range(n):
                s = (k + 1) / n
                s = s * s * (3 - 2 * s)
                pos_cmd = start + (ph.target - start) * s
                grip += np.clip(ph.grip - grip, -DT / 0.6, DT / 0.6)      # 0.6 s to fully open/close
                q = self.command(self.solve(pos_cmd), grip)
                if step % CONTROL_EVERY == 0:
                    log["t"].append(step * DT)
                    log["phase"].append(pi)
                    log["joints"].append(self.joints())
                    log["grasp_pt"].append(self.grasp_point())
                    log["wrist_quat"].append(np.asarray(self.wrist.get_root_transform().rotation.tolist(), float))
                    log["block"].append(self.block_pos())
                    btf = self.block.get_root_transform()
                    log["block_origin"].append(np.asarray(btf.translation, dtype=float))
                    log["block_quat"].append(np.asarray(btf.rotation.tolist(), dtype=float))
                    log["act_pos"].append(pos_cmd.copy())
                    log["act_grip"].append(grip)
                    log["act_joints"].append(q.copy())
                    for key, val in self.extra_log().items():
                        log.setdefault(key, []).append(val)
                self.target.pose_dofs = sdp.DynamicArrayReal(q.tolist())
                self.ctrl.compute_output(self.obsv, self.target)
                self.scene.step(DT)
                if self.debugger:
                    if not sdp.debugger.is_attached():
                        return None
                    self.scene.update_debugger()
                    time.sleep(max(0.0, DT * 0.5))
                step += 1
            start = ph.target.copy()
            b = self.block_pos()
            if verbose:
                print(f"  [{ph.name:8s}] grasp_pt={np.round(self.grasp_point(), 3)} "
                      f"(cmd {np.round(ph.target, 3)})  block={np.round(b, 3)}", flush=True)
            if ph.name in ("lift", "carry"):            # where is the cube in the hand right now?
                self.hold = b - self.grasp_point()
                plan = self.phases(self.hold)
            if ph.name == "carry":
                lifted_ok = b[2] > TABLE_Z + BLOCK / 2 + 0.08
            pi += 1

        for _ in range(int(0.5 / DT)):
            self.ctrl.compute_output(self.obsv, self.target)
            self.scene.step(DT)
        final = self.block_pos()
        err = float(np.linalg.norm(final[:2] - self.place[:2]))
        success = bool(lifted_ok and err < 0.03 and abs(final[2] - self.place[2]) < 0.01)
        return {k: np.asarray(v) for k, v in log.items()}, dict(
            success=success, place_error=err, lifted=lifted_ok, pick=self.pick, place=self.place, hold=self.hold,
            final_block=final, phase_names=np.array(names), **self.extra_info())

    def close(self):
        self.ik.clear_position_target(self.ik_wrist)
        self.ik.clear_rotation_target(self.ik_wrist)
        sdr.destroy_bot(self.ik_scene, self.ik_bot)
        sdp.experimental.destroy_ik_solver(self.ik)
        sdr.destroy_bot(self.scene, self.bot)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debugger", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data_openarm")
    args = ap.parse_args()
    if not args.no_save:
        args.out.mkdir(parents=True, exist_ok=True)

    sdp.initialize(num_worker_threads=0)
    wins = 0
    try:
        for ep in range(args.episodes):
            rng = np.random.default_rng(args.seed + ep)
            env = OpenArmPickPlace(rng, debugger=args.debugger)
            print(f"Episode {args.seed + ep}: pick={np.round(env.pick, 3)} place={np.round(env.place, 3)}",
                  flush=True)
            t0 = time.perf_counter()
            out = env.run()
            env.close()
            if out is None:
                print("Debugger closed.")
                break
            log, info = out
            wins += info["success"]
            msg = ""
            if not args.no_save:
                path = args.out / f"episode_{args.seed + ep:04d}.npz"
                np.savez_compressed(path, **log, **{f"info_{k}": v for k, v in info.items()})
                msg = f"saved {path.name}"
            print(f"  -> success={info['success']}  place_error={info['place_error'] * 100:.1f} cm  "
                  f"lifted={info['lifted']}  ik_reseeds={env.ik_reseeds}  "
                  f"({time.perf_counter() - t0:.1f}s wall)  {msg}", flush=True)
    finally:
        sdp.shutdown()
    print(f"Done: {wins}/{args.episodes} successful")


if __name__ == "__main__":
    main()
