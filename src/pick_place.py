"""Project 2, step 1: FR3 arm + Robotiq 2F-85 gripper picks a cube and places it.

A scripted "expert" (IK + pose control) does the task so we can:
  1. check the scene and physics work, and
  2. record demonstrations (states + actions) to train a policy / VLA later.

Scene (SuperDex, Z-up, metres):
  - table top at z = TABLE_Z, robot bolted to the table at the origin
  - a 2.5 cm red block (from SuperDex's box-and-blocks prefab)
  - pick position and place position are randomised per episode (--seed)

Usage (from this folder, with the SuperDex environment):
  python pick_place.py                       # 1 headless episode, prints result
  python pick_place.py --episodes 20         # record 20 demos to data/
  python pick_place.py --debugger            # watch it in the SuperDex Physics Debugger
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

BOT_ASSET = "bots/arm_hand_combos/fr3_v2_2f_85/fr3_v2_2f_85.superdex_bot"
ARM_POSE_CFG = "bots/arms/fr3_v2/control/fr3_v2_pose.superdex_controller"
BLOCK_PREFAB = "prefabs/box_and_blocks/block_red.mochi_prefab"
EE_LINK = "fr3_link8"

TABLE_Z = 0.75             # table-top height [m]
TABLE_X = (-0.35, 0.85)    # table extent [m]
TABLE_Y = (-0.55, 0.55)
TABLE_THICK = 0.04
BLOCK = 0.025              # block edge [m]; prefab origin is its min corner
TCP_LOCAL = [0.0, 0.0, 0.132]   # grasp point between the finger pads, in link8 frame
PAD_BELOW_TCP = 0.027           # finger pads reach this far below the TCP [m]
GRASP_Z = TABLE_Z + PAD_BELOW_TCP + 0.004   # TCP height that keeps pads 4 mm above the table

ARM_DOFS = 7
GRIPPER_SIGNS = np.array([1, 1, -1, -1, -1, 1], dtype=float)  # coupled linkage
GRIP_OPEN, GRIP_CLOSED = 0.0, 0.8                               # knuckle angle [rad]
GRIP_STIFF, GRIP_DAMP = 6.0, 0.6

DT = 1.0 / 200.0           # physics step (200 Hz)
CONTROL_EVERY = 10         # record / decide at 20 Hz
HOVER = 0.12               # height above the block before descending [m]


@dataclass
class Phase:
    name: str
    duration: float
    target: np.ndarray        # TCP position at the END of the phase (world)
    grip: float               # gripper command during the phase


def make_box_shape(half):
    """Static triangle-mesh box (SuperDex has no box primitive)."""
    hx, hy, hz = half
    v = np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                  [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], np.float32)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], np.int32)
    return sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten())


def load_bot(scene, ctx, z):
    prefab = sdr.load_bot_prefab_from_file(str(resolve_asset(BOT_ASSET)))
    for link in prefab.links:          # controllers don't compensate gravity
        link.has_gravity = False
    prefab.world_from_root = sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0, 0, z])
    return prefab, sdr.create_bot(scene, prefab, ctx)


def pose_params(prefab):
    """Per-joint PD gains: tuned FR3 gains from SuperDex + soft gripper gains."""
    arm = sdr.ControllerMochiArticulatedPoseParams.load_from_file(
        str(resolve_asset(ARM_POSE_CFG))).pose_controller_params.joint_tracking
    arm = [sdp.PoseTrackingParams(stiffness=t.stiffness, damping=t.damping) for t in arm]
    tracks = []
    for i, j in enumerate(prefab.joints):
        if i < len(arm):
            tracks.append(arm[i])
        elif j.type == sdp.ArticulatedJointType.REVOLUTE:
            tracks.append(sdp.PoseTrackingParams(stiffness=GRIP_STIFF, damping=GRIP_DAMP))
        else:
            tracks.append(sdp.PoseTrackingParams())
    return sdr.ControllerMochiArticulatedPoseParams(
        pose_controller_params=sdp.PoseControllerParams(
            joint_tracking=sdp.DynamicArrayPoseTrackingParams(tracks)))


def link_actor(scene, articulated, suffix):
    for h in articulated.get_nested_link_actors():
        a = scene.get_actor(h)
        if a.get_name().endswith("/" + suffix):
            return h, a
    raise KeyError(suffix)


class PickPlace:
    def __init__(self, rng, debugger=False):
        self.rng = rng
        self.scene = sdp.create_scene("Arm + table + cube")
        self.scene.set_gravity([0, 0, -9.81])
        self.scene.create_rigid_actor(name="floor", shape=sdp.create_plane_shape(normal=[0, 0, 1], distance=0),
                                      is_static=True)
        half = [(TABLE_X[1] - TABLE_X[0]) / 2, (TABLE_Y[1] - TABLE_Y[0]) / 2, TABLE_THICK / 2]
        centre = [(TABLE_X[0] + TABLE_X[1]) / 2, (TABLE_Y[0] + TABLE_Y[1]) / 2, TABLE_Z - TABLE_THICK / 2]
        self.scene.create_rigid_actor(name="table_top", shape=make_box_shape(half), is_static=True,
                                      world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=centre))

        self.ctx = sdr.create_context()
        self.prefab, self.bot = load_bot(self.scene, self.ctx, TABLE_Z)
        self.arm = self.bot.get_articulated_actor()
        self.ndof = self.arm.get_num_dofs()

        self.ctrl = self.bot.create_controller("MOCHI_ARTICULATED_POSE")
        self.ctrl.set_params(pose_params(self.prefab))
        self.ctrl.initialize(True)
        self.obsv = sdr.ControllerMochiArticulatedPoseObsv()
        self.target = sdr.ControllerMochiArticulatedPoseTarget()
        self.target.world_from_root = self.arm.get_root_transform()

        # IK runs on a kinematic twin in its own scene.
        self.ik_scene = sdp.create_scene("IK twin")
        _, self.ik_bot = load_bot(self.ik_scene, self.ctx, TABLE_Z)
        self.ik_arm = self.ik_bot.get_articulated_actor()
        ik_ee, _ = link_actor(self.ik_scene, self.ik_arm, EE_LINK)
        _, ee = link_actor(self.scene, self.arm, EE_LINK)
        self.ee = ee
        down = ee.get_root_transform().rotation            # keep the start orientation (gripper down)
        self.ik = sdp.experimental.create_ik_solver(self.ik_scene)
        self.ik_pos = self.ik.create_position_target(ik_ee, TCP_LOCAL, [0.3, 0, TABLE_Z + 0.2], 1.0e4)
        self.ik.create_rotation_target(ik_ee, [0, 0, 0], down.to_rotation_vector(), 1.0e2)
        self.ik_ee = ik_ee
        self.ik_out = sdp.DynamicArrayReal(self.ndof)
        self._last_q, self._last_target, self.ik_reseeds = None, None, 0
        self.pose_buf = sdp.DynamicArrayReal(self.ndof)

        # Randomised pick and place spots in front of the robot.
        self.pick = np.array([rng.uniform(0.40, 0.58), rng.uniform(-0.22, -0.06), TABLE_Z + BLOCK / 2])
        self.place = np.array([rng.uniform(0.40, 0.58), rng.uniform(0.08, 0.24), TABLE_Z + BLOCK / 2])
        res = sdp.prefab.add_to_scene(
            prefab_path=str(resolve_asset(BLOCK_PREFAB)), root_path=str(get_assets_root()), scene=self.scene,
            params=sdp.prefab.PrefabParams(name="cube",
                                           translation=(self.pick - BLOCK / 2 + [0, 0, 0.001]).tolist()))
        self.block = res.actors[0]

        self.debugger = debugger
        if debugger:
            sdp.get_debug_server().set_coordinate_space(sdp.CoordinateSpace(axes=sdp.CoordinateSpaceAxes.FLU))
            sdp.debugger.attach()

    # ---- helpers -----------------------------------------------------------
    def tcp(self):
        tf = self.ee.get_root_transform() * sdp.TransformRT(rotation=[0, 0, 0, 1], translation=TCP_LOCAL)
        return np.asarray(tf.translation, dtype=float)

    def block_pos(self):
        return np.asarray(self.block.get_center_of_mass_transform().translation, dtype=float)

    def joints(self):
        self.arm.get_articulated_pose(self.pose_buf)
        return np.asarray(self.pose_buf, dtype=float)

    def solve(self, tcp_target):
        """IK for the TCP. If the twin gets stuck (near a wrist singularity it can
        stop moving), re-seed it from the real arm's current joints and retry."""
        self.ik_pos.set_target_position(tcp_target.tolist())
        self.ik.solve_ik()
        self.ik_arm.get_articulated_pose(self.ik_out)
        q = np.asarray(self.ik_out, dtype=float)
        if not np.all(np.isfinite(q)) or self._ik_stuck(q, tcp_target):
            self.ik_reseeds += 1
            self.ik_arm.set_articulated_pose_from_joints(self.joints().tolist())
            self.ik.solve_ik()
            self.ik_arm.get_articulated_pose(self.ik_out)
            q = np.asarray(self.ik_out, dtype=float)
        self._last_q, self._last_target = q, tcp_target.copy()
        return q

    def _ik_stuck(self, q, tcp_target):
        if self._last_q is None:
            return False
        target_moved = np.linalg.norm(tcp_target - self._last_target) > 2e-4
        return target_moved and np.max(np.abs(q[:ARM_DOFS] - self._last_q[:ARM_DOFS])) < 1e-7

    def phases(self):
        up = np.array([0, 0, HOVER])
        lift = np.array([0, 0, 0.15])
        grasp_pick = np.array([self.pick[0], self.pick[1], GRASP_Z])
        grasp_place = np.array([self.place[0], self.place[1], GRASP_Z + 0.003])
        return [
            Phase("approach", 1.6, self.pick + up, GRIP_OPEN),
            Phase("descend", 1.0, grasp_pick, GRIP_OPEN),
            Phase("close", 0.8, grasp_pick, GRIP_CLOSED),
            Phase("lift", 1.0, self.pick + lift, GRIP_CLOSED),
            Phase("carry", 1.4, self.place + lift, GRIP_CLOSED),
            Phase("lower", 1.0, grasp_place, GRIP_CLOSED),
            Phase("release", 0.6, grasp_place, GRIP_OPEN),
            Phase("retreat", 1.0, self.place + up, GRIP_OPEN),
        ]

    # ---- main loop -----------------------------------------------------------
    def run(self):
        log = {k: [] for k in ("t", "phase", "joints", "tcp", "block", "block_origin", "block_quat",
                               "act_tcp", "act_grip", "act_joints")}
        start = self.tcp()
        grip = GRIP_OPEN
        step = 0
        phase_names = []
        lifted_ok = False
        for pi, ph in enumerate(self.phases()):
            phase_names.append(ph.name)
            n = int(round(ph.duration / DT))
            for k in range(n):
                s = (k + 1) / n
                s = s * s * (3 - 2 * s)                       # smoothstep
                tcp_cmd = start + (ph.target - start) * s
                grip += np.clip(ph.grip - grip, -GRIP_CLOSED * DT / 0.5, GRIP_CLOSED * DT / 0.5)
                q = self.solve(tcp_cmd)
                q[ARM_DOFS:] = GRIPPER_SIGNS * grip
                if step % CONTROL_EVERY == 0:
                    log["t"].append(step * DT)
                    log["phase"].append(pi)
                    log["joints"].append(self.joints())
                    log["tcp"].append(self.tcp())
                    log["block"].append(self.block_pos())
                    btf = self.block.get_root_transform()      # prefab origin (a corner) + rotation
                    log["block_origin"].append(np.asarray(btf.translation, dtype=float))
                    log["block_quat"].append(np.asarray(btf.rotation.tolist(), dtype=float))  # XYZW
                    log["act_tcp"].append(tcp_cmd.copy())
                    log["act_grip"].append(grip / GRIP_CLOSED)
                    log["act_joints"].append(q.copy())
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
            print(f"  [{ph.name:8s}] tcp={np.round(self.tcp(), 3)}  block={np.round(b, 3)}")
            if ph.name == "carry":
                lifted_ok = b[2] > TABLE_Z + 0.08

        # let things settle
        for _ in range(int(0.5 / DT)):
            self.ctrl.compute_output(self.obsv, self.target)
            self.scene.step(DT)
        final = self.block_pos()
        err = float(np.linalg.norm(final[:2] - self.place[:2]))
        success = bool(lifted_ok and err < 0.03 and abs(final[2] - self.place[2]) < 0.01)
        return {k: np.asarray(v) for k, v in log.items()}, dict(
            success=success, place_error=err, lifted=lifted_ok, pick=self.pick, place=self.place,
            final_block=final, phase_names=np.array(phase_names))

    def close(self):
        self.ik.clear_position_target(self.ik_ee)
        self.ik.clear_rotation_target(self.ik_ee)
        sdr.destroy_bot(self.ik_scene, self.ik_bot)
        sdp.experimental.destroy_ik_solver(self.ik)
        sdr.destroy_bot(self.scene, self.bot)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debugger", action="store_true", help="watch in the SuperDex Physics Debugger")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    sdp.initialize(num_worker_threads=0)
    wins = 0
    try:
        for ep in range(args.episodes):
            rng = np.random.default_rng(args.seed + ep)
            env = PickPlace(rng, debugger=args.debugger)
            print(f"Episode {ep}: pick={np.round(env.pick, 3)} place={np.round(env.place, 3)}")
            t0 = time.perf_counter()
            out = env.run()
            env.close()
            if out is None:
                print("Debugger closed.")
                break
            log, info = out
            wins += info["success"]
            path = args.out / f"episode_{args.seed + ep:04d}.npz"
            np.savez_compressed(path, **log, **{f"info_{k}": v for k, v in info.items()})
            print(f"  -> success={info['success']}  place_error={info['place_error'] * 100:.1f} cm  "
                  f"lifted={info['lifted']}  ik_reseeds={env.ik_reseeds}  "
                  f"({time.perf_counter() - t0:.1f}s wall)  saved {path.name}", flush=True)
    finally:
        sdp.shutdown()
    print(f"Done: {wins}/{args.episodes} successful")


if __name__ == "__main__":
    main()
