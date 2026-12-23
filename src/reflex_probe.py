"""Probe: can finger strength (PD stiffness) be raised mid-grasp, and how much holds steel/glass?
Grasp at normal strength 3.0, then after the squeeze switch to a test strength, lift and hold."""

import os
import sys

os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../superdex/project_superdex/assets")))
import numpy as np
import superdex.physics as sdp

import openarm_pick_place as opp
GRIP = float(os.environ.get("GRIP", 0.95))
from materials import MATERIALS, spawn_cube
from openarm_touch import OpenArmPickPlace


def set_finger_strength(env, k):
    old = opp.FINGER_STIFF
    opp.FINGER_STIFF = float(k)
    env.ctrl.set_params(opp.pose_params(env.prefab))
    opp.FINGER_STIFF = old


def trial(mat_name, k_after, seed=0, k_start=3.0):
    opp.FINGER_STIFF = k_start
    mat = MATERIALS[mat_name]

    class Env(OpenArmPickPlace):
        def setup_objects(self, r):
            self.pick = np.array([0.40, -0.24, opp.TABLE_Z + opp.BLOCK / 2])
            self.place = self.pick.copy()
            self.block = spawn_cube(self.scene, mat, self.pick + [0, 0, 0.001])

        def block_pos(self):
            bb = self.block.get_aabb_world()
            return (np.asarray(bb.min, float) + np.asarray(bb.max, float)) / 2

    env = Env(np.random.default_rng(seed))
    grasp = env.pick + [0, 0, 0.002]
    plan = [("approach", 1.6, env.pick + [0, 0, 0.12], 0.0), ("descend", 1.0, grasp, 0.0),
            ("squeeze", 1.2, grasp, GRIP), ("settle", 0.4, grasp, GRIP),
            ("lift", 1.0, env.pick + [0, 0, 0.10], GRIP), ("hold", 1.0, env.pick + [0, 0, 0.10], GRIP)]
    start, grip = env.grasp_point(), 0.0
    for name, dur, target, g_end in plan:
        if name == "settle":
            set_finger_strength(env, k_after)
        n, g0 = int(round(dur / opp.DT)), grip
        for k in range(n):
            s = (k + 1) / n
            pos = start + (target - start) * s * s * (3 - 2 * s)
            grip = g0 + (g_end - g0) * s
            q = env.command(env.solve(pos), grip)
            env.target.pose_dofs = sdp.DynamicArrayReal(q.tolist())
            env.ctrl.compute_output(env.obsv, env.target)
            env.scene.step(opp.DT)
        start = target.copy()
    rel_z = env.block_pos()[2] - env.grasp_point()[2]
    lifted = env.block_pos()[2] > opp.TABLE_Z + 0.06
    env.close()
    return lifted, rel_z


if __name__ == "__main__":
    sdp.initialize(num_worker_threads=0)
    try:
        mats = sys.argv[1].split(",") if len(sys.argv) > 1 else ["steel", "glass"]
        ks = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [3, 6, 10, 20]
        for m in mats:
            for k in ks:
                ok, dz = trial(m, k)
                print(f"{m:7s} strength {k:5.1f}: {'HELD' if ok else 'dropped'}  (cube vs hand z {dz * 100:+.1f} cm)", flush=True)
    finally:
        sdp.shutdown()
