"""Find a PINCH grasp for the Wuji hand: thumb opposes index + middle, ring + pinky stay open.
Sweeps the pinch closure g and reports, in the wrist frame: thumb-pad <-> finger-pad gap and the
pinch centre (where the piece will sit). Hand in free air, arm still."""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))
import superdex.physics as sdp  # noqa: E402

import openarm_pick_place as opp  # noqa: E402

# thumb (4) + index, middle, ring, pinky (4 each: flex, spread, pip, dip)
PINCH_THUMB = np.array([1.45, -0.05, 0.45, 0.45])
PINCH_FINGER = np.array([1.05, 0.0, 0.85, 0.60])
PINCH_CLOSED = np.concatenate([PINCH_THUMB, PINCH_FINGER, PINCH_FINGER, np.zeros(4), np.zeros(4)])


def link_tf(env, name):
    _, a = opp.link_actor(env.scene, env.arm, name)
    tf = a.get_root_transform()
    return np.asarray(tf.translation, float), tf


if __name__ == "__main__":
    sdp.initialize(num_worker_threads=0)
    env = opp.OpenArmPickPlace(np.random.default_rng(0), hand_closed=PINCH_CLOSED)
    try:
        target = env.grasp_point() + [0, 0, 0.05]
        q_arm = env.solve(target)
        for g in [0.0, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0]:
            for _ in range(300):
                q = env.command(q_arm, g)
                env.target.pose_dofs = sdp.DynamicArrayReal(q.tolist())
                env.ctrl.compute_output(env.obsv, env.target)
                env.scene.step(opp.DT)
            wp, wtf = link_tf(env, opp.WRIST_LINK)
            inv = wtf.inverse()
            th = np.asarray((inv * link_tf(env, "right_link_07_thumb_pad")[1]).translation, float)
            ix = np.asarray((inv * link_tf(env, "right_link_14_index_finger_pad")[1]).translation, float)
            md = np.asarray((inv * link_tf(env, "right_link_21_middle_finger_pad")[1]).translation, float)
            fing = (ix + md) / 2
            centre = (th + fing) / 2
            print(f"g={g:.1f}  gap thumb<->fingers {np.linalg.norm(th - fing) * 1000:5.1f} mm   pinch centre (wrist frame) "
                  f"{np.round(centre, 3)}   thumb {np.round(th, 3)}  fingers {np.round(fing, 3)}", flush=True)
    finally:
        env.close()
        sdp.shutdown()
