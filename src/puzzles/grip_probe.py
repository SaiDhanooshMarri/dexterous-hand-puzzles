"""Which grip holds which cube size? One cube on the table: grasp, lift, carry 25 cm sideways,
then report whether it is still held, how tilted it is and where it sits relative to the hand.

  python grip_probe.py --size 0.057 --grips 1.0 1.1 1.2 1.3
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))
import superdex.physics as sdp  # noqa: E402

import openarm_pick_place as opp  # noqa: E402
from materials import MATERIALS, spawn_cube  # noqa: E402
from tower_of_hanoi import CLEAR, PRESHAPE, tilt  # noqa: E402

SPOT = np.array([0.33, -0.31])
DEST = np.array([0.34, -0.08])


class OneCube(opp.OpenArmPickPlace):
    def setup_objects(self, r):
        self.pick, self.place = np.zeros(3), np.zeros(3)
        self.block = None

    def centre(self):
        bb = self.block.get_aabb_world()
        return (np.asarray(bb.min, float) + np.asarray(bb.max, float)) / 2


def trial(size, grip, up, seed=0):
    opp.FINGER_STIFF = float(os.environ.get("STIFF", 3.0))
    env = OneCube(np.random.default_rng(seed))
    st = dict(target=env.grasp_point(), grip=0.0)

    def go(target, seconds, grip_to=None):
        start, g0 = st["target"].copy(), st["grip"]
        n = max(1, int(round(seconds / opp.DT)))
        for k in range(n):
            s = (k + 1) / n
            sm = s * s * (3 - 2 * s)
            g = g0 + ((grip_to if grip_to is not None else g0) - g0) * s
            q = env.command(env.solve(start + (target - start) * sm), g)
            env.target.pose_dofs = sdp.DynamicArrayReal(q.tolist())
            env.ctrl.compute_output(env.obsv, env.target)
            env.scene.step(opp.DT)
            st["grip"] = g
        st["target"] = np.asarray(target, float).copy()

    go(np.array([0.30, -0.05, CLEAR]), 1.2)
    c0 = np.array([SPOT[0], SPOT[1], opp.TABLE_Z + size / 2 + 0.0005])
    env.block = spawn_cube(env.scene, MATERIALS["wood"], c0, size=size, name="b")
    go(st["target"], 0.4)
    c = env.centre()
    g_at = c + [0, 0, up]
    go(np.array([g_at[0], g_at[1], CLEAR]), 1.2)
    go(np.array([g_at[0], g_at[1], c[2] + 0.10]), 0.8, grip_to=PRESHAPE)
    go(g_at, 1.2)
    go(g_at, 1.0, grip_to=grip)
    tilt_grasp = tilt(np.asarray(env.block.get_center_of_mass_transform().rotation, float))
    go(np.array([g_at[0], g_at[1], CLEAR]), 1.0)
    lifted = env.centre()[2] > c[2] + 0.06
    go(np.array([DEST[0], DEST[1], CLEAR]), 2.4)
    go(st["target"], 0.5)
    b = env.centre()
    held = b[2] > c[2] + 0.06
    hold = b - env.grasp_point()
    t = tilt(np.asarray(env.block.get_center_of_mass_transform().rotation, float))
    env.close()
    return dict(lifted=lifted, held=held, tilt_grasp=tilt_grasp, tilt=t, hold=hold)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=float, required=True)
    ap.add_argument("--grips", type=float, nargs="+", default=[0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
    ap.add_argument("--up", type=float, nargs="+", default=[0.010, 0.018])
    a = ap.parse_args()
    sdp.initialize(num_worker_threads=0)
    try:
        for up in a.up:
            for g in a.grips:
                r = trial(a.size, g, up)
                print(f"size {a.size * 100:.1f} cm  up {up * 1000:2.0f} mm  grip {g:.2f}:  "
                      f"{'HELD   ' if r['held'] else ('dropped' if r['lifted'] else 'missed ')}  "
                      f"tilt at grasp {r['tilt_grasp']:4.0f}  after carry {r['tilt']:4.0f} deg  "
                      f"offset from hand (cm) {np.round(r['hold'] * 100, 1)}", flush=True)
    finally:
        sdp.shutdown()
