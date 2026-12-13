"""Pinch-pick test: which grasp height / squeeze lifts a shape-sorter piece cleanly and upright?
Runs all combinations in parallel processes.  python pick_test.py"""

import itertools
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", r"D:\superdex\project_superdex\assets")


def trial(args):
    shape, h, g, approach_dy = args
    import superdex.physics as sdp
    sdp.initialize(num_worker_threads=0)
    import openarm_pick_place as opp
    from openarm_shape_sorter import ShapeSorterRobot
    from shape_box import qmul, qrot, solved_poses
    from shape_insert_env import yaw_between
    try:
        env = ShapeSorterRobot(np.random.default_rng(0), [shape])
        env.wrist_yaw = 0.0
        st = dict(t=env.grasp_point(), g=0.0)

        def go(target, sec, grip=None, yaw=None):
            s0, g0, y0 = st["t"].copy(), st["g"], env.wrist_yaw
            n = int(sec / opp.DT)
            for k in range(n):
                s = (k + 1) / n
                sm = s * s * (3 - 2 * s)
                if yaw is not None:
                    env.set_wrist_yaw(y0 + (yaw - y0) * sm)
                gg = g0 + ((grip if grip is not None else g0) - g0) * s
                q = env.command(env.solve(s0 + (target - s0) * sm), gg)
                env.target.pose_dofs = sdp.DynamicArrayReal(q.tolist())
                env.ctrl.compute_output(env.obsv, env.target)
                env.scene.step(opp.DT)
                st["g"] = gg
            st["t"] = np.asarray(target, float)

        go(st["t"], 0.6)
        sp = solved_poses()
        c = env.piece_com(shape)
        top = float(env.pieces[shape].get_aabb_world().max[2])
        yaw = yaw_between(env.piece_q(shape), sp[shape][1])
        grasp = np.array([c[0], c[1] + approach_dy, top - h])
        go(grasp + [0, 0, 0.08], 1.4, grip=0.0, yaw=float(yaw))
        go(grasp, 0.8)
        go(grasp, 0.8, grip=g)
        go(grasp + [0, 0, 0.10], 0.8)
        go(st["t"], 0.6)
        lifted = env.piece_bottom(shape) - opp.TABLE_Z
        q_goal = sp[shape][1]
        pq = env.piece_q(shape)
        rel = qmul(pq, np.array([-q_goal[0], -q_goal[1], -q_goal[2], q_goal[3]]))
        tilt = np.degrees(np.arccos(np.clip(qrot(rel, [0, 0, 1])[2], -1, 1)))
        off = (env.piece_com(shape) - env.grasp_point()) * 1000
        env.close()
        return shape, h, g, approach_dy, lifted, tilt, off
    finally:
        sdp.shutdown()


if __name__ == "__main__":
    shapes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["square", "cross"]
    combos = list(itertools.product(shapes, [0.006, 0.012, 0.018], [0.9, 1.0, 1.15], [0.0]))
    with mp.get_context("spawn").Pool(min(9, len(combos))) as pool:
        for shape, h, g, dy, lifted, tilt, off in pool.imap(trial, combos):
            ok = lifted > 0.06 and tilt < 10
            print(f"{shape:8s} hold {h * 1000:4.0f} mm below top, squeeze {g:.2f}: "
                  f"{'GOOD ' if ok else ('lifted' if lifted > 0.06 else 'MISSED')}  lifted {lifted * 100:5.1f} cm  tilt {tilt:5.1f} deg  "
                  f"piece vs pinch point {np.round(off, 1)} mm", flush=True)
