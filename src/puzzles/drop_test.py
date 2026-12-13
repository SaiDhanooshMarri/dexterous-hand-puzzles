"""No-robot physics check for the shape sorter: hold a top-lid shape above its hole with a
position / rotation error, let go, and see whether it falls through. Gives the tolerance
the robot's alignment needs."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shape_box import add_shape_box, goal_pose, qmul, qz  # noqa: E402

import superdex.physics as sdp  # noqa: E402

BOX = np.array([0.0, 0.0, 0.0])


def drop(name, dx, dy, dyaw_deg, lift=0.035, seconds=1.5):
    scene = sdp.create_scene("drop test")
    scene.set_gravity([0, 0, -9.81])
    scene.create_rigid_actor(name="floor", shape=sdp.create_plane_shape(normal=[0, 0, 1], distance=0), is_static=True)
    t, q = goal_pose(name, BOX)
    start = t + [dx, dy, lift + 0.125 - t[2] + 0.02]          # bottom of shape ~2 cm above the lid
    acts = add_shape_box(scene, BOX, {name: (start, qmul(qz(np.radians(dyaw_deg)), q))})
    a = acts[name]
    for _ in range(int(seconds / 0.005)):
        scene.step(0.005)
    bb = a.get_aabb_world()
    zc = (bb.min[2] + bb.max[2]) / 2
    sdp.destroy_scene(scene) if hasattr(sdp, "destroy_scene") else None
    return zc < 0.10, zc


if __name__ == "__main__":
    sdp.initialize(num_worker_threads=0)
    try:
        for name in (sys.argv[1:] or ["square", "triangle", "cross"]):
            row = []
            for err_mm in [0, 2, 4, 6]:
                for yaw in [0, 5, 10]:
                    ok, zc = drop(name, err_mm / 1000 * 0.7071, err_mm / 1000 * 0.7071, yaw)
                    row.append(f"{err_mm}mm/{yaw:2d}deg:{'IN ' if ok else 'no '}")
            print(name.ljust(9), " ".join(row), flush=True)
    finally:
        sdp.shutdown()
