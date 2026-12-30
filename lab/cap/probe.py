"""Probe: a bottle with a cap on a revolute joint with friction, as one articulated actor with a free root."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import superdex.physics as sdp  # noqa: E402


def cyl(r, h, n=32, rows=5):
    z, a = np.linspace(-h / 2, h / 2, rows), np.arange(n) * 2 * np.pi / n
    V = [[r * np.cos(t), r * np.sin(t), y] for y in z for t in a] + [[0, 0, z[0]], [0, 0, z[-1]]]
    F = []
    for i in range(rows - 1):
        for j in range(n):
            p, q = i * n + j, i * n + (j + 1) % n
            F += [[p, q, q + n], [p, q + n, p + n]]
    lo, hi, top = len(V) - 2, len(V) - 1, (rows - 1) * n
    for j in range(n):
        F += [[lo, (j + 1) % n, j], [hi, top + j, top + (j + 1) % n]]
    return np.array(V, np.float32), np.array(F, np.int32)


def shape(m):
    return sdp.create_tri_mesh_shape(coordinates=m[0].ravel(), connectivity=m[1].ravel())


if __name__ == "__main__":
    sdp.initialize(num_worker_threads=0)
    sc = sdp.create_scene("probe"); sc.set_gravity([0, 0, -9.81])
    c = sdp.ContactParams(); c.coulomb_friction_coefficient = .6
    sc.create_rigid_actor(name="floor", shape=shape(cyl(.3, .04)), is_static=True, contact=c,
                          world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0, 0, -.02]))
    H, R, hc, rc = .16, .033, .022, .016
    body = sdp.ArticulatedLinkParams(); body.name = "body"; body.shape = shape(cyl(R, H)); body.density = 400.0; body.contact = c; body.parent_link = -1
    cap = sdp.ArticulatedLinkParams(); cap.name = "cap"; cap.shape = shape(cyl(rc, hc)); cap.density = 500.0; cap.contact = c; cap.parent_link = 0
    cap.parent_joint_from_link = sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0, 0, 0])
    j0 = sdp.ArticulatedJointParams(); j0.type = sdp.ArticulatedJointType.FREE
    j1 = sdp.ArticulatedJointParams(); j1.type = sdp.ArticulatedJointType.REVOLUTE; j1.axis = [0, 0, 1]
    j1.parent_link_from_joint = sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0, 0, H / 2 + hc / 2])
    fr = sdp.ArticulatedJointFrictionParams(); fr.coulomb = .05; fr.stiction_extra = .05; fr.viscous = .004; j1.friction = fr; j1.inertia = 2e-5
    print("friction field", type(j1.friction), j1.friction)
    a = sc.create_articulated_actor(name="bottle", world_from_root=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0, 0, H / 2 + .001]),
                                    joints=[j0, j1], links=[body, cap])
    buf = sdp.DynamicArrayReal(a.get_num_dofs() if hasattr(a, "get_num_dofs") else 8)

    for i in range(200):
        sc.step(.005)
    a.get_articulated_pose(buf); print("pose after 1 s", np.round(np.array(buf), 4))
    print("root", a.get_root_transform().translation)


    for tau in (.05, .08, .2):
        a.set_articulated_pose_from_joints([0, 0, 0, 0, 0, 0, 0]); a.set_articulated_joint_velocities([0.0] * 7)
        for i in range(200):
            a.set_external_forces_on_dofs([6], [tau]); sc.step(.005)
        a.get_articulated_pose(buf); print("torque", tau, "cap angle deg", round(np.degrees(np.array(buf)[6]), 1), "bottle yaw", round(np.degrees(np.array(buf)[5]), 2))
