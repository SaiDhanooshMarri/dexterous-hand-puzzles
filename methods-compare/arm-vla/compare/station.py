"""One comparison station: OpenArm v2 right arm + Wuji Hand 2 with fingertip touch, a bench, a bottle and a coaster.

The same model, the same action interface and the same success test are used by every method
(PPO, SAC, MPC, imitation, agentic planner), so the comparison is about the decision making only.

Concepts used: MjSpec model composition; capsule approximation of finger links for MJX; touch sensors as
site-volume normal-force sums. OpenArm model: enactic/openarm_mujoco (Apache-2.0); hand: wuji-description (MIT).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CMP_ROOT", HERE.parents[1]))
sys.path.insert(0, str(ROOT / "humanoid-gpu" / "home"))
from g1_wuji import FINGERS, _wuji_spec, palm_frame                         # noqa: E402

OPENARM = Path(os.environ.get("OPENARM_DIR", ROOT / "assets" / "openarm_mujoco")) / "v2" / "pedestal" / "pedestal.xml"
TABLE_Z = 0.40
BOTTLE_R, BOTTLE_H = 0.031, 0.17
BOTTLE_XY = np.array([0.40, -0.13])          # nominal start; randomised +-4 cm
COASTER_XY = np.array([0.36, -0.36])
ARM = [f"openarm_right_joint{i}" for i in range(1, 8)]


def build_spec():
    s = mujoco.MjSpec.from_file(str(OPENARM))
    for k in list(s.keys):
        s.delete(k)
    for a in list(s.actuators):              # one arm per station
        if a.name.startswith("left_") or "finger" in a.name:
            s.delete(a)
    for sen in list(s.sensors):
        s.delete(sen)
    for coll in (s.equalities, s.tendons, s.excludes, s.pairs):
        for e in list(coll):
            s.delete(e)
    for b in ("openarm_right_ee_inner_finger", "openarm_right_ee_outer_finger", "openarm_left_base_link"):
        if s.body(b) is not None:
            s.delete(s.body(b))
    for g in list(s.geoms):                  # arm links: visual only (the hand and the bottle do the touching)
        g.contype, g.conaffinity = 0, 0
    for b in s.bodies:                       # the real arm compensates its own weight
        b.gravcomp = 1.0
    fl = s.geom("floor")
    if fl is not None:
        s.delete(fl)
    # --- hand on the flange
    ee = s.body("openarm_right_ee_base_link")
    for g in list(ee.geoms):
        s.delete(g)
    f = ee.add_frame(pos=[0, 0, -0.045], quat=_mount())
    f.attach_body(_wuji_spec("right").body("r_mount"), "", "")
    for b in s.bodies:
        if b.name.startswith("r_") and b.name != "bottle":
            b.gravcomp = 1.0
    for a in s.actuators:
        if a.name[:2] == "r_":
            a.gainprm[0] *= 6.0; a.biasprm[1] *= 6.0; a.biasprm[2] *= 3.0
    for fi in FINGERS:
        s.add_sensor(name=f"r_{fi}_touch", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE,
                     objname=f"r_{fi}_touch")
    s.add_sensor(name="r_thumb_mid_touch", type=mujoco.mjtSensor.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE,
                 objname="r_thumb_mid_touch")
    s.body("r_wrist").add_site(name="palm", pos=[0.004, 0.0, -0.06], size=[0.004] * 3, group=5)
    for nm, ty in (("palm_p", mujoco.mjtSensor.mjSENS_FRAMEPOS), ("palm_x", mujoco.mjtSensor.mjSENS_FRAMEXAXIS),
                   ("palm_y", mujoco.mjtSensor.mjSENS_FRAMEYAXIS), ("palm_z", mujoco.mjtSensor.mjSENS_FRAMEZAXIS)):
        s.add_sensor(name=nm, type=ty, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="palm")      # read by the MPC rollouts
    # --- bench, coaster, bottle
    w = s.worldbody
    w.add_geom(name="bench", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.30, 0.36, 0.02], pos=[0.42, -0.20, TABLE_Z - 0.02],
               contype=0, conaffinity=0, rgba=[0.72, 0.53, 0.34, 1])
    # colliders are primitive pairs that also exist in MJX: bench = plane (bits 4: bottle, 2: hand)
    w.add_geom(name="bench_col", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1], pos=[0.42, -0.20, TABLE_Z], contype=0,
               conaffinity=6, friction=[0.8, 0.005, 1e-4], rgba=[0, 0, 0, 0], group=3)
    w.add_geom(name="coaster", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.05, 0.0015, 0], pos=[*COASTER_XY, TABLE_Z + 0.0015],
               contype=0, conaffinity=0, rgba=[0.13, 0.33, 0.42, 1])
    b = w.add_body(name="bottle", pos=[*BOTTLE_XY, TABLE_Z + BOTTLE_H / 2 + 0.001])
    b.add_freejoint(name="bottle_free")
    b.add_geom(name="bottle_col", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[BOTTLE_R, BOTTLE_H / 2, 0], mass=0.25,
               contype=4, conaffinity=0, condim=4, friction=[1.0, 0.01, 1e-3], rgba=[0.55, 0.78, 0.92, 1])
    b.add_geom(name="bottle_side", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[BOTTLE_R, BOTTLE_H / 2 - 0.012, 0], density=0, mass=0,
               contype=0, conaffinity=2, condim=4, friction=[1.0, 0.01, 1e-3], rgba=[0, 0, 0, 0], group=3)      # hand side
    b.add_geom(name="bottle_cap", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.014, 0.012, 0], pos=[0, 0, BOTTLE_H / 2 + 0.012],
               mass=0.005, contype=0, conaffinity=0, rgba=[0.1, 0.25, 0.65, 1])
    s.option.timestep = 0.004
    s.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL          # MJX-friendly
    s.option.impratio = 1
    s.option.noslip_iterations = 0
    s.option.iterations, s.option.ls_iterations = 8, 12
    return s


def _mount():
    ang = np.radians(float(os.environ.get("MOUNT_DEG", 0)))
    return [np.cos(ang / 2), 0, 0, np.sin(ang / 2)]


def make():
    m = build_spec().compile()
    return m, mujoco.MjData(m)


HOME = np.array([0.0, 0.0, 0.0, 1.5708, 0.0, 0.0, 0.0])
HOME_READY = np.array([-0.479, 0.379, 0.298, 1.849, 0.469, -0.105, 0.301])      # hand drawn back beside the bottle

if __name__ == "__main__":
    m, d = make()
    for n, q in zip(ARM, HOME):
        d.joint(n).qpos[0] = q
    mujoco.mj_forward(m, d)
    p, R = palm_frame(m, d, "right")
    print(f"nq={m.nq} nv={m.nv} nu={m.nu} ngeom={m.ngeom} colliders={int(((m.geom_contype | m.geom_conaffinity) > 0).sum())}")
    print("palm", np.round(p, 3), "thumb-side", np.round(R[:, 0], 2), "normal", np.round(R[:, 1], 2), "fingers", np.round(R[:, 2], 2))
    if len(sys.argv) > 1:
        import imageio.v2 as iio
        m.vis.global_.offwidth, m.vis.global_.offheight = 960, 640
        r = mujoco.Renderer(m, 640, 960)
        c = mujoco.MjvCamera(); c.lookat[:] = [0.25, -0.15, 0.5]; c.distance = 1.25; c.azimuth = 150; c.elevation = -18
        r.update_scene(d, c); iio.imwrite(sys.argv[1], r.render())
