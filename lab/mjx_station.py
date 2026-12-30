# Concepts used: position servos and capsule fingers for batched GPU simulation, as in our compare/ benchmark.
"""The same station for MuJoCo / MJX (many copies on a GPU). It reads the same config/station.json: bench height and
size, robot base, servo gains, rest pose. Arm and hand kinematics agree with the SuperDex robot to 0.001 mm once a fixed
1.5 mm offset of the hand frame is taken out (mjx_check.py). Different: right arm only (the left one is parked and touches
nothing), capsule fingers instead of the exact pad surfaces, MuJoCo's contact model. So a policy trained here must be
checked in the lab station before its results count.

    m = build("cube"); python mjx_station.py     # replays a lab demo in MuJoCo and compares"""
from __future__ import annotations

import sys

import mujoco
import numpy as np

from kin import ARM, ARMVLA, CFG, HAND, HERE

sys.path.insert(0, str(ARMVLA / "compare"))
import station as S                                                        # noqa: E402

Z = CFG["bench"]["top_z"] - CFG["base_z"]                                  # MuJoCo's origin is the robot base
OBJ = {"cube": dict(size=[.025] * 3, mass=.100, mu=.8)}


def build(task="cube"):
    s, o, b, c = S.build_spec(), OBJ[task], CFG["bench"], CFG["control"]
    for g in ("coaster", "bench"):
        s.delete(s.geom(g))
    s.delete(s.body("bottle"))
    s.worldbody.add_geom(name="bench", type=mujoco.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=0, rgba=[.72, .53, .34, 1],
                         size=[(b["x"][1] - b["x"][0]) / 2, (b["y"][1] - b["y"][0]) / 2, b["thickness"] / 2],
                         pos=[(b["x"][0] + b["x"][1]) / 2, 0, Z - b["thickness"] / 2 - 1e-4])
    p = s.geom("bench_col"); p.pos, p.friction = [.45, 0, Z], [b["friction"], .005, 1e-4]
    w = s.worldbody.add_body(name="object", pos=[.38, -.13, Z + o["size"][2]])
    w.add_freejoint(name="object_free")
    w.add_geom(name="object", type=mujoco.mjtGeom.mjGEOM_BOX, size=o["size"], mass=o["mass"], contype=4, conaffinity=2, condim=4,
               friction=[o["mu"], .01, 1e-3], rgba=[.84, .38, .20, 1])
    for a in s.actuators:                                                   # lab gains; MuJoCo damps the full speed, SuperDex the speed error
        n = a.target if isinstance(a.target, str) else a.name
        i = next((i for i in range(7) if f"joint{i + 1}" in n and "right" in n), None)
        kp, kv = (c["arm_stiffness"][i], c["arm_damping"][i] / 8) if i is not None else (c["finger_stiffness"], c["finger_damping"])
        a.gainprm[0], a.biasprm[1], a.biasprm[2] = kp, -kp, -kv
        a.forcelimited = False
    s.option.timestep = .002
    return s.compile()


def main():
    ep = np.load(HERE / "cache" / "ep_cube.npz")
    m = build(); d = mujoco.MjData(m)
    ids = np.r_[ARM["right"], HAND["right"]]
    names = [m.joint(j).name for j in range(m.njnt)]
    print(m.nu, "actuators;", names[:3], names[7:12])
    q0 = ep["q"][0][ids]
    d.qpos[:27], d.ctrl[:27] = q0, q0
    j = m.joint("object_free").qposadr[0]
    p0 = ep["obj_cube"][0]
    d.qpos[j:j + 7] = [p0[0], p0[1], p0[2] - CFG["base_z"], 1, 0, 0, 0]
    err, top = [], 0
    for k in range(len(ep["t"])):
        d.ctrl[:27] = ep["obs_target"][k][ids]
        mujoco.mj_step(m, d, 10)
        err.append(np.abs(d.qpos[:7] - ep["q"][k][ids[:7]]).max()); top = max(top, d.qpos[j + 2] - Z - .025)
    e = 1000 * np.linalg.norm(d.qpos[j:j + 2] - ep["obj_cube"][-1][:2])
    print(f"largest arm joint difference {max(err):.4f} rad; cube lifted {1000 * top:.0f} mm in MuJoCo, {1000 * (ep['obj_cube'][:, 2].max() - p0[2]):.0f} mm in SuperDex; end positions {e:.1f} mm apart")


if __name__ == "__main__":
    main()
