"""Shape-sorter puzzle helpers (SuperDex asset prefabs/shape_box, (c) Meta, CC-BY-4.0).

The asset is a 14 cm cube with a lid and 12 shape pieces. In the prefab every piece sits
in its SOLVED pose (inside the box, right under its own hole), so the goal pose of each
shape comes straight from the asset. Holes (measured by ray casting, puzzles/shape_box_holes.json):
  top lid : triangle, square, cross            (+z face, vertical insertion)
  +x side : octagon, parallelogram, star
  +y side : rectangle, hexagon, pentagon
  -y side : trapezoid, ellipse, diamond
  -x side : no holes
"""

from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))
ASSETS = os.environ["SUPERDEX_ASSETS_PATH"]
PREFAB = ASSETS + "/prefabs/shape_box/shape_box.mochi_prefab"
FACE_OF = {"triangle": "top", "square": "top", "cross": "top",
           "octagon": "+x", "parallelogram": "+x", "star": "+x",
           "rectangle": "+y", "hexagon": "+y", "pentagon": "+y",
           "trapezoid": "-y", "ellipse": "-y", "diamond": "-y"}
SHAPES = list(FACE_OF)
LID_TOP_Z = 0.1275          # top surface of the lid in the box frame


def qmul(a, b):            # xyzw
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def qz(yaw):
    return np.array([0, 0, np.sin(yaw / 2), np.cos(yaw / 2)])


def qrot(q, v):
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R @ np.asarray(v, float)


def solved_poses():
    """{shape: (translation, rotation xyzw)} in the box frame, read from the prefab file."""
    import json
    d = json.load(open(PREFAB))
    return {a["name"]: (np.array(a.get("translation", [0, 0, 0]), float), np.array(a.get("rotation", [0, 0, 0, 1]), float))
            for a in d["actors"]["rigid"]}


def add_shape_box(scene, box_pos, shapes: dict, fixed_box=True, box_yaw=0.0):
    """Add the box at box_pos (world, bottom centre) and the chosen shapes.

    shapes: {name: (world_translation, world_rotation_xyzw)} - pieces not listed are left out.
    Returns {name: actor}.
    """
    import superdex.physics as sdp
    p = sdp.prefab.load_from_file(PREFAB, ASSETS)
    keep = []
    qb = qz(box_yaw)
    for r in p.actors.rigid:
        if r.name in ("shapebox_body", "shapebox_lid"):
            r.is_static = bool(fixed_box)
            t = np.array(list(r.translation), float)
            r.translation = (np.asarray(box_pos) + qrot(qb, t)).tolist()
            r.rotation = qmul(qb, np.array(list(r.rotation), float)).tolist()
            keep.append(r)
        elif r.name in shapes:
            t, q = shapes[r.name]
            r.translation = np.asarray(t, float).tolist()
            r.rotation = np.asarray(q, float).tolist()
            keep.append(r)
    p.actors.rigid = sdp.prefab.DynamicArrayRigidActorPrefab(keep)
    res = sdp.prefab.add_to_scene(p, scene)
    return {a.get_name(): a for a in res.actors}


def goal_pose(name, box_pos, box_yaw=0.0):
    """World pose of a shape when it sits in the box (solved)."""
    t, q = solved_poses()[name]
    qb = qz(box_yaw)
    return np.asarray(box_pos) + qrot(qb, t), qmul(qb, q)
