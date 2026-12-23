"""Mirror renderer: draw SuperDex scenes with MuJoCo's renderer.

The public SuperDex build has no camera renderer. Physics stays 100% SuperDex; this
script only *draws* it: each SuperDex link pose is copied onto a visual-only MuJoCo
body that carries the same mesh (converted from the robot's .glb files), then MuJoCo
renders any camera we like. That gives:
  * presentation videos (MP4)
  * robot camera images (head / wrist cameras) -> what a VLA or vision policy needs

  python mirror_render.py                       # data_openarm/episode_0000 -> videos/openarm_pick_place.mp4
  python mirror_render.py --episode 3
  python mirror_render.py --data data_material --episode 7     # a material/slip exploration

Converted meshes are cached in mirror_cache/ (made once).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../superdex/project_superdex/assets")))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import superdex.physics as sdp  # noqa: E402
import trimesh  # noqa: E402

from openarm_pick_place import (BLOCK, TABLE_THICK, TABLE_X, TABLE_Y, TABLE_Z)  # noqa: E402
from replay_openarm import Kinematics  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = HERE / "mirror_cache"
YUP_TO_ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)     # glTF Y-up -> Z-up


def convert_meshes(meshes):
    """glb -> one STL per coloured part (in the link frame, Z-up). Returns {link: [(stl, rgba)]}."""
    CACHE.mkdir(exist_ok=True)
    parts = {}
    for link, glb in meshes.items():
        sc = trimesh.load(glb, force="scene")
        out = []
        for i, node in enumerate(sc.graph.nodes_geometry):
            tf, gname = sc.graph[node]
            g = sc.geometry[gname].copy()
            g.apply_transform(tf)
            g.vertices = g.vertices @ YUP_TO_ZUP.T
            col = np.array([0.6, 0.6, 0.6, 1.0])
            mat = getattr(g.visual, "material", None)
            if mat is not None and getattr(mat, "baseColorFactor", None) is not None:
                col = np.asarray(mat.baseColorFactor, float) / 255.0
            col[:3] = np.maximum(col[:3], 0.06)              # pure black -> very dark grey, keeps shading
            stl = CACHE / f"{link}_{i}.stl"
            if not stl.exists():
                g.export(stl)
            out.append((stl, col))
        parts[link] = out
    return parts


def build_model(parts, cube_size=BLOCK, cube_rgba=(0.8, 0.1, 0.1, 1), extra_assets="", extra_bodies=""):
    cx, cy = (TABLE_X[0] + TABLE_X[1]) / 2, (TABLE_Y[0] + TABLE_Y[1]) / 2
    hx, hy = (TABLE_X[1] - TABLE_X[0]) / 2, (TABLE_Y[1] - TABLE_Y[0]) / 2
    assets, bodies = [], []
    for link, plist in parts.items():
        geoms = []
        for j, (stl, col) in enumerate(plist):
            mname = f"m_{link}_{j}"
            assets.append(f'<mesh name="{mname}" file="{stl.as_posix()}" inertia="shell"/>')
            geoms.append(f'<geom type="mesh" mesh="{mname}" rgba="{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} 1" '
                         f'contype="0" conaffinity="0" material="robot"/>')
        bodies.append(f'<body name="{link}" mocap="true">{"".join(geoms)}</body>')
    cam_wrist = ('<camera name="wrist_cam" pos="0 -0.02 0.01" xyaxes="1 0 0 0 0.91 0.42" fovy="80"/>'
                 if "right_link_01_wrist" in parts else "")
    bodies = [b.replace("</body>", cam_wrist + "</body>") if b.startswith('<body name="right_link_01_wrist"') else b
              for b in bodies]
    xml = f"""
<mujoco model="superdex mirror">
  <compiler angle="radian"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.35 0.35 0.35" specular="0 0 0"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.75 0.82 0.92" rgb2="0.97 0.97 0.98" width="256" height="1536"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.62 0.60 0.57" rgb2="0.57 0.55 0.52" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="8 8" reflectance="0.05"/>
    <texture name="wood" type="2d" builtin="flat" rgb1="0.55 0.40 0.27" width="64" height="64"/>
    <material name="table" texture="wood" specular="0.3" shininess="0.4"/>
    <material name="robot" specular="0.5" shininess="0.6"/>
    {''.join(assets)}
    {extra_assets}
  </asset>
  <worldbody>
    <light pos="0.6 -1.2 2.6" dir="-0.2 0.5 -1" diffuse="0.6 0.6 0.58" castshadow="true"/>
    <light pos="-0.8 1.0 2.4" dir="0.4 -0.3 -1" diffuse="0.25 0.25 0.27" castshadow="false"/>
    <geom type="plane" size="4 4 0.1" material="floor"/>
    <geom type="box" pos="{cx} {cy} {TABLE_Z - TABLE_THICK / 2}" size="{hx} {hy} {TABLE_THICK / 2}" material="table"/>
    <geom type="box" pos="{cx} {cy} {(TABLE_Z - TABLE_THICK) / 2}" size="{hx - 0.05} {hy - 0.05} {(TABLE_Z - TABLE_THICK) / 2}" rgba="0.35 0.26 0.18 1"/>
    <camera name="front" pos="1.30 -0.80 1.32" xyaxes="0.52 0.85 0 -0.33 0.2 0.92" fovy="50"/>
    <camera name="side" pos="0.45 -1.35 1.15" xyaxes="1 0 0 0 0.35 0.94" fovy="55"/>
    <camera name="head_cam" pos="0.08 0 {TABLE_Z + 0.55}" xyaxes="0 -1 0 0.7 0 0.71" fovy="70"/>
    <body name="cube" mocap="true"><geom type="box" size="{cube_size / 2} {cube_size / 2} {cube_size / 2}" rgba="{' '.join(map(str, cube_rgba))}" contype="0" conaffinity="0"/></body>
    {''.join(bodies)}
    {extra_bodies}
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data_openarm")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    files = sorted(args.data.glob("*.npz"))
    ep_file = files[args.episode]
    ep = np.load(ep_file)
    sdp.initialize(num_worker_threads=0)
    kin = Kinematics()
    try:
        parts = convert_meshes(kin.meshes)
        model = build_model(parts)
        data = mujoco.MjData(model)
        mocap = {model.body(i).name: model.body_mocapid[i] for i in range(model.nbody) if model.body_mocapid[i] >= 0}
        big = mujoco.Renderer(model, 720, 1280)
        small = mujoco.Renderer(model, 240, 320)
        out = args.out or HERE / "videos" / f"{args.data.name}_{ep_file.stem}.mp4"
        out.parent.mkdir(exist_ok=True)
        writer = imageio.get_writer(out, fps=args.fps, quality=7, macro_block_size=8)
        joints = ep["joints"]
        has_block = "block_origin" in ep.files
        for i in range(len(joints)):
            for name, (pos, q) in kin.link_poses(joints[i]).items():
                k = mocap.get(name)
                if k is not None:
                    data.mocap_pos[k] = pos
                    data.mocap_quat[k] = [q[3], q[0], q[1], q[2]]
            if has_block:     # prefab origin is the cube's min corner -> centre
                q = ep["block_quat"][i]
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, np.array([q[3], q[0], q[1], q[2]]))
                data.mocap_pos[mocap["cube"]] = ep["block_origin"][i] + R.reshape(3, 3) @ np.full(3, BLOCK / 2)
                data.mocap_quat[mocap["cube"]] = [q[3], q[0], q[1], q[2]]
            elif "obj_rel" in ep.files:
                pass
            mujoco.mj_forward(model, data)
            big.update_scene(data, camera="front")
            frame = big.render().copy()
            small.update_scene(data, camera="wrist_cam")
            frame[16:256, 1280 - 336:1280 - 16] = small.render()
            small.update_scene(data, camera="head_cam")
            frame[272:512, 1280 - 336:1280 - 16] = small.render()
            writer.append_data(frame)
        writer.close()
        print("saved", out, f"({len(joints)} frames)")
    finally:
        kin.close()
        sdp.shutdown()


if __name__ == "__main__":
    main()
