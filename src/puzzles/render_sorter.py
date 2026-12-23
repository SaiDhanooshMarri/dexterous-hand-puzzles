"""Render a logged full-robot shape-sorter episode (data_sorter/*.npz) to MP4:
main view + close-up of the lid. Shape-sorter asset (c) Meta, CC-BY-4.0.

  python render_sorter.py data_sorter/scripted_0.npz [--out name.mp4] [--frame-only 7.5]
"""

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import superdex.physics as sdp  # noqa: E402

from mirror_render import build_model, convert_meshes  # noqa: E402
from openarm_shape_sorter import BOX  # noqa: E402
from render_insert import COLORS, Y2Z, mesh_stl  # noqa: E402
from replay_openarm import Kinematics  # noqa: E402
from shape_box import PREFAB  # noqa: E402

COLORS = dict(COLORS, shapebox_body=(0.86, 0.72, 0.50))


def com_local(name):
    d = {a["name"]: a for a in json.load(open(PREFAB))["actors"]["rigid"]}
    m = trimesh.load(str(Path(PREFAB).parent / d[name]["renderModel"]), force="mesh")
    m.apply_transform(Y2Z)
    return m.center_mass if m.is_volume else m.centroid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", type=Path)
    ap.add_argument("--out", default=None)
    ap.add_argument("--frame-only", type=float, default=None, help="save one PNG at this time (s) instead")
    args = ap.parse_args()
    ep = np.load(args.episode)
    shapes = [str(s) for s in ep["shapes"]]
    d = {a["name"]: a for a in json.load(open(PREFAB))["actors"]["rigid"]}
    assets, bodies = [], []
    for n in ("shapebox_body", "shapebox_lid"):
        t = np.asarray(d[n].get("translation", [0, 0, 0])) + BOX
        c = COLORS[n]
        assets.append(f'<mesh name="{n}" file="{mesh_stl(n).as_posix()}"/>')
        bodies.append(f'<geom type="mesh" mesh="{n}" pos="{t[0]} {t[1]} {t[2]}" rgba="{c[0]} {c[1]} {c[2]} 1" contype="0" conaffinity="0"/>')
    for n in shapes:
        cl = com_local(n)
        c = COLORS.get(n, (0.6, 0.3, 0.8))
        assets.append(f'<mesh name="p_{n}" file="{mesh_stl(n).as_posix()}"/>')
        bodies.append(f'<body name="p_{n}" mocap="true"><geom type="mesh" mesh="p_{n}" pos="{-cl[0]} {-cl[1]} {-cl[2]}" '
                      f'rgba="{c[0]} {c[1]} {c[2]} 1" contype="0" conaffinity="0"/></body>')
    sdp.initialize(num_worker_threads=0)
    kin = Kinematics()
    try:
        model = build_model(convert_meshes(kin.meshes), cube_rgba=(0, 0, 0, 0),
                            extra_assets="".join(assets), extra_bodies="".join(bodies))
        data = mujoco.MjData(model)
        mocap = {model.body(i).name: model.body_mocapid[i] for i in range(model.nbody) if model.body_mocapid[i] >= 0}
        data.mocap_pos[mocap["cube"]] = [0, 0, -5]
        main_cam, close = mujoco.MjvCamera(), mujoco.MjvCamera()
        for c in (main_cam, close):
            c.type = mujoco.mjtCamera.mjCAMERA_FREE
        main_cam.lookat[:] = [0.37, -0.16, 0.86]
        main_cam.distance, main_cam.azimuth, main_cam.elevation = 0.95, -140, -28
        close.lookat[:] = [BOX[0], BOX[1], BOX[2] + 0.13]
        close.distance, close.azimuth, close.elevation = 0.30, -160, -50
        big, small = mujoco.Renderer(model, 720, 1280), mujoco.Renderer(model, 300, 400)
        n_frames = len(ep["joints"])
        idx = range(0, n_frames, 2) if args.frame_only is None else [min(n_frames - 1, int(args.frame_only * 50))]
        out = Path(args.out) if args.out else HERE.parent / "videos" / f"shape_sorter_robot_{args.episode.stem}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        wr = imageio.get_writer(out, fps=25, quality=7, macro_block_size=8) if args.frame_only is None else None
        for i in idx:
            for name, (pos, q) in kin.link_poses(ep["joints"][i]).items():
                k = mocap.get(name)
                if k is not None:
                    data.mocap_pos[k], data.mocap_quat[k] = pos, [q[3], q[0], q[1], q[2]]
            P = ep["pieces"][i].reshape(len(shapes), 7)
            for j, n in enumerate(shapes):
                k = mocap[f"p_{n}"]
                data.mocap_pos[k], data.mocap_quat[k] = P[j, :3], [P[j, 6], P[j, 3], P[j, 4], P[j, 5]]
            mujoco.mj_forward(model, data)
            big.update_scene(data, camera=main_cam)
            frame = big.render().copy()
            small.update_scene(data, camera=close)
            frame[16:316, 1280 - 416:1280 - 16] = small.render()
            if wr is None:
                path = HERE / "data_sorter" / "frame.png"
                imageio.imwrite(path, frame)
                print("saved", path, "phase:", ep["phase"][i])
            else:
                wr.append_data(frame)
        if wr is not None:
            wr.close()
            print("saved", out)
    finally:
        kin.close()
        sdp.shutdown()


if __name__ == "__main__":
    main()
