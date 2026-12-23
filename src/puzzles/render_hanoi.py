"""Render a Tower of Hanoi run (data_hanoi/run_<seed>.npz) to MP4, or one frame (--frame-only t).
  python render_hanoi.py data_hanoi/run_0.npz"""

import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import superdex.physics as sdp  # noqa: E402

from mirror_render import build_model, convert_meshes  # noqa: E402
from render_insert import font  # noqa: E402
from replay_openarm import Kinematics  # noqa: E402
from tower_of_hanoi import ORDER, SIZES, SPOTS, hanoi  # noqa: E402

import openarm_pick_place as opp  # noqa: E402

COL = {"big": (0.80, 0.25, 0.20), "medium": (0.95, 0.70, 0.15), "small": (0.20, 0.55, 0.85)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", type=Path)
    ap.add_argument("--frame-only", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ep = np.load(a.episode)
    plan = hanoi(len(ORDER), "A", "C", "B", [])
    bodies = "".join(f'<body name="b_{n}" mocap="true"><geom type="box" size="{SIZES[n] / 2} {SIZES[n] / 2} {SIZES[n] / 2}" '
                     f'rgba="{COL[n][0]} {COL[n][1]} {COL[n][2]} 1" contype="0" conaffinity="0"/></body>' for n in ORDER)
    bodies += "".join(f'<geom type="cylinder" size="0.045 0.0008" pos="{v[0]} {v[1]} {opp.TABLE_Z + 0.0008}" rgba="1 1 1 0.5" contype="0" conaffinity="0"/>'
                      for v in SPOTS.values())
    sdp.initialize(num_worker_threads=0)
    kin = Kinematics()
    try:
        model = build_model(convert_meshes(kin.meshes), cube_rgba=(0, 0, 0, 0), extra_bodies=bodies)
        data = mujoco.MjData(model)
        mocap = {model.body(i).name: model.body_mocapid[i] for i in range(model.nbody) if model.body_mocapid[i] >= 0}
        data.mocap_pos[mocap["cube"]] = [0, 0, -5]
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.37, -0.19, 0.86]
        cam.distance, cam.azimuth, cam.elevation = 0.95, -150, -26
        r = mujoco.Renderer(model, 720, 1280)
        n = len(ep["joints"])
        idx = range(0, n, 2) if a.frame_only is None else [min(n - 1, int(a.frame_only * 50))]
        out = Path(a.out) if a.out else HERE.parent / "videos" / f"tower_of_hanoi_{a.episode.stem}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        wr = imageio.get_writer(out, fps=25, quality=7, macro_block_size=8) if a.frame_only is None else None
        for i in idx:
            for name, (pos, q) in kin.link_poses(ep["joints"][i]).items():
                k = mocap.get(name)
                if k is not None:
                    data.mocap_pos[k], data.mocap_quat[k] = pos, [q[3], q[0], q[1], q[2]]
            B = ep["blocks"][i].reshape(len(ORDER), 7)
            for j, nm in enumerate(ORDER):
                k = mocap[f"b_{nm}"]
                data.mocap_pos[k], data.mocap_quat[k] = B[j, :3], [B[j, 6], B[j, 3], B[j, 4], B[j, 5]]
            mujoco.mj_forward(model, data)
            r.update_scene(data, camera=cam)
            im = Image.fromarray(r.render())
            d = ImageDraw.Draw(im)
            m = int(ep["move"][i])
            d.rectangle([0, 0, 1280, 44], fill=(0, 0, 0))
            txt = "TOWER OF HANOI - move the tower from A to C, never a bigger block on a smaller one"
            d.text((14, 10), txt, fill=(255, 255, 255), font=font(22))
            for j, (s_, t_) in enumerate(plan):
                x = 14 + j * 92
                fill = (40, 160, 70) if j < m else ((230, 160, 40) if j == m else (70, 70, 70))
                d.rectangle([x, 56, x + 84, 90], fill=fill)
                d.text((x + 10, 62), f"{j + 1}: {s_}->{t_}", fill=(255, 255, 255), font=font(17))
            frame = np.asarray(im)
            if wr is None:
                imageio.imwrite(HERE / "data_hanoi" / "frame.png", frame)
                print("saved frame, move", m)
            else:
                wr.append_data(frame)
        if wr is not None:
            for _ in range(40):
                wr.append_data(frame)
            wr.close()
            print("saved", out)
    finally:
        kin.close()
        sdp.shutdown()


if __name__ == "__main__":
    main()
