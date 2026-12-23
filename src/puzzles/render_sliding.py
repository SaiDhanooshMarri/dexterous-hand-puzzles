"""Render a sliding-tile run (data_sliding/run_<seed>.npz) to MP4, or one frame (--frame-only t).
  python render_sliding.py data_sliding/run_1.npz"""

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
from sliding_puzzle import CELL, COLS, GOAL, ORIGIN, ROWS, TILE, cell_xy, solve  # noqa: E402

import openarm_pick_place as opp  # noqa: E402

COL = {1: (0.85, 0.30, 0.25), 2: (0.95, 0.70, 0.15), 3: (0.30, 0.70, 0.35), 4: (0.25, 0.50, 0.85), 5: (0.60, 0.35, 0.75)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", type=Path)
    ap.add_argument("--frame-only", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ep = np.load(a.episode)
    board0 = tuple(int(v) for v in ep["board0"])
    plan = solve(board0)
    ids = sorted(t for t in board0 if t)
    bodies = "".join(f'<body name="t{n}" mocap="true"><geom type="box" size="{TILE[0] / 2} {TILE[1] / 2} {TILE[2] / 2}" '
                     f'rgba="{COL[n][0]} {COL[n][1]} {COL[n][2]} 1" contype="0" conaffinity="0"/></body>' for n in ids)
    for i in range(ROWS * COLS):
        xy = cell_xy(*divmod(i, COLS))
        bodies += (f'<geom type="box" size="{TILE[0] / 2 + 0.008} {TILE[1] / 2 + 0.008} 0.0006" pos="{xy[0]} {xy[1]} {opp.TABLE_Z + 0.0006}" '
                   f'rgba="1 1 1 0.45" contype="0" conaffinity="0"/>')
    sdp.initialize(num_worker_threads=0)
    kin = Kinematics()
    try:
        model = build_model(convert_meshes(kin.meshes), cube_rgba=(0, 0, 0, 0), extra_bodies=bodies)
        data = mujoco.MjData(model)
        mocap = {model.body(i).name: model.body_mocapid[i] for i in range(model.nbody) if model.body_mocapid[i] >= 0}
        data.mocap_pos[mocap["cube"]] = [0, 0, -5]
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.38, -0.18, 0.80]
        cam.distance, cam.azimuth, cam.elevation = 0.95, -150, -26
        r = mujoco.Renderer(model, 720, 1280)
        n = len(ep["joints"])
        idx = range(0, n, 2) if a.frame_only is None else [min(n - 1, int(a.frame_only * 50))]
        out = Path(a.out) if a.out else HERE.parent / "videos" / f"sliding_puzzle_{a.episode.stem}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        wr = imageio.get_writer(out, fps=25, quality=7, macro_block_size=8) if a.frame_only is None else None
        for i in idx:
            for name, (pos, q) in kin.link_poses(ep["joints"][i]).items():
                k = mocap.get(name)
                if k is not None:
                    data.mocap_pos[k], data.mocap_quat[k] = pos, [q[3], q[0], q[1], q[2]]
            B = ep["tiles"][i].reshape(len(ids), 7)
            for j, nm in enumerate(ids):
                k = mocap[f"t{nm}"]
                data.mocap_pos[k], data.mocap_quat[k] = B[j, :3], [B[j, 6], B[j, 3], B[j, 4], B[j, 5]]
            mujoco.mj_forward(model, data)
            r.update_scene(data, camera=cam)
            im = Image.fromarray(r.render())
            d = ImageDraw.Draw(im)
            m = int(ep["push"][i])
            board = [0] * (ROWS * COLS)
            for j, nm in enumerate(ids):
                rc = np.round((B[j, :2] - ORIGIN) / CELL).astype(int)
                if 0 <= rc[0] < ROWS and 0 <= rc[1] < COLS:
                    board[rc[0] * COLS + rc[1]] = nm
            solved = tuple(board) == GOAL and m >= len(plan) - 1 and i > n * 0.5
            if solved:
                m = len(plan)
            d.rectangle([0, 0, 1280, 44], fill=(0, 0, 0))
            txt = f"SLIDING TILES - shortest solution {len(plan)} slides (breadth-first search), pushed with a closed fist"
            d.text((14, 10), txt, fill=(255, 255, 255), font=font(22))
            for j, (tl, _f, _t) in enumerate(plan):
                x = 14 + j * 60
                fill = (40, 160, 70) if j < m else ((230, 160, 40) if j == m else (70, 70, 70))
                d.rectangle([x, 56, x + 52, 90], fill=fill)
                d.text((x + 8, 62), f"#{tl}", fill=(255, 255, 255), font=font(18))
            def mini(x0, y0, b, title):
                d.text((x0, y0 - 26), title, fill=(255, 255, 255), font=font(18))
                for k, t in enumerate(b):
                    r_, c_ = divmod(k, COLS)
                    x, y = x0 + c_ * 46, y0 + r_ * 46
                    col = tuple(int(255 * v) for v in COL[t]) if t else (225, 225, 225)
                    d.rectangle([x, y, x + 42, y + 42], fill=col, outline=(30, 30, 30))
                    if t:
                        d.text((x + 14, y + 9), str(t), fill=(255, 255, 255), font=font(22))
            d.rectangle([900, 100, 1270, 230], fill=(0, 0, 0))
            mini(915, 136, board, "now")
            mini(1100, 136, GOAL, "goal")
            if solved:
                d.rectangle([440, 640, 840, 700], fill=(40, 160, 70))
                d.text((470, 650), f"SOLVED in {len(plan)} pushes", fill=(255, 255, 255), font=font(32))
            frame = np.asarray(im)
            if wr is None:
                imageio.imwrite(HERE / "data_sliding" / "frame.png", frame)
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
