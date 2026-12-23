"""Side-by-side video of the reflex-grasp demo: gentle | strong | reflex hand carrying a steel cube.
Each panel: MuJoCo mirror render of the SuperDex episode + grip level bar + slip-detector light.

  python render_reflex.py           -> videos/reflex_grasp_steel.mp4
"""

import json
import os
from pathlib import Path

os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../superdex/project_superdex/assets")))
import imageio.v2 as imageio
import mujoco
import numpy as np
import superdex.physics as sdp
from PIL import Image, ImageDraw, ImageFont

from mirror_render import build_model, convert_meshes
from replay_openarm import Kinematics

HERE = Path(__file__).resolve().parent
HANDS = ["gentle", "strong", "reflex"]
TITLES = {"gentle": "GENTLE hand (always light grip)", "strong": "STRONG hand (always max grip)",
          "reflex": "REFLEX hand (feels slip -> squeezes)"}
W, H, BAR = 640, 400, 96
GRIP_MAX = 1.40


def font(size):
    for f in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def panel_overlay(img, hand, grip, slip_p, force, meta, t, done):
    im = Image.new("RGB", (W, H + BAR), (24, 26, 30))
    im.paste(Image.fromarray(img), (0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 34], fill=(0, 0, 0))
    d.text((12, 7), TITLES[hand], fill=(255, 255, 255), font=font(19))
    y = H + 12
    d.text((12, y), "grip", fill=(200, 200, 200), font=font(16))
    d.rectangle([70, y + 2, 70 + 300, y + 20], outline=(120, 120, 120))
    frac = max(0.0, min(1.0, grip / GRIP_MAX))
    d.rectangle([70, y + 2, 70 + int(300 * frac), y + 20], fill=(80, 170, 255))
    d.text((380, y), f"{grip:.2f}", fill=(255, 255, 255), font=font(16))
    d.text((12, y + 32), f"finger force {force:5.1f} N", fill=(200, 200, 200), font=font(16))
    col = (230, 60, 50) if slip_p > 0.5 else (60, 200, 90)
    d.ellipse([440, y, 466, y + 26], fill=col)
    d.text((474, y + 3), "SLIP!" if slip_p > 0.5 else "steady", fill=col, font=font(16))
    if hand != "reflex":
        d.text((474, y + 26), "(sensor not used)", fill=(130, 130, 130), font=font(13))
    if done:
        ok = meta["placed"]
        msg = "PLACED" if ok else ("DROPPED" if meta["dropped"] else "MISSED")
        d.rectangle([W - 190, 44, W - 10, 92], fill=(30, 140, 60) if ok else (170, 40, 40))
        d.text((W - 172, 54), msg, fill=(255, 255, 255), font=font(26))
    d.text((W - 80, H + BAR - 24), f"{t:4.1f} s", fill=(160, 160, 160), font=font(15))
    return np.asarray(im)


def main():
    eps = {h: np.load(HERE / "data_reflex" / f"demo_steel_{h}.npz") for h in HANDS}
    metas = {h: json.loads(str(eps[h]["meta"])) for h in HANDS}
    sdp.initialize(num_worker_threads=0)
    kin = Kinematics()
    try:
        model = build_model(convert_meshes(kin.meshes), cube_rgba=(0.62, 0.64, 0.68, 1))
        data = mujoco.MjData(model)
        mocap = {model.body(i).name: model.body_mocapid[i] for i in range(model.nbody) if model.body_mocapid[i] >= 0}
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.36, -0.15, 0.85]
        cam.distance, cam.azimuth, cam.elevation = 0.95, -150, -22
        r = mujoco.Renderer(model, H, W)
        out = HERE / "videos" / "reflex_grasp_steel.mp4"
        out.parent.mkdir(exist_ok=True)
        wr = imageio.get_writer(out, fps=25, quality=7, macro_block_size=8)
        n = min(len(eps[h]["joints"]) for h in HANDS)
        for i in range(0, n, 2):                                  # 50 Hz log -> 25 fps
            panels = []
            for h in HANDS:
                e = eps[h]
                for name, (pos, q) in kin.link_poses(e["joints"][i]).items():
                    k = mocap.get(name)
                    if k is not None:
                        data.mocap_pos[k] = pos
                        data.mocap_quat[k] = [q[3], q[0], q[1], q[2]]
                data.mocap_pos[mocap["cube"]] = e["block_center"][i]
                data.mocap_quat[mocap["cube"]] = [1, 0, 0, 0]
                mujoco.mj_forward(model, data)
                r.update_scene(data, camera=cam)
                panels.append(panel_overlay(r.render(), h, float(e["grip"][i]), float(e["slip_p"][i]),
                                            float(e["force"][i]), metas[h], i / 50.0, i >= n - 50))
            wr.append_data(np.concatenate(panels, axis=1))
        for _ in range(40):                                       # hold the last frame
            wr.append_data(np.concatenate(panels, axis=1))
        wr.close()
        print("saved", out)
    finally:
        kin.close()
        sdp.shutdown()


if __name__ == "__main__":
    main()
