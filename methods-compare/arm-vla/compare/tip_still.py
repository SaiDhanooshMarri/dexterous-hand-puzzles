"""One picture of the fingertip grasp during the carry, from the side and from above, in the workshop of render_compare.py.

    python tip_still.py videos/tip_grasp_still.png [--seed 3]          (needs a GPU or software OpenGL, MUJOCO_GL=egl)
"""
import argparse

import mujoco
import numpy as np
from PIL import Image, ImageDraw

import render_compare as V
import station as S
from skills_tip import TipSkills, TipTask

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--views", type=float, nargs=6, default=[60, -14, .50, 200, -62, .46], help="azimuth, elevation, distance, twice")
    A = ap.parse_args()
    t = TipTask(); t.reset(A.seed); sk = TipSkills(t); n = 0
    while n < 8:                                                  # 0.3 s into the carry
        t.step(sk.act()); n += sk.phase == "carry"
    q, f = t.d.qpos.copy(), t.contacts()
    m = V.build(); d = mujoco.MjData(m)
    k, dy = 1, -.5 * V.PITCH + .20
    j = [i for i in range(m.njnt) if m.joint(i).name.startswith(f"s{k}_")][0]
    q[27:30] += [0, dy, V.LIFT]
    d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 34] = q
    d.mocap_pos[m.body(f"coaster{k}").mocapid[0]] = [t.goal[0], t.goal[1] + dy, S.TABLE_Z + V.LIFT]
    mujoco.mj_forward(m, d)
    o = mujoco.MjvOption(); o.geomgroup[:] = 0; o.geomgroup[[0, V.STATION_GROUPS[k]]] = 1; o.sitegroup[:] = 0
    r = mujoco.Renderer(m, 1000, 950); P = []
    for az, el, ds in np.reshape(A.views, (2, 3)):
        c = mujoco.MjvCamera(); c.lookat[:] = q[27:30] + [0, 0, .02]; c.azimuth, c.elevation, c.distance = az, el, ds * 1.6
        r.update_scene(d, c, o); P.append(r.render().copy())
    im = Image.new("RGB", (1920, 1080), V.INK)
    im.paste(Image.fromarray(P[0]), (5, 75)); im.paste(Image.fromarray(P[1]), (965, 75))
    dr = ImageDraw.Draw(im)
    dr.text((24, 38), "Fingertip grasp: thumb tip against the opposing fingertips, palm clear", font=V._font(30, True), fill=V.PAPER, anchor="lm")
    dr.text((1896, 38), f"thumb {f[0]:.1f} N, fingers {f[1:5].sum():.1f} N, palm and thumb base {f[5:7].sum():.0f} N", font=V._font(22), fill=V.DIM, anchor="rm")
    im.save(A.out)
    print("contact N", f.round(1))
