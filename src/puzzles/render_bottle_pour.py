# Concepts used: mirror rendering (physics in SuperDex, drawing in MuJoCo); picture-in-picture close-ups.
"""Video + stills for the bottle task (open the cap, pour a glass of water). Physics is SuperDex + our particle water
(bottle_pour_env.py); every few physics steps the poses of both hands' links, the bottle, the cap and every water drop
are recorded, and MuJoCo only draws them.

Fingertip links touching the bottle / cap are tinted green, knuckle or palm links touching them red. Water drops are
blue spheres (darker when they are in the glass, light when spilled). Wall dents from the squeeze model are drawn as
orange patches on the bottle (size ~ dent depth).

  python render_bottle_pour.py still runs/bottle/rec_x --frac 0.5 --out x.png [--cam wide|cap|pour|grip]
  python render_bottle_pour.py video runs/bottle/full --out ../videos/bottle_open_pour.mp4
"""

from __future__ import annotations

import os
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

W, H = 1280, 720
IW, IH = 400, 300
TOUCH = 0.3


def mjq(q):
    return [q[3], q[0], q[1], q[2]]


def font(n):
    from PIL import ImageFont
    for f in ("segoeuib.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, n)
        except OSError:
            pass
    return ImageFont.load_default()


def mesh_xml(name, v, f):
    vs = " ".join(f"{x:.5f}" for x in np.asarray(v).ravel())
    fs = " ".join(str(int(x)) for x in np.asarray(f).ravel())
    return f'<mesh name="{name}" vertex="{vs}" face="{fs}"/>'


def build_xml(meta, n_drops):
    import bottle_pour_env as bp
    from mirror_render import convert_meshes
    from whiteboard_env import lathe_mesh
    meshes = {}
    for side in ("L", "R"):
        for n in meta[side]["names"]:
            meshes[f"wuji{side}_{n}"] = Path(meta[side]["meshes"][n])
    parts = convert_meshes(meshes)
    assets, bodies = [], []
    for link, plist in parts.items():
        geoms = []
        for j, (stl, col) in enumerate(plist):
            mname = f"m_{link}_{j}"
            assets.append(f'<mesh name="{mname}" file="{stl.as_posix()}" inertia="shell"/>')
            geoms.append(f'<geom type="mesh" mesh="{mname}" rgba="{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} 1" material="robot"/>')
        bodies.append(f'<body name="{link}" mocap="true">{"".join(geoms)}</body>')
    # bottle: a clear PET shell (outer lathe), a label band, ribs; drawn semi-transparent so the water shows
    bv, bf = lathe_mesh(bp.BOTTLE_OUT, n=40)
    assets.append(mesh_xml("bottle", bv, bf))
    lv, lf = lathe_mesh([(5.0, 3.27), (10.5, 3.27)], n=40)
    assets.append(mesh_xml("label", lv, lf))
    cv, cf = lathe_mesh([(0.0, 0.0), (0.0, bp.CAP_R * 100 - 0.05), (0.05, bp.CAP_R * 100), (bp.CAP_H * 100 - 0.1, bp.CAP_R * 100),
                         (bp.CAP_H * 100, bp.CAP_R * 100 - 0.15), (bp.CAP_H * 100, 0.0)], n=32)
    assets.append(mesh_xml("cap", cv, cf))
    ring_v, ring_f = lathe_mesh([(17.75, 1.55), (18.05, 1.55)], n=32)
    assets.append(mesh_xml("neckring", ring_v, ring_f))
    # glass: outer and inner surfaces (open top), thick base
    gv, gf = lathe_mesh([(0.0, 0.0), (0.0, 3.45), (10.0, 3.85), (10.0, 3.60), (0.6, 3.20), (0.6, 0.0)], n=40)
    assets.append(mesh_xml("glass", gv, gf))
    ribs = "".join(f'<geom type="mesh" mesh="neckring" pos="0 0 {-0.0 + 0}" material="pet" rgba="0.80 0.90 0.98 0.35"/>' for _ in range(1))
    bottle = ('<body name="bottle" mocap="true">'
              '<geom type="mesh" mesh="bottle" material="pet"/>'
              '<geom type="mesh" mesh="label" material="label"/>'
              f'{ribs}'
              + "".join(f'<geom name="dent{i}" type="ellipsoid" size="0.012 0.012 0.002" pos="0 0 -1" rgba="1 0.55 0.1 0"/>' for i in range(5))
              + '</body>')
    cap = '<body name="cap" mocap="true"><geom type="mesh" mesh="cap" material="cap"/></body>'
    gx, gy = bp.GLASS_XY
    glass = f'<geom type="mesh" mesh="glass" pos="{gx} {gy} {bp.TABLE_Z}" material="glass"/>'
    drops = "".join(f'<body name="d{i}" mocap="true"><geom type="sphere" size="{bp.RP * 1.05:.4f}" material="water"/></body>'
                    for i in range(n_drops))
    TZ = bp.TABLE_Z
    xml = f"""
<mujoco model="bottle_pour">
  <compiler angle="radian"/>
  <visual>
    <global offwidth="{W}" offheight="{H}"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.30 0.30 0.30" diffuse="0.32 0.32 0.32" specular="0.08 0.08 0.08"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.86 0.88 0.90" rgb2="0.97 0.97 0.98" width="256" height="1536"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.56 0.50 0.44" rgb2="0.52 0.46 0.40" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="10 10" reflectance="0.04"/>
    <texture name="wood" type="2d" builtin="gradient" rgb1="0.66 0.50 0.34" rgb2="0.55 0.40 0.26" width="256" height="256"/>
    <material name="table" texture="wood" specular="0.3" shininess="0.5" reflectance="0.06"/>
    <material name="wall" rgba="0.90 0.89 0.86 1" specular="0.05"/>
    <material name="pet" rgba="0.82 0.92 1.0 0.28" specular="0.9" shininess="0.95"/>
    <material name="label" rgba="0.10 0.45 0.80 0.92" specular="0.4" shininess="0.5"/>
    <material name="cap" rgba="0.08 0.32 0.78 1" specular="0.5" shininess="0.6"/>
    <material name="glass" rgba="0.88 0.95 1.0 0.22" specular="1" shininess="1" reflectance="0.15"/>
    <material name="water" rgba="0.16 0.50 0.95 0.78" specular="0.8" shininess="0.9"/>
    <material name="robot" specular="0.5" shininess="0.6"/>
    {''.join(assets)}
  </asset>
  <worldbody>
    <light pos="0.0 -0.9 2.4" dir="0.35 0.45 -1" diffuse="0.55 0.55 0.53" castshadow="true"/>
    <light pos="-0.4 0.9 2.2" dir="0.4 -0.4 -1" diffuse="0.28 0.28 0.30" castshadow="false"/>
    <light pos="-0.8 0.0 1.4" dir="1 0 -0.2" diffuse="0.22 0.22 0.22" castshadow="false"/>
    <geom type="plane" size="5 5 0.1" material="floor"/>
    <geom type="box" pos="1.45 0 1.5" size="0.02 3 1.5" material="wall"/>
    <geom type="box" pos="0.45 0 {TZ - 0.02}" size="0.48 0.62 0.02" material="table"/>
    <geom type="box" pos="0.45 0 {(TZ - 0.04) / 2}" size="0.42 0.56 {(TZ - 0.04) / 2}" rgba="0.33 0.24 0.16 1"/>
    <geom type="box" pos="0.62 0.24 {TZ + 0.004}" size="0.10 0.07 0.004" rgba="0.85 0.83 0.78 1"/>
    {glass}
    {bottle}{cap}
    {drops}
    {''.join(bodies)}
  </worldbody>
</mujoco>"""
    return xml


class Scene:
    def __init__(self, meta, ep):
        import mujoco
        from fingertip_slide_env import hand_link_class
        self.mj = mujoco
        self.n_drops = ep["wx"].shape[1]
        self.model = mujoco.MjModel.from_xml_string(build_xml(meta, self.n_drops))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.mocap = {m.body(i).name: m.body_mocapid[i] for i in range(m.nbody) if m.body_mocapid[i] >= 0}
        self.names = {s: meta[s]["names"] for s in ("L", "R")}
        self.geoms, self.cls = {}, {}
        for side in ("L", "R"):
            self.geoms[side], self.cls[side] = [], []
            for n in meta[side]["names"]:
                b = m.body(f"wuji{side}_{n}")
                self.geoms[side].append(list(range(b.geomadr[0], b.geomadr[0] + b.geomnum[0])))
                self.cls[side].append(hand_link_class(n))
        self.rgba0 = m.geom_rgba.copy()
        self.drop_geom = [m.body(f"d{i}").geomadr[0] for i in range(self.n_drops)]
        self.dent_geom = [m.geom(f"dent{i}").id for i in range(5)]
        self.renderers = {}

    def renderer(self, w, h):
        if (w, h) not in self.renderers:
            self.renderers[w, h] = self.mj.Renderer(self.model, h, w)
        return self.renderers[w, h]

    def set(self, ep, i):
        import bottle_pour_env as bp
        d, m = self.data, self.model
        for side in ("L", "R"):
            for j, n in enumerate(self.names[side]):
                k = self.mocap[f"wuji{side}_{n}"]
                d.mocap_pos[k], d.mocap_quat[k] = ep[side + "pos"][i, j], mjq(ep[side + "quat"][i, j])
        for nm in ("bottle", "cap"):
            p = ep[nm][i]
            d.mocap_pos[self.mocap[nm]], d.mocap_quat[self.mocap[nm]] = p[:3], mjq(p[3:])
        x, fl = ep["wx"][i], ep["wflag"][i]
        rgba = self.rgba0.copy()
        for k in range(self.n_drops):
            d.mocap_pos[self.mocap[f"d{k}"]] = x[k]
            if fl[k] == 0 and x[k][2] < bp.TABLE_Z + 0.02:
                rgba[self.drop_geom[k]] = [0.45, 0.70, 1.0, 0.75]          # spilled on the table
        for side in ("L", "R"):
            f = ep[side + "force"][i]
            for j, (c, finger) in enumerate(self.cls[side]):
                if f[j] > TOUCH:
                    col = [0.15, 0.85, 0.30, 1] if c == "tip" else [0.95, 0.15, 0.10, 1]
                    for g in self.geoms[side][j]:
                        rgba[g] = col
        for j, (zd, pd, dd) in enumerate(ep["dents"][i]):
            g = self.dent_geom[j]
            if dd > 0.0005:
                r = bp.r_of(bp.BOTTLE_OUT[1:-1], zd) + 0.0004
                m.geom_pos[g] = [r * np.cos(pd), r * np.sin(pd), zd]
                c, s_ = np.cos(pd / 2), np.sin(pd / 2)
                # ellipsoid flat along its z: turn z onto the radial direction (about y by 90 deg, then about z)
                qz = np.array([c, 0, 0, s_])
                qy = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])
                m.geom_quat[g] = quat_mul(qz, qy)
                sz = 0.006 + 1.5 * dd
                m.geom_size[g] = [sz * 1.3, sz, 0.0015]
                rgba[g] = [1.0, 0.55, 0.1, min(0.9, 0.3 + 60 * dd)]
            else:
                rgba[g, 3] = 0.0
        m.geom_rgba[:] = rgba
        self.mj.mj_forward(m, d)

    def render(self, cam, w=W, h=H):
        r = self.renderer(w, h)
        r.update_scene(self.data, camera=cam)
        return r.render()


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def free_cam(lookat, dist, az, el):
    import mujoco
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat
    c.distance, c.azimuth, c.elevation = dist, az, el
    return c


def load(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    ep = dict(np.load(folder / "episode.npz"))
    return meta, ep


def cams(ep, i, t=0.0):
    import bottle_pour_env as bp
    b = ep["bottle"][i][:3]
    look = 0.5 * (b + np.r_[bp.GLASS_XY, bp.TABLE_Z]) + [0, 0, 0.10]
    wide = free_cam(look, 0.85, 205.0 + 8.0 * np.sin(t * 0.1), -18.0)
    capc = free_cam(ep["cap"][i][:3] + [0, 0, 0.01], 0.26, float(os.environ.get("CAP_AZ", 20.0)), float(os.environ.get("CAP_EL", -12.0)))
    pour = free_cam(np.r_[bp.GLASS_XY, bp.TABLE_Z + 0.09], 0.40, 250.0, -12.0)
    grip = free_cam(b + [0, 0, 0.08], 0.34, float(os.environ.get("GRIP_AZ", -50.0)), float(os.environ.get("GRIP_EL", -15.0)))
    return dict(wide=wide, cap=capc, pour=pour, grip=grip)


METRICS = (("grip_N", "grip force (sum)", "{:.1f} N"), ("fingers", "", "{}"), ("slip_mm", "slip", "{:.1f} mm"),
           ("dent_mm", "wall dent", "{:.1f} mm"), ("cap_turns", "cap", "{:.2f} turns"),
           ("fill", "glass", "{:.0f} %"), ("spill", "spilled", "{:.0f} mL"), ("tip_pct", "fingertip-only", "{:.0f} %"))


def frame(scene, meta, ep, i, t_video=0.0, cam_main="wide"):
    from PIL import Image, ImageDraw
    scene.set(ep, i)
    cs = cams(ep, i, t_video)
    cap = meta["captions"][i] if i < len(meta["captions"]) else ""
    met = meta["metrics"][i] if i < len(meta["metrics"]) else {}
    im = Image.fromarray(scene.render(cs[cam_main]))
    focus = met.get("focus", "")
    if focus in cs and focus != cam_main:
        sub = Image.fromarray(scene.render(cs[focus], IW, IH))
        d2 = ImageDraw.Draw(sub)
        d2.rectangle([0, 0, IW, 26], fill=(0, 0, 0))
        d2.text((8, 4), {"cap": "close-up: cap twist", "pour": "close-up: pour", "grip": "close-up: bottle grip"}[focus],
                fill=(230, 230, 230), font=font(15))
        im.paste(sub, (W - IW - 12, H - IH - 64))
        ImageDraw.Draw(im).rectangle([W - IW - 14, H - IH - 66, W - 10, H - 62], outline=(255, 255, 255), width=2)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 46], fill=(14, 16, 20))
    d.text((16, 9), cap, fill=(255, 255, 255), font=font(22))
    # per-fingertip grip force (left hand) as bars, top left
    ff = met.get("tipF")
    if ff:
        d.rectangle([8, 54, 250, 54 + 26 + 22 * len(ff)], fill=(14, 16, 20))
        d.text((16, 58), "left fingertip force on bottle", fill=(200, 220, 255), font=font(14))
        tgt = met.get("tipT", [None] * len(ff))
        for k, (nm, f) in enumerate(zip(("thumb", "index", "middle", "ring"), ff)):
            y = 80 + 22 * k
            d.text((16, y), nm, fill=(220, 220, 220), font=font(14))
            w_ = int(min(1.0, f / 8.0) * 120)
            d.rectangle([80, y + 3, 80 + w_, y + 15], fill=(60, 200, 90) if f < bp_crush() * 0.8 else (240, 120, 30))
            if tgt[k] is not None:
                xt = 80 + int(min(1.0, tgt[k] / 8.0) * 120)
                d.line([xt, y, xt, y + 18], fill=(255, 255, 255), width=2)
            d.text((206, y), f"{f:.1f}", fill=(220, 220, 220), font=font(14))
    d.rectangle([0, H - 52, W, H], fill=(14, 16, 20))
    x = 16
    for k, lab, fmt in METRICS:
        if k not in met:
            continue
        txt = (f"{lab}: " if lab else "") + fmt.format(met[k])
        d.text((x, H - 40), txt, fill=(200, 220, 255) if k in ("fill", "grip_N") else (230, 230, 230), font=font(17))
        x += int(d.textlength(txt, font=font(17))) + 22
    d.rectangle([W - 330, 52, W - 8, 80], fill=(14, 16, 20))
    d.rectangle([W - 322, 59, W - 308, 73], fill=(40, 215, 75))
    d.text((W - 302, 56), "fingertip touch", fill=(230, 230, 230), font=font(14))
    d.rectangle([W - 182, 59, W - 168, 73], fill=(240, 40, 25))
    d.text((W - 162, 56), "knuckle / palm touch", fill=(230, 230, 230), font=font(14))
    return np.asarray(im)


def bp_crush():
    import bottle_pour_env as bp
    return bp.F_CRUSH


def card(lines, bg=(18, 20, 24)):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    y = 110
    for txt, size, col in lines:
        d.text(((W - d.textlength(txt, font=font(size))) // 2, y), txt, fill=col, font=font(size))
        y += int(size * 1.75)
    return np.asarray(im)


def intro(meta, fps=25):
    Wt, G, B = (255, 255, 255), (175, 178, 185), (120, 190, 255)
    im = card([("OPEN A WATER BOTTLE AND POUR A GLASS", 40, Wt),
               ("two Wuji Hand 2 hands, SuperDex physics + particle water (MuJoCo only draws it)", 22, G),
               ("", 12, G),
               ("Left hand: holds the bottle with its fingertips only. Grip force comes from touch:", 22, Wt),
               ("just enough not to slip, raised when the fingertips feel slip, never a crushing squeeze", 22, Wt),
               ("(a squeezed open bottle pushes water out).", 22, Wt),
               ("Right hand: twists the screw cap with thumb, index and middle fingertips,", 22, Wt),
               ("lets go, turns back and regrips, until the thread is free, then sets the cap down.", 22, Wt),
               ("Then the left hand pours until the glass reaches the target level.", 22, Wt),
               ("", 12, G),
               ("Green = fingertip touching, red = knuckle or palm touching. Orange patch = wall dent.", 20, B),
               ("Fingertip static friction is a Coulomb-limited model (mu x measured fingertip force) on top of SuperDex contact.", 18, G)])
    return [im] * int(fps * 6)


def outro(meta, last, fps=25):
    from PIL import Image
    info = meta.get("info", {})
    Wt, G, Y = (255, 255, 255), (175, 178, 185), (255, 205, 110)
    lines = [("Result of this episode (measured)", 30, Wt), ("", 10, G)]
    for txt in info.get("outro", []):
        lines.append((txt, 22, Wt))
    im = card(lines)
    small = Image.fromarray(last).resize((W // 2, H // 2))
    im2 = Image.fromarray(im)
    im2.paste(small, (W // 4, H - H // 2 - 20))
    return [np.asarray(im2)] * int(fps * 7)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["still", "video"])
    ap.add_argument("folder")
    ap.add_argument("--frac", type=float, default=0.9)
    ap.add_argument("--cam", default="wide")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    import imageio.v2 as imageio
    meta, ep = load(a.folder)
    scene = Scene(meta, ep)
    n = len(ep["bottle"])
    if a.cmd == "still":
        i = int(a.frac * (n - 1))
        f = frame(scene, meta, ep, i, cam_main=a.cam)
        out = Path(a.out) if a.out else Path(a.folder) / f"still_{a.cam}_{int(a.frac * 100):02d}.png"
        imageio.imwrite(out, f)
        print("saved", out)
        return
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wr = imageio.get_writer(out, fps=a.fps, quality=8, macro_block_size=8)
    rec_hz = 1.0 / (meta["every"] * 0.005)
    step = rec_hz / a.fps * a.speed
    k = 0
    for f in intro(meta, a.fps):
        wr.append_data(f)
        k += 1
    t = 0.0
    while t < n - 1:
        wr.append_data(frame(scene, meta, ep, int(t), t_video=t / rec_hz))
        t += step
        k += 1
        if k % 250 == 0:
            print(f"  frame {k}", flush=True)
    for f in outro(meta, frame(scene, meta, ep, n - 1), a.fps):
        wr.append_data(f)
        k += 1
    wr.close()
    print(f"saved {out} ({k} frames, {k / a.fps:.1f} s)")


if __name__ == "__main__":
    main()
