# Concepts used: mirror rendering (physics in SuperDex, drawing in MuJoCo); picture-in-picture close-ups.
"""Video + stills for the whiteboard task (write, erase, rewrite). Physics is SuperDex (whiteboard_env.py); every
few physics steps the poses of both hands' links, the marker, the eraser and the ink state are recorded, and MuJoCo
only draws them (mirror rendering, as in render_two_hand_wipe.py).

Ink: a pool of thin capsules lying on the board surface (no collision), one per ink dot, joined to the previous dot
when they belong to the same stroke; alpha follows the erase state of the dot.
Fingertip links touching the marker / eraser are tinted green, knuckle or palm links touching them red.

  python render_whiteboard.py still render_cache/whiteboard_probe --frac 0.9 --out x.png
  python render_whiteboard.py video render_cache/whiteboard_full --out ../videos/whiteboard_write_erase.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

W, H = 1280, 720
IW, IH = 416, 312                     # close-up inset
TOUCH = 0.3
INK_OLD = (0.08, 0.09, 0.12)          # black marker (the word already on the board)
INK_NEW = (0.05, 0.22, 0.75)          # blue marker (the one the robot holds)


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


def quat_str(R):
    from whiteboard_env import mat_to_quat
    q = mat_to_quat(R)
    return f"{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}"


def build_xml(meta, n_ink):
    import whiteboard_env as we
    from mirror_render import convert_meshes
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
    TZ = we.TABLE_Z
    bw, bh, bt = we.BW / 2, we.BH / 2, we.BT / 2
    fr = 0.016                                                     # aluminium frame width
    q_b = quat_str(we.RB)
    # board body: origin on the surface centre, z = out of the surface
    ink = "".join(f'<geom name="ink{i}" type="capsule" size="0.0028 0.0001" pos="0 0 -1" rgba="0 0 0 0" material="ink"/>'
                  for i in range(n_ink))
    frame = (f'<geom type="box" size="{bw + fr} {fr / 2} 0.009" pos="0 {bh + fr / 2} -0.004" material="alu"/>'
             f'<geom type="box" size="{bw + fr} {fr / 2} 0.009" pos="0 {-bh - fr / 2} -0.004" material="alu"/>'
             f'<geom type="box" size="{fr / 2} {bh} 0.009" pos="{bw + fr / 2} 0 -0.004" material="alu"/>'
             f'<geom type="box" size="{fr / 2} {bh} 0.009" pos="{-bw - fr / 2} 0 -0.004" material="alu"/>')
    # pen tray under the bottom edge, sticking out of the surface (board z)
    ty = -bh - fr - 0.006
    tray = (f'<geom type="box" size="{bw * 0.9} 0.006 0.024" pos="0 {ty} 0.016" material="alu"/>'
            f'<geom type="box" size="{bw * 0.9} 0.0015 0.007" pos="0 {ty + 0.006} 0.038" material="alu"/>')
    spare = ""
    for k, (col, du) in enumerate((((0.80, 0.12, 0.10, 1), -0.16), ((0.10, 0.55, 0.22, 1), -0.11))):
        spare += (f'<geom type="capsule" size="0.0085 0.055" pos="{du} {ty + 0.012} 0.028" euler="0 1.5708 0" rgba="0.95 0.95 0.95 1" material="plastic"/>'
                  f'<geom type="cylinder" size="0.0093 0.017" pos="{du + 0.052} {ty + 0.012} 0.028" euler="0 1.5708 0" rgba="{" ".join(map(str, col))}" material="plastic"/>')
    board = (f'<body name="board" pos="{" ".join(map(str, we.B_O))}" quat="{q_b}">'
             f'<geom type="box" size="{bw} {bh} {bt}" pos="0 0 {-bt}" material="whiteboard"/>'
             f'<geom type="box" size="{bw + fr} {bh + fr} 0.004" pos="0 0 {-2 * bt - 0.004}" rgba="0.3 0.3 0.32 1"/>'
             f'{frame}{tray}{spare}{ink}</body>')
    # easel: two back legs from the board's back to the table and a foot bar
    back_top = we.B_O + we.V_AX * 0.10 - we.N_AX * 0.03
    legs = ""
    for y in (-0.20, 0.20):
        a = back_top + np.array([0, y, 0])
        b = np.array([a[0] + 0.22, y, TZ])
        legs += f'<geom type="capsule" size="0.008" fromto="{a[0]:.4f} {a[1]:.4f} {a[2]:.4f} {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}" material="alu"/>'
    bot = we.B_BOTTOM - we.N_AX * 0.02
    legs += (f'<geom type="box" size="0.03 0.30 0.006" pos="{bot[0]:.4f} 0 {TZ + 0.006}" material="alu"/>'
             f'<geom type="capsule" size="0.007" fromto="{bot[0]:.4f} -0.22 {TZ + 0.01} {bot[0]:.4f} -0.22 {bot[2]:.4f}" material="alu"/>'
             f'<geom type="capsule" size="0.007" fromto="{bot[0]:.4f} 0.22 {TZ + 0.01} {bot[0]:.4f} 0.22 {bot[2]:.4f}" material="alu"/>')
    # marker (origin at the nib tip, +z towards the cap end)
    marker = ('<body name="marker" mocap="true">'
              '<geom type="cylinder" size="0.0023 0.003" pos="0 0 0.003" rgba="0.10 0.20 0.65 1"/>'
              '<geom type="cylinder" size="0.0045 0.004" pos="0 0 0.009" rgba="0.92 0.92 0.92 1" material="plastic"/>'
              '<geom type="cylinder" size="0.0068 0.0025" pos="0 0 0.0145" rgba="0.92 0.92 0.92 1" material="plastic"/>'
              '<geom type="cylinder" size="0.0085 0.0415" pos="0 0 0.0585" rgba="0.96 0.96 0.96 1" material="plastic"/>'
              '<geom type="cylinder" size="0.00855 0.014" pos="0 0 0.060" rgba="0.12 0.30 0.80 1" material="plastic"/>'
              '<geom type="cylinder" size="0.0093 0.016" pos="0 0 0.116" rgba="0.08 0.22 0.70 1" material="plastic"/>'
              '<geom type="cylinder" size="0.0075 0.0015" pos="0 0 0.1335" rgba="0.08 0.22 0.70 1" material="plastic"/>'
              '<geom type="box" size="0.0022 0.0015 0.012" pos="0.0098 0 0.118" rgba="0.08 0.22 0.70 1" material="plastic"/>'
              '</body>')
    # eraser (origin at the felt face centre, x = length, z up), the same profile as the physics mesh
    L2 = we.ER_L / 2
    hl, hw, h2 = we.ER_HANDLE[0] / 2, we.ER_HANDLE[1] / 2, we.ER_HANDLE[2]
    h1 = we.ER_BASE_H
    eraser = ('<body name="eraser" mocap="true">'
              f'<geom type="box" size="{L2} {we.ER_W / 2} {we.ER_FELT_Z / 2}" pos="0 0 {we.ER_FELT_Z / 2}" material="felt"/>'
              f'<geom type="box" size="{L2} {we.ER_W / 2} {(h1 - we.ER_FELT_Z) / 2}" pos="0 0 {(h1 + we.ER_FELT_Z) / 2}" material="eraserbody"/>'
              f'<geom type="box" size="{L2 * 0.98} {we.ER_W / 2 * 0.96} 0.0004" pos="0 0 {h1}" material="eraserbody"/>'
              f'<geom type="box" size="{hl} {hw} {(h2 - 0.003 - h1) / 2}" pos="0 0 {(h2 - 0.003 + h1) / 2}" material="grip"/>'
              f'<geom type="box" size="{hl - 0.003} {hw - 0.003} 0.0015" pos="0 0 {h2 - 0.0015}" material="grip"/>'
              f'<geom type="box" size="{L2 * 0.6} 0.0035 0.0003" pos="0 {we.ER_W / 2 * 0.72} {h1 + 0.0003}" rgba="0.95 0.95 0.95 1"/>'
              f'<geom type="box" size="{L2 * 0.6} 0.0035 0.0003" pos="0 {-we.ER_W / 2 * 0.72} {h1 + 0.0003}" rgba="0.95 0.95 0.95 1"/>'
              '</body>')
    cx, cy = we.CUP_XY
    cup = (f'<geom type="cylinder" size="0.032 {we.CUP_H / 2}" pos="{cx} {cy} {TZ + we.CUP_H / 2}" material="cup"/>'
           f'<geom type="cylinder" size="0.027 0.0006" pos="{cx} {cy} {TZ + we.CUP_H + 0.0003}" rgba="0.10 0.10 0.12 1"/>')
    xml = f"""
<mujoco model="whiteboard">
  <compiler angle="radian"/>
  <visual>
    <global offwidth="{W}" offheight="{H}"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.32 0.32 0.32" diffuse="0.30 0.30 0.30" specular="0.05 0.05 0.05"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.86 0.88 0.90" rgb2="0.97 0.97 0.98" width="256" height="1536"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.56 0.50 0.44" rgb2="0.52 0.46 0.40" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="10 10" reflectance="0.04"/>
    <texture name="wood" type="2d" builtin="gradient" rgb1="0.62 0.45 0.30" rgb2="0.50 0.35 0.22" width="256" height="256"/>
    <material name="table" texture="wood" specular="0.25" shininess="0.5"/>
    <material name="wall" rgba="0.90 0.89 0.86 1" specular="0.05"/>
    <material name="whiteboard" rgba="0.985 0.985 0.98 1" specular="0.9" shininess="0.95" reflectance="0.04"/>
    <material name="alu" rgba="0.74 0.76 0.79 1" specular="0.9" shininess="0.8"/>
    <material name="plastic" specular="0.5" shininess="0.6"/>
    <material name="felt" rgba="0.22 0.22 0.24 1" specular="0.02" shininess="0.05"/>
    <material name="eraserbody" rgba="0.13 0.33 0.70 1" specular="0.4" shininess="0.5"/>
    <material name="grip" rgba="0.16 0.17 0.19 1" specular="0.2" shininess="0.3"/>
    <material name="cup" rgba="0.18 0.32 0.42 1" specular="0.6" shininess="0.7"/>
    <material name="robot" specular="0.5" shininess="0.6"/>
    <material name="ink" specular="0.6" shininess="0.8"/>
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
    {board}{legs}{cup}
    {marker}{eraser}
    {''.join(bodies)}
  </worldbody>
</mujoco>"""
    return xml


class Scene:
    def __init__(self, meta, ep):
        import mujoco
        from fingertip_slide_env import hand_link_class
        self.mj = mujoco
        n_ink = max(1, len(ep["ink_u"]))
        self.model = mujoco.MjModel.from_xml_string(build_xml(meta, n_ink))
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
        self.ink0 = m.geom("ink0").id
        self.n_ink = n_ink
        self.renderers = {}
        # ink geometry is fixed per dot: position / orientation / length set once
        u, v, link = ep["ink_u"], ep["ink_v"], ep["ink_link"]
        kind = ep["ink_kind"]
        for i in range(len(u)):
            g = self.ink0 + i
            if link[i]:
                a, b = np.array([u[i - 1], v[i - 1]]), np.array([u[i], v[i]])
            else:
                a = b = np.array([u[i], v[i]])
            c = 0.5 * (a + b)
            d = b - a
            L = float(np.linalg.norm(d))
            ang = np.arctan2(d[1], d[0]) if L > 1e-9 else 0.0
            r = 0.0028
            m.geom_pos[g] = [c[0], c[1], 0.00035 - r]
            # capsule axis = local z: turn it into the board plane along d (rotate about y by 90 deg, then about z)
            qz = np.array([np.cos(ang / 2), 0, 0, np.sin(ang / 2)])
            qy = np.array([np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])
            m.geom_quat[g] = quat_mul(qz, qy)
            m.geom_size[g] = [r, max(1e-5, L / 2), 0]
            col = INK_OLD if kind[i] == 0 else INK_NEW
            self.rgba0[g] = [*col, 0.0]

    def renderer(self, w, h):
        if (w, h) not in self.renderers:
            self.renderers[w, h] = self.mj.Renderer(self.model, h, w)
        return self.renderers[w, h]

    def set(self, ep, i):
        d = self.data
        for side in ("L", "R"):
            for j, n in enumerate(self.names[side]):
                k = self.mocap[f"wuji{side}_{n}"]
                d.mocap_pos[k], d.mocap_quat[k] = ep[side + "pos"][i, j], mjq(ep[side + "quat"][i, j])
        for nm in ("marker", "eraser"):
            p = ep[nm][i]
            d.mocap_pos[self.mocap[nm]], d.mocap_quat[self.mocap[nm]] = p[:3], mjq(p[3:])
        rgba = self.rgba0.copy()
        for side in ("L", "R"):
            f = ep[side + "force"][i]
            for j, (c, finger) in enumerate(self.cls[side]):
                if f[j] > TOUCH:
                    col = [0.15, 0.85, 0.30, 1] if c == "tip" else [0.95, 0.15, 0.10, 1]
                    for g in self.geoms[side][j]:
                        rgba[g] = col
        n = int(ep["ink_n"][i])
        a = ep["ink_alpha"][i, :n].astype(float)
        rgba[self.ink0:self.ink0 + n, 3] = np.clip(a * 1.15 - 0.05, 0, 1) ** 0.8
        self.model.geom_rgba[:] = rgba
        self.mj.mj_forward(self.model, self.data)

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


def wide_cam(t=0.0):
    import whiteboard_env as we
    look = we.B_O + np.array([-0.16, 0.0, -0.06])
    return free_cam(look, 0.95, 8.0 + 6.0 * np.sin(t * 0.08), -14.0)


def close_cam(target, az=-35.0, el=-8.0, dist=0.20):
    return free_cam(np.asarray(target, float), dist, az, el)


def frame(scene, meta, ep, i, t_video=0.0):
    from PIL import Image, ImageDraw
    import whiteboard_env as we
    scene.set(ep, i)
    im = Image.fromarray(scene.render(wide_cam(t_video)))
    cap = meta["captions"][i] if i < len(meta["captions"]) else ""
    met = meta["metrics"][i] if i < len(meta["metrics"]) else {}
    focus = met.get("focus", "pen")
    if focus in ("pen", "eraser"):
        if focus == "pen":
            tgt = ep["marker"][i][:3]
            title = "close-up: marker nib"
        else:
            tgt = ep["eraser"][i][:3]
            title = "close-up: eraser"
        uvw = we.board_uv(tgt)
        look = we.board_pt(uvw[0], uvw[1], 0.0) + we.N_AX * 0.03 if uvw[2] < 0.08 else tgt
        sub = Image.fromarray(scene.render(close_cam(look, az=-28 if focus == "pen" else 28, el=-12, dist=0.24 if focus == "pen" else 0.32), IW, IH))
        d2 = ImageDraw.Draw(sub)
        d2.rectangle([0, 0, IW, 26], fill=(0, 0, 0))
        d2.text((8, 4), title, fill=(230, 230, 230), font=font(15))
        im.paste(sub, (W - IW - 12, H - IH - 64))
        ImageDraw.Draw(im).rectangle([W - IW - 14, H - IH - 66, W - 10, H - 62], outline=(255, 255, 255), width=2)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 46], fill=(14, 16, 20))
    d.text((16, 9), cap, fill=(255, 255, 255), font=font(22))
    # live metrics bar
    d.rectangle([0, H - 52, W, H], fill=(14, 16, 20))
    x = 16
    for k, lab, fmt in (("pen_F", "nib force", "{:.2f} N"), ("er_F", "eraser force", "{:.1f} N"),
                        ("erased", "old word erased", "{:.0f} %"), ("written", "new word written", "{:.0f} %"),
                        ("slip", "marker slip in grip", "{:.1f} mm"), ("purity", "fingertip-only contact", "{:.0f} %")):
        if k in ("pen_F", "er_F"):
            val = float(ep[k][i])
        elif k in met:
            val = float(met[k])
        else:
            continue
        txt = f"{lab}: " + fmt.format(val)
        d.text((x, H - 40), txt, fill=(200, 220, 255) if k in ("pen_F", "written") else (230, 230, 230), font=font(17))
        x += int(d.textlength(txt, font=font(17))) + 26
    # legend
    d.rectangle([W - 330, 52, W - 8, 80], fill=(14, 16, 20))
    d.rectangle([W - 322, 59, W - 308, 73], fill=(40, 215, 75))
    d.text((W - 302, 56), "fingertip touch", fill=(230, 230, 230), font=font(14))
    d.rectangle([W - 182, 59, W - 168, 73], fill=(240, 40, 25))
    d.text((W - 162, 56), "knuckle / palm touch", fill=(230, 230, 230), font=font(14))
    return np.asarray(im)


def card(lines, bg=(18, 20, 24)):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    y = 120
    for txt, size, col in lines:
        d.text(((W - d.textlength(txt, font=font(size))) // 2, y), txt, fill=col, font=font(size))
        y += int(size * 1.75)
    return np.asarray(im)


def intro(meta, fps=25):
    Wt, G, B = (255, 255, 255), (175, 178, 185), (120, 190, 255)
    im = card([("WHITEBOARD: ERASE AND REWRITE", 40, Wt),
               ("two Wuji Hand 2 hands, SuperDex physics (MuJoCo only draws it)", 22, G),
               ("", 12, G),
               ("Left hand: picks up a board eraser by its grip with the fingertips,", 22, Wt),
               ("presses the felt flat on the board (force + flatness control) and rubs the old word off.", 22, Wt),
               ("Right hand: takes a marker from the pen holder with a fingertip tripod grasp", 22, Wt),
               ("(thumb, index, middle), turns it to the board and writes a new word,", 22, Wt),
               ("keeping the nib force steady with a PI loop on the measured contact force.", 22, Wt),
               ("", 12, G),
               ("Green = a fingertip touching the object, red = a knuckle or palm touching it.", 20, B),
               ("Ink is laid where the nib presses; it fades under the pressed, sliding felt.", 20, B)])
    return [im] * int(fps * 6)


def outro(meta, last, fps=25):
    from PIL import Image
    info = meta.get("info", {})
    Wt, G, Y = (255, 255, 255), (175, 178, 185), (255, 205, 110)
    lines = [("Result of this episode (scripted controller, measured)", 30, Wt), ("", 10, G)]
    if info:
        lines += [(f"old word erased: {100 * info.get('erased', 0):.0f} % in {info.get('erase_t', 0):.1f} s,  "
                   f"eraser force {info.get('er_F_mean', 0):.1f} +- {info.get('er_F_std', 0):.1f} N", 22, Wt),
                  (f"new word: {100 * info.get('coverage', 0):.0f} % of the letter paths inked,  ink {info.get('ink_err_mm', 0):.1f} mm "
                   f"from the path (mean),  {info.get('breaks', 0)} line breaks", 22, Wt),
                  (f"nib force {info.get('pen_F_mean', 0):.2f} +- {info.get('pen_F_std', 0):.2f} N,  writing time "
                   f"{info.get('write_t', 0):.0f} s", 22, Wt),
                  (f"marker creep in the grip {info.get('mk_slip_mm', 0):.0f} mm / {info.get('mk_rot_deg', 0):.0f} deg,  "
                   f"eraser {info.get('er_slip_mm', 0):.0f} mm / {info.get('er_rot_deg', 0):.0f} deg", 22, G),
                  (f"knuckle or palm on the object: marker {100 * info.get('mk_bad', 0):.0f} % of held steps, "
                   f"eraser {100 * info.get('er_bad', 0):.0f} %", 22, Y)]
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
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    import imageio.v2 as imageio
    meta, ep = load(a.folder)
    scene = Scene(meta, ep)
    n = len(ep["ink_n"])
    if a.cmd == "still":
        i = int(a.frac * (n - 1))
        f = frame(scene, meta, ep, i)
        out = Path(a.out) if a.out else Path(a.folder) / f"still_{int(a.frac * 100):02d}.png"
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
    for f in outro(meta, frame(scene, meta, ep, n - 1), a.fps):
        wr.append_data(f)
        k += 1
    wr.close()
    print(f"saved {out} ({k} frames, {k / a.fps:.1f} s)")


if __name__ == "__main__":
    main()
