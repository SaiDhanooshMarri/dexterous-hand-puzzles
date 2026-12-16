# Concepts used: mirror rendering (physics in SuperDex, drawing in MuJoCo); textured keycap legends via per-key UV meshes;
# a live screen texture re-uploaded every frame; picture-in-picture close-ups.
"""Video, stills and the head-camera image for the laptop typing task (laptop_typing_env.py).

Physics is SuperDex; MuJoCo only draws the recorded poses. Each keycap is a small box mesh whose top face carries
its own legend texture (letters printed on the keys, so the camera can read them). The screen is a texture that is
redrawn from the text buffer every frame: an e-mail being composed.

  python render_laptop.py still render_cache/laptop_type --frac 0.6 --out x.png
  python render_laptop.py video render_cache/laptop_type --out ../videos/laptop_typing_email.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

W, H = 1280, 720
TEX_DIR = HERE / "render_cache" / "laptop_tex"
SCR_W, SCR_H = 1024, 640
LEGEND_FONT = "DejaVuSans-Bold.ttf"                 # printed on the keycaps (matplotlib ships DejaVu, free licence)
CAP_RGB = (34, 35, 38)
TOUCH = 0.3
HEAD_CAM = dict(pos=np.array([0.22, 0.0, 1.28]), look=np.array([0.42, 0.0, 0.77]), fovy=38.0)


def mpl_font(name, size):
    from PIL import ImageFont
    import matplotlib
    p = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / name
    return ImageFont.truetype(str(p), size)


def ui_font(n, bold=False):
    return mpl_font("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", n)


def mjq(q):
    return [q[3], q[0], q[1], q[2]]


def quat_str(R):
    from two_hand_wipe_env import mat_to_quat
    q = mat_to_quat(R)
    return f"{q[3]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f}"


# ---------------------------------------------------------------- textures
def legend_png(k, px_per_m=8000):
    """Keycap top texture: dark cap, white legend (letters upper-left aligned like many laptop keyboards would be
    centred here for readability)."""
    from PIL import Image, ImageDraw
    w, d = int(round(k["w"] * px_per_m)), int(round(k["d"] * px_per_m))
    im = Image.new("RGB", (w, d), CAP_RGB)
    dr = ImageDraw.Draw(im)
    lab = k["label"]
    if lab:
        size = int(d * (0.50 if len(lab) == 1 else 0.30))
        f = mpl_font(LEGEND_FONT, size)
        bb = dr.textbbox((0, 0), lab, font=f)
        dr.text(((w - (bb[2] - bb[0])) / 2 - bb[0], (d - (bb[3] - bb[1])) / 2 - bb[1]), lab, fill=(236, 236, 236), font=f)
    out = TEX_DIR / f"key_{k['name']}.png"
    im.save(out)
    return out


def uv_box_mesh(hx, hy, hz):
    """Box with 24 vertices: the top face (+z) maps the whole texture (u along +x, v along +y), the other faces map a
    corner pixel (the cap colour)."""
    V, T, F = [], [], []
    faces = [((0, 0, 1), [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)])]
    corners = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    for ax in range(3):
        for sgn in (-1, 1):
            if ax == 2 and sgn == 1:
                continue
            pts = corners[corners[:, ax] * sgn > 0]
            c = pts.mean(0)
            # order the 4 points around the face normal
            n = np.zeros(3)
            n[ax] = sgn
            a = pts - c
            e1 = a[0] / np.linalg.norm(a[0])
            e2 = np.cross(n, e1)
            ang = np.arctan2(a @ e2, a @ e1)
            pts = pts[np.argsort(ang)]
            b = len(V)
            V += [tuple(p) for p in pts]
            T += [(0.01, 0.01)] * 4
            F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    b = len(V)
    for x, y in faces[0][1]:
        V.append((x, y, hz))
        T.append((0.5 + x / (2 * hx), 0.5 - y / (2 * hy)))
    F += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    return np.array(V), np.array(T), np.array(F)


def mesh_xml(name, V, T, F):
    return (f'<mesh name="{name}" vertex="{" ".join(f"{x:.6f}" for x in V.ravel())}" '
            f'texcoord="{" ".join(f"{x:.4f}" for x in T.ravel())}" face="{" ".join(str(int(x)) for x in F.ravel())}" inertia="shell"/>')


# ---------------------------------------------------------------- scene
def cam_xyaxes(pos, look):
    f = np.asarray(look, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return r, u, f


def build_xml(meta, lap_xy, lap_yaw, with_hands=True):
    import laptop_typing_env as lt
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    assets, bodies = [], []
    if with_hands:
        from mirror_render import convert_meshes
        meshes = {}
        for side in ("L", "R"):
            for n in meta[side]["names"]:
                meshes[f"wuji{side}_{n}"] = Path(meta[side]["meshes"][n])
        parts = convert_meshes(meshes)
        for link, plist in parts.items():
            geoms = []
            for j, (stl, col) in enumerate(plist):
                mname = f"m_{link}_{j}"
                assets.append(f'<mesh name="{mname}" file="{stl.as_posix()}" inertia="shell"/>')
                geoms.append(f'<geom type="mesh" mesh="{mname}" rgba="{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} 1" material="robot"/>')
            bodies.append(f'<body name="{link}" mocap="true">{"".join(geoms)}</body>')
    TZ = lt.TABLE_Z
    KO, RK = lt.kb_frame(np.asarray(lap_xy), lap_yaw)
    qk = quat_str(RK)
    # keys: one mocap body per key, origin at the released cap centre
    keys = []
    z_rest = TZ + lt.DECK[2] + lt.CAP_GAP + lt.CAP_T / 2
    for k in lt.KEYS:
        png = legend_png(k)
        V, T, F = uv_box_mesh(k["w"] / 2, k["d"] / 2, lt.CAP_T / 2)
        assets.append(mesh_xml(f"keym_{k['name']}", V, T, F))
        assets.append(f'<texture name="kt_{k["name"]}" type="2d" file="{png.as_posix()}"/>')
        assets.append(f'<material name="km_{k["name"]}" texture="kt_{k["name"]}" specular="0.25" shininess="0.35"/>')
        p = KO + RK @ np.array([k["u"], k["v"], 0.0])
        keys.append(f'<body name="key_{k["name"]}" mocap="true" pos="{p[0]:.5f} {p[1]:.5f} {z_rest:.5f}" quat="{qk}">'
                    f'<geom type="mesh" mesh="keym_{k["name"]}" material="km_{k["name"]}"/></body>')
    # screen mesh (texture updated every frame)
    sw, sh = 0.270, 0.170
    V, T, F = uv_box_mesh(sw / 2, sh / 2, 0.0006)
    assets.append(mesh_xml("screenm", V, T, F))
    assets.append(f'<texture name="screen" type="2d" builtin="flat" rgb1="0.05 0.05 0.06" width="{SCR_W}" height="{SCR_H}"/>')
    assets.append('<material name="screen" texture="screen" emission="0.85" specular="0.3" shininess="0.9"/>')
    # deck, lid
    dc = np.r_[lap_xy, TZ + lt.DECK[2] / 2]
    a = lt.LID_OPEN
    hinge = np.r_[lap_xy, TZ + lt.DECK[2]] + RK @ np.array([0.0, lt.DECK[1] / 2, 0.0])
    lid_dir = RK @ np.array([0.0, -np.cos(a), np.sin(a)])
    lid_n = RK @ np.array([0.0, -np.sin(a), -np.cos(a)])
    R_lid = np.column_stack([RK[:, 0], lid_dir, lid_n])
    lid_c = hinge + lid_dir * lt.LID[1] / 2 - lid_n * lt.LID[2] / 2
    kb_well = KO + RK @ np.array([0.0, 0.0, 0.0])
    laptop = (f'<body name="deck" pos="{dc[0]:.5f} {dc[1]:.5f} {dc[2]:.5f}" quat="{qk}">'
              f'<geom type="box" size="{lt.DECK[0] / 2} {lt.DECK[1] / 2} {lt.DECK[2] / 2}" material="alu"/>'
              f'<geom type="box" size="0.06 0.035 0.0002" pos="0 {-lt.DECK[1] / 2 + 0.045} {lt.DECK[2] / 2}" rgba="0.62 0.63 0.66 1" material="trackpad"/>'
              f'<geom type="box" size="0.140 0.052 0.0002" pos="0 {lt.KB_V} {lt.DECK[2] / 2}" rgba="0.66 0.67 0.69 1"/>'
              f'<geom type="cylinder" size="0.006 0.135" pos="0 {lt.DECK[1] / 2} {lt.DECK[2] / 2}" euler="0 1.5708 0" material="alu"/>'
              f'</body>'
              f'<body name="lid" pos="{lid_c[0]:.5f} {lid_c[1]:.5f} {lid_c[2]:.5f}" quat="{quat_str(R_lid)}">'
              f'<geom type="box" size="{lt.LID[0] / 2} {lt.LID[1] / 2} {lt.LID[2] / 2}" material="alu"/>'
              f'<geom type="box" size="{lt.LID[0] / 2 - 0.004} {lt.LID[1] / 2 - 0.004} 0.0004" pos="0 0 {lt.LID[2] / 2}" rgba="0.04 0.04 0.05 1"/>'
              f'<geom type="mesh" mesh="screenm" material="screen" pos="0 0.006 {lt.LID[2] / 2 + 0.0006}"/>'
              f'</body>')
    del kb_well
    hc = HEAD_CAM
    r, u, _ = cam_xyaxes(hc["pos"], hc["look"])
    # close-up camera of the keyboard from the front-left, and a straight-on screen camera
    scr_c = lid_c + lid_n * 0.004 + lid_dir * 0.006
    sc_pos = scr_c + lid_n * 0.30
    r2, u2, _ = cam_xyaxes(sc_pos, scr_c)
    xml = f"""
<mujoco model="laptop">
  <compiler angle="radian"/>
  <visual>
    <global offwidth="{W}" offheight="{max(H, 960)}"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.30 0.30 0.30" diffuse="0.30 0.30 0.30" specular="0.05 0.05 0.05"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.86 0.88 0.90" rgb2="0.97 0.97 0.98" width="256" height="1536"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.56 0.50 0.44" rgb2="0.52 0.46 0.40" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="10 10" reflectance="0.04"/>
    <texture name="wood" type="2d" builtin="gradient" rgb1="0.80 0.66 0.50" rgb2="0.72 0.57 0.42" width="256" height="256"/>
    <material name="table" texture="wood" specular="0.25" shininess="0.5"/>
    <material name="wall" rgba="0.90 0.89 0.86 1" specular="0.05"/>
    <material name="alu" rgba="0.78 0.79 0.81 1" specular="0.8" shininess="0.7"/>
    <material name="trackpad" specular="0.6" shininess="0.8"/>
    <material name="robot" specular="0.5" shininess="0.6"/>
    <material name="mug" rgba="0.85 0.30 0.20 1" specular="0.5" shininess="0.6"/>
    {''.join(assets)}
  </asset>
  <worldbody>
    <light pos="0.0 -0.9 2.4" dir="0.35 0.45 -1" diffuse="0.50 0.50 0.48" castshadow="true"/>
    <light pos="-0.4 0.9 2.2" dir="0.4 -0.4 -1" diffuse="0.28 0.28 0.30" castshadow="false"/>
    <light pos="-0.8 0.0 1.6" dir="1 0 -0.4" diffuse="0.22 0.22 0.22" castshadow="false"/>
    <camera name="head" pos="{hc['pos'][0]} {hc['pos'][1]} {hc['pos'][2]}" xyaxes="{r[0]:.6f} {r[1]:.6f} {r[2]:.6f} {u[0]:.6f} {u[1]:.6f} {u[2]:.6f}" fovy="{hc['fovy']}"/>
    <camera name="screen" pos="{sc_pos[0]:.5f} {sc_pos[1]:.5f} {sc_pos[2]:.5f}" xyaxes="{r2[0]:.6f} {r2[1]:.6f} {r2[2]:.6f} {u2[0]:.6f} {u2[1]:.6f} {u2[2]:.6f}" fovy="38"/>
    <geom type="plane" size="5 5 0.1" material="floor"/>
    <geom type="box" pos="1.45 0 1.5" size="0.02 3 1.5" material="wall"/>
    <geom type="box" pos="0.45 0 {TZ - 0.02}" size="0.48 0.62 0.02" material="table"/>
    <geom type="box" pos="0.45 0 {(TZ - 0.04) / 2}" size="0.42 0.56 {(TZ - 0.04) / 2}" rgba="0.33 0.24 0.16 1"/>
    <geom type="cylinder" pos="0.50 0.33 {TZ + 0.05}" size="0.04 0.05" material="mug"/>
    <geom type="box" pos="0.42 -0.34 {TZ + 0.006}" size="0.10 0.075 0.006" euler="0 0 0.3" rgba="0.95 0.95 0.93 1"/>
    {laptop}
    {''.join(keys)}
    {''.join(bodies)}
  </worldbody>
</mujoco>"""
    return xml, dict(screen_cam=(sc_pos, scr_c))


class Scene:
    def __init__(self, meta, lap_xy, lap_yaw, with_hands=True):
        import mujoco
        import laptop_typing_env as lt
        from fingertip_slide_env import hand_link_class
        self.mj = mujoco
        xml, self.extra = build_xml(meta, lap_xy, lap_yaw, with_hands)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.mocap = {m.body(i).name: m.body_mocapid[i] for i in range(m.nbody) if m.body_mocapid[i] >= 0}
        self.with_hands = with_hands
        self.geoms, self.cls, self.names = {}, {}, {}
        if with_hands:
            self.names = {s: meta[s]["names"] for s in ("L", "R")}
            for side in ("L", "R"):
                self.geoms[side], self.cls[side] = [], []
                for n in meta[side]["names"]:
                    b = m.body(f"wuji{side}_{n}")
                    self.geoms[side].append(list(range(b.geomadr[0], b.geomadr[0] + b.geomnum[0])))
                    self.cls[side].append(hand_link_class(n))
        self.rgba0 = m.geom_rgba.copy()
        self.key_ids = [self.mocap[f"key_{k['name']}"] for k in lt.KEYS]
        self.key_pos0 = np.array([self.data.mocap_pos[i].copy() for i in self.key_ids])
        mujoco.mj_forward(m, self.data)
        self.key_pos0 = np.array([m.body_pos[m.body(f"key_{k['name']}").id].copy() for k in lt.KEYS])
        self.renderers = {}
        self.tex_id = m.texture("screen").id
        self.text_shown = None

    def renderer(self, w, h):
        if (w, h) not in self.renderers:
            self.renderers[w, h] = self.mj.Renderer(self.model, h, w)
            self.text_shown = None
        return self.renderers[w, h]

    def set_screen(self, text, t=0.0):
        """Draw the e-mail window into the screen texture and upload it to every renderer's GL context."""
        key = (text, int(t * 2) % 2)
        if key == self.text_shown:
            return
        img = screen_image(text, cursor=key[1] == 0)
        m = self.model
        adr = m.tex_adr[self.tex_id]
        n = SCR_W * SCR_H * 3
        m.tex_data[adr:adr + n] = np.asarray(img, np.uint8)[::-1].reshape(-1) if FLIP_SCREEN else np.asarray(img, np.uint8).reshape(-1)
        for r in self.renderers.values():
            self.mj.mjr_uploadTexture(m, r._mjr_context, self.tex_id)
        self.text_shown = key

    def set(self, ep, meta, i):
        d = self.data
        if self.with_hands:
            for side in ("L", "R"):
                for j, n in enumerate(self.names[side]):
                    k = self.mocap[f"wuji{side}_{n}"]
                    d.mocap_pos[k], d.mocap_quat[k] = ep[side + "pos"][i, j], mjq(ep[side + "quat"][i, j])
        tr = ep["travel"][i]
        for j, mid in enumerate(self.key_ids):
            d.mocap_pos[mid] = self.key_pos0[j] - np.array([0, 0, max(0.0, float(tr[j]))])
        rgba = self.rgba0.copy()
        if self.with_hands:
            for side in ("L", "R"):
                f = ep[side + "force"][i]
                for j, (c, finger) in enumerate(self.cls[side]):
                    if f[j] > TOUCH:
                        col = [0.15, 0.85, 0.30, 1] if c == "tip" else [0.95, 0.15, 0.10, 1]
                        for g in self.geoms[side][j]:
                            rgba[g] = col
        self.model.geom_rgba[:] = rgba
        self.mj.mj_forward(self.model, self.data)

    def render(self, cam, w=W, h=H):
        r = self.renderer(w, h)
        if self.text_shown is None and hasattr(self, "_text"):
            self.set_screen(*self._text)
        r.update_scene(self.data, camera=cam)
        return r.render()


FLIP_SCREEN = False


def screen_image(text, cursor=True):
    """An e-mail compose window (own drawing)."""
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (SCR_W, SCR_H), (238, 240, 244))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, SCR_W, 56], fill=(36, 84, 160))
    d.text((24, 12), "New message", fill=(255, 255, 255), font=ui_font(28, True))
    d.text((24, 74), "To:", fill=(110, 110, 120), font=ui_font(26))
    d.text((110, 74), "team@lab.example", fill=(30, 30, 40), font=ui_font(26))
    d.line([24, 116, SCR_W - 24, 116], fill=(200, 202, 208), width=2)
    d.text((24, 128), "Subject:", fill=(110, 110, 120), font=ui_font(26))
    d.text((150, 128), "typed by a robot hand", fill=(30, 30, 40), font=ui_font(26))
    d.line([24, 170, SCR_W - 24, 170], fill=(200, 202, 208), width=2)
    f = ui_font(40)
    x0, y, lh = 28, 192, 54
    lines, cur = [], ""
    for ch in text:
        if ch == "\n":
            lines.append(cur)
            cur = ""
            continue
        if d.textlength(cur + ch, font=f) > SCR_W - 2 * x0:
            sp = cur.rfind(" ")
            if sp > 0:
                lines.append(cur[:sp])
                cur = cur[sp + 1:] + ch
            else:
                lines.append(cur)
                cur = ch
        else:
            cur += ch
    lines.append(cur)
    for j, ln in enumerate(lines):
        d.text((x0, y + j * lh), ln, fill=(20, 20, 28), font=f)
    if cursor:
        cx = x0 + d.textlength(lines[-1], font=f) + 3
        cy = y + (len(lines) - 1) * lh
        d.rectangle([cx, cy + 4, cx + 3, cy + 46], fill=(36, 84, 160))
    d.rectangle([SCR_W - 170, SCR_H - 70, SCR_W - 30, SCR_H - 24], fill=(36, 84, 160))
    d.text((SCR_W - 132, SCR_H - 62), "Send", fill=(255, 255, 255), font=ui_font(26, True))
    return im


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


# ---------------------------------------------------------------- video frame
def frame(scene, meta, ep, i, t_video=0.0):
    from PIL import Image, ImageDraw
    import laptop_typing_env as lt
    scene.set(ep, meta, i)
    text = meta["texts"][i] if i < len(meta["texts"]) else ""
    scene._text = (text, t_video)
    look = np.r_[np.asarray(meta["lap_xy"]) + [0.02, 0.0], lt.TABLE_Z + 0.08]
    wide = free_cam(look, 0.78, 28.0 + 6.0 * np.sin(t_video * 0.07), -32.0)
    if os.environ.get("LT_TOPCAM"):
        wide = free_cam(np.r_[np.asarray(meta["lap_xy"]) + [0.03, 0.0], lt.TABLE_Z + 0.02], 0.42, 0.0, -88.0)
    scene.renderer(W, H)
    scene.set_screen(text, t_video)
    im = Image.fromarray(scene.render(wide))
    # close-up of the striking fingertip
    IW, IH = 430, 300
    foc = ep["focus"][i]
    if not np.all(np.isfinite(foc)):
        foc = np.r_[lt.kb_frame(np.asarray(meta["lap_xy"]), meta["lap_yaw"])[0]]
    scene.renderer(IW, IH)
    scene.set_screen(text, t_video)
    sub = Image.fromarray(scene.render(free_cam(foc + [0, 0, -0.005], 0.17, 180.0 + 65.0, -22.0), IW, IH))
    d2 = ImageDraw.Draw(sub)
    d2.rectangle([0, 0, IW, 24], fill=(0, 0, 0))
    d2.text((8, 3), "close-up: fingertip on the key", fill=(230, 230, 230), font=ui_font(15))
    im.paste(sub, (W - IW - 12, H - IH - 62))
    d = ImageDraw.Draw(im)
    d.rectangle([W - IW - 14, H - IH - 64, W - 10, H - 60], outline=(255, 255, 255), width=2)
    # screen camera (straight on), top right
    SW, SH = 430, 250
    scene.renderer(SW, SH)
    scene.set_screen(text, t_video)
    cam = scene.mj.MjvCamera()
    cam.type = scene.mj.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = scene.model.camera("screen").id
    sim = Image.fromarray(scene.render(cam, SW, SH))
    d3 = ImageDraw.Draw(sim)
    d3.rectangle([0, 0, SW, 24], fill=(0, 0, 0))
    d3.text((8, 3), "laptop screen", fill=(230, 230, 230), font=ui_font(15))
    im.paste(sim, (W - SW - 12, 56))
    d.rectangle([W - SW - 14, 54, W - 10, 56 + SH + 2], outline=(255, 255, 255), width=2)
    cap = meta["captions"][i] if i < len(meta["captions"]) else ""
    met = meta["metrics"][i] if i < len(meta["metrics"]) else {}
    d.rectangle([0, 0, W, 46], fill=(14, 16, 20))
    d.text((16, 9), cap, fill=(255, 255, 255), font=ui_font(22))
    d.rectangle([0, H - 52, W, H], fill=(14, 16, 20))
    x = 16
    for k, lab, fmt in (("chars", "characters", "{:.0f}"), ("cer", "char. errors", "{:.0f} %"), ("wpm", "speed", "{:.0f} wpm"),
                        ("wrong", "wrong keys", "{:.0f}"), ("missed", "missed", "{:.0f}"), ("tip_only", "fingertip-only contact", "{:.0f} %")):
        if k not in met:
            continue
        txt = f"{lab}: " + fmt.format(float(met[k]))
        d.text((x, H - 40), txt, fill=(200, 220, 255) if k in ("chars", "wpm") else (230, 230, 230), font=ui_font(17))
        x += int(d.textlength(txt, font=ui_font(17))) + 26
    d.rectangle([12, 54, 330, 80], fill=(14, 16, 20))
    d.rectangle([20, 61, 34, 75], fill=(40, 215, 75))
    d.text((40, 58), "fingertip touch", fill=(230, 230, 230), font=ui_font(14))
    d.rectangle([160, 61, 174, 75], fill=(240, 40, 25))
    d.text((180, 58), "knuckle / palm touch", fill=(230, 230, 230), font=ui_font(14))
    return np.asarray(im)


def card(lines, bg=(18, 20, 24)):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    y = 90
    for txt, size, col in lines:
        d.text(((W - d.textlength(txt, font=ui_font(size))) // 2, y), txt, fill=col, font=ui_font(size))
        y += int(size * 1.7)
    return np.asarray(im)


def intro(meta, fps=25):
    Wt, G, B = (255, 255, 255), (175, 178, 185), (120, 190, 255)
    info = meta.get("info", {})
    instr = info.get("instruction", "")
    lines = [("TYPING AN E-MAIL ON A LAPTOP", 40, Wt),
             ("two Wuji Hand 2 hands, SuperDex physics (MuJoCo only draws it)", 21, G), ("", 10, G)]
    if instr:
        lines.append((f"instruction: {instr}", 22, (255, 205, 110)))
    lines += [("1. The head camera looks at the keyboard. Key caps are segmented in the image and the letters printed", 20, Wt),
              ("    on them are read by template matching; a keyboard-layout fit checks the labels.", 20, Wt),
              ("2. Each character goes to a finger by touch-typing zones. The fingertip is servoed over the detected key", 20, Wt),
              ("    centre, the hand presses straight down, and the click is felt: the fingertip sinks with the key under load.", 20, Wt),
              ("3. The keys are sprung (2 mm travel, switch at 1.2 mm). The screen shows what the keyboard registered;", 20, Wt),
              ("    if a key did not register, the hand presses it again (counted as a retry).", 20, Wt),
              ("", 10, G),
              ("Green = a fingertip touching a key, red = a knuckle or the palm touching the laptop.", 19, B),
              ("Scripted language-to-skill interface and controller: no trained policy, no VLA.", 19, B)]
    return [card(lines)] * int(fps * 7)


def detection_card(folder, fps=25):
    """The head-camera image with the detected keys drawn on it (saved by laptop_perception.py)."""
    from PIL import Image, ImageDraw
    p = Path(folder) / "detection.png"
    if not p.exists():
        return []
    det = Image.open(p).convert("RGB")
    det.thumbnail((W - 40, H - 120))
    im = Image.new("RGB", (W, H), (18, 20, 24))
    im.paste(det, ((W - det.width) // 2, 70))
    d = ImageDraw.Draw(im)
    rep = json.loads((Path(folder) / "detection.json").read_text())["report"]
    d.text((20, 18), "What the head camera sees: detected keys (box) and the letter read on each", fill=(255, 255, 255), font=ui_font(24))
    d.text((20, H - 44), (f"{rep['n_blobs']} key caps found, labels correct {rep['label_acc'] * 100:.0f} % "
                          f"(template reading alone {rep['ocr_acc'] * 100:.0f} %), key-centre error {rep['err_mean_mm']:.1f} mm mean, "
                          f"{rep['err_max_mm']:.1f} mm max"), fill=(255, 205, 110), font=ui_font(20))
    return [np.asarray(im)] * int(fps * 6)


def outro(meta, last, fps=25):
    from PIL import Image
    info = meta.get("info", {})
    Wt, G, Y = (255, 255, 255), (175, 178, 185), (255, 205, 110)
    lines = [("Result of this episode (scripted controller, measured)", 30, Wt), ("", 8, G)]
    if info:
        typed = info.get("typed", "").replace("\n", " / ")
        lines += [(f'target: "{info.get("target", "")}"', 21, G), (f'typed:  "{typed}"', 21, Wt),
                  (f"character error rate {100 * info.get('cer', 0):.1f} %,  {info.get('wpm', 0):.1f} words per minute,  "
                   f"wrong keys {info.get('wrong', 0)},  missed {info.get('missed', 0)}", 22, Wt),
                  (f"fingertip-only contact {100 * info.get('tip_only', 0):.1f} % of contact steps,  key positions from the camera "
                   f"({'detected' if info.get('src') == 'det' else 'ground truth'})", 20, Y)]
    im = card(lines)
    small = Image.fromarray(last).resize((W // 2, H // 2))
    im2 = Image.fromarray(im)
    im2.paste(small, (W // 4, H - H // 2 - 16))
    return [np.asarray(im2)] * int(fps * 7)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["still", "video"])
    ap.add_argument("folder")
    ap.add_argument("--frac", type=float, default=0.6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    import imageio.v2 as imageio
    meta, ep = load(a.folder)
    scene = Scene(meta, meta["lap_xy"], meta["lap_yaw"])
    n = len(ep["t"])
    if a.cmd == "still":
        i = int(a.frac * (n - 1))
        f = frame(scene, meta, ep, i, t_video=float(ep["t"][i]))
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
    for f in intro(meta, a.fps) + detection_card(a.folder, a.fps):
        wr.append_data(f)
        k += 1
    t = 0.0
    while t < n - 1:
        wr.append_data(frame(scene, meta, ep, int(t), t_video=t / rec_hz))
        t += step
        k += 1
        if k % 250 == 0:
            print(f"frame {k} ({t / (n - 1) * 100:.0f} %)", flush=True)
    for f in outro(meta, frame(scene, meta, ep, n - 1, t_video=(n - 1) / rec_hz), a.fps):
        wr.append_data(f)
        k += 1
    wr.close()
    print(f"saved {out} ({k} frames, {k / a.fps:.1f} s)")


if __name__ == "__main__":
    main()
