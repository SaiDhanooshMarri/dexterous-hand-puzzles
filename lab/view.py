# Concepts used: mirror rendering (poses from SuperDex, drawing in MuJoCo), screen-space ambient occlusion (Mittring 2007,
# simplified), bloom and a filmic tone curve as post-processing.
"""Draw the lab. Physics never needs this file.

    v = LabView(stations=5, task="cube", size=(1920, 1080))
    v.pose(i, q54, {"cube": (p, R)}); v.screen(i, image); img = v.shot(lookat, distance, azimuth, elevation)"""
from __future__ import annotations

import mujoco
import numpy as np
from PIL import Image

import room
from kin import CFG, R_quat, quat_R
from sensors import SPEC


def robot_parts(prefab):
    """Mesh assets once, geoms per station."""
    from bench_render import robot_meshes
    from mirror_render import convert_meshes
    A, links = [], {}
    for link, plist in convert_meshes(robot_meshes(prefab)).items():
        geoms = []
        for j, (stl, col) in enumerate(plist):
            A.append(f'<mesh name="m_{link}_{j}" file="{stl.as_posix()}" inertia="shell"/>')
            lum, sat = col[:3].mean(), np.ptp(col[:3])
            col = np.r_[np.maximum(col[:3], .085), 1]
            mat = "rb_rubber" if lum < .05 else "rb_metal" if sat < .06 and lum < .8 else "rb_paint"
            geoms.append(f'<geom type="mesh" mesh="m_{link}_{j}" rgba="{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} 1" material="{mat}" contype="0" conaffinity="0"/>')
        links[link.replace("bench_", "", 1)] = "".join(geoms)
    return "".join(A), links


LOOKS = {   # how the task objects are drawn; sizes as in tasks.py
    "cube": ('<material name="ob_cube" rgba="0.84 0.38 0.20 1" specular="0.35" shininess="0.5"/>',
             '<geom type="box" size=".025 .025 .025" material="ob_cube" contype="0" conaffinity="0"/>', (.058, .058)),
    "bottle": ('<material name="ob_pet" rgba="0.45 0.70 0.82 1" specular="0.9" shininess="0.9"/><material name="ob_label" rgba="0.92 0.90 0.84 1" specular="0.2"/>'
               '<material name="ob_cap" rgba="0.16 0.28 0.42 1" specular="0.4"/>',
               '<geom type="cylinder" size=".031 .085" material="ob_pet" contype="0" conaffinity="0"/><geom type="cylinder" size=".0313 .022" pos="0 0 -.045" material="ob_label" contype="0" conaffinity="0"/>'
               '<geom type="cylinder" size=".0145 .010" pos="0 0 .095" material="ob_cap" contype="0" conaffinity="0"/>', None),
    "block": None}


def _block():
    """Light block with a printed scale: rings every 10 mm, so that sliding is visible to people and cameras."""
    v = 'contype="0" conaffinity="0"'
    g = f'<geom type="box" size=".030 .030 .070" material="ob_block" {v}/>'
    for k in range(-6, 7):
        t = .0011 if k % 3 else .0022
        g += f'<geom type="box" size=".03015 .03015 {t}" pos="0 0 {k * .01}" material="{"ob_mark" if k % 3 else "ob_mark2"}" {v}/>'
    return ('<material name="ob_block" rgba="0.90 0.84 0.70 1" specular="0.25" shininess="0.4"/><material name="ob_mark" rgba="0.36 0.42 0.45 1" specular="0.1"/>'
            '<material name="ob_mark2" rgba="0.80 0.36 0.18 1" specular="0.1"/>', g, None)


LOOKS["block"] = _block()


class LabView:
    def __init__(self, stations=5, task="cube", size=(1920, 1080), looks=None, goals=None, shadow=8192):
        from arm_kin import Kin
        self.n, self.size = stations, size
        self.fkin = Kin(base_xyz=(0, 0, CFG["base_z"]))                     # only turns joint angles into link poses
        A, links = robot_parts(self.fkin.prefab)
        self.links = [l for l in links if l in self.fkin.link]
        mat, geom, field = (looks or LOOKS)[task]
        self.obj = task
        bodies, cams = [], ""
        for i in range(stations):
            for l in self.links:
                cam = ""
                if l == "right_link_01_wrist":
                    c = SPEC["wrist_camera"]
                    x, y, z = c["pos"]
                    cam = _camera(f"wrist{i}", c) + (                       # its housing and bracket, behind the lens
                        f'<geom type="box" size=".013 .010 .009" pos="{x} {y + .003:.4f} {z + .014:.4f}" material="lr_black" contype="0" conaffinity="0"/>'
                        f'<geom type="box" size=".006 .020 .003" pos="{x} {y - .020:.4f} {z + .020:.4f}" material="lr_alu" contype="0" conaffinity="0"/>')
                bodies.append(f'<body name="s{i}_{l}" mocap="true">{links[l]}{cam}</body>')
            bodies.append(f'<body name="s{i}_{task}" mocap="true">{geom}</body>')
            cams += _camera(f"head{i}", SPEC["head_camera"], room.offset(i, stations))
            if goals is not None and goals[i] is not None:
                o = room.offset(i, stations); w = field or (.09, .09)
                shape = f'type="box" size="{w[0] / 2} {w[1] / 2} .0004"' if field else 'type="cylinder" size=".045 .0004"'
                bodies.append(f'<geom {shape} pos="{goals[i][0]:.4f} {goals[i][1] + o[1]:.4f} {CFG["bench"]["top_z"] + .0003:.4f}" rgba=".40 .66 .68 1" contype="0" conaffinity="0"/>')
        w, h = max(size[0], 640), max(size[1], 480)
        xml = f"""<mujoco><compiler angle="radian"/><option/><statistic extent="6" center="1 0 1"/>
<visual><global offwidth="{w}" offheight="{h}"/><map znear="0.006" zfar="6" shadowclip="1.6" shadowscale="0.8"/><quality shadowsize="{shadow}" offsamples="8"/>
<headlight ambient="0.36 0.36 0.37" diffuse="0.10 0.10 0.10" specular="0 0 0"/></visual>
<asset>{room.assets(stations)}{A}{mat}</asset>
<worldbody>{room.lights(stations)}{room.world(stations)}{cams}{''.join(bodies)}</worldbody></mujoco>"""
        self.m = mujoco.MjModel.from_xml_string(xml)
        self.d = mujoco.MjData(self.m)
        self.mid = {self.m.body(b).name: self.m.body_mocapid[b] for b in range(self.m.nbody) if self.m.body_mocapid[b] >= 0}
        self.r, self.dirty, self.last = {}, set(), None

    def _renderer(self, w, h):
        if (w, h) not in self.r:
            self.r[w, h] = mujoco.Renderer(self.m, h, w, max_geom=20000)
        return self.r[w, h]

    def _put(self, name, p, R):
        k, q = self.mid[name], R_quat(R)
        self.d.mocap_pos[k], self.d.mocap_quat[k] = p, [q[3], q[0], q[1], q[2]]

    def pose(self, i, q, objects):
        o = room.offset(i, self.n)
        if self.last is None or not np.array_equal(self.last[0], q):        # stations in the same pose share the work
            self.last = np.array(q), self.fkin.fk(q, self.links)
        for l, (p, R) in self.last[1].items():
            self._put(f"s{i}_{l}", p + o, R)
        for n, x in objects.items():
            p, R = x if isinstance(x, tuple) else (np.asarray(x[:3], float), quat_R(np.asarray(x[3:7], float)))
            self._put(f"s{i}_{n}", p + o, R)

    def screen(self, i, img):
        """Put a picture on the wall screen of station i."""
        t = self.m.texture(f"lr_screen{i}").id
        h, w, a, c = self.m.tex_height[t], self.m.tex_width[t], self.m.tex_adr[t], self.m.tex_nchannel[t]
        px = np.asarray(img.convert("RGB").resize((w, h), Image.LANCZOS))
        self.m.tex_data[a:a + h * w * c] = px[..., :c].ravel()
        self.dirty.add(t)

    def shot(self, lookat=None, distance=2, azimuth=180, elevation=-15, size=None, cam=None, post=True, fovy=None, depth=False):
        w, h = size or self.size
        r = self._renderer(w, h)
        if self.dirty:
            for t in self.dirty:
                r._gl_context.make_current()
                mujoco.mjr_uploadTexture(self.m, r._mjr_context, t)
            self.dirty = set()
        if cam is None:
            cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, distance, azimuth, elevation
            self.m.vis.global_.fovy = fovy or 45
        mujoco.mj_forward(self.m, self.d)
        r.update_scene(self.d, camera=cam)
        img = r.render()
        if not (post or depth):
            return img
        r.enable_depth_rendering()
        z = r.render().copy()
        r.disable_depth_rendering()
        return (img, z) if depth else finish(img, z)


def _camera(name, s, off=(0, 0, 0)):
    p, l = np.array(s["pos"], float), np.array(s["look_at"], float)
    z = (p - l) / np.linalg.norm(p - l)
    up = np.array([0, 0, 1.0]) if name.startswith("head") else np.array([0, 1.0, 0])
    if name.startswith("head"):
        up = np.array([1.0, 0, 0])
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y, p = np.cross(z, x), p + np.asarray(off)
    f = lambda v: " ".join(f"{a:.4f}" for a in v)
    return f'<camera name="{name}" pos="{f(p)}" xyaxes="{f(x)} {f(y)}" fovy="{s["fovy_deg"]}"/>'


def finish(img, z, ao=.55):
    """Contact shading from the depth picture, a little bloom, a soft tone curve."""
    import cv2
    x, z = img.astype(np.float32) / 255, z.astype(np.float32)
    h, w = z.shape
    occ, lz = np.zeros_like(z, dtype=np.float32), np.clip(z, .05, 30)
    rng, mid = np.random.default_rng(0), np.median(lz)
    for rad in (.012, .030, .070):                                          # metres at 1080 p, sampled as shifted depth pictures
        for k in range(6):
            a = 2 * np.pi * (k + rng.random()) / 6
            px = rad * 1.2 * h / mid
            M = np.float32([[1, 0, px * np.cos(a)], [0, 1, px * np.sin(a)]])
            s = cv2.warpAffine(lz, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            M2 = np.float32([[1, 0, -px * np.cos(a)], [0, 1, -px * np.sin(a)]])
            s2 = cv2.warpAffine(lz, M2, (w, h), borderMode=cv2.BORDER_REPLICATE)
            near = (np.abs(lz - s) < rad * 3) & (np.abs(lz - s2) < rad * 3)        # edges of nearer things are no hollows
            occ += np.clip((lz - (s + s2) / 2) / rad, 0, 1) * near
    occ = cv2.bilateralFilter(np.clip(occ / 18 * 2.2, 0, 1), 7, .2, 5)
    x = x * (1 - ao * occ)[..., None]
    glow = cv2.GaussianBlur(np.clip(x - .86, 0, 1), (0, 0), h / 60)
    x = x + 1.1 * glow
    g = x.mean(2, keepdims=True)
    x = np.clip(g + (x - g) * 1.10, 0, 1.2)
    v = np.linspace(0, 1.2, 4096)                                           # tone curve as a table
    curve = np.clip(np.where(v < .8, v, .8 + .2 * np.tanh((v - .8) / .2)), 0, 1) ** .94
    return (curve * 255 + .5).astype(np.uint8)[(x * (4095 / 1.2)).astype(np.int32)]
