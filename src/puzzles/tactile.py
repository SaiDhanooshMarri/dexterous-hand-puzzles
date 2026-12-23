"""Vision-style tactile sensors (GelSight / DIGIT-like pressure images) for the Wuji Hand 2 fingertips.

The Wuji hand model has no sensor components. What SuperDex DOES give, once an actor has the
CONTACT_POINTS query registered, is its full contact manifold every step. Each `ContactPoint` has:

    actor_a, actor_b      the two actors (the queried pad can be either one)
    pos_a, pos_b          contact position on actor_a / approx. position on actor_b, world frame [m]
    normal                unit normal, world frame, pointing away from actor_b
    distance              signed separation [m] (negative = penetrating)
    force                 contact force ON actor_a FROM actor_b, world frame [N] (already
                          integrated over the sample's area)
    point_velocity_a/b    velocity of the contact point on each actor [m/s]
    int_weight            quadrature weight = surface area this sample represents [m^2]
    sample_index, element_index, parametric_coords   which surface sample / triangle it is

So the physics already gives a sampled pressure field on the pad (force per sample, area per
sample). This module turns it into what a camera-based tactile sensor would output:

  * a sensing patch on the palmar side of the pad, in the pad link's own frame
    (u = pad x, across the finger; v = pad z, along the finger towards the tip),
    sized from the pad collision mesh (vertices whose outward normal has y > 0.3),
  * an N x N image (default 8 x 8): every contact sample's NORMAL force is splatted into the
    grid with a Gaussian (sigma ~1.2 taxels), which plays the role of the elastomer spreading the
    load, so each image sums to the normal force on the patch [N]; `pressure_kpa` divides by the
    taxel area,
  * features: total normal force, centre of pressure (u, v) [mm], contact area (taxels above a
    threshold [mm^2], and the physics' own area: sum of int_weight of loaded samples), shear
    (tangential force in the patch plane, pad frame) [N], contact-shape moments (elongation and
    orientation of the pressure blob: a line contact vs a round blob), a slip flag (shear / normal
    above `slip_ratio`, or a fast-moving centre of pressure), and the ground-truth sliding speed
    (label only, needs with_velocity=True),
  * a GelSight-style surface-normal map `normal_map` (2, N, N): the touched surface's slope in u and
    v per taxel (from the per-sample contact normals), plus `normal_spread_deg` and a curvature
    estimate `curvature_radius_mm` / `curv_fit_r2` (linear fit of slope vs position: a cylinder of
    radius R gives ~R with a good fit, a flat face ~infinite, an edge a small R with a poor fit).

Cost: Python reads every loaded contact sample (~10-30 us each). With the 3 curled fingers
pressing on the palm, 5 pads x 100-300 samples costs ~10-30 ms per read; read once per control
step (not every physics step), or attach only the pads you need.

Limitations: this is a CONTACT-GEOMETRY tactile model, not an optical simulation of a gel. The
pad is a RIGID link, so the "imprint" is whatever overlap the contact solver allows (sub-mm), and
the Gaussian spread stands in for gel deformation. No lighting, markers, gel hysteresis or noise
model. See TACTILE_NOTES.md.

Usage:
    from tactile import attach_hand_tactile, tactile_panel
    hand_touch = attach_hand_tactile(env)           # env = GraspCarryEnv / FingertipSlideEnv
    ... env.step(...)
    imgs = hand_touch.read(dt=0.05)                 # (5, 8, 8) normal force per taxel [N]
    feats = hand_touch.features                     # list of 5 dicts
    panel = tactile_panel(imgs, feats)              # PIL image to paste into a render frame
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))
HAND_ASSET = "bots/hands/wuji_hand2_beta1/right/wuji_hand2_beta1_right.superdex_bot"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# fallback patches (u_min, u_max, v_min, v_max) [m] in the pad frame, measured from the meshes
DEFAULT_PATCH = {"thumb_pad": (-0.0093, 0.0092, -0.0295, -0.0048),
                 "index_finger_pad": (-0.0076, 0.0074, -0.0251, -0.0051)}


def _quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@lru_cache(maxsize=None)
def pad_patch(link_name: str, normal_min: float = 0.3):
    """Sensing patch (u_min, u_max, v_min, v_max) [m] of a Wuji pad link, from its collision mesh.

    The pad frame is the distal link frame: x across the finger, +y out of the palmar side (the
    nail is at -y), -z towards the fingertip. The patch is the (x, z) extent of the mesh vertices
    whose outward normal has a y component > normal_min, i.e. the palmar face incl. its roll-off.
    """
    try:
        import h5py
        from superdex.physics.paths import resolve_asset
        bot = Path(str(resolve_asset(HAND_ASSET)))
        links = {l["name"]: l for l in json.loads(bot.read_text())["links"]}
        link = next(l for n, l in links.items() if link_name.endswith(n))
        with h5py.File(bot.parent / link["shape"], "r") as f:
            v = np.asarray(f["mesh/coordinates"], float)
            c = np.asarray(f["mesh/connectivity"], int)
        p = v[c]
        fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        vn = np.zeros_like(v)
        for k in range(3):
            np.add.at(vn, c[:, k], fn)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
        m = vn[:, 1] > normal_min
        return float(v[m, 0].min()), float(v[m, 0].max()), float(v[m, 2].min()), float(v[m, 2].max())
    except Exception:                                   # no h5py / asset: use the measured numbers
        key = "thumb_pad" if "thumb" in link_name else "index_finger_pad"
        return DEFAULT_PATCH[key]


class TactileArray:
    """An N x N pressure-image sensor on one pad actor.

    Image layout: row 0 = the end of the patch nearest the DIP joint, last row = towards the
    fingertip; column 0 = pad -x. Values are normal force per taxel [N]."""

    def __init__(self, scene, actor, n=8, sigma_taxels=1.2, patch=None, ignore=(), area_threshold=0.02,
                 slip_speed=0.02, slip_ratio=0.6, with_velocity=False, name=None):
        import superdex.physics as sdp
        self.sdp, self.scene, self.actor = sdp, scene, actor
        self.name = name or actor.get_name().rsplit("/", 1)[-1]
        self.key = hash(actor.get_handle())
        self.n, self.sigma = int(n), float(sigma_taxels)
        self.patch = tuple(patch) if patch is not None else pad_patch(actor.get_name())
        u0, u1, v0, v1 = self.patch
        # v runs from the DIP end (v1, larger z) to the tip (v0); rows follow that order
        self.du, self.dv = (u1 - u0) / self.n, (v1 - v0) / self.n
        self.uc = u0 + (np.arange(self.n) + 0.5) * self.du                 # column centres
        self.vc = v1 - (np.arange(self.n) + 0.5) * self.dv                 # row centres (DIP -> tip)
        self.taxel_area = self.du * self.dv
        self.ignore = {hash(h) for h in ignore}
        self.area_threshold = float(area_threshold)        # N per taxel counted as "in contact"
        self.slip_speed = float(slip_speed)                # CoP speed [m/s] flagged as slip
        self.slip_ratio = float(slip_ratio)                # shear / normal flagged as (near) slip, ~ friction coef.
        self.with_velocity = bool(with_velocity)           # also read point velocities (ground-truth slip label; slower)
        for q in (sdp.QueryType.CONTACT_POINTS, sdp.QueryType.TOTAL_CONTACT_FORCE):
            try:
                actor.register_query(q)
            except sdp.Error:
                pass
        self.image = np.zeros((self.n, self.n))
        self.normal_map = np.zeros((2, self.n, self.n))   # surface gradient (u, v) per taxel, GelSight-like
        self.features = self._empty()
        self._prev_cop = None

    def _empty(self):
        return dict(normal=0.0, cop=np.zeros(2), area_taxel_mm2=0.0, area_physics_mm2=0.0, shear=np.zeros(2),
                    shear_mag=0.0, shear_ratio=0.0, normal_spread_deg=0.0, curvature_radius_mm=999.0, curv_fit_r2=0.0, elongation=1.0, angle_deg=0.0, slip=False, cop_speed=0.0, gt_slip_speed=0.0,
                    off_patch_force=0.0, n_points=0, used_fallback=False)

    # ------------------------------------------------------------------ raw contacts
    def contacts_local(self):
        """Contact samples on this pad, in the pad frame.

        Returns dict of arrays: pos (k,3) [m], n_out (k,3) outward pad normal, fn (k,) normal force
        pressing INTO the pad [N], ft (k,3) tangential force on the pad [N], area (k,) [m^2],
        depth (k,) penetration [m], slip (k,) tangential relative speed [m/s]."""
        try:
            pts = self.actor.get_contact_points_world()
            tf = self.actor.get_root_transform()
        except self.sdp.Error:
            pts = ()
        # plain-Python gather (np.asarray on each Real3 is ~10x slower), one numpy conversion at the end
        rows, sign = [], []
        key, ign, vel = self.key, self.ignore, self.with_velocity
        for p in pts:
            ka, kb = hash(p.actor_a), hash(p.actor_b)
            if ka == key and kb == key:
                continue
            pad_is_a = ka == key
            if (kb if pad_is_a else ka) in ign:
                continue
            # pad = a: `normal` points away from the object, i.e. into the pad, and `force` acts on the pad.
            # pad = b: `normal` is the pad's outward normal and the pad feels -force.
            f = p.force
            fx, fy, fz = f[0], f[1], f[2]
            if fx == 0.0 and fy == 0.0 and fz == 0.0:      # near-contact sample (positive gap), carries no load
                continue
            if vel:
                va, vb = p.point_velocity_a, p.point_velocity_b
                dv = (va[0] - vb[0], va[1] - vb[1], va[2] - vb[2])
            else:
                dv = (0.0, 0.0, 0.0)
            rows.append((*(p.pos_a if pad_is_a else p.pos_b), *p.normal, fx, fy, fz, *dv, p.int_weight, p.distance))
            sign.append(1.0 if pad_is_a else -1.0)
        if not rows:
            z = np.zeros((0, 3))
            return dict(pos=z, n_out=z, fn=np.zeros(0), ft=z, area=np.zeros(0), depth=np.zeros(0), slip=np.zeros(0))
        a = np.array(rows, float)
        s = np.array(sign)[:, None]
        a = np.concatenate([a[:, 0:3], -s * a[:, 3:6], s * a[:, 6:9], s * a[:, 9:12], a[:, 12:14]], 1)
        R, t = _quat_to_R(np.asarray(tf.rotation, float)), np.asarray(tf.translation, float)
        pos = (a[:, 0:3] - t) @ R                       # world -> pad frame (R^T (x - t))
        n_out, f_pad, dv = a[:, 3:6] @ R, a[:, 6:9] @ R, a[:, 9:12] @ R
        fn = -np.einsum("ij,ij->i", f_pad, n_out)       # pressing into the pad is positive
        ft = f_pad + fn[:, None] * n_out
        vt = dv - np.einsum("ij,ij->i", dv, n_out)[:, None] * n_out
        return dict(pos=pos, n_out=n_out, fn=fn, ft=ft, area=a[:, 12], depth=np.maximum(0.0, -a[:, 13]),
                    slip=np.linalg.norm(vt, axis=1))

    # ------------------------------------------------------------------ image + features
    def read(self, dt=None):
        """Update and return the N x N image [N per taxel]. dt [s] since the last read enables the
        CoP-velocity slip flag."""
        c = self.contacts_local()
        img = np.zeros((self.n, self.n))
        nmap = np.zeros((2, self.n, self.n))
        feats = self._empty()
        feats["n_points"] = len(c["fn"])
        on = c["n_out"][:, 1] > 0.0 if len(c["fn"]) else np.zeros(0, bool)   # palmar hemisphere = the "gel"
        fn = c["fn"].copy()
        if len(fn) and np.abs(fn).sum() < 1e-9:
            # no per-point forces reported: distribute the actor's total force by penetration x area
            try:
                ftot = float(np.linalg.norm(np.asarray(self.actor.get_contact_force_world(), float)))
            except self.sdp.Error:
                ftot = 0.0
            w = c["depth"] * c["area"]
            if w.sum() > 0:
                fn = ftot * w / w.sum()
                feats["used_fallback"] = True
        fn = np.maximum(fn, 0.0)
        feats["off_patch_force"] = float(fn[~on].sum()) if len(fn) else 0.0
        if on.any() and fn[on].sum() > 1e-6:
            u, v, f = c["pos"][on, 0], c["pos"][on, 2], fn[on]
            gu = (u[:, None] - self.uc[None, :]) / (self.sigma * self.du)          # (k, n)
            gv = (v[:, None] - self.vc[None, :]) / (self.sigma * self.dv)
            wu, wv = np.exp(-0.5 * gu ** 2), np.exp(-0.5 * gv ** 2)
            norm = wu.sum(1) * wv.sum(1)                                           # keep each splat's mass = f
            # samples far outside the patch would blow up the normalisation: clamp them to the border
            wu_c = np.exp(-0.5 * ((np.clip(u, self.uc[0], self.uc[-1])[:, None] - self.uc) / (self.sigma * self.du)) ** 2)
            wv_c = np.exp(-0.5 * ((np.clip(v, self.vc[-1], self.vc[0])[:, None] - self.vc) / (self.sigma * self.dv)) ** 2)
            bad = norm < 1e-3
            wu[bad], wv[bad] = wu_c[bad], wv_c[bad]
            norm = wu.sum(1) * wv.sum(1)
            img = np.einsum("k,kr,kc->rc", f / norm, wv, wu)
            # GelSight-style surface-normal map: force-weighted mean tilt of the touched surface per taxel.
            # The object's surface normal (seen from the pad) is -n_out; its u / v components are the
            # surface gradients a photometric-stereo gel sensor reconstructs.
            sn = -c["n_out"][on]
            for ch, comp in enumerate((sn[:, 0], sn[:, 2])):
                num = np.einsum("k,kr,kc->rc", f * comp / norm, wv, wu)
                nmap[ch] = np.where(img > 1e-4, num / np.maximum(img, 1e-12), 0.0)
            F = f.sum()
            cop = np.array([(f * u).sum(), (f * v).sum()]) / F
            feats["normal"] = float(F)
            feats["cop"] = cop * 1000                                               # mm, pad frame (u=x, v=z)
            feats["area_taxel_mm2"] = float((img > self.area_threshold).sum() * self.taxel_area * 1e6)
            feats["area_physics_mm2"] = float(c["area"][on][f > 1e-4].sum() * 1e6)
            st = c["ft"][on].sum(0)
            feats["shear"] = np.array([st[0], st[2]])
            feats["shear_mag"] = float(np.linalg.norm(st))
            feats["shear_ratio"] = feats["shear_mag"] / max(F, 1e-6)
            feats["slip"] = feats["shear_ratio"] > self.slip_ratio
            # second moments of the raw sample distribution: line contacts are elongated
            d = np.stack([u, v], 1) - cop
            C = (f[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0) / F
            ev, evec = np.linalg.eigh(C)
            eps = 0.3e-3 ** 2                         # ~sample spacing: a perfect line gives a finite ratio
            feats["elongation"] = float(np.sqrt((max(ev[1], 0) + eps) / (max(ev[0], 0) + eps)))
            feats["angle_deg"] = float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180)   # 0 = across the finger
            feats["std_mm"] = np.sqrt(np.maximum(ev, 0)) * 1000                    # minor / major spread
            mu, mv = (f * sn[:, 0]).sum() / F, (f * sn[:, 2]).sum() / F
            feats["normal_spread_deg"] = float(np.degrees(np.arcsin(np.clip(np.sqrt(
                (f * ((sn[:, 0] - mu) ** 2 + (sn[:, 2] - mv) ** 2)).sum() / F), 0, 1))))
            # curvature: fit the surface slope (normal's u, v components) as a linear function of position.
            # Cylinder of radius R: slope = offset / R across its axis; flat: 0; edge: a step (poor linear fit).
            X = np.c_[d, np.ones(len(f))] * np.sqrt(f)[:, None]
            Y = sn[:, [0, 2]] * np.sqrt(f)[:, None]
            A, *_ = np.linalg.lstsq(X, Y, rcond=None)
            k = float(np.linalg.svd(A[:2], compute_uv=False)[0])          # 1/m, largest principal curvature
            res = Y - X @ A
            tot = (sn[:, [0, 2]] - (f[:, None] * sn[:, [0, 2]]).sum(0) / F) * np.sqrt(f)[:, None]
            feats["curvature_radius_mm"] = float(min(1000.0 / max(k, 1e-9), 999.0))
            sst = float((tot ** 2).sum())
            feats["curv_fit_r2"] = float(1 - (res ** 2).sum() / sst) if sst > 1e-8 else 0.0   # 0 = nothing to fit (flat)
            feats["gt_slip_speed"] = float((c["slip"][on] * f).sum() / F)
            if self._prev_cop is not None and dt:
                feats["cop_speed"] = float(np.linalg.norm(cop - self._prev_cop) / dt)
                feats["slip"] = feats["slip"] or feats["cop_speed"] > self.slip_speed
            self._prev_cop = cop
        else:
            self._prev_cop = None
        self.image, self.normal_map, self.features = img, nmap, feats
        return img

    @property
    def pressure_kpa(self):
        return self.image / self.taxel_area / 1000.0


class HandTactile:
    """Tactile arrays on the 5 fingertip pads. `read()` returns a (5, N, N) stack."""

    def __init__(self, scene, pad_actors, n=8, **kw):
        self.arrays = [TactileArray(scene, a, n=n, name=f, **kw) for f, a in zip(FINGERS, pad_actors)]

    def read(self, dt=None):
        return np.stack([a.read(dt) for a in self.arrays])

    @property
    def images(self):
        return np.stack([a.image for a in self.arrays])

    @property
    def features(self):
        return [a.features for a in self.arrays]

    def feature_vector(self):
        """Compact per-finger features for an observation: (5, 7) = normal, CoP u/v [cm], area [cm^2],
        shear u/v, slip flag."""
        out = np.zeros((5, 7))
        for i, f in enumerate(self.features):
            out[i] = [f["normal"], f["cop"][0] / 10, f["cop"][1] / 10, f["area_taxel_mm2"] / 100,
                      f["shear"][0], f["shear"][1], float(f["slip"])]
        return out


def attach_hand_tactile(env, n=8, **kw):
    """Attach arrays to the 5 fingertip pads of a GraspCarryEnv / FingertipSlideEnv (uses env.pads,
    ordered thumb, index, middle, ring, pinky, palm; the palm is skipped)."""
    return HandTactile(env.scene, env.pads[:5], n=n, **kw)


# ---------------------------------------------------------------------- visualiser
def _colormap(x):
    """x in [0,1] -> RGB uint8, an 'inferno'-like ramp without matplotlib."""
    stops = np.array([[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66],
                      [245, 125, 21], [250, 193, 39], [252, 255, 164]], float)
    t = np.clip(x, 0, 1) * (len(stops) - 1)
    i = np.minimum(t.astype(int), len(stops) - 2)
    w = (t - i)[..., None]
    return (stops[i] * (1 - w) + stops[i + 1] * w).astype(np.uint8)


def tactile_image(img, scale=16, vmax=None, cop=None, patch=None):
    """One N x N image -> PIL RGB heat map (nearest-neighbour upscaled), optional CoP dot."""
    from PIL import Image, ImageDraw
    vmax = vmax or max(float(img.max()), 1e-6)
    rgb = _colormap(img / vmax)
    im = Image.fromarray(rgb).resize((img.shape[1] * scale, img.shape[0] * scale), Image.NEAREST)
    if cop is not None and patch is not None and np.any(cop):
        u0, u1, v0, v1 = patch
        x = (cop[0] / 1000 - u0) / (u1 - u0) * im.width
        y = (v1 - cop[1] / 1000) / (v1 - v0) * im.height
        d = ImageDraw.Draw(im)
        d.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(0, 255, 120), width=2)
    return im


def tactile_panel(images, features=None, scale=12, vmax=None, labels=FINGERS, patches=None):
    """(5, N, N) images -> one small PIL panel (5 heat maps side by side, labels and force)."""
    from PIL import Image, ImageDraw
    images = np.asarray(images)
    k, n = images.shape[0], images.shape[1]
    vmax = vmax or max(float(images.max()), 0.05)
    w, pad, top, bot = n * scale, 4, 14, 14
    panel = Image.new("RGB", (k * (w + pad) + pad, top + w + bot), (20, 20, 24))
    d = ImageDraw.Draw(panel)
    for i in range(k):
        f = features[i] if features else None
        im = tactile_image(images[i], scale, vmax, f["cop"] if f else None, patches[i] if patches else None)
        x = pad + i * (w + pad)
        panel.paste(im, (x, top))
        d.text((x, 1), labels[i][:6], fill=(230, 230, 230))
        if f:
            d.text((x, top + w + 1), f"{f['normal']:.2f}N" + (" SLIP" if f["slip"] else ""),
                   fill=(255, 90, 90) if f["slip"] else (200, 200, 200))
    return panel


def paste_panel(frame, panel, corner="br", margin=8):
    """Paste a panel into a render frame (PIL image or HxWx3 uint8 array); returns the same type."""
    from PIL import Image
    is_arr = isinstance(frame, np.ndarray)
    fr = Image.fromarray(frame) if is_arr else frame.copy()
    x = fr.width - panel.width - margin if "r" in corner else margin
    y = fr.height - panel.height - margin if "b" in corner else margin
    fr.paste(panel, (x, y))
    return np.asarray(fr) if is_arr else fr
