# Concepts used: pressure images from contact samples (own tactile.py), photometric-stereo style shading and marker
# motion of camera-based tactile sensors (Yuan et al. 2017, GelSight), contact force from joint torque (Haddadin et al. 2017).
"""The senses of a station. All numbers come from config/sensors.json.

A Channel turns a clean physical value into what the device would report: sampled at its own rate, scaled by a gain
error, shifted by a bias, with noise, steps, limits and a delay. The gel image is an approximation: it is drawn from the
contact points of a rigid pad, there is no soft body and no light transport in the simulation."""
from __future__ import annotations

import json

import numpy as np

from kin import FINGERS, HERE, quat_R

SPEC = {k: v for k, v in json.loads((HERE / "config" / "sensors.json").read_text(encoding="utf-8")).items() if k != "about"}
PHYSICAL = ("fingertip_force", "tactile_grid", "gel_camera", "joint_position", "joint_torque")
PATCH = {"thumb": (-.0093, .0092, -.0295, -.0048), "finger": (-.0076, .0074, -.0251, -.0051)}       # soft pad: x range, z range [m]


def patch(f):
    return PATCH["thumb" if f == "thumb" else "finger"]


class Channel:
    def __init__(self, name, shape, rng, dt, noise=None, bias=None):
        s = SPEC[name]
        self.s, self.rng, self.shape = s, rng, shape
        self.every = max(1, int(round(1 / (s["rate_hz"] * dt))))
        self.lag = int(round(s["delay_s"] / dt))
        self.noise = s["noise"] if noise is None else noise
        self.gain = 1 + rng.uniform(-1, 1, shape) * s["gain_error"]
        self.bias = rng.normal(0, 1, shape) * (s["bias"] if bias is None else bias)
        self.buf, self.out, self.log = [], np.zeros(shape), None

    def due(self, k):
        return k % self.every == 0

    def push(self, k, clean):
        v = clean * self.gain + self.bias + self.rng.normal(0, 1, self.shape) * self.noise
        q = self.s.get("quantum")
        if q:
            v = np.round(v / q) * q
        v = np.clip(v, *self.s["range"])
        self.buf.append((k + self.lag, v))
        if self.log is not None:                           # full-rate log for studies: (arrival step, reading)
            self.log.append((k + self.lag, v.astype(np.float32)))

    def read(self, k):
        while self.buf and self.buf[0][0] <= k:
            self.out = self.buf.pop(0)[1]
        return self.out


def pad_contacts(actor, mirror):
    """Loaded contact samples of one pad in the pad frame: columns u, v [m], normal force, shear u, shear v [N], slip speed [m/s]."""
    key, rows = hash(actor.get_handle()), []
    for p in actor.get_contact_points_world():
        f = p.force
        if f[0] == 0.0 and f[1] == 0.0 and f[2] == 0.0:
            continue
        a = hash(p.actor_a) == key
        if a and hash(p.actor_b) == key:
            continue
        s = 1.0 if a else -1.0
        x, n, va, vb = p.pos_a if a else p.pos_b, p.normal, p.point_velocity_a, p.point_velocity_b
        rows.append((x[0], x[1], x[2], n[0], n[1], n[2], s * f[0], s * f[1], s * f[2], va[0] - vb[0], va[1] - vb[1], va[2] - vb[2], s))
    if not rows:
        return np.zeros((0, 6), np.float32)
    c, tf = np.array(rows, float), actor.get_root_transform()
    R, t = quat_R(np.asarray(tf.rotation, float)), np.asarray(tf.translation, float)
    x, n, f, v = (c[:, :3] - t) @ R, (-c[:, 12:13] * c[:, 3:6]) @ R, c[:, 6:9] @ R, c[:, 9:12] @ R
    if mirror:                                             # left pads are mirror images: their soft side is -y
        for m in (x, n, f, v):
            m[:, 1] *= -1
    fn = -(f * n).sum(1)
    ft, vt = f + fn[:, None] * n, v - (v * n).sum(1)[:, None] * n
    on = (n[:, 1] > 0) & (fn > 0)
    return np.c_[x[on, 0], x[on, 2], fn[on], ft[on, 0], ft[on, 2], np.linalg.norm(vt[on], axis=1)].astype(np.float32)


def _splat(c, w, f, nu, nv, sig):
    """Spread weights w of the samples onto an nv x nu grid over the pad (row 0 = towards the hand), sums are kept."""
    u0, u1, v0, v1 = patch(f)
    uc, vc = u0 + (np.arange(nu) + .5) * (u1 - u0) / nu, v1 - (np.arange(nv) + .5) * (v1 - v0) / nv
    gu = np.exp(-.5 * ((np.clip(c[:, 0], u0, u1)[:, None] - uc) / sig) ** 2)
    gv = np.exp(-.5 * ((np.clip(c[:, 1], v0, v1)[:, None] - vc) / sig) ** 2)
    gu /= gu.sum(1, keepdims=True); gv /= gv.sum(1, keepdims=True)
    return np.einsum("k,kr,kc->rc", w, gv, gu)


def taxels(c, f):
    s = SPEC["tactile_grid"]
    n, (u0, u1, v0, v1) = s["taxels"], patch(f)
    return _splat(c, c[:, 2], f, n, n, s["spread_taxels"] * (u1 - u0) / n) if len(c) else np.zeros((n, n))


def gel_markers(c, f):
    """What the gel camera measures at every printed marker (rows, cols, 3): sideways shift u, v in image pixels, which
    follows the local shear stress, and the depth of the dent in mm, which follows the local pressure."""
    s = SPEC["gel_camera"]; g = s["gel"]
    nu, nv = s["markers"]
    if not len(c):
        return np.zeros((nv, nu, 3))
    u0, u1, v0, v1 = patch(f)
    area, px = (u1 - u0) * (v1 - v0) / (nu * nv), s["pixels"][0] / (u1 - u0)
    k = lambda w, spread: _splat(c, w, f, nu, nv, spread / 1000) / area / 1000                    # kPa at the markers
    drag = g["shear_mm_per_kpa"] / 1000 * px
    dent = g["max_depth_mm"] * np.tanh(k(c[:, 2], g["spread_mm"]) * g["depth_per_kpa_mm"] / g["max_depth_mm"])
    return np.stack([k(c[:, 3], g["shear_spread_mm"]) * drag, -k(c[:, 4], g["shear_spread_mm"]) * drag, dent], -1)


def gel_image(c, f, markers=None, rng=None):
    """The picture of the camera behind the soft pad: three coloured lights shade the dent, black dots show the drag."""
    s = SPEC["gel_camera"]; g = s["gel"]
    nu, nv = s["pixels"]
    u0, u1, v0, v1 = patch(f)
    depth = np.zeros((nv, nu))
    if len(c):
        kpa = _splat(c, c[:, 2], f, nu, nv, g["spread_mm"] / 1000) / ((u1 - u0) * (v1 - v0) / (nu * nv)) / 1000
        depth = g["max_depth_mm"] * np.tanh(kpa * g["depth_per_kpa_mm"] / g["max_depth_mm"])
    mm = (u1 - u0) * 1000 / nu
    gy, gx = np.gradient(depth, mm)
    n = np.dstack([gx * 1.1, gy * 1.1, np.ones_like(gx)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    yy, xx = np.mgrid[-1:1:nv * 1j, -1:1:nu * 1j]
    img = np.zeros((nv, nu, 3))
    for k, a in enumerate(np.radians([90, 210, 330])):     # red, green and blue light from three sides
        L = np.array([np.cos(a), np.sin(a), .75]); L /= np.linalg.norm(L)
        img[..., k] = 205 * np.clip(n @ L, 0, 1) * (1 - .10 * (xx ** 2 + yy ** 2)) + 12
    m = gel_markers(c, f) if markers is None else markers
    X, Y = np.meshgrid((np.arange(m.shape[1]) + .5) * nu / m.shape[1], (np.arange(m.shape[0]) + .5) * nv / m.shape[0])
    py, px = np.mgrid[0:nv, 0:nu]
    for x, y in zip((X + m[..., 0]).ravel(), (Y + m[..., 1]).ravel()):
        img *= (1 - .85 * np.exp(-(((px - x) ** 2 + (py - y) ** 2) / 2.2) ** 2))[..., None]
    if rng is not None:
        img = img + rng.normal(0, s["noise"], img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


class Senses:
    """All physics-based sensors of one station. `want` picks them; the pad contacts are only read if a skin sensor needs them."""

    def __init__(self, want, sides, pads, rng, dt):
        self.want, self.sides, self.pads, self.dt = tuple(want), sides, pads, dt
        unknown = set(want) - set(SPEC)
        assert not unknown, f"unknown sensors {unknown}, see config/sensors.json"
        P, t = len(pads), SPEC["tactile_grid"]["taxels"]
        nu, nv = SPEC["gel_camera"]["markers"]
        arm = np.r_[np.ones(7), np.zeros(20)]
        arm = np.r_[arm, arm]
        jt = SPEC["joint_torque"]
        self.ch = {}
        for n in want:
            if n == "fingertip_force":
                self.ch[n] = Channel(n, (P,), rng, dt)
            elif n == "tactile_grid":
                self.ch[n] = Channel(n, (P, t, t), rng, dt)
            elif n == "gel_camera":                        # the training signal is the marker shift; pictures on request
                self.ch[n] = Channel(n, (P, nv, nu, 3), rng, dt,
                                     noise=np.array([SPEC[n]["marker_noise_px"]] * 2 + [SPEC[n]["dent_noise_mm"]]))
                self.ch[n].s = dict(SPEC[n], range=[-20, 20])
            elif n == "joint_position":
                self.ch[n] = Channel(n, (54,), rng, dt)
            elif n == "joint_torque":
                self.ch[n] = Channel(n, (54,), rng, dt, noise=np.where(arm, jt["noise_arm"], jt["noise"]), bias=np.where(arm, jt["bias_arm"], jt["bias"]))
        self.skin = [n for n in ("tactile_grid", "gel_camera") if n in self.ch]
        self.contacts = [np.zeros((0, 6), np.float32)] * P

    def sample(self, k, st):
        """Called after every physics step."""
        for n, ch in self.ch.items():
            if not ch.due(k):
                continue
            if n in self.skin and self._stamp != k:
                self.contacts = [pad_contacts(a, s == "left") for (s, f), a in self.pads]
                self._stamp = k
            if n == "fingertip_force":
                ch.push(k, st.pad_force())
            elif n == "tactile_grid":
                ch.push(k, np.stack([taxels(c, f) for c, ((_, f), _) in zip(self.contacts, self.pads)]))
            elif n == "gel_camera":
                ch.push(k, np.stack([gel_markers(c, f) for c, ((_, f), _) in zip(self.contacts, self.pads)]))
            elif n == "joint_position":
                ch.push(k, st.q())
            elif n == "joint_torque":
                ch.push(k, st.torque())
    _stamp = -1

    def read(self, k):
        return {n: ch.read(k).copy() for n, ch in self.ch.items()}


def force_from_torque(kin, side, q, tau, f):
    """Fingertip force vector [N] that explains the four measured joint torques of a finger (least squares, damped)."""
    from grasp import TOUCH_PT, _key
    _, _, J = kin.fk(q, f"{side}_{f}", TOUCH_PT[_key(f)], jac=True)
    A, i = J[:3, 7:].T, (7 if side == "left" else 34) + 4 * FINGERS.index(f)
    return -np.linalg.solve(A.T @ A + 1e-6 * np.eye(3), A.T @ tau[i:i + 4])
