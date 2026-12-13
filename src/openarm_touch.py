"""Fingertip touch sensors for the Wuji hand (SuperDex contact forces).

SuperDex's hand model has no sensor components, but the physics engine reports the
contact force on every body. Each Wuji fingertip has its own "pad" link, so a touch
sensor = the contact force on that pad. We expose:
  - force [N] per pad (5 fingertips + palm), and
  - touch on/off (force above TOUCH_THRESHOLD), like the binary FSR sensors used in
    "Rotating without Seeing" (Yin et al., 2023).

Usage: python openarm_touch.py          # run one pick-and-place and print what each finger felt
"""

from __future__ import annotations

import numpy as np
import superdex.physics as sdp

from openarm_pick_place import OpenArmPickPlace, link_actor

TOUCH_LINKS = {
    "thumb": "right_link_07_thumb_pad",
    "index": "right_link_14_index_finger_pad",
    "middle": "right_link_21_middle_finger_pad",
    "ring": "right_link_28_ring_finger_pad",
    "pinky": "right_link_35_pinky_pad",
    "palm": "right_link_01_wrist",
}
TOUCH_THRESHOLD = 0.05   # newtons


class TouchSensors:
    def __init__(self, scene, articulated, links=TOUCH_LINKS):
        self.names = list(links)
        self.actors = [link_actor(scene, articulated, suffix)[1] for suffix in links.values()]
        for a in self.actors:      # ask the engine to compute contact force on these links every step
            a.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)

    def forces(self) -> np.ndarray:
        """Contact force magnitude on each sensor link [N]."""
        try:
            return np.array([np.linalg.norm(np.asarray(a.get_contact_force_world(), float)) for a in self.actors])
        except sdp.Error:          # no step taken yet -> no data
            return np.zeros(len(self.actors))

    def touching(self) -> np.ndarray:
        return self.forces() > TOUCH_THRESHOLD


def _quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class TouchSensors3Axis(TouchSensors):
    """3-axis fingertip sensors (like ReSkin / AnySkin / uSkin magnetic skins).

    From SuperDex's per-contact data on each pad we compute, per sensor:
      normal  [N]   force pressing into the surface (sum of f . n)
      shear   [3]   tangential force, expressed in the pad's own frame
      slip    [m/s] tangential sliding speed between pad and object (ground truth only,
                    a real sensor can't measure it directly - this is the training label)
    """

    PER_SENSOR = 4          # normal + 3 shear components

    def __init__(self, scene, articulated, links=TOUCH_LINKS):
        super().__init__(scene, articulated, links)
        for a in self.actors:
            a.register_query(sdp.QueryType.CONTACT_POINTS)

    def read(self, ignore=()):
        """Returns (features [n_sensors, 4], slip_speed [n_sensors]).
        `ignore` = actors whose contacts are not counted (e.g. the table)."""
        feats = np.zeros((len(self.actors), self.PER_SENSOR))
        slip = np.zeros(len(self.actors))
        for i, a in enumerate(self.actors):
            try:
                pts = a.get_contact_points_world()
            except sdp.Error:
                continue
            R = _quat_to_mat(np.asarray(a.get_root_transform().rotation.tolist(), float))
            fn, ft, vmax = 0.0, np.zeros(3), 0.0
            for p in pts:
                n = np.asarray(p.normal, float)
                f = np.asarray(p.force, float)
                fnorm = float(f @ n)
                fn += abs(fnorm)
                ft += f - fnorm * n
                dv = np.asarray(p.point_velocity_a, float) - np.asarray(p.point_velocity_b, float)
                vmax = max(vmax, float(np.linalg.norm(dv - (dv @ n) * n)))
            feats[i, 0] = fn
            feats[i, 1:] = R.T @ ft
            slip[i] = vmax
        return feats, slip


class OpenArmPickPlaceTouch(OpenArmPickPlace):
    """Same task, but records the six touch sensors every frame."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.touch = TouchSensors(self.scene, self.arm)

    def extra_log(self):
        return {"touch_force": self.touch.forces()}


def main():
    sdp.initialize(num_worker_threads=0)
    try:
        env = OpenArmPickPlaceTouch(np.random.default_rng(0))
        log, info = env.run(verbose=False)
        env.close()
    finally:
        sdp.shutdown()
    names = list(TOUCH_LINKS)
    phases = list(info["phase_names"])
    f = log["touch_force"]
    print(f"success={info['success']}  place_error={info['place_error'] * 100:.1f} cm")
    print(f"{'phase':9s} " + " ".join(f"{n:>7s}" for n in names) + "   (mean contact force, N)")
    for pi, name in enumerate(phases):
        m = log["phase"] == pi
        print(f"{name:9s} " + " ".join(f"{v:7.2f}" for v in f[m].mean(0)))


if __name__ == "__main__":
    main()
