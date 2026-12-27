"""GPU station for the fingertip grasp: mjx_env.py with the hand mapping of skills_tip.py, a reward that asks for thumb tip
against fingertips with the palm and thumb base clear, and sustained downward pulls besides the random nudges.

Training pull: about once in 3 s while the bottle is more than 3 cm up, 5-25 N for 0.16-0.6 s (the nudges of mjx_env.py stay
on). Policy check (gentle=False): half of the episodes get the test pull, 25 N for 0.16 s, so "best" also counts it.

Concepts used: potential-based shaping; domain randomisation of external forces.
"""
from __future__ import annotations

import jax
import jax.numpy as jp
import mujoco
import numpy as np

import station as S
import task as K
from mjx_env import MjxTask
from skills_tip import Grasp


class TipMjx(MjxTask):
    def __init__(self, jitter=0.04, demo_states=None, sub=10, gentle=False):
        self.g = Grasp.load()
        m = S.build_spec().compile()
        self.bb = m.body("bottle").id
        far = [i for i in range(m.ngeom) if m.geom_contype[i] == 2 and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE and not m.geom(i).name.endswith("_distal_col")]
        self.far, self.far_size = np.array(far), jp.asarray(m.geom_size[far])
        s = m.geom_size[m.geom("r_palm_col").id]
        self.palm_g, self.palm_pts = m.geom("r_palm_col").id, jp.array([[x * s[0], s[1], z * s[2]] for x in (-1, 0, 1) for z in (-1, 0, 1)])
        super().__init__(jitter, demo_states, sub, gentle)

    def _ctrl(self, q_t, c):
        return jp.concatenate([q_t, jp.clip(self.g.targets(c, jp), self.flo, self.fhi)])

    def reset(self, key):
        s, o = super().reset(key)
        s["pull_n"], s["pull_f"] = jp.zeros((), jp.int32), jp.zeros(())
        s["tested"] = jax.random.uniform(jax.random.fold_in(key, 9)) < 0.5         # True: no test pull in this episode
        return s, o

    def clearance(self, d):
        """Smallest gap (m) between the bottle wall and every hand part that is not a fingertip link."""
        q = d.qpos[self.jb:self.jb + 7]
        b, up = self._bottle(d)
        flat = lambda v: v - (v @ up)[..., None] * up
        Z = d.geom_xmat[self.far].reshape(-1, 3, 3)[:, :, 2]
        A, D = flat(d.geom_xpos[self.far] - b), flat(Z)
        t = jp.clip(-(A * D).sum(1) / jp.maximum((D ** 2).sum(1), 1e-9), -self.far_size[:, 1], self.far_size[:, 1])
        r = jp.sqrt(((A + t[:, None] * D) ** 2).sum(1) + 1e-12) - self.far_size[:, 0]
        F = d.geom_xpos[self.palm_g] + self.palm_pts @ d.geom_xmat[self.palm_g].reshape(3, 3).T
        f = jp.sqrt((flat(F - b) ** 2).sum(1) + 1e-12)
        return jp.minimum(r.min(), f.min()) - S.BOTTLE_R

    def _potential(self, s):
        d = s["d"]
        p, R = self._palm(d)
        b, up = self._bottle(d)
        t = d.sensordata[self.ta:self.ta + 6]
        h = b[2] - self.rest_z
        R0 = jp.asarray(self.g.R0)
        tgt = b - R0 @ jp.asarray(self.g.c)
        turn = 0.5 * ((R * R0).sum() - 1)                                         # cosine of the angle to the planned hand pose
        reach = jp.exp(-8 * jp.linalg.norm(tgt - p)) * (0.5 + 0.5 * jp.clip(turn, 0, 1))
        clean = jp.clip((self.clearance(d) + 0.0005) / 0.001, 0, 1)           # the demonstrated grasp keeps about 1 mm
        grip = jp.minimum(jp.tanh(t[0] / 2), jp.tanh(jp.sort(t[1:5])[-2])) * (0.3 + 0.7 * clean)
        near = jp.linalg.norm(b[:2] - s["goal"])
        held = grip > 0.25                                                        # lifting pays only with the thumb tip on
        lift = jp.clip(h / 0.06, 0, 1) * (up[2] > 0.7)
        carry = jp.exp(-6 * near)
        stand = (near < 0.03) & (jp.abs(h) < 0.006) & (up[2] > 0.99)
        before = reach + grip + 2 * lift * held + 3 * lift * carry * held
        if self.gentle:
            stand = stand & (jp.linalg.norm(d.qvel[self.vb:self.vb + 3]) < 0.04) & (up[2] > 0.995)
        after = 7 + jp.exp(-4 * jp.max(t)) + jp.clip(jp.linalg.norm(tgt - p) / 0.08, 0, 1)
        lower = 6 + 1.0 * (1 - jp.clip(h / 0.08, 0, 1))
        placing = s["lifted"] & (near < 0.03) & (up[2] > 0.9)
        return jp.where(placing, jp.where(stand, after, lower), before), (h, near, up[2], jp.max(t), stand)

    def step(self, s, a):
        k1, k2, k3 = jax.random.split(jax.random.fold_in(s["rng"], 1000 + s["k"]), 3)
        up3 = s["d"].qpos[self.jb + 2] - self.rest_z > 0.03
        n, f = s["pull_n"], s["pull_f"]
        if self.gentle:
            start = up3 & (n == 0) & (jax.random.uniform(k1) < 1 / 75)
            f = jp.where(start, jax.random.uniform(k2, minval=5.0, maxval=25.0), f)
            n = jp.where(start, jax.random.randint(k3, (), 4, 16), n)
            tested = s["tested"]
        else:
            start = up3 & ~s["tested"]
            f, n, tested = jp.where(start, 25.0, f), jp.where(start, 4, n), s["tested"] | start
        d = s["d"]
        d = d.replace(xfrc_applied=d.xfrc_applied.at[self.bb].set(jp.zeros(6).at[2].set(jp.where(n > 0, -f, 0.0))))
        s, o, r, term, tout, info = super().step({**s, "d": d}, a)
        s["pull_n"], s["pull_f"], s["tested"] = jp.maximum(n - 1, 0), f, tested
        if self.gentle:
            d = s["d"]
            t = d.sensordata[self.ta:self.ta + 6]
            carried = d.qpos[self.jb + 2] - self.rest_z > 0.02
            r = r - carried * (0.06 * (t[0] < 0.3) + 0.06 * (1 - jp.clip((self.clearance(d) + 0.0005) / 0.001, 0, 1)))
        return s, o, jp.nan_to_num(r), term, tout, info
