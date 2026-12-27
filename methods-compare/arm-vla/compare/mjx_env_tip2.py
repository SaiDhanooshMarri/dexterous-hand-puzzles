"""Second round for the fingertip policy: mjx_env_tip.py plus a coaster that slides away during the carry, a bottle that slides
before the grasp, and a reward for keeping more fingertips on the bottle.

Training (gentle=True), each event at most once per episode, on top of nudges and pulls:
    coaster   50 % of episodes: starts when the bottle first passes a random height of 1-6 cm, slides 2-8 cm in 0.16-0.6 s
    bottle    60 % of episodes: starts after 0-0.5 s, slides 2-7 cm in 0.12-0.4 s, only while nothing touches it
Policy check (gentle=False): a quarter each plain, coaster, bottle, pull, with the size and timing of the test events.
moved_goal / moved_bottle in the state count the metres really applied, so a check can prove that the events fire.

Concepts used: domain randomisation of external events; see mjx_env_tip.py.
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jp

from mjx_env_tip import TipMjx

CLEAN = float(os.environ.get("TIP_CLEAN", 0.15))      # cost per step for a hand part other than a fingertip on the bottle


class Tip2Mjx(TipMjx):
    def reset(self, key):
        s, o = super().reset(key)
        k = jax.random.split(jax.random.fold_in(key, 77), 9)
        U = lambda i, a, b: jax.random.uniform(k[i], minval=a, maxval=b)
        unit = lambda x: jp.array([jp.cos(x), jp.sin(x)])
        ag, ab = U(0, 0, 2 * jp.pi), U(1, 0, 2 * jp.pi)
        if self.gentle:
            ng, nb = jax.random.randint(k[2], (), 4, 16), jax.random.randint(k[3], (), 3, 11)
            dg, db = U(4, .02, .08), U(5, .02, .07)
            on_g, on_b = U(6, 0, 1) < 0.5, U(7, 0, 1) < 0.6
            hg, kb = U(8, .01, .06), jax.random.randint(jax.random.fold_in(k[8], 1), (), 0, 13)
        else:
            kind = jax.random.randint(k[6], (), 0, 4)
            ng, nb, dg, db, hg, kb = jp.array(10), jp.array(4), jp.array(.05), jp.array(.05), jp.array(.03), jp.array(0)
            on_g, on_b = kind == 1, kind == 2
            s["tested"], s["kind"] = kind != 3, kind
        s.update(goal_n=jp.where(on_g, ng, 0), goal_v=unit(ag) * dg / ng, goal_h=hg, goal_on=jp.zeros((), bool),
                 bot_n=jp.where(on_b, nb, 0), bot_v=unit(ab) * db / nb, bot_k=kb, moved_goal=jp.zeros(()), moved_bottle=jp.zeros(()), age=jp.zeros((), jp.int32))
        return s, o

    def step(self, s, a):
        d = s["d"]
        h = d.qpos[self.jb + 2] - self.rest_z
        t = d.sensordata[self.ta:self.ta + 6]
        on = s["goal_on"] | (h > s["goal_h"])
        gm = on & (s["goal_n"] > 0)
        bm = (s["age"] >= s["bot_k"]) & (s["bot_n"] > 0) & (t.max() < 0.01) & (h < 0.004) & ~s["lifted"]
        d = d.replace(qpos=d.qpos.at[self.jb:self.jb + 2].add(bm * s["bot_v"]))
        s = {**s, "d": d, "goal": s["goal"] + gm * s["goal_v"], "goal_on": on, "goal_n": s["goal_n"] - gm, "bot_n": s["bot_n"] - bm, "age": s["age"] + 1,
             "moved_goal": s["moved_goal"] + gm * jp.linalg.norm(s["goal_v"]), "moved_bottle": s["moved_bottle"] + bm * jp.linalg.norm(s["bot_v"])}
        s["pot"] = jp.where(gm | bm, self._potential(s)[0], s["pot"])              # the event itself is neither paid nor punished
        s, o, r, term, tout, info = super().step(s, a)
        if self.gentle:
            d = s["d"]
            t = d.sensordata[self.ta:self.ta + 6]
            carried = d.qpos[self.jb + 2] - self.rest_z > 0.02
            r = r - carried * 0.10 * (1 - jp.clip(t[1:5] / 0.5, 0, 1).mean())      # all four fingertips on the bottle
            r = r - carried * CLEAN * (1 - jp.clip(self.clearance(d) / 0.0008, 0, 1))      # and no other finger link
        return s, o, jp.nan_to_num(r), term, tout, info
