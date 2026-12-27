"""Random events for the practice episodes of the stacking task (CPU twin of the training events in stack_mjx.py).

base slides 2-6 cm during the first carry (half of the episodes), cup 2 slides 2-6 cm after the first release (half), pulls of
3-10 N for 0.16-0.5 s on the carried cup about once in 3 s of carrying. Call once before every task.step.
Concepts used: domain randomisation of external events.
"""
import numpy as np


class RandomEvents:
    def __init__(self, t, rng):
        a, b = rng.uniform(0, 2 * np.pi, 2)
        self.t, self.rng, self.on, self.pn, self.pf = t, rng, False, 0, 0.0
        n1, n2 = int(rng.integers(5, 16)), int(rng.integers(5, 16))
        self.v1 = np.array([np.cos(a), np.sin(a)]) * rng.uniform(.02, .06) / n1
        self.v2 = np.array([np.cos(b), np.sin(b)]) * rng.uniform(.02, .06) / n2
        self.n1, self.n2, self.h1 = n1 * (rng.random() < .5), n2 * (rng.random() < .5), rng.uniform(.01, .08)

    def __call__(self):
        t, d = self.t, self.t.d
        h = t.height()
        self.on = self.on or t.stage == 0 and h > self.h1
        if self.on and self.n1 > 0 and t.stage == 0 and np.linalg.norm(t.poses.cup(0)[0][:2] - t.goal) > 0.05:
            self.n1 -= 1; d.qpos[t.adr[2]:t.adr[2] + 2] += self.v1
        if t.stage == 1 and self.n2 > 0 and h < .004 and t.touch().max() < .01:
            self.n2 -= 1; d.qpos[t.adr[1]:t.adr[1] + 2] += self.v2
        if self.pn == 0 and h > .03 and t.lifted and t.touch().max() > .3 and self.rng.random() < 1 / 75:
            self.pn, self.pf = int(self.rng.integers(4, 13)), self.rng.uniform(3, 10)
        d.xfrc_applied[t.bodies[0]] = d.xfrc_applied[t.bodies[1]] = 0
        if self.pn > 0:
            self.pn -= 1
            d.xfrc_applied[t.bb, 2] = -self.pf
