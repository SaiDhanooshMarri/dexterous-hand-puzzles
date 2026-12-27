"""Random events for the practice episodes of the pouring task (CPU twin of the training events in pour_mjx.py).

The cup slides 2-6 cm during the pour (half of the episodes), the wanted amount rises by 15-40 ml (half), pulls of 1-5 N for
0.16-0.5 s about once in 3 s while the jug is up and leans by less than 35 degrees (on its side a full jug is so close
to what the fingertips can hold that 1.5 N more pull it out). Call once before every task.step.
Concepts used: domain randomisation of external events.
"""
import numpy as np

from pour import lean


class RandomEvents:
    def __init__(self, t, rng):
        a, n = rng.uniform(0, 2 * np.pi), int(rng.integers(5, 16))
        self.t, self.rng, self.pn, self.pf = t, rng, 0, 0.0
        self.v, self.n, self.at = np.array([np.cos(a), np.sin(a)]) * rng.uniform(.02, .06) / n, n * (rng.random() < .5), rng.uniform(.3, 1.1)
        self.more, self.when, self.on = rng.uniform(15, 40) * (rng.random() < .5), rng.uniform(20, 70), False
        t.pull = 0.0

    def __call__(self):
        t = self.t
        h = t.height()
        self.on = self.on or h > .03 and lean(t.poses.jug()[1])[0] > self.at
        if self.on and self.n > 0:
            self.n -= 1; t.move_cup(t.goal + self.v)
        if self.more and t.got > self.when:
            t.want += self.more; self.more = 0.0
        if self.pn == 0 and h > .03 and t.lifted and t.touch().max() > .3 and self.rng.random() < 1 / 75:
            self.pn, self.pf = int(self.rng.integers(4, 13)), self.rng.uniform(1, 5)
        t.pull = (0.0 if lean(t.poses.jug()[1])[0] > 0.6 else self.pf) * (self.pn > 0)
        self.pn = max(self.pn - 1, 0)
