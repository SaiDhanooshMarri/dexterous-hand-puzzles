# Concepts used: residual policy learning (Silver et al. 2018; Johannink et al. 2019): a network adds corrections to a fixed controller.
"""Round 2 of the cap task (card D-cap2 in DECISIONS.md). The base controller is the fixed 8 N grip of turn.py; the network adds a
correction to its action. Task, sensors and reward are those of turn.py, unchanged: the reward is computed from the total action.
With a correction of zero the driver IS the fixed 8 N grip. A constant correction u holds the grip near 8 * exp(0.43 u) N.
    python resid.py NET.npz SEED0 N        (NET.npz: a residual network; 'zero' = no correction)"""
import sys

import numpy as np

import turn as H

BASE_N = 8.0


def base(e):
    return np.log(BASE_N / e.F) * .35                     # = turn.Fixed(8)


class Res(H.Turn):
    """Environment for training: the action is the correction; the step sends base + correction to turn.Turn.step"""
    def step(self, act):
        return super().step(base(self) + act)


class ResNet:
    """Policy for evaluation on the plain turn.Turn environment: base + network"""
    def __init__(self, path): self.net = None if path == "zero" else H.Net(path)
    def __call__(self, e, obs): return base(e) + (self.net(e, obs) if self.net else 0.0)


def make(name):
    """'res:PATH' or 'res:zero' -> residual policy; anything else as turn.make (a number of newtons, teacher, NET.npz)"""
    return ResNet(name[4:]) if name.startswith("res:") else H.make(name)


if __name__ == "__main__":
    import time
    e, m = H.Turn(), make("res:" + sys.argv[1]); t, R = time.time(), []
    for s in range(int(sys.argv[2]), int(sys.argv[2]) + int(sys.argv[3])):
        R.append(H.drive(e, m, s)); print(s, ["%.3f" % x for x in R[-1]], flush=True)
    R = np.array(R)
    print("res", sys.argv[1], "success %.0f %%, turn %.0f deg, force %.1f N, reward %.2f, nan %d, %.0f steps/s" % (
        100 * R[:, 1].mean(), R[:, 2].mean(), R[:, 4].mean(), R[:, 6].mean(), int(np.isnan(R).sum()), R[:, 7].sum() / (time.time() - t)))
