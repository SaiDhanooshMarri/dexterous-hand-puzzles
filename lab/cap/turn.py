# Concepts used: grip force kept a little above the slip limit (Johansson and Westling 1984), privileged teacher and student (Chen et al. 2020).
"""Turn it just firmly enough. The scripted two-hand motion of cap_task.Teacher loosens the cap; the driver decides 50 times a second how
firmly the right hand pinches the cap while it holds and turns it. Too loose: the fingers slip, strokes are lost, time runs out.
Too firm: wasted force (and on a real bottle, a crushed cap). It feels fingertip force, joint torque and joint position of both hands,
with the errors in config/sensors.json. No cap angle, no friction, no thread torque.
Same interface as ../reflex/hold.py, so ../reflex/train.py works with it (train.py here imports this module).
    python turn.py METHOD SEED0 N        METHOD: a number of newtons, teacher, or NET.npz"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from cap_task import Cap, Teacher as Script, CR  # noqa: E402
from lab import Station  # noqa: E402

SENS = ("fingertip_force", "joint_position", "joint_torque")
STEP_MAX, F_MIN, F_MAX = .15, 1.0, 14.0
LAGS = (0, 1, 2, 4, 8)
PHASES = ("squeeze", "twist", "open", "other")
GROUPS = dict(force=range(0, 10), torque=range(10, 30), motion=range(30, 57), own=range(57, 64))
N1 = 64
N_OBS = N1 * len(LAGS)


class Turn:
    def __init__(self, groups=None):
        self.st = Station(Cap(), SENS)
        on = np.zeros(N1, bool)
        for k in groups or GROUPS:
            on[list(GROUPS[k])] = True
        on[list(GROUPS["own"])] = True
        self.on = np.tile(on, len(LAGS))

    def reset(self, seed):
        st, self.seed = self.st, seed
        o = st.reset(seed)
        self.d, self.F, self.a, self.k = st.task.d, 4.0, 0.0, 0
        self.sc = Script(st, st.task); self.sc.live = lambda: self.F
        self.gen = self.sc.run()
        self.turn0 = self.turn = st.task.turn()
        self.hist = [self.features(o)] * (max(LAGS) + 1)
        return self.obs()

    def need(self):
        """Privileged: force that just holds the breakaway torque with thumb against two fingers (two contact sides)."""
        return self.d["brk"] / (2 * self.d["mu"] * CR)

    def features(self, o):
        f = o["fingertip_force"]
        tau = o["joint_torque"][34:54]
        err = (o["joint_position"] - o["target"])
        ph = np.zeros(4); ph[PHASES.index(self.sc.phase) if hasattr(self, "sc") and self.sc.phase in PHASES else 3] = 1
        return np.r_[f / 5, tau * 5, err[34:54] * 10, err[27:34] * 20, ph, np.log(self.F) - 1.5, self.a / STEP_MAX, min(self.k / 2000, 1)].astype(np.float32)

    def obs(self):
        return np.clip(np.concatenate([self.hist[-1 - l] for l in LAGS]), -5, 5) * self.on

    def step(self, act):
        """act: change of the log of the right grip force"""
        st = self.st
        self.a = float(np.clip(act, -STEP_MAX, STEP_MAX))
        self.F = float(np.clip(self.F * np.exp(self.a), F_MIN, F_MAX))
        o, _, done, info = st.step(next(self.gen))
        self.k += 1
        old, self.turn = self.turn, st.task.turn()
        self.hist = self.hist[1:] + [self.features(o)]
        holding = self.sc.phase in ("squeeze", "twist")
        r = .05 * (self.turn - old) - (.0015 * self.F if holding else 0) - .15 * self.a ** 2 / STEP_MAX
        if done:
            r += 5.0 if info["success"] else (-8.0 if info["failed"] else 0)
        self.info = dict(success=info["success"], failed=info["failed"], turn=self.turn - self.turn0, t=info["t"], F=self.F, holding=holding)
        return self.obs(), r, done, dict(self.info, lost=bool(info["failed"]), trunc=False)       # success, failure and the 40 s limit all end the task: no bootstrapping (step count is observed)


Hold = Turn                                             # the name ../reflex/train.py uses


class Teacher:
    """Knows friction and thread torque: grips with a margin of 150 % over the breakaway limit, at least 3 N."""
    def __call__(self, e, obs=None):
        want = max(3.0, 2.5 * e.need()) if e.sc.phase in ("squeeze", "twist", "close") else 4.0
        return np.log(np.clip(want, F_MIN, F_MAX) / e.F) * .35


class Fixed:
    def __init__(self, f): self.f = f
    def __call__(self, e, obs=None): return np.log(self.f / e.F) * .35


class Net:
    """Plain numpy: two hidden layers, tanh"""
    def __init__(self, path):
        w = np.load(path); self.w = [(w[f"w{i}"], w[f"b{i}"]) for i in range(3)]
    def __call__(self, e, obs):
        x = obs
        for i, (w, b) in enumerate(self.w):
            x = w @ x + b
            x = np.tanh(x) if i < 2 else x
        return float(x[0]) * STEP_MAX


def make(name):
    if name == "teacher": return Teacher()
    return Net(name) if name.endswith(".npz") else Fixed(float(name))


def drive(e, m, seed):
    """one episode: failed (bottle tipped or lost), success, turn deg, time s, mean holding force, largest force, reward, steps"""
    o, done, L, tot = e.reset(seed), False, [], 0.0
    while not done:
        o, r, done, i = e.step(m(e, o)); tot += r
        if i["holding"]: L.append(i["F"])
    L = np.array(L or [0.0])
    return [float(i["failed"]), float(i["success"]), i["turn"], i["t"], L.mean(), L.max(), tot, e.k]


if __name__ == "__main__":
    import time
    e, m = Turn(), make(sys.argv[1]); t, R = time.time(), []
    for s in range(int(sys.argv[2]), int(sys.argv[2]) + int(sys.argv[3])):
        R.append(drive(e, m, s))
    R = np.array(R)
    print(sys.argv[1], "success %.0f %%, failed %.0f %%, turn %.0f deg, time %.1f s, force %.1f N, reward %.2f, %.0f steps/s" % (
        100 * R[:, 1].mean(), 100 * R[:, 0].mean(), R[:, 2].mean(), R[:, 3].mean(), R[:, 4].mean(), R[:, 6].mean(), R[:, 7].sum() / (time.time() - t)))
