# Concepts used: grip force kept a little above the slip limit (Johansson and Westling 1984), privileged teacher and student (Chen et al. 2020).
"""Hold it just firmly enough. The hand pinches a block with thumb and three fingertips, lifts it and holds it. Weight and friction are unknown; while it is
held, weight may be added (as if something is poured in) and the arm may shake. The driver decides 50 times a second how much firmer or looser to grip.
It feels fingertip force, the drag and dent of the gel skin, joint torque and joint position, all with the errors in config/sensors.json. No object pose, no weight, no friction.
    python hold.py METHOD SEED0 N        METHOD: a number of newtons, teacher, rule, or NET.npz"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from grasp import design  # noqa: E402
from kin import HAND  # noqa: E402
from lab import Station  # noqa: E402
from tasks import CDT, Hand  # noqa: E402

SENS = ("fingertip_force", "gel_camera", "joint_position", "joint_torque")
STEPS, STEP_MAX, F_MIN, F_MAX, LOST = 250, .15, .3, 14.0, 20.0       # 5 s; largest change of log force per step; newtons; mm of sliding that count as lost
LAGS = (0, 1, 2, 4, 8, 16)
GROUPS = dict(force=range(0, 4), gel=range(4, 20), torque=range(20, 37), motion=range(37, 53), own=range(53, 57))
N1 = 57
N_OBS = N1 * len(LAGS)


def draw(seed):
    r = np.random.default_rng([seed, 21])
    d = dict(mu=r.uniform(.35, .9), mass=r.uniform(.12, .40), f0=r.uniform(1.5, 4.0), pour=0.0, shake=0.0)
    if r.random() < .5:
        d.update(pour=r.uniform(.05, .25), pour_t=r.uniform(1.2, 3.0), pour_T=r.uniform(.4, 1.5))
    if r.random() < .5:
        d.update(shake=r.uniform(.008, .022), shake_f=r.uniform(.7, 1.6), shake_t=r.uniform(1.0, 2.5), shake_a=r.uniform(0, 2 * np.pi))
    return d


class Hold:
    def __init__(self, groups=None):
        self.st = Station("block", SENS)
        self.g = design("side", .06, self.st.kin)
        on = np.zeros(N1, bool)
        for k in groups or GROUPS:
            on[list(GROUPS[k])] = True
        on[list(GROUPS["own"])] = True
        self.on = np.tile(on, len(LAGS))

    def path(self, t):
        d, s = self.d, min(max(t / .6, 0), 1)
        z = .05 * s ** 3 * (10 - 15 * s + 6 * s * s)
        if not d["shake"] or t < d["shake_t"]:
            return np.array([0, 0, z])
        u = t - d["shake_t"]
        w = d["shake"] * np.sin(2 * np.pi * d["shake_f"] * u) * min(u / .4, 1)
        return np.array([.5 * w * np.cos(d["shake_a"]), .5 * w * np.sin(d["shake_a"]), z + w])

    def mass(self, t):
        d = self.d
        return d["mass"] + (d["pour"] * min(max((t - d["pour_t"]) / d["pour_T"], 0), 1) if d["pour"] else 0)

    def need(self):
        """Smallest thumb force that can hold the block now: friction on two faces against weight and acceleration."""
        a = (self.path(self.t + CDT) - 2 * self.path(self.t) + self.path(self.t - CDT)) / CDT ** 2
        return self.mass(self.t) * np.linalg.norm(a + [0, 0, 9.81]) / (2 * self.d["mu"])

    def reset(self, seed):
        st, self.d, self.seed = self.st, draw(seed), seed
        st.reset(seed)
        st.task.reset(st, None, self.d["mu"], self.d["mass"])
        self.b, self.F, self.t, self.k, self.a = st.task.objects["block"], self.d["f0"], 0.0, 0, 0.0
        self.h = h = Hand(st, self.g)
        for m in (h.wait(.25, gap=(.014, 0)), h.wait(.35, force=(0, self.F))):
            for a in m:
                o = st.step(a)[0]
        self.p0, self.m_set = h.p.copy(), self.d["mass"]
        _, _, J = st.kin.fk(st.q(), "right_wrist", jac=True)
        self.J = J[2][:7] / (J[2][:7] @ J[2][:7])
        self.rel0 = self.rel()
        self.slid = self.speed = 0.0
        self.base = self.raw(o)
        self.hist = [self.features(o)] * (max(LAGS) + 1)
        return self.obs()

    def rel(self):
        w, R = self.st.kin.fk(self.st.q(), "right_wrist")
        return R.T @ (self.st.pose(self.b)[0] - w)

    def raw(self, o):
        tau = o["joint_torque"]
        return np.r_[tau[27:34] @ self.J, tau[34:50]]

    def features(self, o):
        g = o["gel_camera"][:4]
        q = (o["joint_position"] - o["target"])[34:50]
        a = (self.path(self.t + CDT) - 2 * self.path(self.t) + self.path(self.t - CDT)) / CDT ** 2           # the arm's own planned motion
        gel = np.r_[g[..., 0].mean((1, 2)), g[..., 1].mean((1, 2)), g[..., 2].mean((1, 2)) * 5, g[..., 1].std((1, 2))]
        r = self.raw(o)
        return np.r_[o["fingertip_force"][:4] / 4, gel, (r[0] - self.base[0]) / 3, r[1:] * 5, q * 10, np.log(self.F) - 1, self.a / STEP_MAX, a[2] / 5, self.k < 30].astype(np.float32)

    def obs(self):
        return np.clip(np.concatenate([self.hist[-1 - l] for l in LAGS]), -5, 5) * self.on

    def step(self, act):
        """act: change of the log of the grip force"""
        st, h = self.st, self.h
        self.a = float(np.clip(act, -STEP_MAX, STEP_MAX))
        self.F = float(np.clip(self.F * np.exp(self.a), F_MIN, F_MAX))
        need = self.need()
        self.t += CDT
        self.k += 1
        m = self.mass(self.t)
        if abs(m - self.m_set) > .002:
            self.b.set_density(m / (8 * float(np.prod(st.task.half)))); self.m_set = m
        h.p = self.p0 + self.path(self.t)
        h.q, _, _ = h.k.ik("right", h.p, h.R, h.q, iters=3)
        h.fingers(0, self.F)
        o = st.step(h.q)[0]
        old, self.slid = self.slid, 1000 * float(np.linalg.norm(self.rel() - self.rel0))
        self.speed = (self.slid - old) / CDT
        self.hist = self.hist[1:] + [self.features(o)]
        lost = self.slid > LOST
        r = -.10 * abs(self.slid - old) - .012 * min(max(self.F / need - 1.0, 0), 4) - .15 * abs(self.a) ** 2 / STEP_MAX - (8.0 if lost else 0)
        return self.obs(), r, lost or self.k >= STEPS, dict(lost=lost, slid=self.slid, ratio=self.F / need, F=self.F, need=need)


class Teacher:
    """Knows weight, friction and sliding: grips with a margin of 60 %, more while the block slides."""
    def __call__(self, e, obs=None):
        want = 1.6 * e.need() * (1.35 if e.speed > 4 else 1)
        return np.log(np.clip(want, F_MIN, F_MAX) / e.F) * .35


class Fixed:
    def __init__(self, f): self.f = f
    def __call__(self, e, obs=None): return np.log(self.f / e.F) * .35


class Rule:
    """Hand-written reflex on the gel skin: firmer when the drag drops or changes quickly although the grip did not, otherwise slowly looser."""
    def __init__(self, rate=.10, up=.12, down=.004): self.p = rate, up, down
    def __call__(self, e, obs=None):
        v = np.array([x[8:12].sum() for x in e.hist[-5:]]); n = np.array([x[12:16].sum() for x in e.hist[-5:]])
        slip = abs(v[-1] - v[0]) / (abs(v[-1]) + .3) - .5 * abs(n[-1] - n[0]) / (n[-1] + .1)
        return self.p[1] if slip > self.p[0] else -self.p[2]


class Load:
    """Hand-written, repaired (2026-12-28): grip in proportion to the load the wrist feels (Johansson and Westling 1984: people keep
    grip / load nearly constant), filtered, never below a floor; plus a boost while the gel skin reports slip. ratio and boost are tuned."""
    def __init__(self, ratio=1.6, boost=1.0, floor=1.0): self.p = ratio, boost, floor
    def __call__(self, e, obs=None):
        L = abs(float(e.hist[-1][20]) * 3)                   # wrist load in newtons (weight plus the arm's own accelerations), feature 20
        if e.k <= 1: e._lf, e._hot = L, 0
        e._lf = max(L, .85 * e._lf + .15 * L)               # rises at once, falls slowly
        v = np.array([x[8:12].sum() for x in e.hist[-5:]]); n = np.array([x[12:16].sum() for x in e.hist[-5:]])
        if abs(v[-1] - v[0]) / (abs(v[-1]) + .3) - .5 * abs(n[-1] - n[0]) / (n[-1] + .1) > .3: e._hot = 15
        e._hot = max(0, e._hot - 1)
        want = max(self.p[2], self.p[0] * e._lf) * (1 + .5 * self.p[1] * (e._hot > 0))
        return np.log(np.clip(want, F_MIN, F_MAX) / e.F) * .35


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
    if name.startswith("rule"): return Rule(*map(float, name.split(":")[1:]))
    if name.startswith("load"): return Load(*map(float, name.split(":")[1:]))
    return Net(name) if name.endswith(".npz") else Fixed(float(name))


def drive(e, m, seed):
    """one episode: lost, slid mm, mean force / need, mean force, largest force"""
    o, done, L = e.reset(seed), False, []
    while not done:
        o, r, done, i = e.step(m(e, o))
        L.append((i["ratio"], i["F"], r))
    L = np.array(L)
    return [float(i["lost"]), i["slid"], L[:, 0].mean(), L[:, 1].mean(), L[:, 1].max(), L[:, 2].sum(), e.k]


if __name__ == "__main__":
    import time
    e, m = Hold(), make(sys.argv[1]); t, R = time.time(), []
    for s in range(int(sys.argv[2]), int(sys.argv[2]) + int(sys.argv[3])):
        R.append(drive(e, m, s))
    R = np.array(R)
    print(sys.argv[1], "lost %.0f %%, slid %.1f mm, force/need %.2f, force %.1f N, reward %.2f, %.0f control steps/s" % (100 * R[:, 0].mean(), np.median(R[:, 1]), R[:, 2].mean(), R[:, 3].mean(), R[:, 5].mean(), R[:, 6].sum() / (time.time() - t)), R[:, 1].round(1).tolist())
