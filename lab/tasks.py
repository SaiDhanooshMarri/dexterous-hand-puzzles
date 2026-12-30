# Concepts used: pick-and-place phases, minimum-jerk motion (Flash and Hogan 1985), grip force set from weight and friction
# with a margin (Johansson and Westling 1984). The bottle task (sizes, start area, success rule) is our own compare/ benchmark.
"""Tasks for the lab. A task brings its objects, its start and its success test; robot, bench, sensors, recording and
the room come from the lab.

    class MyTask(Task):
        name = "my_task"
        def build(self, st):   self.objects["thing"] = st.add("thing", box_mesh([.02, .02, .02]), [.4, -.1, .77], mass=.1)
        def reset(self, st, rng):   st.place(self.objects["thing"], [...]); st.set_friction(self.objects["thing"], .8)
        def success(self, st):   return ...
    TASKS["my_task"] = MyTask

demo() is optional: a scripted reference controller that yields joint targets, used by the tests and for demonstrations.
It knows where the object is (a teacher, not a policy)."""
from __future__ import annotations

import numpy as np

from grasp import design
from kin import ARM, CFG, HAND, rot, rotvec
from lab import DT, SUB, box_mesh

Z0, CDT = CFG["bench"]["top_z"], DT * SUB


class Task:
    name, arms, t_max = "", ("right",), 12.0               # arms: the active ones, the others are parked

    def __init__(self):
        self.objects, self.held = {}, 0

    def build(self, st): ...
    def reset(self, st, rng): ...
    def success(self, st): return False
    def failed(self, st): return any(st.pose(a)[0][2] < Z0 - .05 for a in self.objects.values())

    def start_joints(self, st):
        return st.q_rest

    def observe(self, st):
        """Object poses: position and the first two columns of the rotation. Privileged, a real robot would need its cameras."""
        return np.concatenate([np.r_[p, R[:, 0], R[:, 1]] for p, R in map(st.pose, self.objects.values())]).astype(np.float32)

    def outcome(self, st):
        """The success test has to hold for 0.4 s."""
        self.held = self.held + 1 if self.success(st) else 0
        ok, bad = self.held * CDT >= .4, bool(self.failed(st))
        return float(ok), bool(ok or bad or st.t >= self.t_max), dict(success=bool(ok), failed=bad)

    def state(self):
        return dict(held=self.held)

    def set_state(self, s):
        self.__dict__.update(s)


class Hand:
    """Cartesian moves and fingertip grips for scripted demos: yields 54 joint targets."""

    def __init__(self, st, grasp, side="right"):
        self.st, self.g, self.side, self.q, self.k = st, grasp, side, st.cmd.copy(), st.kin
        self.p, self.R = self.k.fk(self.q, f"{side}_wrist")
        self.worst = 0.0

    def fingers(self, gap, force=0.0):
        self.q[HAND[self.side]] = self.g.joints(gap, force)

    def move(self, p, R, T, gap=None, force=None):
        """Straight, minimum-jerk wrist motion to (p, R) in T seconds; gap / force: (from, to) for the fingers."""
        p0, R0, v = self.p.copy(), self.R.copy(), rotvec(R @ self.R.T)
        T = max(T, 1.9 * np.linalg.norm(p - p0) / CFG["control"]["max_wrist_speed"])
        a, n = np.linalg.norm(v), max(1, int(round(T / CDT)))
        for i in range(1, n + 1):
            x = i / n; s = x ** 3 * (10 - 15 * x + 6 * x * x)
            self.p, self.R = p0 + s * (p - p0), (rot(v, a * s) if a > 1e-9 else np.eye(3)) @ R0
            self.q, mm, deg = self.k.ik(self.side, self.p, self.R, self.q, iters=4)
            self.worst = max(self.worst, mm)
            if gap is not None or force is not None:
                g, f = gap or (0, 0), force or (0, 0)
                self.fingers(g[0] + s * (g[1] - g[0]), f[0] + s * (f[1] - f[0]))
            yield self.q.copy()

    def shift(self, d, T, **kw):
        yield from self.move(self.p + np.asarray(d, float), self.R, T, **kw)

    def wait(self, T, **kw):
        yield from self.move(self.p.copy(), self.R.copy(), T, **kw)

    def preset(self, xyz, azimuths, seed, lift=.08):
        """Wrist pose for a grasp at xyz: the thumb-side azimuth that leaves the arm the most room, also above and beside xyz."""
        best, ids = None, ARM[self.side]
        for az in azimuths:
            p, R = self.g.wrist(xyz, [np.cos(np.radians(az)), np.sin(np.radians(az))])
            s, q = 0.0, self.q.copy()
            q[ids] = seed
            for i, d in enumerate((np.zeros(3), np.array([0, 0, lift]), self.g.way_out(R))):
                x, mm, deg = self.k.ik(self.side, p + d, R, q, iters=60, nominal=np.asarray(seed))
                s += mm + deg - 10 * min(np.minimum(x[ids] - self.k.lo[ids], self.k.hi[ids] - x[ids]).min(), .3)
                q = x
                if i == 0:
                    q0 = x
            if best is None or s < best[0]:
                best = (s, p, R, q0, az)
        return best


def carry(st, obj, goal, grasp, seed, azimuths, grip_h, force, lift):
    """Reach, pinch with the fingertips, lift, carry, set down, let go, back off."""
    h, (p, _) = Hand(st, grasp), st.pose(obj)
    best = h.preset(p + [0, 0, grip_h], azimuths, seed)
    pw, R, q = best[1], best[2], best[3]
    back = grasp.way_out(R)                                # out between thumb and fingers, no fingertip sweeps the object
    up = np.array([0, 0, lift])
    high = up * (.6 if grasp.kind == 'side' else 1)
    h.fingers(.024)
    # joint-space reach to a point beside the object, then straight in
    qa, _, _ = h.k.ik("right", pw + back + high, R, q, iters=60, nominal=q[ARM["right"]])
    q0, n = h.q.copy(), int(1.2 / CDT)
    for i in range(1, n + 1):
        s = i / n; s = s ** 3 * (10 - 15 * s + 6 * s * s)
        x = h.q.copy(); x[ARM["right"]] = q0[ARM["right"]] + s * (qa - q0)[ARM["right"]]
        yield x
    h.q[ARM["right"]] = qa[ARM["right"]]; h.p, h.R = pw + back + high, R
    if grasp.kind == 'side':
        yield from h.move(pw + back, R, .4)
    yield from h.move(pw, R, .7)
    yield from h.wait(.35, gap=(.024, 0), force=(0, 1))
    yield from h.wait(.25, force=(1, force))
    yield from h.shift(up, .7)
    # carry: the hand may turn about the object's own vertical axis to stay comfortable at the goal
    now = st.pose(obj)[0]
    turn = rot([0, 0, 1.0], np.radians(h.preset(np.r_[goal, p[2] + grip_h], azimuths, h.q[ARM["right"]])[4] - best[4]))
    yield from h.move(np.r_[goal, now[2]] + turn @ (h.p - now), turn @ R, 1.0)
    R, back = h.R.copy(), turn @ back
    dz = st.pose(obj)[0][2] - p[2]
    yield from h.shift([0, 0, -dz + .001], .7)
    yield from h.wait(.12)
    yield from h.wait(.3, gap=(0, .024), force=(force, 0))
    yield from h.move(h.p + back, R, .5)
    st.demo_ik_mm = h.worst
    while True:
        yield h.q.copy()


class Cube(Task):
    """Pick up a 5 cm cube with thumb, index and middle fingertip and set it down on a marked field."""
    name, size, mass, mu = "cube", .050, .100, .8
    seed_q = (.52, .86, -.78, 1.49, -.69, .04, .66)

    def build(self, st):
        h = self.size / 2
        self.objects["cube"] = st.add("cube", box_mesh([h] * 3), [.38, -.13, Z0 + h], mass=self.mass)
        st.set_friction(self.objects["cube"], self.mu)

    def reset(self, st, rng):
        self.held, self.lifted = 0, False
        self.start = np.array([rng.uniform(.33, .40), rng.uniform(-.16, -.09)])
        self.goal = np.array([rng.uniform(.33, .40), rng.uniform(-.32, -.26)])
        st.place(self.objects["cube"], [*self.start, Z0 + self.size / 2 + .0005])

    def observe(self, st):
        return np.r_[Task.observe(self, st), self.goal].astype(np.float32)

    def success(self, st):
        p, R = st.pose(self.objects["cube"])
        h = p[2] - Z0 - self.size / 2
        self.lifted = self.lifted or h > .04
        return self.lifted and np.linalg.norm(p[:2] - self.goal) < .02 and abs(h) < .004 and st.touching(self.objects["cube"]) < .05

    def state(self):
        return dict(held=self.held, lifted=self.lifted)

    def demo(self, st):
        return carry(st, self.objects["cube"], self.goal, design("top", self.size, st.kin), self.seed_q, range(150, 190, 5), .010, 4.0, .10)


class Bottle(Task):
    """The bottle task of ../compare on this station: lift a 250 g bottle upright and put it on the coaster."""
    name, r, h, mass, mu = "bottle", .031, .17, .250, 1.0

    def build(self, st):
        n, z = 40, np.linspace(-self.h / 2, self.h / 2, 9)
        a = np.arange(n) * 2 * np.pi / n
        V = [[self.r * np.cos(t), self.r * np.sin(t), y] for y in z for t in a] + [[0, 0, z[0]], [0, 0, z[-1]]]
        F = []
        for i in range(len(z) - 1):
            for j in range(n):
                p, q = i * n + j, i * n + (j + 1) % n
                F += [[p, q, q + n], [p, q + n, p + n]]
        lo, hi, top = len(V) - 2, len(V) - 1, (len(z) - 1) * n
        for j in range(n):
            F += [[lo, (j + 1) % n, j], [hi, top + j, top + (j + 1) % n]]
        self.objects["bottle"] = st.add("bottle", (np.array(V), np.array(F)), [.36, -.15, Z0 + self.h / 2], mass=self.mass, mu=.8)
        st.set_friction(self.objects["bottle"], self.mu)

    def reset(self, st, rng):
        self.held, self.lifted = 0, False
        self.start = np.array([.35, -.12]) + rng.uniform(-.04, .04, 2)     # +-4 cm as in compare/
        self.goal = np.array([.34, -.31])
        st.place(self.objects["bottle"], [*self.start, Z0 + self.h / 2 + .0005])

    observe = Cube.observe
    state = Cube.state

    def success(self, st):                                 # the rule of compare/task.py
        p, R = st.pose(self.objects["bottle"])
        h, up = p[2] - Z0 - self.h / 2, R[2, 2]
        self.lifted = self.lifted or (h > .04 and up > .8)
        return self.lifted and np.linalg.norm(p[:2] - self.goal) < .03 and abs(h) < .006 and up > .99 and st.touching(self.objects["bottle"]) < .05

    def failed(self, st):
        p, R = st.pose(self.objects["bottle"])
        return p[2] < Z0 - .02 or R[2, 2] < .5

    def demo(self, st):
        g = design("side", 2 * self.r, st.kin)
        return carry(st, self.objects["bottle"], self.goal, g, SIDE_SEED, range(90, 127, 4), .005, 6.0, .08)


SIDE_SEED = (-.02, .19, -.27, 1.25, -.39, -.3, -1.18)          # good arm postures for the two grasps, found with a random search
class Block(Task):
    """A standing block (60 x 60 x 140 mm) that is pressed, stroked, lifted, held and allowed to slip a little. The
    showroom motion; also the test object of slip_study.py, which draws friction, weight and grip force at random."""
    name, half, t_max = "block", (.030, .030, .070), 30.0
    at, grip_h, az = np.array([.35, -.17]), .012, 110

    def build(self, st):
        self.objects["block"] = st.add("block", box_mesh(self.half, 5), [*self.at, Z0 + .07], mass=.25)
        self.home = None

    def reset(self, st, rng, mu=.6, mass=.25):
        self.held, self.mu, self.mass, b = 0, mu, mass, self.objects["block"]
        b.set_density(mass / (8 * float(np.prod(self.half))))
        st.set_friction(b, mu)
        st.place(b, [*self.at, Z0 + self.half[2] + .0003], np.radians(self.az))
        if self.home is None:                              # hand beside the block, fingers open around it
            st.cmd = st.q_rest.copy()
            h = Hand(st, design("side", 2 * self.half[0], st.kin))
            s, self.pw, self.Rw, self.home, _ = h.preset([*self.at, Z0 + self.half[2] + self.grip_h], [self.az], SIDE_SEED)
            self.home[HAND["right"]] = h.g.joints(.014)

    def start_joints(self, st):
        return self.home

    def failed(self, st):
        return False

    def need(self):
        """Smallest thumb force [N] that can hold the block: friction on two faces against its weight."""
        return self.mass * 9.81 / (2 * self.mu)

    def demo(self, st):
        """Press, slide, lift, hold, slight slip, firm again, set down. Phase names go to st.phase."""
        h, n = Hand(st, design("side", 2 * self.half[0], st.kin)), self.need()
        def say(name, moves):
            for a in moves:
                st.phase = name
                yield a
        yield from say("reach", h.wait(.5, gap=(.014, 0)))
        yield from say("press", h.wait(.6, force=(0, 4)))
        yield from say("press", h.wait(.4))
        yield from say("slide", h.wait(.3, force=(4, .7 * n)))
        yield from say("slide", h.shift([0, 0, .016], .8))
        yield from say("slide", h.shift([0, 0, -.016], .8))
        yield from say("lift", h.wait(.4, force=(.7 * n, 2.2 * n)))
        yield from say("lift", h.shift([0, 0, .07], .9))
        yield from say("hold", h.wait(1.0))
        z, f, F = st.pose(self.objects["block"])[0][2] - h.p[2], 2.2 * n, 2.2 * n
        while z - (st.pose(self.objects["block"])[0][2] - h.p[2]) < .0030 and f > .3 * n:      # loosen until it slides
            f -= F * CDT / 1.6
            h.fingers(0, f)
            yield from say("slip", [h.q.copy()])
        yield from say("slip", h.wait(.06, force=(f, 2.4 * n)))
        yield from say("hold again", h.wait(1.0))


TASKS = {"cube": Cube, "bottle": Bottle, "block": Block}
