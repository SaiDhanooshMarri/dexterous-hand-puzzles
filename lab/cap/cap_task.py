# Concepts used: bimanual "hold and turn" role split (Guiard 1987: the non-dominant hand holds the frame, the dominant hand acts),
# regrasping in strokes because the wrist cannot turn without end, thread friction as Coulomb + viscous drag on one joint.
"""Two hands loosen a screw cap. The left hand holds the bottle body upright on the bench, the right hand pinches the cap with thumb,
index and middle fingertip and turns it in strokes of about 55 degrees: grip, turn, let go, turn back, grip again.
The bottle and its cap are one articulated body: a free root and one revolute joint with thread friction (breakaway torque and
drag drawn per episode). The thread does not lift the cap (no helical joint in SuperDex); "loose" means turned one full turn.

    python cap_task.py demo SEED0 N         scripted teacher, prints success and turn
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from grasp import design  # noqa: E402
from kin import ARM, CFG, HAND, rot  # noqa: E402
from lab import DT, SUB  # noqa: E402
from tasks import Task  # noqa: E402

import superdex.physics as sdp  # noqa: E402

Z0, CDT = CFG["bench"]["top_z"], DT * SUB
MIR = np.diag([1., -1, 1])
BR, BH, CR, CH = .024, .14, .025, .022          # bottle radius and body height, cap radius and height [m]
AT, LEFT_AZ, RIGHT_AZ, STROKE = np.array([.34, .09]), 120, 180, 55
LAT = .012                                       # sideways offset of index and middle in the top grasp (grasp.KIND)
FING = np.sqrt(CR ** 2 - LAT ** 2)               # where those pads meet the round cap, along the pinch axis
W_HALF, SHIFT = (CR + FING) / 2, (CR - FING) / 2 - .001  # grasp designed for a flat width, centre moved towards the thumb
GOAL = 360.0                                     # degrees of turn that count as loose


def cyl(r, h, n=40, rows=7, knurl=0.0):
    z, a = np.linspace(-h / 2, h / 2, rows), np.arange(n) * 2 * np.pi / n
    rr = r * (1 + knurl * (np.arange(n) % 2))      # ribbed rim on the cap: grip ridges
    V = [[rr[i] * np.cos(t), rr[i] * np.sin(t), y] for y in z for i, t in enumerate(a)] + [[0, 0, z[0]], [0, 0, z[-1]]]
    F = []
    for i in range(rows - 1):
        for j in range(n):
            p, q = i * n + j, i * n + (j + 1) % n
            F += [[p, q, q + n], [p, q + n, p + n]]
    lo, hi, top = len(V) - 2, len(V) - 1, (rows - 1) * n
    for j in range(n):
        F += [[lo, (j + 1) % n, j], [hi, top + j, top + (j + 1) % n]]
    return np.array(V, np.float32), np.array(F, np.int32)


def draw(seed):
    """Per episode: friction of the skin on bottle and cap, thread breakaway torque and drag, bottle mass, start turn of the cap."""
    r = np.random.default_rng([seed, 31])
    br = r.uniform(.03, .10)
    return dict(mu=r.uniform(.6, 1.0), brk=br, run=br * r.uniform(.4, .8), visc=r.uniform(.002, .006),
                mass=r.uniform(.25, .55), yaw=r.uniform(0, 2 * np.pi), dx=r.uniform(-.01, .01), dy=r.uniform(-.01, .01))


class Cap(Task):
    name, arms, t_max = "cap", ("left", "right"), 40.0

    def build(self, st):
        c = sdp.ContactParams(); c.coulomb_friction_coefficient = CFG["bench"]["friction"]; c.friction_falloff_vel = CFG["physics"]["friction_falloff_speed"]
        def link(name, mesh, parent, density):
            L = sdp.ArticulatedLinkParams(); L.name, L.parent_link, L.density, L.contact = name, parent, density, c
            L.shape = sdp.create_tri_mesh_shape(coordinates=mesh[0].ravel(), connectivity=mesh[1].ravel())
            return L
        j0 = sdp.ArticulatedJointParams(); j0.type = sdp.ArticulatedJointType.FREE
        j1 = sdp.ArticulatedJointParams(); j1.type, j1.axis, j1.inertia = sdp.ArticulatedJointType.REVOLUTE, [0, 0, 1], 2e-5
        j1.parent_link_from_joint = sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0, 0, BH / 2 + CH / 2])
        self.actor = st.scene.create_articulated_actor(
            name="bottle", world_from_root=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[0, 0, Z0 + BH / 2 + .0005]),
            joints=[j0, j1], links=[link("body", cyl(BR, BH), -1, 300.0), link("cap", cyl(CR, CH, knurl=.03), 0, 600.0)])
        self.links = [st.scene.get_actor(h) for h in self.actor.get_nested_link_actors()]
        self.body, self.cap = self.links
        self.objects = {"body": self.body, "cap": self.cap}
        self._buf = sdp.DynamicArrayReal(self.actor.get_num_dofs())
        self.vol = float(np.pi * BR ** 2 * BH)

    def reset(self, st, rng, d=None):
        self.held, self.d = 0, d or draw(st.seed)
        d = self.d
        for a in self.links:
            st.set_friction(a, d["mu"])
        fp = list(self.actor.get_articulated_joint_friction_params())
        f = sdp.ArticulatedJointFrictionParams(); f.coulomb, f.stiction_extra, f.viscous = d["run"], d["brk"] - d["run"], d["visc"]
        f.falloff_vel, f.stribeck_vel = fp[1].falloff_vel, fp[1].stribeck_vel
        self.actor.set_articulated_joint_friction_params(p_list := sdp.DynamicArrayArticulatedJointFrictionParams([fp[0], f]))
        self.body.set_density(d["mass"] / self.vol)
        self.at = AT + [d["dx"], d["dy"]]
        self.actor.set_articulated_pose_from_joints([*self.at, 0.0, 0.0, 0.0, 0.0, d["yaw"]])
        self.actor.set_articulated_joint_velocities([0.0] * 7)

    def dofs(self):
        self.actor.get_articulated_pose(self._buf)
        return np.array(self._buf, float)

    def turn(self):
        """Cap angle relative to the bottle, degrees, loosening positive."""
        return float(np.degrees(self.dofs()[6] - self.d["yaw"]))

    def upright(self, st):
        return float(st.pose(self.body)[1][2, 2])

    def observe(self, st):
        p, R = st.pose(self.body)
        return np.r_[p, R[:, 0], R[:, 1], np.radians(self.turn())].astype(np.float32)

    def success(self, st):
        return self.turn() >= GOAL and self.upright(st) > .97

    def failed(self, st):
        p, _ = st.pose(self.body)
        return self.upright(st) < .8 or p[2] < Z0 - .02 or np.linalg.norm(p[:2] - self.at) > .08

    def state(self):
        return dict(held=self.held, d=self.d)

    def start_joints(self, st):
        return st.q_rest

    def demo(self, st):
        return Teacher(st, self).run()


class Teacher:
    """Scripted, knows where everything is. Left: side grasp on the body. Right: top pinch on the cap, turned in strokes."""

    def __init__(self, st, task):
        self.st, self.t, self.k = st, task, st.kin
        self.side, self.top = design("side", 2 * BR, self.k), design("top", 2 * W_HALF, self.k)
        self.q = st.cmd.copy()
        self.gl, self.fl, self.gr, self.fr = .024, 0.0, .024, 0.0
        self.worst = 0.0
        self.phase, self.live, self.strokes = "reach", None, 0    # live(): grip force of the right hand while it holds the cap

    def left_pose(self, h=.07):
        a, b = np.radians(LEFT_AZ), self.st.pose(self.t.body)[0][:2]
        p, R = self.side.wrist(MIR @ np.r_[b, Z0 + h], [np.cos(a), np.sin(a)])
        return MIR @ p, MIR @ R @ MIR

    def right_pose(self, turn, up=0.0):
        c = self.c
        a = np.radians(RIGHT_AZ); u = np.array([np.cos(a), np.sin(a), 0])
        p, R = self.top.wrist(c + SHIFT * u, u[:2])
        T = rot([0, 0, 1.], np.radians(turn))
        return c + T @ (p - c) + [0, 0, up], T @ R

    def aim(self):
        """Grip centre on the cap where it is now (the bottle may have moved in the left hand)."""
        self.c = self.st.pose(self.t.cap)[0] + [0, 0, .002]

    def fingers(self):
        self.q[HAND["left"]] = self.side.joints(self.gl, self.fl)
        self.q[HAND["right"]] = self.top.joints(self.gr, self.fr)

    def reach(self, side, p, R, T):
        """Joint-space move to an IK solution, for the long way from the parked pose."""
        x, mm, deg = self.k.ik(side, p, R, self.q, iters=150)
        q0, ids, n = self.q.copy(), ARM[side], max(1, int(T / CDT))
        for i in range(1, n + 1):
            s = i / n; s = s ** 3 * (10 - 15 * s + 6 * s * s)
            self.q[ids] = q0[ids] + s * (x[ids] - q0[ids])
            self.fingers()
            yield self.q.copy()

    def move(self, T, L=None, Rt=None, gl=None, fl=None, gr=None, fr=None):
        """Both hands at once, minimum jerk. L, Rt: wrist (p, R) targets; g*, f*: (from, to) gap / force of each hand."""
        n = max(1, int(round(T / CDT)))
        src = {s: self.k.fk(self.q, f"{s}_wrist") for s in ("left", "right")}
        for i in range(1, n + 1):
            x = i / n; s = x ** 3 * (10 - 15 * x + 6 * x * x)
            for side, tgt in (("left", L), ("right", Rt)):
                if tgt is None:
                    continue
                (p0, R0), (p1, R1) = src[side], tgt
                from kin import rotvec
                v = rotvec(R1 @ R0.T); a = np.linalg.norm(v)
                Rx = (rot(v, a * s) if a > 1e-9 else np.eye(3)) @ R0
                self.q, mm, deg = self.k.ik(side, p0 + s * (p1 - p0), Rx, self.q, iters=4)
                self.worst = max(self.worst, mm)
            for name, v in (("gl", gl), ("fl", fl), ("gr", gr), ("fr", fr)):
                if v is not None:
                    setattr(self, name, v[0] + s * (v[1] - v[0]))
            if self.live is not None and self.phase in ("squeeze", "twist"):
                self.fr = self.live()
            self.fingers()
            yield self.q.copy()

    def run(self):
        F_L, F_R = 12.0, 8.0
        pl, Rl = self.left_pose()
        out = self.side.way_out(MIR @ Rl @ MIR)
        yield from self.reach("left", pl + MIR @ out, Rl, 1.2)
        yield from self.move(.6, L=(pl, Rl))
        yield from self.move(.4, gl=(.024, 0), fl=(0, 1))
        yield from self.move(.3, fl=(1, F_L))
        self.aim()
        pr, Rr = self.right_pose(0, .05)
        yield from self.reach("right", pr, Rr, 1.2)
        n = 0
        while True:
            n += 1
            if n % 3 == 0:                                 # re-grip the body where it stands now: undoes creep and tilt
                self.phase = "regrip"
                yield from self.move(.2, gl=(0, .010), fl=(F_L, 0))
                yield from self.move(.35, L=self.left_pose())
                yield from self.move(.2, gl=(.010, 0), fl=(0, F_L))
            self.aim()
            self.phase = "approach"
            yield from self.move(.35, Rt=self.right_pose(0, 0))
            self.phase = "close"
            yield from self.move(.25, gr=(.014, 0), fr=(0, 1))
            self.phase = "squeeze"
            yield from self.move(.2, fr=(1, F_R))
            self.phase = "twist"
            yield from self.move(.7, Rt=self.right_pose(STROKE, 0))
            self.phase, self.strokes = "open", self.strokes + 1
            yield from self.move(.2, gr=(0, .014), fr=(self.fr, 0))
            self.phase = "return"
            yield from self.move(.2, Rt=self.right_pose(STROKE, .012))
            yield from self.move(.45, Rt=self.right_pose(0, .012))


_ST = []


def episode(seed, film=None):
    """One teacher episode; the station is built once per process and reused (a new one per seed leaks memory)."""
    from lab import Station
    if not _ST:
        _ST.append(Station(Cap(), ("fingertip_force", "joint_position", "joint_torque")))
    st = _ST[0]
    st.reset(seed)
    tr, done, best = st.task.demo(st), False, 0
    while not done:
        o, r, done, info = st.step(next(tr))
        best = max(best, st.task.turn())
    return info["success"], round(st.task.turn(), 1), round(info["t"], 1), info["failed"], round(st.task.upright(st), 3), st.task.d


if __name__ == "__main__":
    if sys.argv[1] == "demo":
        s0, n = int(sys.argv[2]), int(sys.argv[3])
        R = [episode(s) for s in range(s0, s0 + n)]
        for r in R:
            print(r[:5], {k: round(v, 3) for k, v in r[5].items() if k in ("mu", "brk", "mass")})
        print("success", sum(r[0] for r in R), "of", n)
