"""RL environment: insert a shape into the shape-sorter lid BY FEEL (SuperDex physics).

Situation: the hand holds a shape (triangle / square / cross) just above where it BELIEVES the
matching hole is. The belief is wrong by up to 7 mm and 12 degrees (realistic hand-eye error),
and the hole clearance is only ~1-4 mm, so simply pushing down fails. Like a person, the policy
must press the shape onto the lid, FEEL how it catches (wrist force / torque, how the shape is
pushed aside), and wiggle / slide / twist until it drops into the hole.

The shape is held by a compliant "wrist" (3 springy pivots, like fingers holding it). The
policy commands small moves of that wrist; it never sees the true hole position.

Observation (19):
  commanded offset from the believed hole: x, y [cm], yaw [10 deg], height above lid contact [cm]
  wrist force x, y, z [N] and twist torque z [N*cm]        <- touch
  shape deflection from the command: x, y [mm], yaw [deg] <- how the fingers feel it being pushed
  depth of the shape below the lid contact height [cm]
  shape type one-hot (3), previous action (4)
Action (4), each in [-1, 1]: move x, move y (1.5 mm), twist (1.5 deg), move down/up (1.5 mm)
Reward: +10 when the shape is 1.5 cm into the hole, + depth progress, -0.02 per step,
        a small penalty for pressing harder than 4 N.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shape_box import ASSETS, PREFAB, goal_pose, qmul, qrot, qz  # noqa: E402

TOP_SHAPES = ["triangle", "square", "cross"]
DT, SUB = 0.005, 10                       # physics 200 Hz, control 20 Hz
STEP_MM, STEP_DEG = 1.5, 1.5
MAX_ERR_MM, MAX_ERR_DEG = 7.0, 12.0
PIVOTS = ([0.02, 0, 0], [-0.02, 0, 0], [0, 0.02, 0])
STIFF, DAMP = 200.0, 3.0
SUCCESS_DEPTH = 0.015


def yaw_between(q, q0):
    d = qmul(q, np.array([-q0[0], -q0[1], -q0[2], q0[3]]))
    return 2 * np.arctan2(d[2], d[3])


class ShapeInsertEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, shapes=TOP_SHAPES, max_steps=100, seed=None):
        import superdex.physics as sdp
        self.sdp = sdp
        if not getattr(ShapeInsertEnv, "_sdp_ready", False):
            sdp.initialize(num_worker_threads=0)
            ShapeInsertEnv._sdp_ready = True
        self.shapes, self.max_steps = list(shapes), max_steps
        self.observation_space = gym.spaces.Box(-10, 10, (19,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (4,), np.float32)
        self.rng = np.random.default_rng(seed)
        self.worlds = {s: self._make_world(s) for s in self.shapes}

    def _make_world(self, name):
        from shape_box import add_shape_box
        sdp = self.sdp
        sc = sdp.create_scene(f"insert {name}")
        sc.set_gravity([0, 0, -9.81])
        t, q = goal_pose(name, np.zeros(3))
        a = add_shape_box(sc, np.zeros(3), {name: (t + [0, 0, 0.06], q)})[name]
        com_local = np.asarray(a.get_rigid_center_of_mass_local(), float)
        goal_com = t + qrot(q, com_local)
        cons = []
        for lp in PIVOTS:
            c = sc.create_rigid_pivot_to_rigid_target_constraint(
                actor=a.get_handle(), local_position=list(lp), stiffness=STIFF, damping=DAMP,
                target_transform=sdp.TransformRT(rotation=list(q), translation=(goal_com + [0, 0, 0.06]).tolist()))
            c.register_query(sdp.QueryType.CONSTRAINT_FORCE)
            cons.append(c)
        # height of the COM when the shape's bottom touches the lid (for the goal orientation)
        self._teleport(sc, a, cons, goal_com + [0, 0, 0.06], q)
        bb = a.get_aabb_world()
        bottom_to_com = (goal_com[2] + 0.06) - bb.min[2]
        contact_z = 0.1275 + bottom_to_com
        return dict(scene=sc, actor=a, cons=cons, goal_com=goal_com, q_goal=q, contact_z=contact_z)

    def _teleport(self, sc, a, cons, p, q):
        sdp = self.sdp
        a.set_center_of_mass_transform(sdp.TransformRT(rotation=list(q), translation=list(map(float, p))))
        a.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        for c in cons:
            c.set_target_position(list(map(float, p)))
            c.set_target_rotation(list(map(float, q)))

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        o = options or {}
        self.name = o.get("shape", self.shapes[self.rng.integers(len(self.shapes))])
        self.w = self.worlds[self.name]
        r = self.rng.uniform(0, MAX_ERR_MM) / 1000 if "err_mm" not in o else o["err_mm"] / 1000
        ang = self.rng.uniform(0, 2 * np.pi)
        self.belief_err = np.array([r * np.cos(ang), r * np.sin(ang)])
        self.yaw_err = np.radians(o.get("err_deg", self.rng.uniform(-MAX_ERR_DEG, MAX_ERR_DEG)))
        # the believed hole = true hole + error; the hand starts 3 mm above the lid at the belief
        self.cmd = np.array([0.0, 0.0, 0.0, 0.003])        # offset x, y, yaw, height above contact
        self.prev_a = np.zeros(4, np.float32)
        self.steps, self.depth_best = 0, 0.0
        self._apply_cmd(teleport=True)
        for _ in range(20):
            self.w["scene"].step(DT)
        return self._obs(), {}

    def _cmd_pose(self):
        g = self.w
        p = g["goal_com"].copy()
        p[:2] += self.belief_err + self.cmd[:2]
        p[2] = g["contact_z"] + self.cmd[3]
        q = qmul(qz(self.yaw_err + self.cmd[2]), g["q_goal"])
        return p, q

    def _apply_cmd(self, teleport=False):
        p, q = self._cmd_pose()
        if teleport:
            self._teleport(self.w["scene"], self.w["actor"], self.w["cons"], p, q)
        else:
            for c in self.w["cons"]:
                c.set_target_position(list(map(float, p)))
                c.set_target_rotation(list(map(float, q)))

    def _state(self):
        a = self.w["actor"]
        m = a.get_center_of_mass_transform()
        return np.asarray(m.translation, float), np.asarray(m.rotation, float)

    def _wrist(self):
        p, q = self._state()
        F, Tz = np.zeros(3), 0.0
        for lp, c in zip(PIVOTS, self.w["cons"]):
            try:
                f = np.asarray(c.get_force(), float)[:3]
            except Exception:
                f = np.zeros(3)
            F += f
            r = qrot(q, lp)
            Tz += r[0] * f[1] - r[1] * f[0]
        return F, Tz

    def _obs(self):
        p, q = self._state()
        pc, qc = self._cmd_pose()
        F, Tz = self._wrist()
        depth = self.w["contact_z"] - p[2]
        dyaw = yaw_between(q, qc)
        shape1h = np.eye(len(TOP_SHAPES))[TOP_SHAPES.index(self.name)]
        o = np.concatenate([[self.cmd[0] * 100, self.cmd[1] * 100, np.degrees(self.cmd[2]) / 10, self.cmd[3] * 100],
                            np.clip(F, -20, 20) / 2, [np.clip(Tz * 100, -20, 20) / 2],
                            (p[:2] - pc[:2]) * 1000, [np.degrees(dyaw)], [depth * 100], shape1h, self.prev_a])
        return np.clip(o, -10, 10).astype(np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        self.cmd[0] += a[0] * STEP_MM / 1000
        self.cmd[1] += a[1] * STEP_MM / 1000
        self.cmd[2] += np.radians(a[2] * STEP_DEG)
        self.cmd[3] += a[3] * STEP_MM / 1000
        self.cmd[:2] = np.clip(self.cmd[:2], -0.012, 0.012)
        self.cmd[2] = np.clip(self.cmd[2], -np.radians(20), np.radians(20))
        self.cmd[3] = np.clip(self.cmd[3], -0.03, 0.01)
        self._apply_cmd()
        for _ in range(SUB):
            self.w["scene"].step(DT)
        self.steps += 1
        self.prev_a = a.astype(np.float32)
        p, _ = self._state()
        depth = self.w["contact_z"] - p[2]
        F, _ = self._wrist()
        rew = -0.02 + 5.0 * max(0.0, depth - self.depth_best) * 100 / 100
        self.depth_best = max(self.depth_best, depth)
        if np.linalg.norm(F) > 4.0:
            rew -= 0.05
        success = depth > SUCCESS_DEPTH
        if success:
            rew += 10.0
        trunc = self.steps >= self.max_steps
        return self._obs(), float(rew), bool(success), bool(trunc), dict(success=success, depth=depth,
                                                                          shape=self.name)


# ----------------------------------------------------------------------
def blind_push(env, obs):
    """Baseline 1: trust the belief, push straight down."""
    return np.array([0, 0, 0, -1.0])


class SpiralSearch:
    """Baseline 2 (classic industrial peg-in-hole): press down and move in a growing spiral,
    with a small twist dither, until the shape drops in."""

    def __init__(self):
        self.k = 0

    def __call__(self, env, obs):
        depth_cm = obs[11]
        if depth_cm > 0.4:                                # caught in the hole: stop searching, push in
            return np.array([0, 0, 0, -1.0])
        self.k += 1
        t = self.k * 0.35
        r = min(10.0, 0.6 * t)                            # mm
        target = np.array([r * np.cos(t), r * np.sin(t)])
        cur = env.cmd[:2] * 1000
        dxy = np.clip((target - cur) / STEP_MM, -1, 1)
        twist = np.sin(self.k * 0.9)
        down = -1.0 if obs[3] > -0.8 else 0.0             # keep the command ~8 mm below contact (~2-4 N press)
        return np.array([dxy[0], dxy[1], twist, down])


if __name__ == "__main__":
    import time
    env = ShapeInsertEnv(seed=0)
    for name, make in [("blind push", lambda: blind_push), ("spiral search", SpiralSearch)]:
        res = {s: [] for s in TOP_SHAPES}
        t0 = time.time()
        for ep in range(30):
            obs, _ = env.reset(seed=ep, options=dict(shape=TOP_SHAPES[ep % 3]))
            pol = make()
            done = trunc = False
            while not (done or trunc):
                obs, r, done, trunc, info = env.step(pol(env, obs))
            res[info["shape"]].append((info["success"], env.steps))
        line = "  ".join(f"{s}: {np.mean([x[0] for x in v]) * 100:3.0f}% ({np.mean([x[1] for x in v if x[0]] or [0]) / 20:.1f}s)"
                         for s, v in res.items())
        print(f"{name:14s} {line}   [{time.time() - t0:.0f}s]", flush=True)
