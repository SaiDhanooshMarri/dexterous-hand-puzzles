"""Skill library + feedback controller: reach, grasp, lift, carry, lower, release, retreat, each checking touch and
the bottle pose. It is the teacher for imitation learning and the skill layer the agentic planner calls.

Concepts used: damped least-squares inverse kinematics; touch-gated grasping; retry on a failed lift test.
"""
from __future__ import annotations

import mujoco
import numpy as np

import station as S
from station import palm_frame
from task import C_MAX, C_STEP, Q_STEP, Task

GRASP = dict(back=0.018, gap=0.010, z=0.012)      # bottle axis: ahead of the palm centre / beyond the palm skin / height


def rot_err(R, Rd):
    return 0.5 * sum(np.cross(R[:, i], Rd[:, i]) for i in range(3))


def rotvec(w):
    a = np.linalg.norm(w)
    if a < 1e-9:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class IK:
    def __init__(self, model):
        self.m, self.d = model, mujoco.MjData(model)
        self.bid = model.body("r_wrist").id
        self.lo, self.hi = model.jnt_range[:7, 0], model.jnt_range[:7, 1]

    def solve(self, q0, p, R, iters=12, damp=0.03):
        m, d = self.m, self.d
        q = q0.copy()
        for _ in range(iters):
            d.qpos[:7] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            pc, Rc = palm_frame(m, d, "right")
            e = np.concatenate([np.clip(p - pc, -.08, .08), 0.25 * np.clip(rot_err(Rc, R), -.4, .4)])
            if np.linalg.norm(e) < 2e-4:
                break
            Jp, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, Jp, Jr, pc, self.bid)
            J = np.vstack([Jp[:, :7], 0.25 * Jr[:, :7]])
            dq = J.T @ np.linalg.solve(J @ J.T + damp ** 2 * np.eye(6), e)
            N = np.eye(7) - np.linalg.pinv(J, rcond=0.05) @ J
            q = np.clip(q + dq + N @ (0.05 * (S.HOME_READY - q)), self.lo, self.hi)
        return q, float(np.linalg.norm(p - pc))


def grasp_frame(yaw_deg):
    """Palm rotation: fingers horizontal at yaw_deg (0 = straight ahead, + = to the left), thumb up, palm to the left."""
    a = np.radians(yaw_deg)
    f = np.array([np.cos(a), np.sin(a), 0.0])
    n = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.column_stack([[0, 0, 1.0], n, f])


class Skills:
    """policy(task) -> action; phases advance on measured state, so it can be queried from any visited state."""

    def __init__(self, task: Task, yaw=8.0):
        self.t, self.ik, self.yaw = task, IK(task.m), yaw
        self.reset()

    def reset(self):
        self.phase, self.t0, self.retries, self.cmd, self.log = "pre", 0, 0, None, []
        self.rel = None
        self.tilt, self.corr = np.zeros(3), np.zeros(3)

    def go(self, ph):
        self.log.append((round(self.t.k * 0.04, 2), ph))
        self.phase, self.t0 = ph, self.t.k

    def hand_goal(self, b, dn=0.0, dz=0.0):
        """Palm pose that puts the bottle axis (b) into the grasp; dn: extra distance along the palm normal."""
        R = grasp_frame(self.yaw)
        n, f = R[:, 1], R[:, 2]
        p = b - n * (S.BOTTLE_R + GRASP["gap"] + 0.018 + dn) - f * GRASP["back"]
        p[2] = b[2] + GRASP["z"] + dz
        return p, R

    def track(self, p, R, v=0.30):
        """Joint increments that move the commanded palm toward the goal at speed v. The command is recovered from the
        joint targets, and the servo sag (command - measured palm) is added to the goal."""
        t = self.t
        pc, Rc = palm_frame(t.m, t.d, "right")
        d = self.ik.d
        d.qpos[:7] = t.q_t
        mujoco.mj_kinematics(t.m, d)
        pq, Rq = palm_frame(t.m, d, "right")
        sag = np.clip(pq - pc, -0.02, 0.02) if np.linalg.norm(t.d.qvel[:7]) < 0.6 else 0.0
        e = p + sag - pq
        n = np.linalg.norm(e)
        q, _ = self.ik.solve(t.q_t.copy(), pq + e * min(1.0, v * 0.04 / max(n, 1e-9)), R)
        return np.clip((q - t.q_t) / Q_STEP, -1, 1), np.linalg.norm(p - pc), np.linalg.norm(rot_err(Rc, R))

    def rel_now(self, b, pc):
        """Bottle position relative to the palm, low-pass filtered (measured grip, not assumed)."""
        self.rel = 0.7 * self.rel + 0.3 * (b - pc)
        return self.rel

    def act(self):
        t = self.t
        b, Rb = t.bottle()
        f = t.touch()
        T = (t.k - self.t0) * 0.04
        a = np.zeros(12)
        close = np.zeros(5)
        goal = np.array([*t.goal, t.rest_z])
        pc, _ = palm_frame(t.m, t.d, "right")
        tips = f[:5].copy(); tips[0] = max(f[0], f[5])
        if self.phase == "pre":
            p, R = self.hand_goal(b, dn=0.07)
            a[:7], n, r = self.track(p, R, v=0.35)
            close[:] = -1
            if n < 0.015 and r < 0.08 or T > 2.5:
                self.go("reach")
        elif self.phase == "reach":
            p, R = self.hand_goal(b)
            a[:7], n, r = self.track(p, R, v=0.14)
            if n < 0.006 or T > 1.6 or f.max() > 1.0:
                self.go("close")
        elif self.phase == "close":
            p, R = self.hand_goal(b)
            a[:7], n, r = self.track(p, R, v=0.05)
            close = np.where(tips < 2.5, 0.55, 0.0)
            if ((tips > 1.0).sum() >= 3 and tips[0] > 1.0 and T > 0.5) or T > 1.8:
                self.rel = self.rel0 = b - pc
                self.lift_from = b.copy()
                self.go("lift")
        elif self.phase in ("lift", "carry", "lower"):
            z = Rb[:, 2]                                         # keep the bottle upright: undo its measured tilt
            self.tilt = 0.8 * self.tilt + 0.2 * np.cross(z, [0, 0, 1.0])
            self.corr = np.clip(self.corr + 0.12 * self.tilt, -0.35, 0.35)
            R = rotvec(self.corr) @ grasp_frame(self.yaw)
            close = np.clip((np.where(np.arange(5) == 0, 6.0, 4.0) - tips) / 6.0, -0.15, 0.5)
            top = t.rest_z + 0.085
            if self.phase == "lift":
                tgt = np.array([self.lift_from[0], self.lift_from[1], top])
            elif self.phase == "carry":
                tgt = np.array([goal[0], goal[1], top])
            else:
                tgt = goal + [0, 0, -0.004]
            a[:7], n, r = self.track(tgt - self.rel_now(b, pc), R, v=0.30 if self.phase == "carry" else 0.18)
            if self.phase != "lower" and T > 0.5 and b[2] - pc[2] < self.rel0[2] - 0.035:      # bottle stayed behind
                self.retries += 1
                self.go("open")
            elif self.phase == "lift" and b[2] > top - 0.02:
                self.go("carry")
            elif self.phase == "carry" and np.linalg.norm(b[:2] - goal[:2]) < 0.008:
                self.go("lower")
            elif self.phase == "lower" and (b[2] - t.rest_z < 0.0025 or T > 2.0):
                self.go("release")
        elif self.phase == "release":
            close[:] = -0.5
            if f.max() < 0.02 and T > 0.6 or T > 1.2:
                self.go("retreat")
        elif self.phase in ("retreat", "open"):
            close[:] = -1
            p, R = self.hand_goal(b, dn=0.07)
            a[:7], n, r = self.track(p, R, v=0.2)
            off = np.linalg.norm(b[:2] - goal[:2]) > 0.028
            if self.phase == "open" and T > 0.8 or self.phase == "retreat" and T > 0.7 and off and b[2] < t.rest_z + 0.01:
                self.corr = np.zeros(3)                          # badly placed or lost: pick it up again
                self.retries += self.phase == "retreat"
                self.go("pre")
        a[7:] = close
        return a


def run(seed, jitter=0.04, task=None, verbose=False, render=None):
    t = task or Task(jitter)
    t.reset(seed)
    sk = Skills(t)
    done, frames = False, []
    while not done:
        a = sk.act()
        _, done, info = t.step(a)
        if render is not None and t.k % 2 == 0:
            frames.append(render(t))
    info["retries"], info["phases"] = sk.retries, sk.log
    return info, frames


if __name__ == "__main__":
    import sys, time
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0, t = time.time(), Task()
    ok = 0
    for s in range(n):
        i, _ = run(s, task=t)
        ok += i["success"]
        print(s, "OK " if i["success"] else "FAIL", f"t={i['t']:.1f} err={i['goal_err'] * 1000:.0f}mm h={i['h'] * 1000:.0f} maxh={i['max_h'] * 1000:.0f} up={i['up']:.2f} fmax={i['fmax']:.1f} retries={i['retries']}", i["phases"])
    print(f"RESULT {ok}/{n} in {time.time() - t0:.0f}s")
