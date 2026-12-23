"""Full robot: OpenArm + Wuji hand solves the shape-sorter (top-lid shapes) in SuperDex.

For each shape lying on the table: pick it up, measure how it sits in the hand (touch),
turn the wrist so the shape lines up with its hole, hover just above the lid, then lower it in -
either 'scripted' (trust the estimate, push down) or with the trained 'rl' touch policy
(the same policy trained with the compliant wrist, now steering the real hand) - and let go.

  python openarm_shape_sorter.py --mode scripted --shapes triangle
  python openarm_shape_sorter.py --mode rl --shapes triangle,square,cross --log
Shape-sorter asset (c) Meta Platforms, Inc. and affiliates, CC-BY-4.0.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))

import superdex.physics as sdp  # noqa: E402

import openarm_pick_place as opp  # noqa: E402
from shape_box import add_shape_box, goal_pose, qmul, qrot, qz, solved_poses  # noqa: E402
from shape_insert_env import yaw_between  # noqa: E402
from pinch_probe import PINCH_CLOSED  # noqa: E402

PINCH_LOCAL = [0.012, 0.052, -0.098]          # pinch centre in the wrist frame (measured, pinch_probe.py)

BOX = np.array([0.36, -0.08, opp.TABLE_Z])
GRASP_ABOVE_TOP = float(os.environ.get("GRASP_ABOVE_TOP", -0.010))
PRESS_DEPTH = float(os.environ.get("PRESS_DEPTH", -0.045))     # grasp-point height vs piece top when pressing (palm ~5 cm above it)   # grasp point vs piece top: hold it by its top
SYM = {"triangle": 120.0, "square": 90.0, "cross": 90.0}       # rotational symmetry of each shape
LID_TOP = opp.TABLE_Z + 0.1275
LOG_EVERY = 4


def wrap_sym(yaw, period_deg):
    p = np.radians(period_deg)
    return (yaw + p / 2) % p - p / 2


class ShapeSorterRobot(opp.OpenArmPickPlace):
    def __init__(self, rng, shapes, belief_mm=0.0, belief_deg=0.0):
        self.shape_names, self.belief_mm, self.belief_deg = shapes, belief_mm, belief_deg
        super().__init__(rng, grasp_local=PINCH_LOCAL, hand_closed=PINCH_CLOSED)

    def setup_objects(self, r):
        self.pick, self.place = np.zeros(3), np.zeros(3)
        sp = solved_poses()
        table_spots = [np.array([0.30, -0.27]), np.array([0.38, -0.29]), np.array([0.44, -0.24])]
        pieces = {}
        self.start_yaw = {}
        for i, n in enumerate(self.shape_names):
            t, q = sp[n]
            yaw0 = r.uniform(-0.5, 0.5)
            self.start_yaw[n] = yaw0
            xy = table_spots[i] + r.uniform(-0.01, 0.01, 2)
            pieces[n] = (np.array([xy[0], xy[1], opp.TABLE_Z + 0.045]), qmul(qz(yaw0), q))
        self.actors = add_shape_box(self.scene, BOX, pieces)
        self.pieces = {n: self.actors[n] for n in self.shape_names}

    # -- state of a piece ---------------------------------------------------
    def piece_com(self, n):
        return np.asarray(self.pieces[n].get_center_of_mass_transform().translation, float)

    def piece_q(self, n):
        return np.asarray(self.pieces[n].get_center_of_mass_transform().rotation, float)

    def piece_bottom(self, n):
        return float(self.pieces[n].get_aabb_world().min[2])

    def set_wrist_yaw(self, yaw):
        q = qmul(qz(yaw), opp.hand_down_quat(opp.FINGER_TILT_DEG))
        self.ik_rot.set_target_rotation(q.tolist())
        self.wrist_yaw = yaw


def run(mode="scripted", shapes=("triangle",), seed=0, log=False, verbose=True, belief_mm=4.0, belief_deg=8.0):
    rng = np.random.default_rng(seed)
    env = ShapeSorterRobot(rng, list(shapes))
    env.wrist_yaw = 0.0
    policy = None
    if mode == "rl":
        from train_insert import RUN, rl_policy
        policy = rl_policy(RUN / "best")
    frames = {k: [] for k in ("joints", "pieces", "phase", "grip")} if log else None
    state = dict(grip=0.0, target=env.grasp_point(), step=0, phase="settle")

    def go(target, seconds, grip_to=None, yaw_to=None):
        start, g0, y0 = state["target"].copy(), state["grip"], env.wrist_yaw
        n = max(1, int(round(seconds / opp.DT)))
        for k in range(n):
            s = (k + 1) / n
            sm = s * s * (3 - 2 * s)
            if yaw_to is not None:
                env.set_wrist_yaw(y0 + (yaw_to - y0) * sm)
            grip = g0 + ((grip_to if grip_to is not None else g0) - g0) * s
            q = env.command(env.solve(start + (target - start) * sm), grip)
            env.target.pose_dofs = sdp.DynamicArrayReal(q.tolist())
            env.ctrl.compute_output(env.obsv, env.target)
            env.scene.step(opp.DT)
            state["step"] += 1
            state["grip"] = grip
            if frames is not None and state["step"] % LOG_EVERY == 0:
                frames["joints"].append(env.joints().astype(np.float32))
                frames["pieces"].append(np.concatenate([np.concatenate([env.piece_com(p), env.piece_q(p)]) for p in env.shape_names]))
                frames["phase"].append(state["phase"])
                frames["grip"].append(grip)
        state["target"] = np.asarray(target, float).copy()

    results = {}
    go(state["target"], 0.6)                                  # let the pieces settle
    sp = solved_poses()
    for n in shapes:
        t_goal, q_goal = goal_pose(n, BOX)
        com_local = np.asarray(env.pieces[n].get_rigid_center_of_mass_local(), float)
        goal_com = t_goal + qrot(q_goal, com_local)
        # 1. pick: grasp a little above the piece's centre, wrist turned to the piece's yaw
        c = env.piece_com(n)
        yaw_piece = yaw_between(env.piece_q(n), sp[n][1])
        top = float(env.pieces[n].get_aabb_world().max[2])
        grasp = np.array([c[0], c[1], top + GRASP_ABOVE_TOP])
        state["phase"] = f"pick {n}"
        go(grasp + [0, 0, 0.10], 1.6, grip_to=0.0, yaw_to=float(yaw_piece))
        go(grasp, 1.0)
        go(grasp, 1.0, grip_to=1.0)
        go(grasp + [0, 0, 0.10], 0.8)
        if verbose:
            wq = np.asarray(env.wrist.get_root_transform().rotation, float)
            actual = yaw_between(wq, opp.hand_down_quat(opp.FINGER_TILT_DEG))
            print(f"    wrist yaw commanded {np.degrees(env.wrist_yaw):6.1f}  actual {np.degrees(actual):6.1f}  piece yaw {np.degrees(yaw_between(env.piece_q(n), sp[n][1])):6.1f}"
                  f"  piece bottom below fingers? lifted {env.piece_bottom(n) - opp.TABLE_Z:.3f} m", flush=True)
        # 2. carry high, above the hole
        hover_xy = goal_com[:2]
        go(np.array([hover_xy[0], hover_xy[1], LID_TOP + 0.12]), 1.6)
        # 3. touch estimate of how the piece sits in the hand (+ realistic estimate error)
        hold = env.piece_com(n) - env.grasp_point()
        yaw_in_hand = wrap_sym(yaw_between(env.piece_q(n), q_goal) - env.wrist_yaw, SYM[n])
        err_r = rng.uniform(0, belief_mm) / 1000
        err_a = rng.uniform(0, 2 * np.pi)
        est_err = np.array([err_r * np.cos(err_a), err_r * np.sin(err_a), 0])
        yaw_err = np.radians(rng.uniform(-belief_deg, belief_deg))
        new_yaw = -yaw_in_hand + yaw_err                           # turn so the piece matches the hole
        # wrist turns -> the held piece swings around the grasp point: rotate the offset too
        hold_rot = qrot(qz(new_yaw - env.wrist_yaw), hold)
        bottom_below_com = env.piece_com(n)[2] - env.piece_bottom(n)
        hover = goal_com - hold_rot + est_err
        hover[2] = LID_TOP + bottom_below_com + 0.004 - hold_rot[2]
        state["phase"] = f"align {n}"
        go(hover + [0, 0, 0.05], 1.2, yaw_to=float(new_yaw))
        go(hover, 0.8)
        if verbose:   # how well is the piece lined up just before inserting?
            pq = env.piece_q(n)
            rel = qmul(pq, np.array([-q_goal[0], -q_goal[1], -q_goal[2], q_goal[3]]))      # piece vs solved orientation
            tilt = np.degrees(np.arccos(np.clip(qrot(rel, [0, 0, 1])[2], -1, 1)))
            yerr = np.degrees(wrap_sym(yaw_between(pq, q_goal), SYM[n]))
            xy = (env.piece_com(n)[:2] - goal_com[:2]) * 1000
            print(f"    before insert: xy error {np.round(xy, 1)} mm, twist error {yerr:.1f} deg, TILT {tilt:.1f} deg, "
                  f"bottom {1000 * (env.piece_bottom(n) - LID_TOP):.1f} mm above lid", flush=True)
        # 4. insert
        state["phase"] = f"insert {n}"
        t_ins = time.perf_counter()
        if mode == "scripted":
            go(hover - [0, 0, 0.02], 1.5)
        else:
            from shape_insert_env import STEP_MM, STEP_DEG, TOP_SHAPES
            cmd = np.zeros(4)
            prev = np.zeros(4, np.float32)
            contact_z = LID_TOP + bottom_below_com
            for k in range(100):
                p = env.piece_com(n)
                depth = contact_z - p[2]
                if depth > 0.008:
                    break
                F = np.asarray(env.pieces[n].get_contact_force_world(), float) if False else np.zeros(3)
                obs = np.zeros(19, np.float32)
                obs[0:4] = [cmd[0] * 100, cmd[1] * 100, np.degrees(cmd[2]) / 10, (hover[2] - hold_rot[2] * 0 + cmd[3] - (contact_z - bottom_below_com * 0) + 0) * 0]
                obs[11] = depth * 100
                obs[12 + TOP_SHAPES.index(n)] = 1
                obs[15:19] = prev
                a = np.clip(policy(None, obs, {}), -1, 1)
                prev = a.astype(np.float32)
                cmd += [a[0] * STEP_MM / 1000, a[1] * STEP_MM / 1000, np.radians(a[2] * STEP_DEG), a[3] * STEP_MM / 1000]
                go(hover + [cmd[0], cmd[1], cmd[3]], 0.05, yaw_to=float(new_yaw + cmd[2]))
        # 5. let go and back off
        depth = (LID_TOP + bottom_below_com) - env.piece_com(n)[2]
        state["phase"] = f"release {n}"
        go(state["target"] - [0, 0, 0.003], 0.8, grip_to=0.0)       # open slowly while easing down
        # 6. press: like a person, push the piece home with the open hand (palm sits ~5 cm above the grasp point)
        state["phase"] = f"press {n}"
        here = state["target"].copy()
        go(here + [0, 0, 0.03], 0.5)
        top = float(env.pieces[n].get_aabb_world().max[2])
        pc = env.piece_com(n)
        press_at = np.array([pc[0], pc[1], top - PRESS_DEPTH])
        go(press_at + [0, 0, 0.03], 0.5)
        go(press_at, 0.8)
        go(press_at + [0, 0, 0.12], 0.8)
        go(state["target"], 0.4)
        pcom = env.piece_com(n)
        inside = bool(pcom[2] < LID_TOP - 0.01 and np.all(np.abs(pcom[:2] - BOX[:2]) < 0.065))   # below the lid AND within the box walls
        results[n] = dict(inside=bool(inside), depth_at_release_mm=round(depth * 1000, 1))
        if verbose:
            print(f"  {n:8s}: {'IN THE BOX' if inside else 'not in'}  (depth before release {depth * 1000:.1f} mm, "
                  f"in-hand yaw {np.degrees(yaw_in_hand):.0f} deg, estimate error {err_r * 1000:.1f} mm / {np.degrees(yaw_err):.0f} deg)", flush=True)
    env.close()
    if frames is not None:
        frames = {k: np.asarray(v) for k, v in frames.items()}
    return results, frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="scripted", choices=["scripted", "rl"])
    ap.add_argument("--shapes", default="triangle")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perfect", action="store_true", help="no estimate error")
    ap.add_argument("--log", action="store_true")
    a = ap.parse_args()
    sdp.initialize(num_worker_threads=0)
    try:
        res, fr = run(a.mode, a.shapes.split(","), a.seed, a.log, belief_mm=0 if a.perfect else 4.0,
                      belief_deg=0 if a.perfect else 8.0)
        if fr is not None:
            out = HERE / "data_sorter"
            out.mkdir(exist_ok=True)
            np.savez_compressed(out / f"{a.mode}_{a.seed}.npz", **fr, shapes=np.array(a.shapes.split(",")))
    finally:
        sdp.shutdown()
