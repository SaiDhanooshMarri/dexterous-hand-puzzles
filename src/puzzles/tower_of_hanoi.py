"""Puzzle: TOWER OF HANOI with the full OpenArm + Wuji hand (SuperDex physics).

Three wooden blocks of different sizes (6, 5, 4 cm) start stacked on spot A (largest at the
bottom). Goal: move the whole tower to spot C. Rules: move one block at a time, only the top
block of a stack, and never put a bigger block on a smaller one.

  PLANNER  - classic recursive solution -> 2^n - 1 moves (7 for 3 blocks)
  HAND     - for each move: power-grasp the top block, lift above the stacks, carry, measure
             how the block sits in the hand, lower it exactly onto the target stack, let go.
  CHECK    - after every move the actual stacks are measured from the physics and compared
             with the plan (a block that fell or landed off-centre is reported).

  python tower_of_hanoi.py                 # run, print each move
  python tower_of_hanoi.py --log           # also save data_hanoi/run_<seed>.npz for the video
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))
import superdex.physics as sdp  # noqa: E402

import openarm_pick_place as opp  # noqa: E402
from materials import MATERIALS, spawn_cube  # noqa: E402

SIZES = {"big": 0.058, "medium": 0.054, "small": 0.050}   # 5-6.5 cm: the range the Wuji power grasp holds upright
ORDER = ["big", "medium", "small"]                 # bottom -> top at the start
SPOTS = {"A": np.array([0.33, -0.31]), "B": np.array([0.41, -0.20]), "C": np.array([0.34, -0.08])}
GRIP = {"big": float(os.environ.get("GRIP_BIG", 1.0)), "medium": float(os.environ.get("GRIP_MED", 1.0)),
        "small": float(os.environ.get("GRIP_SMALL", 1.0))}                                     # tighter closure for smaller blocks
CLEAR = opp.TABLE_Z + 0.22                         # carry height (world z): clears the tallest stack
LOG_EVERY = 4
TIGHT = float(os.environ.get("TIGHT", 1.5))           # grip after the lift
LEVEL_ITERS = int(os.environ.get("LEVEL_ITERS", 3))
WRIST_DOWN = np.asarray(opp.hand_down_quat(opp.FINGER_TILT_DEG), float)
DEBUG = os.environ.get("HANOI_DEBUG") == "1"


def tilt(q):
    """Angle between the block's z axis and world up (0 = upright; cubes are symmetric, so use the axis closest to up)."""
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return float(np.degrees(np.arccos(np.clip(np.abs(R[2]).max(), -1, 1))))
GRASP_UP = float(os.environ.get("GRASP_UP", 0.018))     # grasp above the block centre: fingers must not reach the block below
PRESHAPE = float(os.environ.get("PRESHAPE", 0.6))
GRASP_DX = float(os.environ.get("GRASP_DX", 0.0))     # put the hand this far in front (+x) of the block: closing pulls the block back      # hand partly closed while descending (narrower)


def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def level_correction(q_block, frac=1.0):
    """World-frame rotation (xyzw) that turns the cube's most-vertical face normal back to straight up."""
    R = quat_to_R(q_block)
    i = int(np.argmax(np.abs(R[2])))
    a = R[:, i] * np.sign(R[2, i])
    axis = np.cross(a, [0.0, 0.0, 1.0])
    n = np.linalg.norm(axis)
    if n < 1e-6:
        return np.array([0, 0, 0, 1.0]), 0.0
    ang = np.arccos(np.clip(a[2], -1, 1)) * frac
    axis /= n
    return np.concatenate([axis * np.sin(ang / 2), [np.cos(ang / 2)]]), float(np.degrees(ang))


def hanoi(n, src, dst, via, moves):
    if n == 0:
        return moves
    hanoi(n - 1, src, via, dst, moves)
    moves.append((src, dst))
    hanoi(n - 1, via, dst, src, moves)
    return moves


class HanoiRobot(opp.OpenArmPickPlace):
    def setup_objects(self, r):
        self.pick, self.place = np.zeros(3), np.zeros(3)
        self.blocks = {}                       # the tower is built once the hand has moved clear

    def build_tower(self):
        z = opp.TABLE_Z
        for name in ORDER:
            s = SIZES[name]
            c = np.array([SPOTS["A"][0], SPOTS["A"][1], z + s / 2 + 0.0005])
            self.blocks[name] = spawn_cube(self.scene, MATERIALS["wood"], c, size=s, name=name)
            z += s + 0.001

    def centre(self, name):
        bb = self.blocks[name].get_aabb_world()
        return (np.asarray(bb.min, float) + np.asarray(bb.max, float)) / 2

    def lowest(self, name):
        return float(self.blocks[name].get_aabb_world().min[2])

    def quat(self, name):
        return np.asarray(self.blocks[name].get_center_of_mass_transform().rotation, float)


def measured_stacks(env):
    """Which blocks sit at which spot (nearest spot within 4 cm), bottom -> top."""
    st = {k: [] for k in SPOTS}
    for n in SIZES:
        c = env.centre(n)
        d = {k: np.linalg.norm(c[:2] - v) for k, v in SPOTS.items()}
        k = min(d, key=d.get)
        if d[k] < 0.04:
            st[k].append((c[2], n))
    return {k: [n for _, n in sorted(v)] for k, v in st.items()}


def run(seed=0, log=False, verbose=True):
    rng = np.random.default_rng(seed)
    opp.FINGER_STIFF = 3.0
    env = HanoiRobot(rng)
    frames = {k: [] for k in ("joints", "blocks", "move")} if log else None
    st = dict(target=env.grasp_point(), grip=0.0, step=0, move=-1, wrist_q=WRIST_DOWN.copy())

    def go(target, seconds, grip_to=None):
        start, g0 = st["target"].copy(), st["grip"]
        n = max(1, int(round(seconds / opp.DT)))
        for k in range(n):
            s = (k + 1) / n
            sm = s * s * (3 - 2 * s)
            g = g0 + ((grip_to if grip_to is not None else g0) - g0) * s
            q = env.command(env.solve(start + (target - start) * sm), g)
            env.target.pose_dofs = sdp.DynamicArrayReal(q.tolist())
            env.ctrl.compute_output(env.obsv, env.target)
            env.scene.step(opp.DT)
            st["step"] += 1
            st["grip"] = g
            if frames is not None and env.blocks and st["step"] % LOG_EVERY == 0:
                frames["joints"].append(env.joints().astype(np.float32))
                frames["blocks"].append(np.concatenate([np.concatenate([env.centre(b), env.quat(b)]) for b in ORDER]))
                frames["move"].append(st["move"])
        st["target"] = np.asarray(target, float).copy()

    go(np.array([0.30, -0.05, CLEAR]), 1.2)               # move the hand clear of the table first
    env.build_tower()
    go(st["target"], 0.5)                                   # let the tower settle
    plan = hanoi(len(ORDER), "A", "C", "B", [])
    stacks = {"A": list(ORDER), "B": [], "C": []}          # the planner's belief
    if verbose:
        print(f"plan ({len(plan)} moves): " + "  ".join(f"{a}->{b}" for a, b in plan), flush=True)
    def dbg(tag, name, ref):
        if DEBUG:
            b = env.centre(name)
            print(f"      {tag:9s} block {np.round(b, 3)}  hand {np.round(env.grasp_point(), 3)}  vs ref {np.round(ref, 3)}  tilt {tilt(env.quat(name)):.0f} deg", flush=True)

    ok_moves = 0
    for i, (src, dst) in enumerate(plan):
        st["move"] = i
        name = stacks[src][-1]
        assert not stacks[dst] or SIZES[stacks[dst][-1]] > SIZES[name], "planner broke the rule"
        s = SIZES[name]
        for attempt in range(3):                          # re-grasp if the block did not come up with the hand
            c = env.centre(name)
            go(np.array([c[0], c[1], CLEAR]) if st["target"][2] < CLEAR - 0.01 else np.array([c[0], c[1], st["target"][2]]), 1.2)
            g_at = c + [0, 0, GRASP_UP]
            go(np.array([g_at[0], g_at[1], c[2] + 0.10]), 0.8, grip_to=PRESHAPE)
            go(g_at, 1.2)
            go(g_at, 1.0, grip_to=GRIP[name])
            dbg("grasped", name, c)
            go(np.array([c[0], c[1], CLEAR]), 1.0)
            dbg("lifted", name, c)
            if env.centre(name)[2] > c[2] + 0.06:
                break
            if verbose:
                print(f"    {name} did not come up with the hand - re-grasping (attempt {attempt + 2})", flush=True)
            go(st["target"], 0.5, grip_to=0.0)
        # tighten once the block is off the table (squeezing harder at pick time disturbs the block)
        go(st["target"], 0.5, grip_to=max(GRIP[name], TIGHT))
        # measure how the block sits in the hand while the hand is still, then carry straight to the corrected spot
        go(st["target"], 0.4)
        hold = env.centre(name) - env.grasp_point()
        tgt_xy = SPOTS[dst]
        go(np.array([tgt_xy[0] - hold[0], tgt_xy[1] - hold[1], CLEAR]), float(os.environ.get("CARRY_S", 2.4)))
        go(st["target"], 0.4)
        dbg("carried", name, c)
        # level the block: it pivots between the fingertips while carried, so tilt the wrist the opposite way
        for _ in range(LEVEL_ITERS):
            _, ang = level_correction(env.quat(name))
            if ang < 3.0:
                break
            for _k in range(5):                               # rotate in small steps so the hold is not jerked
                dq, _ = level_correction(env.quat(name), frac=0.2)
                st["wrist_q"] = qmul(dq, st["wrist_q"])
                env.ik_rot.set_target_rotation(st["wrist_q"].tolist())
                go(st["target"], 0.15)
            go(st["target"], 0.3)
            hold = env.centre(name) - env.grasp_point()
            go(np.array([tgt_xy[0] - hold[0], tgt_xy[1] - hold[1], CLEAR]), 1.2)
            go(st["target"], 0.3)
        dbg("levelled", name, c)
        top = opp.TABLE_Z + sum(SIZES[b] for b in stacks[dst])
        place_c = np.array([tgt_xy[0], tgt_xy[1], top + s / 2])
        # 1) straight down until the block's lowest corner is 2.5 cm above the stack (no sideways moves: they shake it loose)
        for z_clear in (0.06, 0.025):
            drop = env.grasp_point()[2] - env.lowest(name)
            go(np.array([st["target"][0], st["target"][1], top + z_clear + drop]), 1.2)
            go(st["target"], 0.3)
            dbg("aligned", name, place_c)
        # 2) creep down until the block stops following the hand = it touched the stack
        gap0 = env.grasp_point()[2] - env.lowest(name)
        for _ in range(60):                                   # max 6 cm of creeping
            go(st["target"] - [0, 0, 0.001], 0.04)
            if (env.grasp_point()[2] - env.lowest(name)) < gap0 - 0.003:
                break
        dbg("touched", name, place_c)
        go(st["target"] - [0, 0, 0.002], 0.2)                 # seat it with a light press
        dbg("lowered", name, place_c)
        # 3) open slowly, then lift straight up
        aim = st["target"].copy()
        go(aim, 0.8, grip_to=0.0)
        dbg("released", name, place_c)
        go(aim + [0, 0, 0.10], 0.8)
        st["wrist_q"] = WRIST_DOWN.copy()                     # back to palm-down for the next pick
        env.ik_rot.set_target_rotation(st["wrist_q"].tolist())
        go(st["target"], 0.6)
        dbg("retreated", name, place_c)
        stacks[src].pop()
        stacks[dst].append(name)
        real = measured_stacks(env)
        good = real == stacks
        ok_moves += good
        err = np.linalg.norm(env.centre(name)[:2] - tgt_xy) * 100
        if verbose:
            print(f"  move {i + 1}: {name:6s} {src} -> {dst}   landed {err:.1f} cm from the spot centre   "
                  f"stacks {real}  {'OK' if good else 'MISMATCH with plan'}", flush=True)
        if not good:
            stacks = real                                 # re-plan from what is really there
            break
    go(st["target"] + [0, 0, 0.02], 0.5)
    solved = measured_stacks(env)["C"] == ORDER
    env.close()
    if verbose:
        print(f"{'SOLVED' if solved else 'NOT solved'}: {ok_moves}/{len(plan)} moves as planned", flush=True)
    if frames is not None:
        frames = {k: np.asarray(v) for k, v in frames.items()}
    return solved, ok_moves, frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", action="store_true")
    a = ap.parse_args()
    sdp.initialize(num_worker_threads=0)
    try:
        solved, n_ok, fr = run(a.seed, a.log)
        if fr is not None:
            out = HERE / "data_hanoi"
            out.mkdir(exist_ok=True)
            np.savez_compressed(out / f"run_{a.seed}.npz", **fr, solved=solved)
    finally:
        sdp.shutdown()
