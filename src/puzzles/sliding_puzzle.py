"""Puzzle: SLIDING TILES (2 x 3 board, 5 numbered tiles + 1 gap) with the full OpenArm + Wuji hand.

  PLANNER - breadth-first search over all 360 boards -> the SHORTEST sequence of slides.
  HAND    - each slide: close the hand into a fist, put it behind the tile, push the tile
            one cell into the gap, lift away.
  CHECK   - after every push the real tile positions are read from the physics and snapped
            to the grid. If a tile went astray the planner re-plans from what is really there.

  python sliding_puzzle.py --seed 3 [--log]
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))
import superdex.physics as sdp  # noqa: E402

import openarm_pick_place as opp  # noqa: E402
from materials import MATERIALS, box_tri_mesh, contact_params  # noqa: E402

ROWS, COLS = 2, 3
CELL = np.array([0.110, 0.150])      # grid pitch (x = rows, y = cols): leaves room for the fist between tiles
TILE = [0.045, 0.045, 0.040]         # tile size (x, y, height): tall enough for the curved fist to catch
ORIGIN = np.array([float(v) for v in os.environ.get("BOARD_ORIGIN", "0.25,-0.33").split(",")])  # centre of cell (0, 0); rows go +x (away from robot), cols go +y
# Where the closed fist touches a 4 cm tall tile, per push direction (measured from the hand's link boxes):
#   (how far the leading part sits ahead of the grasp point, sideways offset of the contact patch)
CONTACT = {(1, 0): (0.015, -0.002),    # +x: fingertips
           (-1, 0): (0.091, 0.014),    # -x: thumb base
           (0, 1): (0.033, -0.024),    # +y: thumb
           (0, -1): (0.058, -0.039)}   # -y: pinky side
if os.environ.get("CONTACT_MX"):       # override for experiments: "lead,side"
    CONTACT[(-1, 0)] = tuple(float(v) for v in os.environ["CONTACT_MX"].split(","))
if os.environ.get("CONTACT_PX"):
    CONTACT[(1, 0)] = tuple(float(v) for v in os.environ["CONTACT_PX"].split(","))
if os.environ.get("CONTACT_MY"):
    CONTACT[(0, -1)] = tuple(float(v) for v in os.environ["CONTACT_MY"].split(","))
MARGIN = 0.008                         # start this far behind the tile
PUCKS = os.environ.get("PUCKS", "0") == "1"   # round pucks: a turned piece behaves the same as a straight one
NUDGES = int(os.environ.get("NUDGES", 2))
SNAP_TOL = 0.035                       # a tile within 3.5 cm of a cell centre counts as in that cell (cells are 11-15 cm apart)
GOAL = (1, 2, 3, 4, 5, 0)            # 0 = gap, read row by row
FIST = 1.10                          # hand closed into a fist
PUSH_Z = opp.TABLE_Z + 0.036         # grasp-point height while pushing: fingertips 3 mm above the table
LOG_EVERY = 4
PUSH_S = float(os.environ.get("PUSH_S", 2.0))          # seconds per push (slow = steady contact)
DEBUG = os.environ.get("SLIDE_DEBUG") == "1"


def cylinder_tri_mesh(r, h, n=28):
    """Closed cylinder (puck) mesh centred at the origin, axis = z."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(ang), r * np.sin(ang)], 1)
    v = np.concatenate([np.c_[ring, np.full(n, -h / 2)], np.c_[ring, np.full(n, h / 2)], [[0, 0, -h / 2], [0, 0, h / 2]]])
    f = []
    for i in range(n):
        j = (i + 1) % n
        f += [[i, j, n + j], [i, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j]]
    return v.astype(np.float64), np.array(f, dtype=np.uint32)


def tile_yaw(q):
    """Yaw of a square tile in degrees, folded into [-45, 45) (a square looks the same every 90 deg)."""
    x, y, z, w = q
    yaw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return (yaw + 45) % 90 - 45


def cell_xy(r, c):
    return ORIGIN + np.array([r, c]) * CELL


def neighbours(i):
    r, c = divmod(i, COLS)
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < ROWS and 0 <= cc < COLS:
            yield rr * COLS + cc


def solve(start, goal=GOAL):
    """BFS -> list of (tile, from_cell, to_cell)."""
    start, goal = tuple(start), tuple(goal)
    prev = {start: None}
    q = deque([start])
    while q:
        s = q.popleft()
        if s == goal:
            break
        gap = s.index(0)
        for nb in neighbours(gap):
            t = list(s)
            t[gap], t[nb] = t[nb], 0
            t = tuple(t)
            if t not in prev:
                prev[t] = (s, t[gap], nb, gap)
                q.append(t)
    if goal not in prev:
        return None
    moves, s = [], goal
    while prev[s] is not None:
        p, tile, frm, to = prev[s]
        moves.append((tile, frm, to))
        s = p
    return moves[::-1]


def distances_from_goal(goal=GOAL):
    """BFS from the solved board: how many slides every reachable board needs."""
    dist = {tuple(goal): 0}
    q = deque([tuple(goal)])
    while q:
        s = q.popleft()
        gap = s.index(0)
        for nb in neighbours(gap):
            t = list(s)
            t[gap], t[nb] = t[nb], 0
            t = tuple(t)
            if t not in dist:
                dist[t] = dist[s] + 1
                q.append(t)
    return dist


def random_board(rng, min_slides=8, max_slides=12):
    """A random solvable board whose shortest solution has min..max slides."""
    dist = distances_from_goal()
    pool = sorted(b for b, d in dist.items() if min_slides <= d <= max_slides)
    return pool[rng.integers(len(pool))]


class SlidingRobot(opp.OpenArmPickPlace):
    def __init__(self, rng, board):
        self.board0 = board
        super().__init__(rng)

    def setup_objects(self, r):
        self.pick, self.place = np.zeros(3), np.zeros(3)
        self.tiles = {}

    def build_board(self):
        mat = MATERIALS["wood"]
        v, f = cylinder_tri_mesh(TILE[0] / 2, TILE[2]) if PUCKS else box_tri_mesh([t / 2 for t in TILE])
        for i, t in enumerate(self.board0):
            if t == 0:
                continue
            xy = cell_xy(*divmod(i, COLS))
            tf = sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[float(xy[0]), float(xy[1]), opp.TABLE_Z + TILE[2] / 2 + 0.0005])
            shape = sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten())
            self.tiles[t] = self.scene.create_rigid_actor(name=f"tile{t}", shape=shape, world_from_local=tf,
                                                          density=float(mat.density), contact=contact_params(mat))

    def tile_pose(self, t):
        m = self.tiles[t].get_center_of_mass_transform()
        return np.asarray(m.translation, float), np.asarray(m.rotation, float)

    def read_board(self):
        """Snap every tile to the nearest cell (None if a tile is off the board or two share a cell)."""
        board = [0] * (ROWS * COLS)
        for t in self.tiles:
            p, _ = self.tile_pose(t)
            rc = np.round((p[:2] - ORIGIN) / CELL).astype(int)
            if not (0 <= rc[0] < ROWS and 0 <= rc[1] < COLS) or np.linalg.norm(p[:2] - cell_xy(*rc)) > SNAP_TOL:
                return None
            i = rc[0] * COLS + rc[1]
            if board[i]:
                return None
            board[i] = t
        return tuple(board)


def run(seed=0, log=False, verbose=True, max_pushes=30):
    rng = np.random.default_rng(seed)
    opp.FINGER_STIFF = float(os.environ.get("STIFF", 20.0))   # stiff fingers: the fist keeps its shape when pushing
    board = tuple(int(v) for v in os.environ["BOARD"].split(",")) if os.environ.get("BOARD") else random_board(rng)
    env = SlidingRobot(rng, board)
    frames = {k: [] for k in ("joints", "tiles", "push")} if log else None
    st = dict(target=env.grasp_point(), grip=0.0, step=0, push=-1)
    tile_ids = sorted(t for t in board if t)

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
            if frames is not None and env.tiles and st["step"] % LOG_EVERY == 0:
                frames["joints"].append(env.joints().astype(np.float32))
                frames["tiles"].append(np.concatenate([np.concatenate(env.tile_pose(t)) for t in tile_ids]))
                frames["push"].append(st["push"])
        st["target"] = np.asarray(target, float).copy()

    hover_z = opp.TABLE_Z + 0.12

    def push_along(tile, d, goal_xy):
        """Put the fist behind the tile and push it along grid direction d until it reaches goal_xy (with feedback)."""
        p, _ = env.tile_pose(tile)
        lead, side = CONTACT[(int(d[0]), int(d[1]))]
        perp = np.array([abs(d[1]), abs(d[0])])                    # the axis across the push
        shift = -perp * side                                       # puts the contact patch on the tile's centre line
        behind = p[:2] - d * (TILE[0] / 2 + MARGIN + lead) + shift
        end = goal_xy * np.abs(d) + p[:2] * perp - d * (TILE[0] / 2 + lead - 0.002) + shift
        go(np.array([behind[0], behind[1], hover_z]), 1.0)
        go(np.array([behind[0], behind[1], PUSH_Z]), 0.7)
        go(np.array([end[0], end[1], PUSH_Z]), PUSH_S * max(0.3, min(1.0, abs(float((goal_xy - p[:2]) @ d)) / 0.11)))
        go(np.array([end[0], end[1], PUSH_Z]), 0.3)
        extra = 0.0
        for _ in range(5):                                       # feedback: keep pushing until the tile is in its cell
            pt, _ = env.tile_pose(tile)
            short = float((goal_xy - pt[:2]) @ d)
            if short < 0.008 or extra > 0.08:
                break                                            # close enough, or pushed 8 cm further without success
            step = min(short, 0.02)
            extra += step
            end = end + d * step
            go(np.array([end[0], end[1], PUSH_Z]), 0.25 + 6 * short)
            go(np.array([end[0], end[1], PUSH_Z]), 0.2)
        go(np.array([end[0], end[1], hover_z]), 0.6)

    go(np.array([0.30, -0.05, hover_z]), 1.0, grip_to=FIST)      # make a fist, clear of the board
    env.build_board()
    go(st["target"], 0.4)
    plan = solve(board)
    if verbose:
        print(f"start board {board}  ->  shortest solution: {len(plan)} slides", flush=True)
    pushes, replans = 0, 0
    cur = board
    while cur != GOAL and pushes < max_pushes:
        if not plan:
            break
        tile, frm, to = plan[0]
        st["push"] = pushes
        a, b = np.array(divmod(frm, COLS)), np.array(divmod(to, COLS))
        d = (b - a).astype(float)
        goal_xy = cell_xy(*b)
        push_along(tile, d, goal_xy)
        for _ in range(NUDGES):                                  # nudge back into the cell if it drifted sideways
            pt, _ = env.tile_pose(tile)
            err = goal_xy - pt[:2]
            ax = int(np.argmax(np.abs(err)))
            if abs(err[ax]) < 0.012:
                break
            dn = np.zeros(2)
            dn[ax] = np.sign(err[ax])
            if verbose:
                print(f"    tile {tile} is {abs(err[ax]) * 100:.1f} cm off along {'xy'[ax]} - nudging it back", flush=True)
            push_along(tile, dn, goal_xy)
        pushes += 1
        new = env.read_board()
        if verbose:
            p2, q2 = env.tile_pose(tile)
            print(f"  push {pushes}: tile {tile} cell {frm} -> {to}   off by {np.linalg.norm(p2[:2] - cell_xy(*b)) * 100:.1f} cm   "
                  f"turned {tile_yaw(q2):+.0f} deg   board {new}", flush=True)
        expected = list(cur)
        expected[to], expected[frm] = tile, 0
        if new == tuple(expected):
            cur = new
            plan = plan[1:]
        elif new is not None:
            cur, plan = new, solve(new)
            replans += 1
            if verbose:
                print(f"    board differs from the plan -> re-planned: {len(plan)} slides", flush=True)
        else:
            if verbose:
                print("    a tile left the grid - stopping", flush=True)
            break
    solved = cur == GOAL
    env.close()
    if verbose:
        print(f"{'SOLVED' if solved else 'NOT solved'} in {pushes} pushes ({replans} re-plans)", flush=True)
    if frames is not None:
        frames = {k: np.asarray(v) for k, v in frames.items()}
        frames["board0"] = np.array(board)
    return solved, pushes, frames


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", action="store_true")
    a = ap.parse_args()
    sdp.initialize(num_worker_threads=0)
    try:
        ok, n, fr = run(a.seed, a.log)
        if fr is not None:
            out = HERE / "data_sliding"
            out.mkdir(exist_ok=True)
            np.savez_compressed(out / f"run_{a.seed}.npz", **fr, solved=ok)
    finally:
        sdp.shutdown()
