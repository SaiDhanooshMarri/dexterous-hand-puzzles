"""Solve a WHOLE sliding-tile puzzle (2 x 3 board, 5 tiles + 1 gap) with FINGERTIPS only.

sliding_puzzle.py solved boards by pushing tiles with a closed fist. That is a baseline, not
dexterity. This solver keeps its planner (BFS shortest solution, board read-back from physics,
re-planning when a tile ends up somewhere else) and replaces the fist push with the learned
index + middle fingertip DRAW from fingertip_slide_env.py / train_fingertip.py (100 % on single
tiles, fingertips only).

  python fingertip_puzzle_solver.py --seed 3 --episodes 4           # random 8-12 slide boards
  python fingertip_puzzle_solver.py --board 4,1,2,5,3,0             # a given board, read row by row (0 = gap)
  python fingertip_puzzle_solver.py --seed 3 --policy touch_stop    # scripted fingertip draw instead of PPO
  python fingertip_puzzle_solver.py --seed 3 --no-record            # no episode npz (faster)
  python fingertip_puzzle_solver.py --seed 3 --no-recentre          # old behaviour: no fingertip re-centre nudges

Outputs
  runs/fingertip_puzzle/results_<policy>_<tag>.json   every episode, every move, every draw, contact classes
  render_cache/fingertip_puzzle/<policy>_seed<k>.npz  hand link poses, all tile poses, per-link contact force
                                                      (100 Hz), the same layout as render_hand_results.py
  render_cache/fingertip_puzzle/meta.json             link names + mesh files for a MuJoCo mirror renderer

Design decisions
----------------
1. One move = "choose the heading, then draw". The learned skill only draws a tile TOWARDS THE PALM
   (the touch pad is on the palm side of the distal segment). The floating hand can face any way, so
   for a planned slide from cell A to the gap B with grid direction d = B - A, the hand is yawed so
   its pull direction equals d. FingertipSlideEnv encodes heading k (hand yaw k * 90 deg) as
   d = (cos(k*90 + 180), sin(k*90 + 180)); DIR_K below is the inverse of that.

2. The env mechanics are reused, not re-implemented. FingertipBoard subclasses FingertipSlideEnv and
   replaces reset() by begin_draw(): it does exactly what reset() does for the hand (pull direction,
   hand yaw, perceived tile position -> fingertip start point GAP + PAD_R beyond the far face, pull
   length GAP + draw length, residual state, contact statistics) but it does NOT move any tile: the
   tile is wherever the previous moves left it (read from physics). The learned policy therefore sees
   exactly the observation it was trained on, and step() is the env's own step() (scripted descend ->
   pull -> hold -> release, the policy's residual on top, the env's own fingertip/knuckle/palm labels).
   The env already owns 5 identical tile actors (3 densities + 2 neighbours); they become the 5
   board tiles, so no new physics objects are created.

3. Board pitch is 8 cm, not 5 cm. The fingertip goes down 12 mm (+ 7 mm pad radius) beyond the far
   face, i.e. INTO the cell behind the tile. On a 5 cm grid that cell holds a tile for every
   horizontal move out of the middle column, and a fingertip-only draw is then impossible (no
   surface to grip from). Restricting the planner to "back cell empty" moves disconnects the 2 x 3
   board (the gap gets stuck in an outer column; a pure-Python BFS check: only 6 of the 360 solvable
   boards remain solvable), so the solver spaces the cells instead:
   tile centre -> back of the fingertip = 22.5 + 12 + 14 = 48.5 mm; + 6 mm policy residual + 3 mm
   margin -> the next tile's near face must be >= 57.5 mm away -> pitch >= 80 mm. Every move is then
   drawable. --pitch can be lowered; the planner then switches to the restricted BFS and reports
   boards it can't solve. Before every draw the real back clearance is measured and logged.

4. A slide longer than the trained 5 cm is split into draws of <= 5 cm (--max-draw). An 8 cm slide =
   a 5 cm draw (exactly the trained motion) + a 3 cm draw. Each draw starts from the tile's real
   position, so the second draw also corrects an undershoot of the first (closed loop on the tile
   position). An overshoot can't be undone by drawing (the fingertip would have to go into the cell
   beyond the goal); the board read-back decides and the planner re-plans if needed.

5. Between draws the hand moves by a scripted transit: lift to 10 cm above the table, translate and
   yaw (shortest way) to the next start, come down to the env's hover point. The yaw is about the
   fingertip control point, and the fingertip is the lowest part of the hand (env clearance check),
   so nothing sweeps through the tiles. Transit contacts are checked like everything else.

6. Contact policing is board-wide. A hook on every physics step (200 Hz) reads the contact points of
   ALL 5 tiles and labels the hand link (fingertip / knuckle / palm, fingertip_slide_env.hand_link_class).
   Any knuckle or palm contact with any tile, during a draw or a transit, FAILS the run (it stops at
   the end of that move unless --keep-going). Counts per move and per draw go into the JSON, with the
   offending link names.

7. The read-back snaps every tile to the nearest cell (tolerance 30 % of the pitch). A board that
   differs from the planned one triggers a re-plan from the real board (as in sliding_puzzle.py).
   A tile off the grid stops the episode.

8. Perception: the draw is aimed at the true tile position plus uniform noise (--aim-noise, default
   2 mm; the policy was trained with +-4 mm). Lateral drift is not corrected (a sideways fingertip
   draw would need a free cell beside the tile); it accumulates per tile and is logged.

9. Lateral neighbours are 8 cm away (the policy was trained with 5 cm neighbours), so they are less
   of a constraint than in training. Draws of 3 cm pull at 3/5 of the trained speed (same timeline,
   shorter path). Both are small distribution shifts; the JSON makes their effect visible.

10. Fingertip RE-CENTRE (default on, --no-recentre turns it off). Before each move the solver checks the
   tiles that decide whether the fingertip fits behind the next tile: the tile in its back cell (offset
   towards the tile) and the tile itself (offset back towards that cell, and its lateral offset). Any offset
   over --recentre-tol (4 mm) is nudged out with a short SCRIPTED fingertip draw (nudge()): the same index +
   middle pointing pose, the hand yawed so the pull is towards the palm, the pad coming down only 5 mm beyond
   the face (it fits into a 29 mm gap between two tiles), the hand yawed a few degrees so both fingertips meet
   the face together (no twist), pulling at 1.5 cm/s until the tile has moved the measured offset. If a draw's
   clearance check still fails, the clearance offsets are nudged again with a 1.2 mm tolerance before giving up.
   Nudges are policed like everything else and logged per move ("nudges" in the JSON).

The OpenArm is not used yet (floating Wuji hand, like the training env). The arm comes later by
replaying the wrist path through the arm IK, as for the other skills.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))

from fingertip_slide_env import (DT, GAP, PAD_R, TILE, TIP_Z, TOUCH_N, YAW_MAX,  # noqa: E402
                                 FingertipSlideEnv, hand_link_class, tile_yaw_deg)
from grasp_carry_env import axis_quat, cube_tilt, qmul, smooth  # noqa: E402
from sliding_puzzle import COLS, GOAL, ROWS, distances_from_goal, random_board, solve  # noqa: E402  (BFS planner)

POSE = "index_middle"                         # the pose the learned policy was trained with (train_fingertip.POSE)
FS_RUN = HERE / "runs" / "fingertip_slide"
OUT_RUN = HERE / "runs" / "fingertip_puzzle"
CACHE = HERE / "render_cache" / "fingertip_puzzle"
ORIGIN = np.array([0.32, -0.26])              # centre of cell (0, 0); rows go +x, cols go +y (as in sliding_puzzle.py)
PITCH = 0.08                                  # see design note 3
MAX_DRAW = 0.05                               # the trained draw length
MIN_DRAW = 0.015                              # don't split a slide into a draw shorter than this
DONE_TOL = 0.004                              # along-error at which a slide needs no further draw
MIN_BACK = 0.003                              # required free space behind the fingertip [m]
FINGERS_HALF_W = 0.018                        # half width of the index + middle fingertip pair [m]
SAFE_Z_ABOVE = 0.10                           # transit height of the fingertip above the table
REC_EVERY = 2                                 # record every 2nd physics step (100 Hz), as render_hand_results.py
# heading k -> pull direction, from FingertipSlideEnv.reset: d = (cos(k pi/2 + pi), sin(k pi/2 + pi))
DIR_K = {(-1, 0): 0, (0, -1): 1, (1, 0): 2, (0, 1): 3}


# ====================================================================== planner
def back_cell_free(board, frm, to):
    """The cell behind the tile (opposite the gap) must be off the board or empty for a fingertip draw."""
    r, c = divmod(frm, COLS)
    tr, tc = divmod(to, COLS)
    br, bc = 2 * r - tr, 2 * c - tc
    if not (0 <= br < ROWS and 0 <= bc < COLS):
        return True
    return board[br * COLS + bc] == 0


def solve_restricted(start, goal=GOAL, ok=back_cell_free):
    """sliding_puzzle.solve with a move filter (only used when the pitch is too small for every draw)."""
    start, goal = tuple(start), tuple(goal)
    prev = {start: None}
    q = deque([start])
    while q:
        s = q.popleft()
        if s == goal:
            break
        gap = s.index(0)
        r, c = divmod(gap, COLS)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if not (0 <= rr < ROWS and 0 <= cc < COLS):
                continue
            nb = rr * COLS + cc
            if not ok(s, nb, gap):
                continue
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


def required_pitch():
    return TILE[0] + GAP + 2 * PAD_R + 0.006 + MIN_BACK


# ====================================================================== draw policies
def learned_policy():
    from train_fingertip import POSE as TRAINED_POSE
    from train_fingertip import rl_policy
    assert TRAINED_POSE == POSE, (TRAINED_POSE, POSE)
    act = rl_policy(FS_RUN / "best")                    # applies ACT_SCALE, as in training
    act.reset = lambda: None
    return act


def touch_stop_policy(pad_squash=0.002):
    """fingertip_slide_scripted.touch_stop, but for any draw length (that one assumes a 5 cm cell)."""
    from fingertip_slide_env import ALONG_MAX, N_ACT, T_DESC, T_HOLD
    from grasp_carry_env import PADS
    st = {}

    def act(env, obs):
        a = np.zeros(N_ACT, np.float32)
        if env.t < T_DESC:
            return a
        along_now = env.base_s(env.t) + env.cmd[11] * ALONG_MAX
        F = np.linalg.norm(env._force_vecs(), axis=1)
        felt = F[PADS.index("index")] > TOUCH_N or F[PADS.index("middle")] > TOUCH_N
        if "s" not in st and felt:
            st["s"] = along_now
        if "s" in st:
            want = st["s"] + env.draw_len + pad_squash
        else:
            want = env.base_s(env.t) + (ALONG_MAX if env.base_s(env.t) >= env.s_end - 1e-4 else 0.0)
        if env.t >= T_HOLD:
            want = st.get("s", env.s_end - env.draw_len) + env.draw_len + pad_squash
        a[0] = np.clip((want - env.base_s(env.t)) / ALONG_MAX, -1, 1)
        return a
    act.reset = st.clear
    return act


def open_loop_policy():
    from fingertip_slide_env import N_ACT

    def act(env, obs):
        return np.zeros(N_ACT, np.float32)
    act.reset = lambda: None
    return act


POLICIES = {"learned": learned_policy, "touch_stop": touch_stop_policy, "open_loop": open_loop_policy}


# ====================================================================== board env
class SceneProxy:
    """Wraps the SuperDex scene: after every physics step, call a hook. Physics is unchanged."""

    def __init__(self, real, cb):
        self._real, self._cb = real, cb

    def step(self, dt):
        self._real.step(dt)
        self._cb()

    def __getattr__(self, name):
        return getattr(self._real, name)


class FingertipBoard(FingertipSlideEnv):
    """FingertipSlideEnv on a full board: 5 tiles, any tile, any direction, no resets between moves."""

    def __init__(self, seed=0, pitch=PITCH, origin=ORIGIN, record=True):
        super().__init__(seed=seed, pose=POSE, neighbours=True)
        sdp = self.sdp
        self.pitch, self.origin = float(pitch), np.asarray(origin, float)
        self.actors = list(self.tiles.values()) + list(self.neigh)      # 5 identical 4.5 x 4.5 x 2 cm tiles
        for a in self.neigh:
            a.register_query(sdp.QueryType.CONTACT_POINTS)              # (the env only registers its own 3 tiles)
        if not self.tile_query_ok:
            raise RuntimeError("tile contact points unavailable: the fingertip-only check would be blind")
        self.actor_key = [hash(a.get_handle()) for a in self.actors]
        self.clock = 0.0
        self.record = record
        self.link_list = [(k, a) for k, a in self.link_actors]
        self.link_idx = {k: i for i, (k, _) in enumerate(self.link_list)}
        self.fmax = np.zeros(len(self.link_list))
        self.rows = []
        self.tag = (-1, -1, -1)                                        # (move, draw, phase) for the recorder
        self.counter = None
        self.scene = SceneProxy(self.scene, self._tick)
        # calibrate the fingertip control point once (FingertipSlideEnv.reset does it), then clear the table
        super().reset(seed=seed, options=dict(pose=POSE, dir=0))
        self.cur_yaw = self.hand_yaw
        self._park_all()

    # ------------------------------------------------------------ board
    def cell_xy(self, i):
        r, c = divmod(i, COLS)
        return self.origin + np.array([r, c]) * self.pitch

    def _park_all(self):
        for k, a in enumerate(self.actors):
            a.set_center_of_mass_transform(self.sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[5.0 + 0.2 * k, 5.0, 0.5]))
            a.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    def place_board(self, board, jitter=0.0, rng=None):
        """Tile number n -> actor n-1. Tiles go to their cell centres (+ optional jitter)."""
        rng = rng or np.random.default_rng(0)
        self._park_all()
        self.board_tiles = {}
        z = self.opp.TABLE_Z + TILE[2] / 2 + 0.0005
        for i, t in enumerate(board):
            if t == 0:
                continue
            a = self.actors[t - 1]
            xy = self.cell_xy(i) + (rng.uniform(-jitter, jitter, 2) if jitter else 0)
            yaw = np.radians(rng.uniform(-3, 3)) if jitter else 0.0
            a.set_center_of_mass_transform(self.sdp.TransformRT(rotation=axis_quat([0, 0, 1], yaw).tolist(),
                                                                translation=[float(xy[0]), float(xy[1]), z]))
            a.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
            self.board_tiles[t] = a
        self.tile_ids = sorted(self.board_tiles)
        self._settle(40)

    def tile_xy(self, t):
        m = self.board_tiles[t].get_center_of_mass_transform()
        return np.asarray(m.translation, float), np.asarray(m.rotation, float)

    def read_board(self):
        """Snap every tile to the nearest cell. None if a tile is off the grid or two share a cell."""
        board = [0] * (ROWS * COLS)
        for t in self.tile_ids:
            p, _ = self.tile_xy(t)
            rc = np.round((p[:2] - self.origin) / self.pitch).astype(int)
            if not (0 <= rc[0] < ROWS and 0 <= rc[1] < COLS):
                return None
            i = int(rc[0] * COLS + rc[1])
            if np.linalg.norm(p[:2] - self.cell_xy(i)) > 0.3 * self.pitch or board[i]:
                return None
            board[i] = t
        return tuple(board)

    def back_clearance(self, t, d, gap=GAP):
        """Free space behind the fingertip for a draw of tile t along d [m] (inf if nothing is behind).
        gap = pad surface to tile face when the fingertip comes down (GAP for the learned draw)."""
        p, _ = self.tile_xy(t)
        perp = np.array([-d[1], d[0]])
        best = np.inf
        for u in self.tile_ids:
            if u == t:
                continue
            q, _ = self.tile_xy(u)
            rel = q[:2] - p[:2]
            along, lat = float(rel @ d), float(rel @ perp)
            if along < 0 and abs(lat) < TILE[0] / 2 + FINGERS_HALF_W:
                best = min(best, -along - TILE[0] - gap - 2 * PAD_R)
        return best

    # ------------------------------------------------------------ board-wide contact police + recorder
    def _tick(self):
        self.clock += DT
        step = dict(tip=False, knuckle=False, palm=False)
        for t, a in getattr(self, "board_tiles", {}).items():
            try:
                pts = a.get_contact_points_world()
            except self.sdp.Error:
                continue
            okey = hash(a.get_handle())
            for p in pts:
                ka, kb = hash(p.actor_a), hash(p.actor_b)
                other = kb if ka == okey else ka
                if other not in self.link_class:
                    continue
                fm = float(np.linalg.norm(np.asarray(p.force, float)))
                if fm <= TOUCH_N:
                    continue
                c, finger = self.link_class[other]
                step[c] = True
                i = self.link_idx.get(other)
                if i is not None:
                    self.fmax[i] = max(self.fmax[i], fm)
                if self.counter is not None and c != "tip":
                    self.counter["bad_links"].add(f"{self.link_names[other]} on tile {t}")
                if self.counter is not None and c == "tip":
                    self.counter["fingers"].add(finger)
        if self.counter is not None:
            for c, v in step.items():
                self.counter[c] += int(v)
        if self.record and int(round(self.clock / DT)) % REC_EVERY == 0:
            self._snap()

    def _snap(self):
        pos = np.array([np.asarray(a.get_root_transform().translation, float) for _, a in self.link_list])
        quat = np.array([np.asarray(a.get_root_transform().rotation, float) for _, a in self.link_list])
        tiles = []
        for t in range(1, len(self.actors) + 1):
            if t in getattr(self, "board_tiles", {}):
                m = self.board_tiles[t].get_center_of_mass_transform()
                tiles.append(np.r_[np.asarray(m.translation, float), np.asarray(m.rotation, float)])
            else:
                tiles.append(np.r_[0.0, 0.0, -5.0, 0.0, 0.0, 0.0, 1.0])
        self.rows.append(dict(t=self.clock, pos=pos, quat=quat, tiles=np.array(tiles), force=self.fmax.copy(),
                              tag=np.array(self.tag, float)))
        self.fmax[:] = 0

    @staticmethod
    def new_counter():
        return dict(tip=0, knuckle=0, palm=0, bad_links=set(), fingers=set())

    # ------------------------------------------------------------ hand motion
    def _rot(self, yaw):
        return qmul(axis_quat([0, 0, 1], yaw), self.hand_rot0)

    def transit(self, target, yaw_to, speed=0.25):
        """Scripted fingertip-control-point move: up to the safe height, across (and yaw), down to target."""
        start = np.asarray(self.mount_target, float).copy()
        yaw0 = float(self.cur_yaw)
        dyaw = (yaw_to - yaw0 + np.pi) % (2 * np.pi) - np.pi
        safe = self.opp.TABLE_Z + SAFE_Z_ABOVE
        a = np.r_[start[:2], max(start[2], safe)]
        b = np.r_[target[:2], max(target[2], safe)]
        legs = [(start, a, 0.0, 0.0), (a, b, 0.0, 1.0), (b, np.asarray(target, float), 1.0, 1.0)]
        self.cmd[:11] = self.base_fingers
        self.cmd[11:15] = 0.0
        for p0, p1, y0, y1 in legs:
            dist = float(np.linalg.norm(p1 - p0))
            secs = max(0.15, dist / speed, abs(dyaw) * (y1 - y0) / 1.5)
            n = int(np.ceil(secs / DT))
            for i in range(n):
                s = smooth((i + 1) / n)
                self._mount(p0 + (p1 - p0) * s, self._rot(yaw0 + dyaw * (y0 + (y1 - y0) * s)))
                self._apply_hand()
                self.scene.step(DT)
        self.cur_yaw = yaw0 + dyaw
        self._settle(10)

    def begin_draw(self, t, d, length, aim_noise, rng):
        """FingertipSlideEnv.reset() for the hand only: tiles stay where they are."""
        from grasp_carry_env import command_for
        from fingertip_slide_env import POSES
        a = self.board_tiles[t]
        self.tile, self.tile_key = a, hash(a.get_handle())
        k = DIR_K[(int(round(d[0])), int(round(d[1])))]
        self.d = np.array(d, float)
        self.hand_yaw = k * np.pi / 2
        self.perp = np.array([-self.d[1], self.d[0]])
        p, _ = self._tile_state()
        self.c0 = p.copy()
        self.draw_len = float(length)
        self.goal = p[:2] + self.d * length
        others = [self.board_tiles[u] for u in self.tile_ids if u != t]
        self.neigh = others
        self.neigh_keys = {hash(o.get_handle()) for o in others}
        self.neigh_xy0 = [np.asarray(o.get_center_of_mass_transform().translation, float)[:2] for o in others]
        self.neighbours_on = True
        aim = p[:2] + (rng.uniform(-aim_noise, aim_noise, 2) if aim_noise > 0 else 0)
        self.p_pre = aim - self.d * (TILE[0] / 2 + GAP + PAD_R)
        self.z_tip = self.opp.TABLE_Z + TIP_Z
        self.s_end = GAP + length
        self.base_fingers = command_for(POSES[self.pose_name])
        self.transit(self._path(0.0), self.hand_yaw)          # env time 0: hovering above the pull start
        self.t, self.steps = 0.0, 0
        self.cmd = np.zeros(15)
        self.cmd[:11] = self.base_fingers
        self.prev_a = np.zeros(10, np.float32)
        self.stats = dict(tip_steps=0, knuckle_steps=0, palm_steps=0, max_tip_force=0.0,
                          finger_steps=dict.fromkeys(("thumb", "index", "middle", "ring", "pinky"), 0), max_yaw=0.0)
        self.yaw0_deg = tile_yaw_deg(self._tile_state()[1])
        self.phi = self._potential()
        return self._obs()

    def end_draw(self):
        self.cur_yaw = self.hand_yaw + self.cmd[14] * YAW_MAX


# ====================================================================== fingertip re-centre (nudge)
# The learned draw corrects the along error (closed loop over draws) but leaves a few mm of lateral drift, and
# an along error of up to DONE_TOL. Over several moves a tile can sit ~1 cm off its cell centre. When that tile
# is the one behind the next tile to move (or the next tile is itself pushed back towards it), the fingertip no
# longer fits behind the next tile (seed 4: 2.9 mm left). The re-centre step nudges such tiles back with a short
# SCRIPTED fingertip draw: the same index + middle pointing pose, the hand yawed so the pull is towards the palm
# (pad on the tile face), but coming down only NUDGE_STANDOFF beyond the face (instead of GAP), so it fits into
# the narrow gap between two tiles. The pull stops when the tile has moved the measured offset. Contacts are
# policed by the same board-wide hook as the draws (any knuckle / palm contact fails the run).
NUDGE_STANDOFF = 0.005                        # pad surface to tile face when the fingertip comes down [m]
NUDGE_SPEED = 0.015                           # scripted pull speed [m/s]
NUDGE_MAX_EXTRA = 0.005                       # pull at most standoff + offset + this (pad squash) [m]
NUDGE_STOP = 0.0007                           # stop pulling this short of the offset (the tile coasts a little)
RECENTRE_TOL = 0.004                          # nudge a tile whose offset along the checked axis exceeds this [m]
FORCE_TOL = 0.0012                            # tighter tolerance used when a draw's clearance check fails [m]
NUDGE_LEVEL = os.environ.get("NUDGE_LEVEL", "1") == "1"     # level the two fingertips on the face (hand yaw)
CONTROL_FINGERS_NUDGE = ("index", "middle")


def nudge(env, t, n, dist, rng, aim_noise, tag):
    """Scripted fingertip draw of tile t by `dist` along the grid axis n (towards the palm). Returns a log dict."""
    from grasp_carry_env import command_for
    from fingertip_slide_env import POSES
    n = np.asarray(n, float)
    k = DIR_K[(int(round(n[0])), int(round(n[1])))]
    yaw = k * np.pi / 2
    p, q0 = env.tile_xy(t)
    p0 = p[:2].copy()
    aim = p0 + (rng.uniform(-aim_noise, aim_noise, 2) if aim_noise > 0 else 0)
    start = np.r_[aim - n * (TILE[0] / 2 + NUDGE_STANDOFF + PAD_R), env.opp.TABLE_Z + TIP_Z]
    before = {c: env.counter[c] for c in ("tip", "knuckle", "palm")} if env.counter is not None else None
    env.base_fingers = command_for(POSES[env.pose_name])
    env.tag = tag + (0,)
    env.transit(start + [0, 0, 0.04], yaw)                     # hover 4 cm above the touch-down point
    rot = env._rot(yaw)

    def go(target, secs, until=None):
        p_from = np.asarray(env.mount_target, float).copy()
        nn = max(1, int(np.ceil(secs / DT)))
        for i in range(nn):
            env._mount(p_from + (np.asarray(target, float) - p_from) * smooth((i + 1) / nn), rot)
            env._apply_hand()
            env.scene.step(DT)
            if until is not None and until():
                return True
        return False

    env.tag = tag + (1,)
    go(start, 0.5)                                              # descend
    go(start, 0.1)
    level = 0.0
    if NUDGE_LEVEL and len(CONTROL_FINGERS_NUDGE) == 2:
        # the index and middle tips don't sit at the same distance from the face (the middle finger is longer):
        # yaw the hand about the fingertip point so both pads meet the face together (no torque on the tile)
        rel = env.tip_point(CONTROL_FINGERS_NUDGE[0]) - env.tip_point(CONTROL_FINGERS_NUDGE[1])
        level = float(np.arctan2(rel[:2] @ n, rel[:2] @ np.array([-n[1], n[0]])))
        level = (level + np.pi / 2) % np.pi - np.pi / 2      # the pair has no front/back: keep it within +-90 deg
        level = float(np.clip(level, -np.radians(15), np.radians(15)))
        rot = env._rot(yaw + level)
        go(start, 0.15)
    env.tag = tag + (2,)
    moved = lambda: float((env.tile_xy(t)[0][:2] - p0) @ n)   # noqa: E731
    s_max = NUDGE_STANDOFF + dist + NUDGE_MAX_EXTRA
    s, reached = 0.0, False
    while s < s_max:                                            # pull at constant speed until the tile has moved dist
        s = min(s_max, s + NUDGE_SPEED * DT)
        env._mount(start + np.r_[n * s, 0], rot)
        env._apply_hand()
        env.scene.step(DT)
        if moved() >= dist - NUDGE_STOP:
            reached = True
            break
    env.tag = tag + (3,)
    go(env.mount_target, 0.1)                                   # hold
    env.tag = tag + (4,)
    go(np.asarray(env.mount_target) - np.r_[n * 0.003, 0], 0.15)   # come off the face, then the next transit lifts
    env.cur_yaw = yaw + level
    p1, q1 = env.tile_xy(t)
    out = dict(tile=int(t), dir=n.astype(int).tolist(), want_mm=dist * 1000, moved_mm=moved() * 1000,
               side_mm=float((p1[:2] - p0) @ np.array([-n[1], n[0]])) * 1000, reached=bool(reached),
               yaw_change_deg=float(tile_yaw_deg(q1) - tile_yaw_deg(q0)), level_deg=float(np.degrees(level)))
    if before is not None:
        out["contacts"] = {c: env.counter[c] - before[c] for c in before}
    return out


def recentre_for_move(env, cur, tile, frm, to, d, rng, args, move_no, tol=RECENTRE_TOL, only_clearance=False):
    """Before tile `tile` is drawn from cell frm to cell to (direction d), nudge the tiles that matter back to their
    cell centres: the tile in the back cell (if it leans towards the tile: its offset along +d eats the fingertip's
    space), the tile itself if it sits back towards the back cell (along -d), and the tile's lateral offset."""
    perp = np.array([-d[1], d[0]])
    r, c = divmod(frm, COLS)
    tr, tc = divmod(to, COLS)
    br, bc = 2 * r - tr, 2 * c - tc
    checks = []                                                  # (tile, its cell, axis along which it should move)
    if 0 <= br < ROWS and 0 <= bc < COLS and cur[br * COLS + bc]:
        checks.append((cur[br * COLS + bc], br * COLS + bc, -d, "back tile"))
    checks.append((tile, frm, d, "along"))
    if not only_clearance:
        checks.append((tile, frm, None, "lateral"))
    log = []
    for u, cell, axis, why in checks:
        p, _ = env.tile_xy(u)
        off = env.cell_xy(cell) - p[:2]                          # where the tile should go, from where it is
        if axis is None:
            axis = perp if off @ perp >= 0 else -perp
        dist = float(off @ axis)
        if dist <= tol:
            continue
        space = env.back_clearance(u, axis, gap=NUDGE_STANDOFF)
        if space < MIN_BACK:
            log.append(dict(tile=int(u), why=why, want_mm=dist * 1000, skipped=f"only {space * 1000:.1f} mm for the fingertip"))
            continue
        nd = nudge(env, u, axis, dist, rng, args.aim_noise, (move_no, -1 - len(log)))
        nd.update(why=why, space_mm=None if np.isinf(space) else space * 1000)
        log.append(nd)
        print(f"    nudge tile {u} ({why}) {np.asarray(axis).astype(int).tolist()} want {dist * 1000:.1f} mm, moved "
              f"{nd['moved_mm']:.1f} mm, side {nd['side_mm']:+.1f} mm, level {nd['level_deg']:+.1f} deg, yaw {nd['yaw_change_deg']:+.1f} deg, contacts "
              f"{nd.get('contacts')}", flush=True)
    return log


# ====================================================================== one episode
def run_episode(env, board, policy, rng, args, ep_tag):
    env.rows = []
    env.place_board(board, jitter=args.jitter, rng=rng)
    plan = solve(board) if env.pitch >= required_pitch() - 1e-9 else solve_restricted(board)
    optimal = len(plan) if plan is not None else None
    out = dict(board0=list(board), optimal_slides=optimal, pitch=env.pitch, moves=[], replans=0, recentre=not args.no_recentre)
    nrng = np.random.default_rng(abs(hash(tuple(board))) % (1 << 31))   # own stream: draws see the same aim noise
    print(f"[{ep_tag}] start board {board}: shortest solution {optimal} slides", flush=True)
    if plan is None:
        out.update(solved=False, clean=True, stop="no drawable plan at this pitch")
        return out
    cur, moves, stop = tuple(board), 0, None
    totals = env.new_counter()
    max_moves = 2 * optimal + 6
    while cur != GOAL and moves < max_moves and plan:
        tile, frm, to = plan[0]
        a, b = np.array(divmod(frm, COLS)), np.array(divmod(to, COLS))
        d = (b - a).astype(float)
        target = env.cell_xy(to)
        mv = dict(n=moves, tile=int(tile), frm=int(frm), to=int(to), dir=d.tolist(), draws=[], nudges=[])
        env.counter = env.new_counter()
        if not args.no_recentre:
            mv["nudges"] += recentre_for_move(env, cur, tile, frm, to, d, nrng, args, moves, tol=args.recentre_tol)
        for k in range(args.max_draws):
            p, _ = env.tile_xy(tile)
            rem = float((target - p[:2]) @ d)
            if rem < DONE_TOL:
                break
            length = rem if rem <= args.max_draw else (args.max_draw if rem - args.max_draw >= MIN_DRAW else rem / 2)
            clear = env.back_clearance(tile, d)
            if clear < MIN_BACK and not args.no_recentre and k == 0 and not mv.get("forced_recentre"):
                mv["forced_recentre"] = clear * 1000
                print(f"    clearance {clear * 1000:.1f} mm < {MIN_BACK * 1000:.0f} mm -> re-centre with a tight tolerance", flush=True)
                mv["nudges"] += recentre_for_move(env, cur, tile, frm, to, d, nrng, args, moves, tol=FORCE_TOL,
                                                  only_clearance=True)
                clear = env.back_clearance(tile, d)
            if clear < MIN_BACK:
                mv["blocked"] = f"only {clear * 1000:.1f} mm behind the fingertip"
                break
            env.tag = (moves, k, 0)
            obs = env.begin_draw(tile, d, length, args.aim_noise, rng)
            policy.reset()
            done = False
            while not done:
                env.tag = (moves, k, env._phase(env.t) + 1)
                obs, r, done, _, info = env.step(policy(env, obs))
            env.end_draw()
            info.update(length_cm=length * 100, back_clear_mm=None if np.isinf(clear) else clear * 1000)
            mv["draws"].append({kk: v for kk, v in info.items() if kk != "fingers"} | dict(fingers=sorted(info.get("fingers", {}))))
            if info.get("failed"):
                break
        p, q = env.tile_xy(tile)
        err = p[:2] - target
        mv.update(along_err_mm=float(err @ d) * 1000, lat_err_mm=float(err @ np.array([-d[1], d[0]])) * 1000,
                  yaw_deg=float(tile_yaw_deg(q)), tilt_deg=float(np.degrees(cube_tilt(q))),
                  contacts=dict(tip=env.counter["tip"], knuckle=env.counter["knuckle"], palm=env.counter["palm"],
                                fingers=sorted(env.counter["fingers"]), bad_links=sorted(env.counter["bad_links"])))
        for c in ("tip", "knuckle", "palm"):
            totals[c] += env.counter[c]
        totals["bad_links"] |= env.counter["bad_links"]
        env.counter = None
        moves += 1
        new = env.read_board()
        mv["board_after"] = list(new) if new is not None else None
        expected = list(cur)
        expected[to], expected[frm] = tile, 0
        dirty = mv["contacts"]["knuckle"] + mv["contacts"]["palm"] > 0
        print(f"  move {moves}: tile {tile} {frm}->{to} dir {d.astype(int).tolist()}  draws {len(mv['draws'])}  "
              f"along {mv['along_err_mm']:+.1f} mm  lat {mv['lat_err_mm']:+.1f} mm  yaw {mv['yaw_deg']:+.1f} deg  "
              f"nudges {len([x for x in mv['nudges'] if 'moved_mm' in x])}  "
              f"contacts tip {mv['contacts']['tip']} knuckle {mv['contacts']['knuckle']} palm {mv['contacts']['palm']}"
              f"{'  ' + str(mv['contacts']['bad_links']) if dirty else ''}  board {new}", flush=True)
        out["moves"].append(mv)
        if dirty and not args.keep_going:
            stop = "knuckle / palm contact"
            break
        if mv.get("blocked"):
            stop = "blocked: " + mv["blocked"]
            break
        if new == tuple(expected):
            cur, plan = new, plan[1:]
        elif new is not None:
            cur = new
            plan = solve(new) if env.pitch >= required_pitch() - 1e-9 else solve_restricted(new)
            out["replans"] += 1
            print(f"    board differs from the plan -> re-planned: {len(plan) if plan else None} slides", flush=True)
            if plan is None:
                stop = "no plan from the real board"
                break
        else:
            stop = "a tile left the grid"
            break
    clean = totals["knuckle"] == 0 and totals["palm"] == 0
    solved = cur == GOAL
    out.update(solved=bool(solved), clean=bool(clean), success=bool(solved and clean), slides=moves,
               stop=stop or ("solved" if solved else "move limit"),
               contacts=dict(tip=totals["tip"], knuckle=totals["knuckle"], palm=totals["palm"],
                             bad_links=sorted(totals["bad_links"])),
               draws=sum(len(m["draws"]) for m in out["moves"]),
               nudges=sum(len([x for x in m["nudges"] if "moved_mm" in x]) for m in out["moves"]),
               nudges_skipped=sum(len([x for x in m["nudges"] if "skipped" in x]) for m in out["moves"]),
               max_abs_yaw_deg=max([abs(m["yaw_deg"]) for m in out["moves"]], default=0.0),
               max_lat_err_mm=max([abs(m["lat_err_mm"]) for m in out["moves"]], default=0.0))
    print(f"[{ep_tag}] {'SOLVED' if solved else 'NOT solved'} in {moves} slides (optimal {optimal}), {out['replans']} re-plans, "
          f"{out['nudges']} nudges, "
          f"{'fingertips only' if clean else 'KNUCKLE/PALM CONTACT -> FAIL'}  ({out['stop']})", flush=True)
    return out


def save_npz(env, path, ep):
    if not env.rows:
        return
    rows = env.rows
    names = [env.link_names[k] for k, _ in env.link_list]
    np.savez_compressed(path, t=np.array([r["t"] for r in rows]), pos=np.array([r["pos"] for r in rows]),
                        quat=np.array([r["quat"] for r in rows]), tiles=np.array([r["tiles"] for r in rows]),
                        force=np.array([r["force"] for r in rows]), tag=np.array([r["tag"] for r in rows]),
                        cells=np.array([env.cell_xy(i) for i in range(ROWS * COLS)]),
                        link_class=np.array([hand_link_class(n)[0] for n in names]),
                        info=json.dumps(ep, default=lambda o: sorted(o) if isinstance(o, set) else float(o)))


def save_meta(env):
    pf = env.prefab
    meshes = {pf.links[i].name: str(pf.links[i].render_model_file) for i in range(len(pf.links)) if pf.links[i].render_model_file}
    names = [env.link_names[k] for k, _ in env.link_list]
    (CACHE / "meta.json").write_text(json.dumps(dict(
        names=names, meshes={n: meshes[n] for n in names if n in meshes}, tile=TILE.tolist(), pitch=env.pitch,
        origin=env.origin.tolist(), rows=ROWS, cols=COLS,
        tag="(move, draw, phase): phase 0 = transit, 1..4 = env phase (descend, pull, hold, release); "
            "draw < 0 = re-centre nudge (phase 0 transit, 1 descend, 2 pull, 3 hold, 4 release)",
        record_hz=1.0 / (DT * REC_EVERY)), indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", type=str, default=None, help="e.g. 4,1,2,5,3,0 (row by row, 0 = gap)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--min-slides", type=int, default=8)
    ap.add_argument("--max-slides", type=int, default=12)
    ap.add_argument("--policy", choices=sorted(POLICIES), default="learned")
    ap.add_argument("--pitch", type=float, default=PITCH)
    ap.add_argument("--max-draw", type=float, default=MAX_DRAW)
    ap.add_argument("--max-draws", type=int, default=3, help="draws per slide (closed loop on the tile position)")
    ap.add_argument("--aim-noise", type=float, default=0.002)
    ap.add_argument("--jitter", type=float, default=0.0, help="random tile placement error at the start [m]")
    ap.add_argument("--keep-going", action="store_true", help="don't stop at a knuckle / palm contact (still a failure)")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--no-recentre", action="store_true", help="old behaviour: no fingertip re-centre nudges")
    ap.add_argument("--recentre-tol", type=float, default=RECENTRE_TOL, help="nudge tiles off centre by more than this [m]")
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()

    if args.pitch < required_pitch() - 1e-9:
        print(f"pitch {args.pitch * 100:.1f} cm < {required_pitch() * 100:.1f} cm: some cells can't be drawn from; "
              f"using the restricted planner (may find no plan)", flush=True)
    OUT_RUN.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    env = FingertipBoard(seed=args.seed, pitch=args.pitch, record=not args.no_record)
    policy = POLICIES[args.policy]()
    if not args.no_record:
        save_meta(env)
    dist = distances_from_goal()
    episodes, t0 = [], time.time()
    for e in range(args.episodes):
        seed = args.seed + e
        rng = np.random.default_rng(seed)
        if args.board:
            board = tuple(int(v) for v in args.board.split(","))
            assert sorted(board) == list(range(ROWS * COLS)) and board in dist, "not a solvable 2 x 3 board"
        else:
            board = random_board(rng, args.min_slides, args.max_slides)
        ts = time.time()
        ep = run_episode(env, board, policy, rng, args, f"ep {e} seed {seed}")
        ep.update(seed=seed, policy=args.policy, wall_s=time.time() - ts)
        if not args.no_record:
            save_npz(env, CACHE / f"{args.policy}_seed{seed}{'' if args.no_recentre else '_recentre'}.npz", ep)
        episodes.append(ep)
    n = len(episodes)
    summary = dict(policy=args.policy, episodes=n, pitch=args.pitch, aim_noise=args.aim_noise,
                   solved=sum(e["solved"] for e in episodes) / n, clean=sum(e["clean"] for e in episodes) / n,
                   success=sum(e.get("success", False) for e in episodes) / n,
                   slides_over_optimal=float(np.mean([e["slides"] - e["optimal_slides"] for e in episodes
                                                      if e.get("solved") and e["optimal_slides"] is not None] or [np.nan])),
                   knuckle_steps=sum(e.get("contacts", {}).get("knuckle", 0) for e in episodes),
                   palm_steps=sum(e.get("contacts", {}).get("palm", 0) for e in episodes),
                   recentre=not args.no_recentre,
                   slides_mean=float(np.mean([e.get("slides", 0) for e in episodes])),
                   optimal_mean=float(np.mean([e["optimal_slides"] or 0 for e in episodes])),
                   replans=sum(e.get("replans", 0) for e in episodes),
                   nudges=sum(e.get("nudges", 0) for e in episodes),
                   nudges_skipped=sum(e.get("nudges_skipped", 0) for e in episodes),
                   stops={s: sum(e["stop"] == s for e in episodes) for s in sorted({e["stop"] for e in episodes})},
                   wall_s=time.time() - t0)
    tag = args.tag or (f"board_{args.board.replace(',', '')}" if args.board else f"seed{args.seed}_n{n}")
    tag += "_norecentre" if args.no_recentre and not args.tag else ""
    path = OUT_RUN / f"results_{args.policy}_{tag}.json"
    path.write_text(json.dumps(dict(summary=summary, args=vars(args), episodes=episodes), indent=2,
                               default=lambda o: sorted(o) if isinstance(o, set) else float(o)))
    print(f"\n{args.policy}: solved {summary['solved'] * 100:.0f} %, fingertips only {summary['clean'] * 100:.0f} %, "
          f"nudges {summary['nudges']}, re-plans {summary['replans']}, "
          f"success {summary['success'] * 100:.0f} %  ({n} episodes, {summary['wall_s'] / 60:.1f} min)  -> {path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        try:
            import superdex.physics as _sdp
            _sdp.shutdown()
        except Exception:  # noqa: BLE001
            pass
