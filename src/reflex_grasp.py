"""Project 2, task: REFLEX GRASP - feel a slip with the fingertips and squeeze harder, like a human hand.

The OpenArm right hand picks up a cube of a random material, carries it to a new spot with
a SHAKY motion (side-to-side wobble, like walking with it), and sets it down. Three hands:

  gentle  - fixed light grip (0.85). Uses little force; heavy/slippery objects fall out.
  strong  - fixed maximum grip (1.40). Holds everything, but always squeezes as hard as it can
            (wasted effort, and would crush fragile things).
  reflex  - starts light (0.85). Every 20 ms the trained SLIP DETECTOR (models/slip_mlp.pt, touch
            only) looks at the last 0.2 s of fingertip forces; when it says "slipping", the grip
            tightens a notch (+0.08, up to 1.40). Never loosens during the carry.

Measured per episode: placed (cube within 4 cm of the goal), dropped, average grip, and average
squeeze force from the touch sensors.

  python reflex_grasp.py --per-material 6 --workers 3      # 6 materials x 3 hands x 6 = 108 episodes
  python reflex_grasp.py --demo                            # 3 logged episodes (steel) for videos
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOG_EVERY = 4                    # 50 Hz
GRIP_LIGHT, GRIP_MAX, GRIP_STEP = 0.85, 1.40, 0.08
SHAKE_AMP, SHAKE_HZ = 0.025, 1.5          # ~0.25 g side-to-side wobble
HANDS = ["gentle", "strong", "reflex"]


class SlipDetector:
    def __init__(self):
        import torch
        import torch.nn as nn
        ck = torch.load(HERE / "models" / "slip_mlp.pt", weights_only=False)
        self.torch, self.win = torch, int(ck["win"])
        self.mu, self.sd = ck["mu"].astype(np.float32), ck["sd"].astype(np.float32)
        n_in = self.win * len(self.mu)
        self.net = nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.buf = []

    def __call__(self, touch, grip):
        # the detector was trained with grips in [0, 1]: feed the clipped value
        x = np.concatenate([touch.reshape(-1), [min(grip, 1.0)]]).astype(np.float32)
        self.buf = (self.buf + [(x - self.mu) / self.sd])[-self.win:]
        if len(self.buf) < self.win:
            return 0.0
        with self.torch.no_grad():
            return float(self.torch.sigmoid(self.net(self.torch.tensor(np.concatenate(self.buf))[None]))[0, 0])


def run_episode(seed: int, hand: str, mat_name: str, log_frames: bool = False):
    import superdex.physics as sdp
    import openarm_pick_place as opp
    from materials import MATERIALS, spawn_cube
    from openarm_touch import OpenArmPickPlace, TouchSensors3Axis

    opp.FINGER_STIFF = 3.0
    mat = MATERIALS[mat_name]
    rng = np.random.default_rng(seed)

    class Env(OpenArmPickPlace):
        def setup_objects(self, r):
            self.pick = np.array([r.uniform(0.36, 0.42), r.uniform(-0.30, -0.22), opp.TABLE_Z + opp.BLOCK / 2])
            self.place = self.pick + [r.uniform(-0.04, 0.02), r.uniform(0.14, 0.20), 0]
            self.block = spawn_cube(self.scene, mat, self.pick + [0, 0, 0.001])

        def block_pos(self):
            bb = self.block.get_aabb_world()
            return (np.asarray(bb.min, float) + np.asarray(bb.max, float)) / 2

    env = Env(rng)
    touch = TouchSensors3Axis(env.scene, env.arm)
    det = SlipDetector() if hand == "reflex" else None
    g_hold = GRIP_MAX if hand == "strong" else GRIP_LIGHT
    up, lift = np.array([0, 0, 0.12]), np.array([0, 0, 0.10])
    grasp = env.pick + [0, 0, 0.002]
    plan = [  # name, seconds, target, grip at end, shake?
        ("approach", 1.6, env.pick + up, 0.0, False),
        ("descend", 1.0, grasp, 0.0, False),
        ("squeeze", 1.2, grasp, g_hold, False),
        ("lift", 1.0, env.pick + lift, g_hold, False),
        ("carry", 3.0, env.place + lift, g_hold, True),
        ("lower", 1.2, env.place + [0, 0, 0.004], g_hold, False),
        ("release", 0.8, env.place + [0, 0, 0.004], 0.0, False),
        ("retreat", 0.8, env.place + up, 0.0, False),
    ]
    reflex_extra = 0.0                    # how much the reflex has tightened so far
    stats = dict(grip=[], force=[], slip_p=[], tightenings=0)
    frames = {k: [] for k in ("joints", "block_center", "grip", "slip_p", "force", "phase")} if log_frames else None
    start, base, step = env.grasp_point(), 0.0, 0
    grip = 0.0
    dropped_at = None
    for pi, (name, dur, target, g_end, shake) in enumerate(plan):
        n, g0 = int(round(dur / opp.DT)), base
        for k in range(n):
            s = (k + 1) / n
            pos = start + (target - start) * s * s * (3 - 2 * s)
            if shake:                      # side-to-side wobble, fading in and out
                env_w = np.sin(np.pi * s)
                pos = pos + np.array([SHAKE_AMP * env_w * np.sin(2 * np.pi * SHAKE_HZ * k * opp.DT), 0, 0.5 * SHAKE_AMP * env_w * np.sin(4 * np.pi * SHAKE_HZ * k * opp.DT)])
            base = g0 + (g_end - g0) * s           # planned grip (without the reflex)
            grip = min(GRIP_MAX, base + (reflex_extra if name in ("lift", "carry", "lower") else 0.0))
            q = env.command(env.solve(pos), grip)
            env.target.pose_dofs = sdp.DynamicArrayReal(q.tolist())
            env.ctrl.compute_output(env.obsv, env.target)
            env.scene.step(opp.DT)
            step += 1
            if step % LOG_EVERY:
                continue
            feats, _ = touch.read()
            p = det(feats, grip) if det is not None else 0.0
            if det is not None and name in ("lift", "carry", "lower") and p > 0.5 and grip < GRIP_MAX:
                reflex_extra = min(GRIP_MAX - GRIP_LIGHT, reflex_extra + GRIP_STEP)
                stats["tightenings"] += 1
            if name in ("lift", "carry", "lower"):
                stats["grip"].append(grip)
                stats["force"].append(float(feats[:5, 0].sum()))
                stats["slip_p"].append(p)
                # dropped = cube fell more than 5 cm below the grasp point while it should be in the hand
                if dropped_at is None and env.grasp_point()[2] - env.block_pos()[2] > 0.05:
                    dropped_at = name
            if frames is not None:
                frames["joints"].append(env.joints().astype(np.float32))
                frames["block_center"].append(env.block_pos())
                frames["grip"].append(grip)
                frames["slip_p"].append(p)
                frames["force"].append(float(feats[:5, 0].sum()))
                frames["phase"].append(pi)
        start = target.copy()
        if name == "lift":   # measure where the cube sits in the hand and aim the rest of the motion with it
            hold = env.block_pos() - env.grasp_point()
            hold[2] = 0.0
            for j in range(pi + 1, len(plan)):
                nm, du, tg, ge, sh = plan[j]
                plan[j] = (nm, du, tg - hold, ge, sh)
    final = env.block_pos()
    err = float(np.linalg.norm(final[:2] - env.place[:2]))
    on_table = final[2] < opp.TABLE_Z + 0.04
    env.close()
    res = dict(seed=seed, hand=hand, material=mat_name, placed=bool(on_table and err < 0.04 and dropped_at is None),
               dropped=dropped_at is not None, dropped_in=dropped_at, place_err_cm=round(err * 100, 2),
               mean_grip=float(np.mean(stats["grip"])), mean_force=float(np.mean(stats["force"])),
               tightenings=stats["tightenings"], max_slip_p=float(np.max(stats["slip_p"])) if stats["slip_p"] else 0.0)
    if frames is not None:
        res["frames"] = {k: np.asarray(v) for k, v in frames.items()}
    return res


def _worker(jobs):
    os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../superdex/project_superdex/assets")))
    import superdex.physics as sdp
    sdp.initialize(num_worker_threads=0)
    out = []
    try:
        for seed, hand, mat in jobs:
            t0 = time.perf_counter()
            r = run_episode(seed, hand, mat)
            out.append(r)
            print(f"  {mat:7s} {hand:6s} seed {seed:4d}: {'PLACED ' if r['placed'] else ('DROPPED' if r['dropped'] else 'missed ')}"
                  f" grip {r['mean_grip']:.2f} force {r['mean_force']:5.1f} N tighten x{r['tightenings']:2d} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    finally:
        sdp.shutdown()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-material", type=int, default=6)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--demo", action="store_true", help="log 3 steel episodes (one per hand) for videos")
    args = ap.parse_args()
    from materials import MATERIALS
    mats = list(MATERIALS)

    if args.demo:
        os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../superdex/project_superdex/assets")))
        import superdex.physics as sdp
        sdp.initialize(num_worker_threads=0)
        out_dir = HERE / "data_reflex"
        out_dir.mkdir(exist_ok=True)
        try:
            for hand in HANDS:
                r = run_episode(7, hand, "steel", log_frames=True)
                fr = r.pop("frames")
                np.savez_compressed(out_dir / f"demo_steel_{hand}.npz", **fr, meta=json.dumps(r))
                print(hand, {k: r[k] for k in ("placed", "dropped", "dropped_in", "place_err_cm", "mean_grip", "mean_force", "tightenings")}, flush=True)
        finally:
            sdp.shutdown()
        return

    jobs = [(1000 + i, hand, m) for m in mats for i in range(args.per_material) for hand in HANDS]
    chunks = [jobs[i::args.workers] for i in range(args.workers)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = [r for part in pool.map(_worker, chunks) for r in part]
    print(f"\n{len(results)} episodes in {(time.time() - t0) / 60:.1f} min\n")
    summary = {}
    print(f"{'material':8s} " + " ".join(f"{h:>22s}" for h in HANDS))
    for m in mats + ["ALL"]:
        row = []
        for h in HANDS:
            rs = [r for r in results if r["hand"] == h and (m == "ALL" or r["material"] == m)]
            placed = np.mean([r["placed"] for r in rs])
            force = np.mean([r["mean_force"] for r in rs])
            summary.setdefault(m, {})[h] = dict(placed=float(placed), mean_force=float(force),
                                                mean_grip=float(np.mean([r["mean_grip"] for r in rs])), n=len(rs))
            row.append(f"{placed * 100:5.0f}% placed {force:5.1f} N")
        print(f"{m:8s} " + " ".join(f"{x:>22s}" for x in row))
    (HERE / "models" / "reflex_grasp_results.json").write_text(json.dumps(dict(summary=summary, episodes=results), indent=2))
    print("\nsaved models/reflex_grasp_results.json")


if __name__ == "__main__":
    main()
