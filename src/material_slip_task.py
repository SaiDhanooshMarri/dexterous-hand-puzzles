"""Project 2, task: identify an object's MATERIAL and detect SLIP from fingertip touch only.

The hand explores the object like a person does (haptic "exploratory procedures"):
  1. squeeze   - grip rises slowly       -> how hard does it push back?   (stiffness)
  2. lift/hold - pick it up and hold      -> how much load on the fingers? (weight)
  3. loosen    - grip relaxes slowly      -> when does it start to slide?  (friction)
Six materials (materials.py): steel, glass, plastic, wood, rubber (soft FEM), foam (soft FEM).

Every frame (50 Hz) records the 6 three-axis touch sensors (5 fingertips + palm:
normal + 3 shear), the 20 finger joint angles, the grip command, and the ground-truth
labels: material, slip (object sliding in the hand), dropped.

Then `train_material_slip.py` trains two small networks on the touch data only:
  - material classifier (whole exploration -> which of the 6 materials)
  - slip detector       (last 0.2 s of touch -> is it slipping right now?)

Usage (SuperDex venv):
  python material_slip_task.py --episodes 240 --workers 5     # record dataset -> data_material/
  python material_slip_task.py --episodes 1 --verbose         # one episode, printed
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RATE_EVERY = 4                 # log every 4 physics steps = 50 Hz
SLIP_SPEED = 0.02              # m/s object-vs-hand speed that counts as slipping


def run_episode(seed: int, verbose: bool = False):
    import superdex.physics as sdp
    import openarm_pick_place as opp
    from materials import MATERIALS, spawn_cube
    from openarm_touch import OpenArmPickPlace, TouchSensors3Axis

    opp.FINGER_STIFF = 3.0      # a firmer hand than the pick-and-place demo
    names = list(MATERIALS)
    rng = np.random.default_rng(seed)
    mat_id = int(rng.integers(len(names)))
    mat = MATERIALS[names[mat_id]]
    grip_max = float(rng.uniform(0.75, 1.0))       # how hard this episode squeezes
    grip_min = float(rng.uniform(0.0, 0.35))       # how far it loosens

    class Env(OpenArmPickPlace):
        def setup_objects(self, r):
            self.pick = np.array([r.uniform(0.37, 0.43), r.uniform(-0.28, -0.20), opp.TABLE_Z + opp.BLOCK / 2])
            self.place = self.pick.copy()
            self.block = spawn_cube(self.scene, mat, self.pick + [0, 0, 0.001])

        def block_pos(self):
            bb = self.block.get_aabb_world()
            return (np.asarray(bb.min, float) + np.asarray(bb.max, float)) / 2

    env = Env(rng)
    touch = TouchSensors3Axis(env.scene, env.arm)
    up, lift = np.array([0, 0, 0.12]), np.array([0, 0, 0.10])
    grasp = env.pick + [0, 0, 0.002]
    plan = [  # name, duration, target, grip at end
        ("approach", 1.6, env.pick + up, 0.0),
        ("descend", 1.0, grasp, 0.0),
        ("squeeze", 1.2, grasp, grip_max),
        ("settle", 0.4, grasp, grip_max),
        ("lift", 1.0, env.pick + lift, grip_max),
        ("hold", 0.6, env.pick + lift, grip_max),
        ("loosen", 1.6, env.pick + lift, grip_min),
        ("after", 0.6, env.pick + lift, grip_min),
    ]
    log = {k: [] for k in ("t", "phase", "touch", "fingers", "grip", "obj_rel", "slip", "contact_slip")}
    start, grip, step = env.grasp_point(), 0.0, 0
    prev_rel = None
    for pi, (name, dur, target, g_end) in enumerate(plan):
        n = int(round(dur / opp.DT))
        g0 = grip
        for k in range(n):
            s = (k + 1) / n
            s_smooth = s * s * (3 - 2 * s)
            pos = start + (target - start) * s_smooth
            grip = g0 + (g_end - g0) * s                     # linear grip ramps
            q = env.command(env.solve(pos), grip)
            env.target.pose_dofs = sdp.DynamicArrayReal(q.tolist())
            env.ctrl.compute_output(env.obsv, env.target)
            env.scene.step(opp.DT)
            step += 1
            if step % RATE_EVERY == 0:
                feats, cslip = touch.read()
                rel = env.block_pos() - env.grasp_point()
                v = 0.0 if prev_rel is None else float(np.linalg.norm(rel - prev_rel) / (RATE_EVERY * opp.DT))
                prev_rel = rel
                in_hand = pi >= 2 and feats[:5, 0].sum() > 0.05
                log["t"].append(step * opp.DT)
                log["phase"].append(pi)
                log["touch"].append(feats.astype(np.float32))
                log["fingers"].append(env.joints()[opp.R_HAND].astype(np.float32))
                log["grip"].append(grip)
                log["obj_rel"].append(rel)
                log["slip"].append(bool(in_hand and v > SLIP_SPEED))
                log["contact_slip"].append(cslip.astype(np.float32))
        start = target.copy()
    final_z = env.block_pos()[2]
    held_after_lift = bool(np.asarray(log["obj_rel"])[np.asarray(log["phase"]) == 5][:, 2].mean() > -0.06)
    dropped = bool(final_z < opp.TABLE_Z + 0.04)
    env.close()
    out = {k: np.asarray(v) for k, v in log.items()}
    out.update(material=mat_id, material_name=names[mat_id], grip_max=grip_max, grip_min=grip_min,
               held_after_lift=held_after_lift, dropped=dropped, seed=seed, final_z=final_z)
    if verbose:
        print(f"seed {seed}: {names[mat_id]:7s} grip {grip_max:.2f}->{grip_min:.2f}  held={held_after_lift} "
              f"dropped={dropped} slip frames={int(out['slip'].sum())}/{len(out['slip'])}", flush=True)
    return out


def _worker(args):
    seeds, out_dir = args
    import superdex.physics as sdp
    sdp.initialize(num_worker_threads=0)
    done = []
    try:
        for s in seeds:
            t0 = time.perf_counter()
            ep = run_episode(s)
            np.savez_compressed(out_dir / f"ep_{s:05d}.npz", **ep)
            done.append(s)
            print(f"  ep {s:5d} {ep['material_name']:7s} held={ep['held_after_lift']!s:5s} dropped={ep['dropped']!s:5s} "
                  f"slip={int(ep['slip'].sum()):3d}/{len(ep['slip'])}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    finally:
        sdp.shutdown()
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "data_material")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(args.seed, args.seed + args.episodes))
    if args.workers <= 1 or args.episodes == 1:
        import superdex.physics as sdp
        sdp.initialize(num_worker_threads=0)
        try:
            for s in seeds:
                ep = run_episode(s, verbose=True)
                np.savez_compressed(args.out / f"ep_{s:05d}.npz", **ep)
        finally:
            sdp.shutdown()
        return
    chunks = [(seeds[i::args.workers], args.out) for i in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        n = sum(len(d) for d in pool.map(_worker, chunks))
    print(f"Done: {n} episodes in {args.out}")


if __name__ == "__main__":
    main()
