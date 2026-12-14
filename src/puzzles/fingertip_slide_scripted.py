"""Scripted fingertip-pull baselines for FingertipSlideEnv (sanity check before any RL).

  open-loop   : follow the scripted wrist path exactly (zero residual).
  touch-stop  : touch feedback only, no tile pose. Wait until the index pad FEELS the tile, note where
                the fingertip was at that moment, then draw it exactly one cell further and stop
                (lengthening or shortening the scripted pull as needed).

Reports success rate, which parts of the hand touched the tile, tile yaw and position error, for the
one-finger ("index") and two-finger ("index_middle") pointing poses.

  python fingertip_slide_scripted.py [--episodes 8] [--pose index|index_middle|both] [--no-neighbours]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fingertip_slide_env import (ALONG_MAX, CELL, N_ACT, T_DESC, T_HOLD, TOUCH_N, FingertipSlideEnv)
from grasp_carry_env import PADS

HERE = Path(__file__).resolve().parent
PAD_SQUASH = 0.002          # the pad and finger give a little under load: pull this much extra


def open_loop():
    def act(env, obs):
        return np.zeros(N_ACT, np.float32)
    act.reset = lambda: None
    return act


def touch_stop():
    st = {}

    def reset():
        st.clear()

    def act(env, obs):
        a = np.zeros(N_ACT, np.float32)
        if env.t < T_DESC:
            return a
        along_now = env.base_s(env.t) + env.cmd[11] * ALONG_MAX        # where the fingertip is being driven
        F = np.linalg.norm(env._force_vecs(), axis=1)
        felt = F[PADS.index("index")] > TOUCH_N or F[PADS.index("middle")] > TOUCH_N
        if "s_contact" not in st and felt:
            st["s_contact"] = along_now
        if "s_contact" in st:
            want = st["s_contact"] + CELL + PAD_SQUASH
        else:                                                           # no touch yet: keep reaching, up to +2 cm
            want = env.base_s(env.t) + (ALONG_MAX if env.base_s(env.t) >= env.s_end - 1e-4 else 0.0)
        if env.t >= T_HOLD:
            want = st.get("s_contact", env.s_end - CELL) + CELL + PAD_SQUASH
        a[0] = np.clip((want - env.base_s(env.t)) / ALONG_MAX, -1, 1)
        return a
    act.reset = reset
    return act


def run(env, policy, n, pose, seed0=50000):
    rows = []
    for i in range(n):
        policy.reset()
        obs, _ = env.reset(seed=seed0 + i, options=dict(pose=pose, dir=i % 4))
        done = False
        R = 0.0
        while not done:
            obs, r, done, _, info = env.step(policy(env, obs))
            R += r
        info["return"] = R
        rows.append(info)
    return rows


def summary(rows):
    m = lambda k: float(np.mean([r[k] for r in rows if k in r]))   # noqa: E731
    fingers = {}
    for r in rows:
        for f, v in r.get("fingers", {}).items():
            fingers[f] = fingers.get(f, 0) + v
    return dict(success=m("success"), only_fingertips=m("only_fingertips"), pos_err_cm=m("pos_err_cm"),
                along_err_cm=m("along_err_cm"), lat_err_cm=m("lat_err_cm"), abs_yaw_deg=float(np.mean([abs(r["yaw_deg"]) for r in rows])),
                max_yaw_deg=m("max_yaw_deg"), tilt_deg=m("tilt_deg"), knuckle_steps=m("knuckle_steps"), palm_steps=m("palm_steps"),
                tip_steps=m("tip_steps"), max_tip_force=m("max_tip_force"), neighbour_moved_mm=m("neighbour_moved_mm"),
                failed=[r.get("failed") for r in rows if r.get("failed")], fingers_touching_steps=fingers, ret=m("return"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--pose", default="both")
    ap.add_argument("--no-neighbours", action="store_true")
    a = ap.parse_args()
    poses = ("index", "index_middle") if a.pose == "both" else (a.pose,)
    env = FingertipSlideEnv(seed=0, pose=poses[0], neighbours=not a.no_neighbours)
    t0 = time.time()
    results = {}
    for pose in poses:
        for name, pol in (("open-loop", open_loop()), ("touch-stop", touch_stop())):
            rows = run(env, pol, a.episodes, pose)
            s = results[f"{pose} / {name}"] = summary(rows)
            for i, r in enumerate(rows):
                print(f"  {pose:12s} {name:10s} ep {i} dir {r['dir']}: {'OK  ' if r['success'] else 'fail'} "
                      f"err {r['pos_err_cm']:.1f} cm (along {r['along_err_cm']:+.1f}, across {r['lat_err_cm']:+.1f})  "
                      f"yaw {r['yaw_deg']:+.1f} deg  tilt {r['tilt_deg']:.1f}  tip/knuckle/palm steps "
                      f"{r['tip_steps']}/{r['knuckle_steps']}/{r['palm_steps']}  fingers {r['fingers']}  "
                      f"neighbours {r['neighbour_moved_mm']:.1f} mm{'  FAILED: ' + r['failed'] if r.get('failed') else ''}", flush=True)
            print(f"{pose:12s} {name:10s} success {s['success'] * 100:5.1f}%  fingertips only {s['only_fingertips'] * 100:5.1f}%  "
                  f"err {s['pos_err_cm']:.1f} cm  |yaw| {s['abs_yaw_deg']:.1f} deg (max {s['max_yaw_deg']:.1f})  "
                  f"knuckle {s['knuckle_steps']:.1f} / palm {s['palm_steps']:.1f} steps", flush=True)
    clear = {k: dict(cm=round(v[0], 1), lowest_link=v[1]) for k, v in env.clearance.items()}
    print("clearance of the lowest non-fingertip link origin above the fingertip:", clear)
    out = HERE / "runs" / "fingertip_slide"
    out.mkdir(parents=True, exist_ok=True)
    (out / "scripted_baseline.json").write_text(json.dumps(dict(results=results, clearance=clear), indent=2))
    print(f"{time.time() - t0:.0f} s; saved {out / 'scripted_baseline.json'}")


if __name__ == "__main__":
    main()
