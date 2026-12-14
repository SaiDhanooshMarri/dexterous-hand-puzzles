"""Tactile-sensor demo: the Wuji index fingertip presses on four objects and we save the tactile images.

Scripted only (no training). The hand floats on the same compliant mount as grasp_carry_env.py,
points its index finger (others curled, thumb tucked), tilted down 20 deg like a person pressing
with the finger pad, and comes down on:
    flat          the top face of a 2.5 cm box
    edge          a 2.5 cm cube turned 45 deg, so a sharp edge runs ACROSS the finger
    marker_across a 1.2 cm diameter cylinder (marker-like) lying across the finger
    marker_along  the same cylinder lying ALONG the finger
It stops at a 2.5 N press (touch-stop), holds, then drags 4 cm sideways while pressing (shear/slip).
All objects are static, so the scene is deterministic.

Outputs (puzzles/tactile_out/): tactile_demo.png (8x8 and 16x16 images + features per case),
tactile_panel_example.png (the 5-finger heat-map panel), tactile_demo.json, tactile_demo.npz.

Run: PYTHONIOENCODING=utf-8 /d/superdex/.venv/Scripts/python.exe -u tactile_demo.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("GC_FINGER_STIFF", "10")          # a pressing finger must not buckle
OUT = HERE / "tactile_out"

TILT = float(os.environ.get("TD_TILT", 20.0))
F_GOAL = 2.5                     # N, touch-stop press force
DRAG = 0.04                      # m, sideways drag after the hold (the mount + finger absorb the first ~1-2 cm)
N_DRAG = 80                      # steps (0.4 s)
THUMB_TUCK = [0.9, -0.30, 0.60, 0.60]
INDEX = [0.0, 0.0, 0.0, 0.0]          # straight: the flat of the pad meets the object
FIST = [1.50, 0.0, 1.40, 0.98]
POSE = np.array(THUMB_TUCK + INDEX + FIST * 3)


def cylinder_mesh(r, length, seg=48):
    """Closed cylinder, axis along local z."""
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    v = np.concatenate([np.c_[ring, np.full(seg, -length / 2)], np.c_[ring, np.full(seg, length / 2)],
                        [[0, 0, -length / 2], [0, 0, length / 2]]]).astype(np.float32)
    f = []
    for i in range(seg):
        j = (i + 1) % seg
        f += [[i, j, seg + j], [i, seg + j, seg + i], [2 * seg, j, i], [2 * seg + 1, seg + i, seg + j]]
    return v, np.array(f, np.int32)


def quat_axis(axis, ang):
    axis = np.asarray(axis, float)
    return np.concatenate([axis * np.sin(ang / 2), [np.cos(ang / 2)]])


def pad_vertices(link_name):
    import h5py
    from superdex.physics.paths import resolve_asset
    from tactile import HAND_ASSET
    bot = Path(str(resolve_asset(HAND_ASSET)))
    links = {l["name"]: l for l in json.loads(bot.read_text())["links"]}
    link = next(l for n, l in links.items() if link_name.endswith(n))
    with h5py.File(bot.parent / link["shape"], "r") as f:
        return np.asarray(f["mesh/coordinates"], float)


def main():
    from grasp_carry_env import DT, GraspCarryEnv, quat_to_R
    from materials import MATERIALS, box_tri_mesh, contact_params
    from tactile import HandTactile, TactileArray, tactile_image, tactile_panel
    from PIL import Image, ImageDraw

    OUT.mkdir(exist_ok=True)
    env = GraspCarryEnv(seed=0)
    sdp, sc, opp = env.sdp, env.scene, env.opp
    rot = np.asarray(opp.hand_down_quat(TILT), float)
    index_pad = env.pads[1]

    # ---------------------------------------------------------------- objects (static, floating 8 cm above the table)
    z_top = opp.TABLE_Z + 0.08
    X = 0.45
    mat = contact_params(MATERIALS["plastic"])
    cases, objs = {}, {}

    def add(name, v, f, pos, q, top):
        shape = sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten())
        a = sc.create_rigid_actor(name=name, shape=shape, is_static=True, contact=mat,
                                  world_from_local=sdp.TransformRT(rotation=list(map(float, q)), translation=list(map(float, pos))))
        cases[name] = np.asarray(top, float)
        objs[name] = a

    h = 0.0125
    v, f = box_tri_mesh([h, h, 0.02])
    add("flat", v, f, [X, -0.30, z_top - 0.02], [0, 0, 0, 1], [X, -0.30, z_top])
    v, f = box_tri_mesh([h, h, h])
    add("edge", v, f, [X, -0.15, z_top - h * np.sqrt(2)], quat_axis([0, 1, 0], np.pi / 4), [X, -0.15, z_top])
    v, f = cylinder_mesh(0.006, 0.08)
    add("marker_across", v, f, [X, 0.0, z_top - 0.006], quat_axis([1, 0, 0], np.pi / 2), [X, 0.0, z_top])
    v, f = cylinder_mesh(0.006, 0.04)     # runs from 8 mm behind the press point to 32 mm ahead (clear of the fist)
    add("marker_along", v, f, [X + 0.012, 0.15, z_top - 0.006], quat_axis([0, 1, 0], np.pi / 2), [X, 0.15, z_top])

    # every hand link gets a force query, so we can check that ONLY the index pad touched
    links = [(sc.get_actor(hh).get_name().rsplit("/", 1)[-1], sc.get_actor(hh)) for hh in env.art.get_nested_link_actors()]
    for _, a in links:
        try:
            a.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
        except sdp.Error:
            pass

    def apply_pose():
        env.target.pose_dofs = sdp.DynamicArrayReal(POSE.tolist())
        env.target.world_from_root = env.art.get_root_transform()
        env.ctrl.compute_output(env.obsv, env.target)

    phys_times = []

    def step(n=1, timed=False):
        for _ in range(n):
            apply_pose()
            t0 = time.perf_counter()
            sc.step(DT)
            if timed:
                phys_times.append(time.perf_counter() - t0)

    def teleport(target):
        wrist = env._mount(np.asarray(target, float), rot)
        env.art.set_root_transform(sdp.TransformRT(rotation=rot.tolist(), translation=wrist.tolist()))
        step(60)

    # ---------------------------------------------------------------- find the pad point that will touch first
    env.grasp_local = np.zeros(3)
    teleport([0.30, 0.35, z_top + 0.10])                  # in free air, away from everything
    pv = pad_vertices(index_pad.get_name())
    ptf = index_pad.get_root_transform()
    Rp, tp = quat_to_R(np.asarray(ptf.rotation, float)), np.asarray(ptf.translation, float)
    world = pv @ Rp.T + tp
    lowest_local = pv[np.argmin(world[:, 2])]
    wtf = env.wrist.get_root_transform()
    Rw, tw = quat_to_R(np.asarray(wtf.rotation, float)), np.asarray(wtf.translation, float)
    env.grasp_local = Rw.T @ (world[np.argmin(world[:, 2])] - tw)     # mount now drives this pad point
    print(f"lowest pad point (pad frame, mm): {np.round(lowest_local * 1000, 1)}  -> control point in wrist frame (mm): "
          f"{np.round(env.grasp_local * 1000, 1)}", flush=True)

    pad_key = hash(index_pad.get_handle())
    link_name = {hash(hh): sc.get_actor(hh).get_name().rsplit("/", 1)[-1] for hh in env.art.get_nested_link_actors()}

    def link_forces():
        out = {}
        for n, a in links:
            try:
                out[n] = float(np.linalg.norm(list(a.get_contact_force_world())))
            except sdp.Error:
                out[n] = 0.0
        return out

    def other_link_force(_obj):
        """Static actors don't support the contact-point query, so: increase of contact force on every hand
        link other than the index pad, relative to free air (where the curled fingers already touch the palm)."""
        now = link_forces()
        d = {n: now[n] - free_air.get(n, 0.0) for n in now if not n.endswith("index_finger_pad")}
        who = tuple(f"{n}:{v:.2f}" for n, v in d.items() if abs(v) > 0.15)
        return float(sum(max(v, 0) for v in d.values() if abs(v) > 0.15)), who

    busy = []
    for n, a in links:
        try:
            busy.append((n, round(float(np.linalg.norm(list(a.get_contact_force_world()))), 2)))
        except sdp.Error:
            pass
    print("hand links already loaded in free air (self-contact, ignored):", [b for b in busy if b[1] > 0.05], flush=True)
    free_air = link_forces()

    fast = None

    def pad_low():
        """World position of the index pad's lowest vertex."""
        t = index_pad.get_root_transform()
        w = pv @ quat_to_R(np.asarray(t.rotation, float)).T + np.asarray(t.translation, float)
        return w[np.argmin(w[:, 2])]

    def press(name, top, hand=None, big=None, raw_dump=False):
        """Descend on `top` until the index pad feels F_GOAL, hold, drag. Returns a result dict."""
        teleport(top + [0, 0, 0.012])
        tgt = top + [0, 0, 0.012]
        res = dict(read_times=[], fast_times=[])
        # the floating hand settles a few mm off its commanded spot (mount compliance + finger reaction):
        # servo the mount in x/y until the pad's lowest point is right above the target, before touching
        # (a slow outer loop: correct once, let the mount settle, repeat; a per-step servo oscillates)
        for _ in range(4):
            err = (top - pad_low())[:2]
            if np.linalg.norm(err) < 3e-4:
                break
            tgt[:2] += err
            env._mount(tgt, rot)
            step(80)
        res["xy_error_mm"] = float(np.linalg.norm((top - pad_low())[:2]) * 1000)

        def read(dt):
            if hand is None:
                return
            t0 = time.perf_counter()
            hand.read(dt)
            res["read_times"].append(time.perf_counter() - t0)
            big.read(dt)
            if fast is not None:
                t0 = time.perf_counter()
                fast.read(dt)
                res["fast_times"].append(time.perf_counter() - t0)

        # descend
        for k in range(2000):
            Fz = np.linalg.norm(np.asarray(index_pad.get_contact_force_world(), float)) if k else 0.0
            if Fz >= F_GOAL or tgt[2] < top[2] - 0.025:
                break
            tgt = tgt - [0, 0, (0.03 if Fz < 0.05 else 0.004) * DT]
            env._mount(tgt, rot)
            step(timed=True)
            read(DT)
        res["descend_steps"] = k
        res["pad_low_vs_top_mm"] = ((pad_low() - top) * 1000).round(1).tolist()
        # hold 0.25 s
        stack, stack16 = [], []
        for _ in range(50):
            step(timed=True)
            read(DT)
            if hand is not None:
                stack.append(hand.images[1].copy())
                stack16.append(big.image.copy())
        if hand is not None:
            res["img8"] = np.mean(stack[-10:], 0)
            res["img16"] = np.mean(stack16[-10:], 0)
            res["feat"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in hand.features[1].items()}
            res["all5"] = hand.images.copy()
            res["all5_feat"] = [dict(f) for f in hand.features]
            res["hold_ratio"] = hand.features[1]["shear_ratio"]
            res["nmap16"] = big.normal_map.copy()
            res["img16_last"] = big.image.copy()
        res["pad_force"] = float(np.linalg.norm(np.asarray(index_pad.get_contact_force_world(), float)))
        res["other_force"], res["other_links"] = other_link_force(objs[name])
        if raw_dump and hand is not None:
            pts = index_pad.get_contact_points_world()
            res["n_raw"] = len(pts)
            key = hash(index_pad.get_handle())
            res["raw_sample"] = [dict(pad_is_a=hash(p.actor_a) == key, distance=p.distance, int_weight=p.int_weight,
                                      force=list(p.force), normal=list(p.normal), pos_a=list(p.pos_a),
                                      element=p.element_index) for p in list(pts)[:6]]
            a_side = sum(hash(p.actor_a) == key for p in pts)
            res["pad_as_a"], res["pad_as_b"] = int(a_side), int(len(pts) - a_side)
            t0 = time.perf_counter()
            for _ in range(20):
                pp = index_pad.get_contact_points_world()
            t1 = time.perf_counter()
            for _ in range(5):
                for p in pp:
                    hash(p.actor_a), hash(p.actor_b)
            t2 = time.perf_counter()
            for _ in range(5):
                for p in pp:
                    (*p.pos_a, *p.normal, *p.force, *p.point_velocity_a, *p.point_velocity_b, p.int_weight, p.distance)
            t3 = time.perf_counter()
            res["profile_ms"] = dict(get_span=(t1 - t0) / 20 * 1e3, handles=(t2 - t1) / 5 * 1e3, fields=(t3 - t2) / 5 * 1e3)
            print("   profile (ms, one pad):", {k: round(v, 3) for k, v in res["profile_ms"].items()}, flush=True)
            res["sum_point_force"] = float(np.linalg.norm(sum(
                (np.asarray(p.force, float) * (1 if hash(p.actor_a) == key else -1) for p in pts), np.zeros(3))))
        # drag sideways (across the finger, world +y) while pressing, 1.5 cm in 0.3 s
        drag = []
        for i in range(N_DRAG):
            env._mount(tgt + [0, DRAG * (i + 1) / N_DRAG, 0], rot)
            step(timed=True)
            read(DT)
            if hand is not None:
                f1 = hand.features[1]
                drag.append([f1["normal"], f1["shear_mag"], f1["cop_speed"], float(f1["slip"]), f1["gt_slip_speed"],
                             f1["shear_ratio"]])
        res["drag"] = np.array(drag) if drag else None
        return res

    # ---------------------------------------------------------------- baseline physics timing, no tactile queries
    base = press("flat", cases["flat"])
    t_base = float(np.median(phys_times))
    phys_times.clear()
    print(f"baseline (no tactile): physics step {t_base * 1e3:.2f} ms, pad force {base['pad_force']:.2f} N", flush=True)

    hand = HandTactile(sc, env.pads[:5], n=8, with_velocity=True)   # velocities only for the slip label
    big = TactileArray(sc, index_pad, n=16, name="index16")
    fast = HandTactile(sc, env.pads[:5], n=8)                         # default settings, for the timing
    print("index patch (u0,u1,v0,v1) mm:", np.round(np.array(hand.arrays[1].patch) * 1000, 1),
          " thumb patch:", np.round(np.array(hand.arrays[0].patch) * 1000, 1), flush=True)
    results = {}
    only = os.environ.get("TD_CASES")
    for name, top in cases.items():
        if only and name not in only.split(","):
            continue
        r = press(name, top, hand, big, raw_dump=(name == "flat"))
        results[name] = r
        f = r["feat"]
        print(f"\n[{name}] descend {r['descend_steps']} steps, pad force {r['pad_force']:.2f} N, other links {r['other_force']:.2f} N {r['other_links']}, "
              f"lowest pad point minus target {r['pad_low_vs_top_mm']} mm, "
              f"contact samples {f['n_points']}", flush=True)
        print(f"   normal {f['normal']:.2f} N  CoP (u,v) {np.round(f['cop'], 1)} mm  area taxel {f['area_taxel_mm2']:.0f} mm2 / "
              f"physics {f['area_physics_mm2']:.1f} mm2  spread {np.round(f.get('std_mm', [0, 0]), 2)} mm  "
              f"elongation {f['elongation']:.2f}  angle {f['angle_deg']:.0f} deg  normal spread {f['normal_spread_deg']:.1f} deg  "
              f"curvature radius {f['curvature_radius_mm']:.1f} mm (fit R2 {f['curv_fit_r2']:.2f})  shear {np.round(f['shear'], 2)} N  "
              f"off-patch {f['off_patch_force']:.2f} N  fallback {f['used_fallback']}", flush=True)
        if r["drag"] is not None and len(r["drag"]):
            d = r["drag"]
            print(f"   drag: max shear {d[:, 1].max():.2f} N, max CoP speed {d[:, 2].max() * 1000:.0f} mm/s, "
                  f"slip flagged {int(d[:, 3].sum())}/{len(d)} steps, max true slip speed {d[:, 4].max() * 1000:.0f} mm/s, "
                  f"normal {d[:, 0].min():.2f}-{d[:, 0].max():.2f} N; shear/normal hold {r['hold_ratio']:.2f}, "
                  f"while truly slipping (>10 mm/s) median {np.median(d[d[:, 4] > 0.01, 5]) if (d[:, 4] > 0.01).any() else float('nan'):.2f}, "
                  f"not slipping {np.median(d[d[:, 4] <= 0.01, 5]) if (d[:, 4] <= 0.01).any() else float('nan'):.2f}", flush=True)
        if "raw_sample" in r:
            print(f"   raw contact points on pad: {r['n_raw']} (pad is actor_a in {r['pad_as_a']}, actor_b in {r['pad_as_b']}); "
                  f"|sum of point forces| {r['sum_point_force']:.3f} N vs total-force query {r['pad_force']:.3f} N", flush=True)
            for s in r["raw_sample"][:4]:
                print("     ", {k: (np.round(v, 5).tolist() if isinstance(v, list) else (round(v, 7) if isinstance(v, float) else v))
                               for k, v in s.items()}, flush=True)

    t_phys = float(np.median(phys_times))
    t_read = float(np.median(sum((r["read_times"] for r in results.values()), [])))
    t_fast = float(np.median(sum((r["fast_times"] for r in results.values()), [])))
    print(f"tactile read, default settings (skip unloaded samples, no velocities): {t_fast * 1e3:.2f} ms for 5 pads -> "
          f"{t_fast / (10 * t_phys) * 100:.0f} % of a 20 Hz control step", flush=True)
    print(f"\ntiming: physics step {t_base * 1e3:.2f} ms without contact-point queries, {t_phys * 1e3:.2f} ms with; "
          f"tactile read (5 pads, 8x8) {t_read * 1e3:.3f} ms. Per 20 Hz control step (10 physics steps + 1 read): "
          f"overhead {(10 * (t_phys - t_base) + t_read) / (10 * t_base) * 100:.1f} %", flush=True)

    # ---------------------------------------------------------------- figure
    cols = list(results)
    W, S8, S16 = 200, 20, 10
    def normal_dev(r):
        """Tilt [deg] of the touched surface relative to its mean, per taxel (16x16): 0 on a flat face."""
        img, nm = r["img16_last"], r["nmap16"]
        m = img > 0.05 * max(img.max(), 1e-9)
        if not m.any():
            return np.zeros_like(img)
        w = img * m
        mu = [(nm[c] * w).sum() / w.sum() for c in range(2)]
        dev = np.degrees(np.arcsin(np.clip(np.hypot(nm[0] - mu[0], nm[1] - mu[1]), 0, 1)))
        return np.where(m, dev, 0.0)

    fig = Image.new("RGB", (len(cols) * W + 10, 780), (250, 250, 250))
    d = ImageDraw.Draw(fig)
    d.text((10, 4), f"Wuji index fingertip, {F_GOAL:.1f} N press, finger tilt {TILT:.0f} deg. Rows 1-2: pressure (N/taxel); "
                    "row 3: surface-normal tilt. Image rows: DIP end (top) -> tip; columns: across the finger.", fill=(0, 0, 0))
    p8, p16 = hand.arrays[1].patch, big.patch
    for i, name in enumerate(cols):
        r, x = results[name], 10 + i * W
        f = r["feat"]
        d.text((x, 22), name, fill=(0, 0, 0))
        fig.paste(tactile_image(r["img8"], S8, cop=np.array(f["cop"]), patch=p8), (x, 38))
        d.text((x, 200), f"8x8  peak {r['img8'].max():.2f} N/taxel", fill=(60, 60, 60))
        fig.paste(tactile_image(r["img16"], S16), (x, 216))
        d.text((x, 378), f"16x16  peak {r['img16'].max():.3f} N/taxel", fill=(60, 60, 60))
        nd = normal_dev(r)
        fig.paste(tactile_image(nd, S16, vmax=30.0), (x, 396))
        d.text((x, 558), f"surface tilt map, 0-30 deg (max {nd.max():.0f})", fill=(60, 60, 60))
        lines = [f"normal {f['normal']:.2f} N", f"CoP u,v {f['cop'][0]:.1f},{f['cop'][1]:.1f} mm",
                 f"area {f['area_taxel_mm2']:.0f} mm2 (taxels)", f"phys area {f['area_physics_mm2']:.1f} mm2",
                 f"spread {f.get('std_mm', [0, 0])[0]:.2f} x {f.get('std_mm', [0, 0])[1]:.2f} mm",
                 f"elongation {f['elongation']:.1f}, angle {f['angle_deg']:.0f}",
                 f"surface-normal spread {f['normal_spread_deg']:.1f} deg",
                 f"curv. radius {f['curvature_radius_mm']:.0f} mm, fit R2 {f['curv_fit_r2']:.2f}",
                 f"other hand parts on obj {r['other_force']:.2f} N"]
        if r["drag"] is not None:
            lines.append(f"drag: shear {r['drag'][:, 1].max():.2f} N, slip flag {int(r['drag'][:, 3].sum())}/{N_DRAG}")
            lines.append(f"   truly slipping {int((r['drag'][:, 4] > 0.01).sum())}/{N_DRAG}")
        for j, s in enumerate(lines):
            d.text((x, 578 + 16 * j), s, fill=(0, 0, 0))
    fig.save(OUT / "tactile_demo.png")
    flat = results.get("flat", next(iter(results.values())))
    tactile_panel(flat["all5"], flat["all5_feat"], scale=12,
                  patches=[a.patch for a in hand.arrays]).save(OUT / "tactile_panel_example.png")
    np.savez(OUT / "tactile_demo.npz", **{f"{k}_img8": r["img8"] for k, r in results.items()},
             **{f"{k}_img16": r["img16"] for k, r in results.items()})
    summary = {k: dict(feat=r["feat"], pad_force=r["pad_force"], other_force=r["other_force"],
                       drag_max_shear=float(r["drag"][:, 1].max()), drag_slip_steps=int(r["drag"][:, 3].sum()))
               for k, r in results.items()}
    summary["timing_ms"] = dict(physics_no_query=t_base * 1e3, physics_with_query=t_phys * 1e3, read_5pads_with_velocity=t_read * 1e3,
                                 read_5pads_default=t_fast * 1e3)
    summary["raw_flat"] = dict(n=flat.get("n_raw"), pad_as_a=flat.get("pad_as_a"), pad_as_b=flat.get("pad_as_b"),
                               sample=flat.get("raw_sample"))
    (OUT / "tactile_demo.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"saved {OUT / 'tactile_demo.png'}", flush=True)


if __name__ == "__main__":
    main()
