# Concepts used: static load tests of a sprung key, contact-based fingertip calibration.
"""Probes for laptop_typing_env.py milestones.

  python laptop_probe.py keyspring          key travel under known weights (spring + joint check)
  python laptop_probe.py pose               fingertip positions (hand frame) in the typing postures
  python laptop_probe.py calib              fingertip contact points in the pad link frames -> render_cache/laptop_tip_offsets.json
  python laptop_probe.py type "text" [gt|det] [zones|index] [record_name]
"""
import json
import sys
import time

import numpy as np

import laptop_typing_env as lt


def free_mb():
    import psutil
    return psutil.virtual_memory().available / 2 ** 20


def keyspring():
    env = lt.LaptopScene(seed=0, pose=(lt.LAP_XY0, 0.0))
    for H in env.hands.values():
        p = np.array([0.0, 0.0, lt.TABLE_Z + 0.5]) + (H is env.L) * np.array([0, 0.3, 0])
        env.command(H, p, lt.R_ROT0 if H is env.R else lt.L_ROT0, np.zeros(20))
    env.physics(100)
    tr = env.key_travel()
    print(f"rest travel: max |{np.abs(tr).max() * 1000:.3f}| mm", flush=True)
    sdp = env.sdp
    from materials import box_tri_mesh
    ki = lt.KEY_BY_NAME["f"]
    top = env.key_centre(ki)
    v, f = box_tri_mesh([0.005, 0.005, 0.005])
    for grams in (20, 40, 60, 80, 100, 150, 300):
        dens = grams / 1000 / 1e-6
        w = env.scene.create_rigid_actor(name=f"w{grams}", shape=sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten()),
                                         density=dens, world_from_local=sdp.TransformRT(rotation=[0, 0, 0, 1], translation=(top + [0, 0, 0.0055]).tolist()))
        trs = []
        for k in range(200):
            env.physics(1)
            if k >= 150:
                trs.append(env.key_travel()[ki])
        tr = env.key_travel()
        others = np.delete(np.abs(tr), ki).max()
        p = np.asarray(env.keys[ki].get_center_of_mass_transform().translation) - env.key_rest[ki]
        print(f"{grams:4d} g ({grams * 9.81e-3:.2f} N): travel {np.mean(trs) * 1000:6.3f} mm (+-{np.std(trs) * 1000:.3f}), "
              f"lateral {np.linalg.norm(p[:2]) * 1000:.3f} mm, other keys max {others * 1000:.3f} mm", flush=True)
        env.scene.destroy_actor(w.get_handle()) if hasattr(env.scene, "destroy_actor") else w.set_center_of_mass_transform(
            sdp.TransformRT(rotation=[0, 0, 0, 1], translation=[2.0 + grams * 0.01, 2.0, 0.5]))
        env.physics(100)


def pose():
    env = lt.TypingTask(seed=0, pose=(lt.LAP_XY0, 0.0))
    for s in "RL":
        H = env.hands[s]
        p = np.array([0.15, -0.25 if s == "R" else 0.25, lt.TABLE_Z + 0.35])
        for name, fing, sv in (("lift", None, 0.0), ("ready idx", "index", 0.0), ("press idx", "index", 1.0),
                               ("ready mid", "middle", 0.0), ("press pinky", "pinky", 1.0), ("thumb press", "thumb", 1.0)):
            env.command(H, p, H.rot0, env.posture(s, fing, sv))
            env.physics(120)
            Rw = H._hand_R()
            g = H.grasp_point()
            out = []
            for f in lt.FINGERS:
                a = H.pad_actor[f]
                t = np.asarray(a.get_root_transform().translation, float)
                out.append(f"{f[:2]} " + " ".join(f"{x * 1000:5.0f}" for x in (t - g)))
            print(s, f"{name:12s}", " | ".join(out), flush=True)


def calib():
    """Lower each fingertip (ready -> pressed posture halfway) onto the palm rest of the deck and record where the
    contact is in the pad link's frame."""
    env = lt.TypingTask(seed=0, pose=(lt.LAP_XY0, 0.0))
    sdp = env.sdp
    out = {}
    for s in "RL":
        H = env.hands[s]
        out[s] = {}
        for f in lt.FINGERS:
            a = H.pad_actor[f]
            a.register_query(sdp.QueryType.CONTACT_POINTS)
        for f in lt.FINGERS:
            a = H.pad_actor[f]
            sv = 1.0 if f == "thumb" else 0.5
            q = env.posture(s, f, sv)
            # a spot on the palm rest in front of the keys
            spot = env.KO + env.RK @ np.array([(-0.06 if s == "L" else 0.06), -0.085, 0.0])
            spot[2] = lt.TABLE_Z + lt.DECK[2]
            Rw = H.rot0
            env.command(H, spot + [0, 0, 0.15], Rw, q)
            env.physics(150)
            r = Rw.T @ (np.asarray(a.get_root_transform().translation) - H.grasp_point())
            # move so the pad link is 2 cm above the spot, then descend 1 mm per control step until it touches
            gp = spot + [0, 0, 0.02] - Rw @ r
            env.command(H, gp, Rw, q)
            env.physics(150)
            pts_local = []
            for k in range(60):
                gp = gp - [0, 0, 0.001]
                env.command(H, gp, Rw, q)
                env.physics(4)
                try:
                    pts = a.get_contact_points_world()
                except sdp.Error:
                    pts = []
                tf = a.get_root_transform()
                Rp, tp = lt.quat_to_R(np.asarray(tf.rotation, float)), np.asarray(tf.translation, float)
                fs = [(0.5 * (np.asarray(p.pos_a) + np.asarray(p.pos_b)), np.linalg.norm(p.force)) for p in pts]
                F = sum(x[1] for x in fs)
                if F > 0.2:
                    c = sum(x[0] * x[1] for x in fs) / F
                    pts_local.append(Rp.T @ (c - tp))
                    if len(pts_local) >= 3:
                        break
            if pts_local:
                out[s][f] = np.mean(pts_local, 0).tolist()
                print(s, f, "tip offset (pad frame, mm):", np.round(np.array(out[s][f]) * 1000, 1), f"after {k + 1} steps", flush=True)
            else:
                out[s][f] = [0.0, 0.0, 0.0]
                print(s, f, "NO CONTACT", flush=True)
            env.command(H, gp + [0, 0, 0.05], Rw, env.posture(s, None, 0))
            env.physics(100)
    lt.TIP_FILE.parent.mkdir(parents=True, exist_ok=True)
    lt.TIP_FILE.write_text(json.dumps(out, indent=1))
    print("saved", lt.TIP_FILE)


def type_test(text, src="gt", fingers="zones", record=None, seed=0):
    raw = text
    instr = lt.parse_instruction(text)
    if instr is not None:                        # an instruction ('type: "..."'): the scripted parser gives the text
        print("INSTRUCTION", repr(text), "->", instr, flush=True)
        text = instr["text"]
    env = lt.TypingTask(seed=seed, fingers=fingers)
    rec = None
    det = None
    if src == "det":
        import laptop_perception as lp
        det = lp.detect_keys(env, save=lp.HERE / "render_cache" / f"laptop_det_seed{seed}")
        env.key_xy = det["xy"]
        print("DETECTION", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in det["report"].items()}, flush=True)
    if record:
        rec = lt.Recorder(env, every=4)
    t0 = time.time()
    env.target = text
    env.next_char = 0
    plan = env.plan_list = env.plan(text)
    progs = [env.prog_hand("L", plan), env.prog_hand("R", plan)]
    k = 0
    while progs and env.t < 400:
        for g in list(progs):
            try:
                next(g)
            except StopIteration:
                progs.remove(g)
        if progs:
            env.tick()
            k += 1
            if k % int(1.0 / lt.CDT) == 0:
                m = env.metrics
                print(f"t {env.t:5.1f}s wall {time.time() - t0:4.0f}s | \"{env.kb.text}\" | {env.caption} | wrong {m['wrong']} "
                      f"missed {m['missed']} tip-only {m.get('tip_only', 100):.0f} % | RAM {free_mb():.0f} MB", flush=True)
    info = env.summary()
    info["src"], info["fingers"], info["seed"] = src, fingers, seed
    if instr is not None:
        info["instruction"], info["parsed"] = raw, instr
    if det is not None:
        info["det"] = det["report"]
    print("RESULT", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items() if k != "det"}), flush=True)
    for t, e in env.st["log"]:
        if not isinstance(e, str) or e.startswith("no click"):
            pass
    print("events", [e for _, e in env.st["log"]][:200], flush=True)
    if rec:
        rec.save(lt.HERE / "render_cache" / record, info=info)
        if det is not None:                      # the detection card of the video reads these
            import shutil
            for f in ("detection.png", "detection.json"):
                src_f = lt.HERE / "render_cache" / f"laptop_det_seed{seed}" / f
                if src_f.exists():
                    shutil.copy(src_f, lt.HERE / "render_cache" / record / f)
    return info


if __name__ == "__main__":
    print(f"free RAM {free_mb():.0f} MB", flush=True)
    if free_mb() < 1500:
        sys.exit("not enough free RAM")
    cmd = sys.argv[1]
    if cmd == "keyspring":
        keyspring()
    elif cmd == "pose":
        pose()
    elif cmd == "calib":
        calib()
    elif cmd == "type":
        a = sys.argv[2:] + [None] * 5
        type_test(a[0] or "hi team", a[1] or "gt", a[2] or "zones", a[3], int(a[4] or 0))


def sweep():
    """Right hand: pad positions (grasp-point frame, world axes, mm) for candidate postures. Env LT_SWEEP:
    'name=f:q0,q1,q2,q3;...' (finger f set to q, the others lifted)."""
    import os
    env = lt.TypingTask(seed=0, pose=(lt.LAP_XY0, 0.0))
    H = env.R
    p = np.array([0.15, -0.25, lt.TABLE_Z + 0.35])
    for item in os.environ["LT_SWEEP"].split(";"):
        name, spec = item.split("=")
        f, qs = spec.split(":")
        q = env.posture("R", None, 0.0)
        q[lt.FSL[f]] = [float(x) for x in qs.split(",")]
        env.command(H, p, H.rot0, q)
        env.physics(120)
        g = H.grasp_point()
        t = np.asarray(H.pad_actor[f].get_root_transform().translation, float) - g
        ti = np.asarray(H.pad_actor["index"].get_root_transform().translation, float) - g
        print(f"{name:10s} {f:6s} pad {np.round(t * 1000).astype(int)}  (index {np.round(ti * 1000).astype(int)})", flush=True)


if __name__ == "__main__" and sys.argv[1] == "sweep":
    sweep()


def rmodel():
    """In the air: fingertip offset from the grasp point (hand frame) over the stroke s = 0, 0.25, ..., 1 for every
    finger of both hands -> 'r_model' in the tip-offset file (feedforward for the keystroke)."""
    env = lt.TypingTask(seed=0, pose=(lt.LAP_XY0, 0.0))
    d = json.loads(lt.TIP_FILE.read_text())
    d["r_model"] = {}
    for s in "RL":
        H = env.hands[s]
        p = np.array([0.15, -0.25 if s == "R" else 0.25, lt.TABLE_Z + 0.35])
        d["r_model"][s] = {}
        for f in lt.FINGERS:
            rows = []
            for sv in np.linspace(0, 1, 5):
                env.command(H, p, H.rot0, env.posture(s, f, sv))
                env.physics(60)
                rows.append((H._hand_R().T @ (env.tip_pos(s, f) - H.grasp_point())).tolist())
            d["r_model"][s][f] = rows
            r = np.array(rows) * 1000
            print(s, f, "s=0", np.round(r[0], 1), "s=1", np.round(r[-1], 1), flush=True)
    lt.TIP_FILE.write_text(json.dumps(d, indent=1))
    print("saved", lt.TIP_FILE)


if __name__ == "__main__" and sys.argv[1] == "rmodel":
    rmodel()


def detect(seeds):
    import laptop_perception as lp
    reps = []
    for seed in seeds:
        env = lt.TypingTask(seed=seed)
        det = lp.detect_keys(env, save=lt.HERE / "render_cache" / f"laptop_det_seed{seed}")
        r = det["report"]
        reps.append(r)
        print(f"seed {seed}: yaw {r['yaw_true_deg']:.1f} (fit {r['yaw_fit_deg']:.1f}) blobs {r['n_blobs']} found {r['found']}/{r['n_keys']} "
              f"ocr {r['ocr_acc'] * 100:.0f} % labels {r['label_acc'] * 100:.0f} % relabelled {r['relabelled']} "
              f"err mean {r['err_mean_mm']:.2f} max {r['err_max_mm']:.2f} mm (found keys {r['err_found_mean_mm']:.2f})", flush=True)
        del env
    if len(reps) > 1:
        print("MEAN", {k: round(float(np.mean([r[k] for r in reps])), 3) for k in ("ocr_acc", "label_acc", "err_mean_mm", "err_max_mm", "found")})


if __name__ == "__main__" and sys.argv[1] == "detect":
    detect([int(x) for x in sys.argv[2:]] or [0])
