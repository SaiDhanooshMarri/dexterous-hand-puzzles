# Concepts used: guarded fingertip closing, nib-force PI control, eraser force + flatness control (see whiteboard_env.py).
"""Short probes for whiteboard_env.py milestones (one env, a few seconds of simulated time)."""
import sys
import time

import numpy as np

import whiteboard_env as we


def free_mb():
    import psutil
    return psutil.virtual_memory().available / 2 ** 20


def grip_report(env, name):
    c = env.contact["marker" if name == "mk" else "eraser"]
    sl, rt = env.in_hand_slip(name) if (env.mk_ref if name == "mk" else env.er_ref) is not None else (float("nan"),) * 2
    return (f"tip {c['tip']:.2f} N ({','.join(sorted(c['fingers']))}) knuckle {c['knuckle']:.2f} palm {c['palm']:.2f} "
            f"slip {sl:.1f} mm {rt:.1f} deg " + str({k: round(v, 2) for k, v in c.get("kn_links", {}).items()}))


def m2(word="R", record=None):
    env = we.WhiteboardTask()
    rec = we.Recorder(env, every=8) if record else None
    t0 = time.time()
    env.run(env.prog_pick_marker())
    print(f"pickup done t={env.t:.1f}s first touch {env.mk_first}; {grip_report(env, 'mk')}; tip z {env.marker_tf()[0][2] - we.TABLE_Z:.3f}", flush=True)
    strokes = we.word_layout(word, v0=-0.12)
    g = env.prog_write(strokes)
    k = 0
    for _ in g:
        env.tick()
        k += 1
        if k % 20 == 0:
            print(f"t {env.t:5.2f} F {env.pen_F:5.2f} depth {env.depth * 1000:5.2f} mm corr {np.round(env.corr * 1000, 1)} | {grip_report(env, 'mk')}", flush=True)
    wm = we.writing_metrics(env.ink, strokes)
    F = np.array(env.st["pen_F"])
    print("writing", {k: round(v, 2) for k, v in wm.items()}, f"F mean {F.mean():.2f} std {F.std():.2f}",
          "breaks", env.st["breaks"], "strokes", env.st["strokes"], "mk slip max", round(env.st["mk_slip"], 1),
          "rot", round(env.st["mk_rot"], 1), "bad ticks", env.st["mk_bad"], "/", env.st["mk_ticks"], f"wall {time.time() - t0:.0f}s")
    if rec:
        rec.save(we.HERE / "render_cache" / record, info=dict(word=word))


if __name__ == "__main__":
    print(f"free RAM {free_mb():.0f} MB")
    if free_mb() < 1500:
        sys.exit("not enough free RAM")
    which = sys.argv[1]
    if which == "m2":
        m2(sys.argv[2] if len(sys.argv) > 2 else "R", record=sys.argv[3] if len(sys.argv) > 3 else None)


def m4(record=None):
    env = we.WhiteboardTask()
    rec = we.Recorder(env, every=8) if record else None
    t0 = time.time()
    env.run(env.prog_pick_eraser())
    print(f"pickup done t={env.t:.1f}s first {env.er_first}; {grip_report(env, 'er')}", flush=True)
    g = env.prog_erase()
    k = 0
    for _ in g:
        env.tick()
        k += 1
        if k % 20 == 0:
            print(f"t {env.t:5.2f} F {env.er_F:5.2f} depth {env.er_depth * 1000 if hasattr(env, 'er_depth') else 0:5.2f} mm "
                  f"erased {env.metrics.get('erased', 0):5.1f} % | {grip_report(env, 'er')}", flush=True)
    env.run(env.prog_park_eraser())
    F = np.array(env.st["er_F"])
    print(f"erased {env.metrics['erased']:.1f} % in {env.st['erase_t']:.1f} s; F {F.mean():.2f} +- {F.std():.2f}; "
          f"slip {env.st['er_slip']:.1f} mm {env.st['er_rot']:.1f} deg; bad {env.st['er_bad']}/{env.st['er_ticks']}; "
          f"eraser on table at {np.round((env.eraser_tf()[0] - [*we.ER_XY, we.TABLE_Z]) * 100, 1)} cm; wall {time.time() - t0:.0f}s")
    if rec:
        rec.save(we.HERE / "render_cache" / record)


if __name__ == "__main__" and sys.argv[1] == "m4":
    m4(sys.argv[2] if len(sys.argv) > 2 else None)


def m5(record=None, word=we.WORD_NEW):
    import os
    env = we.WhiteboardTask(seed=int(os.environ.get("WB_SEED", 0)))      # seed: jitter of the pre-written ink
    rec = we.Recorder(env, every=8) if record else None
    t0 = time.time()
    # same as env.episode(), but with progress lines every 2 s of simulated time and a 120 s sim-time cap
    import os
    noleft = os.environ.get("WB_NOLEFT") == "1"           # diagnostic: right-hand programme only
    env.erase_done = env.left_done = noleft
    env.caption = ""
    rdelay = float(os.environ.get("WB_RDELAY", 1.5))       # diagnostic: right-hand start delay (idle time) [s]
    progs = [env.prog_right(word, delay=rdelay)] if noleft else [env.prog_left(), env.prog_right(word, delay=rdelay)]
    if os.environ.get("WB_NORIGHT") == "1":                 # diagnostic: left-hand programme only
        progs = [env.prog_left()]
    k = 0
    while progs:
        for g in list(progs):
            try:
                next(g)
            except StopIteration:
                progs.remove(g)
        if progs:
            env.tick()
            k += 1
            if k % int(2.0 / we.CDT) == 0:
                m = env.metrics
                print(f"t {env.t:6.1f}s wall {time.time() - t0:5.0f}s | erased {m.get('erased', 0):5.1f} % written "
                      f"{m.get('written', 0):5.1f} % | pen F {env.pen_F:4.2f} er F {env.er_F:4.2f} | mk slip "
                      f"{env.st['mk_slip']:6.1f} er slip {env.st['er_slip']:5.1f} | {env.caption[:50]} | "
                      f"RAM free {free_mb():.0f} MB", flush=True)
            if env.t > 120.0:
                print("TIMEOUT at 120 s sim time", flush=True)
                break
    info = env.summary(word)
    print("EPISODE", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()}, f"wall {time.time() - t0:.0f}s", flush=True)
    if rec:
        rec.save(we.HERE / "render_cache" / record, info=info)


if __name__ == "__main__" and sys.argv[1] == "m5":
    m5(sys.argv[2] if len(sys.argv) > 2 else None)
