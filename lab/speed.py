"""How should several stations run: one process per station, or all robots in one SuperDex scene?
    python speed.py            # measures 1, 2, 4, 5 stations both ways, writes results/speed.json, skips what is done

Load: every station repeats the first 3 s of the cube demo as recorded joint targets (reach, pinch), touch force and
joint sensors on, no pictures. In the shared scene the robots stand 2 m apart, servos and physics as in lab.py."""
import json
import multiprocessing as mp
import sys
import time

import numpy as np

from kin import CFG, HERE

OUT = HERE / "results" / "speed.json"
STEPS = 150                                                                # control steps = 3 s = 600 physics steps


def targets():
    f = HERE / "cache" / "speed_targets.npy"
    if not f.exists():
        from lab import Station
        st = Station("cube"); st.reset(0)
        c, T = st.task.demo(st), []
        for _ in range(STEPS):
            T.append(next(c)); st.step(T[-1])
        np.save(f, T)
    return np.load(f)


def one(barrier, q, T):
    import psutil
    from lab import Station
    st = Station("cube"); st.reset(0)
    barrier.wait()
    t = time.perf_counter()
    for a in T:
        st.step(a)
    q.put((time.perf_counter() - t, psutil.Process().memory_info().rss / 2 ** 20))


def processes(n, T):
    ctx = mp.get_context("spawn")
    b, q = ctx.Barrier(n), ctx.Queue()
    P = [ctx.Process(target=one, args=(b, q, T)) for _ in range(n)]
    [p.start() for p in P]; r = [q.get() for _ in P]; [p.join() for p in P]
    w = max(x[0] for x in r)
    return dict(steps_per_s=n * STEPS * 4 / w, memory_mb=sum(x[1] for x in r))


def shared(n, T, q, threads):
    """n robots, benches and cubes in one scene."""
    import psutil
    import superdex.physics as sdp
    sdp.initialize(num_worker_threads=threads)
    import lab
    main = lab.Station("cube"); main.reset(0)
    extra = []
    real = sdp.create_scene
    for i in range(1, n):                                                   # further stations are built into the first one's scene
        off = [0.0, 2.0 * i, 0.0]
        sdp.create_scene = lambda *_: main.scene
        base, TRT = CFG["base_z"], sdp.TransformRT
        def moved(rotation, translation, off=off):
            return TRT(rotation=rotation, translation=[float(a) + b for a, b in zip(translation, off)])
        sdp.TransformRT = moved
        s = lab.Station("cube"); s.reset(0)
        sdp.TransformRT = TRT
        extra.append(s)
    sdp.create_scene = real
    S = [main] + extra
    for s in S:
        s.scene_step = None
    t = time.perf_counter()
    for a in T:
        lim = CFG["control"]["max_joint_step"]
        new = [np.clip(s.cmd + np.clip(a - s.cmd, -lim, lim), s.kin.lo, s.kin.hi) for s in S]
        for i in range(lab.SUB):
            for s, x in zip(S, new):
                s._servo(s.cmd + (x - s.cmd) * (i + 1) / lab.SUB)
            main.scene.step(lab.DT)
            for s in S:
                s.k += 1; s.senses.sample(s.k, s)
        for s, x in zip(S, new):
            s.cmd = x; s.obs()
    dt = time.perf_counter() - t
    z = [float(s.pad_force().max()) for s in S]
    q.put(dict(steps_per_s=n * STEPS * 4 / dt, memory_mb=psutil.Process().memory_info().rss / 2 ** 20, pinch_force=z))


def main():
    OUT.parent.mkdir(exist_ok=True)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    T = targets()
    for n in (1, 2, 4, 5):
        for kind in ("processes", "one scene", "one scene, 4 threads"):
            if f"{kind} {n}" in res:
                continue
            if kind == "processes":
                r = processes(n, T)
            else:
                ctx = mp.get_context("spawn"); q = ctx.Queue()
                p = ctx.Process(target=shared, args=(n, T, q, 4 if "threads" in kind else 0)); p.start(); r = q.get(timeout=300); p.join()
            res[f"{kind} {n}"] = r
            OUT.write_text(json.dumps(res, indent=1))
            print(kind, n, {k: np.round(v, 1).tolist() for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
