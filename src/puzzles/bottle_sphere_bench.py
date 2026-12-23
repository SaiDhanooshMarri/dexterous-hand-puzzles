"""Benchmark: can SuperDex itself simulate the water as rigid spheres at a usable speed?
N small spheres poured into a static open glass (a hollow lathe mesh); wall time per 5 ms physics step."""
import os, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))
import superdex.physics as sdp
from whiteboard_env import lathe_mesh

def run(n, r=0.0055, steps=200):
    sc = sdp.create_scene(f"bench{n}")
    sc.set_gravity([0, 0, -9.81])
    T = sdp.TransformRT
    # glass: outer r 3.6 cm, inner 3.3 cm, 10 cm tall, 4 mm base (z, r in cm)
    gv, gf = lathe_mesh([(0, 0), (0, 3.6), (10, 3.6), (10, 3.3), (0.4, 3.3), (0.4, 0)], n=24)
    sc.create_rigid_actor(name="glass", shape=sdp.create_tri_mesh_shape(coordinates=gv.flatten(), connectivity=gf.flatten()),
                          is_static=True, world_from_local=T(rotation=[0, 0, 0, 1], translation=[0, 0, 0]))
    c = sdp.ContactParams(); c.coulomb_friction_coefficient = 0.02
    rng = np.random.default_rng(0)
    prof = [(100 * r * np.cos(a), max(0.0, 100 * r * np.sin(a))) for a in np.linspace(np.pi, 0, 6)]
    prof[0], prof[-1] = (prof[0][0], 0.0), (prof[-1][0], 0.0)
    sv, sf = lathe_mesh(prof, n=8)                  # a 42-triangle "sphere" (dynamic actors need a surface mesh)
    balls = []
    for i in range(n):
        p = [rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.02 + 0.012 * (i // 12) + rng.uniform(0, 0.004)]
        balls.append(sc.create_rigid_actor(name=f"w{i}", shape=sdp.create_tri_mesh_shape(coordinates=sv.flatten(), connectivity=sf.flatten()), density=1000.0,
                                           contact=c, world_from_local=T(rotation=[0, 0, 0, 1], translation=p)))
    t0 = time.perf_counter()
    for k in range(steps):
        sc.step(0.005)
    dt = (time.perf_counter() - t0) / steps
    z = np.array([b.get_center_of_mass_transform().translation[2] for b in balls])
    rr = np.array([np.hypot(*list(b.get_center_of_mass_transform().translation)[:2]) for b in balls])
    print(f"N={n}: {dt*1000:.1f} ms per 5 ms step ({0.005/dt:.2f}x real time); inside glass {np.mean((rr<0.033)&(z>0)&(z<0.12))*100:.0f} %, z max {z.max():.3f}", flush=True)

sdp.initialize(num_worker_threads=0)
for n in [int(x) for x in sys.argv[1:]]:
    run(n)
