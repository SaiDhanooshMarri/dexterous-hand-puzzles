"""Feasibility: a compliant 'virtual hand' pushes a GPU card's connector edge into a tight PCIe-style slot."""
import numpy as np, superdex.physics as sdp
from materials import box_tri_mesh

def mesh_union(boxes):
    V, F, n = [], [], 0
    for half, c in boxes:
        v, f = box_tri_mesh(half); V.append(v + np.asarray(c, np.float32)); F.append(f + n); n += len(v)
    return np.vstack(V), np.vstack(F)

def shape(v, f): return sdp.create_tri_mesh_shape(coordinates=v.flatten(), connectivity=f.flatten())
GAP, TAB_T, DEPTH = 0.004, 0.003, 0.010
sdp.initialize(num_worker_threads=0)
for offset, label in ((0.0, "aligned"), (0.0012, "1.2 mm off"), (0.0035, "3.5 mm off (misses slot)")):
    sc = sdp.create_scene("slot"); sc.set_gravity([0, 0, -9.81])
    I = [0, 0, 0, 1]
    for name, half, c in (("board", [0.15, 0.10, 0.005], [0, 0, -0.005]),
                          ("slot_a", [0.05, 0.003, DEPTH / 2], [0, -(GAP / 2 + 0.003), DEPTH / 2]),
                          ("slot_b", [0.05, 0.003, DEPTH / 2], [0, +(GAP / 2 + 0.003), DEPTH / 2])):
        sc.create_rigid_actor(name=name, shape=shape(*box_tri_mesh(half)), is_static=True,
                              world_from_local=sdp.TransformRT(rotation=I, translation=c))
    v, f = mesh_union([([0.05, 0.001, 0.03], [0, 0, 0.042]), ([0.04, TAB_T / 2, 0.006], [0, 0, 0.006])])
    z0 = DEPTH + 0.006
    card = sc.create_rigid_actor(name="gpu", shape=shape(v, f), density=1500.0,
                                 world_from_local=sdp.TransformRT(rotation=I, translation=[0, offset, z0]))
    com = np.asarray(card.get_rigid_center_of_mass_local(), float)     # targets are centre-of-mass poses
    grips = []
    for lp in ([-0.04, 0, 0.07], [0.04, 0, 0.07]):          # two "finger" pivots on the top edge
        grips.append(sc.create_rigid_pivot_to_rigid_target_constraint(actor=card.get_handle(), local_position=lp, stiffness=300.0, damping=5.0,
                     target_transform=sdp.TransformRT(rotation=I, translation=(np.array([0, offset, z0]) + com).tolist())))
    N = 800
    for k in range(N):
        z = z0 - (z0 + 0.003) * min(1.0, k / (0.8 * N))      # push 3 mm past fully seated (compliance absorbs it)
        for g in grips:
            g.set_target_position([0, offset, z]) if False else None
        tgt = sdp.TransformRT(rotation=I, translation=[0, offset, z])
        for g in grips:
            g.set_target_position((np.array([0, offset, z]) + com).tolist())
        sc.step(1 / 400)
    p = np.asarray(card.get_root_transform().translation)
    force = np.linalg.norm(np.asarray(grips[0].get_force(), float)) + np.linalg.norm(np.asarray(grips[1].get_force(), float)) if False else None
    print(f"{label:26s}: card bottom at z = {p[2]*1000:5.1f} mm  (0 = fully seated, {DEPTH*1000:.0f} = blocked on top of slot)  y = {p[1]*1000:5.2f} mm")
sdp.shutdown()
