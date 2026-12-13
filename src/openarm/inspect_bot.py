import os
os.environ.setdefault("SUPERDEX_ASSETS_PATH", r"D:\superdex\project_superdex\assets")
import numpy as np, superdex.physics as sdp, superdex.robotics as sdr
from superdex.physics.paths import resolve_asset
sdp.initialize(num_worker_threads=0)
p = sdr.load_bot_prefab_from_file(str(resolve_asset("bots/arm_hand_combos/openarm_v20_wuji2_beta1/openarm_v20_wuji2_beta1.superdex_bot")))
for i in range(len(p.joints)):
    j = p.joints[i]
    if False:
        print(i, j.name, "lim", list(j.min_limit) if j.min_limit is not None else None, list(j.max_limit) if j.max_limit is not None else None, "axis", list(j.axis))
tot=0
for i in range(len(p.links)):
    l=p.links[i]; tot+=(l.mass or 0)
    if i<6 or "right" in l.name and ("link" in l.name or "mount" in l.name or "palm" in l.name or "wrist" in l.name or "hand" in l.name):
        print("L", i, l.name, "mass", l.mass, "contact", l.contact if hasattr(l,'contact') else '')
print("total mass", tot)
sc = sdp.create_scene("x"); ctx = sdr.create_context()
p.world_from_root = sdp.TransformRT(rotation=[0,0,0,1], translation=[0,0,0])
b = sdr.create_bot(sc, p, ctx); a = b.get_articulated_actor()
print("dofs", a.get_num_dofs())
buf = sdp.DynamicArrayReal(a.get_num_dofs()); a.get_articulated_pose(buf); print("pose0", np.round(np.asarray(buf),2))
for h in a.get_nested_link_actors():
    x = sc.get_actor(h); n = x.get_name(); tf = x.get_root_transform()
    if "left_" in n and "joint" not in n and "finger" in n: continue
    print(n, np.round(np.asarray(tf.translation),3), np.round(np.asarray(tf.rotation.tolist()),3))
sdp.shutdown()
