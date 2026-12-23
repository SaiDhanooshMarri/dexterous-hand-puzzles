import os, sys
os.environ.setdefault("SUPERDEX_ASSETS_PATH", os.path.abspath(os.path.join(__file__, "../../../../superdex/project_superdex/assets")))
import numpy as np, superdex.physics as sdp, superdex.robotics as sdr
from superdex.physics.paths import resolve_asset
sdp.initialize(num_worker_threads=0)
p = sdr.load_bot_prefab_from_file(str(resolve_asset("bots/arm_hand_combos/openarm_v20_wuji2_beta1/openarm_v20_wuji2_beta1.superdex_bot")))
sc = sdp.create_scene("k"); ctx = sdr.create_context()
p.world_from_root = sdp.TransformRT(rotation=[0,0,0,1], translation=[0,0,0])
b = sdr.create_bot(sc, p, ctx); a = b.get_articulated_actor()
acts = {sc.get_actor(h).get_name().split("/")[-1]: sc.get_actor(h) for h in a.get_nested_link_actors()}
RH = 34  # right hand dof offset
def fk(q):
    a.set_articulated_pose_from_joints(list(map(float,q)))
    w = acts["right_link_01_wrist"].get_root_transform()
    inv = w.inverse()
    out = {}
    for n in ["right_link_08_thumb_tip","right_link_07_thumb_pad","right_link_15_index_finger_tip","right_link_14_index_finger_pad",
              "right_link_22_middle_finger_tip","right_link_29_ring_finger_tip","right_link_36_pinky_tip","right_link_09_index_finger_proximal","right_link_30_pinky_proximal"]:
        out[n.split("_",3)[3]] = np.round(np.asarray((inv*acts[n].get_root_transform()).translation),3)
    return out, w
q = np.zeros(54); q[1]=-0.52; q[3]=1.4; q[28]=0.52; q[30]=1.4
for label, hand in [("zero", np.zeros(20))] + [(f"flex{v}", None) for v in (0.6,1.2)]:
    qq = q.copy()
    if hand is None:
        v=float(label[4:]); hand=np.zeros(20)
        for f in range(1,5):  # index..pinky: mcp_flex, abd, pip, dip
            hand[4*f+0]=v; hand[4*f+2]=v*1.2; hand[4*f+3]=v*0.8
    qq[RH:RH+20]=hand
    out,w = fk(qq)
    print(label); [print("  ",k,v) for k,v in out.items()]
print("wrist world", np.round(np.asarray(w.translation),3), "rot", np.round(np.asarray(w.rotation.tolist()),3))
# thumb sweep
for c in [(-1.0,0,0,0),(1.2,0,0,0),(0,-1.4,0,0),(0,0.6,0,0),(1.0,-1.0,0.5,0.5),(1.0,0.5,0.5,0.5)]:
    qq=q.copy(); qq[RH:RH+4]=c; out,_=fk(qq); print("thumb",c, out["08_thumb_tip"] if "08_thumb_tip" in out else out)
sdp.shutdown()
