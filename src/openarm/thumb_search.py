import os, itertools
os.environ.setdefault("SUPERDEX_ASSETS_PATH", r"D:\superdex\project_superdex\assets")
import numpy as np, superdex.physics as sdp, superdex.robotics as sdr
from superdex.physics.paths import resolve_asset
sdp.initialize(num_worker_threads=0)
p = sdr.load_bot_prefab_from_file(str(resolve_asset("bots/arm_hand_combos/openarm_v20_wuji2_beta1/openarm_v20_wuji2_beta1.superdex_bot")))
sc = sdp.create_scene("k"); ctx = sdr.create_context()
p.world_from_root = sdp.TransformRT(rotation=[0,0,0,1], translation=[0,0,0])
b = sdr.create_bot(sc, p, ctx); a = b.get_articulated_actor()
acts = {sc.get_actor(h).get_name().split("/")[-1]: sc.get_actor(h) for h in a.get_nested_link_actors()}
RH=34
base=np.zeros(54); base[1]=-0.52; base[3]=1.4; base[28]=0.52; base[30]=1.4
def tips(hand):
    q=base.copy(); q[RH:RH+20]=hand; a.set_articulated_pose_from_joints(list(map(float,q)))
    inv=acts["right_link_01_wrist"].get_root_transform().inverse()
    f=lambda n: np.asarray((inv*acts[n].get_root_transform()).translation)
    return f("right_link_07_thumb_pad"), f("right_link_14_index_finger_pad"), f("right_link_21_middle_finger_pad")
# fingers at a mid flex: where are pads?
for v in (0.2,0.4,0.6,0.8):
    h=np.zeros(20)
    for k in range(1,5): h[4*k]=v; h[4*k+2]=v; h[4*k+3]=v*0.7
    t,i,m=tips(h); print("fingers",v,"index pad",np.round(i,3),"middle pad",np.round(m,3))
best=[]
for cf,ca,mc,ip in itertools.product(np.linspace(-1.1,1.25,11),np.linspace(-1.45,0.65,11),np.linspace(-0.9,1.5,7),np.linspace(-0.9,1.5,5)):
    h=np.zeros(20); h[:4]=[cf,ca,mc,ip]; t,_,_=tips(h); best.append((cf,ca,mc,ip,*t))
best=np.array(best)
for tgt in ([0.0,0.10,-0.10],[0.0,0.08,-0.10],[0.0,0.065,-0.10]):
    d=np.linalg.norm(best[:,4:]-tgt,axis=1); k=np.argsort(d)[:3]
    print("target",tgt); [print("  q",np.round(best[j,:4],2),"pad",np.round(best[j,4:],3),"err",round(d[j],3)) for j in k]
sdp.shutdown()
