import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from cap_task import Cap
from grasp import TOUCH_PT
from lab import Station
st = Station(Cap(), ("fingertip_force",)); st.reset(0); tr = st.task.demo(st)
for k in range(260):
    a = next(tr); o = st.step(a)
    if k % 10 == 0 and k > 150:
        c = st.pose(st.task.cap)[0]
        pads = {f: st.kin.fk(st.q(), f"right_{f}", TOUCH_PT["thumb" if f == "thumb" else "finger"])[0] for f in ("thumb", "index", "middle")}
        cmd = {f: st.kin.fk(a, f"right_{f}", TOUCH_PT["thumb" if f == "thumb" else "finger"])[0] for f in ("thumb",)}
        mid = (pads["thumb"] + (pads["index"] + pads["middle"]) / 2) / 2
        print(f"{st.t:4.2f} mid-cap mm {np.round(1000*(mid-c),1)} thumb-cap r {1000*np.linalg.norm((pads['thumb']-c)[:2]):.1f} cmd thumb err {np.round(1000*(cmd['thumb']-pads['thumb']),1)} F {st.pad_force()[5:8].round(1)}")
