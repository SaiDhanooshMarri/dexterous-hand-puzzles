import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from cap_task import Cap
from grasp import TOUCH_PT
from lab import Station
st = Station(Cap(), ("fingertip_force",)); st.reset(0); tr = st.task.demo(st)
for k in range(240):
    a = next(tr); st.step(a)
    if k in (200, 215, 225, 235):
        c = st.pose(st.task.cap)[0]
        for f in ("thumb", "index", "middle"):
            for nm, q in (("real", st.q()), ("cmd ", a)):
                p = st.kin.fk(q, f"right_{f}", TOUCH_PT["thumb" if f == "thumb" else "finger"])[0] - c
                print(round(st.t, 2), nm, f, "radial mm %.1f  z mm %.1f" % (1000 * np.linalg.norm(p[:2]), 1000 * p[2]))
