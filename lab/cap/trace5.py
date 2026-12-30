import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from cap_task import Cap
from lab import Station
st = Station(Cap(), ("fingertip_force",)); st.reset(0); tr = st.task.demo(st)
for k in range(270):
    st.step(next(tr))
    if k in (225, 245, 265):
        for n, a in st.link.items():
            if not n.startswith("right_"): continue
            for on, o in (("cap", st.task.cap), ("body", st.task.body)):
                try: f = float(np.linalg.norm(a.get_contact_force_from_actor_world(o)))
                except Exception as e: f = -1
                if f > .1: print(round(st.t, 2), n, on, round(f, 2))
