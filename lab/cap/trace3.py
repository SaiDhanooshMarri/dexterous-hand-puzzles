import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from cap_task import Cap
from lab import Station
st = Station(Cap(), ("fingertip_force",)); st.reset(0); tr = st.task.demo(st)
others = {"cap": st.task.cap, "body": st.task.body, "bench": st.bench} | {n: a for n, a in st.link.items() if n.startswith("left_") or "openarm" in n}
for k in range(int(sys.argv[1])):
    st.step(next(tr))
    if k in (40, 120, 205, 225):
        for (s, f), a in st.pads:
            if s != "right": continue
            hits = {n: round(float(np.linalg.norm(a.get_contact_force_from_actor_world(o))), 1) for n, o in others.items()}
            hits = {n: v for n, v in hits.items() if v > .2}
            if hits: print(round(st.t, 2), f, hits)
