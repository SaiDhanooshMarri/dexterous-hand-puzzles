import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from cap_task import Cap
from lab import Station
st = Station(Cap(), ("fingertip_force",)); st.reset(int(sys.argv[1])); tr = st.task.demo(st)
for k in range(int(sys.argv[2])):
    o, r, done, info = st.step(next(tr))
    if k % int(sys.argv[3]) == 0 and k >= int(sys.argv[4]):
        f = st.pad_force().round(1); w = st.kin.fk(st.q(), "right_wrist")[1]
        b = st.pose(st.task.body)[0]; print(f"{st.t:5.2f} bottle {1000*(b[0]-st.task.at[0]):5.1f} {1000*(b[1]-st.task.at[1]):5.1f} {1000*(b[2]-.82):5.1f} turn {st.task.turn():7.1f} wrist yaw {np.degrees(np.arctan2(w[1,0], w[0,0])):7.1f} L {f[:5]} R {f[5:]}")
