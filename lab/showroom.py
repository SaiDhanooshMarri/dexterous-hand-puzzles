"""Sensor showroom, part 1: one physical episode, seen by five stations with five kinds of sensing.
    python showroom.py        # records cache/show.npz and checks that all five stations lived through the same episode

First the motion (press, slide, lift, hold, slight slip) is run once in a single station and its joint commands are kept.
Then five stations replay the same commands from the same seed, each with only its own sensors on. Their joint angles and
block poses must agree bit for bit, otherwise the script stops."""
import json

import numpy as np

import lab
from kin import HERE, R_quat
from sensors import PHYSICAL

SEED = 7
KINDS = (("fingertip_force",), ("tactile_grid",), ("gel_camera",), (), ("joint_position", "joint_torque"))      # station 4: cameras, drawn later


def snapshot(st):
    x, R = st.pose(st.task.objects["block"])
    return np.r_[st.q(), x, R_quat(R)]


lab.Station.snapshot = snapshot                                             # so that the worker processes can be asked for it
lab.SETUP = "showroom"


def main():
    st = lab.Station("block", PHYSICAL, SEED)
    st.reset(SEED)
    cmd, state, phase, C, idx = [], [], [], [], []
    for a in st.task.demo(st):
        st.step(a)
        cmd.append(a); state.append(snapshot(st)); phase.append(st.phase)
        for p in range(4):                                                  # thumb, index, middle, ring
            c = st.senses.contacts[p]
            C.append(c); idx.append((len(cmd) - 1, p, len(c)))
    st.close()
    L = lab.make_lab(5, "block", [list(k) for k in KINDS], SEED)
    L.reset([SEED] * 5)
    obs, S = [[] for _ in KINDS], [[] for _ in KINDS]
    for a in cmd:
        o, *_ = L.step([a] * 5)
        for i, s in enumerate(L.call("snapshot")):
            obs[i].append(o[i]); S[i].append(s)
    L.close()
    same = [bool(np.array_equal(np.array(s), np.array(state))) for s in S]
    print("identical physics in all five stations:", same)
    assert all(same)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "showroom.json").write_text(json.dumps(dict(seed=SEED, steps=len(cmd), identical=same)))
    out = {f"s_{n}": np.array([o[n] for o in obs[i]], np.float32) for i, k in enumerate(KINDS) for n in k}
    s = np.array(state)
    np.savez_compressed(HERE / "cache" / "show.npz", q=s[:, :54], obj=s[:, 54:], phase=np.array(phase), contacts=np.concatenate(C), index=np.array(idx), **out)
    print(len(cmd), "control steps", {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
