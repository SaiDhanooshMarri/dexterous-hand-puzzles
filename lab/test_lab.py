"""Checks of the lab itself: python test_lab.py   (about 2 minutes, writes results/tests.json)

1 the same seed gives the same episode, bit for bit, in a single station and in a row of five
2 a saved state continues exactly like the original, in the same station and in a fresh one
3 resetting after another episode leaves no trace of it"""
import json
import time

import numpy as np

from kin import HERE
from lab import Station, make_lab

SENS = ("fingertip_force", "tactile_grid", "joint_position", "joint_torque")
SEEDS = (11, 12, 13, 14, 15)
N = 140                                                                    # control steps, up to the pinch and the lift


def same(a, b):
    return all(np.array_equal(a[k], b[k]) for k in a)


def snap(obs):
    return {k: np.array(v) for k, v in obs.items()}


def main():
    res = {}
    st = Station("cube", SENS)
    plan, single = [], []
    for s in SEEDS:
        st.reset(s)
        c = st.task.demo(st)
        T = []
        for _ in range(N):
            T.append(next(c)); o = st.step(T[-1])[0]
        plan.append(T); single.append(snap(o) | dict(q=st.q()))
    # 3: seed 11 again, after four other episodes
    st.reset(SEEDS[0])
    for a in plan[0]:
        o = st.step(a)[0]
    res["reset leaves no trace"] = same(single[0], snap(o) | dict(q=st.q()))
    # 2: save at step 100, go on, go back, go on again; and in a fresh station
    st.reset(SEEDS[1])
    for a in plan[1][:100]:
        st.step(a)
    blob = st.save_state()
    st2 = Station("cube", SENS)
    for name, x in (("state restore, same station", st), ("state restore, fresh station", st2)):
        x.load_state(blob)
        for a in plan[1][100:]:
            o = x.step(a)[0]
        d = float(np.abs(x.q() - single[1]["q"]).max())
        res[name] = same(single[1], snap(o) | dict(q=x.q())) or f"max joint difference {d:.2e} rad"
    res["state size kB"] = round(len(blob) / 1024, 1)
    st.close(); st2.close()
    # 1: five stations at once
    t = time.time()
    lab = make_lab(5, "cube", SENS)
    lab.reset(SEEDS)
    for k in range(N):
        obs, *_ = lab.step([p[k] for p in plan])
    q = lab.call("q")
    lab.close()
    res["five stations = single station"] = [same(single[i], snap(obs[i]) | dict(q=q[i])) for i in range(5)]
    res["five stations, s"] = round(time.time() - t, 1)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "tests.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, ":", v)


if __name__ == "__main__":
    main()
