"""Run a task with its scripted reference controller: python demo.py cube|bottle [first seed] [episodes]
Saves the last episode to cache/ep_<task>.npz (used by stills.py) and prints one line per episode."""
import sys
import time

import numpy as np

from kin import HERE
from lab import Station


def run(st, seed, record=False):
    st.reset(seed)
    if record:
        st.record()
    c, done = st.task.demo(st), False
    while not done:
        obs, reward, done, info = st.step(next(c))
    return info


if __name__ == "__main__":
    name, s0, n = sys.argv[1], int((sys.argv + [0, 0])[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1
    st, wins = Station(name), 0
    for s in range(s0, s0 + n):
        t = time.time()
        i = run(st, s, True)
        p = st.pose(st.task.objects[name])[0]
        wins += i["success"]
        print(f"seed {s} success {i['success']} after {i['t']:.2f} s, {1000 * np.linalg.norm(p[:2] - st.task.goal):.1f} mm from the goal, {st.k / (time.time() - t):.0f} steps/s", flush=True)
    st.save_episode(HERE / "cache" / f"ep_{name}.npz")
    print(f"RESULT {name}: {wins}/{n}")
