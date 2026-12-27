"""Records demonstrations of the skill controller: (obs, action) pairs for imitation and full states for PPO resets."""
import sys
from multiprocessing import Pool
import numpy as np


def ep(seed):
    import skills as K
    from task import Task
    t = Task(); o = t.reset(seed); sk = K.Skills(t); rng = np.random.default_rng(seed)
    O, A, X, done = [], [], [], False
    amp = (0.0, 0.04, 0.08, 0.04)[seed % 4]               # most demos carry execution noise (labels stay clean)
    while not done:
        a = sk.act()
        O.append(o); A.append(a)
        X.append((t.d.qpos.copy(), t.d.qvel.copy(), t.q_t.copy(), t.c.copy(), t.goal.copy(), t.lifted))
        o, done, i = t.step(a + amp * rng.normal(size=12) * (np.arange(12) < 7))
    return i["success"], O, A, X


if __name__ == "__main__":
    n = int(sys.argv[1])
    with Pool(5) as p:
        R = [r for r in p.map(ep, range(10000, 10000 + n), chunksize=4)]
    ok = [r for r in R if r[0]]
    X = [x for r in ok for x in r[3][::3]]
    np.savez_compressed("demos.npz", obs=np.concatenate([r[1] for r in ok]), act=np.concatenate([r[2] for r in ok]), ep=np.concatenate([[i] * len(r[1]) for i, r in enumerate(ok)]),
                        **{"s_" + k: np.array([x[i] for x in X], np.float32 if k != "lifted" else bool) for i, k in enumerate(("qpos", "qvel", "q_t", "c", "goal", "lifted"))})
    print(f"RESULT {len(ok)}/{n} successful demos, {sum(len(r[1]) for r in ok)} steps, {len(X)} start states")
