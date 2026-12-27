"""Imitation learning: behaviour cloning on the skill controller's demonstrations, then DAgger (the student drives, the
controller labels what it would have done), so the student learns to recover from its own mistakes. Restartable.

  python imitate.py --out runs/imitation --iters 8 --eps 160 --workers 7
Concepts used: behaviour cloning; dataset aggregation (DAgger).
"""
import argparse, json, os, pickle, time
from multiprocessing import get_context

import numpy as np


def forward(P, o):
    """Plain numpy MLP, so rollouts and videos need no JAX."""
    x = np.clip((o - P["m"]) / P["s"], -8, 8)
    for W, b in P["net"][:-1]:
        x = x @ W + b; x = np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)
    W, b = P["net"][-1]
    return np.tanh(x @ W + b)


def episode(job):
    """beta: share of steps the controller drives; label: record the controller's action for every visited state."""
    seed, P, beta, label = job
    import skills as K
    from task import Task
    t = Task(); o = t.reset(seed); rng = np.random.default_rng(seed + 7)
    sk = K.Skills(t) if label else None
    O, A, done, mine, hold = [], [], False, True, 0
    while not done:
        if hold == 0:
            mine, hold = rng.random() >= beta, 10                  # switch the driver in 0.4 s blocks
        hold -= 1
        e = sk.act() if label else None
        a = forward(P, o) if mine else e
        if label:
            O.append(o); A.append(np.clip(e, -1, 1))
        o, done, i = t.step(a)
    return bool(i["success"]), np.array(O, np.float32), np.array(A, np.float32), float(i["goal_err"]), float(i["max_h"]), float(i["t"])


def train(O, A, P0, steps, seed):
    import jax, jax.numpy as jp, optax
    m, s = O.mean(0), np.maximum(O.std(0), 0.02)
    X, Y = jp.asarray(np.clip((O - m) / s, -8, 8)), jp.asarray(A)
    dims = [O.shape[1], 512, 512, 256, A.shape[1]]
    if P0 is None:
        r = np.random.default_rng(seed)
        net = [(r.normal(size=(a, b)) / np.sqrt(a), np.zeros(b)) for a, b in zip(dims[:-1], dims[1:])]
    else:                                                          # keep the function when the normaliser moves
        net = [(np.array(W), np.array(b)) for W, b in P0["net"]]
        W, b = net[0]; net[0] = (W * (s / P0["s"])[:, None], b + ((m - P0["m"]) / P0["s"]) @ W)
    net = jax.tree.map(lambda x: jp.asarray(x, jp.float32), net)
    tx = optax.adamw(optax.cosine_decay_schedule(1e-3 if P0 is None else 6e-4, steps), weight_decay=1e-5); op = tx.init(net)

    def f(net, x):
        for W, b in net[:-1]:
            x = jax.nn.elu(x @ W + b)
        return jp.tanh(x @ net[-1][0] + net[-1][1])

    @jax.jit
    def run(net, op, key):
        def st(c, k):
            net, op = c; i = jax.random.randint(k, (1024,), 0, X.shape[0])
            l, g = jax.value_and_grad(lambda n: jp.abs(f(n, X[i] + 0.02 * jax.random.normal(k, X[i].shape)) - Y[i]).mean())(net)
            u, op = tx.update(g, op, net); return (optax.apply_updates(net, u), op), l
        return jax.lax.scan(st, (net, op), jax.random.split(key, 500))
    for j in range(steps // 500):
        (net, op), l = run(net, op, jax.random.PRNGKey(seed * 1000 + j))
    return dict(net=[(np.asarray(W), np.asarray(b)) for W, b in net], m=m, s=s), float(l.mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="runs/imitation"); ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--eps", type=int, default=160); ap.add_argument("--workers", type=int, default=5); ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--eval", type=int, default=48); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    ck = f"{a.out}/ckpt.pkl"
    if os.path.exists(ck):
        c = pickle.load(open(ck, "rb")); print("resumed at iteration", c["it"])
    else:
        z = np.load("demos.npz"); c = dict(O=z["obs"].astype(np.float32), A=np.clip(z["act"], -1, 1).astype(np.float32), P=None, it=0, best=-1.0)
    with get_context("spawn").Pool(a.workers) as pool:
        while c["it"] <= a.iters:
            t0 = time.time(); it = c["it"]
            if it:
                R = pool.map(episode, [(20000 + 1000 * it + k, c["P"], max(0.0, 0.5 - 0.15 * it), True) for k in range(a.eps)], chunksize=2)
                c["O"] = np.concatenate([c["O"]] + [r[1] for r in R]); c["A"] = np.concatenate([c["A"]] + [r[2] for r in R])
            c["P"], l = train(c["O"], c["A"], c["P"], a.steps, it)
            E = pool.map(episode, [(60000 + k, c["P"], 0.0, False) for k in range(a.eval)], chunksize=2)      # validation starts, not the final test
            v = np.mean([e[0] for e in E])
            rec = dict(it=it, n=len(c["O"]), loss=round(l, 4), val=round(float(v), 3), lifted=round(float(np.mean([e[4] > 0.04 for e in E])), 3), s=round(time.time() - t0))
            print(json.dumps(rec), flush=True); open(f"{a.out}/log.jsonl", "a").write(json.dumps(rec) + "\n")
            if v >= c["best"]:
                c["best"] = float(v); pickle.dump(c["P"], open(f"{a.out}/best.pkl", "wb"))
            c["it"] = it + 1
            pickle.dump(c, open(ck + ".tmp", "wb")); os.replace(ck + ".tmp", ck)
    print("training complete best", c["best"])
