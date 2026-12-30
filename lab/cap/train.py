# Concepts used: DAgger (Ross et al. 2011); PPO (Schulman et al. 2017) with GAE; a fading pull towards the imitation network (Schmitt et al. 2018).
"""python train.py dagger          teacher data, then rounds in which the student drives and the teacher corrects -> runs/data_*.npz, runs/bc.pt
python train.py senses          the same data, but networks that feel only one kind of sensor -> runs/only_*.npz
python train.py ppo NAME MSTEPS  reinforcement learning from runs/bc.pt, goes on from runs/NAME/last.pt
python train.py eval OUT METHOD SEED0 N     all episodes with all processes, one line per episode, goes on after an interruption"""
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np  # noqa: E402

import turn as H  # noqa: E402

R, NP = H.HERE / "runs", int(os.environ.get("WORKERS", os.cpu_count()))
R.mkdir(exist_ok=True)


def episodes(q, out, method, label):
    """drives seeds from a queue; label: also keep observations and what the teacher would do"""
    e, m, t = H.Hold(), H.make(method), H.Teacher()
    for seed, beta in iter(q.get, None):
        if not label:
            out.put((seed, H.drive(e, m, seed))); continue
        o, done, X, Y, rng = e.reset(seed), False, [], [], np.random.default_rng([seed, 5])
        mix, push, left = rng.random() < beta, 0.0, 0
        while not done:
            y = float(np.clip(t(e), -H.STEP_MAX, H.STEP_MAX))
            X.append(o.astype(np.float32)); Y.append(y / H.STEP_MAX)
            if left == 0 and rng.random() < .03:               # pushes towards too loose or too firm, so that the way back is in the data
                push, left = rng.normal(0, .08), int(rng.integers(3, 12))
            a = (y if mix else m(e, o)) + (push if left else 0); left = max(0, left - 1)
            o, _, done, i = e.step(a)
        out.put((seed, (np.array(X), np.array(Y, np.float32), i["lost"])))
    out.put(None)


def pool(method, seeds, label=False, beta=0.0):
    q, out = mp.Queue(), mp.Queue()
    n = min(NP, len(seeds))
    for s in seeds: q.put((s, beta))
    for _ in range(n): q.put(None)
    P = [mp.Process(target=episodes, args=(q, out, method, label), daemon=True) for _ in range(n)]
    for p in P: p.start()
    left = n
    while left:
        try: x = out.get(timeout=1500)
        except Exception: raise RuntimeError("a worker died")
        if x is None: left -= 1
        else: yield x


def torch_net(out=1):
    import torch.nn as nn
    n = nn.Sequential(nn.Linear(H.N_OBS, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, out))
    n[4].weight.data *= .05; n[4].bias.data *= 0
    return n


def export(net, path, mask=None):
    w = [net[i].weight.detach().numpy().copy() for i in (0, 2, 4)]
    if mask is not None: w[0] *= mask
    tmp = str(path) + ".tmp.npz"
    np.savez(tmp, **{f"w{i}": w[i] for i in range(3)}, **{f"b{i}": net[2 * i].bias.detach().numpy() for i in range(3)}); os.replace(tmp, path)


def fit(files, mask=None, epochs=40):
    import torch
    torch.set_num_threads(NP); torch.manual_seed(0)
    D = [np.load(f) for f in files]
    X, Y = np.concatenate([d["X"] for d in D]), np.concatenate([d["Y"] for d in D])
    X = torch.from_numpy(X.astype(np.float32) * (1 if mask is None else mask.astype(np.float32))); Y = torch.from_numpy(Y)
    net, n = torch_net(), max(1, len(X) // 1024)
    net[4].weight.data *= 20
    opt = torch.optim.Adam(net.parameters(), 1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=n * epochs + 1)
    for _ in range(epochs):
        for ix in torch.randperm(len(X))[:n * 1024].split(1024):
            d = net(X[ix])[:, 0] - Y[ix]
            loss = (torch.where(d < 0, 1.6, 1.0) * torch.nn.functional.huber_loss(d, torch.zeros_like(d), reduction="none", delta=.5)).mean()      # too loose is worse than too firm
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    print("samples", len(X), "loss %.4f" % float(loss), flush=True)
    return net


def dagger(rounds=4, n=96):
    import torch
    for r in range(rounds):
        f = R / f"data_{r}.npz"
        if not f.exists():
            L = [x for _, x in pool("teacher" if r == 0 else str(R / f"bc{r - 1}.npz"), range(1_000_000 + 10_000 * r, 1_000_000 + 10_000 * r + n), True, 1.0 if r == 0 else .15)]
            np.savez(str(f) + ".tmp.npz", X=np.concatenate([a for a, _, _ in L]).astype(np.float16), Y=np.concatenate([b for _, b, _ in L])); os.replace(str(f) + ".tmp.npz", f)
            print("round", r, "lost %.3f" % np.mean([c for *_, c in L]), flush=True)
        if not (R / f"bc{r}.npz").exists():
            net = fit([R / f"data_{q}.npz" for q in range(r + 1)]); torch.save(net.state_dict(), R / "bc.pt"); export(net, R / f"bc{r}.npz")


def senses():
    for name, g in (("force", ["force"]), ("joints", ["torque", "motion"]), ("nothing", [])):
        if not (R / f"only_{name}.npz").exists():
            on = np.zeros(H.N1, bool)
            for k in g + ["own"]: on[list(H.GROUPS[k])] = True
            m = np.tile(on, len(H.LAGS)); export(fit(sorted(R.glob("data_?.npz")), m), R / f"only_{name}.npz", m)


def env_worker(pipe, i, seed0):
    e, k, tot = H.Hold(), 0, 0.0
    o = e.reset(seed0 + i)
    pipe.send(o)
    while True:
        a = pipe.recv()
        if a is None: return
        o, r, d, info = e.step(a); tot += r; end = None
        if d:
            end = (tot, info["lost"]); k += 1; tot = 0.0; o = e.reset(seed0 + i + NP * k)
        pipe.send((o, r, d, d and info.get("trunc", not info["lost"]), end))      # bootstrap only at a true time limit


def ppo(name, msteps, T=512):
    import torch
    torch.set_num_threads(max(1, NP // 2)); D = R / name; D.mkdir(exist_ok=True)
    pi, vf, ref = torch_net(), torch_net(), torch_net()
    ref.load_state_dict(torch.load(R / "bc.pt", weights_only=True)); pi.load_state_dict(ref.state_dict())
    ls = torch.nn.Parameter(torch.tensor(-1.2)); opt = torch.optim.Adam([*pi.parameters(), *vf.parameters(), ls], 2e-4, eps=1e-5); steps, it, best = 0, 0, -1e9
    if (D / "last.pt").exists():
        q = torch.load(D / "last.pt", weights_only=False); pi.load_state_dict(q["pi"]); vf.load_state_dict(q["vf"]); ls.data = q["ls"]; opt.load_state_dict(q["opt"]); steps, it, best = q["steps"], q["it"], q["best"]
    W = []
    for i in range(NP):
        a, b = mp.Pipe(); p = mp.Process(target=env_worker, args=(b, i, 5_000_000 + 100_000 * it), daemon=True); p.start(); W.append(a)
    o, t0, s0, E, saved = np.array([w.recv() for w in W], np.float32), time.time(), steps, [], time.time()
    total, rng = msteps * 1e6, np.random.default_rng(it)
    while steps < total:
        for g in opt.param_groups: g["lr"] = 2e-4 * (1 - .8 * steps / total)
        O, A, L, RW, DN, V = [np.zeros((T, NP) + s, np.float32) for s in ((H.N_OBS,), (), (), (), (), ())]; sd = float(ls.exp())
        with torch.no_grad():
            for t in range(T):
                x = torch.from_numpy(o); mu, V[t] = pi(x)[:, 0].numpy(), vf(x)[:, 0].numpy(); eps = rng.standard_normal(NP)
                O[t], A[t], L[t] = o, mu + sd * eps, -.5 * eps ** 2 - np.log(sd)
                for w, a in zip(W, A[t]): w.send(float(a) * H.STEP_MAX)
                S = [w.recv() for w in W]; o = np.array([s[0] for s in S], np.float32); RW[t], DN[t] = [s[1] for s in S], [s[2] for s in S]
                RW[t] += .99 * V[t] * np.array([s[3] for s in S])          # time ran out: not a real end
                E += [s[4] for s in S if s[4]]
            nxt = vf(torch.from_numpy(o))[:, 0].numpy()
        adv, g = np.zeros_like(RW), 0
        for t in range(T - 1, -1, -1):
            g = RW[t] + .99 * (nxt if t == T - 1 else V[t + 1]) * (1 - DN[t]) - V[t] + .99 * .95 * (1 - DN[t]) * g; adv[t] = g
        f = lambda a: torch.from_numpy(a.reshape(T * NP, *a.shape[2:]))
        ob, ac, lp, ad, re = f(O), f(A), f(L), f(adv), f(adv + V); ad = (ad - ad.mean()) / (ad.std() + 1e-6); kb = .3 * max(0, 1 - steps / (.5 * total))
        with torch.no_grad(): m0 = ref(ob)[:, 0]
        for _ in range(6):
            for ix in torch.randperm(len(ob)).split(1024):
                loss = (vf(ob[ix])[:, 0] - re[ix]).pow(2).mean()
                if it >= 6:                                         # first the critic
                    mu = pi(ob[ix])[:, 0]; r = (-.5 * ((ac[ix] - mu) / ls.exp()) ** 2 - ls - lp[ix]).exp()
                    loss = loss - torch.min(r * ad[ix], r.clamp(.85, 1.15) * ad[ix]).mean() + kb * (mu - m0[ix]).pow(2).mean()
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([*pi.parameters(), *vf.parameters(), ls], .7); opt.step(); ls.data.clamp_(-2.5, -.7)
        it += 1; steps += T * NP
        if it % 5 == 0:
            q = E[-150:]; sc = float(np.mean([x[0] for x in q])); print(json.dumps(dict(it=it, M=round(steps / 1e6, 3), sps=int((steps - s0) / (time.time() - t0)), reward=round(sc, 3), lost=round(float(np.mean([x[1] for x in q])), 3), std=round(float(ls.exp()), 3))), flush=True)
            if it >= 40 and it % 20 == 0: export(pi, D / f"net_{it:04d}.npz")
        if time.time() - saved > 300 or steps >= total:
            torch.save(dict(pi=pi.state_dict(), vf=vf.state_dict(), ls=ls.data, opt=opt.state_dict(), steps=steps, it=it, best=best), D / "last.tmp"); os.replace(D / "last.tmp", D / "last.pt"); saved = time.time()
    export(pi, D / "net_last.npz")
    for w in W: w.send(None)


def evaluate(out, method, seed0, n):
    f = R / out; f.parent.mkdir(parents=True, exist_ok=True)
    have = {json.loads(l)[0] for l in open(f)} if f.exists() else set()
    todo = [s for s in range(seed0, seed0 + n) if s not in have]
    with open(f, "a") as g:
        for s, r in pool(method, todo) if todo else ():
            g.write(json.dumps([s, *[round(float(x), 4) for x in r]]) + "\n"); g.flush()


if __name__ == "__main__":
    mp.set_start_method("spawn"); c, a = sys.argv[1], sys.argv[2:]
    dict(dagger=dagger, senses=senses, ppo=lambda: ppo(a[0], float(a[1])), eval=lambda: evaluate(a[0], a[1], int(a[2]), int(a[3])))[c]()
    print("END", *sys.argv[1:], flush=True)
