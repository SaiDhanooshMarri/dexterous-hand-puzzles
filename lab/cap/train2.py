# Concepts used: PPO (Schulman et al. 2017) with GAE; residual policy on a fixed controller (Silver et al. 2018); a fading pull towards
# "no correction" so that the start is the fixed grip.
"""Round 2 (card D-cap2). Everything goes to runs2/; round 1 files in runs/ are never touched.
python train2.py ppo NAME MSTEPS        residual PPO from zero, goes on from runs2/NAME/last.pt
python train2.py eval OUT METHOD SEED0 N   one line per episode, appends and skips finished seeds (METHOD: res:NET.npz, a number, teacher)"""
import json
import multiprocessing as mp
import os
import sys
import time

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np  # noqa: E402

import turn as H  # noqa: E402
import resid  # noqa: E402

R, NP = H.HERE / "runs2", int(os.environ.get("WORKERS", os.cpu_count()))
R.mkdir(exist_ok=True)
T_ROLL = int(os.environ.get("T_ROLL", 512))


def torch_net(out=1):
    import torch.nn as nn
    n = nn.Sequential(nn.Linear(H.N_OBS, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, out))
    n[4].weight.data *= .05; n[4].bias.data *= 0
    return n


def export(net, path):
    w = [net[i].weight.detach().numpy().copy() for i in (0, 2, 4)]
    tmp = str(path) + ".tmp.npz"
    np.savez(tmp, **{f"w{i}": w[i] for i in range(3)}, **{f"b{i}": net[2 * i].bias.detach().numpy() for i in range(3)}); os.replace(tmp, path)


def episodes(q, out, method):
    e, m = H.Turn(), resid.make(method)
    for seed in iter(q.get, None):
        out.put((seed, H.drive(e, m, seed)))
    out.put(None)


def pool(method, seeds):
    q, out = mp.Queue(), mp.Queue()
    n = min(NP, len(seeds))
    for s in seeds: q.put(s)
    for _ in range(n): q.put(None)
    P = [mp.Process(target=episodes, args=(q, out, method), daemon=True) for _ in range(n)]
    for p in P: p.start()
    left = n
    while left:
        try: x = out.get(timeout=1500)
        except Exception: raise RuntimeError("a worker died")
        if x is None: left -= 1
        else: yield x


def env_worker(pipe, i, seed0):
    e, k, tot = resid.Res(), 0, 0.0
    o = e.reset(seed0 + i)
    pipe.send(o)
    while True:
        a = pipe.recv()
        if a is None: return
        o, r, d, info = e.step(a); tot += r; end = None
        if d:
            end = (tot, info["lost"], info["success"]); k += 1; tot = 0.0; o = e.reset(seed0 + i + NP * k)
        pipe.send((o, r, d, d and info.get("trunc", False), end))      # every end is real (time is observed): no bootstrapping


def ppo(name, msteps, T=T_ROLL):
    import torch
    torch.set_num_threads(max(1, NP // 2)); D = R / name; D.mkdir(exist_ok=True); torch.manual_seed(0)
    pi, vf = torch_net(), torch_net()
    ls = torch.nn.Parameter(torch.tensor(-1.6)); opt = torch.optim.Adam([*pi.parameters(), *vf.parameters(), ls], 2e-4, eps=1e-5); steps, it = 0, 0
    if (D / "last.pt").exists():
        q = torch.load(D / "last.pt", weights_only=False); pi.load_state_dict(q["pi"]); vf.load_state_dict(q["vf"]); ls.data = q["ls"]; opt.load_state_dict(q["opt"]); steps, it = q["steps"], q["it"]
    total = msteps * 1e6
    if steps >= total:
        if not (D / "net_last.npz").exists(): export(pi, D / "net_last.npz")
        return
    W = []
    for i in range(NP):
        a, b = mp.Pipe(); p = mp.Process(target=env_worker, args=(b, i, 6_000_000 + 100_000 * it), daemon=True); p.start(); W.append(a)
    o, t0, s0, E, saved = np.array([w.recv() for w in W], np.float32), time.time(), steps, [], time.time()
    rng, checked = np.random.default_rng(it), False
    while steps < total:
        if not checked and time.time() - t0 > 1200 and steps > s0:          # speed check after about 20 min (card D-cap2, review point 5)
            sps = (steps - s0) / (time.time() - t0); ev = (10 * 32 + 5 * 100) * 1500          # choice and final episodes, about 1500 steps each
            hours = ((total - steps) / sps + ev / (1.2 * sps)) / 3600 + (time.time() - t0) / 3600; checked = True
            open(R / "speed.txt", "w").write(f"{sps:.1f} steps/s, projected {hours:.1f} h\n"); print("speed", sps, "projected h", round(hours, 1), flush=True)
            if hours > 8 and not (R / "speed_ok.txt").exists():
                open(R / "SLOW.txt", "w").write(f"projected {hours:.1f} h > 8 h at {sps:.1f} steps/s: stopped by the speed check\n")
                for w in W: w.send(None)
                return
        for g in opt.param_groups: g["lr"] = 2e-4 * (1 - .8 * steps / total)
        O, A, L, RW, DN, V = [np.zeros((T, NP) + s, np.float32) for s in ((H.N_OBS,), (), (), (), (), ())]; sd = float(ls.exp())
        with torch.no_grad():
            for t in range(T):
                x = torch.from_numpy(o); mu, V[t] = pi(x)[:, 0].numpy(), vf(x)[:, 0].numpy(); eps = rng.standard_normal(NP)
                O[t], A[t], L[t] = o, mu + sd * eps, -.5 * eps ** 2 - np.log(sd)
                for w, a in zip(W, A[t]): w.send(float(a) * H.STEP_MAX)
                S = [w.recv() for w in W]; o = np.array([s[0] for s in S], np.float32); RW[t], DN[t] = [s[1] for s in S], [s[2] for s in S]
                RW[t] += .99 * V[t] * np.array([s[3] for s in S])
                E += [s[4] for s in S if s[4]]
            nxt = vf(torch.from_numpy(o))[:, 0].numpy()
        if not np.isfinite(RW).all() or not np.isfinite(O).all(): raise RuntimeError("NaN in rollout")
        adv, g = np.zeros_like(RW), 0
        for t in range(T - 1, -1, -1):
            g = RW[t] + .99 * (nxt if t == T - 1 else V[t + 1]) * (1 - DN[t]) - V[t] + .99 * .95 * (1 - DN[t]) * g; adv[t] = g
        f = lambda a: torch.from_numpy(a.reshape(T * NP, *a.shape[2:]))
        ob, ac, lp, ad, re = f(O), f(A), f(L), f(adv), f(adv + V); ad = (ad - ad.mean()) / (ad.std() + 1e-6); kb = .3 * max(0, 1 - steps / (.5 * total))
        for _ in range(6):
            for ix in torch.randperm(len(ob)).split(1024):
                loss = (vf(ob[ix])[:, 0] - re[ix]).pow(2).mean()
                if it >= 6:                                         # first the critic
                    mu = pi(ob[ix])[:, 0]; r = (-.5 * ((ac[ix] - mu) / ls.exp()) ** 2 - ls - lp[ix]).exp()
                    loss = loss - torch.min(r * ad[ix], r.clamp(.85, 1.15) * ad[ix]).mean() + kb * mu.pow(2).mean()      # pull towards no correction, fading
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([*pi.parameters(), *vf.parameters(), ls], .7); opt.step(); ls.data.clamp_(-2.5, -1.0)
        it += 1; steps += T * NP
        if it % 5 == 0 and E:
            q = E[-150:]; print(json.dumps(dict(it=it, M=round(steps / 1e6, 3), sps=int((steps - s0) / (time.time() - t0)), reward=round(float(np.mean([x[0] for x in q])), 3),
                                               success=round(float(np.mean([x[2] for x in q])), 3), lost=round(float(np.mean([x[1] for x in q])), 3), std=round(float(ls.exp()), 3), n=len(E))), flush=True)
            if it >= 40 and it % 20 == 0 and not (D / f"net_{it:04d}.npz").exists(): export(pi, D / f"net_{it:04d}.npz")
        if time.time() - saved > 300 or steps >= total:
            torch.save(dict(pi=pi.state_dict(), vf=vf.state_dict(), ls=ls.data, opt=opt.state_dict(), steps=steps, it=it), D / "last.tmp"); os.replace(D / "last.tmp", D / "last.pt"); saved = time.time()
    export(pi, D / "net_last.npz")
    for w in W: w.send(None)


def read_lines(f):
    """finished episodes of a jsonl file; a cut-off last line (machine killed while writing) is removed from the file"""
    if not f.exists(): return []
    b = open(f, "rb").read()
    if b and not b.endswith(b"\n"):
        b = b[:b.rfind(b"\n") + 1]; open(f, "wb").write(b)
    L = []
    for l in b.decode().splitlines():
        try: L.append(json.loads(l))
        except ValueError: pass
    return L


def evaluate(out, method, seed0, n):
    f = R / out; f.parent.mkdir(parents=True, exist_ok=True)
    have = {x[0] for x in read_lines(f)}
    todo = [s for s in range(seed0, seed0 + n) if s not in have]
    with open(f, "a") as g:
        for s, r in pool(method, todo) if todo else ():
            g.write(json.dumps([s, *[round(float(x), 4) for x in r]]) + "\n"); g.flush()


if __name__ == "__main__":
    mp.set_start_method("spawn"); c, a = sys.argv[1], sys.argv[2:]
    dict(ppo=lambda: ppo(a[0], float(a[1])), eval=lambda: evaluate(a[0], a[1], int(a[2]), int(a[3])))[c]()
    print("END", *sys.argv[1:], flush=True)
