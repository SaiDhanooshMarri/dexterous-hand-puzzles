"""PPO on the GPU station (mjx_env.py). --demo starts half of the episodes from states along the skill controller's
demonstrations (reference state initialisation); without it the policy learns from scratch.

  python ppo.py --out runs/ppo_demo --demo demos.npz --max_min 120      (restartable from <out>/ckpt.pkl)
--bc W pre-trains the actor on the demonstrations and adds an imitation term to the PPO loss, weight W fading to zero.
Concepts used: proximal policy optimisation with generalised advantage estimation; reference state initialisation;
demonstration-augmented policy gradients (imitation term with a decaying weight).
"""
import argparse, json, os, pickle, time, warnings
warnings.filterwarnings("ignore")
import flax.linen as nn
import jax, jax.numpy as jp, numpy as np, optax
from mjx_env import MjxTask

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="runs/ppo"); ap.add_argument("--demo", default="")
ap.add_argument("--envs", type=int, default=2048); ap.add_argument("--T", type=int, default=24)
ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--mb", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--max_min", type=float, default=120)
ap.add_argument("--bc", type=float, default=0.0); ap.add_argument("--gentle", type=int, default=0); ap.add_argument("--bc_floor", type=float, default=0.0)
ap.add_argument("--std", type=float, default=0.5)
ap.add_argument("--updates", type=int, default=100000); ap.add_argument("--seed", type=int, default=0)


class AC(nn.Module):
    n: int
    std0: float = 0.5
    @nn.compact
    def __call__(self, x):
        h = x
        for w in (256, 256, 128):
            h = nn.elu(nn.Dense(w)(h))
        v = x
        for w in (256, 256, 128):
            v = nn.elu(nn.Dense(w)(v))
        ls = self.param("log_std", lambda k, s: jp.full(s, jp.log(self.std0)), (self.n,))
        return nn.Dense(self.n, kernel_init=nn.initializers.orthogonal(0.01))(h), jp.clip(ls, -2.5, 0.0), nn.Dense(1)(v)[..., 0]


def norm(o, st):
    return jp.clip((o - st[0]) / jp.sqrt(st[1] + 1e-6), -8, 8)


def logp(mu, ls, a):
    return (-0.5 * ((a - mu) / jp.exp(ls)) ** 2 - ls - 0.919).sum(-1)


def main():
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    demo = None
    if a.demo:
        z = np.load(a.demo); demo = {k: z["s_" + k] for k in ("qpos", "qvel", "q_t", "c", "goal", "lifted")}
    env = MjxTask(demo_states=demo, gentle=bool(a.gentle)); net = AC(env.n_act, a.std); N, T = a.envs, a.T
    key = jax.random.PRNGKey(a.seed)
    par = net.init(key, jp.zeros((1, env.n_obs)))
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.inject_hyperparams(optax.adam)(learning_rate=a.lr))
    opt, st, u0, steps, mins, best = tx.init(par), (jp.zeros(env.n_obs), jp.ones(env.n_obs), jp.array(1e-3)), 0, 0, 0.0, -1.0
    ck = f"{a.out}/ckpt.pkl"
    if os.path.exists(ck):
        c = pickle.load(open(ck, "rb")); par, opt, st, u0, steps, mins, best = (c[k] for k in ("par", "opt", "st", "u", "steps", "mins", "best"))
        print("resumed at update", u0, flush=True)
    DO = DA = None
    if a.bc > 0:
        DO, DA = jp.asarray(z["obs"], jp.float32), jp.clip(jp.asarray(z["act"], jp.float32), -1, 1)
        if u0 == 0:
            st = (DO.mean(0), jp.maximum(DO.var(0), 4e-4), jp.array(2e5))
            t2 = optax.adam(1e-3); o2_ = t2.init(par)
            @jax.jit
            def pre(par, o2_, key):
                def f(c, k):
                    p, op = c; i = jax.random.randint(k, (1024,), 0, DO.shape[0])
                    l, g = jax.value_and_grad(lambda p: jp.abs(net.apply(p, norm(DO[i], st))[0] - DA[i]).mean())(p)
                    up, op = t2.update(g, op); return (optax.apply_updates(p, up), op), l
                return jax.lax.scan(f, (par, o2_), jax.random.split(key, 500))
            for j in range(12):
                (par, o2_), l = pre(par, o2_, jax.random.PRNGKey(j))
            print("actor pre-trained on demonstrations, loss", round(float(l.mean()), 4), flush=True)
    vreset, vstep = jax.vmap(env.reset), jax.vmap(env.step)
    pool = 512                                                    # fresh start states are drawn from a pool (reset is costly)
    s, o = jax.jit(vreset)(jax.random.split(key, N))
    s["k"] = jax.random.randint(key, (N,), 0, 200)

    def rollout(par, st, s, o, ps, po, key):
        def f(c, k):
            s, o = c
            k1, k2 = jax.random.split(k)
            mu, ls, v = net.apply(par, norm(o, st))
            act = mu + jp.exp(ls) * jax.random.normal(k1, mu.shape)
            s2, o2, r, term, tout, info = vstep(s, act)
            v2 = net.apply(par, norm(o2, st))[2]
            r2 = r + 0.99 * v2 * (tout & ~term)                   # bootstrap through time limits
            dn = term | tout
            i = jax.random.randint(k2, (N,), 0, pool)
            # per-world arrays only: the Warp backend keeps contacts in one shared buffer, rebuilt every step
            pickd = lambda x, y: (jp.where(dn.reshape((-1,) + (1,) * (y.ndim - 1)), x[i], y)
                                  if y.ndim and y.shape[0] == N and x.shape[0] == pool else y)
            s3 = jax.tree.map(pickd, ps, s2); o3 = pickd(po, o2)
            return (s3, o3), (o, act, logp(mu, ls, act), v, r2, dn, info["success"], info["fell"], r)
        (s, o), tr = jax.lax.scan(f, (s, o), jax.random.split(key, T))
        return s, o, tr, net.apply(par, norm(o, st))[2]

    def update(par, opt, st, tr, vl, key, w):
        O, A, L, V, R, D = tr[:6]
        def g(c, x):
            v, r, d, vn = *x, c[1]
            dl = r + 0.99 * vn * (1 - d) - v; ad = dl + 0.99 * 0.95 * (1 - d) * c[0]
            return (ad, v), ad
        ad = jax.lax.scan(g, (jp.zeros(N), vl), (V, R, D.astype(float)), reverse=True)[1]
        ret = ad + V
        F = [x.reshape((N * T,) + x.shape[2:]) for x in (norm(O, st), A, L, ad, ret, V)]
        def loss(p, b, k):
            o, ac, l0, ad, rt, v0 = b
            mu, ls, v = net.apply(p, o); l = logp(mu, ls, ac); ra = jp.exp(l - l0); ad = (ad - ad.mean()) / (ad.std() + 1e-6)
            pg = -jp.minimum(ra * ad, jp.clip(ra, .8, 1.2) * ad).mean()
            vc = v0 + jp.clip(v - v0, -.5, .5)
            vf = 0.5 * jp.maximum((v - rt) ** 2, (vc - rt) ** 2).mean()
            bc = 0.0
            if DO is not None:
                j = jax.random.randint(k, (2048,), 0, DO.shape[0])
                bc = w * jp.abs(net.apply(p, norm(DO[j], st))[0] - DA[j]).mean()
            return bc + pg + 0.5 * vf - 0.002 * ls.sum() + 1e-3 * (mu ** 2).sum(-1).mean(), ((ra - 1) - (l - l0)).mean()
        def ep(c, k):
            idx = jax.random.permutation(k, N * T).reshape(a.mb, -1)
            def mb(c, ik):
                i, kk = ik
                p, op = c
                (_, kl), gr = jax.value_and_grad(loss, has_aux=True)(p, [x[i] for x in F], kk)
                up, op2 = tx.update(gr, op, p)
                lr = op2[1].hyperparams["learning_rate"]
                lr = jp.clip(jp.where(kl > 0.02, lr / 1.3, jp.where(kl < 0.005, lr * 1.3, lr)), 1e-5, 1e-3)
                op2[1].hyperparams["learning_rate"] = lr
                return (optax.apply_updates(p, up), op2), kl
            return jax.lax.scan(mb, c, (idx, jax.random.split(jax.random.fold_in(k, 1), a.mb)))
        (par, opt), kl = jax.lax.scan(ep, (par, opt), jax.random.split(key, a.epochs))
        m, v, n = st; x = O.reshape(-1, O.shape[-1]); bn = x.shape[0]; bm, bv = x.mean(0), x.var(0); tot = n + bn
        d = bm - m
        st = (m + d * bn / tot, (v * n + bv * bn + d ** 2 * n * bn / tot) / tot, jp.minimum(tot, 5e7))
        return par, opt, st, kl.mean()

    def evaluate(par, st, key, n=256):
        ev = MjxTask(); s, o = jax.vmap(ev.reset)(jax.random.split(key, n))
        def f(c, _):
            s, o, ok, over = c
            s, o, _, term, tout, inf = jax.vmap(ev.step)(s, net.apply(par, norm(o, st))[0])
            ok = ok | (inf["success"] & ~over)
            return (s, o, ok, over | term | tout), None
        (s, _, ok, _), _ = jax.lax.scan(f, (s, o, jp.zeros(n, bool), jp.zeros(n, bool)), None, 300)
        return ok.mean(), s["lifted"].mean()

    rollout, update, evaluate, mkpool = map(jax.jit, (rollout, update, evaluate, lambda k: vreset(jax.random.split(k, pool))))
    t0 = time.time(); u = u0
    while u < a.updates and mins + (time.time() - t0) / 60 < a.max_min:
        key, k1, k2, k3 = jax.random.split(jax.random.fold_in(key, u), 4)
        if (u - u0) % 20 == 0:
            ps, po = mkpool(k3)
        s, o, tr, vl = rollout(par, st, s, o, ps, po, k1)
        par, opt, st, kl = update(par, opt, st, tr, vl, k2, jp.asarray(max(a.bc * 0.99 ** u, a.bc_floor), jp.float32))
        if u == 0:
            e, lf = evaluate(par, st, jax.random.PRNGKey(777)); print("after first update: eval", float(e), "lifted", float(lf), flush=True)
        u += 1; steps += N * T
        if u % 10 == 0:
            nd = max(float(tr[5].sum()), 1)
            rec = dict(u=u, steps=steps, min=round(mins + (time.time() - t0) / 60, 1), r=round(float(tr[8].mean()), 4), succ=round(float(tr[6].sum()) / nd, 3),
                       fell=round(float(tr[7].sum()) / nd, 3), kl=round(float(kl), 4), std=round(float(jp.exp(par["params"]["log_std"]).mean()), 3))
            if u % 50 == 0:
                e, lf = evaluate(par, st, jax.random.PRNGKey(777)); rec.update(eval=round(float(e), 3), eval_lift=round(float(lf), 3))
                c = jax.device_get(dict(par=par, opt=opt, st=st, u=u, steps=steps, mins=rec["min"], best=max(best, float(e))))
                pickle.dump(c, open(ck + ".tmp", "wb")); os.replace(ck + ".tmp", ck)
                if float(e) >= best:
                    best = float(e); pickle.dump(dict(par=c["par"], st=c["st"]), open(f"{a.out}/best.pkl", "wb"))
            print(json.dumps(rec), flush=True); open(f"{a.out}/log.jsonl", "a").write(json.dumps(rec) + "\n")
    print("training complete best", best, flush=True)


if __name__ == "__main__":
    main()
