"""PPO, second round for the fingertip policy (mjx_env_tip2.py): moved coaster, moved bottle, pulls, more fingertips.

    python ppo_tip2.py --out runs/ppo_tip2 --demo demos_tip.npz --bc 2.0 --bc_floor 0.3 --gentle 1 --std 0.12 --envs 2048 --max_min 90
    python ppo_tip2.py --start runs/ppo_tip --out runs/ppo_tip2a ...          the same, continuing from a trained policy
    python ppo_tip2.py --check runs/ppo_tip                                   do the events fire? success per event

--start keeps weights and observation statistics, restarts the optimiser and widens the exploration noise again.
Concepts used: proximal policy optimisation started from demonstrations; fine-tuning a trained policy.
"""
import json
import math
import os
import pickle
import sys

import ppo
from mjx_env_tip2 import Tip2Mjx

ppo.MjxTask = Tip2Mjx


def start(src, out, lr=3e-4, std=0.12):
    import jax
    import jax.numpy as jp
    import optax
    ck = f"{out}/ckpt.pkl"
    if os.path.exists(ck):
        return
    os.makedirs(out, exist_ok=True)
    c = pickle.load(open(src if src.endswith(".pkl") else f"{src}/best.pkl", "rb"))
    par = jax.tree.map(jp.asarray, c["par"])
    par["params"]["log_std"] = jp.full_like(par["params"]["log_std"], math.log(std))
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.inject_hyperparams(optax.adam)(learning_rate=lr))
    pickle.dump(jax.device_get(dict(par=par, opt=tx.init(par), st=c["st"], u=200, steps=0, mins=0.0, best=-1.0)), open(ck, "wb"))


def check(src, n=512):
    import jax
    import jax.numpy as jp
    import numpy as np
    c = pickle.load(open(f"{src}/best.pkl", "rb"))
    net = ppo.AC(12, .5)
    for gentle in (False, True):
        env = Tip2Mjx(gentle=gentle)
        s, o = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(5), n))
        want_g, want_b = np.array(s["goal_n"]) * np.linalg.norm(s["goal_v"], axis=1), np.array(s["bot_n"]) * np.linalg.norm(s["bot_v"], axis=1)
        kind = np.array(s.get("kind", jp.zeros(n, int)))

        def f(c_, _):
            s, o, ok, over, mg, mb, pl, nf, nc = c_
            s, o, _, term, tout, inf = jax.vmap(env.step)(s, net.apply(c["par"], ppo.norm(o, c["st"]))[0])
            live = ~over
            up = live & (s["d"].qpos[:, env.jb + 2] - env.rest_z > .02)
            tch = (s["d"].sensordata[:, env.ta + 1:env.ta + 5] > .3).sum(1)
            return (s, o, ok | (inf["success"] & live), over | term | tout, jp.where(live, s["moved_goal"], mg), jp.where(live, s["moved_bottle"], mb),
                    pl | (live & (s["d"].xfrc_applied[:, env.bb, 2] < -1)), nf + up * tch, nc + up), None
        z = jp.zeros(n)
        (s, o, ok, over, mg, mb, pl, nf, nc), _ = jax.jit(lambda c_: jax.lax.scan(f, c_, None, 300))((s, o, z > 1, z > 1, z, z, z > 1, z, z))
        ok, mg, mb, pl = map(np.array, (ok, mg, mb, pl))
        G, B = want_g > 0, want_b > 0
        print(json.dumps(dict(mode="training events" if gentle else "test events", success=float(ok.mean()), fingertips=round(float(nf.sum() / nc.sum()), 2),
                              coaster=dict(planned=int(G.sum()), complete=int((mg[G] > .99 * want_g[G]).sum()), mean_cm=round(100 * float(mg[G].mean()), 2), success=round(float(ok[G].mean()), 3)),
                              bottle=dict(planned=int(B.sum()), complete=int((mb[B] > .99 * want_b[B]).sum()), mean_cm=round(100 * float(mb[B].mean()), 2), success=round(float(ok[B].mean()), 3)),
                              pulled=int(pl.sum()), pull_success=round(float(ok[pl].mean()), 3) if pl.any() else None, plain=round(float(ok[(kind == 0) & ~G & ~B].mean()), 3))), flush=True)


if __name__ == "__main__":
    A = sys.argv
    if "--check" in A:
        check(A[A.index("--check") + 1]); raise SystemExit
    if "--start" in A:
        i = A.index("--start"); src = A[i + 1]; del A[i:i + 2]
        start(src, A[A.index("--out") + 1])
    ppo.main()
