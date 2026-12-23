"""Train the touch-guided shape-insertion policy with PPO (Stable-Baselines3, CPU, SuperDex physics).

Resumable: checkpoints go to runs/insert/; running the same command again continues from the
latest one. Create runs/insert/PAUSE to stop cleanly after the next checkpoint.

  python train_insert.py --steps 3e6 --envs 8
  python train_insert.py --eval-only            # evaluate the best policy vs the baselines
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RUN = HERE / "runs" / "insert"


def make_env(rank):
    def _f():
        from stable_baselines3.common.monitor import Monitor
        from shape_insert_env import ShapeInsertEnv
        return Monitor(ShapeInsertEnv(seed=1000 + rank))
    return _f


def evaluate(policy_fn, n_per_shape=40, seed0=50000):
    """policy_fn(env, obs) -> action. Same fixed hard cases for every method."""
    from shape_insert_env import TOP_SHAPES, ShapeInsertEnv
    env = ShapeInsertEnv(seed=0)
    out = {}
    for s in TOP_SHAPES:
        ok, times, forces = [], [], []
        for i in range(n_per_shape):
            obs, _ = env.reset(seed=seed0 + i, options=dict(shape=s))
            done = trunc = False
            fmax = 0.0
            state = {}
            while not (done or trunc):
                obs, r, done, trunc, info = env.step(policy_fn(env, obs, state))
                fmax = max(fmax, float(np.linalg.norm(obs[4:7] * 2)))
            ok.append(info["success"])
            forces.append(fmax)
            if info["success"]:
                times.append(env.steps / 20)
        out[s] = dict(success=float(np.mean(ok)), mean_time_s=float(np.mean(times)) if times else None,
                      mean_peak_force_N=float(np.mean(forces)))
    out["ALL"] = dict(success=float(np.mean([out[s]["success"] for s in TOP_SHAPES])))
    return out


def baselines():
    from shape_insert_env import SpiralSearch, blind_push

    def blind(env, obs, st):
        return blind_push(env, obs)

    def spiral(env, obs, st):
        if "p" not in st:
            st["p"] = SpiralSearch()
        return st["p"](env, obs)
    return {"blind push": blind, "spiral search": spiral}


def rl_policy(path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    model = PPO.load(path / "model.zip", device="cpu")
    vn = VecNormalize.load(str(path / "vecnormalize.pkl"), venv=None) if False else None
    import pickle
    with open(path / "vecnormalize.pkl", "rb") as f:
        vn = pickle.load(f)

    def act(env, obs, st):
        o = np.clip((obs - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
        a, _ = model.predict(o.astype(np.float32), deterministic=True)
        return a
    return act


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=float, default=3e6)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--chunk", type=float, default=2.5e5, help="steps between checkpoints")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-episodes", type=int, default=40, help="test episodes per shape for --eval-only")
    ap.add_argument("--eval-seed", type=int, default=90000, help="first test seed (training picks its best policy on 50000+)")
    args = ap.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        kw = dict(n_per_shape=args.eval_episodes, seed0=args.eval_seed)
        results = {name: evaluate(fn, **kw) for name, fn in baselines().items()}
        results["RL policy (touch)"] = evaluate(rl_policy(RUN / "best"), **kw)
        for name, r in results.items():
            print(f"{name:18s} " + "  ".join(f"{s}: {v['success'] * 100:3.0f}%" for s, v in r.items()))
        (RUN / "comparison.json").write_text(json.dumps(dict(episodes_per_shape=args.eval_episodes, first_seed=args.eval_seed, results=results), indent=2))
        return

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    torch.set_num_threads(2)
    venv = SubprocVecEnv([make_env(i) for i in range(args.envs)], start_method="spawn")
    state_f = RUN / "state.json"
    st = json.loads(state_f.read_text()) if state_f.exists() else dict(steps=0, best=-1.0, history=[])
    if (RUN / "latest" / "model.zip").exists():
        venv = VecNormalize.load(str(RUN / "latest" / "vecnormalize.pkl"), venv)
        model = PPO.load(RUN / "latest" / "model.zip", env=venv, device="cpu")
        print(f"resuming from {st['steps'] / 1e6:.2f}M steps", flush=True)
    else:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)
        model = PPO("MlpPolicy", venv, n_steps=512, batch_size=2048, n_epochs=8, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, ent_coef=0.003, clip_range=0.2, device="cpu",
                    policy_kwargs=dict(net_arch=[256, 256], activation_fn=torch.nn.ELU), verbose=0)
        print("fresh start", flush=True)

    log = open(RUN / "train.log", "a", buffering=1)
    while st["steps"] < args.steps:
        if (RUN / "PAUSE").exists():
            print("PAUSE found - stopping", flush=True)
            break
        t0 = time.time()
        model.learn(total_timesteps=int(args.chunk), reset_num_timesteps=False)
        st["steps"] += int(args.chunk)
        (RUN / "latest").mkdir(exist_ok=True)
        model.save(RUN / "latest" / "model.zip")
        venv.save(str(RUN / "latest" / "vecnormalize.pkl"))
        ev = evaluate(rl_policy(RUN / "latest"), n_per_shape=20)
        succ = ev["ALL"]["success"]
        if succ > st["best"]:
            st["best"] = succ
            (RUN / "best").mkdir(exist_ok=True)
            model.save(RUN / "best" / "model.zip")
            venv.save(str(RUN / "best" / "vecnormalize.pkl"))
        st["history"].append(dict(steps=st["steps"], success=succ, per_shape={s: ev[s]["success"] for s in ev if s != "ALL"}))
        state_f.write_text(json.dumps(st, indent=2))
        msg = (f"[{time.strftime('%H:%M:%S')}] {st['steps'] / 1e6:5.2f}M steps  success {succ * 100:5.1f}%  "
               + " ".join(f"{s}:{ev[s]['success'] * 100:.0f}%" for s in ev if s != "ALL")
               + f"  best {st['best'] * 100:.1f}%  ({args.chunk / (time.time() - t0):.0f} steps/s)")
        print(msg, flush=True)
        log.write(msg + "\n")
    venv.close()


if __name__ == "__main__":
    main()
