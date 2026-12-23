"""Train the grasp-and-carry policy (GraspCarryEnv) with PPO on the CPU.

Resumable: checkpoints go to runs/grasp/; running the same command again continues from the latest
one. Create runs/grasp/PAUSE to stop cleanly after the next checkpoint.

  python train_grasp.py --steps 2e6 --envs 6
  python train_grasp.py --eval-only            # learned policy vs the hand-tuned grasps
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RUN = HERE / "runs" / "grasp"


def make_env(rank):
    def _f():
        from stable_baselines3.common.monitor import Monitor
        from grasp_carry_env import GraspCarryEnv
        return Monitor(GraspCarryEnv(seed=1000 + rank))
    return _f


def evaluate(policy_fn, n=24, seed0=70000):
    """policy_fn(env, obs) -> action, on the same fixed test episodes for every method."""
    from grasp_carry_env import GraspCarryEnv
    env = GraspCarryEnv(seed=0)
    rows = []
    for i in range(n):
        obs, _ = env.reset(seed=seed0 + i)
        done = trunc = False
        while not (done or trunc):
            obs, r, done, trunc, info = env.step(policy_fn(env, obs))
        rows.append(info)
    held = [r for r in rows if r["held"]]
    return dict(success=float(np.mean([r["success"] for r in rows])),
                held=float(np.mean([r["held"] for r in rows])),
                tip=float(np.mean([r["tip_grasp"] for r in rows])),
                tilt_deg=float(np.mean([r["tilt_deg"] for r in held])) if held else None,
                drift_cm=float(np.mean([r["drift_cm"] for r in held])) if held else None)


def rl_policy(path):
    from stable_baselines3 import PPO
    model = PPO.load(path / "model.zip", device="cpu")
    with open(path / "vecnormalize.pkl", "rb") as f:
        vn = pickle.load(f)

    def act(env, obs):
        o = np.clip((obs - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
        a, _ = model.predict(o.astype(np.float32), deterministic=True)
        return a
    return act


def baselines():
    from grasp_carry_env import PINCH, POWER, scripted
    return {"hand-tuned power grasp": scripted(POWER), "hand-tuned 3-finger pinch": scripted(PINCH)}


def fmt(name, r):
    t = f"{r['tilt_deg']:4.1f}" if r["tilt_deg"] is not None else "  - "
    d = f"{r['drift_cm']:4.1f}" if r["drift_cm"] is not None else "  - "
    return (f"{name:26s} success {r['success'] * 100:5.1f}%  held {r['held'] * 100:5.1f}%  fingertip grasp {r['tip'] * 100:5.1f}%  "
            f"tilt {t} deg  slip {d} cm")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=float, default=1e6)
    ap.add_argument("--envs", type=int, default=6)
    ap.add_argument("--chunk", type=float, default=5e4, help="steps between checkpoints")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-episodes", type=int, default=40)
    ap.add_argument("--eval-seed", type=int, default=90000, help="first test seed; training picks the best policy on 70000-70011")
    args = ap.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        n, s0 = args.eval_episodes, args.eval_seed
        res = {k: evaluate(f, n, s0) for k, f in baselines().items()}
        res["learned (PPO, touch only)"] = evaluate(rl_policy(RUN / "best"), n, s0)
        for k, v in res.items():
            print(fmt(k, v))
        (RUN / "comparison.json").write_text(json.dumps(dict(episodes=n, first_seed=s0, results=res), indent=2))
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
        model = PPO("MlpPolicy", venv, n_steps=256, batch_size=768, n_epochs=8, learning_rate=3e-4,
                    gamma=0.98, gae_lambda=0.95, ent_coef=0.002, clip_range=0.2, device="cpu",
                    policy_kwargs=dict(net_arch=[256, 256], activation_fn=torch.nn.ELU, log_std_init=-0.5), verbose=0)
        print("fresh start", flush=True)
        if "baselines" not in st:
            st["baselines"] = {k: evaluate(f) for k, f in baselines().items()}
            for k, v in st["baselines"].items():
                print(fmt(k, v), flush=True)
            state_f.write_text(json.dumps(st, indent=2))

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
        ev = evaluate(rl_policy(RUN / "latest"), n=12)
        score = ev["success"] + 0.25 * ev["held"]
        if score > st["best"]:
            st["best"] = score
            (RUN / "best").mkdir(exist_ok=True)
            model.save(RUN / "best" / "model.zip")
            venv.save(str(RUN / "best" / "vecnormalize.pkl"))
        st["history"].append(dict(steps=st["steps"], **ev))
        state_f.write_text(json.dumps(st, indent=2))
        msg = f"[{time.strftime('%H:%M:%S')}] {st['steps'] / 1e6:5.2f}M  " + fmt("policy", ev) + f"  ({args.chunk / (time.time() - t0):.0f} steps/s)"
        print(msg, flush=True)
        log.write(msg + "\n")
    venv.close()


if __name__ == "__main__":
    main()
