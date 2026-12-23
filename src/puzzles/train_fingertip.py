"""Train the fingertip tile-sliding policy (FingertipSlideEnv) with PPO on the CPU.

The hand pulls a puzzle tile one cell with its index + middle fingertips (no fist, no palm).
The policy is a residual on top of the scripted fingertip draw and sees touch + joint angles only.

Resumable: checkpoints go to runs/fingertip_slide/; running the same command again continues from the
latest one. Create runs/fingertip_slide/PAUSE to stop cleanly after the next checkpoint.

  python train_fingertip.py --steps 1e6 --envs 6
  python train_fingertip.py --eval-only        # learned policy vs the scripted baselines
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
RUN = HERE / "runs" / "fingertip_slide"
POSE = "index_middle"
# The learned policy's actions are shrunk to 30 % before they reach the env (fingertip +-6 mm, wrist +-6 deg).
# Try 1 used the env's full range (+-2 cm / +-20 deg), far beyond the 8 mm / 8 deg success limits, and stayed
# at 0 % for 0.2M steps (archived in runs/fingertip_slide_try1_bigresidual). The scripted baselines are unaffected.
ACT_SCALE = 0.3


def make_env(rank):
    def _f():
        import gymnasium as gym
        from stable_baselines3.common.monitor import Monitor
        from fingertip_slide_env import FingertipSlideEnv
        env = FingertipSlideEnv(seed=1000 + rank, pose=POSE)
        return Monitor(gym.wrappers.TransformAction(env, lambda a: ACT_SCALE * a, env.action_space))
    return _f


def evaluate(policy_fn, n=24, seed0=70000):
    """Same fixed test episodes (all 4 pull directions) for every method."""
    from fingertip_slide_env import FingertipSlideEnv
    env = FingertipSlideEnv(seed=0, pose=POSE)
    rows = []
    for i in range(n):
        if hasattr(policy_fn, "reset"):
            policy_fn.reset()
        obs, _ = env.reset(seed=seed0 + i, options=dict(pose=POSE, dir=i % 4))
        done = trunc = False
        while not (done or trunc):
            obs, r, done, trunc, info = env.step(policy_fn(env, obs))
        rows.append(info)
    m = lambda k: float(np.mean([r[k] for r in rows]))   # noqa: E731
    return dict(success=m("success"), only_tips=m("only_fingertips"), pos_err_cm=m("pos_err_cm"),
                abs_yaw_deg=float(np.mean([abs(r["yaw_deg"]) for r in rows])),
                knuckle_steps=m("knuckle_steps"), palm_steps=m("palm_steps"),
                failed=sum(1 for r in rows if r.get("failed")))


def rl_policy(path):
    from stable_baselines3 import PPO
    model = PPO.load(path / "model.zip", device="cpu")
    with open(path / "vecnormalize.pkl", "rb") as f:
        vn = pickle.load(f)

    def act(env, obs):
        o = np.clip((obs - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
        a, _ = model.predict(o.astype(np.float32), deterministic=True)
        return ACT_SCALE * np.clip(a, -1, 1)
    return act


def baselines():
    from fingertip_slide_scripted import open_loop, touch_stop
    return {"scripted fingertip draw": open_loop(), "scripted + touch stop": touch_stop()}


def fmt(name, r):
    return (f"{name:24s} success {r['success'] * 100:5.1f}%  fingertips only {r['only_tips'] * 100:5.1f}%  "
            f"err {r['pos_err_cm']:4.2f} cm  |yaw| {r['abs_yaw_deg']:4.1f} deg  "
            f"knuckle {r['knuckle_steps']:.1f} / palm {r['palm_steps']:.1f} steps  failed {r['failed']}")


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
                    policy_kwargs=dict(net_arch=[256, 256], activation_fn=torch.nn.ELU, log_std_init=-1.0), verbose=0)
        # start as the scripted draw: zero mean correction, so training begins from the baseline, not below it
        with torch.no_grad():
            model.policy.action_net.weight.zero_()
            model.policy.action_net.bias.zero_()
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
        score = ev["success"] + 0.25 * ev["only_tips"]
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
