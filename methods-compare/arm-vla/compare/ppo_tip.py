"""PPO for the fingertip grasp: the training loop of ppo.py on the station of mjx_env_tip.py, from the demonstrations of
demos_tip.py. All options are those of ppo.py; see the command in demos_tip.py.

Concepts used: proximal policy optimisation started from demonstrations (see ppo.py).
"""
import ppo
from mjx_env_tip import TipMjx

ppo.MjxTask = TipMjx

if __name__ == "__main__":
    ppo.main()
