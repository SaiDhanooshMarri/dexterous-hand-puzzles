"""PPO from demonstrations on the insertion task: ppo.py of the bottle comparison with insert_mjx.py as the station.

    MJX_IMPL=warp MJX_WORLDS=2048 XLA_PYTHON_CLIENT_MEM_FRACTION=0.36 python -u insert_ppo.py --out runs/ppo_s0 --demo insert_demos.npz \\
        --bc 2.0 --bc_floor 0.3 --gentle 1 --std 0.12 --envs 2048 --max_min 60 --seed 0

Besides ckpt.pkl it keeps a numbered snapshot of the weights at every 200 updates, from which the validation starts choose one.
Concepts used: proximal policy optimisation; imitation term with a decaying weight; see ppo.py.
"""
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import insert                                                                  # noqa: E402,F401
import ppo                                                                     # noqa: E402
from insert_mjx import InsertMjx                                               # noqa: E402

ppo.MjxTask = InsertMjx
_dump = pickle.dump


def dump(c, f, *a):
    """ppo.py saves through this; every fourth checkpoint is also kept as snap_<update>.pkl"""
    _dump(c, f, *a)
    if isinstance(c, dict) and "u" in c and c["u"] % 200 == 0:
        with open(f"{os.path.dirname(f.name)}/snap_{c['u']:05d}.pkl", "wb") as g:
            _dump(dict(par=c["par"], st=c["st"]), g)


if __name__ == "__main__":
    ppo.pickle = type("P", (), dict(load=staticmethod(pickle.load), dump=staticmethod(dump)))
    ppo.main()
