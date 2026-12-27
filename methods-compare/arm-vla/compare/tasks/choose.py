"""Settings frozen before the held-out test, from validation and tuning numbers only.

    python choose.py ppo insert val_dir       for each seed the snapshot with the most validation successes -> runs/insert/ppo_s?/chosen.pkl
    python choose.py mpc insert tune.jsonl    the MPC setting with the best tuning result -> insert_mpc.json
"""
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from registry import read

HERE = Path(__file__).resolve().parent
kind, task, src = sys.argv[1:4]
if kind == "ppo":
    score = defaultdict(list)
    for f in sorted(Path(src).glob("ppo_*.jsonl")):
        R = read(f)
        run, _, snap = R[0]["method"].partition(":")
        score[run].append((sum(r["success"] for r in R), -float(np.median([r["t"] for r in R])), snap or "best", len(R)))
    for run, L in score.items():
        L.sort(reverse=True)
        d = HERE / "runs" / task / run
        shutil.copy(d / f"{L[0][2]}.pkl", d / "chosen.pkl")
        print("CHOSEN", run, L[0], "of", [(x[2], x[0]) for x in L])
else:
    G = defaultdict(list)
    for r in read(src):
        G[json.dumps(r["set"], sort_keys=True)].append(r)
    G = {k: v for k, v in G.items() if len(v) >= 4}
    key = lambda v: (sum(r["success"] for r in v), sum(r["lifted"] for r in v), sum(r["max_h"] > 0.02 for r in v), -np.median([r["off_mm"] for r in v]))
    best = max(G, key=lambda k: key(G[k]))
    (HERE / f"{task}_mpc.json").write_text(best)
    print("CHOSEN mpc", best, key(G[best]), "of", len(G), "settings;", sum(any(r["success"] for r in v) for v in G.values()), "with a success")
