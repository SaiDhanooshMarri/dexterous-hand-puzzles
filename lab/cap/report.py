"""python report.py best PREFIX      name of the method with the highest mean reward in runs/PREFIX_*.jsonl      python report.py final"""
import json, sys
import numpy as np
from turn import HERE
R = HERE / "runs"
load = lambda f: np.array(sorted(json.loads(l) for l in open(f)))          # seed, failed, success, turn, time, mean force, largest force, reward, steps
if sys.argv[1] == "best":
    F = {f.stem[len(sys.argv[2]) + 1:]: load(f) for f in R.glob(sys.argv[2] + "_*.jsonl")}
    for k, v in sorted(F.items(), key=lambda x: -x[1][:, 7].mean()): print(f"{k}: reward {v[:, 7].mean():.3f}, success {100 * v[:, 2].mean():.1f} %, force {v[:, 5].mean():.2f} N, n {len(v)}", file=sys.stderr)
    print(max(F, key=lambda k: F[k][:, 7].mean())); sys.exit()
N = json.load(open(R / "names.json")); D = {k: load(R / "final" / f"{k}.jsonl") for k in N}; rng = np.random.default_rng(0); n = len(D["learned"]); I = rng.integers(n, size=(4000, n)); print(n, "episodes, the same for all")
def wil(k): p, z = k / n, 1.96; c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * (p * (1 - p) / n + z * z / 4 / n / n) ** .5 / (1 + z * z / n); return f"{100 * p:.1f} [{100 * max(0, c - h):.1f}-{100 * (c + h):.1f}]"
print("| Method | Loosened % | Tipped or lost % | Time, median s | Turn, mean deg | Mean grip N | Largest grip N | Reward |\n|---|---|---|---|---|---|---|---|")
for k, v in D.items(): print(f"| {N[k]} | {wil(v[:, 2].sum())} | {wil(v[:, 1].sum())} | {np.median(v[:, 4]):.1f} | {v[:, 3].mean():.0f} | {v[:, 5].mean():.1f} | {v[:, 6].mean():.1f} | {v[:, 7].mean():.2f} |")
for a, k in [("learned", k) for k in D if k != "learned"] + [("imitation", k) for k in D if k.startswith("only_")]:
    ref, v = D[a], D[k]
    q = lambda c: (lambda d: f"{d.mean():+.3f} [{np.percentile(d[I].mean(1), 2.5):+.3f}, {np.percentile(d[I].mean(1), 97.5):+.3f}]")(ref[:, c] - v[:, c])
    print(f"{a} minus {k}: loosened {q(2)}, time {q(4)}, grip {q(5)}, reward {q(7)}")
