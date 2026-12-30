"""python report.py best PREFIX      name of the method with the highest mean reward in runs/PREFIX_*.jsonl      python report.py final"""
import json, sys
import numpy as np
from hold import HERE
R = HERE / "runs"
load = lambda f: np.array(sorted(json.loads(l) for l in open(f)))          # seed, lost, slid, force/need, force, largest force, reward, steps
if sys.argv[1] == "best":
    F = {f.stem[len(sys.argv[2]) + 1:]: load(f) for f in R.glob(sys.argv[2] + "_*.jsonl")}
    for k, v in sorted(F.items(), key=lambda x: -x[1][:, 6].mean()): print(f"{k}: reward {v[:, 6].mean():.3f}, lost {100 * v[:, 1].mean():.1f} %, force/need {v[:, 3].mean():.2f}, n {len(v)}", file=sys.stderr)
    print(max(F, key=lambda k: F[k][:, 6].mean())); sys.exit()
FD = sys.argv[2] if len(sys.argv) > 2 else "final"; N = json.load(open(R / (sys.argv[3] if len(sys.argv) > 3 else "names.json"))); D = {k: load(R / FD / f"{k}.jsonl") for k in N}; rng = np.random.default_rng(0); ref = D["learned"]; n = len(ref); I = rng.integers(n, size=(4000, n)); print(n, "episodes, the same for all")
def wil(k): p, z = k / n, 1.96; c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * (p * (1 - p) / n + z * z / 4 / n / n) ** .5 / (1 + z * z / n); return f"{100 * p:.1f} [{100 * max(0, c - h):.1f}-{100 * (c + h):.1f}]"
print("| Method | Dropped % | Moved in the hand, median mm | Force / smallest possible | Mean force N | Largest force N | Reward |\n|---|---|---|---|---|---|---|")
for k, v in D.items(): print(f"| {N[k]} | {wil(v[:, 1].sum())} | {np.median(v[:, 2]):.1f} | {v[:, 3].mean():.2f} | {v[:, 4].mean():.1f} | {v[:, 5].mean():.1f} | {v[:, 6].mean():.2f} |")
for ref_name, k in [("learned", k) for k in D if k != "learned"] + [("imitation", k) for k in D if k.startswith("only_")]:
    ref, v = D[ref_name], D[k]
    q = lambda c: (lambda d: f"{d.mean():+.3f} [{np.percentile(d[I].mean(1), 2.5):+.3f}, {np.percentile(d[I].mean(1), 97.5):+.3f}]")(ref[:, c] - v[:, c])
    print(f"{ref_name} minus {k}: dropped {q(1)}, force/need {q(3)}, reward {q(6)}")
