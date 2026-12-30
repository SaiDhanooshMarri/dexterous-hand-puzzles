"""Round 2 (card D-cap2).  python report2.py best PREFIX   -> name with the highest mean reward in runs2/PREFIX_*.jsonl (table to stderr)
python report2.py final   -> table, paired differences and the verdict by the pass rule of D-cap2"""
import json
import sys

import numpy as np

from turn import HERE

R = HERE / "runs2"
def load(f):
    L = []
    for l in open(f):
        try: L.append(json.loads(l))
        except ValueError: pass                     # a cut-off last line
    return np.array(sorted(L))          # seed, failed, success, turn, time, mean force, largest force, reward, steps
if sys.argv[1] == "best":
    F = {f.stem[len(sys.argv[2]) + 1:]: load(f) for f in R.glob(sys.argv[2] + "_*.jsonl")}
    for k, v in sorted(F.items(), key=lambda x: -x[1][:, 7].mean()): print(f"{sys.argv[2]} {k}: reward {v[:, 7].mean():.3f}, success {100 * v[:, 2].mean():.1f} %, force {v[:, 5].mean():.2f} N, n {len(v)}", file=sys.stderr)
    print(max(F, key=lambda k: F[k][:, 7].mean())); sys.exit()
N = json.load(open(R / "names.json")); D = {k: load(R / "final" / f"{k}.jsonl") for k in N}
n = len(D["residual"]); assert all(len(v) == n and (v[:, 0] == D["residual"][:, 0]).all() for v in D.values()), "episodes differ"
rng = np.random.default_rng(0); I = rng.integers(n, size=(4000, n)); print(n, "episodes, the same for all (seeds", int(D["residual"][0, 0]), "...)")
def wil(k): p, z = k / n, 1.96; c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * (p * (1 - p) / n + z * z / 4 / n / n) ** .5 / (1 + z * z / n); return f"{100 * p:.1f} [{100 * max(0, c - h):.1f}-{100 * (c + h):.1f}]"
print("| Method | Loosened % | Tipped or lost % | Time, median s | Turn, mean deg | Mean grip N | Reward |\n|---|---|---|---|---|---|---|")
for k, v in D.items(): print(f"| {N[k]} | {wil(v[:, 2].sum())} | {wil(v[:, 1].sum())} | {np.median(v[:, 4]):.1f} | {v[:, 3].mean():.0f} | {v[:, 5].mean():.1f} | {v[:, 7].mean():.2f} |")
ci = lambda d: (d.mean(), np.percentile(d[I].mean(1), 2.5), np.percentile(d[I].mean(1), 97.5))
fmt = lambda c: f"{c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}]"
res = {}
for k in D:
    if k == "residual": continue
    d = {c: ci(D["residual"][:, c] - D[k][:, c]) for c in (2, 4, 5, 7)}; res[k] = d
    print(f"residual minus {k}: loosened {fmt(d[2])}, time {fmt(d[4])}, grip {fmt(d[5])}, reward {fmt(d[7])}")
ok = lambda k: res[k][7][1] > 0 and res[k][2][0] >= -0.03
bk = "fixed" + open(R / "bestfixed.txt").read().split()[0]; v8, vb = ok("fixed8"), ok(bk); print("best tuned fixed grip (choice seeds):", bk)
print("VERDICT:", "PASS" if v8 and vb else "FAIL", f"(beats fixed 8 N: {'yes' if v8 else 'no'}; beats the best tuned fixed grip: {'yes' if vb else 'no'};",
      "rule: reward difference 95 % interval above zero and loosened share not lower by more than 3 points)")
