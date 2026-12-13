"""Train the two touch models on data_material/ (recorded by material_slip_task.py).

1. Material classifier: a GRU reads the whole exploration (squeeze -> lift -> loosen)
   frame by frame and says which of the 6 materials it is.
2. Slip detector: a small MLP looks at the last 0.2 s (10 frames) of touch and says
   whether the object is slipping *right now*.

Inputs are what a real robot would have: touch (6 sensors x [normal + 3 shear]),
finger joint angles and the grip command. No object position, no camera.
Test episodes are never seen in training.

  python train_material_slip.py                 # train both, print test results
  python train_material_slip.py --touch-only    # ablation: no finger angles
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
MATS = ["steel", "glass", "plastic", "wood", "rubber", "foam"]
WIN = 10


def load(data_dir: Path, touch_only: bool):
    eps = []
    for f in sorted(data_dir.glob("ep_*.npz")):
        d = np.load(f)
        touch = d["touch"].reshape(len(d["touch"]), -1)                 # [T, 24]
        parts = [touch, d["grip"][:, None]]
        if not touch_only:
            parts.append(d["fingers"])
        x = np.concatenate(parts, 1).astype(np.float32)
        slip_x = np.concatenate([touch, d["grip"][:, None]], 1).astype(np.float32)
        eps.append(dict(x=x, slip_x=slip_x, slip=d["slip"].astype(np.float32), mat=int(d["material"]),
                        phase=d["phase"], seed=int(d["seed"])))
    return eps


class MaterialGRU(nn.Module):
    def __init__(self, n_in, n_cls=6, hid=96):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, hid), nn.ReLU())
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.out = nn.Linear(hid, n_cls)

    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        return self.out(h[:, -1])


def train_material(train, test, epochs, mu, sd):
    import copy
    xs = lambda E: torch.tensor(np.stack([(e["x"] - mu) / sd for e in E]))  # noqa: E731
    ys = lambda E: torch.tensor([e["mat"] for e in E])  # noqa: E731
    n_val = max(1, len(train) // 8)                     # validation split picks the best epoch
    val, train = train[:n_val], train[n_val:]
    Xtr, Ytr, Xte, Yte = xs(train), ys(train), xs(test), ys(test)
    Xva, Yva = xs(val), ys(val)
    model = MaterialGRU(Xtr.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_acc = None, -1.0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            loss = nn.functional.cross_entropy(model(Xtr[b] + 0.05 * torch.randn_like(Xtr[b])), Ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vacc = (model(Xva).argmax(1) == Yva).float().mean().item()
        if vacc >= best_acc:
            best_acc, best = vacc, copy.deepcopy(model.state_dict())
        if (ep + 1) % 20 == 0:
            print(f"  material epoch {ep + 1:3d}  loss {loss.item():.3f}  validation acc {vacc * 100:5.1f}%")
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(1).numpy()
    conf = np.zeros((6, 6), int)
    for t, p in zip(Yte.numpy(), pred):
        conf[t, p] += 1
    return model, float((pred == Yte.numpy()).mean()), conf


def windows(E, mu, sd):
    X, Y = [], []
    for e in E:
        x = (e["slip_x"] - mu) / sd
        for t in range(WIN, len(x)):
            if e["phase"][t] >= 2:                          # only once the hand is on the object
                X.append(x[t - WIN:t].ravel())
                Y.append(e["slip"][t])
    return torch.tensor(np.array(X)), torch.tensor(np.array(Y))


def train_slip(train, test, epochs, mu, sd):
    Xtr, Ytr = windows(train, mu, sd)
    Xte, Yte = windows(test, mu, sd)
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    pos_w = ((1 - Ytr.mean()) / Ytr.mean().clamp(min=1e-3)).detach()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            loss = nn.functional.binary_cross_entropy_with_logits(model(Xtr[b]).squeeze(1), Ytr[b], pos_weight=pos_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        p = (torch.sigmoid(model(Xte).squeeze(1)) > 0.5).numpy()
    y = Yte.numpy() > 0.5
    tp, fp, fn = (p & y).sum(), (p & ~y).sum(), (~p & y).sum()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return model, dict(precision=float(prec), recall=float(rec), f1=float(2 * prec * rec / max(prec + rec, 1e-9)),
                       slip_fraction=float(y.mean()), test_frames=int(len(y)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data_material")
    ap.add_argument("--touch-only", action="store_true")
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()
    torch.manual_seed(0)
    eps = load(args.data, args.touch_only)
    T = min(len(e["x"]) for e in eps)
    for e in eps:
        for k in ("x", "slip_x", "slip", "phase"):
            e[k] = e[k][:T]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(eps))
    n_test = max(1, len(eps) // 5)
    test, train = [eps[i] for i in idx[:n_test]], [eps[i] for i in idx[n_test:]]
    print(f"{len(eps)} episodes ({len(train)} train / {len(test)} test), {T} frames each at 50 Hz; "
          f"materials in test: {np.bincount([e['mat'] for e in test], minlength=6).tolist()}")

    allx = np.concatenate([e["x"] for e in train])
    mu, sd = allx.mean(0), allx.std(0) + 1e-6
    alls = np.concatenate([e["slip_x"] for e in train])
    smu, ssd = alls.mean(0), alls.std(0) + 1e-6

    print("\n[1] Material classifier (GRU over the whole exploration)")
    mat_model, acc, conf = train_material(train, test, args.epochs, mu, sd)
    print(f"  TEST ACCURACY: {acc * 100:.1f}%  (chance = 16.7%)")
    print("  confusion (rows = true, cols = predicted):")
    print("           " + " ".join(f"{m[:6]:>7s}" for m in MATS))
    for i, m in enumerate(MATS):
        print(f"  {m:8s} " + " ".join(f"{v:7d}" for v in conf[i]))

    print("\n[2] Slip detector (last 0.2 s of touch -> slipping now?)")
    slip_model, res = train_slip(train, test, max(20, args.epochs // 4), smu, ssd)
    print(f"  precision {res['precision'] * 100:.1f}%  recall {res['recall'] * 100:.1f}%  F1 {res['f1'] * 100:.1f}%"
          f"  ({res['slip_fraction'] * 100:.1f}% of {res['test_frames']} test frames are slipping)")

    out = HERE / "models"
    out.mkdir(exist_ok=True)
    tag = "_touchonly" if args.touch_only else ""
    torch.save(dict(state=mat_model.state_dict(), mu=mu, sd=sd, frames=T), out / f"material_gru{tag}.pt")
    torch.save(dict(state=slip_model.state_dict(), mu=smu, sd=ssd, win=WIN), out / f"slip_mlp{tag}.pt")
    (out / f"material_slip_results{tag}.json").write_text(json.dumps(
        dict(material_accuracy=acc, confusion=conf.tolist(), slip=res, materials=MATS), indent=2))
    print(f"\nsaved models to {out}")


if __name__ == "__main__":
    main()
