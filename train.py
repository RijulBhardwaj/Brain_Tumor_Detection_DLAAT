"""Reproduce weights/ and metrics.json:  python train.py
Needs archive.zip (in repo) and, on first run, torchvision's ImageNet weights
(downloaded once from download.pytorch.org). CPU only; ~ a few minutes."""
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from btd import data
from btd.model import CLASSES, WEIGHTS_PATH, build_model, eval_tf, train_tf

SEED, EPOCHS, BS, LR = 42, 30, 16, 3e-4


class DS(torch.utils.data.Dataset):
    def __init__(self, samples, tf):
        self.s, self.tf = samples, tf

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        return self.tf(self.s[i].image), self.s[i].label


def evaluate(model, samples):
    model.eval()
    loader = torch.utils.data.DataLoader(DS(samples, eval_tf), batch_size=32)
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps += model(x).argmax(1).tolist()
            ys += y.tolist()
    return np.array(ys), np.array(ps)


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(4)
    samples, stats = data.load_archive()
    groups = data.near_duplicate_groups(samples)
    tr, va, te = data.split_indices(samples, groups, SEED)
    sub = lambda idx: [samples[i] for i in idx]
    train, val, test = sub(tr), sub(va), sub(te)
    # sanity: no group straddles splits
    g = lambda idx: set(groups[idx])
    assert not (g(tr) & g(va)) and not (g(tr) & g(te)) and not (g(va) & g(te))
    print(stats, len(train), len(val), len(test))

    model = build_model(pretrained=True)
    counts = np.bincount([s.label for s in train], minlength=2)
    weight = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    loader = torch.utils.data.DataLoader(DS(train, train_tf), batch_size=BS, shuffle=True,
                                         generator=torch.Generator().manual_seed(SEED))
    best, best_state, hist = -1, None, []
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        tot = 0
        for x, y in loader:
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward(); opt.step()
            tot += loss.item() * len(y)
        sched.step()
        yv, pv = evaluate(model, val)
        acc = float((yv == pv).mean())
        hist.append({"epoch": ep + 1, "train_loss": tot / len(train), "val_accuracy": acc})
        print(hist[-1], f"{time.time()-t0:.0f}s")
        if acc >= best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    WEIGHTS_PATH.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)

    yt, pt = evaluate(model, test)
    rep = classification_report(yt, pt, target_names=CLASSES, output_dict=True, zero_division=0)
    metrics = {
        "evaluated_on": f"held-out test split, n={len(test)} (never used for training or model selection)",
        "accuracy": float((yt == pt).mean()),
        "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")} for c in CLASSES},
        "confusion_matrix": {"labels": CLASSES, "rows": "true", "cols": "predicted",
                             "matrix": confusion_matrix(yt, pt, labels=[0, 1]).tolist()},
        "validation_accuracy_best_epoch": best,
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "dataset": stats,
        "training": {"model": "torchvision mobilenet_v3_small (ImageNet init), full fine-tune", "epochs": EPOCHS,
                     "batch_size": BS, "lr": LR, "seed": SEED, "image_size": 224,
                     "split": "stratified, grouped by near-duplicate perceptual hash (no patient IDs available)",
                     "history": hist, "train_seconds": round(time.time() - t0)},
    }
    json.dump(metrics, open("metrics.json", "w"), indent=2)
    print(json.dumps({k: metrics[k] for k in ("accuracy", "per_class", "confusion_matrix")}, indent=2))


if __name__ == "__main__":
    main()
