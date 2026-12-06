"""Reproduce weights/, metrics.json and assets/reliability.png:   python train.py [--data DIR] [--epochs N]

Data (not committed):
  * Figshare brain tumour dataset (Cheng et al. 2015; 3,064 T1-CE slices, 233 patients, glioma / meningioma /
    pituitary), downloaded from its Hugging Face mirror (~700 MB) into --data (default .cache/figshare).
  * no-tumour images: the 87 unique "no" images in archive.zip (Kaggle, Navoneel Chakrabarty).
Split is patient-level for Figshare (PID groups) and near-duplicate-group level for the Kaggle images.
CPU only. Steps: train -> temperature scaling on val -> OOD stats on train -> test metrics + bootstrap CIs."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from btd import data
from btd.calibration import cluster_bootstrap, ece, fit_temperature, nll, reliability_bins
from btd.model import (
    CALIB_PATH,
    CLASSES,
    OOD_PATH,
    WEIGHTS_PATH,
    _norm,
    build_model,
    forward_batch,
    softmax_np,
    to_gray_square,
    train_tf,
)
from btd.ood import energy_score, fit_mahalanobis, mahalanobis_score

SEED, BS, LR = 42, 32, 6e-4
ROOT = Path(__file__).resolve().parent


class DS(torch.utils.data.Dataset):
    def __init__(self, imgs, labels, tf):
        self.imgs, self.labels, self.tf = imgs, labels, tf

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.tf(self.imgs[i]), int(self.labels[i])


def tensors(imgs):
    return torch.stack([_norm(i.convert("RGB")) for i in imgs])


def run_model(model, imgs, tta=False):
    model.eval()
    embs, logits = [], []
    for i in range(0, len(imgs), 64):
        e, lg = forward_batch(model, tensors(imgs[i:i + 64]), tta)
        embs.append(e)
        logits.append(lg)
    return np.concatenate(embs), np.concatenate(logits)


def ood_proxies(n=150, seed=0):
    """Non-MRI proxy OOD set: crops of two photographs (scikit-learn sample images), noise, gradients."""
    from sklearn.datasets import load_sample_images

    rng = np.random.default_rng(seed)
    out = []
    for im in load_sample_images().images:
        h, w = im.shape[:2]
        for _ in range(n // 2):
            s = int(rng.integers(120, min(h, w)))
            y, x = int(rng.integers(0, h - s)), int(rng.integers(0, w - s))
            out.append(Image.fromarray(im[y:y + s, x:x + s]))
    for _ in range(40):
        out.append(Image.fromarray(rng.integers(0, 255, (224, 224), dtype=np.uint8)))
    g = np.tile(np.linspace(0, 255, 224, dtype=np.uint8), (224, 1))
    out += [Image.fromarray(g), Image.fromarray(g.T)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / ".cache" / "figshare"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the pipeline end to end")
    args = ap.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(2)

    t0 = time.time()
    fs = data.load_figshare(data.download_figshare(Path(args.data)))
    kg_all, kg_stats = data.load_archive()
    kg = [s for s in kg_all if s.label == 0]
    kg_groups = data.near_duplicate_groups(kg)
    print(f"figshare {len(fs)} slices, kaggle no-tumour {len(kg)}  ({time.time() - t0:.0f}s load)")

    samples = fs + kg
    y = np.array([s.label for s in samples])
    groups = np.array([s.name for s in fs] + [f"kg_{g}" for g in kg_groups])
    imgs = [to_gray_square(s.image) for s in samples]
    del fs, kg_all
    from sklearn.model_selection import StratifiedGroupKFold
    idx = np.arange(len(y))
    folds = list(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED).split(idx, y, groups))
    te, va = folds[0][1], folds[1][1]
    tr = np.setdiff1d(idx, np.concatenate([te, va]))
    if args.smoke:
        tr, va, te = tr[::8], va[::6], te[::6]
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert not (set(groups[a]) & set(groups[b])), "patient leakage between splits"
    sub = lambda ii: [imgs[i] for i in ii]  # noqa: E731
    sizes = {k: {"slices": int(len(v)), "groups": int(len(set(groups[v]))),
                 "per_class": {c: int((y[v] == i).sum()) for i, c in enumerate(CLASSES)}}
             for k, v in (("train", tr), ("val", va), ("test", te))}
    print(sizes)

    model = build_model(pretrained=True)
    counts = np.bincount(y[tr], minlength=4)
    weight = torch.tensor(counts.sum() / (4 * counts), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=args.epochs * (len(tr) // BS + 1))
    loader = torch.utils.data.DataLoader(DS([i.convert("RGB") for i in sub(tr)], y[tr], train_tf),
                                         batch_size=BS, shuffle=True, num_workers=2, persistent_workers=True, generator=torch.Generator().manual_seed(SEED))
    val_imgs = sub(va)
    best, best_state, hist = -1.0, None, []
    t1 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, yy in loader:
            opt.zero_grad()
            loss = crit(model(x), yy)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(yy)
        _, lv = run_model(model, val_imgs)
        mf1 = float(f1_score(y[va], lv.argmax(1), average="macro"))
        hist.append({"epoch": ep + 1, "train_loss": tot / len(tr), "val_accuracy": float((lv.argmax(1) == y[va]).mean()),
                     "val_macro_f1": mf1})
        print(hist[-1], f"{time.time() - t1:.0f}s", flush=True)
        if mf1 >= best:
            best, best_state = mf1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    WEIGHTS_PATH.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), WEIGHTS_PATH)

    # ---- logits / embeddings (plain and TTA)
    e_tr, _ = run_model(model, sub(tr))
    e_va, l_va = run_model(model, val_imgs)
    _, l_va_t = run_model(model, val_imgs, tta=True)
    e_te, l_te = run_model(model, sub(te))
    _, l_te_t = run_model(model, sub(te), tta=True)
    yv, yt, gt = y[va], y[te], groups[te]

    # ---- calibration (temperature fitted on validation only)
    T, T_tta = fit_temperature(l_va, yv), fit_temperature(l_va_t, yv)

    def block(logits, temp):
        p = softmax_np(logits, temp)
        pred = p.argmax(1)
        return p, {
            "accuracy": float((pred == yt).mean()),
            "macro_f1": float(f1_score(yt, pred, average="macro")),
            "nll": nll(logits, yt, temp), "ece": ece(p, yt),
        }

    p_raw, m_raw = block(l_te, 1.0)
    p_cal, m_cal = block(l_te, T)
    p_tta, m_tta = block(l_te_t, T_tta)
    val_nll = {"plain_T1": nll(l_va, yv, 1.0), "plain_T": nll(l_va, yv, T),
               "tta_T": nll(l_va_t, yv, T_tta)}
    use_tta = val_nll["tta_T"] < val_nll["plain_T"]  # decided on validation only

    # ---- headline metrics with patient-level (cluster) bootstrap CIs, on the chosen inference mode
    final_p = p_tta if use_tta else p_cal
    pred = final_p.argmax(1)
    cis = {
        "accuracy": cluster_bootstrap(lambda i: float((pred[i] == yt[i]).mean()), gt),
        "macro_f1": cluster_bootstrap(lambda i: float(f1_score(yt[i], pred[i], average="macro")), gt),
        "ece": cluster_bootstrap(lambda i: ece(final_p[i], yt[i]), gt),
    }
    per_class = {}
    for c, name in enumerate(CLASSES):
        m = yt == c
        rec = float((pred[m] == c).mean()) if m.any() else float("nan")
        prec = float((yt[pred == c] == c).mean()) if (pred == c).any() else float("nan")
        per_class[name] = {"support": int(m.sum()), "n_groups": int(len(set(gt[m]))), "recall": rec,
                           "precision": prec, "recall_ci95": cluster_bootstrap(
                               lambda i, c=c: float((pred[i][yt[i] == c] == c).mean()) if (yt[i] == c).any() else float("nan"), gt)}
    tum = yt > 0
    type_acc = float((final_p[tum][:, 1:].argmax(1) + 1 == yt[tum]).mean())
    type_ci = cluster_bootstrap(lambda i: float((final_p[i][yt[i] > 0][:, 1:].argmax(1) + 1 == yt[i][yt[i] > 0]).mean()), gt)
    bin_true, bin_pred = (yt > 0), (pred > 0)
    binary = {"accuracy": float((bin_true == bin_pred).mean()),
              "accuracy_ci95": cluster_bootstrap(lambda i: float((bin_true[i] == bin_pred[i]).mean()), gt),
              "sensitivity": float(bin_pred[bin_true].mean()), "specificity": float((~bin_pred[~bin_true]).mean()),
              "n_none": int((~bin_true).sum()), "n_tumour": int(bin_true.sum())}

    # ---- reliability plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="#888", label="perfect")
    for p, lab, col in ((p_raw, f"uncalibrated (ECE {m_raw['ece']:.3f})", "#d95f02"),
                        (p_cal, f"temperature T={T:.2f} (ECE {m_cal['ece']:.3f})", "#1b9e77")):
        b = reliability_bins(p, yt)["bins"]
        ax.plot([r["confidence"] for r in b], [r["accuracy"] for r in b], "o-", color=col, label=lab)
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title(f"Reliability, test (n={len(yt)})")
    ax.legend(fontsize=7, loc="upper left"); ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    fig.tight_layout()
    (ROOT / "assets").mkdir(exist_ok=True)
    fig.savefig(ROOT / "assets" / "reliability.png", dpi=110)

    # ---- OOD: fit on train embeddings; thresholds = 95th percentile of validation in-distribution scores
    stats = fit_mahalanobis(e_tr, y[tr], 4)
    np.savez(OOD_PATH, **stats)
    s_val = {"mahalanobis": mahalanobis_score(e_va, stats), "energy": energy_score(l_va),
             "msp": 1 - softmax_np(l_va).max(1)}
    s_te = {"mahalanobis": mahalanobis_score(e_te, stats), "energy": energy_score(l_te),
            "msp": 1 - softmax_np(l_te).max(1)}
    prox = ood_proxies()
    e_o, l_o = run_model(model, [to_gray_square(p) for p in prox])
    s_o = {"mahalanobis": mahalanobis_score(e_o, stats), "energy": energy_score(l_o),
           "msp": 1 - softmax_np(l_o).max(1)}
    ood = {"proxy_ood_set": f"{len(prox)} non-MRI images (crops of 2 photographs, noise, gradients); "
                            f"in-distribution = test split (n={len(yt)})", "auroc": {}, "tpr_at_val95": {}}
    th = {}
    for k in s_te:
        lab = np.r_[np.zeros(len(s_te[k])), np.ones(len(s_o[k]))]
        ood["auroc"][k] = float(roc_auc_score(lab, np.r_[s_te[k], s_o[k]]))
        th[k] = float(np.percentile(s_val[k], 95))
        ood["tpr_at_val95"][k] = {"ood_detected": float((s_o[k] > th[k]).mean()),
                                  "in_dist_flagged": float((s_te[k] > th[k]).mean())}
    primary = max(("mahalanobis", "energy"), key=lambda k: ood["auroc"][k])
    ood["primary"] = primary
    json.dump({"temperature": T, "temperature_tta": T_tta, "ood_thresholds": th, "ood_primary": primary,
               "use_tta_default": bool(use_tta)}, open(CALIB_PATH, "w"), indent=2)

    cm = confusion_matrix(yt, pred, labels=range(4)).tolist()
    metrics = {
        "evaluated_on": f"held-out test split, n={len(yt)} slices from {len(set(gt))} patients/groups "
                        "(never used for training, model selection or calibration)",
        "inference_mode": "TTA (4 views) + temperature scaling" if use_tta else "temperature scaling, no TTA",
        "accuracy": float((pred == yt).mean()), "accuracy_ci95": cis["accuracy"],
        "macro_f1": float(f1_score(yt, pred, average="macro")), "macro_f1_ci95": cis["macro_f1"],
        "ece": ece(final_p, yt), "ece_ci95": cis["ece"],
        "per_class": per_class, "tumour_type_accuracy_among_tumour_slices": type_acc,
        "tumour_type_accuracy_ci95": type_ci, "binary_tumour_vs_none": binary,
        "confusion_matrix": {"labels": CLASSES, "rows": "true", "cols": "predicted", "matrix": cm},
        "calibration": {"temperature": T, "temperature_tta": T_tta, "test_uncalibrated": m_raw,
                        "test_temperature_scaled": m_cal, "test_tta_temperature_scaled": m_tta,
                        "validation_nll": val_nll, "tta_chosen": bool(use_tta),
                        "reliability_bins_uncalibrated": reliability_bins(p_raw, yt)["bins"],
                        "reliability_bins_calibrated": reliability_bins(p_cal, yt)["bins"]},
        "ood": ood, "ood_thresholds": th,
        "best_val_macro_f1": best, "split_sizes": sizes,
        "dataset": {"figshare": "Cheng et al. 2015, 3,064 slices / 233 patients (HF mirror " + data.HF_REPO + ")",
                    "no_tumor": f"{len(kg)} unique Kaggle 'no' images (archive.zip), grouped by near-duplicate hash",
                    "kaggle_archive": kg_stats},
        "training": {"model": "torchvision mobilenet_v3_small (ImageNet init), full fine-tune, 4 classes",
                     "epochs": args.epochs, "batch_size": BS, "lr": LR, "seed": SEED, "image_size": 224,
                     "loss": "class-weighted cross-entropy", "model_selection": "best validation macro-F1",
                     "split": "StratifiedGroupKFold, patient-level (Figshare PID) / near-duplicate-group (Kaggle)",
                     "history": hist, "train_seconds": round(time.time() - t1)},
    }
    json.dump(metrics, open(ROOT / "metrics.json", "w"), indent=2)
    print(json.dumps({k: metrics[k] for k in ("accuracy", "accuracy_ci95", "macro_f1", "macro_f1_ci95", "ece",
                                              "binary_tumour_vs_none", "tumour_type_accuracy_among_tumour_slices")}, indent=2))
    print(json.dumps(metrics["calibration"]["validation_nll"]), json.dumps(ood["auroc"]), ood["tpr_at_val95"])


if __name__ == "__main__":
    main()
