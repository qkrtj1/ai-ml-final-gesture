"""
p3. Train one model on the windows from p2.

Usage:
    python scripts/p3_train_mlp.py                                   # baseline MLP, raw input
    python scripts/p3_train_mlp.py --norm --smooth --vel --mirror    # final input
    python scripts/p3_train_mlp.py --norm --smooth --vel --mirror --model cnn

Hyperparameters are the course defaults: Adam lr 1e-3, batch 16, 30 epochs.
The checkpoint with the best validation accuracy is kept.
num_classes comes from labels.json (the course file had it fixed to 2).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.features import augment_train, build_features, clean_train  # noqa: E402
from utils.models import ActionMLP, build_model  # noqa: E402,F401

DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def load_split(fold=None):
    """fold=None: the p2 train/val split. fold=k: video-level fold k of the 5-fold cross-validation."""
    if fold is None:
        return (np.load(DATA_DIR / "X_train.npy"), np.load(DATA_DIR / "y_train.npy"),
                np.load(DATA_DIR / "X_val.npy"), np.load(DATA_DIR / "y_val.npy"), np.load(DATA_DIR / "v_val.npy"))
    X, y = np.load(DATA_DIR / "X_all.npy"), np.load(DATA_DIR / "y_all.npy")
    v, f = np.load(DATA_DIR / "v_all.npy"), np.load(DATA_DIR / "f_all.npy")
    tr, va = f != fold, f == fold
    return X[tr], y[tr], X[va], y[va], v[va]


def cap_per_video(X, y, v, cap, seed):
    """Keep at most `cap` windows per training video, so one long video cannot dominate a class."""
    rng = np.random.default_rng(seed)
    keep = []
    for vid in np.unique(v):
        idx = np.where(v == vid)[0]
        keep += list(rng.choice(idx, cap, replace=False)) if len(idx) > cap else list(idx)
    keep = np.sort(keep)
    return X[keep], y[keep]


def _train_video_ids(fold):
    if fold is None:
        return np.load(DATA_DIR / "v_train.npy")
    return np.load(DATA_DIR / "v_all.npy")[np.load(DATA_DIR / "f_all.npy") != fold]


def train(cfg, seed=42, save_path=None, verbose=True, fold=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    labels = json.load(open(DATA_DIR / "labels.json"))
    n_cls = len(labels)
    Xtr, ytr, Xva, yva, vva = load_split(fold)
    vtr = _train_video_ids(fold)
    if cfg.get("clean"):
        Xtr, ytr, keep = clean_train(Xtr, ytr, labels)
        vtr = vtr[keep]
    if cfg.get("cap"):
        Xtr, ytr = cap_per_video(Xtr, ytr, vtr, cfg["cap"], seed)

    Xtr, ytr = augment_train(Xtr, ytr, cfg)
    Ftr, Fva = build_features(Xtr, cfg), build_features(Xva, cfg)
    seq_len, n_feat = Ftr.shape[1], Ftr.shape[2]

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TensorDataset(torch.tensor(Ftr), torch.tensor(ytr)),
                              batch_size=BATCH_SIZE, shuffle=True, generator=g)
    Xv_t = torch.tensor(Fva)

    model = build_model(cfg.get("model", "mlp"), seq_len, n_feat, n_cls)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    crit = nn.CrossEntropyLoss()

    hist = dict(train_acc=[], val_acc=[], train_loss=[], val_loss=[])
    best = dict(val_acc=-1.0)
    for epoch in range(EPOCHS):
        model.train()
        tl, tc = 0.0, 0
        for X, y in train_loader:
            opt.zero_grad()
            logits = model(X)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            tl += loss.item() * len(y)
            tc += (logits.argmax(1) == y).sum().item()
        model.eval()
        with torch.no_grad():
            lv = model(Xv_t)
            vloss = crit(lv, torch.tensor(yva)).item()
            prob = torch.softmax(lv, 1).numpy()
            pred = prob.argmax(1)
        tr_acc, va_acc = tc / len(ytr), float((pred == yva).mean())
        hist["train_acc"].append(tr_acc)
        hist["val_acc"].append(va_acc)
        hist["train_loss"].append(tl / len(ytr))
        hist["val_loss"].append(vloss)
        if verbose:
            print(f"Epoch {epoch + 1:02d}/{EPOCHS} | train {tr_acc:.3f} | val {va_acc:.3f}")
        if va_acc > best["val_acc"]:
            best = dict(val_acc=va_acc, train_acc=tr_acc, epoch=epoch + 1,
                        cm=confusion(yva, pred, n_cls).tolist(), prob=prob)
            if save_path:
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                torch.save(dict(state_dict=model.state_dict(), cfg=cfg, labels=labels,
                                seq_len=seq_len, n_features=n_feat), save_path)

    # video-level validation accuracy at the best epoch (mean window probability -> argmax, as in p4)
    prob = best.pop("prob")
    vid_ok = [int(prob[vva == v].mean(0).argmax() == yva[vva == v][0]) for v in sorted(set(vva))]
    best["val_video_acc"] = float(np.mean(vid_ok))
    best.update(hist=hist, cfg=cfg, seed=seed, fold=fold, n_train=len(ytr), n_val=len(yva),
                input_shape=[seq_len, n_feat], n_params=sum(p.numel() for p in model.parameters()))
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("clean", "norm", "smooth", "vel", "mirror"):
        ap.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--cap", type=int, default=0, help="max windows per training video (0 = no cap)")
    ap.add_argument("--model", default="mlp", choices=["mlp", "cnn"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="best_mlp.pth")
    a = ap.parse_args()
    cfg = dict(clean=a.clean, norm=a.norm, smooth=a.smooth, vel=a.vel, mirror=a.mirror, model=a.model, cap=a.cap)
    r = train(cfg, a.seed, MODEL_DIR / a.out)
    print(f"\nBest val acc {r['val_acc']:.3f} (train {r['train_acc']:.3f}, epoch {r['epoch']})")
    print("Val confusion (rows=true, cols=pred):\n", np.array(r["cm"]))
