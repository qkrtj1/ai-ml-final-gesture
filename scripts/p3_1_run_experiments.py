"""
p3_1. Run the experiment table. Each row changes one thing, chosen from the result of an earlier row.

Evaluation: 5-fold cross-validation by video (p2 folds). Every video is the validation
video exactly once, because a single validation video per class made the score jump
by +-10 points between splits. The table reports the mean over the 5 folds.
The fold-0 model of each row (= the p2 train/val split) is kept in checkpoints/<id>.pth;
the row with the best mean validation accuracy is copied to checkpoints/final.pth
(within 1 point = a tie, broken by the recall of the weakest class).

Usage: python scripts/p3_1_run_experiments.py
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import MODEL_DIR, train  # noqa: E402

OUT = ROOT / "results" / "experiments"
FOLDS = 5
SEED = 42

BASE = dict(model="mlp")
E1 = dict(BASE, norm=True)
E4 = dict(E1, mirror=True)
EXPERIMENTS = [
    ("E0", "baseline MLP (raw 30x99)", BASE),
    ("E1", "+ normalize by torso length", E1),
    ("E2", "E1 + 5-frame smoothing", dict(E1, smooth=True)),
    ("E3", "E1 + velocity (30x198)", dict(E1, vel=True)),
    ("E4", "E1 + mirror augmentation", E4),
    ("E5", "E4 + rule-based window cleaning", dict(E4, clean=True)),
    ("E6", "E4 input, 1D-CNN", dict(E4, model="cnn")),
]


def main(only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, detail = [], {}
    for eid, desc, cfg in EXPERIMENTS:
        if only and eid not in only:
            continue
        runs = [train(cfg, SEED, MODEL_DIR / f"{eid}.pth" if k == 0 else None, verbose=False, fold=k)
                for k in range(FOLDS)]
        va = np.array([r["val_acc"] for r in runs])
        tr = np.array([r["train_acc"] for r in runs])
        vv = np.array([r["val_video_acc"] for r in runs])
        cm = np.sum([np.array(r["cm"]) for r in runs], axis=0)
        recall = (np.diag(cm) / cm.sum(1)).round(3)
        row = dict(id=eid, change=desc, input=f"{runs[0]['input_shape'][0]}x{runs[0]['input_shape'][1]}",
                   model=cfg["model"], params=runs[0]["n_params"],
                   train_acc=round(tr.mean(), 3), val_acc=round(va.mean(), 3),
                   val_acc_min=round(va.min(), 3), val_acc_max=round(va.max(), 3),
                   val_video_acc=round(vv.mean(), 3),
                   **{f"recall_{c}": recall[i] for i, c in enumerate(["wave", "clap", "jump", "hands_up", "idle"])})
        rows.append(row)
        detail[eid] = dict(desc=desc, cfg=cfg, cm=cm.tolist(), runs=runs)
        print(f"{eid} {desc:34s} train {tr.mean():.3f}  val {va.mean():.3f} "
              f"[{va.min():.2f}-{va.max():.2f}]  video {vv.mean():.3f}  recall {recall}")

    with open(OUT / "experiments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(detail, open(OUT / "experiments.json", "w"), indent=1)

    # best mean validation accuracy; rows within 1 point of it count as a tie (the folds
    # differ by more than that), and the tie goes to the row whose weakest class is recalled best
    top = max(r["val_acc"] for r in rows)
    tied = [r for r in rows if r["val_acc"] >= top - 0.01]
    best = max(tied, key=lambda r: min(r[k] for k in r if k.startswith("recall_")))
    shutil.copy(MODEL_DIR / f"{best['id']}.pth", MODEL_DIR / "final.pth")
    print(f"final model = {best['id']} -> checkpoints/final.pth")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
