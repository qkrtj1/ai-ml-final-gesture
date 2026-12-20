"""
p4. Evaluate on the independent test videos (filmed after training, never used for training or validation).

Window level : every 1-second window is one prediction (accuracy + confusion matrix)
Video level  : mean window probability per video -> one label (course p4 rule)

Usage:
    python scripts/p4_predict.py                      # all of data/test_keypoints/<class>/*.npz
    python scripts/p4_predict.py --input path.npz     # one file, prints probabilities
    python scripts/p4_predict.py --ckpt checkpoints/E0.pth --tag E0   # evaluate another model
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.data import CLASS_NAMES, CLASS_ORDER, TARGET_FPS, video_windows  # noqa: E402
from utils.features import build_features  # noqa: E402
from utils.models import build_model  # noqa: E402

TEST_DIR = ROOT / "data" / "test_keypoints"


def load_model(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"].get("model", "mlp"), ck["seq_len"], ck["n_features"], len(ck["labels"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


def predict_windows(model, cfg, windows):
    if len(windows) == 0:
        return np.zeros((0, 5))
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(build_features(windows, cfg))), 1).numpy()


def save_cm(cm, names, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def evaluate(ckpt, tag):
    from sklearn.metrics import confusion_matrix

    model, ck = load_model(ckpt)
    labels = ck["labels"]
    idx2cls = {v: k for k, v in labels.items()}
    names = [CLASS_NAMES[idx2cls[i]] for i in range(len(labels))]
    out_dir = ROOT / "results" / "test" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    win_rows, vid_rows = [], []
    for cls in CLASS_ORDER:
        for p in sorted((TEST_DIR / cls).glob("*.npz")):
            w, starts, dropped, _ = video_windows(p)
            prob = predict_windows(model, ck["cfg"], w)
            person = p.stem.split("_")[-2] if p.stem.count("_") >= 2 else "unknown"
            for s, pr in zip(starts, prob):
                win_rows.append(dict(video=p.stem, person=person, true=cls,
                                     pred=idx2cls[int(pr.argmax())], conf=round(float(pr.max()), 3),
                                     start_sec=round(s / TARGET_FPS, 2),
                                     **{f"p_{idx2cls[i]}": round(float(pr[i]), 3) for i in range(len(pr))}))
            if len(prob):
                mp = prob.mean(0)
                vid_rows.append(dict(video=p.stem, person=person, true=cls, pred=idx2cls[int(mp.argmax())],
                                     conf=round(float(mp.max()), 3), windows=len(prob), dropped=dropped,
                                     window_acc=round(float((prob.argmax(1) == labels[cls]).mean()), 3)))

    for name, rows in (("window_predictions.csv", win_rows), ("video_predictions.csv", vid_rows)):
        with open(out_dir / name, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)

    order = list(range(len(labels)))
    yt = [labels[r["true"]] for r in win_rows]
    yp = [labels[r["pred"]] for r in win_rows]
    vt = [labels[r["true"]] for r in vid_rows]
    vp = [labels[r["pred"]] for r in vid_rows]
    cm_w = confusion_matrix(yt, yp, labels=order)
    cm_v = confusion_matrix(vt, vp, labels=order)
    save_cm(cm_w, names, f"Test windows ({tag})", out_dir / "confusion_window.png")
    save_cm(cm_v, names, f"Test videos ({tag})", out_dir / "confusion_video.png")

    persons = sorted({r["person"] for r in win_rows})
    summary = dict(
        tag=tag, ckpt=str(Path(ckpt).name), cfg=ck["cfg"],
        window_acc=round(float(np.mean(np.array(yt) == np.array(yp))), 3), n_windows=len(yt),
        video_acc=round(float(np.mean(np.array(vt) == np.array(vp))), 3), n_videos=len(vt),
        video_correct=int(np.sum(np.array(vt) == np.array(vp))),
        per_person={p: round(float(np.mean([r["true"] == r["pred"] for r in win_rows if r["person"] == p])), 3)
                    for p in persons},
        per_class={idx2cls[i]: round(float(cm_w[i, i] / max(1, cm_w[i].sum())), 3) for i in order},
        cm_window=cm_w.tolist(), cm_video=cm_v.tolist(), labels=labels,
    )
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=1)
    print(f"[{tag}] window acc {summary['window_acc']:.3f} ({len(yt)} windows) | "
          f"video acc {summary['video_correct']}/{len(vt)}")
    print("per person:", summary["per_person"])
    print("confusion (rows=true, cols=pred):\n", cm_w)
    return summary


def predict_one(ckpt, path):
    model, ck = load_model(ckpt)
    idx2cls = {v: k for k, v in ck["labels"].items()}
    w, starts, dropped, _ = video_windows(path)
    prob = predict_windows(model, ck["cfg"], w)
    mp = prob.mean(0)
    print(f"{Path(path).name}: {len(w)} windows ({dropped} dropped)")
    for i in np.argsort(-mp):
        print(f"  {idx2cls[i]:9s} {mp[i]:.3f}")
    print("prediction:", idx2cls[int(mp.argmax())])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "final.pth"))
    ap.add_argument("--tag", default="final")
    ap.add_argument("--input")
    a = ap.parse_args()
    if a.input:
        predict_one(a.ckpt, a.input)
    else:
        evaluate(a.ckpt, a.tag)
