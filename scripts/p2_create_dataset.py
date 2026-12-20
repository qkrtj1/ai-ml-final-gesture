"""
p2. Build 1-second windows and split by video.

- every video is resampled to 30 fps first (time-based), so 30 frames = 1 second
- windows that cross a frame where BlazePose found nobody are dropped
- train / validation split is by video (4 train : 1 val per class), never by window

- the shuffled video order also defines 5 folds for cross-validation in p3
  (fold 0 = the train/val split above, every video is validation exactly once)

Output: data/dataset/{X,y,v}_{train,val}.npy, {X,y,v,f}_all.npy, labels.json, dataset_summary.csv
Usage: python scripts/p2_create_dataset.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.data import CLASS_ORDER, video_windows  # noqa: E402

INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"
VAL_RATIO = 0.2
SEED = 42


def split_video_paths(paths, rng):
    paths = list(paths)
    rng.shuffle(paths)
    if len(paths) < 2:
        raise ValueError("Each class needs at least two videos for train/validation splitting.")
    n_val = min(max(1, round(len(paths) * VAL_RATIO)), len(paths) - 1)
    return paths[n_val:], paths[:n_val]


def build_dataset():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    classes = [c for c in CLASS_ORDER if (INPUT_DIR / c).is_dir()]
    labels = {c: i for i, c in enumerate(classes)}

    out = {s: dict(X=[], y=[], v=[]) for s in ("train", "val")}
    allx = dict(X=[], y=[], v=[], f=[])
    summary = []
    for cls in classes:
        paths = sorted((INPUT_DIR / cls).glob("*.npz"))
        train_paths, val_paths = split_video_paths(paths, rng)
        order = val_paths + train_paths   # fold k validates order[k] (fold 0 = val_paths)
        for k, p in enumerate(order):
            w, _, _, _ = video_windows(p)
            allx["X"].append(w)
            allx["y"] += [labels[cls]] * len(w)
            allx["v"] += [f"{cls}/{p.stem}"] * len(w)
            allx["f"] += [k] * len(w)
        print(f"{cls:9s} train videos={len(train_paths)} val videos={len(val_paths)}")
        for split, selected in (("train", train_paths), ("val", val_paths)):
            for p in selected:
                w, _, dropped, info = video_windows(p)
                out[split]["X"].append(w)
                out[split]["y"] += [labels[cls]] * len(w)
                out[split]["v"] += [f"{cls}/{p.stem}"] * len(w)
                summary.append(dict(cls=cls, video=p.stem, split=split, fps=round(info["fps"], 2),
                                    frames=info["n_frames"], windows=len(w), dropped_windows=dropped))

    for split, d in out.items():
        X = np.concatenate(d["X"]).astype(np.float32)
        np.save(OUTPUT_DIR / f"X_{split}.npy", X)
        np.save(OUTPUT_DIR / f"y_{split}.npy", np.asarray(d["y"], np.int64))
        np.save(OUTPUT_DIR / f"v_{split}.npy", np.asarray(d["v"]))
        print(f"X_{split}: {X.shape}")

    np.save(OUTPUT_DIR / "X_all.npy", np.concatenate(allx["X"]).astype(np.float32))
    np.save(OUTPUT_DIR / "y_all.npy", np.asarray(allx["y"], np.int64))
    np.save(OUTPUT_DIR / "v_all.npy", np.asarray(allx["v"]))
    np.save(OUTPUT_DIR / "f_all.npy", np.asarray(allx["f"], np.int64))

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)
    with open(OUTPUT_DIR / "dataset_summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        wr.writeheader()
        wr.writerows(summary)
    print("labels:", labels)


if __name__ == "__main__":
    build_dataset()
