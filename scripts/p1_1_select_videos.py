"""
p1_1. Pick 5 videos per class from the extracted candidates.

Each candidate gets
  rule ratio : share of frames that follow the label rule of its class
               wave     - one wrist above the shoulder line
               clap     - wrists closer than 20 cm (hands meet)
               jump     - legs really visible (BlazePose guesses legs in close-ups, Assignment 2)
               hands_up - both wrists above the nose
               idle     - both wrists below the shoulders
  score      : detected ratio x rule ratio x (0.5 + 0.5 x leg visibility)
               full-body clips first: Assignment 2 showed BlazePose guesses the legs
               in close-ups, and the test videos are full-body
Rules for a candidate to be usable
  - at least 4 usable 1-second windows
  - not a duplicate (same clip re-uploaded under another id or encode)
  - standing (knees below hips in 80% of frames) when the legs are visible
The top 5 per class stay in data/raw_keypoints/<class>/, the rest move to
data/raw_keypoints_rejected/<class>/. Every score is written to data/selection.csv.

Usage: python scripts/p1_1_select_videos.py [--keep 5]
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.data import CLASS_ORDER, load_npz, resample_to_30fps, make_windows  # noqa: E402

RAW = ROOT / "data" / "raw_keypoints"
REJ = ROOT / "data" / "raw_keypoints_rejected"
LEGS = list(range(25, 33))  # knees, ankles, heels, toes
MIN_WINDOWS = 4
MIN_STANDING = 0.8


def rule_ratio(cls, d, leg_vis):
    sh_y = np.maximum(d[:, 11, 1], d[:, 12, 1])
    wr_y = d[:, [15, 16], 1]
    if cls == "wave":
        return float((wr_y.max(1) > sh_y).mean())
    if cls == "clap":
        return float((np.linalg.norm(d[:, 15] - d[:, 16], axis=1) < 0.20).mean())
    if cls == "jump":
        return float(leg_vis)
    if cls == "hands_up":
        return float((wr_y.min(1) > d[:, 0, 1]).mean())
    return float((wr_y.max(1) < np.minimum(d[:, 11, 1], d[:, 12, 1])).mean())  # idle


def find_duplicate(npz, seen):
    """Same clip re-uploaded (other id or encode): same length and nearly the same pose every frame."""
    a, _, _ = load_npz(npz)
    for other in seen:
        b, _, _ = load_npz(other)
        if len(a) == len(b) and np.nanmedian(np.abs(a - b)) < 0.03:
            return other.name
    return ""


def score(npz, cls):
    motion, vis, fps = load_npz(npz)
    detected = ~np.isnan(motion[:, 0, 0])
    det_ratio = detected.mean() if len(detected) else 0.0
    leg_vis = vis[detected][:, LEGS].mean() if detected.any() else 0.0
    # standing check: knees clearly below the hips (an installation audience stands)
    d = motion[detected]
    hip_y = (d[:, 23, 1] + d[:, 24, 1]) / 2
    knee_y = (d[:, 25, 1] + d[:, 26, 1]) / 2
    standing = float(((hip_y - knee_y) > 0.25).mean()) if detected.any() else 0.0
    if leg_vis < 0.5:      # legs are guessed: posture cannot be judged
        standing = 1.0
    rule = rule_ratio(cls, d, leg_vis) if detected.any() else 0.0
    m30, _ = resample_to_30fps(motion, fps)
    w, _, dropped = make_windows(m30)
    return dict(
        file=npz.name, frames=len(motion), fps=round(fps, 2),
        seconds=round(len(motion) / fps, 1), detected=round(det_ratio, 3),
        leg_visibility=round(float(leg_vis), 3), standing=round(standing, 3), windows=len(w),
        dropped_windows=dropped, rule=round(rule, 3), score=round(det_ratio * rule * (0.5 + 0.5 * leg_vis), 3),
    )


def main(keep):
    rows = []
    for cls in CLASS_ORDER:
        files = sorted((RAW / cls).glob("*.npz")) + sorted((REJ / cls).glob("*.npz"))
        scored, seen = [], []
        for f in files:
            s = score(f, cls)
            s["duplicate_of"] = find_duplicate(f, seen)
            seen.append(f)
            s["class"] = cls
            s["path"] = f
            scored.append(s)
        # the same clip re-uploaded under another id counts once
        ok = [s for s in scored if s["windows"] >= MIN_WINDOWS and not s["duplicate_of"]
              and s["standing"] >= MIN_STANDING]
        ok.sort(key=lambda s: s["score"], reverse=True)
        chosen = {s["file"] for s in ok[:keep]}
        for s in scored:
            s["selected"] = s["file"] in chosen
            dst_dir = (RAW if s["selected"] else REJ) / cls
            dst_dir.mkdir(parents=True, exist_ok=True)
            if s["path"].parent != dst_dir:
                shutil.move(str(s["path"]), dst_dir / s["file"])
            rows.append(s)
        print(f"{cls:9s} candidates={len(scored)} usable={len(ok)} selected={len(chosen)}")

    out = ROOT / "data" / "selection.csv"
    cols = ["class", "file", "selected", "score", "rule", "detected", "leg_visibility", "standing",
            "frames", "fps", "seconds", "windows", "dropped_windows", "duplicate_of"]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (CLASS_ORDER.index(r["class"]), -r["score"])))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=int, default=5)
    main(ap.parse_args().keep)
