"""
p1. Download YouTube videos and extract BlazePose 3D keypoints.

Train data : data/video_list.csv (class,url)  -> data/raw_keypoints/<class>/<video_id>.npz
Test data  : data/test_videos/<class>/*.mp4|.mov -> data/test_keypoints/<class>/<name>.npz

Usage (from the repo root):
    python scripts/p1_create_raw_keypoints.py          # train videos from video_list.csv
    python scripts/p1_create_raw_keypoints.py --test   # local test videos

Changes from the course version
- one file per video, saved inside its class folder (p2 reads class folders)
- a new Pose model per video, so tracking does not carry over between videos
- the video's fps is saved with the keypoints, so p2 can resample every video to 30 fps
- files that already exist are skipped, so the script can be re-run safely
- only the first 60 s of a video is used (long videos are mostly not the action)
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
LIST_PATH = ROOT / "data" / "video_list.csv"
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
TEST_VIDEO_DIR = ROOT / "data" / "test_videos"
TEST_KEYPOINT_DIR = ROOT / "data" / "test_keypoints"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi"}
MAX_SECONDS = 60  # only the first minute of a long video is used (p2 applies the same cap)


def make_pose():
    return mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def youtube_id(url):
    m = re.search(r"(?:shorts/|v=|youtu\.be/)([\w-]{11})", url)
    return m.group(1) if m else None


def download_youtube(url, out_dir):
    from pytubefix import YouTube

    out_dir.mkdir(parents=True, exist_ok=True)
    vid = youtube_id(url)
    path = out_dir / f"{vid}.mp4"
    if path.exists():
        return path

    yt = YouTube(url)
    stream = (
        yt.streams.filter(progressive=True, file_extension="mp4")
        .order_by("resolution").desc().first()
        or yt.streams.filter(file_extension="mp4").first()
    )
    stream.download(output_path=str(out_dir), filename=path.name)
    print(f"  downloaded  {path.relative_to(ROOT)}  ({stream.resolution})")
    return path


def extract_3d_keypoints(video_path, out_path):
    """Save rows [frame, landmark, x, y, z, visibility] + fps (course format)."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pose = make_pose()
    rows = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok or frame_idx >= MAX_SECONDS * fps:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])
        frame_idx += 1

    cap.release()
    pose.close()

    data = np.asarray(rows, dtype=np.float64).reshape(-1, 6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, data=data, fps=fps, n_frames=frame_idx)

    detected = len(np.unique(data[:, 0])) if len(data) else 0
    print(f"  saved       {out_path.relative_to(ROOT)}  "
          f"frames={frame_idx} detected={detected} fps={fps:.1f}")


def run_train(reverse=False):
    with open(LIST_PATH, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["url"].strip()]
    if reverse:  # lets a second terminal work from the other end of the list
        rows = rows[::-1]

    for n, r in enumerate(rows, 1):
        cls, url = r["class"].strip(), r["url"].strip()
        vid = youtube_id(url)
        out_path = RAW_KEYPOINT_DIR / cls / f"{vid}.npz"
        print(f"[{n}/{len(rows)}] {cls} {url}")
        if out_path.exists():
            print("  skip (already extracted)")
            continue
        try:
            video_path = download_youtube(url, RAW_VIDEO_DIR / cls)
            extract_3d_keypoints(video_path, out_path)
        except Exception as e:  # keep going if one video fails
            print(f"  FAILED: {e}")


def run_test():
    videos = sorted(
        p for p in TEST_VIDEO_DIR.glob("*/*") if p.suffix.lower() in VIDEO_EXT
    )
    if not videos:
        sys.exit(f"No videos in {TEST_VIDEO_DIR}/<class>/")
    for n, video_path in enumerate(videos, 1):
        cls = video_path.parent.name
        out_path = TEST_KEYPOINT_DIR / cls / f"{video_path.stem}.npz"
        print(f"[{n}/{len(videos)}] {cls} {video_path.name}")
        if out_path.exists():
            print("  skip (already extracted)")
            continue
        extract_3d_keypoints(video_path, out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="extract local test videos")
    ap.add_argument("--reverse", action="store_true", help="process video_list.csv from the end")
    args = ap.parse_args()
    run_test() if args.test else run_train(args.reverse)
