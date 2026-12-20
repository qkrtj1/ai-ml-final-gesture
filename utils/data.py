"""Shared keypoint loading and windowing (used by p1_1, p2, p4, p5)."""
from pathlib import Path

import numpy as np

TARGET_FPS = 30
SEQ_LENGTH = 30   # 30 frames at 30 fps = 1 second
STRIDE = 15       # 0.5 second hop
MAX_SECONDS = 60  # same cap as p1: only the first minute of a video

CLASS_ORDER = ["wave", "clap", "jump", "hands_up", "idle"]
CLASS_NAMES = {
    "wave": "Wave",
    "clap": "Clap",
    "jump": "Jump",
    "hands_up": "Hands up",
    "idle": "Idle",
}


def load_npz(npz_path):
    """Return motion (T,33,3) with NaN where nothing was detected, visibility (T,33), fps."""
    z = np.load(npz_path, allow_pickle=True)
    data = np.asarray(z["data"], dtype=np.float64).reshape(-1, 6)
    fps = float(z["fps"]) if "fps" in z.files else float(TARGET_FPS)
    if "n_frames" in z.files:
        n_frames = int(z["n_frames"])
    else:
        n_frames = int(data[:, 0].max()) + 1 if len(data) else 0

    n_frames = min(n_frames, int(MAX_SECONDS * fps))
    motion = np.full((n_frames, 33, 3), np.nan)
    vis = np.zeros((n_frames, 33))
    data = data[data[:, 0] < n_frames]
    if len(data):
        f = data[:, 0].astype(int)
        j = data[:, 1].astype(int)
        motion[f, j] = data[:, 2:5]
        vis[f, j] = data[:, 5]
    return motion, vis, fps


def resample_to_30fps(arr, fps):
    """Pick the nearest source frame for every 1/30 s step (time-based, no interpolation)."""
    n = len(arr)
    if n == 0:
        return arr, np.zeros(0, dtype=int)
    duration = (n - 1) / fps
    t = np.arange(0, duration + 1e-9, 1.0 / TARGET_FPS)
    src = np.clip(np.round(t * fps).astype(int), 0, n - 1)
    return arr[src], src


def make_windows(motion30):
    """
    motion30: (T,33,3) at 30 fps, NaN for missing frames.
    Windows that contain any missing frame are dropped, so 30 frames are
    always 30 consecutive real frames (1 second).
    Returns windows (N,30,99), start indices (N,), number of dropped windows.
    """
    windows, starts, dropped = [], [], 0
    for s in range(0, len(motion30) - SEQ_LENGTH + 1, STRIDE):
        clip = motion30[s:s + SEQ_LENGTH]
        if np.isnan(clip).any():
            dropped += 1
            continue
        windows.append(clip.reshape(SEQ_LENGTH, 99))
        starts.append(s)
    if windows:
        return np.asarray(windows, np.float32), np.asarray(starts), dropped
    return np.zeros((0, SEQ_LENGTH, 99), np.float32), np.zeros(0, int), dropped


def video_windows(npz_path):
    motion, vis, fps = load_npz(npz_path)
    motion30, src = resample_to_30fps(motion, fps)
    windows, starts, dropped = make_windows(motion30)
    return windows, starts, dropped, dict(fps=fps, n_frames=len(motion), src=src)


def class_dirs(root):
    dirs = [Path(root) / c for c in CLASS_ORDER if (Path(root) / c).is_dir()]
    return dirs
