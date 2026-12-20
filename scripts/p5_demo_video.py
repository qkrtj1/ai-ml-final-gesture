"""
p5. Demo video: test clips (never used for training) with the model's prediction on top.

For each frame the label shown is the prediction of the most recent finished
1-second window (what a live system would show). Left: camera, right: the
3D keypoints the model actually sees, the predicted label with confidence,
all class probabilities, and the true label. The frame turns red when the
prediction is wrong.

Usage:
    python scripts/p5_demo_video.py                        # auto-picks 2 clips per class
    python scripts/p5_demo_video.py --clips wave/wave_p1_1 clap/clap_p2_1 ...
Output: results/demo/demo.mp4 (not committed to GitHub)
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.data import CLASS_NAMES, CLASS_ORDER, SEQ_LENGTH, load_npz, video_windows  # noqa: E402
from p4_predict import load_model, predict_windows  # noqa: E402

TEST_VIDEOS = ROOT / "data" / "test_videos"
TEST_KP = ROOT / "data" / "test_keypoints"
OUT_DIR = ROOT / "results" / "demo"
W, H, PANEL = 1280, 720, 440
FPS_OUT = 30
MAX_CLIP_SEC = 9.0
GREEN, RED, WHITE, GREY, DARK = (90, 200, 90), (60, 60, 230), (245, 245, 245), (150, 150, 150), (28, 28, 28)
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)]


def find_video(cls, stem):
    for ext in (".mp4", ".mov", ".MOV", ".MP4", ".m4v"):
        p = TEST_VIDEOS / cls / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def text(img, s, org, scale, color, thick=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


def draw_skeleton(panel, pts, origin, scale):
    if pts is None or np.isnan(pts).any():
        text(panel, "no person detected", (origin[0] - 120, origin[1]), 0.6, GREY, 1)
        return
    uv = np.stack([origin[0] + pts[:, 0] * scale, origin[1] - pts[:, 1] * scale], 1).astype(int)
    for a, b in EDGES:
        cv2.line(panel, tuple(uv[a]), tuple(uv[b]), WHITE, 3, cv2.LINE_AA)
    cv2.circle(panel, tuple(uv[0]), 10, WHITE, 2, cv2.LINE_AA)
    for j in (15, 16):
        cv2.circle(panel, tuple(uv[j]), 6, (80, 190, 255), -1, cv2.LINE_AA)


def render_clip(writer, model, ck, cls, stem):
    vpath = find_video(cls, stem)
    npz = TEST_KP / cls / f"{stem}.npz"
    if vpath is None or not npz.exists():
        print(f"  skip {cls}/{stem} (video or keypoints missing)")
        return 0, 0
    idx2cls = {v: k for k, v in ck["labels"].items()}
    windows, starts, _, info = video_windows(npz)
    prob = predict_windows(model, ck["cfg"], windows)
    src = info["src"]
    # original frame index at which each window is complete
    ready = np.array([src[s + SEQ_LENGTH - 1] for s in starts]) if len(starts) else np.zeros(0)
    motion, _, fps = load_npz(npz)

    cap = cv2.VideoCapture(str(vpath))
    n_out, n_wrong = 0, 0
    f = 0
    step = fps / FPS_OUT
    next_t = 0.0
    while True:
        ok, frame = cap.read()
        if not ok or f / fps > MAX_CLIP_SEC:
            break
        if f < next_t:
            f += 1
            continue
        next_t += step
        k = np.searchsorted(ready, f, side="right") - 1
        canvas = np.full((H, W, 3), 18, np.uint8)
        vw = W - PANEL
        h0, w0 = frame.shape[:2]
        s = min(vw / w0, H / h0)
        fr = cv2.resize(frame, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
        y0, x0 = (H - fr.shape[0]) // 2, (vw - fr.shape[1]) // 2
        canvas[y0:y0 + fr.shape[0], x0:x0 + fr.shape[1]] = fr

        panel = canvas[:, vw:]
        panel[:] = DARK
        pts = motion[f] if f < len(motion) else None
        draw_skeleton(panel, pts, (PANEL // 2, 250), 150)
        text(panel, "model input (3D keypoints)", (20, 30), 0.55, GREY, 1)

        if k >= 0:
            p = prob[k]
            pred = idx2cls[int(p.argmax())]
            right = pred == cls
            col = GREEN if right else RED
            n_wrong += int(not right)
            text(panel, CLASS_NAMES[pred].upper(), (20, 440), 1.3, col, 3)
            text(panel, f"{p.max() * 100:.0f}% sure", (20, 475), 0.65, col, 1)
            for i in range(len(p)):
                c = idx2cls[i]
                y = 510 + i * 30
                text(panel, CLASS_NAMES[c], (20, y + 15), 0.5, WHITE if c == pred else GREY, 1)
                cv2.rectangle(panel, (130, y), (130 + int(p[i] * 280), y + 18), col if c == pred else (90, 90, 90), -1)
            cv2.rectangle(canvas, (0, 0), (vw - 1, H - 1), col, 8)
            if not right:
                text(canvas, "WRONG", (24, 60), 1.2, RED, 3)
        else:
            text(panel, "...", (20, 440), 1.3, GREY, 3)
        text(panel, f"true: {CLASS_NAMES[cls]}", (20, H - 25), 0.6, GREY, 1)
        writer.write(canvas)
        n_out += 1
        f += 1
    cap.release()
    print(f"  {cls}/{stem}: {n_out / FPS_OUT:.1f}s, wrong frames {n_wrong}")
    return n_out, n_wrong


def title_card(writer, seconds=3.0):
    img = np.full((H, W, 3), 18, np.uint8)
    text(img, "Hands-free gesture input", (80, 250), 1.6, WHITE, 3)
    text(img, "Classes:  Wave  |  Clap  |  Jump  |  Hands up  |  Idle", (80, 340), 1.0, WHITE, 2)
    text(img, "Test clips filmed after training (never used for training)", (80, 410), 0.8, GREY, 1)
    for _ in range(int(seconds * FPS_OUT)):
        writer.write(img)


def auto_clips():
    clips = []
    for cls in CLASS_ORDER:
        stems = sorted(p.stem for p in (TEST_KP / cls).glob("*.npz") if find_video(cls, p.stem))
        chosen = stems[:2]   # 2 clips per class (front + side when one person)
        clips += [(cls, st) for st in chosen]
    return clips


def main(clips, ckpt):
    model, ck = load_model(ckpt)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_DIR / "demo_raw.mp4"
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS_OUT, (W, H))
    title_card(wr)
    total, wrong = 3 * FPS_OUT, 0
    for cls, stem in clips:
        n, nw = render_clip(wr, model, ck, cls, stem)
        total += n
        wrong += nw
    wr.release()
    out = OUT_DIR / "demo.mp4"
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(out)], check=True)
        tmp.unlink()
    else:
        tmp.rename(out)
    print(f"saved {out.relative_to(ROOT)}  ({total / FPS_OUT:.0f}s, wrong frames {wrong})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", help="class/stem, e.g. wave/wave_p1_1")
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "final.pth"))
    a = ap.parse_args()
    cl = [tuple(c.split("/")) for c in a.clips] if a.clips else auto_clips()
    main(cl, a.ckpt)
