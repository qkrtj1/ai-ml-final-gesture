"""
Input experiments. Every step works on windows of shape (N, 30, 99).

normalize : divide by torso length (shoulder centre to hip centre) -> body size no longer matters
smooth    : 5-frame moving average inside the window -> less BlazePose jitter
velocity  : frame-to-frame change x 30 (per second), appended -> (N, 30, 198)
mirror    : left/right swap + x flip, train set only (augmentation)
"""
import numpy as np

L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
            (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def _pts(X):
    return X.reshape(X.shape[0], X.shape[1], 33, 3)


def normalize(X):
    P = _pts(X)
    sh = (P[:, :, L_SH] + P[:, :, R_SH]) / 2
    hip = (P[:, :, L_HIP] + P[:, :, R_HIP]) / 2
    torso = np.linalg.norm(sh - hip, axis=-1).mean(axis=1)  # (N,)
    torso = np.maximum(torso, 1e-3)
    return (P / torso[:, None, None, None]).reshape(X.shape).astype(np.float32)


def smooth(X, k=5):
    pad = k // 2
    Xp = np.pad(X, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    out = np.zeros_like(X)
    for i in range(k):
        out += Xp[:, i:i + X.shape[1]]
    return (out / k).astype(np.float32)


def velocity(X, fps=30):
    v = np.diff(X, axis=1, prepend=X[:, :1]) * fps
    return np.concatenate([X, v], axis=-1).astype(np.float32)


def mirror(X):
    P = _pts(X).copy()
    for a, b in LR_PAIRS:
        P[:, :, [a, b]] = P[:, :, [b, a]]
    P[..., 0] *= -1
    return P.reshape(X.shape).astype(np.float32)


def build_features(X, cfg):
    """cfg: dict with bool keys norm, smooth, vel. Returns (N, 30, F)."""
    if cfg.get("norm"):
        X = normalize(X)
    if cfg.get("smooth"):
        X = smooth(X)
    if cfg.get("vel"):
        X = velocity(X, cfg.get("vel_scale", 30))
    return X.astype(np.float32)


def augment_train(X, y, cfg):
    if cfg.get("mirror"):
        X = np.concatenate([X, mirror(X)])
        y = np.concatenate([y, y])
    return X, y


# ---------------------------------------------------------------- label cleaning (train windows only)
NOSE, L_WR, R_WR, L_ANK, R_ANK = 0, 15, 16, 27, 28


def window_follows_rule(cls, w):
    """w: (30, 99) raw window. True if the window shows its class by the label rule.
    Training labels come per video, but a video also has frames without the action
    (standing before a jump, lowering the arms ...). Those windows teach the wrong thing."""
    P = w.reshape(-1, 33, 3)
    y = P[..., 1]
    sh = np.maximum(y[:, L_SH], y[:, R_SH])
    wr = y[:, [L_WR, R_WR]]
    if cls == "wave":      # one wrist above the shoulder line, moving side to side
        up = wr.max(1) > sh
        hand = np.where(wr[:, 0] > wr[:, 1], P[:, L_WR, 0], P[:, R_WR, 0])
        return up.mean() >= 0.5 and np.ptp(hand[up]) > 0.08 if up.any() else False
    if cls == "clap":      # hands meet at least once
        return (np.linalg.norm(P[:, L_WR] - P[:, R_WR], axis=1) < 0.20).any()
    if cls == "jump":      # legs fold and extend: hip-to-ankle height changes
        leg = (y[:, L_HIP] + y[:, R_HIP]) / 2 - (y[:, L_ANK] + y[:, R_ANK]) / 2
        return np.ptp(leg) > 0.12
    if cls == "hands_up":  # both wrists above the nose for half of the window
        return (wr.min(1) > y[:, NOSE]).mean() >= 0.5
    return (wr.max(1) < np.minimum(y[:, L_SH], y[:, R_SH])).mean() >= 0.8  # idle


def clean_train(X, y, labels):
    idx2cls = {v: k for k, v in labels.items()}
    keep = np.array([window_follows_rule(idx2cls[int(t)], w) for w, t in zip(X, y)], bool)
    return X[keep], y[keep], keep
