"""
p6. Figures for the report (results/figures/*.png).

Usage: python scripts/p6_report_figures.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.data import CLASS_NAMES, CLASS_ORDER  # noqa: E402

FIG = ROOT / "results" / "figures"
EXP = ROOT / "results" / "experiments"
INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
BLUE, ORANGE, RED, GREEN = "#2f6fdb", "#e8833a", "#d1453b", "#2f9e57"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})


def load_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def fig_experiments():
    rows = load_rows(EXP / "experiments.csv")
    ids = [r["id"] for r in rows]
    va = np.array([float(r["val_acc"]) for r in rows])
    lo = np.array([float(r["val_acc_min"]) for r in rows])
    hi = np.array([float(r["val_acc_max"]) for r in rows])
    tr = np.array([float(r["train_acc"]) for r in rows])
    x = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(x - 0.18, tr * 100, 0.34, color=GRID, label="train", edgecolor="white", linewidth=2)
    ax.bar(x + 0.18, va * 100, 0.34, color=BLUE, label="validation (mean of 5 folds, bar = min-max)", edgecolor="white", linewidth=2)
    ax.errorbar(x + 0.18, va * 100, yerr=[(va - lo) * 100, (hi - va) * 100], fmt="none", ecolor=INK, capsize=3, lw=1)
    for i, v in enumerate(va):
        ax.text(i + 0.18, hi[i] * 100 + 2, f"{v * 100:.0f}", ha="center", color=INK, fontsize=10)
    short = {"E0": "baseline", "E1": "+normalize", "E2": "+smoothing", "E3": "+velocity", "E4": "+mirror",
             "E5": "+cleaning", "E6": "1D-CNN"}
    ax.set_xticks(x, [f"{r['id']}\n{short.get(r['id'], '')}" for r in rows], fontsize=9.5)
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 112)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "experiments_bar.png", dpi=200)
    plt.close(fig)


def fig_curves(ids=("E0", "E4")):
    d = json.load(open(EXP / "experiments.json"))
    fig, axes = plt.subplots(1, len(ids), figsize=(8, 3), sharey=True)
    for ax, eid in zip(np.atleast_1d(axes), ids):
        h = d[eid]["runs"][0]["hist"]
        ep = np.arange(1, len(h["train_acc"]) + 1)
        ax.plot(ep, np.array(h["train_acc"]) * 100, color=MUTED, lw=2, label="train")
        ax.plot(ep, np.array(h["val_acc"]) * 100, color=BLUE, lw=2, label="validation")
        ax.set_title(f"{eid}  {d[eid]['desc']}  (fold 0)", fontsize=10, color=INK)
        ax.set_xlabel("epoch")
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    np.atleast_1d(axes)[0].set_ylabel("accuracy (%)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves.png", dpi=200)
    plt.close(fig)


def plot_cm(ax, cm, names, title, cmap="Blues"):
    cm = np.asarray(cm)
    ax.imshow(cm, cmap=cmap, vmin=0)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.55 else INK, fontsize=10)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(names)), names, fontsize=9)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10, color=INK)


def fig_val_cms(a="E0", b="E4"):
    d = json.load(open(EXP / "experiments.json"))
    labels = json.load(open(ROOT / "data" / "dataset" / "labels.json"))
    names = [CLASS_NAMES[c] for c in sorted(labels, key=labels.get)]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9))
    for ax, eid in zip(axes, (a, b)):
        cm = np.array(d[eid]["cm"])
        acc = np.trace(cm) / cm.sum()
        plot_cm(ax, cm, names, f"{eid}  validation, 5 folds pooled ({acc * 100:.0f}%)")
    fig.tight_layout()
    fig.savefig(FIG / f"val_confusion_{a}_{b}.png", dpi=200)
    plt.close(fig)


def fig_test_cms(tags=("E0", "final")):
    fig, axes = plt.subplots(1, len(tags), figsize=(4.3 * len(tags), 3.9))
    for ax, tag in zip(np.atleast_1d(axes), tags):
        s = json.load(open(ROOT / "results" / "test" / tag / "summary.json"))
        names = [CLASS_NAMES[c] for c in sorted(s["labels"], key=s["labels"].get)]
        plot_cm(ax, s["cm_window"], names, f"test windows - {tag}, acc {s['window_acc'] * 100:.0f}%")
    fig.tight_layout()
    fig.savefig(FIG / "test_confusion.png", dpi=200)
    plt.close(fig)


def fig_selection():
    rows = load_rows(ROOT / "data" / "selection.csv")
    fig, ax = plt.subplots(figsize=(8, 3))
    for i, cls in enumerate(CLASS_ORDER):
        rs = [r for r in rows if r["class"] == cls]
        for r in rs:
            sel = r["selected"] == "True"
            ax.scatter(i + np.random.uniform(-0.15, 0.15), float(r["score"]),
                       color=BLUE if sel else "white", edgecolor=BLUE if sel else MUTED, s=55, zorder=3)
    ax.set_xticks(range(len(CLASS_ORDER)), [CLASS_NAMES[c] for c in CLASS_ORDER])
    ax.set_ylabel("score = detected x rule ratio")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.scatter([], [], color=BLUE, label="selected (top 5)")
    ax.scatter([], [], color="white", edgecolor=MUTED, label="rejected")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "selection.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for fn in (fig_selection, fig_experiments, fig_curves, fig_val_cms, fig_test_cms):
        try:
            fn()
            print("ok", fn.__name__)
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)
