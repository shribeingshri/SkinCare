"""
reports_visual.py — Automatic Visual Training Reports
======================================================
Generates publication-quality PNG plots from training history
and evaluation data. Called automatically at the end of training.

Outputs (all saved to config.TRAINING_REPORTS_DIR):
    loss_curve.png          — train vs val loss per epoch
    accuracy_curve.png      — train vs val accuracy per epoch
    precision_recall_curve.png — val precision, recall, F1 per epoch
    learning_rate_curve.png — LR schedule
    confusion_matrix.png    — heatmap from evaluation data

Usage:
    python3 reports_visual.py                         # from training_history.json
    python3 reports_visual.py --history path/to/h.json
    python3 reports_visual.py --confusion-only        # regenerate CM only
"""

import os
import sys
import json
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils import get_logger, load_json

log = get_logger("reports_visual")


# ── Matplotlib setup (non-interactive backend for server environments) ─

def _get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ─────────────────────────────────────────────────────────────
# Style helpers
# ─────────────────────────────────────────────────────────────

_STYLE = {
    "train_color": "#4C9BE8",
    "val_color":   "#E87B4C",
    "prec_color":  "#5DBE6A",
    "rec_color":   "#D96CB0",
    "f1_color":    "#F0C040",
    "lr_color":    "#9B72CF",
    "bg":          "#0F1117",
    "grid":        "#2A2D36",
    "text":        "#E8EAF0",
    "font_size":   11,
}


def _apply_dark_style(fig, ax):
    fig.patch.set_facecolor(_STYLE["bg"])
    ax.set_facecolor(_STYLE["bg"])
    ax.spines["bottom"].set_color(_STYLE["grid"])
    ax.spines["left"].set_color(_STYLE["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors=_STYLE["text"])
    ax.yaxis.label.set_color(_STYLE["text"])
    ax.xaxis.label.set_color(_STYLE["text"])
    ax.title.set_color(_STYLE["text"])
    ax.grid(True, color=_STYLE["grid"], linewidth=0.6, linestyle="--", alpha=0.6)
    legend = ax.get_legend()
    if legend:
        legend.get_frame().set_facecolor("#1A1D25")
        for t in legend.get_texts():
            t.set_color(_STYLE["text"])


def _save(fig, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    log.info(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────
# Loss Curve
# ─────────────────────────────────────────────────────────────

def plot_loss_curve(history: dict, path: str = config.LOSS_CURVE_PATH):
    plt = _get_plt()
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, history["train_loss"], color=_STYLE["train_color"], linewidth=2, label="Train Loss", marker="o", markersize=4)
    ax.plot(epochs, history["val_loss"],   color=_STYLE["val_color"],   linewidth=2, label="Val Loss",   marker="s", markersize=4)
    ax.set_xlabel("Epoch", fontsize=_STYLE["font_size"])
    ax.set_ylabel("Loss",  fontsize=_STYLE["font_size"])
    ax.set_title("Training & Validation Loss", fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=_STYLE["font_size"])
    _apply_dark_style(fig, ax)
    _save(fig, path)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
# Accuracy Curve
# ─────────────────────────────────────────────────────────────

def plot_accuracy_curve(history: dict, path: str = config.ACCURACY_CURVE_PATH):
    plt = _get_plt()
    epochs = range(1, len(history["train_acc"]) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, history["train_acc"], color=_STYLE["train_color"], linewidth=2, label="Train Acc", marker="o", markersize=4)
    ax.plot(epochs, history["val_acc"],   color=_STYLE["val_color"],   linewidth=2, label="Val Acc",   marker="s", markersize=4)
    ax.set_xlabel("Epoch",    fontsize=_STYLE["font_size"])
    ax.set_ylabel("Accuracy (%)", fontsize=_STYLE["font_size"])
    ax.set_title("Training & Validation Accuracy", fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=_STYLE["font_size"])
    _apply_dark_style(fig, ax)
    _save(fig, path)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
# Precision / Recall / F1 Curve
# ─────────────────────────────────────────────────────────────

def plot_precision_recall_curve(history: dict, path: str = config.PRECISION_RECALL_PATH):
    plt = _get_plt()

    # These fields may not exist in older history files — skip gracefully
    if not all(k in history for k in ("val_precision", "val_recall", "val_f1")):
        log.warning("  val_precision/recall/f1 not in history. Skipping precision_recall_curve.png.")
        return

    epochs = range(1, len(history["val_precision"]) + 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, history["val_precision"], color=_STYLE["prec_color"], linewidth=2, label="Precision", marker="o", markersize=4)
    ax.plot(epochs, history["val_recall"],    color=_STYLE["rec_color"],  linewidth=2, label="Recall",    marker="s", markersize=4)
    ax.plot(epochs, history["val_f1"],        color=_STYLE["f1_color"],   linewidth=2, label="F1-Score",  marker="^", markersize=4)
    ax.set_xlabel("Epoch",      fontsize=_STYLE["font_size"])
    ax.set_ylabel("Score",      fontsize=_STYLE["font_size"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Validation Precision / Recall / F1", fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=_STYLE["font_size"])
    _apply_dark_style(fig, ax)
    _save(fig, path)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
# Learning Rate Curve
# ─────────────────────────────────────────────────────────────

def plot_lr_curve(history: dict, path: str = config.LR_CURVE_PATH):
    plt = _get_plt()
    if "lr" not in history or not history["lr"]:
        log.warning("  No LR history found. Skipping learning_rate_curve.png.")
        return

    epochs = range(1, len(history["lr"]) + 1)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.semilogy(epochs, history["lr"], color=_STYLE["lr_color"], linewidth=2, label="Learning Rate", marker="D", markersize=4)
    ax.set_xlabel("Epoch",         fontsize=_STYLE["font_size"])
    ax.set_ylabel("Learning Rate (log scale)", fontsize=_STYLE["font_size"])
    ax.set_title("Learning Rate Schedule", fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=_STYLE["font_size"])
    _apply_dark_style(fig, ax)
    _save(fig, path)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
# Confusion Matrix Heatmap
# ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: list,
    class_names: list,
    path: str = config.CONFUSION_MATRIX_PNG,
):
    plt = _get_plt()
    cm_arr = np.array(cm)
    n = len(class_names)

    # Normalize per row (true class)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm  = np.where(row_sums > 0, cm_arr / row_sums, 0.0)

    fig, ax = plt.subplots(figsize=(max(8, n * 0.9), max(7, n * 0.85)))
    fig.patch.set_facecolor(_STYLE["bg"])
    ax.set_facecolor(_STYLE["bg"])

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.ax.tick_params(colors=_STYLE["text"])

    tick_marks = np.arange(n)
    short_labels = [c.replace("_", "\n") for c in class_names]
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=9, color=_STYLE["text"])
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(short_labels, fontsize=9, color=_STYLE["text"])

    thresh = 0.5
    for i in range(n):
        for j in range(n):
            count = cm_arr[i, j]
            pct   = cm_norm[i, j]
            color = "white" if pct > thresh else "#B0C4DE"
            ax.text(j, i, f"{count}\n({pct:.0%})", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold" if i == j else "normal")

    ax.set_xlabel("Predicted Label", fontsize=_STYLE["font_size"], color=_STYLE["text"], labelpad=10)
    ax.set_ylabel("True Label",      fontsize=_STYLE["font_size"], color=_STYLE["text"], labelpad=10)
    ax.set_title("Confusion Matrix (Row-Normalised)", fontsize=13, fontweight="bold",
                 pad=14, color=_STYLE["text"])

    for spine in ax.spines.values():
        spine.set_edgecolor(_STYLE["grid"])

    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
# Main driver — generate all reports from history + metadata
# ─────────────────────────────────────────────────────────────

def generate_all_reports(
    history_path: str = config.TRAINING_HISTORY_PATH,
    metadata_path: str = config.MODEL_METADATA_PATH,
):
    """
    Generate all visual reports from saved JSON files.
    Safe to call even if some data is missing.
    """
    log.info("=" * 60)
    log.info("Generating visual training reports...")
    log.info("=" * 60)
    os.makedirs(config.TRAINING_REPORTS_DIR, exist_ok=True)

    # Load training history
    if not os.path.exists(history_path):
        log.warning(f"Training history not found: {history_path}")
        history = {}
    else:
        history = load_json(history_path)
        log.info(f"Loaded training history: {len(history.get('train_loss', []))} epochs")

    if history.get("train_loss"):
        plot_loss_curve(history)
    if history.get("train_acc"):
        plot_accuracy_curve(history)
    if history.get("val_precision"):
        plot_precision_recall_curve(history)
    if history.get("lr"):
        plot_lr_curve(history)

    # Load model metadata for confusion matrix
    if os.path.exists(metadata_path):
        meta = load_json(metadata_path)
        if "confusion_matrix" in meta and "classes" in meta:
            plot_confusion_matrix(meta["confusion_matrix"], meta["classes"])
        else:
            log.warning("  confusion_matrix or classes missing from model_metadata.json")
    else:
        log.warning(f"  Model metadata not found: {metadata_path}")

    log.info("Visual reports complete.")


# ─────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SkinGuard AI — Visual Report Generator")
    parser.add_argument("--history",        type=str, default=config.TRAINING_HISTORY_PATH)
    parser.add_argument("--metadata",       type=str, default=config.MODEL_METADATA_PATH)
    parser.add_argument("--confusion-only", action="store_true",
                        help="Only regenerate confusion matrix PNG")
    args = parser.parse_args()

    if args.confusion_only:
        if os.path.exists(args.metadata):
            meta = load_json(args.metadata)
            if "confusion_matrix" in meta:
                plot_confusion_matrix(meta["confusion_matrix"], meta.get("classes", []))
        else:
            print(f"ERROR: metadata not found: {args.metadata}")
            sys.exit(1)
    else:
        generate_all_reports(args.history, args.metadata)
