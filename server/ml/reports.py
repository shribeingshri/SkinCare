"""
reports.py — Dataset Report Generator
=======================================
Generates JSON, Markdown, and chart reports for the dataset pipeline.

Called by dataset_manager.py after processing.
Can also be run standalone to regenerate reports from an existing clean/ split.

Usage:
    python3 reports.py           # regenerate from existing clean/ split
    python3 reports.py --help
"""

import os
import sys
import json
import math
from datetime import datetime
from typing import Optional

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils import get_logger, compute_brightness, compute_blur_variance_simple

log = get_logger("reports")

# Optional: matplotlib for charts
try:
    import matplotlib
    matplotlib.use("Agg")   # non-interactive backend (no display needed)
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    log.warning("matplotlib not installed. Chart generation will be skipped. "
                "Install with: pip install matplotlib")


# ─────────────────────────────────────────────────────────────
# Stats Helpers
# ─────────────────────────────────────────────────────────────

def count_images_in_split(split_dir: str) -> dict:
    """Count images per class in a split directory (train/validation/test)."""
    counts = {}
    if not os.path.isdir(split_dir):
        return counts
    for cls in sorted(os.listdir(split_dir)):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        n = sum(
            1 for f in os.listdir(cls_dir)
            if os.path.splitext(f)[1].lower() in config.SUPPORTED_EXTENSIONS
        )
        counts[cls] = n
    return counts


def compute_dataset_stats(clean_dir: str) -> dict:
    """
    Compute per-class image counts across train/validation/test splits.
    Returns a structured stats dict.
    """
    splits = ["train", "validation", "test"]
    per_split = {}
    per_class_total = {}

    for split in splits:
        split_dir = os.path.join(clean_dir, split)
        counts = count_images_in_split(split_dir)
        per_split[split] = counts
        for cls, n in counts.items():
            per_class_total[cls] = per_class_total.get(cls, 0) + n

    total = sum(per_class_total.values())
    largest  = max(per_class_total.values(), default=0)
    smallest = min(per_class_total.values(), default=0)
    imbalance_ratio = (largest / smallest) if smallest > 0 else float("inf")

    return {
        "per_split":         per_split,
        "per_class_total":   per_class_total,
        "total_images":      total,
        "num_classes":       len(per_class_total),
        "largest_class":     max(per_class_total, key=per_class_total.get, default=""),
        "smallest_class":    min(per_class_total, key=per_class_total.get, default=""),
        "largest_count":     largest,
        "smallest_count":    smallest,
        "imbalance_ratio":   round(imbalance_ratio, 2),
    }


def compute_class_weights(per_class_total: dict) -> dict:
    """
    Compute inverse-frequency class weights for CrossEntropyLoss.

    Formula: w_i = N / (C * n_i)
    where N = total images, C = num classes, n_i = images in class i.

    Also computes WeightedRandomSampler weights (per-sample).
    """
    total = sum(per_class_total.values())
    num_c = len(per_class_total)

    weights = {}
    for cls, n in per_class_total.items():
        weights[cls] = round(total / (num_c * max(n, 1)), 4)

    # Normalize so max weight = 1.0
    max_w = max(weights.values(), default=1.0)
    normalized = {cls: round(w / max_w, 4) for cls, w in weights.items()}

    return {
        "raw_weights":        weights,
        "normalized_weights": normalized,
    }


# ─────────────────────────────────────────────────────────────
# Quality Analysis
# ─────────────────────────────────────────────────────────────

def analyse_image_quality(
    clean_dir: str,
    sample_limit: int = 200,
) -> dict:
    """
    Sample images from the clean dataset and compute quality metrics.

    Metrics per image:
        blur_variance, brightness, width, height

    Args:
        sample_limit: Max images to sample per class (for speed).

    Returns:
        dict with per-class and overall quality statistics.
    """
    log.info("Running image quality analysis (sampling up to "
             f"{sample_limit} images per class)…")

    results = {}
    overall_blur   = []
    overall_bright = []
    overall_widths = []
    overall_heights = []

    train_dir = os.path.join(clean_dir, "train")
    if not os.path.isdir(train_dir):
        log.warning(f"Train directory not found: {train_dir}")
        return {}

    for cls in sorted(os.listdir(train_dir)):
        cls_dir = os.path.join(train_dir, cls)
        if not os.path.isdir(cls_dir):
            continue

        files = [
            f for f in os.listdir(cls_dir)
            if os.path.splitext(f)[1].lower() in config.SUPPORTED_EXTENSIONS
        ][:sample_limit]

        blur_vals   = []
        bright_vals = []
        widths      = []
        heights     = []
        flagged     = []

        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            try:
                img = Image.open(fpath).convert("RGB")
                w, h = img.size
                blur   = compute_blur_variance_simple(img)
                bright = compute_brightness(img)

                blur_vals.append(blur)
                bright_vals.append(bright)
                widths.append(w)
                heights.append(h)

                issues = []
                if w < config.MIN_IMAGE_SIZE_PX or h < config.MIN_IMAGE_SIZE_PX:
                    issues.append("low_resolution")
                if blur < config.MIN_BLUR_VARIANCE:
                    issues.append("blurry")
                if bright < config.MIN_BRIGHTNESS:
                    issues.append("too_dark")
                if bright > config.MAX_BRIGHTNESS:
                    issues.append("too_bright")
                if issues:
                    flagged.append({"file": fname, "issues": issues,
                                    "blur": round(blur, 2), "brightness": round(bright, 2),
                                    "width": w, "height": h})
            except Exception:
                pass

        def safe_mean(lst): return round(float(np.mean(lst)), 2) if lst else 0
        def safe_std(lst):  return round(float(np.std(lst)), 2) if lst else 0

        cls_result = {
            "sampled":          len(blur_vals),
            "flagged":          len(flagged),
            "flagged_examples": flagged[:5],
            "blur":             {"mean": safe_mean(blur_vals),   "std": safe_std(blur_vals)},
            "brightness":       {"mean": safe_mean(bright_vals), "std": safe_std(bright_vals)},
            "width":            {"mean": safe_mean(widths),      "std": safe_std(widths)},
            "height":           {"mean": safe_mean(heights),     "std": safe_std(heights)},
        }
        results[cls] = cls_result
        overall_blur.extend(blur_vals)
        overall_bright.extend(bright_vals)
        overall_widths.extend(widths)
        overall_heights.extend(heights)

        log.info(f"  {cls:<30}: sampled {len(blur_vals)} | "
                 f"blur={safe_mean(blur_vals)} | bright={safe_mean(bright_vals)}")

    def safe_mean(lst): return round(float(np.mean(lst)), 2) if lst else 0

    results["_overall"] = {
        "blur_mean":      safe_mean(overall_blur),
        "brightness_mean": safe_mean(overall_bright),
        "avg_width":      safe_mean(overall_widths),
        "avg_height":     safe_mean(overall_heights),
    }

    return results


# ─────────────────────────────────────────────────────────────
# Chart Generation
# ─────────────────────────────────────────────────────────────

def generate_class_distribution_chart(
    per_class_total: dict,
    output_path: str = config.CLASS_DIST_CHART,
) -> bool:
    """
    Generate a horizontal bar chart of class distribution.
    Saved to output_path. Returns True on success.
    """
    if not HAS_MATPLOTLIB:
        log.warning("matplotlib not available — skipping chart generation.")
        return False

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    labels  = list(per_class_total.keys())
    counts  = list(per_class_total.values())
    max_cnt = max(counts) if counts else 1

    # Color gradient: green (balanced) → orange (moderate) → red (very small/very large)
    colors = []
    for c in counts:
        ratio = c / max_cnt
        if ratio >= 0.7:
            colors.append("#4CAF50")   # green — well represented
        elif ratio >= 0.4:
            colors.append("#FF9800")   # orange — moderate
        else:
            colors.append("#F44336")   # red — underrepresented

    fig, ax = plt.subplots(figsize=(12, max(6, len(labels) * 0.7)))
    bars = ax.barh(labels, counts, color=colors, edgecolor="white", linewidth=0.5)

    # Value labels on bars
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + max_cnt * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{count:,}", va="center", ha="left", fontsize=9, color="#333333")

    ax.set_xlabel("Number of Images", fontsize=11)
    ax.set_title("Dataset Class Distribution", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlim(0, max_cnt * 1.15)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_patches = [
        mpatches.Patch(color="#4CAF50", label="Well represented (≥70% of max)"),
        mpatches.Patch(color="#FF9800", label="Moderate (40–70% of max)"),
        mpatches.Patch(color="#F44336", label="Underrepresented (<40% of max)"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Chart saved → {output_path}")
    return True


# ─────────────────────────────────────────────────────────────
# Report Writers
# ─────────────────────────────────────────────────────────────

def write_dataset_report_json(
    stats: dict,
    class_weights: dict,
    duplicate_summary: Optional[dict] = None,
    invalid_summary: Optional[dict] = None,
    sources: Optional[list] = None,
) -> None:
    """Write dataset_report.json with all statistics."""
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    report = {
        "generated_at":     datetime.utcnow().isoformat() + "Z",
        "sources":          sources or [],
        "statistics":       stats,
        "class_weights":    class_weights,
        "duplicates":       duplicate_summary or {},
        "invalid_images":   invalid_summary or {},
    }
    with open(config.DATASET_REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"JSON report saved → {config.DATASET_REPORT_JSON}")


def write_dataset_report_md(
    stats: dict,
    class_weights: dict,
    sources: Optional[list] = None,
    duplicate_summary: Optional[dict] = None,
    invalid_summary: Optional[dict] = None,
) -> None:
    """Write dataset_report.md in human-readable Markdown format."""
    os.makedirs(config.REPORTS_DIR, exist_ok=True)

    lines = [
        "# SkinGuard AI — Dataset Report",
        f"\n**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "---",
        "",
        "## Dataset Sources",
        "",
    ]
    for src in (sources or []):
        lines.append(f"- `{src}`")

    lines += [
        "",
        "---",
        "",
        "## Class Distribution",
        "",
        f"| Class | Train | Validation | Test | **Total** |",
        f"|---|---:|---:|---:|---:|",
    ]

    train_counts = stats["per_split"].get("train", {})
    val_counts   = stats["per_split"].get("validation", {})
    test_counts  = stats["per_split"].get("test", {})
    total_counts = stats["per_class_total"]

    for cls in sorted(total_counts.keys()):
        tr  = train_counts.get(cls, 0)
        val = val_counts.get(cls, 0)
        te  = test_counts.get(cls, 0)
        tot = total_counts.get(cls, 0)
        lines.append(f"| `{cls}` | {tr:,} | {val:,} | {te:,} | **{tot:,}** |")

    lines += [
        "",
        f"**Total images:** {stats['total_images']:,}",
        f"**Classes:** {stats['num_classes']}",
        f"**Largest class:** `{stats['largest_class']}` ({stats['largest_count']:,} images)",
        f"**Smallest class:** `{stats['smallest_class']}` ({stats['smallest_count']:,} images)",
        f"**Imbalance ratio:** {stats['imbalance_ratio']}×",
        "",
        "---",
        "",
        "## Class Weights (for CrossEntropyLoss)",
        "",
        "| Class | Raw Weight | Normalized |",
        "|---|---:|---:|",
    ]

    raw_w  = class_weights.get("raw_weights", {})
    norm_w = class_weights.get("normalized_weights", {})
    for cls in sorted(raw_w.keys()):
        lines.append(f"| `{cls}` | {raw_w[cls]} | {norm_w.get(cls, '')} |")

    if duplicate_summary:
        lines += [
            "",
            "---",
            "",
            "## Duplicate Summary",
            "",
            f"- **Exact duplicates found:** {duplicate_summary.get('exact_duplicate_groups', 0)} groups "
            f"({duplicate_summary.get('exact_duplicates_moved', 0)} files moved)",
            f"- **Near-duplicates found:** {duplicate_summary.get('near_duplicate_groups', 0)} groups "
            f"({duplicate_summary.get('near_duplicates_moved', 0)} files moved)",
            f"- Location: `datasets/duplicates/`",
        ]

    if invalid_summary:
        lines += [
            "",
            "---",
            "",
            "## Invalid Images Summary",
            "",
            f"- **Total invalid:** {invalid_summary.get('total_invalid', 0)}",
            f"- Location: `datasets/invalid_images/`",
        ]

    lines += [
        "",
        "---",
        "",
        "## Notes",
        "",
        "- Class weights are pre-computed for use with `torch.nn.CrossEntropyLoss(weight=...)`.",
        "- Imbalance is handled automatically during training via weighted loss.",
        "- Original dataset is **untouched**.",
    ]

    with open(config.DATASET_REPORT_MD, "w") as f:
        f.write("\n".join(lines) + "\n")
    log.info(f"Markdown report saved → {config.DATASET_REPORT_MD}")


def write_quality_report(quality_stats: dict) -> None:
    """Write quality_report.json."""
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    with open(config.QUALITY_REPORT_JSON, "w") as f:
        json.dump({"generated_at": datetime.utcnow().isoformat() + "Z",
                   "quality": quality_stats}, f, indent=2)
    log.info(f"Quality report saved → {config.QUALITY_REPORT_JSON}")


def write_duplicate_report(duplicate_groups: list) -> None:
    """Write duplicate_report.json."""
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    report = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "total_groups":  len(duplicate_groups),
        "groups":        duplicate_groups[:500],  # cap for readability
    }
    with open(config.DUPLICATE_REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    log.info(f"Duplicate report saved → {config.DUPLICATE_REPORT_JSON}")


# ─────────────────────────────────────────────────────────────
# CLI — standalone report regeneration
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info("Regenerating reports from existing clean/ split…")

    if not os.path.isdir(config.CLEAN_DIR):
        log.error(f"Clean directory not found: {config.CLEAN_DIR}")
        log.error("Run dataset_manager.py first.")
        sys.exit(1)

    stats = compute_dataset_stats(config.CLEAN_DIR)
    if not stats["per_class_total"]:
        log.error("No classes found in clean/ directory.")
        sys.exit(1)

    class_weights = compute_class_weights(stats["per_class_total"])
    quality_stats = analyse_image_quality(config.CLEAN_DIR)

    write_dataset_report_json(stats, class_weights)
    write_dataset_report_md(stats, class_weights)
    write_quality_report(quality_stats)
    generate_class_distribution_chart(stats["per_class_total"])

    log.info("\nReport generation complete.")
    log.info(f"  Total images:    {stats['total_images']:,}")
    log.info(f"  Classes:         {stats['num_classes']}")
    log.info(f"  Imbalance ratio: {stats['imbalance_ratio']}×")
