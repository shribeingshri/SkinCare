"""
dataset_manager.py — Dataset Management Pipeline Orchestrator
==============================================================
Phase 1A: Discovers, verifies, deduplicates, cleans, and splits
datasets from any local source into a standardized training structure.

Primary source: /Users/shriii/Desktop/IMG_CLASSES/
Future sources: place any dataset folder inside server/ml/datasets/raw/
                and re-run this script — it will auto-discover it.

The original dataset is NEVER modified or deleted.

Usage:
    # Process primary IMG_CLASSES source (default)
    python3 dataset_manager.py

    # Add a custom additional source
    python3 dataset_manager.py --source /path/to/HAM10000 --name HAM10000

    # Only run verification (no copy)
    python3 dataset_manager.py --verify-only

    # Only regenerate reports (dataset already prepared)
    python3 dataset_manager.py --report-only

    # Show dataset statistics without doing anything
    python3 dataset_manager.py --stats
"""

import os
import sys
import json
import shutil
import hashlib
import random
import logging
import argparse
from datetime import datetime
from typing import Optional

import numpy as np
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from label_map import map_folder_to_label, build_mapping_report, STANDARD_LABELS
from utils import (
    get_logger, image_perceptual_hash, file_hash,
    compute_brightness, compute_blur_variance_simple, save_json, set_seed
)
from reports import (
    compute_dataset_stats, compute_class_weights, analyse_image_quality,
    write_dataset_report_json, write_dataset_report_md,
    write_quality_report, write_duplicate_report,
    generate_class_distribution_chart
)

log = get_logger("dataset_manager")


# ─────────────────────────────────────────────────────────────
# File System Setup
# ─────────────────────────────────────────────────────────────

def setup_directories() -> None:
    """Create all required output directories if they don't exist."""
    dirs = [
        config.DATASETS_ROOT,
        config.RAW_DIR,
        config.CLEAN_DIR,
        config.DUPES_DIR,
        config.INVALID_DIR,
        config.REPORTS_DIR,
        config.LOGS_DIR,
    ]
    for split in ["train", "validation", "test"]:
        for label in config.STANDARD_LABELS:
            dirs.append(os.path.join(config.CLEAN_DIR, split, label))
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def setup_file_logger() -> None:
    """Add a file handler to the root logger so everything goes to dataset.log."""
    os.makedirs(config.LOGS_DIR, exist_ok=True)
    file_handler = logging.FileHandler(config.DATASET_LOG_PATH, mode="a", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logging.getLogger().addHandler(file_handler)


# ─────────────────────────────────────────────────────────────
# Source Discovery
# ─────────────────────────────────────────────────────────────

def discover_sources() -> list:
    """
    Return a list of (source_path, dataset_name) tuples to process.

    Discovery order:
    1. Primary: config.IMG_CLASSES_SOURCE
    2. Additional: config.ADDITIONAL_SOURCES
    3. Auto-discover: any folder directly inside config.RAW_DIR
    """
    sources = []

    # Primary source
    if os.path.isdir(config.IMG_CLASSES_SOURCE):
        sources.append((config.IMG_CLASSES_SOURCE, "IMG_CLASSES"))
    else:
        log.warning(f"Primary source not found: {config.IMG_CLASSES_SOURCE}")

    # Additional configured sources
    for src_path in config.ADDITIONAL_SOURCES:
        if os.path.isdir(src_path):
            name = os.path.basename(src_path.rstrip("/"))
            sources.append((src_path, name))
        else:
            log.warning(f"Additional source not found: {src_path}")

    # Auto-discover from RAW_DIR
    if os.path.isdir(config.RAW_DIR):
        for entry in os.listdir(config.RAW_DIR):
            entry_path = os.path.join(config.RAW_DIR, entry)
            if os.path.isdir(entry_path) and not entry.startswith("."):
                # Avoid re-adding IMG_CLASSES if it was symlinked here
                if entry_path not in [s[0] for s in sources]:
                    sources.append((entry_path, entry))

    log.info(f"Discovered {len(sources)} source(s):")
    for path, name in sources:
        log.info(f"  [{name}] {path}")

    return sources


def discover_class_folders(source_path: str, dataset_name: str) -> list:
    """
    Scan a source directory for class sub-folders.

    Returns:
        list of (raw_folder_name, standard_label, full_path)
        Folders that cannot be mapped are logged as warnings and skipped.
    """
    results = []
    folder_names = sorted([
        d for d in os.listdir(source_path)
        if os.path.isdir(os.path.join(source_path, d)) and not d.startswith(".")
    ])

    mapping = build_mapping_report(folder_names)
    if mapping["unmapped"]:
        log.warning(f"[{dataset_name}] Unmapped folders (will be skipped): "
                    f"{mapping['unmapped']}")

    for raw_name, labels in mapping["mapped"].items():
        full_path = os.path.join(source_path, raw_name)
        label     = labels[0] if isinstance(labels, list) else labels
        # If multiple raw folders map to the same label, we keep them all
        results.append((raw_name, label, full_path))

    # Handle case where mapping["mapped"] has standard_label as key
    # (build_mapping_report returns {standard_label: [raw_names]})
    results = []
    for standard_label, raw_names_list in mapping["mapped"].items():
        for raw_name in raw_names_list:
            full_path = os.path.join(source_path, raw_name)
            if os.path.isdir(full_path):
                results.append((raw_name, standard_label, full_path))
                log.info(f"  [{dataset_name}] '{raw_name}' → {standard_label}")

    return results


# ─────────────────────────────────────────────────────────────
# Image Verification
# ─────────────────────────────────────────────────────────────

def verify_image(fpath: str) -> tuple:
    """
    Verify that an image file is readable and valid.

    Returns:
        (True, img, (width, height)) on success.
        (False, None, reason_str) on failure.
    """
    if os.path.getsize(fpath) == 0:
        return False, None, "empty_file"

    try:
        img = Image.open(fpath)
        img.verify()                # Detects corruption (closes file)
    except (UnidentifiedImageError, Exception) as e:
        return False, None, f"unreadable ({e})"

    try:
        img = Image.open(fpath)    # Re-open after verify()
        img_rgb = img.convert("RGB")
        w, h = img_rgb.size
        if w < 1 or h < 1:
            return False, None, "zero_dimension"
        return True, img_rgb, (w, h)
    except Exception as e:
        return False, None, f"rgb_conversion_failed ({e})"


# ─────────────────────────────────────────────────────────────
# Inventory Builder
# ─────────────────────────────────────────────────────────────

def build_inventory(sources: list) -> dict:
    """
    Phase 1: Scan all source class folders and collect valid image paths.

    Returns:
        {
          standard_label: [
              {
                "path": str,
                "dataset": str,
                "original_stem": str,
                "sha256": str,
                "phash": str,
                "dims": (w, h),
              },
              ...
          ]
        }

    Side effects:
        - Moves invalid images to config.INVALID_DIR
        - Logs all actions to dataset.log
    """
    log.info("=" * 60)
    log.info("Phase 1 — Building inventory (verify + hash)")
    log.info("=" * 60)

    inventory: dict = {label: [] for label in config.STANDARD_LABELS}
    invalid_summary = {"total_invalid": 0, "by_dataset": {}}

    for source_path, dataset_name in sources:
        log.info(f"\nProcessing dataset: [{dataset_name}] {source_path}")

        class_folders = discover_class_folders(source_path, dataset_name)
        if not class_folders:
            log.warning(f"  No mappable class folders found in {source_path}")
            continue

        dataset_invalid = 0

        for raw_name, standard_label, class_path in class_folders:
            files = [
                f for f in os.listdir(class_path)
                if os.path.splitext(f)[1].lower() in config.SUPPORTED_EXTENSIONS
            ]
            log.info(f"  {raw_name!r} → {standard_label} | {len(files)} files")

            valid_count   = 0
            invalid_count = 0

            for i, fname in enumerate(files):
                fpath = os.path.join(class_path, fname)
                ok, img, info = verify_image(fpath)

                if not ok:
                    # Move to invalid_images/dataset_name/label/
                    dest_dir = os.path.join(config.INVALID_DIR, dataset_name, standard_label)
                    os.makedirs(dest_dir, exist_ok=True)
                    try:
                        shutil.copy2(fpath, os.path.join(dest_dir, fname))
                    except Exception:
                        pass
                    log.debug(f"    INVALID {fname}: {info}")
                    invalid_count += 1
                    dataset_invalid += 1
                    continue

                # Compute hashes (img is already a valid RGB PIL image)
                try:
                    sha256 = file_hash(fpath)
                    phash  = image_perceptual_hash(img)
                except Exception as e:
                    log.debug(f"    HASH_FAIL {fname}: {e}")
                    invalid_count += 1
                    continue

                w, h = info
                stem = os.path.splitext(fname)[0]

                inventory[standard_label].append({
                    "path":          fpath,
                    "dataset":       dataset_name,
                    "original_stem": stem,
                    "sha256":        sha256,
                    "phash":         phash,
                    "dims":          (w, h),
                })
                valid_count += 1

                if (valid_count + invalid_count) % 500 == 0:
                    log.info(f"    Progress: {valid_count + invalid_count}/{len(files)}")

            log.info(f"    ✓ Valid: {valid_count} | ✗ Invalid: {invalid_count}")

        invalid_summary["by_dataset"][dataset_name] = dataset_invalid
        invalid_summary["total_invalid"] += dataset_invalid

    log.info(f"\nInventory complete.")
    for label, items in inventory.items():
        log.info(f"  {label:<30}: {len(items)} valid images")

    return inventory, invalid_summary


# ─────────────────────────────────────────────────────────────
# Duplicate Detection
# ─────────────────────────────────────────────────────────────

def _hamming_distance(h1: str, h2: str) -> int:
    """Compute Hamming distance between two binary string hashes."""
    return sum(c1 != c2 for c1, c2 in zip(h1, h2))


def deduplicate_inventory(inventory: dict) -> tuple:
    """
    Phase 2: Detect and remove duplicates within each class.

    Strategy:
    - Exact duplicates: same SHA256
    - Near-duplicates: pHash Hamming distance ≤ DUPLICATE_HASH_THRESHOLD

    For each duplicate group, keep the image with the largest dimensions.
    Move the rest to config.DUPES_DIR.

    Returns:
        (clean_inventory, duplicate_summary)
        clean_inventory: inventory with duplicates removed
        duplicate_summary: stats about what was found
    """
    log.info("\n" + "=" * 60)
    log.info("Phase 2 — Duplicate detection")
    log.info(f"  Exact: SHA256 | Near-duplicate: pHash hamming ≤ {config.DUPLICATE_HASH_THRESHOLD}")
    log.info("=" * 60)

    clean_inventory: dict = {}
    all_duplicate_groups: list = []
    total_exact_groups  = 0
    total_near_groups   = 0
    total_moved         = 0

    for label, items in inventory.items():
        log.info(f"\nDeduplicating: {label} ({len(items)} images)")

        # ── Step 1: Exact duplicates (SHA256) ───────────────
        sha_seen:   dict = {}   # sha256 → index of first seen item
        exact_groups: list = []

        for i, item in enumerate(items):
            h = item["sha256"]
            if h in sha_seen:
                exact_groups.append((sha_seen[h], i))
            else:
                sha_seen[h] = i

        # Mark exact duplicates
        exact_dup_indices: set = set()
        for orig_idx, dup_idx in exact_groups:
            exact_dup_indices.add(dup_idx)
            all_duplicate_groups.append({
                "type":      "exact",
                "class":     label,
                "kept":      items[orig_idx]["path"],
                "duplicate": items[dup_idx]["path"],
            })

        if exact_groups:
            log.info(f"  Exact duplicates: {len(exact_dup_indices)} copies in "
                     f"{len(exact_groups)} groups")
        total_exact_groups += len(exact_groups)

        # ── Step 2: Near-duplicates (pHash Hamming) ─────────
        # Work only on non-exact-duplicate items
        remaining_items = [
            (i, item) for i, item in enumerate(items)
            if i not in exact_dup_indices
        ]

        near_dup_indices: set = set()
        representatives: list = []  # list of (idx, phash)

        for i, item in remaining_items:
            phash = item["phash"]
            is_dup = False
            for rep_idx, rep_hash in representatives:
                if _hamming_distance(phash, rep_hash) <= config.DUPLICATE_HASH_THRESHOLD:
                    # Near-duplicate: keep larger image
                    orig_dims = items[rep_idx]["dims"]
                    curr_dims = item["dims"]
                    orig_area = orig_dims[0] * orig_dims[1]
                    curr_area = curr_dims[0] * curr_dims[1]

                    if curr_area > orig_area:
                        # Current is better — replace representative
                        near_dup_indices.add(rep_idx)
                        representatives.remove((rep_idx, rep_hash))
                        representatives.append((i, phash))
                        all_duplicate_groups.append({
                            "type":      "near",
                            "class":     label,
                            "kept":      item["path"],
                            "duplicate": items[rep_idx]["path"],
                            "hamming":   _hamming_distance(phash, rep_hash),
                        })
                    else:
                        near_dup_indices.add(i)
                        all_duplicate_groups.append({
                            "type":      "near",
                            "class":     label,
                            "kept":      items[rep_idx]["path"],
                            "duplicate": item["path"],
                            "hamming":   _hamming_distance(phash, rep_hash),
                        })
                    is_dup = True
                    break
            if not is_dup:
                representatives.append((i, phash))

        if near_dup_indices:
            log.info(f"  Near-duplicates: {len(near_dup_indices)} images flagged")
        total_near_groups += len(near_dup_indices)

        # ── Step 3: Move duplicates out ──────────────────────
        all_dup_indices = exact_dup_indices | near_dup_indices
        for idx in all_dup_indices:
            dup_item = items[idx]
            src = dup_item["path"]
            dest_dir = os.path.join(config.DUPES_DIR, label)
            os.makedirs(dest_dir, exist_ok=True)
            dest = os.path.join(dest_dir, os.path.basename(src))
            try:
                shutil.copy2(src, dest)
                total_moved += 1
            except Exception as e:
                log.debug(f"    Could not copy duplicate {src}: {e}")

        # ── Step 4: Build clean list ─────────────────────────
        clean_items = [item for i, item in enumerate(items) if i not in all_dup_indices]
        clean_inventory[label] = clean_items
        log.info(f"  Clean: {len(clean_items)} images "
                 f"(removed {len(all_dup_indices)} duplicates)")

    duplicate_summary = {
        "exact_duplicate_groups": total_exact_groups,
        "near_duplicate_groups":  total_near_groups,
        "exact_duplicates_moved": sum(1 for g in all_duplicate_groups if g["type"] == "exact"),
        "near_duplicates_moved":  sum(1 for g in all_duplicate_groups if g["type"] == "near"),
        "total_duplicates_moved": total_moved,
    }
    return clean_inventory, duplicate_summary, all_duplicate_groups


# ─────────────────────────────────────────────────────────────
# Train / Validation / Test Split & Copy
# ─────────────────────────────────────────────────────────────

def split_and_copy(clean_inventory: dict) -> dict:
    """
    Phase 3: Shuffle each class, split 70/15/15, copy to clean/train, validation, test.

    Images are copied (not moved). Original source is never touched.
    File names: {dataset}_{original_stem}.jpg  (guarantees uniqueness across datasets)

    Returns:
        {label: {"train": count, "validation": count, "test": count}}
    """
    log.info("\n" + "=" * 60)
    log.info("Phase 3 — Splitting & copying to clean/ structure")
    log.info(f"  Ratios: train={config.SPLIT_TRAIN} | val={config.SPLIT_VAL} | "
             f"test={config.SPLIT_TEST}")
    log.info("=" * 60)

    set_seed(config.RANDOM_SEED)
    split_counts = {}
    total_copied = 0

    for label in config.STANDARD_LABELS:
        items = clean_inventory.get(label, [])
        if not items:
            log.warning(f"  {label}: NO IMAGES — folder will be empty")
            split_counts[label] = {"train": 0, "validation": 0, "test": 0}
            continue

        random.shuffle(items)

        n       = len(items)
        n_train = int(n * config.SPLIT_TRAIN)
        n_val   = int(n * config.SPLIT_VAL)
        # n_test = remainder

        splits_map = [
            ("train",      items[:n_train]),
            ("validation", items[n_train: n_train + n_val]),
            ("test",       items[n_train + n_val:]),
        ]

        counts = {}
        for split_name, split_items in splits_map:
            dest_dir = os.path.join(config.CLEAN_DIR, split_name, label)
            os.makedirs(dest_dir, exist_ok=True)

            copied = 0
            for item in split_items:
                src    = item["path"]
                stem   = f"{item['dataset']}_{item['original_stem']}"
                ext    = os.path.splitext(src)[1].lower() or ".jpg"
                dest   = os.path.join(dest_dir, f"{stem}{ext}")
                # Handle filename collisions
                if os.path.exists(dest):
                    base = os.path.splitext(os.path.basename(dest))[0]
                    dest = os.path.join(dest_dir, f"{base}_{copied}{ext}")
                try:
                    shutil.copy2(src, dest)
                    copied += 1
                    total_copied += 1
                except Exception as e:
                    log.debug(f"    Copy failed: {src} → {e}")

            counts[split_name] = copied

        split_counts[label] = counts
        log.info(
            f"  {label:<30}: train={counts['train']:>5} | "
            f"val={counts['validation']:>4} | test={counts['test']:>4}"
        )

        if total_copied % 2000 == 0 and total_copied > 0:
            log.info(f"  … {total_copied} images copied so far")

    log.info(f"\nSplit complete. Total copied: {total_copied:,}")
    return split_counts


# ─────────────────────────────────────────────────────────────
# classes.json Generator
# ─────────────────────────────────────────────────────────────

def generate_classes_json(stats: dict, class_weights: dict) -> None:
    """
    Generate classes.json from actual classes present in the clean/ split.
    Includes class weights and WeightedRandomSampler values.

    This file is loaded by predict.py and training.py.
    """
    per_class_total = stats["per_class_total"]
    classes_ordered = sorted(per_class_total.keys())
    class_to_idx    = {cls: i for i, cls in enumerate(classes_ordered)}
    idx_to_class    = {i: cls for cls, i in class_to_idx.items()}
    raw_weights     = class_weights.get("raw_weights", {})
    norm_weights    = class_weights.get("normalized_weights", {})

    # WeightedRandomSampler: weight per class (used to build per-sample weights)
    sampler_weights = {
        cls: round(1.0 / max(per_class_total.get(cls, 1), 1), 8)
        for cls in classes_ordered
    }

    payload = {
        "class_to_idx":          class_to_idx,
        "idx_to_class":          idx_to_class,
        "num_classes":           len(classes_ordered),
        "classes_ordered":       classes_ordered,
        "class_weights":         raw_weights,
        "class_weights_norm":    norm_weights,
        "sampler_weights":       sampler_weights,
        "generated_at":          datetime.utcnow().isoformat() + "Z",
    }

    with open(config.CLASSES_JSON_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    log.info(f"\nclasses.json saved → {config.CLASSES_JSON_PATH}")
    log.info("Class index mapping:")
    for cls in classes_ordered:
        idx = class_to_idx[cls]
        log.info(f"  {idx} → {cls:<30} (weight: {raw_weights.get(cls, '?')})")


# ─────────────────────────────────────────────────────────────
# Final Verification
# ─────────────────────────────────────────────────────────────

def run_final_verification() -> bool:
    """Verify all expected outputs exist and are non-empty."""
    log.info("\n" + "=" * 60)
    log.info("Final Verification")
    log.info("=" * 60)

    checks = []

    # classes.json
    checks.append(("classes.json exists", os.path.exists(config.CLASSES_JSON_PATH)))

    # All 10 class folders exist in each split
    for split in ["train", "validation", "test"]:
        for label in config.STANDARD_LABELS:
            d = os.path.join(config.CLEAN_DIR, split, label)
            n = len(os.listdir(d)) if os.path.isdir(d) else 0
            checks.append((f"{split}/{label} has images", n > 0))

    # Reports
    checks.append(("dataset_report.json", os.path.exists(config.DATASET_REPORT_JSON)))
    checks.append(("dataset_report.md",   os.path.exists(config.DATASET_REPORT_MD)))

    # Original untouched
    original_count = sum(
        len(os.listdir(os.path.join(config.IMG_CLASSES_SOURCE, d)))
        for d in os.listdir(config.IMG_CLASSES_SOURCE)
        if os.path.isdir(os.path.join(config.IMG_CLASSES_SOURCE, d))
    ) if os.path.isdir(config.IMG_CLASSES_SOURCE) else -1
    checks.append(("Original IMG_CLASSES is accessible", original_count > 0))

    all_passed = True
    for name, passed in checks:
        status = "✓" if passed else "✗"
        if not passed:
            all_passed = False
            log.warning(f"  {status} FAIL: {name}")
        else:
            log.info(f"  {status} PASS: {name}")

    return all_passed


# ─────────────────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────────────────

def run_pipeline(
    extra_source: Optional[str] = None,
    extra_name: Optional[str]   = None,
    verify_only: bool = False,
    report_only: bool = False,
    stats_only:  bool = False,
) -> None:
    started_at = datetime.utcnow()
    log.info("\n" + "█" * 60)
    log.info("  SkinGuard AI — Dataset Manager  (Phase 1A)")
    log.info(f"  Started: {started_at.strftime('%Y-%m-%d %H:%M UTC')}")
    log.info("█" * 60)

    # Add extra source if provided
    if extra_source:
        config.ADDITIONAL_SOURCES.append(extra_source)

    # ── Setup ──────────────────────────────────────────────────
    setup_directories()
    setup_file_logger()

    sources = discover_sources()
    if extra_source and extra_name:
        # If already added via config, avoid double-adding
        if (extra_source, extra_name) not in sources:
            sources.append((extra_source, extra_name))

    if not sources:
        log.error("No dataset sources found. "
                  "Place datasets in server/ml/datasets/raw/ or set IMG_CLASSES_SOURCE.")
        sys.exit(1)

    # ── Report-only mode ───────────────────────────────────────
    if report_only:
        log.info("Report-only mode: regenerating from existing clean/ split.")
        stats         = compute_dataset_stats(config.CLEAN_DIR)
        class_weights = compute_class_weights(stats["per_class_total"])
        quality       = analyse_image_quality(config.CLEAN_DIR)
        write_dataset_report_json(stats, class_weights, sources=[s[0] for s in sources])
        write_dataset_report_md(stats, class_weights, sources=[s[0] for s in sources])
        write_quality_report(quality)
        generate_class_distribution_chart(stats["per_class_total"])
        log.info("Reports regenerated.")
        return

    # ── Stats-only mode ────────────────────────────────────────
    if stats_only:
        log.info("Stats-only mode: counting images in clean/ split.")
        stats = compute_dataset_stats(config.CLEAN_DIR)
        log.info(f"\nTotal: {stats['total_images']:,} | Classes: {stats['num_classes']}")
        for cls, n in sorted(stats["per_class_total"].items()):
            log.info(f"  {cls:<30}: {n:>6}")
        return

    # ── Phase 1: Inventory (verify + hash) ────────────────────
    inventory, invalid_summary = build_inventory(sources)

    if verify_only:
        log.info("\nVerify-only mode. Stopping before copy/split.")
        log.info(f"Invalid images: {invalid_summary['total_invalid']}")
        return

    # ── Phase 2: Deduplication ────────────────────────────────
    clean_inventory, dup_summary, dup_groups = deduplicate_inventory(inventory)
    write_duplicate_report(dup_groups)

    # ── Phase 3: Split & Copy ─────────────────────────────────
    split_counts = split_and_copy(clean_inventory)

    # ── Phase 4: Statistics & Reports ────────────────────────
    log.info("\n" + "=" * 60)
    log.info("Phase 4 — Generating reports")
    log.info("=" * 60)

    stats         = compute_dataset_stats(config.CLEAN_DIR)
    class_weights = compute_class_weights(stats["per_class_total"])
    quality       = analyse_image_quality(config.CLEAN_DIR, sample_limit=100)

    write_dataset_report_json(
        stats, class_weights,
        duplicate_summary=dup_summary,
        invalid_summary=invalid_summary,
        sources=[s[0] for s in sources],
    )
    write_dataset_report_md(
        stats, class_weights,
        sources=[s[0] for s in sources],
        duplicate_summary=dup_summary,
        invalid_summary=invalid_summary,
    )
    write_quality_report(quality)
    generate_class_distribution_chart(stats["per_class_total"])

    # ── Phase 5: classes.json ─────────────────────────────────
    generate_classes_json(stats, class_weights)

    # ── Phase 6: Final Verification ──────────────────────────
    passed = run_final_verification()

    # ── Summary ───────────────────────────────────────────────
    elapsed = (datetime.utcnow() - started_at).total_seconds()
    log.info("\n" + "█" * 60)
    log.info("  PIPELINE COMPLETE")
    log.info(f"  Time elapsed:    {int(elapsed // 60)}m {int(elapsed % 60)}s")
    log.info(f"  Total images:    {stats['total_images']:,}")
    log.info(f"  Classes:         {stats['num_classes']}")
    log.info(f"  Duplicates moved:{dup_summary['total_duplicates_moved']:,}")
    log.info(f"  Invalid moved:   {invalid_summary['total_invalid']:,}")
    log.info(f"  Imbalance ratio: {stats['imbalance_ratio']}×")
    log.info(f"  Ready to train:  {'YES ✓' if passed else 'NO — see warnings above'}")
    log.info("█" * 60)

    if not passed:
        log.warning("Some verification checks failed. Review the log above.")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SkinGuard AI — Dataset Manager (Phase 1A)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 dataset_manager.py                         # full pipeline
  python3 dataset_manager.py --verify-only           # only check images
  python3 dataset_manager.py --report-only           # regenerate reports
  python3 dataset_manager.py --stats                 # show current counts
  python3 dataset_manager.py --source /path/to/HAM10000 --name HAM10000
        """,
    )
    parser.add_argument("--source",      type=str, help="Path to an additional dataset source")
    parser.add_argument("--name",        type=str, help="Name for the additional source")
    parser.add_argument("--verify-only", action="store_true", help="Only run verification, no copy")
    parser.add_argument("--report-only", action="store_true", help="Only regenerate reports")
    parser.add_argument("--stats",       action="store_true", help="Print current dataset stats")
    args = parser.parse_args()

    run_pipeline(
        extra_source = args.source,
        extra_name   = args.name,
        verify_only  = args.verify_only,
        report_only  = args.report_only,
        stats_only   = args.stats,
    )
