"""
evaluation.py — Model Evaluation & Report Generator
===================================================
Evaluates trained checkpoints on the held-out test split:
  - Top-1 and Top-3 accuracy
  - Per-class precision, recall, specificity, F1-score, support
  - Macro and weighted averages
  - Low-recall class identification (< 0.70)
  - Confusion matrix (JSON + PNG heatmap)
  - Saves model_metadata.json, classification_report.txt, per_class_accuracy.json
"""

import os
import sys
import json
import time
import logging
import argparse
import subprocess
import hashlib
import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils import get_device, load_classes, save_json
from augmentation import get_val_transform
from model import load_checkpoint_model


def _get_eval_logger():
    logger = logging.getLogger("evaluation")
    if not logger.handlers:
        os.makedirs(config.LOGS_DIR, exist_ok=True)
        fh = logging.FileHandler(config.EVALUATION_LOG_PATH)
        ch = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        fh.setFormatter(fmt)
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    logger.setLevel(logging.INFO)
    return logger


log = _get_eval_logger()


def run_evaluation(
    model: torch.nn.Module,
    test_loader: DataLoader,
    idx_to_class: dict,
    device: torch.device,
    save: bool = True,
    backbone_name: str = config.BACKBONE,
) -> dict:
    """Run full evaluation on test_loader and optionally save reports."""
    t_start = time.time()
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    num_classes = len(idx_to_class)

    top1_accuracy = float(np.mean(all_preds == all_labels) * 100.0)

    top3_correct = sum(
        1 for i, true_lbl in enumerate(all_labels)
        if true_lbl in np.argsort(all_probs[i])[-3:]
    )
    top3_accuracy = float(top3_correct / len(all_labels) * 100.0)

    class_metrics = {}
    low_recall_classes = []
    for c_idx in range(num_classes):
        cls_name = idx_to_class[c_idx]
        tp = int(np.sum((all_preds == c_idx) & (all_labels == c_idx)))
        fp = int(np.sum((all_preds == c_idx) & (all_labels != c_idx)))
        fn = int(np.sum((all_preds != c_idx) & (all_labels == c_idx)))
        tn = int(np.sum((all_preds != c_idx) & (all_labels != c_idx)))

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        specificity = tn / (tn + fp + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        support = int(np.sum(all_labels == c_idx))

        if recall < 0.70:
            low_recall_classes.append({"class": cls_name, "recall": round(recall, 4), "support": support})

        class_metrics[cls_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "specificity": round(specificity, 4),
            "f1_score": round(f1, 4),
            "support": support,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }

    macro_precision = float(np.mean([m["precision"] for m in class_metrics.values()]))
    macro_recall = float(np.mean([m["recall"] for m in class_metrics.values()]))
    macro_f1 = float(np.mean([m["f1_score"] for m in class_metrics.values()]))
    total_support = sum(m["support"] for m in class_metrics.values())
    weighted_f1 = float(sum(m["f1_score"] * m["support"] for m in class_metrics.values()) / (total_support + 1e-8))

    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t, p] += 1

    per_class_accuracy = {}
    for c_idx in range(num_classes):
        cls_mask = all_labels == c_idx
        per_class_accuracy[idx_to_class[c_idx]] = (
            round(float(np.mean(all_preds[cls_mask] == c_idx) * 100.0), 2)
            if cls_mask.sum() > 0 else None
        )

    misclassified = []
    for i, (true_lbl, pred_lbl) in enumerate(zip(all_labels, all_preds)):
        if true_lbl != pred_lbl:
            misclassified.append({
                "index": i,
                "true": idx_to_class[int(true_lbl)],
                "predicted": idx_to_class[int(pred_lbl)],
                "confidence": round(float(all_probs[i][int(pred_lbl)]), 4),
            })

    elapsed = time.time() - t_start

    log.info("\n" + "=" * 68)
    log.info("                     TEST EVALUATION REPORT")
    log.info("=" * 68)
    log.info(f"Backbone:               {backbone_name}")
    log.info(f"Overall Top-1 Accuracy: {top1_accuracy:.2f}%")
    log.info(f"Overall Top-3 Accuracy: {top3_accuracy:.2f}%")
    log.info(f"Macro F1-Score:         {macro_f1:.4f}")
    log.info(f"Weighted F1-Score:      {weighted_f1:.4f}")
    log.info(f"Macro Precision/Recall: {macro_precision:.4f} / {macro_recall:.4f}")
    log.info(f"Misclassified:          {len(misclassified)}/{len(all_labels)}")
    log.info("")
    log.info(f"{'Class':<25} {'Prec':>8} {'Recall':>8} {'Spec':>8} {'F1':>8} {'Supp':>7}")
    log.info("─" * 68)
    for cls_name, m in class_metrics.items():
        log.info(
            f"{cls_name:<25} {m['precision']:>8.4f} {m['recall']:>8.4f} "
            f"{m['specificity']:>8.4f} {m['f1_score']:>8.4f} {m['support']:>7}"
        )
    if low_recall_classes:
        log.info(f"Classes with recall < 0.70: {[c['class'] for c in low_recall_classes]}")
    log.info("=" * 68)

    git_hash = "n/a"
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        pass

    classes_ordered = [idx_to_class[i] for i in range(num_classes)]
    checksum = hashlib.md5(json.dumps(classes_ordered).encode()).hexdigest()[:12]

    report = {
        "model_architecture": backbone_name,
        "training_date": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_hash,
        "class_mapping_checksum": checksum,
        "dataset_version": checksum,
        "classes": classes_ordered,
        "class_to_idx": {v: k for k, v in idx_to_class.items()},
        "num_classes": num_classes,
        "overall_accuracy": round(top1_accuracy, 2),
        "top1_accuracy": round(top1_accuracy, 2),
        "top3_accuracy": round(top3_accuracy, 2),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "low_recall_classes": low_recall_classes,
        "per_class_accuracy": per_class_accuracy,
        "class_metrics": class_metrics,
        "confusion_matrix": cm.tolist(),
        "misclassified_count": len(misclassified),
        "misclassified_examples": misclassified[:20],
        "total_test_samples": int(len(all_labels)),
        "evaluation_time_s": round(elapsed, 2),
    }

    if save:
        save_json(report, config.MODEL_METADATA_PATH)
        os.makedirs(config.TRAINING_REPORTS_DIR, exist_ok=True)
        save_json(per_class_accuracy, config.PER_CLASS_ACCURACY_JSON)

        os.makedirs(config.MISCLASSIFIED_DIR, exist_ok=True)
        save_json(misclassified, os.path.join(config.MISCLASSIFIED_DIR, "misclassified_log.json"))

        _save_classification_report(
            class_metrics, top1_accuracy, top3_accuracy,
            macro_precision, macro_recall, macro_f1, weighted_f1, backbone_name
        )

        try:
            from reports_visual import plot_confusion_matrix
            plot_confusion_matrix(cm.tolist(), classes_ordered)
        except Exception as e:
            log.warning(f"Could not generate confusion matrix PNG: {e}")

    return report


def _save_classification_report(class_metrics, top1, top3, prec, rec, f1, wf1, backbone_name):
    lines = [
        "SkinCare AI — Classification Report",
        "=" * 72,
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Backbone:  {backbone_name}",
        "",
        f"Top-1 Accuracy:  {top1:.2f}%",
        f"Top-3 Accuracy:  {top3:.2f}%",
        f"Macro Precision: {prec:.4f}",
        f"Macro Recall:    {rec:.4f}",
        f"Macro F1:        {f1:.4f}",
        f"Weighted F1:     {wf1:.4f}",
        "",
        f"{'Class':<25} {'Precision':>10} {'Recall':>10} {'Spec':>10} {'F1':>10} {'Support':>8}",
        "─" * 76,
    ]
    for cls_name, m in class_metrics.items():
        lines.append(
            f"{cls_name:<25} {m['precision']:>10.4f} {m['recall']:>10.4f} "
            f"{m['specificity']:>10.4f} {m['f1_score']:>10.4f} {m['support']:>8}"
        )
    lines += ["", "=" * 72]
    os.makedirs(config.TRAINING_REPORTS_DIR, exist_ok=True)
    with open(config.CLASSIFICATION_REPORT_TXT, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SkinCare AI — Model Evaluator")
    parser.add_argument("--model", type=str, default=config.BEST_MODEL_PATH)
    args = parser.parse_args()

    if not os.path.exists(args.model):
        log.error(f"Model file not found: {args.model}")
        sys.exit(1)

    classes_data = load_classes()
    idx_to_class = {int(k): v for k, v in classes_data["idx_to_class"].items()}
    num_classes = classes_data["num_classes"]

    test_ds = datasets.ImageFolder(config.TEST_DIR, transform=get_val_transform())
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)

    device = get_device()
    model, ckpt_meta = load_checkpoint_model(args.model, device, expected_num_classes=num_classes)
    report = run_evaluation(
        model,
        test_loader,
        ckpt_meta["idx_to_class"] or idx_to_class,
        device,
        save=True,
        backbone_name=ckpt_meta["backbone"],
    )
    print(json.dumps({
        "backbone": report["model_architecture"],
        "top1_accuracy": report["top1_accuracy"],
        "top3_accuracy": report["top3_accuracy"],
        "macro_f1": report["macro_f1"],
        "low_recall_classes": report["low_recall_classes"],
    }, indent=2))
