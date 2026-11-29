"""
calibration.py — Temperature Scaling for Confidence Calibration
================================================================
Optimises a scalar temperature T on the validation split by minimising NLL
with L-BFGS while model weights remain frozen. Measures NLL and ECE before
and after calibration.
"""

import os
import sys
import json
import argparse
import time
import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils import get_device, load_classes, save_json
from augmentation import get_val_transform
from model import load_checkpoint_model


def _get_logger():
    logger = logging.getLogger("calibration")
    if not logger.handlers:
        os.makedirs(config.LOGS_DIR, exist_ok=True)
        fh = logging.FileHandler(config.TRAINING_LOG_PATH)
        ch = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        fh.setFormatter(fmt)
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    logger.setLevel(logging.INFO)
    return logger


log = _get_logger()


class TemperatureScaler(nn.Module):
    """Post-hoc scalar temperature scaling over validation logits."""
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * config.CALIBRATION_TEMP_DEFAULT)

    def _scale(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=0.25, max=10.0)

    def calibrate(self, val_loader: DataLoader, device: torch.device) -> tuple:
        self.model.eval()
        all_logits, all_labels = [], []

        log.info("Collecting validation logits for calibration...")
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                all_logits.append(self.model(inputs).cpu())
                all_labels.append(labels)

        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels)

        criterion = nn.CrossEntropyLoss()
        nll_before = float(criterion(all_logits, all_labels).item())

        optimizer = torch.optim.LBFGS([self.temperature], lr=0.02, max_iter=200)

        def eval_nll():
            optimizer.zero_grad()
            loss = criterion(self._scale(all_logits), all_labels)
            loss.backward()
            return loss

        optimizer.step(eval_nll)
        optimal_temp = float(self.temperature.clamp(min=0.25, max=10.0).item())
        nll_after = float(criterion(all_logits / optimal_temp, all_labels).item())

        probs_before = torch.softmax(all_logits, dim=1).numpy()
        probs_after = torch.softmax(all_logits / optimal_temp, dim=1).numpy()
        labels_np = all_labels.numpy()

        return optimal_temp, probs_before, probs_after, labels_np, nll_before, nll_after


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error across confidence bins."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(labels)
    max_probs = probs.max(axis=1)
    preds = probs.argmax(axis=1)

    for low, high in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (max_probs > low) & (max_probs <= high)
        if in_bin.sum() == 0:
            continue
        bin_acc = float((preds[in_bin] == labels[in_bin]).mean())
        bin_conf = float(max_probs[in_bin].mean())
        ece += (int(in_bin.sum()) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def run_calibration(model_path: str | None = None) -> dict:
    """Run temperature scaling calibration and write calibration_temperature.json."""
    if model_path is None:
        model_path = config.BEST_MODEL_PATH

    log.info("=" * 60)
    log.info("Temperature Scaling Calibration")
    log.info("=" * 60)

    if not os.path.exists(model_path):
        result = {"temperature": config.CALIBRATION_TEMP_DEFAULT, "skipped": True,
                  "reason": f"Model weights file not found: {model_path}"}
        save_json(result, config.CALIBRATION_JSON_PATH)
        return result

    try:
        classes_data = load_classes(config.CLASSES_JSON_PATH)
        num_classes = classes_data["num_classes"]
    except FileNotFoundError as e:
        result = {"temperature": config.CALIBRATION_TEMP_DEFAULT, "skipped": True, "reason": str(e)}
        save_json(result, config.CALIBRATION_JSON_PATH)
        return result

    if not os.path.isdir(config.VAL_DIR):
        result = {"temperature": config.CALIBRATION_TEMP_DEFAULT, "skipped": True,
                  "reason": f"Validation directory not found: {config.VAL_DIR}"}
        save_json(result, config.CALIBRATION_JSON_PATH)
        return result

    device = get_device()
    val_ds = datasets.ImageFolder(config.VAL_DIR, transform=get_val_transform())
    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    try:
        model, ckpt_meta = load_checkpoint_model(model_path, device, expected_num_classes=num_classes)
    except Exception as e:
        log.warning(f"Failed to load model for calibration: {e}")
        result = {"temperature": config.CALIBRATION_TEMP_DEFAULT, "skipped": True, "reason": str(e)}
        save_json(result, config.CALIBRATION_JSON_PATH)
        return result

    scaler = TemperatureScaler(model).to(device)
    optimal_temp, probs_before, probs_after, labels, nll_before, nll_after = scaler.calibrate(val_loader, device)

    ece_before = _compute_ece(probs_before, labels)
    ece_after = _compute_ece(probs_after, labels)
    improvement = ece_before - ece_after

    log.info(f"Backbone:   {ckpt_meta['backbone']}")
    log.info(f"Optimal T:  {optimal_temp:.4f}")
    log.info(f"NLL:        {nll_before:.4f} → {nll_after:.4f}")
    log.info(f"ECE:        {ece_before:.4f} → {ece_after:.4f} (Δ={improvement:+.4f})")

    result = {
        "temperature": round(optimal_temp, 6),
        "backbone": ckpt_meta["backbone"],
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
        "ece_improvement": round(improvement, 6),
        "num_val_samples": int(len(labels)),
        "num_classes": num_classes,
        "model_path": model_path,
        "skipped": False,
        "calibrated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    save_json(result, config.CALIBRATION_JSON_PATH)
    log.info(f"Calibration saved → {config.CALIBRATION_JSON_PATH}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SkinCare AI — Temperature Scaling Calibration")
    parser.add_argument("--model", type=str, default=config.BEST_MODEL_PATH)
    args = parser.parse_args()
    print(json.dumps(run_calibration(args.model), indent=2))
