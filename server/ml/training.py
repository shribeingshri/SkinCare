"""
training.py — Modular Two-Stage Transfer Learning Pipeline
==========================================================
Trains CNN skin condition classifiers on `datasets/clean/` using:
  - Stage 1: Frozen-backbone classifier head warmup
  - Stage 2: Full fine-tuning with differential learning rates (backbone vs head),
             CosineAnnealingLR, class-weighted CrossEntropyLoss with label smoothing,
             and best checkpoint selection by validation macro F1.
  - Post-training evaluation, temperature scaling, embedding index build,
    visual plots, and inference benchmark.
"""

import os
import sys
import json
import time
import logging
import argparse

import io
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils import set_seed, get_device, save_classes, save_json
from augmentation import get_train_transform, get_val_transform
from model import (
    build_model,
    freeze_backbone,
    unfreeze_backbone,
    get_backbone_and_head_params,
    count_parameters,
)
from evaluation import run_evaluation


def _make_logger(name: str, log_path: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        os.makedirs(config.LOGS_DIR, exist_ok=True)
        fh = logging.FileHandler(log_path)
        ch = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        fh.setFormatter(fmt)
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    logger.setLevel(logging.INFO)
    return logger


log      = _make_logger("training", config.TRAINING_LOG_PATH)
ckpt_log = _make_logger("checkpoint", config.CHECKPOINT_LOG_PATH)


def _compute_epoch_metrics(
    all_preds: np.ndarray,
    all_labels: np.ndarray,
    all_probs: np.ndarray,
    num_classes: int,
) -> dict:
    """Compute macro Precision, Recall, F1, and Top-3 accuracy."""
    precisions, recalls, f1s = [], [], []
    for c in range(num_classes):
        tp = int(np.sum((all_preds == c) & (all_labels == c)))
        fp = int(np.sum((all_preds == c) & (all_labels != c)))
        fn = int(np.sum((all_preds != c) & (all_labels == c)))
        prec = tp / (tp + fp + 1e-8)
        rec  = tp / (tp + fn + 1e-8)
        f1   = 2 * prec * rec / (prec + rec + 1e-8)
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    top3_correct = sum(
        1 for i, true_lbl in enumerate(all_labels)
        if true_lbl in np.argsort(all_probs[i])[-3:]
    )
    top3_acc = top3_correct / len(all_labels) * 100.0

    return {
        "precision": round(float(np.mean(precisions)), 4),
        "recall":    round(float(np.mean(recalls)), 4),
        "f1":        round(float(np.mean(f1s)), 4),
        "top3_acc":  round(float(top3_acc), 2),
    }


class CachedImageDataset(Dataset):
    """
    Sequentially caches raw image bytes in RAM once so multi-epoch training
    does not hammer external USB storage with random seeks.
    """
    def __init__(self, image_folder: datasets.ImageFolder):
        self.transform = image_folder.transform
        self.targets = image_folder.targets
        self.class_to_idx = image_folder.class_to_idx
        self.samples = image_folder.samples
        self._bytes = []
        for idx, (path, _) in enumerate(self.samples):
            for attempt in range(4):
                try:
                    with open(path, "rb") as f:
                        self._bytes.append(f.read())
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(1.5)
            if (idx + 1) % 2500 == 0:
                log.info(f"  Cached {idx + 1}/{len(self.samples)} images in RAM...")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        raw = self._bytes[idx]
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


def load_datasets(batch_size: int = config.BATCH_SIZE, cache_ram: bool = True) -> tuple:
    """Load clean train/validation/test ImageFolder datasets and DataLoaders."""
    train_dir = config.TRAIN_DIR
    val_dir   = config.VAL_DIR
    test_dir  = config.TEST_DIR
    if not os.path.isdir(train_dir):
        log.error(f"Clean training dataset not found at {train_dir}.")
        sys.exit(1)

    log.info(f"Loading datasets from: {os.path.dirname(train_dir)}")
    train_raw = datasets.ImageFolder(train_dir, transform=get_train_transform())
    val_raw   = datasets.ImageFolder(val_dir,   transform=get_val_transform())
    test_raw  = datasets.ImageFolder(test_dir,  transform=get_val_transform())

    if train_raw.class_to_idx != val_raw.class_to_idx or train_raw.class_to_idx != test_raw.class_to_idx:
        raise ValueError("Class folder mismatch across train/validation/test splits!")

    class_to_idx = train_raw.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    save_classes(class_to_idx, idx_to_class)

    train_targets = train_raw.targets
    class_counts  = np.bincount(train_targets, minlength=len(class_to_idx))
    imbalance_ratio = float(class_counts.max()) / (float(class_counts.min()) + 1e-6)
    log.info(f"Classes: {len(class_to_idx)} | Total train: {len(train_raw)} | Imbalance: {imbalance_ratio:.2f}x")
    for idx, cnt in enumerate(class_counts):
        log.info(f"  [{idx}] {idx_to_class[idx]:<25}: {cnt:>5} train images")

    if cache_ram:
        log.info("Preloading train/val/test JPEG bytes sequentially into RAM...")
        train_ds = CachedImageDataset(train_raw)
        val_ds   = CachedImageDataset(val_raw)
        test_ds  = CachedImageDataset(test_raw)
        log.info(f"RAM cache ready: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    else:
        train_ds, val_ds, test_ds = train_raw, val_raw, test_raw

    sampler = None
    if imbalance_ratio > 5.0:
        sample_weights = [1.0 / class_counts[label] for label in train_targets]
        sampler = torch.utils.data.WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_targets),
            replacement=True,
        )

    n_workers = 0 if cache_ram else 2
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=n_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=n_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=n_workers,
    )
    return train_loader, val_loader, test_loader, class_to_idx, idx_to_class, class_counts


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None) -> dict:
    model.train()
    running_loss = 0.0
    corrects = 0
    total = 0

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.autocast(device_type="cuda"):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_MAX_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_MAX_NORM)
            optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        corrects += int(torch.sum(preds == labels.data).item())
        total += labels.size(0)

    return {
        "loss": running_loss / max(total, 1),
        "accuracy": corrects / max(total, 1) * 100.0,
    }


def evaluate_epoch(model, loader, criterion, device, num_classes: int, full_metrics: bool = True) -> dict:
    model.eval()
    running_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []
    total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            running_loss += loss.item() * inputs.size(0)
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            total += labels.size(0)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    result = {
        "loss": running_loss / max(total, 1),
        "accuracy": float(np.mean(all_preds == all_labels) * 100.0),
    }
    if full_metrics and config.TRACK_EPOCH_METRICS:
        result.update(_compute_epoch_metrics(all_preds, all_labels, all_probs, num_classes))
    return result


def train(
    backbone: str = config.BACKBONE,
    epochs: int = config.EPOCHS,
    warmup_epochs: int = config.WARMUP_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    resume: bool = False,
    save_path: str = config.BEST_MODEL_PATH,
    skip_post: bool = False,
    save_artifacts: bool = True,
    cache_ram: bool = True,
) -> dict:
    log.info("=" * 62)
    log.info("SkinCare AI — 10-Class Training Pipeline")
    log.info(f"Backbone: {backbone} | Warmup: {warmup_epochs} | Fine-tune: {epochs} | Batch: {batch_size} | LR: {lr}")
    log.info("=" * 62)

    set_seed(config.RANDOM_SEED)
    device = get_device()
    log.info(f"Training device: {device}")

    train_loader, val_loader, test_loader, class_to_idx, idx_to_class, class_counts = load_datasets(batch_size, cache_ram=cache_ram)
    num_classes = len(class_to_idx)

    model = build_model(num_classes=num_classes, backbone=backbone, pretrained=True).to(device)
    params = count_parameters(model)
    log.info(f"Parameters: {params['total']:,} total | {params['trainable']:,} trainable")

    # Dampened inverse-frequency class weights (sqrt scaling prevents gradient spikes while addressing 3.2x imbalance)
    raw_weights = 1.0 / (class_counts.astype(float) + 1e-6)
    smooth_weights = np.sqrt(raw_weights)
    smooth_weights = smooth_weights / smooth_weights.sum() * num_classes
    weights_tensor = torch.FloatTensor(smooth_weights).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=config.LABEL_SMOOTHING)
    log.info(f"Loss: CrossEntropyLoss (sqrt class weights, label_smoothing={config.LABEL_SMOOTHING})")

    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    history = {
        "seed": config.RANDOM_SEED,
        "backbone": backbone,
        "optimizer": "AdamW",
        "initial_lr": lr,
        "warmup_epochs": warmup_epochs,
        "epochs": epochs,
        "batch_size": batch_size,
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
        "val_top3_acc": [],
        "lr": [],
    }

    start_epoch = 0
    best_val_f1 = 0.0
    best_val_acc = 0.0

    # ── Stage 1: Warmup head ─────────────────────────────────
    if not resume and warmup_epochs > 0:
        log.info(f"\n{'─'*50}\nStage 1 — Head Warmup ({warmup_epochs} epochs, backbone frozen)")
        freeze_backbone(model, backbone)
        warmup_opt = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.WARMUP_LR,
            weight_decay=config.WEIGHT_DECAY,
        )
        for ep in range(warmup_epochs):
            t0 = time.time()
            tr = train_one_epoch(model, train_loader, criterion, warmup_opt, device, scaler)
            vl = evaluate_epoch(model, val_loader, criterion, device, num_classes, full_metrics=True)
            log.info(
                f"[Warmup {ep+1}/{warmup_epochs}] "
                f"Train Loss: {tr['loss']:.4f} Acc: {tr['accuracy']:.2f}% | "
                f"Val Loss: {vl['loss']:.4f} Acc: {vl['accuracy']:.2f}% F1: {vl['f1']:.4f} | "
                f"{time.time()-t0:.1f}s"
            )
            if vl["f1"] > best_val_f1:
                best_val_f1 = vl["f1"]
                best_val_acc = vl["accuracy"]
                torch.save({
                    "model_state": model.state_dict(),
                    "backbone": backbone,
                    "num_classes": num_classes,
                    "class_to_idx": class_to_idx,
                    "idx_to_class": idx_to_class,
                    "image_size": config.IMAGE_SIZE,
                    "best_val_f1": best_val_f1,
                    "best_val_acc": best_val_acc,
                }, save_path)

    # ── Stage 2: Full Fine-tuning with Differential LR ───────
    unfreeze_backbone(model)
    backbone_params, head_params = get_backbone_and_head_params(model, backbone)
    optimizer = optim.AdamW(
        [
            {"params": backbone_params, "lr": lr},
            {"params": head_params, "lr": lr * config.HEAD_LR_MULTIPLIER},
        ],
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)

    if resume and os.path.exists(config.LATEST_MODEL_PATH):
        log.info(f"Resuming from checkpoint: {config.LATEST_MODEL_PATH}")
        checkpoint = torch.load(config.LATEST_MODEL_PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_val_f1 = checkpoint.get("best_val_f1", 0.0)
        best_val_acc = checkpoint.get("best_val_acc", 0.0)
        saved_hist = checkpoint.get("history", {})
        for k in history:
            if k in saved_hist and isinstance(saved_hist[k], list):
                history[k] = saved_hist[k]

    log.info(f"\n{'─'*50}\nStage 2 — Full Fine-Tuning ({epochs} epochs, differential LR)")
    no_improve_count = 0

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        tr = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        vl = evaluate_epoch(model, val_loader, criterion, device, num_classes, full_metrics=True)
        scheduler.step()
        elapsed = time.time() - t0

        log.info(
            f"Epoch [{epoch+1:02d}/{epochs}] LR: {current_lr:.2e} | "
            f"Train Loss: {tr['loss']:.4f} Acc: {tr['accuracy']:.2f}% | "
            f"Val Loss: {vl['loss']:.4f} Acc: {vl['accuracy']:.2f}% | "
            f"P: {vl.get('precision', 0):.3f} R: {vl.get('recall', 0):.3f} "
            f"F1: {vl.get('f1', 0):.4f} Top3: {vl.get('top3_acc', 0):.1f}% | {elapsed:.1f}s"
        )

        history["train_loss"].append(round(tr["loss"], 4))
        history["train_acc"].append(round(tr["accuracy"], 2))
        history["val_loss"].append(round(vl["loss"], 4))
        history["val_acc"].append(round(vl["accuracy"], 2))
        history["val_precision"].append(round(vl.get("precision", 0), 4))
        history["val_recall"].append(round(vl.get("recall", 0), 4))
        history["val_f1"].append(round(vl.get("f1", 0), 4))
        history["val_top3_acc"].append(round(vl.get("top3_acc", 0), 2))
        history["lr"].append(current_lr)

        val_f1 = vl.get("f1", 0.0)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = max(best_val_acc, vl["accuracy"])
            no_improve_count = 0
            torch.save({
                "model_state": model.state_dict(),
                "backbone": backbone,
                "num_classes": num_classes,
                "class_to_idx": class_to_idx,
                "idx_to_class": idx_to_class,
                "image_size": config.IMAGE_SIZE,
                "best_val_f1": best_val_f1,
                "best_val_acc": best_val_acc,
            }, save_path)
            ckpt_log.info(
                f"✓ NEW BEST checkpoint at epoch {epoch+1} "
                f"(val F1: {best_val_f1:.4f}, val Acc: {vl['accuracy']:.2f}%) → {save_path}"
            )
        else:
            no_improve_count += 1

        if save_artifacts:
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "best_val_f1": best_val_f1,
                "best_val_acc": best_val_acc,
                "history": history,
                "class_to_idx": class_to_idx,
                "idx_to_class": idx_to_class,
                "backbone": backbone,
                "num_classes": num_classes,
            }, config.LATEST_MODEL_PATH)
            save_json(history, config.TRAINING_HISTORY_PATH)

        if no_improve_count >= config.EARLY_STOP_PATIENCE:
            log.info(f"Early stopping triggered after {config.EARLY_STOP_PATIENCE} epochs without Val F1 gain.")
            break

    log.info(f"\nTraining complete. Best Val F1: {best_val_f1:.4f} | Best Val Acc: {best_val_acc:.2f}%")

    # Load best weights for final test evaluation
    best_ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state"])
    test_report = run_evaluation(
        model,
        test_loader,
        idx_to_class,
        device,
        save=save_artifacts,
        backbone_name=backbone,
    )

    if not skip_post and save_artifacts:
        try:
            from calibration import run_calibration
            run_calibration(save_path)
        except Exception as e:
            log.warning(f"Calibration warning: {e}")

        try:
            from similarity_retrieval import build_reference_index
            idx_stats = build_reference_index(model, config.TRAIN_DIR, idx_to_class, device)
            log.info(f"Reference similarity index built: {idx_stats}")
        except Exception as e:
            log.warning(f"Reference index build warning: {e}")

        try:
            from reports_visual import generate_all_reports
            generate_all_reports()
        except Exception as e:
            log.warning(f"Visual reports warning: {e}")

        try:
            from benchmark import run_benchmark
            run_benchmark(save_path)
        except Exception as e:
            log.warning(f"Benchmark warning: {e}")

    return {
        "backbone": backbone,
        "best_val_f1": round(best_val_f1, 4),
        "best_val_acc": round(best_val_acc, 2),
        "test_report": test_report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SkinCare AI — Model Trainer")
    parser.add_argument("--backbone", type=str, default=config.BACKBONE)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--warmup-epochs", type=int, default=config.WARMUP_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--save-path", type=str, default=config.BEST_MODEL_PATH)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-post", action="store_true")
    parser.add_argument("--no-save-artifacts", action="store_true")
    args = parser.parse_args()

    train(
        backbone=args.backbone,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        resume=args.resume,
        save_path=args.save_path,
        skip_post=args.skip_post,
        save_artifacts=not args.no_save_artifacts,
    )
