"""
model.py — Configurable Backbone Factory
==========================================
Unified interface for loading pretrained CNN backbones with a classification
head matching num_classes, plus differential parameter grouping and checkpoint loading.
"""

import torch
import torch.nn as nn
from torchvision import models

import config
from utils import get_logger

log = get_logger("model")

SUPPORTED_BACKBONES = (
    "efficientnet_b3",
    "efficientnet_v2_s",
    "efficientnet_b0",
    "mobilenet_v3_large",
    "resnet50",
    "resnet18",
    "densenet121",
)


def build_model(num_classes: int, backbone: str = config.BACKBONE, pretrained: bool = True) -> nn.Module:
    """
    Build a classification model with a pretrained backbone and a custom
    classification head matching num_classes output units.
    """
    weights_flag = "DEFAULT" if pretrained else None
    log.info(f"Building backbone: {backbone} | pretrained={pretrained} | num_classes={num_classes}")

    if backbone == "efficientnet_b3":
        model = models.efficientnet_b3(weights=weights_flag)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.35, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model

    if backbone == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=weights_flag)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.30, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model

    if backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights_flag)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.25, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        return model

    if backbone == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=weights_flag)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model

    if backbone == "resnet50":
        model = models.resnet50(weights=weights_flag)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.30),
            nn.Linear(in_features, num_classes),
        )
        return model

    if backbone == "resnet18":
        model = models.resnet18(weights=weights_flag)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.25),
            nn.Linear(in_features, num_classes),
        )
        return model

    if backbone == "densenet121":
        model = models.densenet121(weights=weights_flag)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.30),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(f"Unsupported backbone: '{backbone}'. Choose from: {', '.join(SUPPORTED_BACKBONES)}")


def _is_head_param(name: str, backbone: str) -> bool:
    if backbone in ("resnet50", "resnet18"):
        return name.startswith("fc.")
    return name.startswith("classifier.")


def freeze_backbone(model: nn.Module, backbone: str = config.BACKBONE) -> None:
    """Freeze all backbone layers except the classification head."""
    for name, param in model.named_parameters():
        param.requires_grad = _is_head_param(name, backbone)
    log.info(f"Backbone frozen for {backbone} (classification head only trainable).")


def unfreeze_backbone(model: nn.Module) -> None:
    """Unfreeze all model parameters for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    log.info("All backbone layers unfrozen for fine-tuning.")


def get_backbone_and_head_params(model: nn.Module, backbone: str = config.BACKBONE) -> tuple:
    """Return (backbone_params, head_params) lists for differential learning rates."""
    backbone_params, head_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _is_head_param(name, backbone):
            head_params.append(param)
        else:
            backbone_params.append(param)
    return backbone_params, head_params


def infer_head_num_classes(state_dict: dict) -> int | None:
    """Infer output class count from common PyTorch classification head weight keys."""
    for key in ("classifier.1.weight", "classifier.3.weight", "classifier.weight", "fc.1.weight", "fc.weight"):
        if key in state_dict and hasattr(state_dict[key], "shape"):
            return int(state_dict[key].shape[0])
    return None


def load_checkpoint_model(checkpoint_path: str, device: torch.device, expected_num_classes: int | None = None):
    """
    Load a saved model checkpoint (.pth), resolving architecture and class mapping
    from checkpoint metadata cleanly and validating against expected_num_classes.

    Returns:
        (model, meta_dict)
    """
    raw = torch.load(checkpoint_path, map_location=device)
    if isinstance(raw, dict) and "model_state" in raw:
        state = raw["model_state"]
        backbone = raw.get("backbone", config.BACKBONE)
        num_classes = raw.get("num_classes")
        idx_to_class = raw.get("idx_to_class")
        class_to_idx = raw.get("class_to_idx")
    else:
        state = raw
        backbone = config.BACKBONE
        num_classes = None
        idx_to_class = None
        class_to_idx = None

    inferred_classes = infer_head_num_classes(state)
    if num_classes is None:
        num_classes = inferred_classes if inferred_classes is not None else expected_num_classes
    if inferred_classes is not None and num_classes != inferred_classes:
        raise ValueError(
            f"Checkpoint metadata num_classes={num_classes} disagrees with head weight shape {inferred_classes}."
        )
    if expected_num_classes is not None and num_classes != expected_num_classes:
        raise ValueError(
            f"Model head outputs {num_classes} classes, expected {expected_num_classes}. "
            "Retrain the model to match the current dataset/classes.json."
        )

    model = build_model(num_classes=num_classes, backbone=backbone, pretrained=False)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    meta = {
        "backbone": backbone,
        "num_classes": num_classes,
        "idx_to_class": {int(k): v for k, v in idx_to_class.items()} if idx_to_class else None,
        "class_to_idx": class_to_idx,
    }
    return model, meta


def count_parameters(model: nn.Module) -> dict:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
