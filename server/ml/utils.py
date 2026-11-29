"""
utils.py — Shared Utilities for the ML Pipeline
=================================================
Common helpers: logging, EXIF-aware image loading, canonical-scale
quality assessment, hashing, class mapping I/O, and JSON helpers.
"""

import os
import sys
import json
import hashlib
import logging
import urllib.request
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps

import config


def get_logger(name: str = "ml_pipeline") -> logging.Logger:
    """Returns a configured logger that writes to stderr (stdout reserved for JSON)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


log = get_logger()


def load_image(path_or_url: str, timeout: int = 15) -> Image.Image:
    """
    Load a PIL Image from a local file path or URL, apply EXIF orientation
    normalization, and return an RGB PIL Image.
    """
    if path_or_url.startswith(("http://", "https://")):
        req = urllib.request.Request(
            path_or_url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; SkinCareAI/2.0)"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        img = Image.open(BytesIO(data))
    else:
        if not os.path.exists(path_or_url):
            raise FileNotFoundError(f"Image file not found: {path_or_url}")
        img = Image.open(path_or_url)

    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def compute_blur_variance_simple(img: Image.Image, canonical_size: int = 256) -> float:
    """
    Scale-normalized gradient variance blur metric computed at a canonical
    256x256 grayscale resolution so high-resolution clinical/dermoscopy images
    are evaluated consistently without resolution-induced attenuation.
    """
    gray_img = img.convert("L").resize((canonical_size, canonical_size), Image.BILINEAR)
    gray = np.array(gray_img, dtype=np.float64)
    dx = np.diff(gray, axis=1)
    dy = np.diff(gray, axis=0)
    return float(np.var(dx) + np.var(dy))


def compute_blur_variance(img: Image.Image) -> float:
    """Compute canonical-scale Laplacian variance as a blur metric."""
    from scipy.ndimage import convolve
    gray_img = img.convert("L").resize((256, 256), Image.BILINEAR)
    gray = np.array(gray_img, dtype=np.float64)
    laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    filtered = convolve(gray, laplacian)
    return float(np.var(filtered))


def compute_brightness(img: Image.Image) -> float:
    """Return the mean grayscale pixel brightness (0–255)."""
    gray = np.array(img.convert("L"), dtype=np.float64)
    return float(np.mean(gray))


def compute_contrast(img: Image.Image) -> float:
    """Return the grayscale pixel standard deviation as a contrast metric."""
    gray = np.array(img.convert("L"), dtype=np.float64)
    return float(np.std(gray))


def assess_image_quality(
    img: Image.Image,
    blur_threshold: float = config.INFERENCE_MIN_BLUR_VARIANCE,
    min_brightness: float = config.INFERENCE_MIN_BRIGHTNESS,
    max_brightness: float = config.INFERENCE_MAX_BRIGHTNESS,
    min_size_px: int = config.INFERENCE_MIN_SIZE_PX,
) -> dict:
    """
    Assess whether an image is suitable for classification.

    Returns:
        dict with keys: ok, issue, message, quality_score (0..1), warnings, metrics
    """
    w, h = img.size
    blur = compute_blur_variance_simple(img)
    brightness = compute_brightness(img)
    contrast = compute_contrast(img)

    # Normalized composite quality score in [0.0, 1.0]
    sharpness_score = min(1.0, blur / 30.0)
    contrast_score = min(1.0, contrast / 45.0)
    bright_dist = abs(brightness - 127.5) / 127.5
    exposure_score = max(0.0, 1.0 - bright_dist)
    res_score = min(1.0, min(w, h) / 224.0)
    quality_score = round(
        0.35 * sharpness_score + 0.25 * contrast_score + 0.20 * exposure_score + 0.20 * res_score,
        3,
    )

    warnings = []
    if blur < 8.0:
        warnings.append("Slightly soft focus; sharper lighting may improve detail.")
    if contrast < 18.0:
        warnings.append("Low image contrast detected.")
    if brightness < 55.0:
        warnings.append("Image lighting is somewhat dim.")
    elif brightness > 215.0:
        warnings.append("Image lighting is very bright.")

    metrics = {
        "width": w,
        "height": h,
        "blur_variance": round(blur, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
    }

    if w < min_size_px or h < min_size_px:
        return {
            "ok": False,
            "issue": "low_resolution",
            "message": f"Image resolution is too low ({w}×{h}px). Please upload a clearer, larger photo.",
            "quality_score": quality_score,
            "warnings": warnings,
            "metrics": metrics,
        }
    if blur < blur_threshold or contrast < 4.0:
        return {
            "ok": False,
            "issue": "blurry",
            "message": "Image appears too blurry, uniform, or out of focus. Please retake in clear lighting.",
            "quality_score": quality_score,
            "warnings": warnings,
            "metrics": metrics,
        }
    if brightness < min_brightness:
        return {
            "ok": False,
            "issue": "too_dark",
            "message": "Image is too dark. Please take the photo in better lighting.",
            "quality_score": quality_score,
            "warnings": warnings,
            "metrics": metrics,
        }
    if brightness > max_brightness:
        return {
            "ok": False,
            "issue": "too_bright",
            "message": "Image is overexposed or washed out. Please avoid direct flash and retake.",
            "quality_score": quality_score,
            "warnings": warnings,
            "metrics": metrics,
        }

    return {
        "ok": True,
        "issue": None,
        "message": None,
        "quality_score": quality_score,
        "warnings": warnings,
        "metrics": metrics,
    }


def file_hash(path: str, chunk_size: int = 8192) -> str:
    """Returns the SHA-256 hash of a file's contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def image_perceptual_hash(img: Image.Image, hash_size: int = 8) -> str:
    """Compute a simple average hash (aHash) for perceptual deduplication."""
    small = img.convert("L").resize((hash_size, hash_size), Image.LANCZOS)
    pixels = np.array(small, dtype=np.float32)
    avg = pixels.mean()
    bits = (pixels > avg).flatten()
    return "".join("1" if b else "0" for b in bits)


def save_classes(class_to_idx: dict, idx_to_class: dict, path: str = config.CLASSES_JSON_PATH) -> None:
    """Persist the class mapping produced by ImageFolder to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "class_to_idx": class_to_idx,
        "idx_to_class": {str(int(k)): v for k, v in idx_to_class.items()},
        "num_classes": len(class_to_idx),
        "classes_ordered": [idx_to_class[i] for i in sorted(int(k) for k in idx_to_class.keys())],
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    log.info(f"Class mapping saved → {path}")


def load_classes(path: str = config.CLASSES_JSON_PATH) -> dict:
    """Load the class mapping from disk. Returns the full payload dict."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"classes.json not found at {path}. "
            "Please run training.py first to generate the class mapping."
        )
    with open(path, "r") as f:
        return json.load(f)


def save_json(data: dict, path: str) -> None:
    """Save a dictionary as a formatted JSON file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str) -> dict:
    """Load a JSON file into a dictionary."""
    with open(path, "r") as f:
        return json.load(f)


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    """Set random seeds for reproducibility across Python, NumPy, and PyTorch."""
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    """Return the best available torch device (MPS > CUDA > CPU)."""
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
