"""
vision/feature_extractor.py — Clinical Feature Extraction
==========================================================
Extracts structured clinical features from an image and its
detected lesion ROI.  All features are scalar values in [0, 1]
with attached labels and confidence scores.

Feature groups:
    colour     — redness, pigmentation, scaling colour, multicolor
    border     — smoothness, irregularity
    shape      — circularity, aspect_ratio, asymmetry_index
    surface    — scaling, crusting, dryness/moisture
    texture    — roughness, nodularity
    pigmentation_level — low | moderate | high | very_high

All thresholds sourced from config.py.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image
import config


# ── Helpers ──────────────────────────────────────────────────

def _feature(value: float, label: str, confidence: float) -> dict:
    """Construct a standard feature dict with clamped value."""
    return {
        "value":      round(float(np.clip(value, 0.0, 1.0)), 4),
        "label":      label,
        "confidence": round(float(np.clip(confidence, 0.0, 1.0)), 3),
    }


def _get_roi(arr_rgb: np.ndarray, lesion: dict) -> np.ndarray:
    """
    Extract pixel array for the lesion bounding box.
    Falls back to the entire image if no lesion was found.
    """
    if lesion.get("lesion_found") and lesion.get("bounding_box"):
        bb = lesion["bounding_box"]
        x, y, w, h = bb["x"], bb["y"], bb["w"], bb["h"]
        roi = arr_rgb[y:y + h, x:x + w]
        if roi.size > 0:
            return roi
    return arr_rgb


def _shannon_entropy(values: np.ndarray, bins: int = 32) -> float:
    """Compute Shannon entropy of a 1D array via histogram."""
    counts, _ = np.histogram(values, bins=bins, range=(0, 255))
    probs = counts / (counts.sum() + 1e-9)
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log2(probs + 1e-9))
    return float(entropy)


def _local_variance(gray: np.ndarray, block_size: int = 8) -> float:
    """
    Mean local variance in non-overlapping blocks.
    Proxy for surface roughness / scaling texture.
    """
    h, w = gray.shape
    variances = []
    for y in range(0, h - block_size, block_size):
        for x in range(0, w - block_size, block_size):
            block = gray[y:y + block_size, x:x + block_size].astype(np.float64)
            variances.append(np.var(block))
    return float(np.mean(variances)) if variances else 0.0


# ── Feature Groups ────────────────────────────────────────────

def _colour_features(roi: np.ndarray) -> dict:
    """Colour channel analysis within the ROI."""
    r = roi[:, :, 0].astype(np.float64)
    g = roi[:, :, 1].astype(np.float64)
    b = roi[:, :, 2].astype(np.float64)

    mean_r = np.mean(r) / 255.0
    mean_g = np.mean(g) / 255.0
    mean_b = np.mean(b) / 255.0
    mean_lum = 0.299 * mean_r + 0.587 * mean_g + 0.114 * mean_b

    # Redness: R dominance over G and B channels
    redness_val = float(np.clip((mean_r - 0.5 * (mean_g + mean_b)) * 2.0, 0, 1))
    redness_label = (
        "high redness" if redness_val > 0.6 else
        "moderate redness" if redness_val > 0.3 else
        "low redness"
    )

    # Brown pigmentation: moderate R, lower G, low B with low brightness
    brown_raw = float(np.clip(
        (mean_r * 0.5 + (1.0 - mean_g) * 0.3 + (1.0 - mean_b) * 0.2) - 0.3, 0, 1
    ))
    brown_label = "significant brown pigmentation" if brown_raw > 0.5 else "mild/no brown pigmentation"

    # Black pigmentation: all channels very low
    dark_ratio = float(np.clip(1.0 - mean_lum * 1.5, 0, 1))
    black_label = "dark pigmentation present" if dark_ratio > 0.5 else "no dark pigmentation"

    # White/scaling areas: very high brightness, low saturation
    sat = np.std(roi.astype(np.float64), axis=2) / 128.0  # per-pixel saturation proxy
    white_raw = float(np.clip((mean_lum - 0.65) * 3.0, 0, 1))
    white_label = "whitish scaling or depigmentation" if white_raw > 0.5 else "normal colour"

    # Blue-gray component: elevated blue vs red, moderately dark
    blue_gray_raw = float(np.clip((mean_b - mean_r + 0.2) * 2.0, 0, 1))
    blue_gray_label = "blue-gray component present" if blue_gray_raw > 0.4 else "no blue-gray"

    # Multicolor: Shannon entropy of hue distribution
    hue_values = np.arctan2(
        np.sqrt(3) * (g.ravel() - b.ravel()),
        2 * r.ravel() - g.ravel() - b.ravel()
    ) * 128 / np.pi + 128
    multicolor_entropy = _shannon_entropy(np.clip(hue_values, 0, 255))
    multicolor_val = float(np.clip(multicolor_entropy / 5.0, 0, 1))
    multicolor_label = "multicolored" if multicolor_val > 0.6 else "relatively uniform colour"

    return {
        "redness":          _feature(redness_val,   redness_label,   0.80),
        "brown_pigmentation": _feature(brown_raw,   brown_label,     0.70),
        "black_pigmentation": _feature(dark_ratio,  black_label,     0.65),
        "white_scaling":    _feature(white_raw,     white_label,     0.65),
        "blue_gray":        _feature(blue_gray_raw, blue_gray_label, 0.55),
        "multicolor":       _feature(multicolor_val, multicolor_label, 0.70),
    }


def _border_features(lesion: dict) -> dict:
    """
    Compute border features from lesion geometry.
    Circularity close to 1 = smooth; far from 1 = irregular.
    """
    circularity = lesion.get("circularity", 0.8)
    smoothness  = float(np.clip(circularity, 0.0, 1.0))
    irregularity = 1.0 - smoothness

    smooth_label = (
        "well-defined smooth border" if smoothness > 0.75 else
        "moderately irregular border" if smoothness > 0.45 else
        "highly irregular border"
    )
    irregular_label = (
        "high border irregularity" if irregularity > 0.55 else
        "mild border irregularity" if irregularity > 0.25 else
        "regular border"
    )

    # Confidence depends on whether we found a lesion
    conf = config.FEATURE_CONFIDENCE_HIGH if lesion.get("lesion_found") else config.FEATURE_CONFIDENCE_LOW

    return {
        "smoothness":   _feature(smoothness,   smooth_label,   conf),
        "irregularity": _feature(irregularity, irregular_label, conf),
    }


def _shape_features(lesion: dict) -> dict:
    """Shape descriptors from the bounding box."""
    bb = lesion.get("bounding_box")
    circularity = lesion.get("circularity", 0.5)
    asymmetry   = lesion.get("asymmetry",   0.5)
    conf = config.FEATURE_CONFIDENCE_HIGH if lesion.get("lesion_found") else config.FEATURE_CONFIDENCE_LOW

    # Aspect ratio from bounding box
    if bb and bb["w"] > 0 and bb["h"] > 0:
        ratio = float(min(bb["w"], bb["h"]) / max(bb["w"], bb["h"]))
    else:
        ratio = 1.0

    ratio_label = (
        "roughly circular" if ratio > 0.80 else
        "moderately elongated" if ratio > 0.55 else
        "significantly elongated"
    )
    asym_label = (
        "high asymmetry" if asymmetry > config.ABCDE_ASYMMETRY_HIGH else
        "mild asymmetry" if asymmetry > config.ABCDE_ASYMMETRY_MODERATE else
        "symmetric"
    )

    return {
        "circularity":     _feature(circularity, "circularity", conf),
        "aspect_ratio":    _feature(ratio,       ratio_label,   conf),
        "asymmetry_index": _feature(asymmetry,   asym_label,    conf),
    }


def _surface_features(roi: np.ndarray) -> dict:
    """Surface texture analysis: scaling, crusting, dryness."""
    gray = np.mean(roi.astype(np.float64), axis=2).astype(np.float64)
    local_var = _local_variance(gray)

    # Scaling: high local variance with lighter overall tone
    mean_bright = np.mean(gray) / 255.0
    scale_raw = float(np.clip(local_var / 1500.0, 0, 1)) * float(np.clip(mean_bright + 0.1, 0, 1))
    scale_label = "scaling surface texture" if scale_raw > 0.4 else "smooth surface"

    # Crusting: dark rough patches — high local variance + dark mean
    crust_dark_factor = float(np.clip(1.0 - mean_bright * 1.5, 0, 1))
    crust_raw = float(np.clip(local_var / 1200.0, 0, 1)) * crust_dark_factor
    crust_label = "possible crusting" if crust_raw > 0.35 else "no crusting detected"

    # Dryness: high local variance + high overall brightness (flaky, dry skin)
    dry_raw = float(np.clip(local_var / 2000.0, 0, 1)) * float(np.clip(mean_bright, 0, 1))
    dry_label = "dry/flaky texture" if dry_raw > 0.3 else "normal/moist surface"

    # Moisture: inverse of dryness; smooth and moderately bright
    moist_raw = float(np.clip(1.0 - dry_raw * 1.2, 0, 1))
    moist_label = "moist/smooth appearance" if moist_raw > 0.6 else "reduced moisture"

    return {
        "scaling":  _feature(scale_raw, scale_label, 0.60),
        "crusting": _feature(crust_raw, crust_label, 0.55),
        "dryness":  _feature(dry_raw,   dry_label,   0.55),
        "moisture": _feature(moist_raw, moist_label, 0.50),
    }


def _texture_features(roi: np.ndarray) -> dict:
    """Roughness and nodularity proxies."""
    gray = np.mean(roi.astype(np.float64), axis=2)

    # Roughness: gradient magnitude
    dy = np.diff(gray, axis=0)
    dx = np.diff(gray, axis=1)
    grad_mag = np.mean(np.sqrt(dx[:-1, :] ** 2 + dy[:, :-1] ** 2))
    roughness = float(np.clip(grad_mag / 40.0, 0, 1))
    rough_label = (
        "rough/irregular surface" if roughness > 0.6 else
        "moderately textured" if roughness > 0.3 else
        "smooth surface"
    )

    # Nodularity: central-to-edge brightness ratio (elevated lesion has brighter centre)
    h, w = gray.shape
    cx, cy = w // 2, h // 2
    margin = max(1, min(h, w) // 5)
    center_mean = gray[cy - margin:cy + margin, cx - margin:cx + margin].mean()
    border_mean = np.mean([
        gray[:margin, :].mean(),
        gray[-margin:, :].mean(),
        gray[:, :margin].mean(),
        gray[:, -margin:].mean(),
    ])
    nodular_raw = float(np.clip((center_mean - border_mean) / 60.0 + 0.5, 0, 1))
    nodular_label = "nodular/elevated centre" if nodular_raw > 0.65 else "flat appearance"

    return {
        "roughness": _feature(roughness,   rough_label,   0.65),
        "nodular":   _feature(nodular_raw, nodular_label, 0.50),
    }


def _pigmentation_level(roi: np.ndarray) -> dict:
    """Overall pigmentation classification."""
    gray_mean = np.mean(roi.astype(np.float64))

    if gray_mean >= config.PIGMENTATION_LOW_MAX:
        level = "low"
        label = "lightly pigmented"
    elif gray_mean >= config.PIGMENTATION_MODERATE_MAX:
        level = "moderate"
        label = "moderately pigmented"
    elif gray_mean >= config.PIGMENTATION_HIGH_MAX:
        level = "high"
        label = "heavily pigmented"
    else:
        level = "very_high"
        label = "very dark / hyperpigmented"

    # Normalise mean brightness to 0–1 (inverted: dark = high pigmentation)
    score = float(np.clip(1.0 - gray_mean / 255.0, 0, 1))

    return {
        "level": level,
        "label": label,
        "score": round(score, 4),
    }


# ── Main Public Function ──────────────────────────────────────

def extract_features(img: Image.Image, lesion: dict) -> dict:
    """
    Extract clinical visual features from a PIL Image and lesion ROI.

    Args:
        img:    Original PIL Image (RGB)
        lesion: Output dict from detect_lesion()

    Returns:
        {
            "color":              dict of colour features,
            "border":             dict of border features,
            "shape":              dict of shape features,
            "surface":            dict of surface features,
            "texture":            dict of texture features,
            "pigmentation_level": dict  # level, label, score
        }
    """
    arr_rgb = np.array(img.convert("RGB"))
    roi     = _get_roi(arr_rgb, lesion)

    return {
        "color":              _colour_features(roi),
        "border":             _border_features(lesion),
        "shape":              _shape_features(lesion),
        "surface":            _surface_features(roi),
        "texture":            _texture_features(roi),
        "pigmentation_level": _pigmentation_level(roi),
    }
