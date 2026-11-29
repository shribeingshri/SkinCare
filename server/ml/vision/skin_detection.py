"""
vision/skin_detection.py — Multi-Colour-Space Skin Detection
==============================================================
Uses YCrCb + HSV heuristics to estimate how much of the image is
skin-toned pixels. Works across a wide range of skin tones.

Returns one of:
  skin_detected   → > 30% skin pixels
  partial_skin    → 10–30%
  very_little_skin → 3–10%
  no_skin         → < 3%

All thresholds are sourced from config.py.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image
import config


# ── Helpers ──────────────────────────────────────────────────

def _to_ycrcb(arr_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB array to YCrCb (BT.601)."""
    r = arr_rgb[:, :, 0].astype(np.float32)
    g = arr_rgb[:, :, 1].astype(np.float32)
    b = arr_rgb[:, :, 2].astype(np.float32)
    y  =  0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 128.0
    cb = (b - y) * 0.564 + 128.0
    return np.stack([y, cr, cb], axis=2)


def _to_hsv(arr_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB array to HSV (H in 0–360, S/V in 0–1)."""
    r = arr_rgb[:, :, 0].astype(np.float32) / 255.0
    g = arr_rgb[:, :, 1].astype(np.float32) / 255.0
    b = arr_rgb[:, :, 2].astype(np.float32) / 255.0

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    # Hue
    h = np.zeros_like(r)
    mask_r = (cmax == r) & (delta > 0)
    mask_g = (cmax == g) & (delta > 0)
    mask_b = (cmax == b) & (delta > 0)
    h[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6)
    h[mask_g] = 60.0 * ((b[mask_g] - r[mask_g]) / delta[mask_g] + 2)
    h[mask_b] = 60.0 * ((r[mask_b] - g[mask_b]) / delta[mask_b] + 4)
    h = h % 360.0

    # Saturation
    s = np.divide(delta, cmax, out=np.zeros_like(delta), where=cmax > 0)

    # Value
    v = cmax

    return np.stack([h, s, v], axis=2)


def _skin_mask_ycrcb(ycrcb: np.ndarray) -> np.ndarray:
    """Boolean mask of YCrCb skin pixels."""
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    mask = (
        (cr >= config.SKIN_YCRCB_CR_MIN) & (cr <= config.SKIN_YCRCB_CR_MAX) &
        (cb >= config.SKIN_YCRCB_CB_MIN) & (cb <= config.SKIN_YCRCB_CB_MAX)
    )
    return mask


def _skin_mask_hsv(hsv: np.ndarray) -> np.ndarray:
    """Boolean mask of HSV skin pixels. Handles hue wrap-around."""
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    h_max = config.SKIN_HSV_H_MAX
    # Extended range: also catch warm skin in 330–360 band
    mask = (
        ((h <= h_max) | (h >= 330.0)) &
        (s >= config.SKIN_HSV_S_MIN) & (s <= config.SKIN_HSV_S_MAX) &
        (v >= config.SKIN_HSV_V_MIN) & (v <= config.SKIN_HSV_V_MAX)
    )
    return mask


def _estimate_skin_tone(arr_rgb: np.ndarray, skin_mask: np.ndarray) -> str:
    """
    Estimate broad skin tone category from mean luminance of skin pixels.
    Returns: light | medium | dark | mixed | unknown
    """
    if not skin_mask.any():
        return "unknown"
    skin_pixels = arr_rgb[skin_mask]
    # Luminance approximation
    lum = 0.299 * skin_pixels[:, 0] + 0.587 * skin_pixels[:, 1] + 0.114 * skin_pixels[:, 2]
    mean_lum = np.mean(lum)
    if mean_lum > 185:
        return "light"
    if mean_lum > 130:
        return "medium"
    if mean_lum > 70:
        return "dark"
    return "very_dark"


# ── Main Public Function ──────────────────────────────────────

def detect_skin(img: Image.Image) -> dict:
    """
    Estimate skin presence in a PIL Image.

    Returns:
        {
            "result":           str,   # skin_detected | partial_skin | very_little_skin | no_skin
            "skin_percentage":  float, # 0.0–100.0
            "skin_confidence":  float, # 0.0–1.0 (agreement between two colour spaces)
            "skin_tone_estimate": str  # light | medium | dark | very_dark | unknown
        }
    """
    arr = np.array(img.convert("RGB"))
    total_pixels = arr.shape[0] * arr.shape[1]

    ycrcb = _to_ycrcb(arr)
    hsv   = _to_hsv(arr)

    mask_y = _skin_mask_ycrcb(ycrcb)
    mask_h = _skin_mask_hsv(hsv)

    # Union gives recall; intersection gives precision
    mask_union = mask_y | mask_h
    mask_inter = mask_y & mask_h

    union_pct = float(mask_union.sum()) / total_pixels
    inter_pct = float(mask_inter.sum()) / total_pixels

    skin_pct = union_pct  # primary metric

    # Confidence: how much both spaces agree (Jaccard on skin pixels)
    if mask_union.sum() > 0:
        confidence = float(mask_inter.sum()) / float(mask_union.sum())
    else:
        confidence = 0.0

    # Classify
    if skin_pct >= config.SKIN_DETECTED_THRESHOLD:
        result = "skin_detected"
    elif skin_pct >= config.SKIN_PARTIAL_THRESHOLD:
        result = "partial_skin"
    elif skin_pct >= config.SKIN_VERY_LITTLE_THRESHOLD:
        result = "very_little_skin"
    else:
        result = "no_skin"

    tone = _estimate_skin_tone(arr, mask_union)

    return {
        "result":             result,
        "skin_percentage":    round(skin_pct * 100, 2),
        "skin_confidence":    round(confidence, 3),
        "skin_tone_estimate": tone,
    }
