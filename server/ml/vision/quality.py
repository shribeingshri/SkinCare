"""
vision/quality.py — Extended 5-Tier Image Quality Analysis
===========================================================
Provides a richer quality assessment than the simple pass/fail gate
in utils.py. Designed to run before EfficientNet inference.

Quality Score (0–100):
  85–100  Excellent
  70–84   Good
  50–69   Acceptable
  25–49   Poor
   0–24   Very Poor  → pipeline should reject

All thresholds are sourced from config.py.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image
import config

# ── Helpers ──────────────────────────────────────────────────

def _compute_sharpness(gray: np.ndarray) -> float:
    """Laplacian approximation via finite differences (no OpenCV needed)."""
    dx = np.diff(gray.astype(np.float64), axis=1)
    dy = np.diff(gray.astype(np.float64), axis=0)
    return float(np.var(dx) + np.var(dy))


def _compute_brightness(gray: np.ndarray) -> float:
    return float(np.mean(gray))


def _compute_contrast(gray: np.ndarray) -> float:
    return float(np.std(gray))


def _compute_noise_estimate(gray: np.ndarray) -> float:
    """
    Simple noise proxy: variance of the high-frequency residual obtained by
    subtracting a 3x3 uniform blur.  Lower = cleaner image.
    """
    from scipy.ndimage import uniform_filter
    smoothed = uniform_filter(gray.astype(np.float64), size=3)
    residual = gray.astype(np.float64) - smoothed
    return float(np.var(residual))


def _resolution_score(w: int, h: int) -> float:
    """
    Map pixel count to a 0–1 score.
    224×224 (50176 px) is baseline (0.5). 512×512+ saturates to 1.0.
    """
    area = w * h
    score = min(area / (512 * 512), 1.0)
    return score


def _tier_from_score(score: float) -> str:
    if score >= config.QUALITY_SCORE_EXCELLENT:
        return "Excellent"
    if score >= config.QUALITY_SCORE_GOOD:
        return "Good"
    if score >= config.QUALITY_SCORE_ACCEPTABLE:
        return "Acceptable"
    if score >= config.QUALITY_SCORE_POOR:
        return "Poor"
    return "Very Poor"


# ── Main Public Function ──────────────────────────────────────

def analyse_quality(img: Image.Image) -> dict:
    """
    Analyse the quality of a PIL Image.

    Returns:
        {
            "tier":    str,    # "Excellent" | "Good" | "Acceptable" | "Poor" | "Very Poor"
            "score":   int,    # 0–100
            "passed":  bool,   # False only when "Very Poor"
            "metrics": {
                "width":           int,
                "height":          int,
                "sharpness":       float,
                "brightness":      float,
                "contrast":        float,
                "noise_estimate":  float,
                "resolution_score": float
            },
            "warnings": List[str]   # Human-readable flags (non-fatal)
        }
    """
    w, h = img.size
    gray = np.array(img.convert("L"))

    sharpness    = _compute_sharpness(gray)
    brightness   = _compute_brightness(gray)
    contrast     = _compute_contrast(gray)
    res_score    = _resolution_score(w, h)

    # Noise estimation can fail gracefully
    try:
        noise = _compute_noise_estimate(gray)
    except Exception:
        noise = 0.0

    warnings = []

    # ── Component scores (each 0–100) ─────────────────────────
    min_dim = min(w, h)

    # Sharpness sub-score: 50 is threshold; 200+ is excellent
    sharpness_score = min(sharpness / 200.0, 1.0) * 100

    # Brightness sub-score: ideal around 100–170, penalise extremes
    brightness_norm = brightness / 255.0
    brightness_score = 100 * (1.0 - 2 * abs(brightness_norm - 0.52))
    brightness_score = max(brightness_score, 0.0)

    # Contrast sub-score: higher std = more contrast, up to 80 is excellent
    contrast_score = min(contrast / 80.0, 1.0) * 100

    # Resolution sub-score
    resolution_score = res_score * 100

    # Weighted composite
    score = (
        sharpness_score   * 0.35 +
        brightness_score  * 0.25 +
        contrast_score    * 0.20 +
        resolution_score  * 0.20
    )
    score = int(round(min(max(score, 0), 100)))

    # ── Hard disqualifiers that override score ─────────────────
    if min_dim < config.QUALITY_MIN_RESOLUTION:
        score = min(score, 20)
        warnings.append(f"Resolution too low ({w}×{h}px). Minimum short side: {config.QUALITY_MIN_RESOLUTION}px.")
    if sharpness < config.QUALITY_MIN_SHARPNESS:
        score = min(score, 40)
        warnings.append("Image appears blurry or out of focus.")
    if brightness < config.QUALITY_MIN_BRIGHTNESS:
        score = min(score, 35)
        warnings.append("Image is too dark. Please use better lighting.")
    if brightness > config.QUALITY_MAX_BRIGHTNESS:
        score = min(score, 35)
        warnings.append("Image is overexposed. Avoid direct flash.")
    if contrast < config.QUALITY_MIN_CONTRAST:
        warnings.append("Low contrast detected. Try better lighting or camera focus.")

    tier   = _tier_from_score(score)
    passed = tier != "Very Poor"

    return {
        "tier":    tier,
        "score":   score,
        "passed":  passed,
        "metrics": {
            "width":            w,
            "height":           h,
            "sharpness":        round(sharpness, 2),
            "brightness":       round(brightness, 2),
            "contrast":         round(contrast, 2),
            "noise_estimate":   round(noise, 2),
            "resolution_score": round(res_score, 3),
        },
        "warnings": warnings,
    }
