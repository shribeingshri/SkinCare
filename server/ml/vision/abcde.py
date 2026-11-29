"""
vision/abcde.py — ABCDE Dermatological Analysis
=================================================
Produces a structured ABCDE output from image-derived data.

A — Asymmetry:    computed from lesion mask halves
B — Border:       from contour circularity
C — Color:        from colour entropy of lesion ROI
D — Diameter:     estimated from bounding-box pixels (marked as estimate)
E — Evolution:    always "unknown" — requires longitudinal data

All thresholds sourced from config.py.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image
import config


# ── Asymmetry ─────────────────────────────────────────────────

def _analyse_asymmetry(lesion: dict, features: dict) -> dict:
    """
    A — Asymmetry
    Uses the asymmetry_index from shape features.
    """
    raw = features.get("shape", {}).get("asymmetry_index", {}).get("value", 0.5)
    score = float(np.clip(raw, 0, 1))

    if score > config.ABCDE_ASYMMETRY_HIGH:
        concern = "high"
        description = "Lesion appears significantly asymmetric in shape."
    elif score > config.ABCDE_ASYMMETRY_MODERATE:
        concern = "moderate"
        description = "Some asymmetry detected."
    else:
        concern = "low"
        description = "Lesion appears mostly symmetric."

    return {
        "score":       round(score, 4),
        "concern":     concern,
        "description": description,
        "source":      "image_analysis",
    }


# ── Border ────────────────────────────────────────────────────

def _analyse_border(lesion: dict, features: dict) -> dict:
    """
    B — Border
    Uses circularity from lesion detection.
    """
    circularity = lesion.get("circularity", 0.8)
    irregularity = 1.0 - float(np.clip(circularity, 0, 1))

    if circularity < config.ABCDE_BORDER_IRREGULAR:
        concern = "high"
        description = "Borders appear notched, ragged, or irregular."
    elif circularity < 0.85:
        concern = "moderate"
        description = "Borders are mildly irregular."
    else:
        concern = "low"
        description = "Borders appear smooth and well-defined."

    return {
        "score":         round(irregularity, 4),
        "circularity":   round(circularity, 4),
        "concern":       concern,
        "description":   description,
        "source":        "image_analysis",
    }


# ── Color ─────────────────────────────────────────────────────

def _analyse_color(img: Image.Image, lesion: dict, features: dict) -> dict:
    """
    C — Color Variation
    Uses multicolor feature value and colour channel analysis.
    """
    multicolor_val = (
        features.get("color", {})
               .get("multicolor", {})
               .get("value", 0.5)
    )

    # Count how many distinct colours are present
    # (presence flags: redness, brown, black, white, blue-gray)
    color_group = features.get("color", {})
    present_colors = []
    thresholds = {
        "redness":          0.35,
        "brown_pigmentation": 0.35,
        "black_pigmentation": 0.35,
        "white_scaling":    0.25,
        "blue_gray":        0.25,
    }
    for feat_name, thresh in thresholds.items():
        if color_group.get(feat_name, {}).get("value", 0) > thresh:
            present_colors.append(feat_name)

    num_colors = len(present_colors)

    if multicolor_val > 0.65 or num_colors >= 3:
        concern = "high"
        description = f"Multiple distinct colours detected ({num_colors} colour types)."
    elif multicolor_val > 0.40 or num_colors == 2:
        concern = "moderate"
        description = "Two colour tones detected — monitor for changes."
    else:
        concern = "low"
        description = "Relatively uniform colour."

    return {
        "score":          round(multicolor_val, 4),
        "num_colors":     num_colors,
        "colors_present": present_colors,
        "concern":        concern,
        "description":    description,
        "source":         "image_analysis",
    }


# ── Diameter ─────────────────────────────────────────────────

def _analyse_diameter(img: Image.Image, lesion: dict) -> dict:
    """
    D — Diameter
    Estimated from bounding box. Requires pixel-to-mm calibration
    (not available from a photo alone), so marked as estimated.

    Clinical rule: > 6 mm warrants monitoring.
    We cannot know actual size without calibration, so we report
    proportional size relative to image dimensions.
    """
    bb = lesion.get("bounding_box")
    w_img, h_img = img.size

    if bb:
        diag_px = np.sqrt(bb["w"] ** 2 + bb["h"] ** 2)
        img_diag = np.sqrt(w_img ** 2 + h_img ** 2)
        size_ratio = float(diag_px / img_diag)
    else:
        size_ratio = 0.0

    if size_ratio > 0.25:
        concern = "high"
        description = "Lesion occupies a large area of the image (> 25% diagonal)."
    elif size_ratio > 0.10:
        concern = "moderate"
        description = "Lesion is of moderate size relative to image."
    else:
        concern = "low"
        description = "Lesion is relatively small in image frame."

    return {
        "size_ratio_pct": round(size_ratio * 100, 2),
        "note":           "Absolute diameter (mm) unavailable without calibration scale.",
        "concern":        concern,
        "description":    description,
        "source":         "image_estimate",
    }


# ── Evolution ─────────────────────────────────────────────────

def _analyse_evolution() -> dict:
    """
    E — Evolution
    Requires temporal comparison — always unknown from a single image.
    """
    return {
        "value":       "unknown",
        "concern":     "unknown",
        "description": "Evolution cannot be assessed from a single image. Compare with previous photos if available.",
        "source":      "not_applicable",
    }


# ── Main Public Function ──────────────────────────────────────

def analyse_abcde(img: Image.Image, lesion: dict, features: dict) -> dict:
    """
    Produce the ABCDE clinical analysis.

    Args:
        img:      PIL Image (RGB)
        lesion:   Output from detect_lesion()
        features: Output from extract_features()

    Returns:
        {
            "asymmetry":  dict,   # A
            "border":     dict,   # B
            "color":      dict,   # C
            "diameter":   dict,   # D
            "evolution":  dict,   # E
            "overall_concern": str   # low | moderate | high
        }
    """
    a = _analyse_asymmetry(lesion, features)
    b = _analyse_border(lesion, features)
    c = _analyse_color(img, lesion, features)
    d = _analyse_diameter(img, lesion)
    e = _analyse_evolution()

    # Overall concern: max of A/B/C (D is estimated; E is unknown)
    concern_rank = {"low": 0, "moderate": 1, "high": 2, "unknown": -1}
    concerns = [a["concern"], b["concern"], c["concern"]]
    known_concerns = [c for c in concerns if c in concern_rank]
    if known_concerns:
        max_concern = max(known_concerns, key=lambda x: concern_rank[x])
    else:
        max_concern = "unknown"

    return {
        "asymmetry":       a,
        "border":          b,
        "color":           c,
        "diameter":        d,
        "evolution":       e,
        "overall_concern": max_concern,
    }
