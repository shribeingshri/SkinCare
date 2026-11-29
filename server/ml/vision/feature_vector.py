"""
vision/feature_vector.py — Normalised Feature Vector Builder
=============================================================
Aggregates outputs from all vision modules into a single flat
dict of normalised floats.  This is the Phase 2B contract:
the questionnaire engine will consume this vector to generate
adaptive follow-up questions.

Keys are stable — they form the API between Phase 2A and Phase 2B.
Do NOT rename keys without updating downstream consumers.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def _safe_get(*dicts_and_keys):
    """
    Navigate nested dict path safely. Last argument is default.
    Example: _safe_get(d, "a", "b", "value", 0.0)
    """
    *path, default = dicts_and_keys
    obj = path[0]
    for key in path[1:]:
        if isinstance(obj, dict) and key in obj:
            obj = obj[key]
        else:
            return default
    return obj


def build_feature_vector(
    features: dict,
    abcde:    dict,
    skin:     dict,
    lesion:   dict,
) -> dict:
    """
    Build a flat normalised feature vector (all values 0.0–1.0).

    Args:
        features: Output from extract_features()
        abcde:    Output from analyse_abcde()
        skin:     Output from detect_skin()
        lesion:   Output from detect_lesion()

    Returns:
        dict[str, float]  — flat, serialisable, all values in [0.0, 1.0]
    """

    def clamp(v):
        try:
            return round(float(np.clip(v, 0.0, 1.0)), 4)
        except Exception:
            return 0.0

    def concern_to_score(c: str) -> float:
        return {"low": 0.1, "moderate": 0.5, "high": 0.9, "unknown": 0.0}.get(c, 0.0)

    # ── Colour ────────────────────────────────────────────────
    redness         = _safe_get(features, "color", "redness",            "value", 0.0)
    brown_pigment   = _safe_get(features, "color", "brown_pigmentation", "value", 0.0)
    black_pigment   = _safe_get(features, "color", "black_pigmentation", "value", 0.0)
    white_scaling_c = _safe_get(features, "color", "white_scaling",      "value", 0.0)
    blue_gray       = _safe_get(features, "color", "blue_gray",          "value", 0.0)
    multicolor      = _safe_get(features, "color", "multicolor",         "value", 0.0)

    # ── Surface / Texture ─────────────────────────────────────
    scaling         = _safe_get(features, "surface", "scaling",  "value", 0.0)
    crusting        = _safe_get(features, "surface", "crusting", "value", 0.0)
    dryness         = _safe_get(features, "surface", "dryness",  "value", 0.0)
    moisture        = _safe_get(features, "surface", "moisture", "value", 0.0)
    roughness       = _safe_get(features, "texture", "roughness", "value", 0.0)
    nodular         = _safe_get(features, "texture", "nodular",  "value", 0.0)

    # ── Border / Shape ────────────────────────────────────────
    border_smooth   = _safe_get(features, "border", "smoothness",   "value", 0.5)
    border_irreg    = _safe_get(features, "border", "irregularity", "value", 0.5)
    circularity     = _safe_get(features, "shape",  "circularity",  "value", 0.5)
    aspect_ratio    = _safe_get(features, "shape",  "aspect_ratio", "value", 0.5)
    asymmetry_idx   = _safe_get(features, "shape",  "asymmetry_index", "value", 0.5)

    # ── Pigmentation ──────────────────────────────────────────
    pig_score       = _safe_get(features, "pigmentation_level", "score", 0.5)
    pig_level_str   = _safe_get(features, "pigmentation_level", "level", "moderate")
    pig_level_map   = {"low": 0.1, "moderate": 0.4, "high": 0.7, "very_high": 0.95}
    pigmentation    = pig_level_map.get(pig_level_str, pig_score)

    # ── ABCDE ─────────────────────────────────────────────────
    abcde_a         = _safe_get(abcde, "asymmetry", "score",                 0.0)
    abcde_b         = _safe_get(abcde, "border",    "score",                 0.0)
    abcde_c         = _safe_get(abcde, "color",     "score",                 0.0)
    abcde_d         = _safe_get(abcde, "diameter",  "size_ratio_pct", 0.0) / 100.0
    overall_concern = concern_to_score(_safe_get(abcde, "overall_concern",   "unknown"))

    # ── Skin / Lesion context ─────────────────────────────────
    skin_pct        = _safe_get(skin, "skin_percentage", 0.0) / 100.0
    lesion_area     = _safe_get(lesion, "lesion_area_pct", 0.0) / 100.0
    lesion_found_v  = 1.0 if _safe_get(lesion, "lesion_found", False) else 0.0
    multiple_l      = 1.0 if _safe_get(lesion, "multiple_lesions", False) else 0.0

    return {
        # Colour
        "redness":                clamp(redness),
        "brown_pigmentation":     clamp(brown_pigment),
        "black_pigmentation":     clamp(black_pigment),
        "white_scaling":          clamp(white_scaling_c),
        "blue_gray_component":    clamp(blue_gray),
        "multicolor":             clamp(multicolor),
        # Surface
        "scaling":                clamp(scaling),
        "crusting":               clamp(crusting),
        "dryness":                clamp(dryness),
        "moisture":               clamp(moisture),
        # Texture
        "roughness":              clamp(roughness),
        "nodular":                clamp(nodular),
        # Border & Shape
        "border_smoothness":      clamp(border_smooth),
        "border_irregularity":    clamp(border_irreg),
        "circularity":            clamp(circularity),
        "aspect_ratio":           clamp(aspect_ratio),
        "asymmetry_index":        clamp(asymmetry_idx),
        # Pigmentation
        "pigmentation_score":     clamp(pigmentation),
        # ABCDE scores
        "abcde_asymmetry":        clamp(abcde_a),
        "abcde_border":           clamp(abcde_b),
        "abcde_color":            clamp(abcde_c),
        "abcde_diameter_ratio":   clamp(abcde_d),
        "overall_concern_score":  clamp(overall_concern),
        # Context
        "skin_coverage":          clamp(skin_pct),
        "lesion_area_ratio":      clamp(lesion_area),
        "lesion_found":           clamp(lesion_found_v),
        "multiple_lesions":       clamp(multiple_l),
    }
