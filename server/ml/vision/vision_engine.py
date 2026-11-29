"""
vision/vision_engine.py — Clinical Vision Engine Orchestrator
=============================================================
Runs all 5 analysis tiers in sequence and returns a single,
structured feature dict.

Tier 1: Image Quality    → quality.py
Tier 2: Skin Detection   → skin_detection.py
Tier 3: Lesion Detection → lesion_detection.py
Tier 4: Feature Extraction → feature_extractor.py
Tier 5: ABCDE Analysis   → abcde.py
Tier 6: Feature Vector   → feature_vector.py

Called by predict.py AFTER the image quality gate (pass/fail)
but BEFORE EfficientNet inference.

Usage (CLI testing):
    python3 server/ml/vision/vision_engine.py --image <path_or_url>
"""

import sys, os, json, time, argparse, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
import config

from vision.quality          import analyse_quality
from vision.skin_detection   import detect_skin
from vision.lesion_detection import detect_lesion
from vision.feature_extractor import extract_features
from vision.abcde            import analyse_abcde
from vision.feature_vector   import build_feature_vector


# ── Logger ───────────────────────────────────────────────────

def _get_vision_logger() -> logging.Logger:
    logger = logging.getLogger("vision_engine")
    if not logger.handlers:
        # File handler
        os.makedirs(os.path.dirname(config.VISION_LOG_PATH), exist_ok=True)
        fh = logging.FileHandler(config.VISION_LOG_PATH)
        fh.setFormatter(logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        ))
        logger.addHandler(fh)
        # Console handler (stderr so it doesn't pollute stdout JSON)
        ch = logging.StreamHandler(sys.stderr)
        ch.setFormatter(logging.Formatter("[vision] %(levelname)s: %(message)s"))
        logger.addHandler(ch)
    logger.setLevel(logging.INFO)
    return logger


log = _get_vision_logger()


# ── Strip Non-Serialisable Keys ───────────────────────────────

def _clean_for_json(d: dict) -> dict:
    """
    Recursively remove keys whose values are not JSON-serialisable
    (e.g., NumPy arrays used internally by lesion_detection).
    """
    import numpy as np
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            continue  # skip internal masks
        elif isinstance(v, dict):
            out[k] = _clean_for_json(v)
        elif isinstance(v, (list, tuple)):
            out[k] = [_clean_for_json(i) if isinstance(i, dict) else i for i in v]
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        elif isinstance(v, (np.bool_,)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


# ── Main Pipeline ─────────────────────────────────────────────

def run_vision_engine(img: Image.Image, image_id: str = "unknown") -> dict:
    """
    Run the full clinical vision pipeline on a PIL Image.

    Args:
        img:       PIL Image (RGB). Must have already passed basic quality gate.
        image_id:  Identifier for logging (e.g., file path or Cloudinary ID).

    Returns:
        A dict suitable for JSON serialisation:
        {
            "image_quality":      dict,   # tier, score, metrics, warnings
            "skin_detection":     dict,   # result, skin_percentage, confidence, tone
            "lesion_detection":   dict,   # lesion_found, center, bbox, area_pct, ...
            "clinical_features":  dict,   # color, border, shape, surface, texture, pigmentation
            "abcde_analysis":     dict,   # A, B, C, D, E with scores and descriptions
            "feature_vector":     dict,   # flat normalised floats for Phase 2B
            "_timing_ms":         int     # total wall-clock time in milliseconds
        }
    """
    t_start = time.perf_counter()
    log.info(f"Vision engine START — image_id={image_id}")

    # ── Tier 1: Image Quality ─────────────────────────────────
    try:
        quality = analyse_quality(img)
        log.info(f"  Quality: tier={quality['tier']} score={quality['score']}")
    except Exception as e:
        log.warning(f"  Quality analysis failed: {e}")
        quality = {"tier": "Unknown", "score": 50, "passed": True, "metrics": {}, "warnings": [str(e)]}

    # ── Tier 2: Skin Detection ────────────────────────────────
    try:
        skin = detect_skin(img)
        log.info(f"  Skin: result={skin['result']} pct={skin['skin_percentage']:.1f}%")
    except Exception as e:
        log.warning(f"  Skin detection failed: {e}")
        skin = {"result": "unknown", "skin_percentage": 0.0, "skin_confidence": 0.0, "skin_tone_estimate": "unknown"}

    # ── Tier 3: Lesion Detection ──────────────────────────────
    try:
        lesion = detect_lesion(img)
        log.info(f"  Lesion: found={lesion['lesion_found']} area={lesion['lesion_area_pct']:.1f}%")
    except Exception as e:
        log.warning(f"  Lesion detection failed: {e}")
        import numpy as np
        lesion = {
            "lesion_found": False, "lesion_center": None, "bounding_box": None,
            "lesion_area_pct": 0.0, "multiple_lesions": False, "largest_contour_pixels": 0,
            "circularity": 0.5, "asymmetry": 0.5, "mask": np.array([]),
        }

    # ── Tier 4: Feature Extraction ────────────────────────────
    try:
        features = extract_features(img, lesion)
        pig_level = features.get("pigmentation_level", {}).get("level", "?")
        log.info(f"  Features: pigmentation={pig_level}")
    except Exception as e:
        log.warning(f"  Feature extraction failed: {e}")
        features = {"color": {}, "border": {}, "shape": {}, "surface": {}, "texture": {}, "pigmentation_level": {}}

    # ── Tier 5: ABCDE Analysis ────────────────────────────────
    try:
        abcde = analyse_abcde(img, lesion, features)
        log.info(f"  ABCDE: overall_concern={abcde.get('overall_concern', '?')}")
    except Exception as e:
        log.warning(f"  ABCDE analysis failed: {e}")
        abcde = {
            "asymmetry":  {"score": 0.0, "concern": "unknown", "description": "Analysis failed", "source": "error"},
            "border":     {"score": 0.0, "concern": "unknown", "description": "Analysis failed", "source": "error"},
            "color":      {"score": 0.0, "concern": "unknown", "description": "Analysis failed", "source": "error"},
            "diameter":   {"size_ratio_pct": 0.0, "concern": "unknown", "note": "", "description": "", "source": "error"},
            "evolution":  {"value": "unknown", "concern": "unknown", "description": "Single image only.", "source": "not_applicable"},
            "overall_concern": "unknown",
        }

    # ── Tier 6: Feature Vector ────────────────────────────────
    try:
        vector = build_feature_vector(features, abcde, skin, lesion)
        log.info(f"  Feature vector: {len(vector)} dimensions")
    except Exception as e:
        log.warning(f"  Feature vector build failed: {e}")
        vector = {}

    elapsed_ms = int((time.perf_counter() - t_start) * 1000)
    log.info(f"Vision engine END — {elapsed_ms}ms")

    result = {
        "image_quality":     quality,
        "skin_detection":    skin,
        "lesion_detection":  lesion,
        "clinical_features": features,
        "abcde_analysis":    abcde,
        "feature_vector":    vector,
        "_timing_ms":        elapsed_ms,
    }

    # Strip NumPy arrays and non-serialisable objects before returning
    return _clean_for_json(result)


# ─────────────────────────────────────────────────────────────
# CLI Entry Point (for testing standalone)
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SkinGuard AI — Clinical Vision Engine")
    parser.add_argument("--image", type=str, required=True, help="Local file path or URL to image")
    args = parser.parse_args()

    # Load image (same logic as predict.py)
    if args.image.startswith(("http://", "https://")):
        import urllib.request
        from io import BytesIO
        with urllib.request.urlopen(args.image, timeout=15) as resp:
            img = Image.open(BytesIO(resp.read())).convert("RGB")
    else:
        if not os.path.exists(args.image):
            print(json.dumps({"error": f"File not found: {args.image}"}))
            sys.exit(1)
        img = Image.open(args.image).convert("RGB")

    result = run_vision_engine(img, image_id=args.image)
    print(json.dumps(result, indent=2))
