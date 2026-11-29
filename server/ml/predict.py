"""
predict.py — Modular Single-Image Inference Pipeline
====================================================
Pipeline stages:
  1. Class mapping & checkpoint validation (strict head-shape verification)
  2. EXIF-aware RGB image loading & validation
  3. Image quality gate (rejects blurry, tiny, dark, overexposed images)
  4. Skin presence & clinical vision feature extraction
  5. CNN classification + post-hoc temperature scaling calibration
  6. Uncertainty & entropy quantification
  7. Grad-CAM++ visual explanation
  8. Real cosine-similarity training case retrieval
  9. Unfabricated structured JSON output
"""

import os
import sys
import json
import math
import time
import logging
import argparse
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils import load_image, assess_image_quality, load_classes


def _get_inference_logger():
    logger = logging.getLogger("inference")
    if not logger.handlers:
        os.makedirs(config.LOGS_DIR, exist_ok=True)
        fh = logging.FileHandler(config.INFERENCE_LOG_PATH)
        ch = logging.StreamHandler(sys.stderr)
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        fh.setFormatter(fmt)
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    logger.setLevel(logging.INFO)
    return logger


log = _get_inference_logger()

_VISION_ENGINE = None


def _load_vision_engine():
    global _VISION_ENGINE
    if _VISION_ENGINE is None:
        from vision.vision_engine import run_vision_engine
        _VISION_ENGINE = run_vision_engine
    return _VISION_ENGINE


def _to_json_serializable(obj):
    if obj is None or isinstance(obj, (bool, str, int, float)):
        return obj
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "detach"):
        return obj.detach().cpu().numpy().tolist()
    if isinstance(obj, dict):
        return {str(k): _to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_serializable(x) for x in obj]
    return str(obj)


def _load_calibration_temperature() -> tuple:
    path = config.CALIBRATION_JSON_PATH
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
            if not data.get("skipped", True):
                temp = float(data.get("temperature", config.CALIBRATION_TEMP_DEFAULT))
                return max(0.25, min(10.0, temp)), True
        except Exception as e:
            log.warning(f"Failed to load calibration: {e}. Using T=1.0.")
    return config.CALIBRATION_TEMP_DEFAULT, False


def _load_model_version(backbone_name: str) -> str:
    try:
        with open(config.MODEL_METADATA_PATH) as f:
            meta = json.load(f)
        date = meta.get("training_date", "")[:10]
        acc = meta.get("top1_accuracy", meta.get("overall_accuracy", 0))
        arch = meta.get("model_architecture", backbone_name)
        return f"{arch}_{date}_acc{acc:.0f}" if date else arch
    except Exception:
        return backbone_name


def _emit_error(message: str, code: int = 1) -> None:
    print(json.dumps({"success": False, "error": message}))
    sys.exit(code)


def _emit_quality_rejection(issue: str, message: str, metrics: dict | None = None) -> None:
    print(json.dumps({
        "success": False,
        "image_quality": issue,
        "quality_message": message,
        "quality_rejection": True,
        "quality_metrics": metrics or {},
    }))
    sys.exit(0)


def _emit_skin_rejection(skin_info: dict | None = None) -> None:
    print(json.dumps({
        "success": False,
        "image_quality": "no_skin",
        "quality_message": (
            "No skin region detected in this image. Please upload a clear, well-lit "
            "close-up photograph of the affected skin area. Objects, documents, or "
            "non-skin photos cannot be analysed."
        ),
        "quality_rejection": True,
        "skin_detection": skin_info or {},
    }))
    sys.exit(0)


def _compute_uncertainty(probs_list: list, num_classes: int) -> dict:
    """Compute predictive Shannon entropy, normalized entropy, top margin, and uncertainty flag."""
    probs = np.array(probs_list, dtype=np.float64)
    sorted_probs = np.sort(probs)[::-1]
    top1 = float(sorted_probs[0]) if len(sorted_probs) > 0 else 0.0
    top2 = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
    margin = top1 - top2

    entropy = float(-np.sum([p * math.log2(p) for p in probs if p > 1e-12]))
    max_entropy = math.log2(max(num_classes, 2))
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    reasons = []
    if top1 < config.UNCERTAINTY_MIN_CONFIDENCE:
        reasons.append(f"Low top-class confidence ({top1:.0%})")
    if norm_entropy > config.UNCERTAINTY_ENTROPY_THRESHOLD:
        reasons.append(f"High predictive uncertainty across classes (entropy {norm_entropy:.2f})")
    if margin < config.UNCERTAINTY_MIN_MARGIN and top1 < 0.65:
        reasons.append(f"Close differential between top candidates (margin {margin:.0%})")

    return {
        "entropy": round(entropy, 4),
        "normalized_entropy": round(norm_entropy, 4),
        "top_margin": round(margin, 4),
        "is_uncertain": len(reasons) > 0,
        "reason": "; ".join(reasons) if reasons else "Clear visual signal relative to supported classes.",
    }


def _extract_real_visual_features(vision_result: dict | None) -> dict:
    """
    Build structured dermatological visual features exclusively from actual
    image measurements produced by the vision engine (never hardcoded by class).
    """
    if not vision_result:
        return {"available": False}

    abcde = vision_result.get("abcde_analysis", {})
    clinical = vision_result.get("clinical_features", {})
    lesion = vision_result.get("lesion_detection", {})

    color_feat = clinical.get("color", {})
    surface_feat = clinical.get("surface", {})
    texture_feat = clinical.get("texture", {})
    pig_feat = clinical.get("pigmentation_level", {})

    scaling_val = round(float(surface_feat.get("scaling", {}).get("value", 0.0)), 3)
    roughness_val = round(float(texture_feat.get("roughness", {}).get("value", 0.0)), 3)

    if scaling_val >= 0.35:
        surface_texture = "scaly"
    elif roughness_val >= 0.45:
        surface_texture = "rough"
    else:
        surface_texture = "smooth"

    return {
        "available": True,
        "lesion_found": bool(lesion.get("lesion_found", False)),
        "lesion_area_pct": round(float(lesion.get("lesion_area_pct", 0.0)), 2),
        "pigmentation": round(float(pig_feat.get("score", 0.0)), 3),
        "pigmentation_level": pig_feat.get("level", "unknown"),
        "redness": round(float(color_feat.get("redness", {}).get("value", 0.0)), 3),
        "dark_pigmentation": round(float(color_feat.get("black_pigmentation", {}).get("value", 0.0)), 3),
        "scaling": scaling_val,
        "crusting": round(float(surface_feat.get("crusting", {}).get("value", 0.0)), 3),
        "roughness": roughness_val,
        "asymmetry": round(float(abcde.get("asymmetry", {}).get("score", 0.0)), 3),
        "border_irregularity": round(float(abcde.get("border", {}).get("score", 0.0)), 3),
        "color_variation": round(float(abcde.get("color", {}).get("score", 0.0)), 3),
        "diameter_ratio_pct": round(float(abcde.get("diameter", {}).get("size_ratio_pct", 0.0)), 2),
        "surface_texture": surface_texture,
        "abcde_overall_concern": abcde.get("overall_concern", "unknown"),
    }


def run_inference(image_path_or_url: str, model_path: str | None = None) -> None:
    t_pipeline_start = time.perf_counter()

    # ── [Stage 1] Verify class mapping & model checkpoint ─────
    try:
        classes_data = load_classes(config.CLASSES_JSON_PATH)
        idx_to_class = {int(k): v for k, v in classes_data["idx_to_class"].items()}
        num_classes = int(classes_data["num_classes"])

        resolved_model_path = model_path or config.BEST_MODEL_PATH
        if not os.path.exists(resolved_model_path):
            _emit_error(f"Model weights not found at {resolved_model_path}. Run training.py first.")
            return
    except Exception as e:
        _emit_error(f"[Stage 1 Error] {e}")
        return

    # ── [Stage 2] Load & validate image ───────────────────────
    try:
        img = load_image(image_path_or_url)
    except Exception as e:
        _emit_error(f"[Stage 2 Error] Failed to load image: {e}")
        return

    # ── [Stage 3] Image quality assessment gate ───────────────
    try:
        quality = assess_image_quality(
            img,
            blur_threshold=config.INFERENCE_MIN_BLUR_VARIANCE,
            min_brightness=config.INFERENCE_MIN_BRIGHTNESS,
            max_brightness=config.INFERENCE_MAX_BRIGHTNESS,
            min_size_px=config.INFERENCE_MIN_SIZE_PX,
        )
        if not quality["ok"]:
            _emit_quality_rejection(quality["issue"], quality["message"], quality.get("metrics"))
            return
    except Exception as e:
        _emit_error(f"[Stage 3 Error] Quality assessment failed: {e}")
        return

    # ── [Stage 4] Skin presence & Clinical Vision Engine ──────
    vision_result = None
    try:
        vision_fn = _load_vision_engine()
        vision_result = vision_fn(img, image_id=image_path_or_url)
        if vision_result is not None:
            skin_info = vision_result.get("skin_detection", {})
            if skin_info.get("result") == "no_skin":
                _emit_skin_rejection(skin_info)
                return
    except Exception as e:
        log.warning(f"Vision engine warning (non-fatal): {e}")
        vision_result = None

    # ── [Stage 5] Load model & execute calibrated inference ───
    try:
        import torch
        from utils import get_device
        from augmentation import get_inference_transform
        from model import load_checkpoint_model

        device = get_device()
        model, ckpt_meta = load_checkpoint_model(
            resolved_model_path, device, expected_num_classes=num_classes
        )
        if ckpt_meta.get("idx_to_class"):
            idx_to_class = ckpt_meta["idx_to_class"]

        temperature, calibrated_ok = _load_calibration_temperature()
        transform = get_inference_transform()
        input_tensor = transform(img).unsqueeze(0).to(device)

        t_infer_start = time.perf_counter()
        with torch.no_grad():
            logits = model(input_tensor)
            calibrated_logits = logits / temperature
            probabilities = torch.softmax(calibrated_logits, dim=1)[0].cpu()
        inference_ms = int((time.perf_counter() - t_infer_start) * 1000)

        probs_list = probabilities.tolist()
        ranked = sorted(enumerate(probs_list), key=lambda x: x[1], reverse=True)

        top_k_preds = []
        for rank, (class_idx, prob) in enumerate(ranked[:config.TOP_K_PREDICTIONS], start=1):
            class_name = idx_to_class[class_idx]
            prob_rounded = round(float(prob), 4)
            conf_pct = round(float(prob) * 100.0, 1)
            if prob >= config.CONFIDENCE_HIGH:
                conf_label = "High"
            elif prob >= config.CONFIDENCE_MODERATE:
                conf_label = "Medium"
            else:
                conf_label = "Low"

            top_k_preds.append({
                "class": class_name,
                "disease": class_name.replace("_", " ").title(),
                "probability": prob_rounded,
                "confidence": prob_rounded,          # numeric [0, 1] for backend/DB consistency
                "confidence_label": conf_label,
                "confidence_pct": conf_pct,
                "rank": rank,
                "reason": config.DISEASE_DESCRIPTIONS.get(class_name, ""),
            })

        top_class = top_k_preds[0]["class"]
        top_class_idx = ranked[0][0]
        top_confidence = top_k_preds[0]["probability"]
        uncertainty = _compute_uncertainty(probs_list, num_classes)

        log.info(
            f"Classification complete: {top_class} ({top_confidence:.1%}) | "
            f"uncertain={uncertainty['is_uncertain']} | T={temperature:.3f}"
        )
    except Exception as e:
        log.error(f"Stage 5 error: {e}\n{traceback.format_exc()}")
        _emit_error(f"[Stage 5 Error] Classification error: {e}")
        return

    # ── [Stage 6] Grad-CAM++ Visual Explanation ───────────────
    t_gradcam_start = time.perf_counter()
    try:
        from explainability import generate_gradcam_maps
        gradcam_result = generate_gradcam_maps(model, input_tensor, img, class_idx=top_class_idx)
    except Exception as e:
        log.warning(f"Grad-CAM warning: {e}")
        gradcam_result = {"available": False, "error": str(e)}
    gradcam_ms = int((time.perf_counter() - t_gradcam_start) * 1000)

    # ── [Stage 7] Real Embedding & Similar Case Retrieval ─────
    t_sim_start = time.perf_counter()
    try:
        from similarity_retrieval import extract_embeddings, retrieve_similar_cases
        query_embedding = extract_embeddings(model, input_tensor)
        similar_cases_result = retrieve_similar_cases(query_embedding, k=5)
    except Exception as e:
        log.warning(f"Similarity retrieval warning: {e}")
        similar_cases_result = {"top_matches": [], "max_similarity": 0.0, "available": False, "error": str(e)}
    sim_search_ms = int((time.perf_counter() - t_sim_start) * 1000)

    # ── [Stage 8] Real Visual Features & Uncertainty Tier ─────
    visual_features = _extract_real_visual_features(vision_result)

    if top_confidence >= config.CONFIDENCE_HIGH and not uncertainty["is_uncertain"]:
        confidence_tier = "high"
    elif top_confidence >= config.CONFIDENCE_MODERATE:
        confidence_tier = "moderate"
    else:
        confidence_tier = "low"

    vision_quality_score = None
    if vision_result and isinstance(vision_result.get("image_quality"), dict):
        vision_quality_score = round(float(vision_result["image_quality"].get("score", 75)) / 100.0, 3)

    image_quality_score = vision_quality_score if vision_quality_score is not None else quality.get("quality_score", 0.75)
    total_ms = int((time.perf_counter() - t_pipeline_start) * 1000)

    result = {
        "success": True,
        "image_quality": "ok",
        "image_quality_score": image_quality_score,
        "quality_message": None,
        "quality_warnings": quality.get("warnings", []),
        "quality_metrics": quality.get("metrics", {}),
        "predictions": top_k_preds,
        "confidence_tier": confidence_tier,
        "top_class": top_class,
        "top_confidence": top_confidence,
        "uncertainty": uncertainty,
        "model_version": _load_model_version(ckpt_meta["backbone"]),
        "backbone": ckpt_meta["backbone"],
        "inference_time_ms": inference_ms,
        "pipeline_time_ms": total_ms,
        "calibrated": calibrated_ok,
        "calibration_temp": round(temperature, 4),
        "vision": vision_result,
        "gradcam": gradcam_result,
        "similar_cases": similar_cases_result.get("top_matches", []),
        "max_similarity": similar_cases_result.get("max_similarity", 0.0),
        "centroid_similarities": similar_cases_result.get("centroid_similarities", {}),
        "visual_features": visual_features,
        "performance_ms": {
            "inference": inference_ms,
            "gradcam": gradcam_ms,
            "similarity_search": sim_search_ms,
            "total_pipeline": total_ms,
        },
    }

    print(json.dumps(_to_json_serializable(result)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SkinCare AI — Image Classifier")
    parser.add_argument("--image", type=str, required=True, help="Local file path or URL to the skin lesion image")
    parser.add_argument("--model", type=str, default=None, help="Optional path to .pth model checkpoint")
    args = parser.parse_args()
    run_inference(args.image, model_path=args.model)
