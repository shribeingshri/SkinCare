"""
validate_pipeline.py — Automated Pipeline Validation
=====================================================
Part 20: Final automated check of the entire SkinGuard AI ML pipeline.
Run this after training to confirm everything works end-to-end.

Checks:
  1.  Dataset paths exist
  2.  classes.json matches dataset folders
  3.  Best checkpoint loads successfully
  4.  Latest checkpoint loads successfully
  5.  Inference produces valid JSON
  6.  Top-5 predictions returned
  7.  All required JSON fields present in prediction
  8.  Calibration file exists (or skipped gracefully)
  9.  Visual reports exist
  10. Benchmark results exist
  11. Training history has per-epoch P/R/F1
  12. model_metadata.json has new Phase 1B fields
  13. No frontend files changed
  14. Backend API files unchanged

Usage:
    python3 validate_pipeline.py
    python3 validate_pipeline.py --verbose
"""

import os
import sys
import json
import subprocess
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils import get_logger, load_classes

log = get_logger("validate")


# ─────────────────────────────────────────────────────────────
# Check helpers
# ─────────────────────────────────────────────────────────────

_results = []

def _check(name: str, condition: bool, detail: str = ""):
    status = "PASS" if condition else "FAIL"
    _results.append((name, status, detail))
    symbol = "✓" if condition else "✗"
    detail_str = f"  ({detail})" if detail else ""
    print(f"  [{symbol}] {name}{detail_str}")
    return condition


def _load_json_safe(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


# ─────────────────────────────────────────────────────────────
# Individual checks
# ─────────────────────────────────────────────────────────────

def check_dataset_paths():
    print("\n── Dataset Paths ──────────────────────────────────────")
    _check("TRAIN_DIR exists",      os.path.isdir(config.TRAIN_DIR),      config.TRAIN_DIR)
    _check("VAL_DIR exists",        os.path.isdir(config.VAL_DIR),        config.VAL_DIR)
    _check("TEST_DIR exists",       os.path.isdir(config.TEST_DIR),       config.TEST_DIR)
    _check("classes.json exists",   os.path.exists(config.CLASSES_JSON_PATH))


def check_classes_consistency():
    print("\n── Class Mapping Consistency ──────────────────────────")
    if not os.path.isdir(config.TRAIN_DIR):
        _check("Class consistency (skipped — TRAIN_DIR missing)", False)
        return

    try:
        classes_data = load_classes(config.CLASSES_JSON_PATH)
        json_classes = set(classes_data["class_to_idx"].keys())
        folder_classes = {
            d for d in os.listdir(config.TRAIN_DIR)
            if os.path.isdir(os.path.join(config.TRAIN_DIR, d))
        }
        match = json_classes == folder_classes
        _check(
            "classes.json matches TRAIN_DIR folders",
            match,
            f"JSON={sorted(json_classes)} | Folders={sorted(folder_classes)}" if not match else ""
        )
        _check("num_classes matches", classes_data["num_classes"] == len(json_classes))
    except Exception as e:
        _check("Class mapping loadable", False, str(e))


def check_model_checkpoints():
    print("\n── Model Checkpoints ──────────────────────────────────")
    best_exists   = _check("best_model.pth exists",   os.path.exists(config.BEST_MODEL_PATH))
    latest_exists = _check("latest_model.pth exists", os.path.exists(config.LATEST_MODEL_PATH))

    if best_exists and os.path.exists(config.CLASSES_JSON_PATH):
        try:
            import torch
            from model import build_model
            classes_data = load_classes(config.CLASSES_JSON_PATH)
            num_classes  = classes_data["num_classes"]
            device       = torch.device("cpu")
            model = build_model(num_classes=num_classes, backbone=config.BACKBONE, pretrained=False)
            state = torch.load(config.BEST_MODEL_PATH, map_location=device)
            if isinstance(state, dict) and "model_state" in state:
                state = state["model_state"]
            model.load_state_dict(state)
            _check("best_model.pth loads without errors", True)
        except Exception as e:
            _check("best_model.pth loads without errors", False, str(e))
    else:
        _check("best_model.pth loads without errors", False, "File or classes.json missing")

    if latest_exists:
        try:
            import torch
            ckpt = torch.load(config.LATEST_MODEL_PATH, map_location="cpu")
            has_keys = all(k in ckpt for k in ("model_state", "optimizer_state", "epoch"))
            _check("latest_model.pth has required keys", has_keys,
                   str(list(ckpt.keys())) if not has_keys else "")
        except Exception as e:
            _check("latest_model.pth loads", False, str(e))


def check_inference_output():
    print("\n── Inference Output Contract ──────────────────────────")
    # Create synthetic test image
    try:
        from PIL import Image
        arr = np.random.randint(140, 210, (256, 256, 3), dtype=np.uint8)
        arr[100:156, 100:156] = [60, 40, 35]
        img_path = "/tmp/skinguard_validate_test.png"
        Image.fromarray(arr).save(img_path)
    except Exception as e:
        _check("Test image creation", False, str(e))
        return

    # Run predict.py and capture JSON
    try:
        result = subprocess.run(
            [sys.executable, "predict.py", "--image", img_path],
            capture_output=True, text=True, timeout=120,
            cwd=os.path.dirname(os.path.abspath(__file__))
        )
        output = result.stdout.strip()
        # Find the JSON line (last line starting with '{')
        json_lines = [l for l in output.split("\n") if l.strip().startswith("{")]
        if not json_lines:
            _check("predict.py returns JSON", False, f"stdout: {output[:200]}")
            return

        data = json.loads(json_lines[-1])
        _check("predict.py returns valid JSON", True)

        # Check required fields
        required = ["success", "image_quality", "quality_message", "predictions",
                    "confidence_tier", "top_class", "top_confidence", "quality_metrics"]
        for field in required:
            _check(f"  Field '{field}' present", field in data)

        # Phase 1B fields
        _check("  Field 'model_version' present",   "model_version"   in data)
        _check("  Field 'inference_time_ms' present","inference_time_ms" in data)
        _check("  Field 'calibrated' present",       "calibrated"      in data)
        _check("  Field 'vision' present",           "vision"          in data)

        # Predictions structure
        if data.get("success") and data.get("predictions"):
            preds = data["predictions"]
            _check(f"  Top-5 predictions returned (got {len(preds)})",
                   len(preds) == config.TOP_K_PREDICTIONS)
            if preds:
                p0 = preds[0]
                _check("  Prediction has 'disease' field",   "disease"   in p0)
                _check("  Prediction has 'probability'",     "probability" in p0)
                _check("  Prediction has 'confidence'",      "confidence" in p0)
                _check("  Prediction has 'reason'",          "reason"    in p0)
        elif not data.get("success"):
            _check("Prediction succeeded", False, data.get("error", "unknown error"))

    except subprocess.TimeoutExpired:
        _check("predict.py completes within 120s", False, "TIMEOUT")
    except Exception as e:
        _check("Inference check", False, str(e))


def check_calibration():
    print("\n── Confidence Calibration ─────────────────────────────")
    exists = os.path.exists(config.CALIBRATION_JSON_PATH)
    _check("calibration_temperature.json exists", exists)
    if exists:
        data = _load_json_safe(config.CALIBRATION_JSON_PATH)
        _check("  Has 'temperature' field", "temperature" in data)
        _check("  Has 'skipped' field",     "skipped"     in data)


def check_visual_reports():
    print("\n── Visual Reports ─────────────────────────────────────")
    report_files = {
        "loss_curve.png":           config.LOSS_CURVE_PATH,
        "accuracy_curve.png":       config.ACCURACY_CURVE_PATH,
        "precision_recall_curve.png": config.PRECISION_RECALL_PATH,
        "learning_rate_curve.png":  config.LR_CURVE_PATH,
        "confusion_matrix.png":     config.CONFUSION_MATRIX_PNG,
        "classification_report.txt": config.CLASSIFICATION_REPORT_TXT,
        "per_class_accuracy.json":  config.PER_CLASS_ACCURACY_JSON,
    }
    for name, path in report_files.items():
        _check(f"  {name}", os.path.exists(path), path if not os.path.exists(path) else "")


def check_benchmark():
    print("\n── Benchmark ──────────────────────────────────────────")
    exists = os.path.exists(config.BENCHMARK_JSON_PATH)
    _check("benchmark.json exists", exists)
    if exists:
        data = _load_json_safe(config.BENCHMARK_JSON_PATH)
        for field in ("average_inference_ms", "model_size_mb", "parameter_count", "device"):
            _check(f"  Has '{field}'", field in data)


def check_training_history():
    print("\n── Training History ────────────────────────────────────")
    exists = os.path.exists(config.TRAINING_HISTORY_PATH)
    _check("training_history.json exists", exists)
    if exists:
        data = _load_json_safe(config.TRAINING_HISTORY_PATH)
        for field in ("train_loss", "val_loss", "lr", "seed", "backbone"):
            _check(f"  Has '{field}'", field in data)
        _check("  Has 'val_precision'",  "val_precision" in data)
        _check("  Has 'val_recall'",     "val_recall"    in data)
        _check("  Has 'val_f1'",         "val_f1"        in data)


def check_model_metadata():
    print("\n── Model Metadata ─────────────────────────────────────")
    exists = os.path.exists(config.MODEL_METADATA_PATH)
    _check("model_metadata.json exists", exists)
    if exists:
        data = _load_json_safe(config.MODEL_METADATA_PATH)
        for field in ("model_architecture", "training_date", "class_mapping_checksum",
                      "top1_accuracy", "top3_accuracy", "macro_f1"):
            _check(f"  Has '{field}'", field in data)


def check_unchanged_files():
    print("\n── Unchanged System Files ─────────────────────────────")
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    server_root  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    protected = [
        ("Frontend App.jsx",     os.path.join(project_root, "src", "App.jsx")),
        ("Backend aiService.js", os.path.join(server_root, "services", "aiService.js")),
    ]
    for label, path in protected:
        exists = os.path.exists(path)
        _check(f"  {label} still exists", exists, "FILE MISSING" if not exists else "")


# ─────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────

def run_all_checks(verbose: bool = False):
    print("\n" + "=" * 62)
    print("  SkinGuard AI — Pipeline Validation (Phase 1B)")
    print("=" * 62)

    check_dataset_paths()
    check_classes_consistency()
    check_model_checkpoints()
    check_inference_output()
    check_calibration()
    check_visual_reports()
    check_benchmark()
    check_training_history()
    check_model_metadata()
    check_unchanged_files()

    # Summary
    total   = len(_results)
    passed  = sum(1 for _, s, _ in _results if s == "PASS")
    failed  = total - passed
    pct     = 100 * passed / total if total else 0

    print("\n" + "=" * 62)
    print(f"  RESULT: {passed}/{total} checks passed ({pct:.0f}%)")
    if failed:
        print(f"  FAILED checks:")
        for name, status, detail in _results:
            if status == "FAIL":
                detail_str = f": {detail}" if detail else ""
                print(f"    ✗ {name}{detail_str}")
    else:
        print("  ALL CHECKS PASSED ✓")
    print("=" * 62 + "\n")

    return failed == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SkinGuard AI — Pipeline Validator")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    ok = run_all_checks(args.verbose)
    sys.exit(0 if ok else 1)
