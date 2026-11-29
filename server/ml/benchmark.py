"""
benchmark.py — Inference Performance Benchmark
===============================================
Measures preprocessing + forward pass latency, model file size, parameter count,
and RSS memory footprint on the active device (MPS/CUDA/CPU).
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from utils import get_logger, get_device, load_classes, save_json
from augmentation import get_inference_transform
from model import load_checkpoint_model, count_parameters

log = get_logger("benchmark")


def _get_ram_mb() -> float:
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        return round(proc.memory_info().rss / (1024 ** 2), 2)
    except ImportError:
        return 0.0


def _make_test_image() -> Image.Image:
    arr = np.uint8(np.random.randint(100, 200, (256, 256, 3)))
    return Image.fromarray(arr)


def run_benchmark(model_path: str | None = None, n_runs: int | None = None) -> dict:
    if model_path is None:
        model_path = config.BEST_MODEL_PATH
    if n_runs is None:
        n_runs = config.BENCHMARK_N_RUNS

    result = {
        "model_path": model_path,
        "backbone": config.BACKBONE,
        "n_runs": n_runs,
        "device": "unknown",
        "model_size_mb": 0.0,
        "parameter_count": 0,
        "trainable_parameters": 0,
        "average_preprocess_ms": 0.0,
        "average_inference_ms": 0.0,
        "average_pipeline_ms": 0.0,
        "std_inference_ms": 0.0,
        "min_inference_ms": 0.0,
        "max_inference_ms": 0.0,
        "ram_before_mb": _get_ram_mb(),
        "ram_after_mb": 0.0,
        "skipped": False,
        "reason": None,
        "benchmarked_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    if not os.path.exists(model_path):
        result["skipped"] = True
        result["reason"] = "Model weights file not found."
        save_json(result, config.BENCHMARK_JSON_PATH)
        return result

    result["model_size_mb"] = round(os.path.getsize(model_path) / (1024 ** 2), 2)

    try:
        classes_data = load_classes(config.CLASSES_JSON_PATH)
        num_classes = classes_data["num_classes"]
    except FileNotFoundError as e:
        result["skipped"] = True
        result["reason"] = str(e)
        save_json(result, config.BENCHMARK_JSON_PATH)
        return result

    device = get_device()
    result["device"] = str(device)

    try:
        model, ckpt_meta = load_checkpoint_model(model_path, device, expected_num_classes=num_classes)
        result["backbone"] = ckpt_meta["backbone"]
    except Exception as e:
        result["skipped"] = True
        result["reason"] = str(e)
        save_json(result, config.BENCHMARK_JSON_PATH)
        return result

    params = count_parameters(model)
    result["parameter_count"] = params["total"]
    result["trainable_parameters"] = params["trainable"]

    transform = get_inference_transform()
    dummy_tensor = transform(_make_test_image()).unsqueeze(0).to(device)
    for _ in range(5):
        with torch.no_grad():
            _ = model(dummy_tensor)

    preprocess_times, inference_times = [], []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        tensor = transform(_make_test_image()).unsqueeze(0).to(device)
        t1 = time.perf_counter()
        preprocess_times.append((t1 - t0) * 1000)

        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        with torch.no_grad():
            _ = model(tensor)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        inference_times.append((t3 - t2) * 1000)

    inf_arr = np.array(inference_times)
    pre_arr = np.array(preprocess_times)

    result["average_preprocess_ms"] = round(float(pre_arr.mean()), 3)
    result["average_inference_ms"] = round(float(inf_arr.mean()), 3)
    result["average_pipeline_ms"] = round(float((inf_arr + pre_arr).mean()), 3)
    result["std_inference_ms"] = round(float(inf_arr.std()), 3)
    result["min_inference_ms"] = round(float(inf_arr.min()), 3)
    result["max_inference_ms"] = round(float(inf_arr.max()), 3)
    result["ram_after_mb"] = _get_ram_mb()

    os.makedirs(config.TRAINING_REPORTS_DIR, exist_ok=True)
    save_json(result, config.BENCHMARK_JSON_PATH)
    log.info(
        f"Benchmark [{result['backbone']} on {result['device']}]: "
        f"avg_infer={result['average_inference_ms']:.1f}ms | size={result['model_size_mb']}MB"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SkinCare AI — Inference Benchmark")
    parser.add_argument("--model", type=str, default=config.BEST_MODEL_PATH)
    parser.add_argument("--runs", type=int, default=config.BENCHMARK_N_RUNS)
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args.model, args.runs), indent=2))
