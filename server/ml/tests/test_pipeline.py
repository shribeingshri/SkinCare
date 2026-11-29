"""
test_pipeline.py — Automated Unit & Integration Tests for the SkinCare ML Pipeline
"""

import os
import sys
import json
import unittest
import tempfile
import numpy as np
from PIL import Image

ML_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not os.path.exists(os.path.join(ML_DIR, "config.py")):
    ML_DIR = "/Volumes/Seagate Backup Plus Drive/projects/Skin Detecter AI upload /server/ml"
sys.path.insert(0, ML_DIR)

import config
from utils import assess_image_quality, load_classes
from augmentation import get_val_transform, get_inference_transform
from model import build_model, load_checkpoint_model
from similarity_retrieval import retrieve_similar_cases
from explainability import generate_gradcam_maps
import torch


class TestMLPipeline(unittest.TestCase):
    def test_val_and_inference_transforms_identical(self):
        t_val = get_val_transform()
        t_inf = get_inference_transform()
        arr = np.random.randint(40, 200, (300, 300, 3), dtype=np.uint8)
        img = Image.fromarray(arr)
        out_val = t_val(img)
        out_inf = t_inf(img)
        self.assertTrue(torch.allclose(out_val, out_inf))
        self.assertEqual(tuple(out_inf.shape), (3, config.IMAGE_SIZE, config.IMAGE_SIZE))

    def test_quality_gate_rejects_bad_images_and_passes_valid(self):
        black = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
        self.assertFalse(assess_image_quality(black)["ok"])

        white = Image.fromarray(np.full((256, 256, 3), 255, dtype=np.uint8))
        self.assertFalse(assess_image_quality(white)["ok"])

        tiny = Image.fromarray(np.random.randint(80, 180, (32, 32, 3), dtype=np.uint8))
        res_tiny = assess_image_quality(tiny)
        self.assertFalse(res_tiny["ok"])
        self.assertEqual(res_tiny["issue"], "low_resolution")

        rng = np.random.default_rng(42)
        textured = Image.fromarray(rng.integers(70, 210, (512, 512, 3), dtype=np.uint8))
        res_ok = assess_image_quality(textured)
        self.assertTrue(res_ok["ok"])
        self.assertGreater(res_ok["quality_score"], 0.3)

    def test_checkpoint_loads_and_gradcam_cleans_hooks(self):
        if not os.path.exists(config.BEST_MODEL_PATH) or not os.path.exists(config.CLASSES_JSON_PATH):
            self.skipTest("best_model.pth or classes.json not present in ML_DIR")

        classes_data = load_classes(config.CLASSES_JSON_PATH)
        num_classes = classes_data["num_classes"]
        self.assertEqual(num_classes, 10)

        model, meta = load_checkpoint_model(config.BEST_MODEL_PATH, torch.device("cpu"), expected_num_classes=num_classes)
        self.assertEqual(meta["num_classes"], 10)

        arr = np.random.randint(90, 210, (256, 256, 3), dtype=np.uint8)
        pil_img = Image.fromarray(arr)
        tensor = get_inference_transform()(pil_img).unsqueeze(0)
        cam_out = generate_gradcam_maps(model, tensor, pil_img, class_idx=0)
        self.assertTrue(cam_out["available"])
        self.assertTrue(cam_out["overlay"].startswith("data:image/jpeg;base64,"))

    def test_similarity_retrieval_returns_empty_honestly_when_missing(self):
        emb = np.ones(1536, dtype=np.float32) / np.sqrt(1536.0)
        res = retrieve_similar_cases(emb, k=5, index_path="/tmp/nonexistent_ref_idx_12345.npz")
        self.assertFalse(res["available"])
        self.assertEqual(res["top_matches"], [])
        self.assertEqual(res["max_similarity"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
