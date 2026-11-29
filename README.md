# SkinCare AI — Local ML Skin Condition Assessment & Adaptive Consultation

A modular, locally deployable skin condition assessment application combining a **PyTorch CNN image classifier**, **image quality & skin presence gates**, **Grad-CAM++ visual explanations**, **cosine-similarity training retrieval**, and a **local Bayesian information-gain adaptive symptom questionnaire**.

> **Medical Disclaimer:** SkinCare AI is an educational and informational screening aid only. It does **not** provide a medical diagnosis or replace evaluation by a licensed dermatologist or healthcare professional.

---

## Architecture Overview

```text
Image Upload
  → Image Validation & EXIF Normalization (utils.py)
  → Image Quality Gate (canonical 256×256 blur, brightness, contrast, resolution)
  → Skin Presence & Clinical Vision Engine (vision/skin_detection.py, lesion_detection.py, feature_extractor.py, abcde.py)
  → PyTorch CNN Classifier (EfficientNet-B3 / ResNet-18 / MobileNetV3 / DenseNet-121)
  → Post-Hoc Temperature Calibration & Uncertainty Estimation (entropy + margin)
  → Grad-CAM++ & Real Cosine-Similarity Reference Retrieval
  → Bayesian Adaptive Symptom Questionnaire (evidenceFusion.js + questionBank.json)
  → Updated Differential Assessment, Red-Flag Escalation & Dermatology Guidance
```

### Supported Skin Conditions (10 Classes)

| Class ID | Condition |
|---|---|
| `atopic_dermatitis` | Atopic Dermatitis |
| `basal_cell_carcinoma` | Basal Cell Carcinoma |
| `benign_keratosis` | Benign Keratosis-like Lesion |
| `eczema` | Eczema (Dermatitis) |
| `melanocytic_nevus` | Melanocytic Nevus (Mole) |
| `melanoma` | Melanoma |
| `psoriasis` | Psoriasis |
| `seborrheic_keratosis` | Seborrheic Keratosis |
| `tinea` | Tinea (Fungal Infection) |
| `warts` | Verruca (Warts) |

---

## Project Structure

- `server/ml/` — Training, preprocessing, augmentation, model factory, calibration, evaluation, Grad-CAM++, similarity retrieval, and inference (`predict.py`)
- `server/data/` — Structured clinical knowledge base (`diseaseKnowledge.json`) and 19-question adaptive symptom bank (`questionBank.json`)
- `server/services/` — Local Bayesian evidence fusion (`evidenceFusion.js`), local narrative builder (`consultService.js`), and PyTorch bridge (`aiService.js`)
- `server/routes/` — Express API routes (`/api/upload`, `/api/analyze/classify`, `/api/analyze/consult/*`, `/api/analyze/model-info`)
- `server/tests/` — Unit & adaptive questionnaire test suites (`node --test server/tests/*.test.js`)
- `src/` — React + Vite frontend (`Upload.jsx`, `AdaptiveConsult.jsx`, `Results.jsx`, `Dashboard.jsx`)

---

## Measured Training Progress (So Far)

- **10-Class ResNet-18 Baseline** (1,629 held-out test images):
  - Top-1 Accuracy: `72.13%` | Top-3 Accuracy: `93.62%` | Macro F1: `0.6877` | Weighted F1: `0.7208`
- **10-Class EfficientNet-B3 Primary** (paused at Epoch 7 of 10 fine-tuning on Apple M3 MPS):
  - Epoch 7 Validation Accuracy: `76.99%` | Macro F1: `0.7406` | Top-3 Accuracy: `94.2%`

> Note: Large model checkpoints (`*.pth`) and datasets (`server/ml/datasets/`) are excluded from Git via `.gitignore`. Train locally using the commands below to generate `server/ml/best_model.pth`, `calibration_temperature.json`, `reference_embeddings.npz`, and test evaluation reports.

---

## Local Setup & Commands

### 1. Install Dependencies

```bash
# Frontend
npm install

# Backend
cd server && npm install
cp .env.example .env
```

Python dependencies required for `server/ml/`: `torch`, `torchvision`, `numpy`, `pillow`, `scipy`, `matplotlib`, `scikit-learn`.

### 2. Train, Calibrate & Evaluate ML Model

```bash
cd server/ml
python3 training.py --backbone efficientnet_b3 --batch-size 16 --epochs 10 --warmup-epochs 1
python3 calibration.py
python3 evaluation.py
```

### 3. Run Tests

```bash
# Backend & adaptive questionnaire unit tests
node --test server/tests/*.test.js

# ML pipeline unit tests
python3 server/ml/tests/test_pipeline.py
```

### 4. Run Development Servers

```bash
# Terminal 1: Backend API (default port 5002)
cd server && npm run dev

# Terminal 2: Frontend Vite dev server (port 5173, proxies /api -> localhost:5002)
npm run dev
```
