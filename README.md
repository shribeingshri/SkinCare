# SkinCare AI

**Local-First Dermatological Image Screening, Explainable Vision Pipeline, and Bayesian Adaptive Symptom Consultation**

[![React](https://img.shields.io/badge/React-19.2-61DAFB?logo=react&logoColor=white)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8.0-646CFF?logo=vite&logoColor=white)](https://vite.dev/)
[![Node.js](https://img.shields.io/badge/Node.js-Express%204-339933?logo=node.js&logoColor=white)](https://expressjs.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CNN%20Pipeline-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MongoDB](https://img.shields.io/badge/MongoDB-Mongoose%208-47A248?logo=mongodb&logoColor=white)](https://www.mongodb.com/)

> **Medical Disclaimer:** SkinCare AI is an educational and informational screening aid only. It does **not** provide a medical diagnosis, clinical advice, or treatment plan, and it is **not** a substitute for evaluation by a licensed dermatologist or healthcare professional.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement & Why It Matters](#problem-statement--why-it-matters)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [AI/ML & Clinical Vision Pipeline](#aiml--clinical-vision-pipeline)
- [Adaptive Bayesian Consultation Engine](#adaptive-bayesian-consultation-engine)
- [Database Design](#database-design)
- [API Documentation](#api-documentation)
- [Training Progress & Visual Reports](#training-progress--visual-reports)
- [Installation & Local Setup](#installation--local-setup)
- [Project Structure](#project-structure)
- [Testing & Validation](#testing--validation)
- [Security Considerations](#security-considerations)
- [Current Limitations & Roadmap](#current-limitations--roadmap)
- [Contributing](#contributing)

---

## Project Overview

**SkinCare AI** is a full-stack, locally deployable dermatological screening application that combines computer vision, calibrated deep learning, visual explainability, and an adaptive clinical symptom questionnaire.

Rather than relying on a single opaque image classification score, the platform runs a multi-stage pipeline:
1. **Image Quality & Skin Presence Gates** validate resolution, blur, brightness, contrast, and skin/lesion presence before inference.
2. **PyTorch CNN Classification** evaluates 10 common skin conditions with post-hoc temperature scaling and uncertainty estimation (entropy + margin).
3. **Visual Explainability & Retrieval** generates Grad-CAM++ heatmaps, ABCDE morphological descriptors, and cosine-similarity reference matches from training embeddings.
4. **Bayesian Adaptive Consultation** fuses visual probabilities with patient-reported symptoms using a 19-question clinical bank (`server/data/questionBank.json`), information-gain question ranking, contradiction detection, and red-flag escalation.

---

## Problem Statement & Why It Matters

Skin conditions are among the most common reasons for primary care visits, yet access to dermatologists is often delayed by long wait times or geographic barriers. At the same time, naive "AI skin checker" apps frequently suffer from:
- **Garbage-in, garbage-out:** Classifying blurry, poorly lit, or non-skin images without quality checks.
- **Overconfident predictions:** Outputting uncalibrated softmax probabilities without uncertainty bounds.
- **Zero clinical context:** Ignoring patient history, symptom duration, itching, bleeding, or systemic red flags.
- **Black-box outputs:** Providing a label without explaining *where* the model looked or *why* it reached a conclusion.

SkinCare AI addresses these gaps by pairing a gated, calibrated local PyTorch vision pipeline with a transparent Bayesian symptom-fusion engine—all runnable locally without sending sensitive images to third-party LLM APIs.

---

## Key Features

- **Multi-Stage Image Quality & Skin Gates:** Rejects low-resolution, blurry, over/underexposed, or non-skin images before running CNN inference (`server/ml/vision/quality.py`, `skin_detection.py`).
- **10-Class Dermatological Classifier:** Supports `EfficientNet-B3`, `ResNet-18`, `MobileNetV3-Large`, and `DenseNet-121` backbones (`server/ml/model.py`).
- **Uncertainty & Calibration:** Post-hoc temperature scaling (`calibration.py`), Shannon entropy, and top-2 margin analysis to flag ambiguous cases.
- **Explainable AI (XAI):** Grad-CAM++ saliency overlays (`explainability.py`), ABCDE asymmetry/border/color/diameter/evolution heuristics (`vision/abcde.py`), and cosine-similarity reference retrieval (`similarity_retrieval.py`).
- **Bayesian Adaptive Questionnaire:** Dynamically selects the highest information-gain follow-up questions (`evidenceFusion.js`), detects contradictory answers, and halts automatically when stop conditions are met.
- **Red-Flag Escalation:** Surfaces urgent dermatological care guidance when high-risk patterns or red-flag symptoms are detected.
- **Doctor Finder & History Dashboard:** Optional Google Places API integration for nearby dermatologists (`server/routes/doctors.js`) and persistent scan history for authenticated users (`server/routes/history.js`).
- **Zero-Config Local Persistence:** Automatically falls back to `mongodb-memory-server` and local disk uploads if external MongoDB or Cloudinary credentials are not configured.

---

## System Architecture

```mermaid
flowchart TD
    User([User / Browser]) -->|React 19 + Vite| FE[Frontend SPA<br/>Upload · Consult · Results · Dashboard]
    FE -->|/api/* proxy| API[Express.js API Server<br/>Port 5002]

    subgraph Backend [Node.js / Express Backend]
        API --> Auth[Auth & Rate Limiter<br/>JWT · Google OAuth · Helmet]
        API --> UploadSvc[Image Service<br/>Multer · Local / Cloudinary]
        API --> AISvc[AI Service Bridge<br/>child_process → Python]
        API --> Fusion[Bayesian Evidence Fusion<br/>evidenceFusion.js · questionBank.json]
        API --> ConsultSvc[Consult Narrative Builder<br/>consultService.js · diseaseKnowledge.json]
        API --> DB[(MongoDB / In-Memory<br/>Mongoose 8)]
    end

    subgraph ML [Local Python ML Pipeline - server/ml/]
        AISvc -->|predict.py| Quality[Quality & Skin Gates<br/>256x256 · Blur · Exposure · Skin]
        Quality --> CNN[PyTorch CNN<br/>EfficientNet-B3 / ResNet-18]
        CNN --> Calib[Temperature Calibration<br/>& Uncertainty]
        CNN --> XAI[Grad-CAM++ &<br/>Cosine Similarity Retrieval]
    end
```

### Frontend Architecture
Built with **React 19**, **Vite 8**, and **React Router 7** (`src/App.jsx`), organized into seven focused routes:

| Route | Component | Purpose |
|---|---|---|
| `/` | `Landing.jsx` | Project overview, clinical disclaimer, and entry point |
| `/auth` | `Auth.jsx` | Google OAuth 2.0 sign-in, `/auth/callback` token handling, and guest entry |
| `/upload` | `Upload.jsx` | Image upload, drag-and-drop, and quality-gated classification |
| `/consult` | `AdaptiveConsult.jsx` | Interactive Bayesian symptom questionnaire |
| `/results` | `Results.jsx` | Differential probabilities, Grad-CAM++ heatmap, ABCDE metrics, and guidance |
| `/doctor` | `Doctor.jsx` | Nearby dermatologist lookup |
| `/dashboard` | `Dashboard.jsx` | Protected scan history and saved consultations (requires sign-in) |

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 19.2, Vite 8.0, React Router DOM 7.14, Lucide React |
| **Backend** | Node.js (ESM), Express 4.21, Helmet 8, CORS, `express-rate-limit`, Winston |
| **Authentication** | Passport.js, `passport-google-oauth20`, `jsonwebtoken`, `bcryptjs` |
| **Database** | MongoDB, Mongoose 8.9, `mongodb-memory-server` (automatic local fallback) |
| **File Storage** | Multer 1.4, Cloudinary 2.5 (optional; falls back to local `uploads/`) |
| **ML & Vision** | Python 3, PyTorch, Torchvision, NumPy, Pillow, SciPy, scikit-learn, Matplotlib |
| **Testing** | Node.js built-in test runner (`node --test`), Python `unittest` |

---

## AI/ML & Clinical Vision Pipeline

The Python ML pipeline lives in `server/ml/` and is invoked by the Node.js backend via `server/services/aiService.js`:

1. **Image Validation & EXIF Normalization (`utils.py`):** Strips unsafe metadata and normalizes orientation.
2. **Quality Gate (`vision/quality.py`):** Evaluates canonical `256×256` resolution, Laplacian blur variance, brightness, and contrast.
3. **Skin & Lesion Detection (`vision/skin_detection.py`, `vision/lesion_detection.py`):** Verifies skin presence and segments candidate lesion regions.
4. **Morphological & ABCDE Features (`vision/feature_extractor.py`, `vision/abcde.py`):** Extracts color, border, and asymmetry descriptors.
5. **CNN Inference (`model.py`, `predict.py`):** Runs forward pass on `EfficientNet-B3` (primary) or `ResNet-18` / `MobileNetV3` / `DenseNet-121`.
6. **Calibration & Explainability (`calibration.py`, `explainability.py`, `similarity_retrieval.py`):** Applies temperature scaling, computes entropy/margin uncertainty, generates Grad-CAM++ overlays, and retrieves nearest training-set reference embeddings.

### Supported Skin Conditions (10 Classes)

Defined in [`server/ml/classes.json`](server/ml/classes.json):

| Index | Class ID | Condition |
|---|---|---|
| 0 | `atopic_dermatitis` | Atopic Dermatitis |
| 1 | `basal_cell_carcinoma` | Basal Cell Carcinoma |
| 2 | `benign_keratosis` | Benign Keratosis-like Lesion |
| 3 | `eczema` | Eczema (Dermatitis) |
| 4 | `melanocytic_nevus` | Melanocytic Nevus (Mole) |
| 5 | `melanoma` | Melanoma |
| 6 | `psoriasis` | Psoriasis |
| 7 | `seborrheic_keratosis` | Seborrheic Keratosis |
| 8 | `tinea` | Tinea (Fungal Infection) |
| 9 | `warts` | Verruca (Warts) |

---

## Adaptive Bayesian Consultation Engine

Located in `server/services/evidenceFusion.js` and `server/services/consultService.js`, the consultation engine refines the CNN's visual prior using structured clinical evidence:

```mermaid
sequenceDiagram
    participant UI as AdaptiveConsult.jsx
    participant API as /api/analyze/consult/*
    participant EF as evidenceFusion.js
    participant KB as questionBank.json &<br/>diseaseKnowledge.json

    UI->>API: POST /consult/start (visualTopK, sessionId)
    API->>EF: Initialize prior distribution
    EF->>KB: Rank 19 questions by Expected Information Gain
    API-->>UI: First high-gain question

    loop Until Stop Condition Met
        UI->>API: POST /consult/next (questionId, answer)
        API->>EF: Bayesian posterior update + contradiction check
        EF-->>API: Updated probabilities & next question (or stop)
        API-->>UI: Next question or ready-to-finalize flag
    end

    UI->>API: POST /consult/finalize
    API-->>UI: Final differential, red-flag escalation & guidance
```

---

## Database Design

Mongoose schemas in `server/models/` manage user accounts, uploads, consultations, and audit trails:

- **`User.js`:** Local and Google OAuth user profiles.
- **`Upload.js`:** Uploaded image metadata and storage references (local or Cloudinary).
- **`Diagnosis.js`:** Top-K predicted conditions, confidence scores, and quality gate results.
- **`SymptomResponse.js`:** Individual question-answer pairs recorded during consultation.
- **`ConsultSession.js`:** Full consultation state, `roundSchema` history, and `auditEventSchema` logs.
- **`GuestUsage.js`:** Tracks anonymous upload quotas (`GUEST_MAX_UPLOADS`).

---

## API Documentation

All routes are mounted in `server/server.js` under `/api`:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/auth/google` | Initiate Google OAuth 2.0 login |
| `GET` | `/api/auth/google/callback` | Google OAuth callback |
| `GET` | `/api/auth/me` | Get current authenticated user |
| `POST` | `/api/upload` | Upload skin image (Multer + local/Cloudinary) |
| `GET` | `/api/upload/file/:filename` | Serve locally stored upload |
| `POST` | `/api/analyze` | Legacy/unified image analysis endpoint |
| `GET` | `/api/analyze/model-info` | Return active ML model metadata and status |
| `POST` | `/api/analyze/classify` | Run quality gates + PyTorch CNN classification |
| `POST` | `/api/analyze/consult/start` | Initialize Bayesian adaptive consultation |
| `POST` | `/api/analyze/consult/next` | Submit symptom answer and get next ranked question |
| `POST` | `/api/analyze/consult/finalize` | Finalize consultation and generate guidance |
| `GET` | `/api/history` | List authenticated user's past scans (`requireAuth`) |
| `GET` | `/api/history/:id` | Get detailed scan/consultation record (`requireAuth`) |
| `GET` | `/api/doctors` | Search nearby dermatologists (optional Google Places API) |

---

## Training Progress & Visual Reports

Measured results from the repository's initial training runs:

- **10-Class ResNet-18 Baseline** (1,629 held-out test images):
  - Top-1 Accuracy: `72.13%` | Top-3 Accuracy: `93.62%` | Macro F1: `0.6877` | Weighted F1: `0.7208`
- **10-Class EfficientNet-B3 Primary** (paused at Epoch 7 of 10 fine-tuning on Apple M3 MPS):
  - Epoch 7 Validation Accuracy: `76.99%` | Macro F1: `0.7406` | Top-3 Accuracy: `94.2%`

### Evaluation Priorities for Skin Screening

Because SkinCare AI is a **screening aid only** (never a diagnostic tool), aggregate accuracy alone is insufficient. Ongoing evaluation focuses on:
1. **Independent Held-Out Evaluation:** Completing full 10-epoch training and evaluating `EfficientNet-B3` on an independent, non-overlapping test split rather than relying on partial validation checkpoints.
2. **Per-Condition Recall for Serious Conditions:** Prioritizing sensitivity (recall) and false-negative analysis for high-risk classes such as `melanoma` and `basal_cell_carcinoma` over overall accuracy.
3. **Stratified Performance Across Skin Tones & Image Conditions:** Measuring model calibration and recall across diverse skin tones (e.g., Fitzpatrick skin types) and real-world lighting/camera conditions.

> **Reproducible Model Setup:** Large model checkpoints (`*.pth`), `reference_embeddings.npz`, and datasets (`server/ml/datasets/`) are excluded from Git via `.gitignore`. If `best_model.pth` is not present, `predict.py` and `/api/analyze/classify` return a clear, structured error (`Model weights not found... Run training.py first.`) rather than fabricating predictions. Train locally using the commands below to generate `best_model.pth`, `calibration_temperature.json`, `reference_embeddings.npz`, and evaluation reports.

### Training & Evaluation Artifacts

| Confusion Matrix | Accuracy Curve |
|---|---|
| ![Confusion Matrix](server/ml/reports/confusion_matrix.png) | ![Accuracy Curve](server/ml/reports/accuracy_curve.png) |

| Loss Curve | Learning Rate Curve |
|---|---|
| ![Loss Curve](server/ml/reports/loss_curve.png) | ![Learning Rate Curve](server/ml/reports/learning_rate_curve.png) |

---

## Installation & Local Setup

### Prerequisites
- **Node.js** (v18+ recommended; tested with v22.19.0)
- **Python 3.10+** with `torch`, `torchvision`, `numpy`, `pillow`, `scipy`, `matplotlib`, `scikit-learn`
- **MongoDB** (optional — automatically falls back to `mongodb-memory-server` if omitted or unreachable)

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/Shrii269/SkinCare.git
cd SkinCare

# Install frontend dependencies
npm install

# Install backend dependencies
cd server
npm install
cp .env.example .env
```

### 2. Environment Variables

Configure `server/.env` (see [`server/.env.example`](server/.env.example)):

| Variable | Default / Example | Required | Description |
|---|---|---|---|
| `PORT` | `5002` | No | Express API server port |
| `NODE_ENV` | `development` | No | Runtime environment |
| `CLIENT_URL` | `http://localhost:5173` | No | Allowed CORS origin for frontend |
| `MONGODB_URI` | `mongodb://127.0.0.1:27017/skincare` | No | MongoDB connection string (falls back to in-memory) |
| `JWT_SECRET` | `replace_with_a_64_char_random_string` | Yes (for auth) | Secret for signing JWT tokens |
| `JWT_EXPIRES_IN` | `7d` | No | JWT expiration window |
| `PYTHON_BIN` | `python3` | No | Python executable for ML inference |
| `ML_TIMEOUT_MS` | `60000` | No | Timeout for Python inference subprocess |
| `GOOGLE_CLIENT_ID` | — | No | Google OAuth 2.0 client ID |
| `GOOGLE_CLIENT_SECRET` | — | No | Google OAuth 2.0 client secret |
| `CLOUDINARY_CLOUD_NAME` | — | No | Optional Cloudinary cloud name |
| `GOOGLE_MAPS_API_KEY` | — | No | Optional Google Places API key for `/api/doctors` |
| `GUEST_MAX_UPLOADS` | `5` | No | Maximum uploads allowed for unauthenticated guests |

### 3. Train, Calibrate & Evaluate the ML Model (Optional)

If you have datasets placed in `server/ml/datasets/`:

```bash
cd server/ml
python3 training.py --backbone efficientnet_b3 --batch-size 16 --epochs 10 --warmup-epochs 1
python3 calibration.py
python3 evaluation.py
```

### 4. Run Development Servers

```bash
# Terminal 1: Backend API (port 5002)
cd server && npm run dev

# Terminal 2: Frontend Vite dev server (port 5173, proxies /api -> localhost:5002)
npm run dev
```

---

## Project Structure

```text
SkinCare/
├── public/                     # Static public assets (favicon, icons)
├── src/                        # React 19 + Vite frontend
│   ├── assets/                 # Frontend images & SVGs
│   ├── pages/                  # Landing, Auth, Upload, AdaptiveConsult, Results, Doctor, Dashboard
│   ├── App.jsx                 # Router and layout shell
│   └── main.jsx                # React entry point
├── server/                     # Node.js / Express backend
│   ├── config/                 # DB (MongoDB + memory fallback), Passport, Cloudinary
│   ├── data/                   # diseaseKnowledge.json & 19-question questionBank.json
│   ├── middleware/             # Auth, validation, rateLimiter, errorHandler
│   ├── ml/                     # PyTorch training, calibration, Grad-CAM++, similarity & predict.py
│   │   ├── reports/            # Confusion matrix, accuracy/loss/LR curves, benchmark.json
│   │   ├── tests/              # Python ML pipeline unit tests
│   │   └── vision/             # Quality gate, skin/lesion detection, ABCDE, feature extraction
│   ├── models/                 # Mongoose schemas (User, Upload, Diagnosis, ConsultSession, etc.)
│   ├── routes/                 # Express API routes (/auth, /upload, /analyze, /history, /doctors)
│   ├── services/               # aiService, evidenceFusion, consultService, imageService, doctorService
│   ├── tests/                  # Node.js unit tests for Bayesian fusion & safety layers
│   ├── utils/                  # Logger, sanitizer, constants
│   ├── .env.example            # Environment variable template
│   └── server.js               # Express app entry point
├── package.json                # Frontend dependencies & scripts
└── vite.config.js              # Vite config with /api proxy to port 5002
```

---

## Testing & Validation

### Backend & Adaptive Consultation Tests
7 test suites in `server/tests/` cover Bayesian evidence fusion, question ranking, stop conditions, contradiction handling, and safety escalation:

```bash
cd server
npm test
# or from root (after installing server/node_modules):
node --test server/tests/*.test.js
```

### Python ML Pipeline Tests
4 unit tests in `server/ml/tests/test_pipeline.py` verify image quality gates, transform consistency, similarity retrieval fallback, and checkpoint loading:

```bash
python3 server/ml/tests/test_pipeline.py
```

---

## Security Considerations

- **HTTP Security Headers:** Configured via `helmet()` in `server/server.js`.
- **Rate Limiting:** Separate `apiLimiter` and `heavyLimiter` middleware protect `/api` and ML inference endpoints.
- **Input Sanitization & Validation:** Request payloads and file uploads are validated via `server/middleware/validation.js` and `server/utils/sanitizer.js`.
- **Local-First Privacy:** Image classification and symptom fusion run locally on the host machine without transmitting patient images to external AI APIs.

---

## Current Limitations & Roadmap

- **Model Weights Excluded:** `best_model.pth` and `reference_embeddings.npz` are gitignored due to file size and must be trained locally before live CNN inference (`calibration_temperature.json` and `benchmark.json` are marked `skipped: true` until 10-class weights are generated).
- **Independent & Stratified Evaluation:** Complete 10-epoch `EfficientNet-B3` training and publish per-class recall (especially for `melanoma` and `basal_cell_carcinoma`) and skin-tone stratified metrics.
- **UI Screenshots:** Live application screenshots are not yet included in `docs/` and can be captured once `npm install` is run in both root and `server/`.

---

## Contributing

1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Ensure all backend (`npm test`) and ML (`python3 server/ml/tests/test_pipeline.py`) tests pass.
3. Commit your changes with clear, descriptive messages and open a Pull Request.
