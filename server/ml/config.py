"""
config.py — Central ML Pipeline Configuration
=============================================
Single source of truth for paths, supported classes, training hyperparameters,
confidence calibration, uncertainty thresholds, and vision engine settings.
"""

import os

# ─────────────────────────────────────────────────────────────
# Core Paths
# ─────────────────────────────────────────────────────────────
ML_DIR = os.path.dirname(os.path.abspath(__file__))

DATASETS_ROOT = os.path.join(ML_DIR, "datasets")
RAW_DIR       = os.path.join(DATASETS_ROOT, "raw")
CLEAN_DIR     = os.environ.get("SKINCARE_DATA_DIR", os.path.join(DATASETS_ROOT, "clean"))
DUPES_DIR     = os.path.join(DATASETS_ROOT, "duplicates")
INVALID_DIR   = os.path.join(DATASETS_ROOT, "invalid_images")
REPORTS_DIR   = os.path.join(DATASETS_ROOT, "reports")

LOGS_DIR         = os.path.join(ML_DIR, "logs")
DATASET_LOG_PATH = os.path.join(LOGS_DIR, "dataset.log")

TRAIN_DIR = os.path.join(CLEAN_DIR, "train")
VAL_DIR   = os.path.join(CLEAN_DIR, "validation")
TEST_DIR  = os.path.join(CLEAN_DIR, "test")

# ── Model & Artifact Paths ───────────────────────────────────
CLASSES_JSON_PATH         = os.path.join(ML_DIR, "classes.json")
BEST_MODEL_PATH           = os.path.join(ML_DIR, "best_model.pth")
LATEST_MODEL_PATH         = os.path.join(ML_DIR, "latest_model.pth")
TRAINING_HISTORY_PATH     = os.path.join(ML_DIR, "training_history.json")
MODEL_METADATA_PATH       = os.path.join(ML_DIR, "model_metadata.json")
REFERENCE_EMBEDDINGS_PATH = os.path.join(ML_DIR, "reference_embeddings.npz")

# ── Dataset Report Paths ─────────────────────────────────────
DATASET_REPORT_JSON   = os.path.join(REPORTS_DIR, "dataset_report.json")
DATASET_REPORT_MD     = os.path.join(REPORTS_DIR, "dataset_report.md")
QUALITY_REPORT_JSON   = os.path.join(REPORTS_DIR, "quality_report.json")
DUPLICATE_REPORT_JSON = os.path.join(REPORTS_DIR, "duplicate_report.json")
CLASS_DIST_CHART      = os.path.join(REPORTS_DIR, "class_distribution.png")

# ─────────────────────────────────────────────────────────────
# Standard Label System (10 supported classes)
# ─────────────────────────────────────────────────────────────
STANDARD_LABELS = [
    "atopic_dermatitis",
    "basal_cell_carcinoma",
    "benign_keratosis",
    "eczema",
    "melanocytic_nevus",
    "melanoma",
    "psoriasis",
    "seborrheic_keratosis",
    "tinea",
    "warts",
]
NUM_CLASSES = len(STANDARD_LABELS)

# ─────────────────────────────────────────────────────────────
# Dataset Sources & Management
# ─────────────────────────────────────────────────────────────
IMG_CLASSES_SOURCE = os.environ.get("SKINCARE_RAW_DATASET", "/Users/shriii/Desktop/IMG_CLASSES")
ADDITIONAL_SOURCES: list = []

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

SPLIT_TRAIN = 0.70
SPLIT_VAL   = 0.15
SPLIT_TEST  = 0.15

DUPLICATE_HASH_THRESHOLD = 8

MIN_IMAGE_SIZE_PX = 32
MIN_BLUR_VARIANCE = 1.5
MIN_BRIGHTNESS    = 15.0
MAX_BRIGHTNESS    = 245.0

# ─────────────────────────────────────────────────────────────
# Model Architecture & Training Hyperparameters
# ─────────────────────────────────────────────────────────────
BACKBONE   = os.environ.get("SKINCARE_BACKBONE", "efficientnet_b3")
IMAGE_SIZE = 224

EPOCHS              = 18
WARMUP_EPOCHS       = 2
EARLY_STOP_PATIENCE = 5
BATCH_SIZE          = 32
LEARNING_RATE       = 2e-4
HEAD_LR_MULTIPLIER  = 3.0
WARMUP_LR           = 1e-3
WEIGHT_DECAY        = 1e-4
LABEL_SMOOTHING     = 0.05
GRAD_CLIP_MAX_NORM  = 1.0
RANDOM_SEED         = 42

# ─────────────────────────────────────────────────────────────
# Inference, Confidence & Uncertainty Thresholds
# ─────────────────────────────────────────────────────────────
CONFIDENCE_HIGH     = 0.75
CONFIDENCE_MODERATE = 0.45
TOP_K_PREDICTIONS   = 5

UNCERTAINTY_ENTROPY_THRESHOLD = 0.72  # Normalized Shannon entropy in [0, 1]
UNCERTAINTY_MIN_CONFIDENCE    = 0.45  # Top-1 calibrated probability floor
UNCERTAINTY_MIN_MARGIN        = 0.12  # Top-1 minus Top-2 probability margin

# Inference-time image quality gates (evaluated on canonical 256x256 grayscale for blur)
INFERENCE_MIN_BLUR_VARIANCE = 1.5
INFERENCE_MIN_BRIGHTNESS    = 15.0
INFERENCE_MAX_BRIGHTNESS    = 245.0
INFERENCE_MIN_SIZE_PX       = 64

# ─────────────────────────────────────────────────────────────
# Augmentation
# ─────────────────────────────────────────────────────────────
AUG_ROTATION_DEGREES  = 15
AUG_BRIGHTNESS_FACTOR = 0.15
AUG_CONTRAST_FACTOR   = 0.15
AUG_SATURATION_FACTOR = 0.10
AUG_HUE_FACTOR        = 0.04
AUG_BLUR_KERNEL       = (3, 3)
AUG_BLUR_SIGMA        = (0.1, 1.0)
AUG_PERSPECTIVE_DIST  = 0.05
AUG_AFFINE_SHEAR      = 5
AUG_SCALE_RANGE       = (0.85, 1.0)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ─────────────────────────────────────────────────────────────
# Vision Engine (Quality, Skin, Lesion, Features, ABCDE)
# ─────────────────────────────────────────────────────────────
QUALITY_SCORE_EXCELLENT  = 85
QUALITY_SCORE_GOOD       = 70
QUALITY_SCORE_ACCEPTABLE = 50
QUALITY_SCORE_POOR       = 25

QUALITY_MIN_SHARPNESS  = 15.0
QUALITY_MIN_CONTRAST   = 20.0
QUALITY_MIN_BRIGHTNESS = 20.0
QUALITY_MAX_BRIGHTNESS = 240.0
QUALITY_MIN_RESOLUTION = 64

SKIN_YCRCB_Y_MIN  = 0
SKIN_YCRCB_Y_MAX  = 255
SKIN_YCRCB_CR_MIN = 133
SKIN_YCRCB_CR_MAX = 173
SKIN_YCRCB_CB_MIN = 77
SKIN_YCRCB_CB_MAX = 127

SKIN_HSV_H_MIN = 0
SKIN_HSV_H_MAX = 25
SKIN_HSV_S_MIN = 0.10
SKIN_HSV_S_MAX = 0.80
SKIN_HSV_V_MIN = 0.20
SKIN_HSV_V_MAX = 1.00

SKIN_DETECTED_THRESHOLD    = 0.30
SKIN_PARTIAL_THRESHOLD     = 0.10
SKIN_VERY_LITTLE_THRESHOLD = 0.03

LESION_MIN_AREA_FRACTION  = 0.005
LESION_MULTIPLE_THRESHOLD = 2

FEATURE_CONFIDENCE_HIGH   = 0.80
FEATURE_CONFIDENCE_MEDIUM = 0.55
FEATURE_CONFIDENCE_LOW    = 0.30

PIGMENTATION_LOW_MAX      = 180
PIGMENTATION_MODERATE_MAX = 120
PIGMENTATION_HIGH_MAX     = 70

ABCDE_ASYMMETRY_HIGH     = 0.25
ABCDE_ASYMMETRY_MODERATE = 0.12
ABCDE_BORDER_IRREGULAR   = 0.75

VISION_LOG_PATH       = os.path.join(LOGS_DIR, "vision_engine.log")
VISION_ENGINE_TIMEOUT_S = 5.0

# ─────────────────────────────────────────────────────────────
# Logging, Calibration, Reports & Benchmarks
# ─────────────────────────────────────────────────────────────
TRAINING_LOG_PATH   = os.path.join(LOGS_DIR, "training.log")
EVALUATION_LOG_PATH = os.path.join(LOGS_DIR, "evaluation.log")
INFERENCE_LOG_PATH  = os.path.join(LOGS_DIR, "inference.log")
CHECKPOINT_LOG_PATH = os.path.join(LOGS_DIR, "checkpoint.log")

CALIBRATION_JSON_PATH    = os.path.join(ML_DIR, "calibration_temperature.json")
CALIBRATION_TEMP_DEFAULT = 1.0

TRAINING_REPORTS_DIR      = os.path.join(ML_DIR, "reports")
LOSS_CURVE_PATH           = os.path.join(TRAINING_REPORTS_DIR, "loss_curve.png")
ACCURACY_CURVE_PATH       = os.path.join(TRAINING_REPORTS_DIR, "accuracy_curve.png")
PRECISION_RECALL_PATH     = os.path.join(TRAINING_REPORTS_DIR, "precision_recall_curve.png")
LR_CURVE_PATH             = os.path.join(TRAINING_REPORTS_DIR, "learning_rate_curve.png")
CONFUSION_MATRIX_PNG      = os.path.join(TRAINING_REPORTS_DIR, "confusion_matrix.png")
CLASSIFICATION_REPORT_TXT = os.path.join(TRAINING_REPORTS_DIR, "classification_report.txt")
PER_CLASS_ACCURACY_JSON   = os.path.join(TRAINING_REPORTS_DIR, "per_class_accuracy.json")
MISCLASSIFIED_DIR         = os.path.join(TRAINING_REPORTS_DIR, "misclassified_images")
BENCHMARK_JSON_PATH       = os.path.join(TRAINING_REPORTS_DIR, "benchmark.json")
MODEL_COMPARISON_PATH     = os.path.join(TRAINING_REPORTS_DIR, "model_comparison.json")
BENCHMARK_N_RUNS          = 20

TRACK_EPOCH_METRICS = True

DISEASE_DESCRIPTIONS = {
    "atopic_dermatitis":    "Chronic inflammatory eczema pattern; dry, intensely itchy, inflamed flexural skin.",
    "basal_cell_carcinoma": "Common slow-growing skin cancer; pearly nodule, rolled border, or non-healing sore.",
    "benign_keratosis":     "Non-cancerous keratotic skin lesion such as solar lentigo or lichen planus-like keratosis.",
    "eczema":               "Inflammatory dermatitis; dry, red, itchy, or scaly skin patches.",
    "melanocytic_nevus":    "Common benign mole; typically uniform pigment and well-demarcated border.",
    "melanoma":             "Serious melanocytic skin cancer; irregular pigmentation, asymmetry, and evolving borders.",
    "psoriasis":            "Chronic autoimmune plaque condition; well-demarcated erythematous plaques with silvery scales.",
    "seborrheic_keratosis": "Benign waxy or warty pigmented skin growth with a classic stuck-on appearance.",
    "tinea":                "Superficial fungal infection (ringworm/tinea); scaly, itchy, often annular or spreading patch.",
    "warts":                "HPV-induced benign epidermal growth; rough hyperkeratotic papule with defined borders.",
}
