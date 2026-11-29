"""
vision/lesion_detection.py — ROI-Based Lesion Localisation
============================================================
Uses Otsu thresholding on grayscale to find the dominant
region of interest (the lesion). Returns bounding box and
shape descriptors for downstream feature extraction.

All thresholds are sourced from config.py.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image
import config


# ── Helpers ──────────────────────────────────────────────────

def _otsu_threshold(gray: np.ndarray) -> int:
    """Pure NumPy Otsu thresholding (no OpenCV needed)."""
    pixel_counts = np.bincount(gray.ravel(), minlength=256)
    total = gray.size

    current_max = 0.0
    threshold   = 0
    sum_total   = np.dot(np.arange(256), pixel_counts)
    sum_back    = 0.0
    weight_back = 0

    for i in range(256):
        weight_back += pixel_counts[i]
        if weight_back == 0:
            continue
        weight_fore = total - weight_back
        if weight_fore == 0:
            break

        sum_back += i * pixel_counts[i]
        mean_back = sum_back / weight_back
        mean_fore = (sum_total - sum_back) / weight_fore

        variance_between = (
            weight_back * weight_fore *
            (mean_back - mean_fore) ** 2
        )
        if variance_between > current_max:
            current_max = variance_between
            threshold   = i

    return threshold


def _find_contours_simple(binary: np.ndarray):
    """
    Lightweight connected-component analysis using scipy.
    Returns a list of (area, row_min, col_min, row_max, col_max) tuples,
    one per significant component.
    """
    try:
        from scipy.ndimage import label, find_objects
    except ImportError:
        return []

    labeled, num_features = label(binary)
    if num_features == 0:
        return []

    min_area = config.LESION_MIN_AREA_FRACTION * binary.size
    components = []
    slices = find_objects(labeled)

    for idx, sl in enumerate(slices):
        if sl is None:
            continue
        component_mask = labeled[sl] == (idx + 1)
        area = int(component_mask.sum())
        if area < min_area:
            continue
        r_min = sl[0].start
        r_max = sl[0].stop
        c_min = sl[1].start
        c_max = sl[1].stop
        components.append((area, r_min, c_min, r_max, c_max))

    # Sort by area descending
    components.sort(key=lambda x: x[0], reverse=True)
    return components


def _compute_asymmetry(mask: np.ndarray) -> float:
    """
    Horizontal and vertical asymmetry of a binary lesion mask.
    Returns 0 for perfect symmetry, 1 for fully asymmetric.
    """
    if not mask.any():
        return 0.0
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return 0.0

    r_mid = (rows[0] + rows[-1]) // 2
    c_mid = (cols[0] + cols[-1]) // 2

    top    = mask[:r_mid, :]
    bottom = mask[r_mid:, :]
    left   = mask[:, :c_mid]
    right  = mask[:, c_mid:]

    # Resize smaller half to match larger half, then compute Jaccard distance
    def _half_asymmetry(half1, half2):
        # Flip half2 to align with half1
        h2_flipped = np.flipud(half2) if half1.shape[0] != half2.shape[0] else np.flipud(half2)
        # Crop to the same size
        min_r = min(half1.shape[0], h2_flipped.shape[0])
        min_c = min(half1.shape[1], h2_flipped.shape[1])
        a = half1[:min_r, :min_c]
        b = h2_flipped[:min_r, :min_c]
        inter = (a & b).sum()
        union = (a | b).sum()
        return 1.0 - (inter / union) if union > 0 else 0.0

    asym_v = _half_asymmetry(top, bottom)
    asym_h = _half_asymmetry(left, right.T.T)  # keep array for horizontal
    return float((asym_v + asym_h) / 2.0)


def _compute_circularity(area: int, perimeter: float) -> float:
    """Circularity = 4π·A / P². Returns 1.0 for a perfect circle."""
    if perimeter == 0:
        return 0.0
    return float((4 * np.pi * area) / (perimeter ** 2))


def _estimate_perimeter(mask: np.ndarray, bounding_box) -> float:
    """Approximate perimeter via bounding rectangle aspect."""
    r_min, c_min, r_max, c_max = bounding_box
    w = c_max - c_min
    h = r_max - r_min
    return float(2 * (w + h))


# ── Main Public Function ──────────────────────────────────────

def detect_lesion(img: Image.Image) -> dict:
    """
    Locate the dominant skin lesion region of interest.

    Returns:
        {
            "lesion_found":          bool,
            "lesion_center":         [x_pct, y_pct] or null,
            "bounding_box":          {"x": int, "y": int, "w": int, "h": int} or null,
            "lesion_area_pct":       float,   # 0.0–100.0
            "multiple_lesions":      bool,
            "largest_contour_pixels": int,
            "circularity":           float,   # 0.0–1.0 (1 = perfect circle)
            "asymmetry":             float,   # 0.0–1.0 (0 = symmetric)
            "mask":                  np.ndarray (bool)  # NOT serialised; for internal use only
        }
    """
    img_rgb = img.convert("RGB")
    w_img, h_img = img_rgb.size
    total_pixels = w_img * h_img

    gray = np.array(img_rgb.convert("L"))

    # Otsu threshold
    thresh = _otsu_threshold(gray)
    # Prefer dark lesion on lighter background (dermoscopy convention)
    binary_dark  = gray < thresh
    binary_light = gray > thresh

    components_dark  = _find_contours_simple(binary_dark)
    components_light = _find_contours_simple(binary_light)

    # Pick whichever produces the larger dominant component
    comps_chosen = None
    binary_chosen = None
    if components_dark and components_light:
        if components_dark[0][0] >= components_light[0][0]:
            comps_chosen  = components_dark
            binary_chosen = binary_dark
        else:
            comps_chosen  = components_light
            binary_chosen = binary_light
    elif components_dark:
        comps_chosen  = components_dark
        binary_chosen = binary_dark
    elif components_light:
        comps_chosen  = components_light
        binary_chosen = binary_light

    if not comps_chosen:
        return {
            "lesion_found":           False,
            "lesion_center":          None,
            "bounding_box":           None,
            "lesion_area_pct":        0.0,
            "multiple_lesions":       False,
            "largest_contour_pixels": 0,
            "circularity":            0.0,
            "asymmetry":              0.0,
            "mask":                   np.zeros((h_img, w_img), dtype=bool),
        }

    area, r_min, c_min, r_max, c_max = comps_chosen[0]

    # Lesion mask (largest component)
    # Reconstruct by zeroing out everything outside bounding box and binarising
    lesion_mask = binary_chosen.copy()
    # Set everything except the dominant region to False
    # (simplified: use the bounding box mask)
    temp = np.zeros_like(binary_chosen)
    temp[r_min:r_max, c_min:c_max] = binary_chosen[r_min:r_max, c_min:c_max]
    lesion_mask = temp

    # Center (relative coordinates)
    cx_pct = ((c_min + c_max) / 2.0) / w_img
    cy_pct = ((r_min + r_max) / 2.0) / h_img

    # Area percentage
    area_pct = (area / total_pixels) * 100.0

    # Perimeter & circularity
    perimeter   = _estimate_perimeter(gray, (r_min, c_min, r_max, c_max))
    circularity = _compute_circularity(area, perimeter)

    # Asymmetry on lesion mask
    lesion_roi  = lesion_mask[r_min:r_max, c_min:c_max]
    asymmetry   = _compute_asymmetry(lesion_roi)

    # Multiple lesions
    significant_comps = [c for c in comps_chosen if c[0] >= config.LESION_MIN_AREA_FRACTION * total_pixels]
    multiple = len(significant_comps) >= config.LESION_MULTIPLE_THRESHOLD

    return {
        "lesion_found":           True,
        "lesion_center":          [round(cx_pct, 4), round(cy_pct, 4)],
        "bounding_box":           {"x": c_min, "y": r_min, "w": c_max - c_min, "h": r_max - r_min},
        "lesion_area_pct":        round(area_pct, 2),
        "multiple_lesions":       multiple,
        "largest_contour_pixels": area,
        "circularity":            round(circularity, 4),
        "asymmetry":              round(asymmetry, 4),
        "mask":                   lesion_mask,
    }
