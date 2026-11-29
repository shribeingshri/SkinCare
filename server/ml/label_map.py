"""
label_map.py — Fuzzy Label Mapper
===================================
Maps raw folder names from ANY dataset to standardized label names.

Designed to handle:
  - IMG_CLASSES folders (e.g. "4. Basal Cell Carcinoma (BCC) 3323")
  - HAM10000 class codes (e.g. "mel", "nv", "bcc", "bkl", "df", "vasc")
  - ISIC folders, PAD-UFES, Derm7pt, and future datasets
  - Any numbering prefix or suffix in folder names

Usage:
    from label_map import map_folder_to_label, STANDARD_LABELS

    label = map_folder_to_label("4. Basal Cell Carcinoma (BCC) 3323")
    # → "basal_cell_carcinoma"

    label = map_folder_to_label("nv")
    # → "melanocytic_nevus"

    label = map_folder_to_label("UnknownDisease")
    # → None  (no match)
"""

import re
from typing import Optional

# ─────────────────────────────────────────────────────────────
# Standard labels (authoritative list — mirrors config.py)
# ─────────────────────────────────────────────────────────────
STANDARD_LABELS = [
    "melanoma",
    "melanocytic_nevus",
    "basal_cell_carcinoma",
    "benign_keratosis",
    "seborrheic_keratosis",
    "psoriasis",
    "eczema",
    "atopic_dermatitis",
    "tinea",
    "warts",
]

# ─────────────────────────────────────────────────────────────
# Keyword mapping table
# ─────────────────────────────────────────────────────────────
# Format: (standard_label, [keywords ...])
# Matching is case-insensitive substring search on the CLEANED folder name.
# Ordering matters: more specific entries should appear before general ones.
# The FIRST matching rule wins.

LABEL_RULES = [
    # ── Atopic Dermatitis ─ must come BEFORE generic "eczema" ──
    ("atopic_dermatitis", [
        "atopic dermatitis",
        "atopic_dermatitis",
        "atopic",
    ]),

    # ── Eczema ────────────────────────────────────────────────
    ("eczema", [
        "eczema",
        "dermatitis",     # catches remaining dermatitis that isn't atopic
    ]),

    # ── Melanoma ─────────────────────────────────────────────
    ("melanoma", [
        "melanoma",
        " mel ",          # HAM10000 short code surrounded by spaces
        "(mel)",
        "mel_",
        "_mel",
        "malignant melanoma",
    ]),

    # ── Melanocytic Nevus ─────────────────────────────────────
    ("melanocytic_nevus", [
        "melanocytic nevi",
        "melanocytic nevus",
        "melanocytic_nevi",
        "melanocytic_nevus",
        "(nv)",
        " nv ",
        " nv)",
        "(nv ",
        "nevus",
        "nevi",
        "moles",
        "mole",
    ]),

    # ── Basal Cell Carcinoma ──────────────────────────────────
    ("basal_cell_carcinoma", [
        "basal cell carcinoma",
        "basal_cell_carcinoma",
        "basal cell",
        "(bcc)",
        " bcc ",
        " bcc)",
        "(bcc ",
        "basalzell",
    ]),

    # ── Benign Keratosis ─ more specific, before seborrheic ──
    ("benign_keratosis", [
        "benign keratosis-like",
        "benign keratosis like",
        "keratosis-like",
        "keratosis like",
        "keratosis_like",
        "(bkl)",
        " bkl ",
        " bkl)",
        "(bkl ",
    ]),

    # ── Seborrheic Keratosis ──────────────────────────────────
    ("seborrheic_keratosis", [
        "seborrheic keratosis",
        "seborrheic keratoses",
        "seborrheic_keratosis",
        "seborrhoeic keratosis",
        "seborrhoeic keratoses",
        "seborrheic",
        "seborrhoeic",
        "benign tumor",        # "Seborrheic Keratoses and other Benign Tumors"
    ]),

    # ── Psoriasis ─────────────────────────────────────────────
    ("psoriasis", [
        "psoriasis",
        "lichen planus",
        "lichen_planus",
        "lichen",
    ]),

    # ── Tinea / Fungal ────────────────────────────────────────
    ("tinea", [
        "tinea",
        "ringworm",
        "candidiasis",
        "fungal infection",
        "fungal_infection",
        "fungal infections",
        "dermatomycosis",
        "dermatophyt",
    ]),

    # ── Warts / Viral ─────────────────────────────────────────
    ("warts", [
        "wart",               # covers "warts" and "wart"
        "molluscum",
        "viral infection",
        "viral infections",
        "verruca",
    ]),
]

# ─────────────────────────────────────────────────────────────
# HAM10000 short-code overrides
# Some datasets use 2-3 letter codes that need exact matching.
# ─────────────────────────────────────────────────────────────
EXACT_CODE_MAP = {
    "mel":  "melanoma",
    "nv":   "melanocytic_nevus",
    "bcc":  "basal_cell_carcinoma",
    "bkl":  "benign_keratosis",
    "sk":   "seborrheic_keratosis",
    "akiec": "benign_keratosis",      # actinic keratosis / intraepithelial carcinoma
    "df":   None,                      # dermatofibroma — not in our label set
    "vasc": None,                      # vascular lesions — not in our label set
    "scc":  "basal_cell_carcinoma",   # squamous cell carcinoma → closest
}


# ─────────────────────────────────────────────────────────────
# Main mapping function
# ─────────────────────────────────────────────────────────────

def _clean_folder_name(raw: str) -> str:
    """
    Normalize a folder name for keyword matching:
      1. Lowercase
      2. Strip leading numbers/dots/dashes (e.g. "10. " → "")
      3. Collapse multiple spaces
    """
    cleaned = raw.lower().strip()
    # Remove leading number prefix like "1. ", "10. ", "2-"
    cleaned = re.sub(r"^\d+[\.\-\s]+", "", cleaned)
    # Collapse multiple whitespace
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def map_folder_to_label(raw_folder_name: str) -> Optional[str]:
    """
    Map a raw folder name to a standard label.

    Returns:
        Standard label string (e.g. "melanoma") if matched.
        None if no match found.

    Examples:
        map_folder_to_label("4. Basal Cell Carcinoma (BCC) 3323")
        → "basal_cell_carcinoma"

        map_folder_to_label("nv")
        → "melanocytic_nevus"

        map_folder_to_label("SomethingUnknown")
        → None
    """
    raw_stripped = raw_folder_name.strip()

    # ── 1. Exact code match (case-insensitive) ───────────────
    lower_stripped = raw_stripped.lower()
    if lower_stripped in EXACT_CODE_MAP:
        return EXACT_CODE_MAP[lower_stripped]

    # ── 2. Check if entire folder name (after cleaning) is a standard label ──
    cleaned = _clean_folder_name(raw_stripped)
    if cleaned in STANDARD_LABELS:
        return cleaned
    # Also check underscore vs space variant
    cleaned_us = cleaned.replace(" ", "_")
    if cleaned_us in STANDARD_LABELS:
        return cleaned_us

    # ── 3. Keyword search ────────────────────────────────────
    # Pad with spaces for word-boundary matching
    search_str = f" {cleaned} "
    for standard_label, keywords in LABEL_RULES:
        for kw in keywords:
            if kw in search_str:
                return standard_label

    return None


def build_mapping_report(source_dirs: list) -> dict:
    """
    Given a list of raw folder names, return a mapping report showing
    which folders matched which standard labels and which were unmapped.

    Args:
        source_dirs: List of raw folder/directory names to map.

    Returns:
        dict with keys:
            mapped:   {standard_label: [raw_folder_names]}
            unmapped: [raw_folder_names]
    """
    mapped: dict = {}
    unmapped: list = []

    for folder in source_dirs:
        label = map_folder_to_label(folder)
        if label is None:
            unmapped.append(folder)
        else:
            mapped.setdefault(label, []).append(folder)

    return {"mapped": mapped, "unmapped": unmapped}


# ─────────────────────────────────────────────────────────────
# CLI — for quick testing
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_folders = [
        "1. Eczema 1677",
        "2. Melanoma 15.75k",
        "3. Atopic Dermatitis - 1.25k",
        "4. Basal Cell Carcinoma (BCC) 3323",
        "5. Melanocytic Nevi (NV) - 7970",
        "6. Benign Keratosis-like Lesions (BKL) 2624",
        "7. Psoriasis pictures Lichen Planus and related diseases - 2k",
        "8. Seborrheic Keratoses and other Benign Tumors - 1.8k",
        "9. Tinea Ringworm Candidiasis and other Fungal Infections - 1.7k",
        "10. Warts Molluscum and other Viral Infections - 2103",
        # HAM10000 codes
        "mel", "nv", "bcc", "bkl", "akiec",
        # Unknown
        "SomethingUnknown",
    ]

    print(f"{'Raw Folder Name':<55} → {'Standard Label'}")
    print("─" * 80)
    for folder in test_folders:
        label = map_folder_to_label(folder)
        status = label if label else "⚠️  UNMAPPED"
        print(f"  {folder:<53} → {status}")
