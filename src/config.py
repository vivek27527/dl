from __future__ import annotations

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Support multiple folder name variations for MVTec AD Small
DATA_CANDIDATES = [
    PROJECT_ROOT / "mvtec_small",
    PROJECT_ROOT / "MVTecADsmall",
    PROJECT_ROOT / "mvtec_ad_small",
    Path(r"C:\dl\mvtec_small"),
]

DATA_ROOT = PROJECT_ROOT / "mvtec_small"
for candidate in DATA_CANDIDATES:
    if candidate.exists() and (candidate / "bottle").exists():
        DATA_ROOT = candidate
        break

MVTEC_ROOT = DATA_ROOT
OUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = OUT_DIR / "checkpoints"
CACHE_DIR = OUT_DIR / "cache"
REPORT_DIR = OUT_DIR / "category_tables"

# Prevent Matplotlib directory warning
MPL_DIR = OUT_DIR / ".mpl"
os.environ["MPLCONFIGDIR"] = str(MPL_DIR)

# Image & Training Hyperparameters
IMG_SIZE = 128
BATCH_SIZE = 32
CNN_EPOCHS = 8
RESNET_EPOCHS = 6
AE_EPOCHS = 10
SEED = 42
NUM_WORKERS = 0

DEFAULT_MODEL = "resnet50"
CNN_CHECKPOINT = CHECKPOINT_DIR / "cnn_defect_classifier.pt"
RESNET_CHECKPOINT = CHECKPOINT_DIR / "resnet50_defect_classifier.pt"

# Defect severity thresholds based on ground truth mask area percentage:
# none: 0% (good/defect-free)
# low: < 1% of total image area
# medium: 1% to 5% of total image area
# high: >= 5% of total image area
LOW_THRESHOLD = 0.01
MED_THRESHOLD = 0.05
SEVERITY_CLASSES = ["none", "low", "medium", "high"]

# 10 categories present in MVTecADsmall dataset
CATEGORIES = [
    "bottle",
    "capsule",
    "carpet",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
]

# Classification of data types present in dataset: Texture vs Object
TEXTURE_CATEGORIES = {"carpet", "leather", "tile"}
OBJECT_CATEGORIES = {
    "bottle",
    "capsule",
    "metal_nut",
    "pill",
    "screw",
    "toothbrush",
    "transistor",
}


def get_data_type(category: str) -> str:
    """Return whether the category is a 'Texture' or 'Object' data type."""
    return "Texture" if category in TEXTURE_CATEGORIES else "Object"


for path in (OUT_DIR, CHECKPOINT_DIR, CACHE_DIR, REPORT_DIR, MPL_DIR):
    path.mkdir(parents=True, exist_ok=True)
