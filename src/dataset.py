"""Index MVTecADsmall images, compute defect severity, and build PyTorch data loaders."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .config import (
    BATCH_SIZE,
    CACHE_DIR,
    CATEGORIES,
    IMG_SIZE,
    LOW_THRESHOLD,
    MED_THRESHOLD,
    NUM_WORKERS,
    SEED,
    get_data_type,
)

IMAGE_CACHE: dict[str, np.ndarray] = {}


def severity_from_mask(mask_path: Path | None) -> tuple[str, float]:
    """Calculate defect severity based on ground-truth mask area percentage.
    
    Returns:
        (severity, defect_area_ratio) where severity is one of 'none', 'low', 'medium', 'high'.
    """
    if mask_path is None or not mask_path.exists():
        return "none", 0.0
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return "none", 0.0
    ratio = float((mask > 0).mean())
    if ratio == 0:
        return "none", 0.0
    if ratio < LOW_THRESHOLD:
        return "low", ratio
    if ratio < MED_THRESHOLD:
        return "medium", ratio
    return "high", ratio


def build_index(mvtec_root: Path) -> pd.DataFrame:
    """Build a comprehensive metadata index DataFrame for all 10 categories."""
    rows: list[dict] = []
    for category in CATEGORIES:
        data_type = get_data_type(category)
        cat_dir = mvtec_root / category
        if not cat_dir.exists():
            continue

        for split in ("train", "test"):
            split_dir = cat_dir / split
            if not split_dir.exists():
                continue
            for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                defect = defect_dir.name
                is_defect = defect != "good"
                for image_path in sorted(defect_dir.glob("*.png")):
                    mask_path = None
                    if is_defect:
                        expected_mask = (
                            cat_dir
                            / "ground_truth"
                            / defect
                            / f"{image_path.stem}_mask.png"
                        )
                        if expected_mask.exists():
                            mask_path = expected_mask
                    severity, area = severity_from_mask(mask_path)
                    if not is_defect:
                        severity, area = "none", 0.0

                    rows.append(
                        {
                            "category": category,
                            "data_type": data_type,
                            "split": split,
                            "defect_type": defect,
                            "path": str(image_path),
                            "mask_path": str(mask_path) if mask_path else "",
                            "label": int(is_defect),
                            "label_name": "Defective" if is_defect else "Non-defective",
                            "severity": severity,
                            "defect_area": area,
                            "defect_area_pct": round(area * 100, 3),
                        }
                    )
    if not rows:
        raise RuntimeError(f"No PNG images found under {mvtec_root}")
    return pd.DataFrame(rows)


def load_rgb(path: str, size: int = IMG_SIZE) -> np.ndarray:
    """Read image as RGB and resize to target dimensions."""
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not load image at {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape[0] != size or image.shape[1] != size:
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    return image


def populate_image_cache(df: pd.DataFrame, size: int = IMG_SIZE) -> None:
    """Cache resized RGB images into memory and disk array for fast batch iteration."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    arr_path = CACHE_DIR / f"images_{size}.npy"
    paths_path = CACHE_DIR / f"images_{size}_paths.txt"
    paths = df.path.tolist()

    if arr_path.exists() and paths_path.exists():
        saved = paths_path.read_text(encoding="utf-8").splitlines()
        if saved == paths:
            images = np.load(arr_path, mmap_mode="r")
            IMAGE_CACHE.clear()
            IMAGE_CACHE.update({p: images[i] for i, p in enumerate(paths)})
            print(f"Loaded image cache {images.shape} from {arr_path}")
            return

    print(f"Building {size}x{size} image cache ({len(paths)} images)...")
    images = np.stack([load_rgb(p, size) for p in paths], axis=0)
    np.save(arr_path, images)
    paths_path.write_text("\n".join(paths), encoding="utf-8")
    IMAGE_CACHE.clear()
    IMAGE_CACHE.update({p: images[i] for i, p in enumerate(paths)})
    print(f"Saved image cache to {arr_path}")


class InspectionDataset(Dataset):
    """PyTorch Dataset for Industrial Quality Inspection."""

    def __init__(self, frame: pd.DataFrame, train: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.train = train
        # Auto-load cached images if available for fast evaluation
        if not IMAGE_CACHE:
            arr_path = CACHE_DIR / f"images_{IMG_SIZE}.npy"
            paths_path = CACHE_DIR / f"images_{IMG_SIZE}_paths.txt"
            if arr_path.exists() and paths_path.exists():
                try:
                    paths = paths_path.read_text(encoding="utf-8").splitlines()
                    images = np.load(arr_path, mmap_mode="r")
                    IMAGE_CACHE.update({p: images[i] for i, p in enumerate(paths)})
                except Exception:
                    pass

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        cached = IMAGE_CACHE.get(row.path)
        if cached is not None:
            image = np.asarray(cached, dtype=np.float32) / 255.0
        else:
            image = load_rgb(row.path).astype(np.float32) / 255.0

        # Data augmentation during training: random horizontal flip
        if self.train and np.random.rand() < 0.5:
            image = np.ascontiguousarray(np.flip(image, axis=1))

        # Convert to CHW tensor and float label
        tensor = torch.from_numpy(image).permute(2, 0, 1)
        label = torch.tensor(row.label, dtype=torch.float32)
        return tensor, label, row.category, row.severity


def supervised_splits(
    df: pd.DataFrame, train_ratio: float = 0.70, val_ratio: float = 0.15, test_ratio: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into 70% Train, 15% Validation, 15% Test stratified by label."""
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df["label"],
        random_state=SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=temp_df["label"],
        random_state=SEED,
    )
    # Assign unique Test ID to every test image before testing
    test_df = test_df.reset_index(drop=True)
    test_df.insert(0, "test_id", [f"TEST_{i+1:04d}" for i in range(len(test_df))])
    return train_df.copy(), val_df.copy(), test_df.copy()


def make_loader(frame: pd.DataFrame, train: bool, batch_size: int = BATCH_SIZE) -> DataLoader:
    """Create a PyTorch DataLoader."""
    return DataLoader(
        InspectionDataset(frame, train=train),
        batch_size=batch_size,
        shuffle=train,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )
