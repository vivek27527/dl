"""Dataset resolution for MVTecADsmall."""
from __future__ import annotations

from pathlib import Path
from .config import CATEGORIES, DATA_CANDIDATES, DATA_ROOT


def resolve_mvtec_root() -> Path:
    """Resolve and return the MVTecADsmall root directory containing the 10 categories."""
    for base in DATA_CANDIDATES:
        if base.exists() and (base / "bottle" / "train" / "good").exists():
            return base

    if (DATA_ROOT / "bottle" / "train" / "good").exists():
        return DATA_ROOT

    raise FileNotFoundError(
        f"MVTecADsmall dataset directory not found. Checked candidates: "
        f"{[str(p) for p in DATA_CANDIDATES]}"
    )


def extract_archive(archive: Path | None = None, dest: Path | None = None) -> Path:
    """Return dataset root directly since MVTecADsmall is pre-extracted and resized."""
    root = resolve_mvtec_root()
    print(f"Using pre-extracted MVTecADsmall at {root}")
    return root


if __name__ == "__main__":
    print("Resolved MVTecADsmall root:", resolve_mvtec_root())
