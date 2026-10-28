"""Step 8: Predict on new images - outputs Defective or Non-defective with anomaly score."""
from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
import torch

from .config import CHECKPOINT_DIR, IMG_SIZE
from .dataset import load_rgb
from .evaluate import predict_image
from .models import ConvAutoencoder, DefectCNN, get_device
from .train import reconstruction_error


def inspect_image(
    image_path: str | Path,
    category: str | None = None,
    threshold: float = 0.5,
) -> dict:
    """Perform complete quality inspection on a new product image.
    
    Returns:
        dict containing predicted label ('Defective' or 'Non-defective'),
        defect probability, and optional autoencoder anomaly score & residual map.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    device = get_device()
    rgb = load_rgb(str(path), IMG_SIZE)
    tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)

    # 1. CNN Classifier Prediction
    cnn_ckpt = CHECKPOINT_DIR / "cnn_defect_classifier.pt"
    if not cnn_ckpt.exists():
        raise FileNotFoundError(f"CNN model checkpoint not found at {cnn_ckpt}. Please train the model first.")

    cnn = DefectCNN().to(device)
    cnn.load_state_dict(torch.load(cnn_ckpt, map_location=device))
    cnn.eval()

    label, prob = predict_image(cnn, tensor, threshold=threshold)

    result = {
        "image_path": str(path),
        "prediction": label,
        "defect_probability": round(prob, 4),
        "threshold": threshold,
        "category": category,
    }

    # 2. Autoencoder Anomaly Detection (if category provided and model exists)
    if category:
        ae_ckpt = CHECKPOINT_DIR / f"ae_{category}.pt"
        if ae_ckpt.exists():
            ae = ConvAutoencoder().to(device)
            ae.load_state_dict(torch.load(ae_ckpt, map_location=device))
            ae.eval()
            with torch.no_grad():
                x = tensor.unsqueeze(0).to(device)
                recon = ae(x)
                error = reconstruction_error(ae, x).item()
            result["anomaly_reconstruction_error"] = round(error, 6)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Industrial Quality Inspection: Predict on Image")
    parser.add_argument("image", help="Path to input product image")
    parser.add_argument("--category", help="Optional product category (e.g. bottle, tile, screw)", default=None)
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification probability threshold")
    args = parser.parse_args()

    res = inspect_image(args.image, category=args.category, threshold=args.threshold)
    print("\n" + "=" * 50)
    print("QUALITY INSPECTION DECISION")
    print("=" * 50)
    print(f"Image File   : {res['image_path']}")
    print(f"Decision     : {res['prediction'].upper()}")
    print(f"Probability  : {res['defect_probability']*100:.2f}% defect likelihood")
    if "anomaly_reconstruction_error" in res:
        print(f"Anomaly Error: {res['anomaly_reconstruction_error']}")
    print("=" * 50)


if __name__ == "__main__":
    main()
