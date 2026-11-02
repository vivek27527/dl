"""Step 8: Predict on new images - outputs Defective or Non-defective with anomaly score."""
from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
import torch

from .config import CHECKPOINT_DIR, IMG_SIZE, RESNET_CHECKPOINT, CNN_CHECKPOINT
from .dataset import load_rgb
from .evaluate import predict_image
from .models import ConvAutoencoder, DefectCNN, ResNet50Defect, get_device
from .train import reconstruction_error


def load_classifier(model_name: str | None = None) -> tuple[torch.nn.Module, str]:
    """Load classifier model (ResNet-50 or Custom DefectCNN) with graceful fallback."""
    device = get_device()
    resnet_path = RESNET_CHECKPOINT
    cnn_path = CNN_CHECKPOINT

    if model_name == "cnn" and cnn_path.exists():
        model = DefectCNN().to(device)
        model.load_state_dict(torch.load(cnn_path, map_location=device))
        model.eval()
        return model, "Custom DefectCNN (4-Block)"

    if (model_name in ("resnet50", None)) and resnet_path.exists():
        model = ResNet50Defect(pretrained=False).to(device)
        model.load_state_dict(torch.load(resnet_path, map_location=device))
        model.eval()
        return model, "ResNet-50 (Transfer Learning)"

    if cnn_path.exists():
        sd = torch.load(cnn_path, map_location=device)
        if any("resnet" in k for k in sd.keys()):
            model = ResNet50Defect(pretrained=False).to(device)
            model.load_state_dict(sd)
            model_title = "ResNet-50 (Transfer Learning)"
        else:
            model = DefectCNN().to(device)
            model.load_state_dict(sd)
            model_title = "Custom DefectCNN (4-Block)"
        model.eval()
        return model, model_title

    raise FileNotFoundError(
        f"No classifier checkpoint found at {resnet_path} or {cnn_path}. "
        "Please train the model first using: python run_all.py --model resnet50"
    )


def inspect_image(
    image_path: str | Path,
    category: str | None = None,
    threshold: float = 0.5,
    model_type: str | None = None,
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

    # 1. Defect Classifier Prediction (ResNet-50 or Custom CNN)
    model, model_title = load_classifier(model_type)
    label, prob = predict_image(model, tensor, threshold=threshold)

    result = {
        "image_path": str(path),
        "model_architecture": model_title,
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
    parser.add_argument("--model", choices=["resnet50", "cnn"], default="resnet50", help="Model architecture")
    args = parser.parse_args()

    res = inspect_image(args.image, category=args.category, threshold=args.threshold, model_type=args.model)
    print("\n" + "=" * 50)
    print("QUALITY INSPECTION DECISION")
    print("=" * 50)
    print(f"Image File   : {res['image_path']}")
    print(f"Architecture : {res.get('model_architecture', 'CNN')}")
    print(f"Decision     : {res['prediction'].upper()}")
    print(f"Probability  : {res['defect_probability']*100:.2f}% defect likelihood")
    if "anomaly_reconstruction_error" in res:
        print(f"Anomaly Error: {res['anomaly_reconstruction_error']}")
    print("=" * 50)


if __name__ == "__main__":
    main()
