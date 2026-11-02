"""Training routines for supervised CNN classifier and unsupervised convolutional autoencoders."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import (
    AE_EPOCHS,
    CHECKPOINT_DIR,
    CNN_CHECKPOINT,
    CNN_EPOCHS,
    OUT_DIR,
    RESNET_CHECKPOINT,
    SEED,
)
from .dataset import InspectionDataset, make_loader
from .models import ConvAutoencoder, DefectCNN, ResNet50Defect, get_device, get_model
from .reports import safe_save_csv


def train_cnn(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    epochs: int = CNN_EPOCHS,
    model_type: str = "resnet50",
) -> nn.Module:
    """Train the defect classifier (ResNet-50 transfer learning or custom DefectCNN)."""
    device = get_device()
    is_resnet = "resnet" in model_type.lower()
    print(f"\n[Training] Model Architecture: {'ResNet-50 (Transfer Learning)' if is_resnet else 'Custom DefectCNN (4-Block)'}")
    print(f"[Training] Using device: {device}")

    model = get_model(name=model_type, pretrained=True).to(device)
    train_loader = make_loader(train_df, train=True)
    val_loader = make_loader(val_df, train=False)

    pos = max(int(train_df.label.sum()), 1)
    neg = max(len(train_df) - pos, 1)
    pos_weight = torch.tensor([min(float(neg / pos), 2.5)], device=device)
    print(f"[Training] Samples: Train={len(train_df)} (Pos={pos}, Neg={neg}, pos_weight={pos_weight.item():.2f}), Val={len(val_df)}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    lr = 2e-4 if is_resnet else 1e-3
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5
    )

    best_val_loss = float("inf")
    best_state = None
    patience, stalled = 5, 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        total_train = 0

        for images, labels, _, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(images)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            train_correct += (preds == labels).sum().item()
            total_train += len(images)

        train_loss /= total_train
        train_acc = train_correct / total_train

        # Validation step
        model.eval()
        val_loss = 0.0
        val_correct = 0
        total_val = 0

        with torch.no_grad():
            for images, labels, _, _ in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item() * len(images)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += (preds == labels).sum().item()
                total_val += len(images)

        val_loss /= total_val
        val_acc = val_correct / total_val
        scheduler.step(val_loss)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc*100:.2f}%"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stalled = 0
        else:
            stalled += 1
            if stalled >= patience:
                print(f"[Training] Early stopping triggered after {epoch} epochs.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt_path = RESNET_CHECKPOINT if is_resnet else CNN_CHECKPOINT
    torch.save(model.state_dict(), ckpt_path)
    # Also save as default cnn_defect_classifier.pt so existing tooling continues seamlessly
    if is_resnet:
        torch.save(model.state_dict(), CHECKPOINT_DIR / "cnn_defect_classifier.pt")

    hist_df = pd.DataFrame(history)
    hist_name = "resnet50_history.csv" if is_resnet else "cnn_history.csv"
    safe_save_csv(hist_df, OUT_DIR / hist_name)
    safe_save_csv(hist_df, OUT_DIR / "cnn_history.csv")
    print(f"[Training] Best {model_type.upper()} model checkpoint saved to: {ckpt_path}")

    # Plot training loss & accuracy curves
    plt.figure(figsize=(10, 4.5))
    plt.subplot(1, 2, 1)
    plt.plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss", marker="o", color="#2980b9")
    plt.plot(hist_df["epoch"], hist_df["val_loss"], label="Val Loss", marker="s", color="#e74c3c")
    plt.title(f"{'ResNet-50' if is_resnet else 'CNN'} Loss Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.subplot(1, 2, 2)
    plt.plot(hist_df["epoch"], hist_df["train_acc"] * 100, label="Train Accuracy", marker="o", color="#2980b9")
    plt.plot(hist_df["epoch"], hist_df["val_acc"] * 100, label="Val Accuracy", marker="s", color="#27ae60")
    plt.title(f"{'ResNet-50' if is_resnet else 'CNN'} Accuracy Curves")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "training_curves.png", dpi=150)
    plt.close()
    return model
    plt.savefig(OUT_DIR / "training_curves.png", dpi=150)
    plt.close()
    return model


def reconstruction_error(model: ConvAutoencoder, images: torch.Tensor) -> torch.Tensor:
    """Mean squared error between input images and their reconstructions."""
    recon = model(images)
    return ((images - recon) ** 2).mean(dim=(1, 2, 3))


def train_autoencoder(category_df: pd.DataFrame, category: str, epochs: int = AE_EPOCHS) -> dict:
    """Train unsupervised autoencoder on defect-free 'good' images and score anomalies."""
    device = get_device()
    good_train = category_df[category_df.split == "train"]
    test_df = category_df[category_df.split == "test"]
    if good_train.empty or test_df.empty:
        return {"category": category, "auroc": np.nan, "threshold": np.nan}

    tr, va = train_test_split(good_train, test_size=0.15, random_state=SEED)
    model = ConvAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(InspectionDataset(tr, train=True), batch_size=16, shuffle=True)

    best_loss, stalled, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for images, _, _, _ in loader:
            images = images.to(device)
            optimizer.zero_grad()
            recon = model(images)
            loss = criterion(recon, images)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(images)

        epoch_loss = running / len(tr)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stalled = 0
        else:
            stalled += 1
            if stalled >= 4:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    torch.save(model.state_dict(), CHECKPOINT_DIR / f"ae_{category}.pt")

    def get_scores(frame: pd.DataFrame) -> np.ndarray:
        dl = DataLoader(InspectionDataset(frame, train=False), batch_size=32)
        out = []
        with torch.no_grad():
            for images, _, _, _ in dl:
                err = reconstruction_error(model, images.to(device))
                out.extend(err.cpu().numpy().tolist())
        return np.array(out)

    val_scores = get_scores(va)
    threshold = float(val_scores.mean() + 3.0 * (val_scores.std() if val_scores.std() > 0 else 0.01))
    test_scores = get_scores(test_df)

    if len(set(test_df.label.values)) > 1:
        auroc = float(roc_auc_score(test_df.label.values, test_scores))
    else:
        auroc = float("nan")

    pred = (test_scores > threshold).astype(int)
    acc = float((pred == test_df.label.values).mean())

    return {
        "category": category,
        "auroc": round(auroc, 4) if not np.isnan(auroc) else None,
        "accuracy": round(acc, 4),
        "threshold": round(threshold, 6),
        "n_train_good": int(len(good_train)),
        "n_test": int(len(test_df)),
    }


def load_cnn(path: Path | None = None) -> DefectCNN:
    """Load trained CNN classifier checkpoint."""
    device = get_device()
    model = DefectCNN().to(device)
    ckpt = path or (CHECKPOINT_DIR / "cnn_defect_classifier.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return model
