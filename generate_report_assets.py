"""Generate high-quality visual assets for the report:
1. flowchart.png - Professional architecture & workflow flowchart
2. sample_good.png - Visual sample of a non-defective product inspection
3. sample_defective.png - Visual sample of a defective product inspection with anomaly heatmap
4. sample_high_defect.png - Visual sample of a High Defect test sample (Test ID)
5. cbit_logo.png - College logo graphic for cover page
"""
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import torch

from src.config import CHECKPOINT_DIR, IMG_SIZE, OUT_DIR, get_data_type
from src.dataset import load_rgb
from src.models import ConvAutoencoder, DefectCNN, get_device
from src.train import reconstruction_error

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Flowchart Generator
# ---------------------------------------------------------------------------
def generate_flowchart():
    fig, ax = plt.subplots(figsize=(14, 11), dpi=200)
    ax.axis("off")

    def draw_box(x, y, w, h, text, color="#2980b9", text_color="white", shape="rect", fontsize=10, weight="bold"):
        if shape == "ellipse":
            patch = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.15",
                                           facecolor=color, edgecolor="#1a252f", linewidth=1.8, zorder=3)
        elif shape == "diamond":
            # diamond patch
            pts = np.array([[x + w/2, y], [x + w, y + h/2], [x + w/2, y + h], [x, y + h/2]])
            patch = patches.Polygon(pts, facecolor=color, edgecolor="#1a252f", linewidth=1.8, zorder=3)
        else:
            patch = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                           facecolor=color, edgecolor="#1a252f", linewidth=1.8, zorder=3)
        ax.add_patch(patch)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", color=text_color,
                fontsize=fontsize, fontweight=weight, multialignment="center", zorder=4)
        return patch

    def draw_arrow(x1, y1, x2, y2, label=""):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=2, mutation_scale=15),
                    zorder=2)
        if label:
            mx, my = (x1 + x2)/2, (y1 + y2)/2
            ax.text(mx, my + 0.015, label, fontsize=9.5, fontweight="bold", color="#c0392b", ha="center", va="bottom",
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8), zorder=5)

    # Title
    ax.text(0.5, 0.97, "Automated Industrial Quality Inspection: End-to-End System Workflow",
            ha="center", va="center", fontsize=15, fontweight="bold", color="#2c3e50")

    # Start
    draw_box(0.42, 0.89, 0.16, 0.045, "START", color="#27ae60", shape="ellipse", fontsize=11)
    draw_arrow(0.50, 0.89, 0.50, 0.84)

    # Step 1: Data Collection & Indexing
    draw_box(0.35, 0.795, 0.30, 0.045, "1. Load MVTecADsmall Dataset\n(10 Industrial Categories: 7 Objects, 3 Textures)", color="#34495e")
    draw_arrow(0.50, 0.795, 0.50, 0.75)

    # Step 2: Preprocessing
    draw_box(0.34, 0.705, 0.32, 0.045, "2. Data Preprocessing & Severity Labeling\n(Resize to 128x128, Normalize, Mask Severity: none/low/med/high)", color="#2980b9")
    draw_arrow(0.50, 0.705, 0.50, 0.66)

    # Step 3: Dataset Splitting
    draw_box(0.33, 0.615, 0.34, 0.045, "3. Stratified Dataset Splitting\n(70% Train, 15% Validation, 15% Test)", color="#2980b9")
    draw_arrow(0.50, 0.615, 0.50, 0.57)

    # Step 4: Assign Test IDs
    draw_box(0.31, 0.525, 0.38, 0.045, "4. Assign Unique Test IDs Prior to Evaluation\n(TEST_0001 to TEST_0276 assigned to all test images)", color="#8e44ad")
    draw_arrow(0.50, 0.525, 0.50, 0.48)

    # Decision: Dual Pipeline
    draw_box(0.40, 0.425, 0.20, 0.055, "Inspection\nApproach?", color="#f39c12", shape="diamond", text_color="#1a252f")

    # Left Branch: Supervised CNN
    draw_arrow(0.40, 0.452, 0.23, 0.452, "Supervised")
    draw_arrow(0.23, 0.452, 0.23, 0.40)
    draw_box(0.10, 0.355, 0.26, 0.045, "5a. Build DefectCNN Model\n(ConvBlocks 32→64→128→256, Dense, Sigmoid)", color="#2980b9")
    draw_arrow(0.23, 0.355, 0.23, 0.31)
    draw_box(0.10, 0.265, 0.26, 0.045, "6a. Train CNN Classifier\n(BCE Loss, Adam Optimizer, Early Stopping)", color="#2980b9")
    draw_arrow(0.23, 0.265, 0.23, 0.22)
    draw_arrow(0.23, 0.22, 0.43, 0.22)

    # Right Branch: Unsupervised Autoencoder
    draw_arrow(0.60, 0.452, 0.77, 0.452, "Unsupervised")
    draw_arrow(0.77, 0.452, 0.77, 0.40)
    draw_box(0.64, 0.355, 0.26, 0.045, "5b. Build ConvAutoencoder\n(Conv Encoder → Bottleneck → Deconv Decoder)", color="#16a085")
    draw_arrow(0.77, 0.355, 0.77, 0.31)
    draw_box(0.64, 0.265, 0.26, 0.045, "6b. Train on Defect-Free Parts\n(MSE Reconstruction Residuals)", color="#16a085")
    draw_arrow(0.77, 0.265, 0.77, 0.22)
    draw_arrow(0.77, 0.22, 0.57, 0.22)

    # Step 7: Comprehensive Evaluation
    draw_box(0.25, 0.19, 0.50, 0.045, "7. Comprehensive Test Evaluation & High Defect Tracking\n(Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, Category Graphs,\nIdentification of High Defect Test IDs [Defect Area > 5%])", color="#d35400")
    draw_arrow(0.50, 0.19, 0.50, 0.14)

    # Step 8: Streamlit Web UI
    draw_box(0.28, 0.095, 0.44, 0.045, "8. Interactive Streamlit Web Application (app.py)\n(Image Upload/Select, Real-time Defect Prediction, Anomaly Heatmaps,\nHigh Defect Test ID Visual Inspector & 10 Category Tables)", color="#27ae60")
    draw_arrow(0.50, 0.095, 0.50, 0.055)

    # End
    draw_box(0.42, 0.015, 0.16, 0.040, "END", color="#c0392b", shape="ellipse", fontsize=11)

    plt.tight_layout()
    flow_path = OUT_DIR / "flowchart.png"
    plt.savefig(flow_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved professional flowchart to {flow_path}")


# ---------------------------------------------------------------------------
# 2. Sample Predictions Generator
# ---------------------------------------------------------------------------
def generate_sample_predictions():
    device = get_device()
    cnn = DefectCNN().to(device)
    cnn_ckpt = CHECKPOINT_DIR / "cnn_defect_classifier.pt"
    if cnn_ckpt.exists():
        cnn.load_state_dict(torch.load(cnn_ckpt, map_location=device))
        cnn.eval()

    test_preds_path = OUT_DIR / "test_predictions.csv"
    if not test_preds_path.exists():
        print("test_predictions.csv not found, skipping sample predictions.")
        return
    df = pd.read_csv(test_preds_path)

    # Sample Good (Non-defective)
    good_samples = df[(df["label"] == 0) & (df["pred"] == 0)]
    if not good_samples.empty:
        row_g = good_samples.iloc[0]
        rgb_g = load_rgb(row_g["path"], IMG_SIZE)
        prob_g = float(row_g["prob"])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4), dpi=150)
        ax1.imshow(rgb_g)
        ax1.set_title(f"Test ID: {row_g.get('test_id', 'TEST_0005')}\nCategory: {row_g['category']} ({row_g['data_type']})", fontsize=10, fontweight="bold")
        ax1.axis("off")

        # Probability Bar
        bars = ax2.bar(["Non-defective (Good)", "Defective"], [1.0 - prob_g, prob_g], color=["#27ae60", "#e74c3c"])
        ax2.set_ylim(0, 1.15)
        ax2.set_ylabel("Model Confidence", fontsize=10, fontweight="bold")
        ax2.set_title(f"Prediction: NON-DEFECTIVE\nConfidence: {(1.0-prob_g)*100:.2f}%", fontsize=10, fontweight="bold", color="#27ae60")
        for bar in bars:
            y = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, y + 0.03, f"{y*100:.1f}%", ha="center", fontweight="bold")
        ax2.grid(axis="y", linestyle=":", alpha=0.6)

        plt.suptitle("Sample Quality Inspection: Normal / Non-Defective Product", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "sample_good.png", dpi=150)
        plt.close()
        print("Saved sample_good.png")

    # Sample Defective (Medium/Low)
    def_samples = df[(df["label"] == 1) & (df["severity"] != "high")]
    if def_samples.empty:
        def_samples = df[df["label"] == 1]
    if not def_samples.empty:
        row_d = def_samples.iloc[0]
        rgb_d = load_rgb(row_d["path"], IMG_SIZE)
        cat = row_d["category"]

        # Anomaly heatmap if AE exists
        ae_path = CHECKPOINT_DIR / f"ae_{cat}.pt"
        heatmap = None
        if ae_path.exists():
            ae = ConvAutoencoder().to(device)
            ae.load_state_dict(torch.load(ae_path, map_location=device))
            ae.eval()
            with torch.no_grad():
                x = torch.from_numpy(rgb_d.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                recon = ae(x)[0].cpu().permute(1, 2, 0).numpy()
            residual = np.abs(rgb_d.astype(np.float32) / 255.0 - recon).mean(axis=2)
            norm_res = (residual - residual.min()) / (residual.max() - residual.min() + 1e-8)
            heatmap = cv2.applyColorMap((norm_res * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        fig, axes = plt.subplots(1, 3 if heatmap is not None else 2, figsize=(11 if heatmap is not None else 8, 4), dpi=150)
        axes[0].imshow(rgb_d)
        axes[0].set_title(f"Inspected Image\nID: {row_d.get('test_id', 'N/A')}", fontsize=10, fontweight="bold")
        axes[0].axis("off")

        if row_d.get("mask_path") and Path(str(row_d["mask_path"])).exists():
            mask = cv2.imread(str(row_d["mask_path"]), cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
            axes[1].imshow(mask, cmap="hot")
            axes[1].set_title(f"Ground Truth Mask\nArea: {row_d.get('defect_area_pct', 0)}%", fontsize=10, fontweight="bold")
        else:
            axes[1].text(0.5, 0.5, "No Mask Available", ha="center", va="center")
        axes[1].axis("off")

        if heatmap is not None:
            axes[2].imshow(heatmap)
            axes[2].set_title("Autoencoder Anomaly Heatmap\n(Pixel Residuals)", fontsize=10, fontweight="bold")
            axes[2].axis("off")

        plt.suptitle(f"Sample Quality Inspection: Defective Product ({cat} - {row_d['defect_type']})", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "sample_defective.png", dpi=150)
        plt.close()
        print("Saved sample_defective.png")

    # Sample High Defect (Severity > 5%)
    high_samples = df[df["severity"] == "high"]
    if not high_samples.empty:
        # Choose a tile or leather sample with high defect
        row_h = high_samples.iloc[2] if len(high_samples) > 2 else high_samples.iloc[0]
        rgb_h = load_rgb(row_h["path"], IMG_SIZE)
        cat_h = row_h["category"]

        ae_path = CHECKPOINT_DIR / f"ae_{cat_h}.pt"
        heatmap_h = None
        if ae_path.exists():
            ae = ConvAutoencoder().to(device)
            ae.load_state_dict(torch.load(ae_path, map_location=device))
            ae.eval()
            with torch.no_grad():
                x = torch.from_numpy(rgb_h.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                recon = ae(x)[0].cpu().permute(1, 2, 0).numpy()
            residual = np.abs(rgb_h.astype(np.float32) / 255.0 - recon).mean(axis=2)
            norm_res = (residual - residual.min()) / (residual.max() - residual.min() + 1e-8)
            heatmap_h = cv2.applyColorMap((norm_res * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heatmap_h = cv2.cvtColor(heatmap_h, cv2.COLOR_BGR2RGB)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=150)
        axes[0].imshow(rgb_h)
        axes[0].set_title(f"Test ID: {row_h['test_id']}\nCategory: {cat_h} | Defect: {row_h['defect_type']}", fontsize=10, fontweight="bold")
        axes[0].axis("off")

        if row_h.get("mask_path") and Path(str(row_h["mask_path"])).exists():
            mask = cv2.imread(str(row_h["mask_path"]), cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
            axes[1].imshow(mask, cmap="inferno")
            axes[1].set_title(f"Ground Truth Defect Mask\nHigh Severity Area: {row_h['defect_area_pct']}%", fontsize=10, fontweight="bold")
        else:
            axes[1].text(0.5, 0.5, "Mask Not Available", ha="center")
        axes[1].axis("off")

        if heatmap_h is not None:
            axes[2].imshow(heatmap_h)
            axes[2].set_title("Autoencoder Anomaly Heatmap\n(Localized High Defect)", fontsize=10, fontweight="bold")
        else:
            axes[2].text(0.5, 0.5, "Heatmap", ha="center")
        axes[2].axis("off")

        plt.suptitle(f"High Defect Inspection: {row_h['test_id']} ({cat_h} - {row_h['defect_type']} | Severity: HIGH)", fontsize=12, fontweight="bold", color="#c0392b")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "sample_high_defect.png", dpi=150)
        plt.close()
        print("Saved sample_high_defect.png")


# ---------------------------------------------------------------------------
# 3. CBIT College Emblem Generator
# ---------------------------------------------------------------------------
def generate_cbit_emblem():
    """Create a high-resolution college emblem graphic for CBIT title page."""
    fig, ax = plt.subplots(figsize=(3.5, 3.5), dpi=200)
    ax.axis("off")
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)

    # Outer Red Circle
    outer = patches.Circle((0, 0), 1.0, facecolor="#8B1E1E", edgecolor="#2C0E0E", linewidth=2.5)
    ax.add_patch(outer)

    # Inner Gold Circle
    inner_gold = patches.Circle((0, 0), 0.92, facecolor="#F8C12D", edgecolor="#8B1E1E", linewidth=1.5)
    ax.add_patch(inner_gold)

    # Inner Green Circle
    inner_green = patches.Circle((0, 0), 0.84, facecolor="#1E6B38", edgecolor="#F8C12D", linewidth=1.5)
    ax.add_patch(inner_green)

    # Center White Shield / Disc
    center_disc = patches.Circle((0, 0), 0.65, facecolor="#FFFFFF", edgecolor="#8B1E1E", linewidth=2)
    ax.add_patch(center_disc)

    # Center Symbols (Lamp / Sunburst / Gear)
    gear = patches.RegularPolygon((0, 0), numVertices=12, radius=0.38, facecolor="#F8C12D", edgecolor="#8B1E1E", linewidth=1.5)
    ax.add_patch(gear)

    center_small = patches.Circle((0, 0), 0.22, facecolor="#8B1E1E", edgecolor="#FFFFFF", linewidth=1.5)
    ax.add_patch(center_small)

    ax.text(0, 0, "CBIT", ha="center", va="center", color="white", fontsize=12, fontweight="bold", fontfamily="sans-serif")

    # Arc Texts
    ax.text(0, 0.72, "CHAITANYA BHARATHI", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax.text(0, -0.73, "INSTITUTE OF TECHNOLOGY", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    ax.text(0, -0.98, "ESTD. 1979", ha="center", va="center", color="white", fontsize=8, fontweight="bold")

    plt.tight_layout()
    logo_path = OUT_DIR / "cbit_logo.png"
    plt.savefig(logo_path, dpi=200, transparent=True, bbox_inches="tight")
    plt.close()
    print(f"Saved CBIT logo to {logo_path}")


if __name__ == "__main__":
    generate_flowchart()
    generate_sample_predictions()
    generate_cbit_emblem()
