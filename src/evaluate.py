"""Model evaluation: Accuracy, Precision, Recall, F1-Score, Confusion Matrix, and Category Accuracy Graphs."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import OUT_DIR, get_data_type
from .dataset import make_loader
from .models import DefectCNN, ResNet50Defect, get_device
from .reports import safe_save_csv


def collect_predictions(model: torch.nn.Module, frame: pd.DataFrame) -> pd.DataFrame:
    """Run model inference over a dataset DataFrame and return augmented dataframe with probs and preds."""
    # Ensure a unique Test ID is assigned to every image before testing
    frame = frame.copy()
    if "test_id" not in frame.columns:
        frame = frame.reset_index(drop=True)
        frame.insert(0, "test_id", [f"TEST_{i+1:04d}" for i in range(len(frame))])

    device = get_device()
    loader = make_loader(frame, train=False)
    probs, labels, categories, severities = [], [], [], []

    model.eval()
    with torch.no_grad():
        for images, y, cats, sevs in loader:
            logits = model(images.to(device))
            p = torch.sigmoid(logits).cpu().numpy()
            probs.extend(p.tolist())
            labels.extend(y.numpy().tolist())
            categories.extend(list(cats))
            severities.extend(list(sevs))

    out = frame.copy()
    out["prob"] = probs
    out["pred"] = (np.array(probs) >= 0.5).astype(int)
    out["predicted_label"] = np.where(out["pred"] == 1, "Defective", "Non-defective")

    # Put test_id as the leading column
    cols = ["test_id"] + [c for c in out.columns if c != "test_id"]
    out = out[cols]
    return out


def plot_category_accuracy(per_cat_eval_df: pd.DataFrame, overall_acc: float | None = None) -> Path:
    """Generate and save publication-quality bar graphs of Accuracy by Category and Data Type."""
    df = per_cat_eval_df.copy()
    if "Data_Type" not in df.columns:
        df["Data_Type"] = df["Category"].apply(get_data_type)

    # Sort ascending for horizontal display
    df = df.sort_values(by="Accuracy", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 6.2))

    # Color palette: Steel Blue for Objects, Emerald Teal for Textures
    colors = ["#16a085" if dt == "Texture" else "#2980b9" for dt in df["Data_Type"]]

    bars = ax.barh(df["Category"], df["Accuracy"] * 100, color=colors, height=0.62, edgecolor="#2c3e50", linewidth=0.8)

    # Annotate bars with accuracy percentage and sample count
    for bar, acc, n, dt in zip(bars, df["Accuracy"], df["Test_Samples"], df["Data_Type"]):
        width = bar.get_width()
        ax.text(
            width + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.1f}%  (n={n})",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color="#2c3e50",
        )

    # Benchmark reference line for overall model accuracy
    if overall_acc is not None:
        ov_pct = overall_acc * 100
        ax.axvline(
            ov_pct,
            color="#e74c3c",
            linestyle="--",
            linewidth=2.2,
            label=f"Overall Test Accuracy: {ov_pct:.1f}%",
        )

    # Legend
    legend_elements = [
        Patch(facecolor="#2980b9", edgecolor="#2c3e50", label="Object Data Type"),
        Patch(facecolor="#16a085", edgecolor="#2c3e50", label="Texture Data Type"),
    ]
    if overall_acc is not None:
        legend_elements.append(
            Line2D([0], [0], color="#e74c3c", linestyle="--", linewidth=2.2, label=f"Overall Mean: {overall_acc*100:.1f}%")
        )

    ax.legend(handles=legend_elements, loc="lower right", framealpha=0.92, fontsize=10)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Test Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Industrial Category", fontsize=11, fontweight="bold")
    ax.set_title("Test Accuracy by Category & Data Type (MVTecADsmall)", fontsize=13, fontweight="bold", pad=15)
    ax.grid(axis="x", linestyle=":", alpha=0.65)
    plt.tight_layout()

    graph_path = OUT_DIR / "category_accuracy_graph.png"
    plt.savefig(graph_path, dpi=150)
    plt.close()
    print(f"Saved Category Accuracy Graph to: {graph_path}")

    # Also generate a 2-panel comparative graph showing Accuracy + Defect Breakdown
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))

    # Panel 1: Accuracy bar chart
    bars1 = ax1.barh(df["Category"], df["Accuracy"] * 100, color=colors, height=0.6, edgecolor="#2c3e50")
    for bar in bars1:
        w = bar.get_width()
        ax1.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9.5, fontweight="bold")
    if overall_acc is not None:
        ax1.axvline(overall_acc * 100, color="#e74c3c", linestyle="--", linewidth=2)
    ax1.set_xlim(0, 115)
    ax1.set_xlabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax1.set_title("Classification Accuracy by Category", fontsize=12, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.6)

    # Panel 2: True vs Predicted Defective Counts
    x = np.arange(len(df))
    w = 0.38
    ax2.barh(x - w/2, df["True_Defective"], height=w, label="Actual Defective", color="#e74c3c", alpha=0.85)
    ax2.barh(x + w/2, df["Pred_Defective"], height=w, label="Predicted Defective", color="#3498db", alpha=0.85)
    ax2.set_yticks(x)
    ax2.set_yticklabels(df["Category"])
    ax2.set_xlabel("Number of Samples", fontsize=11, fontweight="bold")
    ax2.set_title("Actual vs. Predicted Defect Counts", fontsize=12, fontweight="bold")
    ax2.legend(loc="lower right")
    ax2.grid(axis="x", linestyle=":", alpha=0.6)

    plt.suptitle("Quality Inspection Performance Analysis Across 10 Categories", fontsize=14, fontweight="bold")
    plt.tight_layout()
    comparison_path = OUT_DIR / "category_evaluation_comparison.png"
    plt.savefig(comparison_path, dpi=150)
    plt.close()
    print(f"Saved Detailed Category Comparison Graph to: {comparison_path}")

    return graph_path


def evaluate_cnn(model: torch.nn.Module, test_df: pd.DataFrame) -> dict:
    """Evaluate CNN performance on the test set and generate confusion matrix & accuracy graphs."""
    scored = collect_predictions(model, test_df)
    y_true = scored["label"].values
    y_pred = scored["pred"].values
    y_prob = scored["prob"].values

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    roc_auc = (
        float(roc_auc_score(y_true, y_prob))
        if len(set(y_true)) > 1
        else float("nan")
    )

    metrics = {
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "ROC-AUC": round(roc_auc, 4) if not np.isnan(roc_auc) else "N/A",
        "Total Test Samples": len(test_df),
        "Non-defective (True 0)": int((y_true == 0).sum()),
        "Defective (True 1)": int((y_true == 1).sum()),
    }

    print("\n" + "=" * 60)
    print("7. EVALUATION RESULTS (Test Set)")
    print("=" * 60)
    for k, v in metrics.items():
        print(f" - {k:<25}: {v}")

    print("\nDetailed Classification Report:")
    print(
        classification_report(
            y_true, y_pred, target_names=["Non-defective (0)", "Defective (1)"]
        )
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred: Non-defective", "Pred: Defective"],
        yticklabels=["Actual: Non-defective", "Actual: Defective"],
    )
    plt.title("CNN Confusion Matrix (Defective vs Non-defective)", fontsize=12)
    plt.ylabel("Ground Truth")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    cm_path = OUT_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved Confusion Matrix visualization to: {cm_path}")

    # Per-category test breakdown
    per_cat_rows = []
    for cat, g in scored.groupby("category"):
        cat_acc = (g["label"] == g["pred"]).mean()
        per_cat_rows.append(
            {
                "Category": cat,
                "Data_Type": get_data_type(cat),
                "Test_Samples": len(g),
                "Accuracy": round(float(cat_acc), 4),
                "True_Defective": int((g["label"] == 1).sum()),
                "Pred_Defective": int((g["pred"] == 1).sum()),
            }
        )
    per_cat_eval_df = pd.DataFrame(per_cat_rows)
    safe_save_csv(per_cat_eval_df, OUT_DIR / "test_evaluation_per_category.csv")
    print("\nTest Performance per Category:")
    print(per_cat_eval_df.to_string(index=False))

    # Generate Accuracy Graph by Category!
    plot_category_accuracy(per_cat_eval_df, overall_acc=acc)

    # Save CSVs
    safe_save_csv(scored, OUT_DIR / "test_predictions.csv")

    # =============================================================
    # Identify and Generate Test IDs with High Defect (Severity > 5%)
    # =============================================================
    high_defect_df = scored[scored["severity"] == "high"].copy()
    high_defect_test_ids = high_defect_df["test_id"].tolist() if "test_id" in high_defect_df.columns else []

    print("\n" + "=" * 75)
    print("TEST SAMPLES WITH HIGH DEFECT (Severity: 'high' / Defect Area > 5%)")
    print("=" * 75)
    print(f"Total High Defect Samples in Test Set: {len(high_defect_df)} / {len(scored)}")
    print(f"Generated High Defect Test IDs:\n{high_defect_test_ids}\n")

    if not high_defect_df.empty:
        display_cols = [
            "test_id",
            "category",
            "data_type",
            "defect_type",
            "severity",
            "defect_area_pct",
            "predicted_label",
            "prob",
        ]
        valid_cols = [c for c in display_cols if c in high_defect_df.columns]
        formatted_high = high_defect_df[valid_cols].copy()
        if "prob" in formatted_high.columns:
            formatted_high["prob"] = (formatted_high["prob"] * 100).round(2).astype(str) + "%"
        print("Detailed High Defect Test Samples Table:")
        print(formatted_high.to_string(index=False))

    # Save dedicated high defect test IDs CSV & TXT files
    high_defect_csv = OUT_DIR / "high_defect_test_ids.csv"
    safe_save_csv(high_defect_df, high_defect_csv)

    txt_path = OUT_DIR / "high_defect_test_ids.txt"
    try:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("# Automated Industrial Quality Inspection - High Defect Test IDs\n")
            f.write(f"# Total Test Samples: {len(scored)}\n")
            f.write(f"# Total High Defect Test Samples: {len(high_defect_df)}\n\n")
            f.write("=" * 70 + "\n")
            f.write("HIGH DEFECT TEST IDs LIST:\n")
            f.write("=" * 70 + "\n")
            f.write(", ".join(high_defect_test_ids) + "\n\n")
            f.write("=" * 70 + "\n")
            f.write("DETAILED HIGH DEFECT SPECIFICATIONS:\n")
            f.write("=" * 70 + "\n")
            for _, row in high_defect_df.iterrows():
                f.write(
                    f"[{row.get('test_id', 'N/A')}] Category: {row.get('category')} ({row.get('data_type')}) | "
                    f"Defect: {row.get('defect_type')} | Severity: {row.get('severity')} "
                    f"(Defect Area: {row.get('defect_area_pct', 0)}%) | "
                    f"Predicted: {row.get('predicted_label')} (Confidence: {float(row.get('prob', 0))*100:.2f}%)\n"
                )
        print(f"\nSaved High Defect Test IDs to:")
        print(f" - CSV: {high_defect_csv}")
        print(f" - TXT: {txt_path}")
    except Exception as e:
        print(f"[Warning] Could not write high defect text file: {e}")

    metrics["High_Defect_Count"] = len(high_defect_df)
    metrics["High_Defect_Test_IDs"] = ", ".join(high_defect_test_ids)

    safe_save_csv(pd.DataFrame([metrics]), OUT_DIR / "cnn_metrics.csv")
    return metrics


def predict_image(
    model: torch.nn.Module, image_tensor: torch.Tensor, threshold: float = 0.5
) -> tuple[str, float]:
    """Single image inference: returns predicted class label and defect probability."""
    device = get_device()
    model.eval()
    with torch.no_grad():
        logit = model(image_tensor.unsqueeze(0).to(device))
        prob = float(torch.sigmoid(logit).cpu())
    label = "Defective" if prob >= threshold else "Non-defective"
    return label, prob
