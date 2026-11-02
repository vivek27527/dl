"""Streamlit Web Application: Automated Industrial Quality Inspection (MVTecADsmall)."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.config import (
    CATEGORIES,
    CHECKPOINT_DIR,
    CNN_CHECKPOINT,
    DATA_ROOT,
    IMG_SIZE,
    OUT_DIR,
    REPORT_DIR,
    RESNET_CHECKPOINT,
    get_data_type,
)
from src.dataset import load_rgb
from src.evaluate import predict_image
from src.models import ConvAutoencoder, DefectCNN, ResNet50Defect, get_device
from src.train import reconstruction_error

st.set_page_config(
    page_title="Industrial Quality Inspection - MVTecADsmall",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Automated Industrial Quality Inspection")
st.subheader("Deep Learning Defect Classification (ResNet-50 / CNN) & Autoencoder Anomaly Detection")

# Sidebar navigation & model selection
st.sidebar.markdown("### Model Selection")
model_choice = st.sidebar.selectbox(
    "Classifier Architecture:",
    [
        "ResNet-50 (Transfer Learning - Recommended)",
        "Custom DefectCNN (4-Block Baseline)",
    ],
    index=0,
)


@st.cache_resource
def load_inspection_model(choice: str):
    device = get_device()
    prefer_resnet = "ResNet-50" in choice

    if prefer_resnet and RESNET_CHECKPOINT.exists():
        model = ResNet50Defect(pretrained=False).to(device)
        model.load_state_dict(torch.load(RESNET_CHECKPOINT, map_location=device))
        model.eval()
        return model, "ResNet-50 (Transfer Learning)"

    if (not prefer_resnet) and CNN_CHECKPOINT.exists():
        sd = torch.load(CNN_CHECKPOINT, map_location=device)
        if not any("resnet" in k for k in sd.keys()):
            model = DefectCNN().to(device)
            model.load_state_dict(sd)
            model.eval()
            return model, "Custom DefectCNN (4-Block)"

    # Fallback to cnn_defect_classifier.pt
    if CNN_CHECKPOINT.exists():
        sd = torch.load(CNN_CHECKPOINT, map_location=device)
        if any("resnet" in k for k in sd.keys()):
            model = ResNet50Defect(pretrained=False).to(device)
            model.load_state_dict(sd)
            model.eval()
            return model, "ResNet-50 (Transfer Learning)"
        else:
            model = DefectCNN().to(device)
            model.load_state_dict(sd)
            model.eval()
            return model, "Custom DefectCNN (4-Block)"

    if RESNET_CHECKPOINT.exists():
        model = ResNet50Defect(pretrained=False).to(device)
        model.load_state_dict(torch.load(RESNET_CHECKPOINT, map_location=device))
        model.eval()
        return model, "ResNet-50 (Transfer Learning)"

    return None, None


model, loaded_model_name = load_inspection_model(model_choice)
if model is None:
    st.error("Model checkpoint not found. Please train the model first by running:")
    st.code("python run_all.py --model resnet50")
    st.stop()

st.sidebar.caption(f"Active Model: **{loaded_model_name}**")

# Sidebar navigation
page = st.sidebar.radio(
    "Navigation",
    [
        "Quality Inspection (Inference)",
        "High Defect Test Samples (Test IDs)",
        "10 Categories & Severity Tables",
        "Model Performance",
    ],
)

if page == "Quality Inspection (Inference)":
    st.markdown("### Step 8: Predict on New Images")
    st.write(
        "Upload a product image or choose a sample from the test dataset to classify as "
        "**Defective** or **Non-defective**, and generate an anomaly heatmap."
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        category = st.selectbox(
            "Select Industrial Product Category:",
            CATEGORIES,
            index=0,
        )
        data_type = get_data_type(category)
        st.info(f"Category: **{category}** | Data Type: **{data_type}**")

        mode = st.radio("Image Source:", ["Choose Sample Test Image", "Upload Custom Image"])
        selected_path = None

        if mode == "Choose Sample Test Image":
            cat_dir = DATA_ROOT / category / "test"
            if cat_dir.exists():
                all_test_imgs = list(cat_dir.glob("*/*.png"))
                if all_test_imgs:
                    def format_path(p: Path):
                        defect_name = p.parent.name
                        return f"[{defect_name}] {p.name}"

                    chosen = st.selectbox("Select Test Sample:", all_test_imgs, format_func=format_path)
                    selected_path = chosen
            else:
                st.warning(f"Test directory not found at {cat_dir}")
        else:
            uploaded = st.file_uploader("Upload Product Image (PNG/JPG):", type=["png", "jpg", "jpeg"])
            if uploaded is not None:
                tmp = OUT_DIR / "_upload.png"
                tmp.write_bytes(uploaded.getvalue())
                selected_path = tmp

        threshold = st.slider("Classification Threshold:", 0.1, 0.9, 0.5, 0.05)

    with col2:
        if selected_path is not None and Path(selected_path).exists():
            rgb = load_rgb(str(selected_path), IMG_SIZE)
            tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)

            label, prob = predict_image(model, tensor, threshold=threshold)

            st.write("#### Inspection Result")
            st.caption(f"Evaluated with: **{loaded_model_name}**")
            if label == "Defective":
                st.error(f"### Result: **DEFECTIVE** (Confidence: {prob*100:.2f}%)")
            else:
                st.success(f"### Result: **NON-DEFECTIVE (GOOD)** (Confidence: {(1-prob)*100:.2f}%)")

            img_col1, img_col2 = st.columns(2)
            with img_col1:
                st.image(rgb, caption="Inspected Image (128x128 RGB)", use_column_width=True)

            with img_col2:
                # Autoencoder Anomaly Residual Map
                ae_path = CHECKPOINT_DIR / f"ae_{category}.pt"
                if ae_path.exists():
                    device = get_device()
                    ae = ConvAutoencoder().to(device)
                    ae.load_state_dict(torch.load(ae_path, map_location=device))
                    ae.eval()
                    with torch.no_grad():
                        x = tensor.unsqueeze(0).to(device)
                        recon = ae(x)[0].cpu().permute(1, 2, 0).numpy()
                        err = reconstruction_error(ae, x).item()
                    residual = np.abs(rgb.astype(np.float32) / 255.0 - recon).mean(axis=2)
                    norm_res = (residual - residual.min()) / (residual.max() - residual.min() + 1e-8)
                    heatmap = cv2.applyColorMap((norm_res * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                    st.image(heatmap, caption=f"Anomaly Residual Heatmap (Error: {err:.5f})", use_column_width=True)
                else:
                    st.info("Autoencoder checkpoint for this category not yet generated.")

elif page == "High Defect Test Samples (Test IDs)":
    st.markdown("### High Defect Test Samples & Unique Test IDs")
    st.write(
        "Before model evaluation, each test image is assigned a unique **Test ID** (`TEST_0001`, `TEST_0002`, ...). "
        "This section highlights all test samples classified with **High Defect** severity (defect area > 5% of product surface)."
    )

    high_defect_csv = OUT_DIR / "high_defect_test_ids.csv"
    test_preds_csv = OUT_DIR / "test_predictions.csv"

    high_df = None
    if high_defect_csv.exists():
        try:
            high_df = pd.read_csv(high_defect_csv)
        except Exception:
            pass

    if (high_df is None or high_df.empty) and test_preds_csv.exists():
        try:
            all_preds = pd.read_csv(test_preds_csv)
            if "severity" in all_preds.columns:
                high_df = all_preds[all_preds["severity"] == "high"].copy()
        except Exception:
            pass

    if high_df is not None and not high_df.empty:
        total_test = 276
        if test_preds_csv.exists():
            try:
                total_test = len(pd.read_csv(test_preds_csv))
            except Exception:
                pass

        test_ids_list = high_df["test_id"].dropna().tolist() if "test_id" in high_df.columns else []

        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            st.metric("Total Test Images", f"{total_test}")
        with m_col2:
            st.metric("High Defect Test Samples", f"{len(high_df)}")
        with m_col3:
            st.metric("Severity Threshold", "> 5.0% Area")

        st.success(f"**Generated High Defect Test IDs ({len(test_ids_list)} items):** " + ", ".join(f"`{tid}`" for tid in test_ids_list))

        st.write("#### Table of High Defect Test Samples")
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
        valid_cols = [c for c in display_cols if c in high_df.columns]
        st.dataframe(high_df[valid_cols], use_container_width=True)

        st.markdown("---")
        st.subheader("Interactive Visual Inspection of High Defect Test Samples")

        options = []
        for _, row in high_df.iterrows():
            tid = row.get("test_id", "N/A")
            cat = row.get("category", "")
            def_t = row.get("defect_type", "")
            pct = row.get("defect_area_pct", 0)
            options.append((tid, cat, def_t, pct, row.get("path"), row.get("mask_path"), row.get("predicted_label"), row.get("prob", 0)))

        def format_option(opt):
            return f"[{opt[0]}] Category: {opt[1]} | Defect: {opt[2]} | Defect Area: {opt[3]}%"

        chosen_opt = st.selectbox("Select High Defect Test Sample:", options, format_func=format_option)

        if chosen_opt:
            tid, cat, def_t, pct, img_path, mask_p, p_label, p_prob = chosen_opt
            st.info(f"Inspecting **{tid}** — Category: **{cat}** ({get_data_type(cat)}) | Defect: **{def_t}** | Severity: **high** ({pct}% surface area)")

            v_col1, v_col2, v_col3 = st.columns(3)

            with v_col1:
                st.write("**1. Inspected Test Image (128x128)**")
                if img_path and Path(img_path).exists():
                    rgb = load_rgb(str(img_path), IMG_SIZE)
                    st.image(rgb, caption=f"Test Sample: {tid}", use_column_width=True)
                else:
                    st.warning("Image file not accessible")

            with v_col2:
                st.write("**2. Ground Truth Defect Mask**")
                if mask_p and Path(str(mask_p)).exists():
                    mask_img = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
                    if mask_img is not None:
                        mask_resized = cv2.resize(mask_img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
                        st.image(mask_resized, caption=f"Ground Truth Mask ({pct}% defect)", use_column_width=True)
                else:
                    st.info("Defect mask not applicable / not found")

            with v_col3:
                st.write("**3. Anomaly Residual Heatmap**")
                ae_path = CHECKPOINT_DIR / f"ae_{cat}.pt"
                if ae_path.exists() and img_path and Path(img_path).exists():
                    device = get_device()
                    ae = ConvAutoencoder().to(device)
                    ae.load_state_dict(torch.load(ae_path, map_location=device))
                    ae.eval()
                    with torch.no_grad():
                        x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                        recon = ae(x)[0].cpu().permute(1, 2, 0).numpy()
                        err = reconstruction_error(ae, x).item()
                    residual = np.abs(rgb.astype(np.float32) / 255.0 - recon).mean(axis=2)
                    norm_res = (residual - residual.min()) / (residual.max() - residual.min() + 1e-8)
                    heatmap = cv2.applyColorMap((norm_res * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                    st.image(heatmap, caption=f"Anomaly Heatmap (Residual Error: {err:.5f})", use_column_width=True)
                else:
                    st.info("Autoencoder checkpoint for this category not yet generated.")
    else:
        st.info("High defect test data not found yet. Please run: `python run_all.py` to evaluate the model.")

elif page == "10 Categories & Severity Tables":
    st.markdown("### 10 Categories of Data Types in MVTecADsmall")
    st.write(
        "Breakdown of all 10 industrial categories (Object vs. Texture data types) with "
        "defect severity levels categorized into **no**, **low** (<1%), **medium** (1-5%), and **high** (>5%)."
    )

    summary_file = OUT_DIR / "category_summary.csv"
    if summary_file.exists():
        sum_df = pd.read_csv(summary_file)
        st.dataframe(sum_df, use_container_width=True)

    st.markdown("---")
    st.subheader("Separate Table per Category")
    sel_cat = st.selectbox("View Table for Category:", CATEGORIES)
    cat_table_path = REPORT_DIR / f"{sel_cat}_severity_table.csv"
    if cat_table_path.exists():
        cat_df = pd.read_csv(cat_table_path)
        st.write(f"**Data Type**: `{get_data_type(sel_cat)}` | **Category**: `{sel_cat}`")
        st.dataframe(cat_df, use_container_width=True)
    else:
        st.warning("Category table CSV not found. Please run: python run_all.py --reports-only")

elif page == "Model Performance":
    st.markdown("### CNN & Anomaly Detection Performance Evaluation")

    col1, col2 = st.columns(2)
    with col1:
        st.write("#### Confusion Matrix")
        cm_path = OUT_DIR / "confusion_matrix.png"
        if cm_path.exists():
            st.image(str(cm_path), caption="Test Set Confusion Matrix")
        else:
            st.info("Confusion matrix not generated yet.")

    with col2:
        st.write("#### Training Loss & Accuracy Curves")
        curve_path = OUT_DIR / "training_curves.png"
        if curve_path.exists():
            st.image(str(curve_path), caption="Training & Validation Loss / Accuracy")
        else:
            st.info("Training curves not generated yet.")

    metrics_path = OUT_DIR / "cnn_metrics.csv"
    if metrics_path.exists():
        st.write("#### Overall Metrics (Test Set)")
        m_df = pd.read_csv(metrics_path)
        st.table(m_df)

    # High Defect Test IDs Card
    high_defect_csv = OUT_DIR / "high_defect_test_ids.csv"
    if high_defect_csv.exists():
        try:
            hdf = pd.read_csv(high_defect_csv)
            tids = hdf["test_id"].dropna().tolist()
            st.warning(f"**Identified High Defect Test IDs ({len(tids)} samples with defect area > 5%):**\n\n" + ", ".join(f"`{t}`" for t in tids))
        except Exception:
            pass

    st.markdown("---")
    st.write("#### Category-Level Accuracy & Evaluation Graphs")
    cat_graph = OUT_DIR / "category_accuracy_graph.png"
    comp_graph = OUT_DIR / "category_evaluation_comparison.png"
    g_col1, g_col2 = st.columns(2)
    with g_col1:
        if cat_graph.exists():
            st.image(str(cat_graph), caption="Test Accuracy by Category & Data Type", use_column_width=True)
    with g_col2:
        if comp_graph.exists():
            st.image(str(comp_graph), caption="Actual vs. Predicted Defect Breakdown", use_column_width=True)
