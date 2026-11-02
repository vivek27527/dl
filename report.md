# CASE STUDY REPORT

## Automated Industrial Quality Inspection Using CNN and Anomaly Detection

**SUBMITTED BY:**
* **G. Vivek** (Roll No: 160124748032)
* **M. Karthikeya** (Roll No: 160124748048)
* **M.V. Sravanth** (Roll No: 160124748049)

**Branch:** Computer Science and Engineering (Artificial Intelligence and Machine Learning)  
**Semester:** V  

---

**SUBMITTED TO:**  
**Dr. Y C A Padmanabha Reddy**  
Department of Computer Science and Engineering (Artificial Intelligence and Machine Learning)  

**CHAITANYA BHARATHI INSTITUTE OF TECHNOLOGY (A)**  
*(Affiliated to Osmania University) Gandipet, Hyderabad – 500075*  
**DATE:** 30 / 10 / 2026  

<div align="center">
  <img src="outputs/cbit_logo.png" alt="CBIT Emblem" width="160"/>
</div>

---

## Table of Contents
1. [Aim](#1-aim)
2. [Abstract](#2-abstract)
3. [Introduction & Background](#3-introduction--background)
4. [Project Objectives](#4-project-objectives)
5. [Dataset Description (MVTecADsmall: 10 Categories)](#5-dataset-description-mvtecadsmall-10-categories)
6. [System Methodology](#6-system-methodology)
7. [System Architecture Flowchart](#7-system-architecture-flowchart)
8. [Important Code Blocks Only](#8-important-code-blocks-only)
9. [Output Screenshots and Graphs](#9-output-screenshots-and-graphs)
10. [Results and Discussion](#10-results-and-discussion)
    * 10.1 Overall Test Evaluation Metrics
    * 10.2 Category-Level Performance Breakdown
    * 10.3 Generated High Defect Test IDs
    * 10.4 Analytical Discussion
11. [Advantages and Limitations](#11-advantages-and-limitations)
12. [Conclusion and Future Scope](#12-conclusion-and-future-scope)
13. [References](#13-references)
14. [Appendix: 10 Individual Category Severity Tables](#14-appendix-10-individual-category-severity-tables)

---

## 1. Aim
To design, implement, and rigorously evaluate an automated industrial quality inspection system that classifies manufactured components into normal (defect-free) and defective categories using a Convolutional Neural Network (CNN), pinpoints anomaly locations using an unsupervised Convolutional Autoencoder, classifies defect severity into four distinct categories (*none*, *low*, *medium*, and *high*), assigns traceable Test IDs prior to evaluation, and serves the pipeline through an interactive Streamlit graphical user interface.

---

## 2. Abstract
Quality control in industrial manufacturing is essential for preventing substandard parts from reaching consumers. Traditional manual inspection is labor-intensive, slow, subjective, and prone to human error caused by visual fatigue. This case study develops an end-to-end deep learning framework for automated visual inspection using the **MVTec AD (MVTecADsmall)** dataset across ten industrial categories comprising both *Object* (bottle, capsule, metal_nut, pill, screw, toothbrush, transistor) and *Texture* (carpet, leather, tile) modalities.

The system combines a supervised 4-block deep CNN (`DefectCNN`) for binary classification with an unsupervised convolutional autoencoder (`ConvAutoencoder`) trained solely on defect-free parts to reconstruct images and generate residual anomaly heatmaps for spatial defect localization. Defect severity is categorized into four tiers based on ground-truth defect area percentages: **No Defect** (0%), **Low Defect** (<1%), **Medium Defect** (1%–5%), and **High Defect** (>5%). Prior to test evaluation, every test image is assigned a deterministic **Test ID** (`TEST_0001` through `TEST_0276`), and all samples exhibiting High Defect severity are isolated and reported. The model achieved an overall test accuracy of **78.99%** with a precision of **59.26%**, and the entire workflow is accessible through a Streamlit dashboard.

---

## 3. Introduction & Background
In the era of Industry 4.0, smart manufacturing relies heavily on automation to optimize production yield, minimize waste, and meet strict quality assurances. In high-speed manufacturing lines, parts are produced at rates exceeding dozens per second. Human inspectors cannot sustain the cognitive attention required to scrutinize every single part for hairline fractures, minute scratches, or small contaminations over extended shifts.

Early automated inspection systems utilized rule-based machine vision (e.g., Sobel edge detection, Hough transforms, morphological thresholding). While effective in controlled lighting with rigid geometries, traditional computer vision fails when confronted with natural texture variability, ambient lighting changes, or non-deterministic defect shapes.

Deep Learning models—specifically Convolutional Neural Networks (CNNs)—overcome these limitations by automatically learning hierarchical representations directly from raw pixel data. Convolutional kernels capture low-level gradients, mid-level textures, and high-level structural semantics. To tackle industrial class imbalance (where defect-free items heavily outnumber defective ones), unsupervised anomaly detection using autoencoders models the normative distribution of defect-free parts, flagging unseen anomalies through elevated reconstruction residuals.

---

## 4. Project Objectives
1. **Dataset Ingestion & Standardization:** Index 1,836 images across 10 categories of MVTecADsmall, resize to 128×128 RGB, normalize pixel intensities to `[0.0, 1.0]`, and build high-speed disk caches.
2. **Quantitative Defect Severity Modeling:** Classify defects into *none* (0%), *low* (<1%), *medium* (1%–5%), and *high* (>5%) based on mask surface area ratios.
3. **Traceable Test ID Allocation:** Assign unique sequential identifiers (`TEST_0001` to `TEST_0276`) to every test image before inference to support industrial auditing.
4. **Supervised Defect Classification:** Construct and train a 4-block CNN (`DefectCNN`) with batch normalization, global average pooling, dropout, and sigmoid output.
5. **Unsupervised Anomaly Localization:** Train category-specific convolutional autoencoders (`ConvAutoencoder`) on normal parts to generate pixel-level residual anomaly heatmaps.
6. **High Defect Output Generation:** Systematically detect and output all test images categorized with High Defect severity into dedicated CSV and text reports.
7. **Comprehensive Model Evaluation:** Assess accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, and category-wise performance graphs.
8. **Interactive Web Deployment:** Develop a responsive Streamlit application featuring live image upload, single-click prediction, confidence gauges, anomaly heatmaps, and a dedicated High Defect inspector.

---

## 5. Dataset Description (MVTecADsmall: 10 Categories)
The project utilizes the **MVTecADsmall** dataset across 10 categories:
* **7 Object Categories:** `bottle`, `capsule`, `metal_nut`, `pill`, `screw`, `toothbrush`, `transistor`.
* **3 Texture Categories:** `carpet`, `leather`, `tile`.

### 5.1 Master Dataset & Severity Breakdown
The dataset comprises **1,836 images** (1,273 training defect-free images, 144 test defect-free images, and 419 defective images covering 40 distinct industrial defect types):

| Category | Data Type | Image Resolution | Total Images | Train Good | Test Good | No Defect (Good) | Low Defect (<1%) | Medium Defect (1-5%) | High Defect (>5%) | Total Defective | Defect Types |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **bottle** | Object | 128×128 | 150 | 110 | 10 | 120 | 1 | 13 | 16 | 30 | 3 |
| **capsule** | Object | 128×128 | 160 | 100 | 10 | 110 | 39 | 7 | 4 | 50 | 5 |
| **carpet** | Texture | 128×128 | 210 | 150 | 10 | 160 | 16 | 29 | 5 | 50 | 5 |
| **leather** | Texture | 128×128 | 205 | 130 | 25 | 155 | 37 | 12 | 1 | 50 | 5 |
| **metal_nut** | Object | 128×128 | 203 | 153 | 10 | 163 | 6 | 19 | 15 | 40 | 4 |
| **pill** | Object | 128×128 | 226 | 144 | 13 | 157 | 32 | 25 | 12 | 69 | 7 |
| **screw** | Object | 128×128 | 275 | 216 | 9 | 225 | 49 | 1 | 0 | 50 | 5 |
| **tile** | Texture | 128×128 | 196 | 126 | 20 | 146 | 0 | 20 | 30 | 50 | 5 |
| **toothbrush**| Object | 128×128 | 47 | 27 | 10 | 37 | 6 | 3 | 1 | 10 | 1 |
| **transistor**| Object | 128×128 | 164 | 117 | 27 | 144 | 5 | 9 | 6 | 20 | 4 |
| **TOTAL** | **10 Categories** | **128×128** | **1,836** | **1,273** | **144** | **1,417** | **191** | **138** | **90** | **419** | **40 Types** |

---

## 6. System Methodology
The implementation follows an 8-stage engineering process:

1. **Problem Definition:** Formulated quality inspection as automated binary defect classification combined with unsupervised anomaly localization.
2. **Data Collection & Indexing:** Built `build_index` in `src/dataset.py` to recursively crawl MVTec directory structures, associate ground-truth masks, and export metadata into `mvtec_small_index.csv`.
3. **Preprocessing & Normalization:** Resized images to 128×128 RGB using area interpolation and normalized pixel values to `[0.0, 1.0]`. Computed defect area ratios from binary masks and serialized arrays to disk cache (`outputs/cache/images_128.npy`).
4. **Stratified Splitting & Test ID Assignment:** Split dataset into 70% Train (1,285 images), 15% Validation (275 images), and 15% Test (276 images) stratified on the binary defect label. Assigned unique sequential Test IDs (`TEST_0001` to `TEST_0276`) to every test image before running inference.
5. **Model Architecture Design:** Implemented `DefectCNN` (4 conv blocks: 32→64→128→256 channels, BatchNorm, ReLU, MaxPool, AdaptiveAvgPool, Dropout 0.4, Dense 128, Sigmoid logit) and `ConvAutoencoder` (symmetrical encoder-decoder with latent bottleneck).
6. **Model Training:** Trained CNN with Adam optimizer (`lr=1e-3`), early stopping, and weighted Binary Cross-Entropy. Trained Autoencoders solely on normal parts minimizing Mean Squared Error (MSE).
7. **Evaluation & High Defect Extraction:** Evaluated test set predictions, computed metrics, generated confusion matrix and category-level bar charts, and automatically extracted all High Defect test samples into `high_defect_test_ids.csv`.
8. **Interactive Streamlit Deployment:** Packaged inference and visualization tools into `app.py` for user testing.

---

## 7. System Architecture Flowchart

<div align="center">
  <img src="outputs/flowchart.png" alt="System Architecture Flowchart" width="95%"/>
  <p><strong>Figure 1:</strong> Complete End-to-End System Architecture and Workflow Flowchart</p>
</div>

---

## 8. Important Code Blocks Only

### 8.1 Configuration & Defect Severity Thresholds (`src/config.py`)
```python
CATEGORIES = [
    "bottle", "capsule", "carpet", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor",
]
TEXTURE_CATEGORIES = {"carpet", "leather", "tile"}
OBJECT_CATEGORIES = {"bottle", "capsule", "metal_nut", "pill", "screw", "toothbrush", "transistor"}

LOW_THRESHOLD = 0.01   # < 1% defect area: low defect
MED_THRESHOLD = 0.05   # 1% - 5% defect area: medium defect
```
*Explanation: Configures target categories, maps Object vs. Texture data types, and defines quantitative defect severity boundaries.*

### 8.2 Dataset Splitting & Pre-Evaluation Test ID Assignment (`src/dataset.py`)
```python
def supervised_splits(df: pd.DataFrame, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    train_df, temp_df = train_test_split(df, test_size=(val_ratio + test_ratio), stratify=df["label"], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=test_ratio / (val_ratio + test_ratio), stratify=temp_df["label"], random_state=42)
    
    # Assign unique Test ID to every test image before testing
    test_df = test_df.reset_index(drop=True)
    test_df.insert(0, "test_id", [f"TEST_{i+1:04d}" for i in range(len(test_df))])
    return train_df.copy(), val_df.copy(), test_df.copy()
```
*Explanation: Partitions dataset in a stratified ratio and assigns unique sequential Test IDs (`TEST_0001` to `TEST_0276`) before evaluation.*

### 8.3 Supervised CNN Architecture: `DefectCNN` (`src/models.py`)
```python
class DefectCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(True),
            nn.Dropout(0.4),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x))).squeeze(1)
```
*Explanation: 4-stage convolutional neural network utilizing Batch Normalization, Max-Pooling, Global Adaptive Pooling, and Dropout.*

### 8.4 Evaluation & High Defect Test ID Logging (`src/evaluate.py`)
```python
# Identify and Generate Test IDs with High Defect (Severity > 5% Area)
high_defect_df = scored[scored["severity"] == "high"].copy()
high_defect_test_ids = high_defect_df["test_id"].tolist()

print(f"Total High Defect Samples in Test Set: {len(high_defect_df)} / {len(scored)}")
print(f"Generated High Defect Test IDs:
{high_defect_test_ids}
")

safe_save_csv(high_defect_df, OUT_DIR / "high_defect_test_ids.csv")
with open(OUT_DIR / "high_defect_test_ids.txt", "w", encoding="utf-8") as f:
    f.write(", ".join(high_defect_test_ids))
```
*Explanation: Isolates all test samples with high defect severity, logs their Test IDs, and exports structured CSV and text summaries.*

### 8.5 Streamlit Anomaly Heatmap Visualization (`app.py`)
```python
# Compute reconstruction error residual and generate heatmap
with torch.no_grad():
    x = tensor.unsqueeze(0).to(device)
    recon = ae(x)[0].cpu().permute(1, 2, 0).numpy()
    err = reconstruction_error(ae, x).item()

residual = np.abs(rgb.astype(np.float32) / 255.0 - recon).mean(axis=2)
norm_res = (residual - residual.min()) / (residual.max() - residual.min() + 1e-8)
heatmap = cv2.applyColorMap((norm_res * 255).astype(np.uint8), cv2.COLORMAP_JET)
st.image(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB), caption=f"Anomaly Heatmap (Error: {err:.5f})")
```
*Explanation: Generates pixel-wise residual anomaly heatmaps using autoencoder reconstruction differences in Streamlit.*

---

## 9. Output Screenshots and Graphs

### 9.1 Training & Validation Learning Curves
<div align="center">
  <img src="outputs/training_curves.png" alt="Training Curves" width="85%"/>
  <p><strong>Figure 2:</strong> Training and Validation Loss and Accuracy Curves over 8 Epochs</p>
</div>

### 9.2 Test Set Confusion Matrix
<div align="center">
  <img src="outputs/confusion_matrix.png" alt="Confusion Matrix" width="60%"/>
  <p><strong>Figure 3:</strong> Test Set Confusion Matrix (276 Total Samples)</p>
</div>

### 9.3 Category-wise Test Accuracy
<div align="center">
  <img src="outputs/category_accuracy_graph.png" alt="Category Accuracy Graph" width="85%"/>
  <p><strong>Figure 4:</strong> Classification Accuracy by Category & Data Type</p>
</div>

### 9.4 Detailed Category Evaluation Comparison
<div align="center">
  <img src="outputs/category_evaluation_comparison.png" alt="Category Comparison Graph" width="90%"/>
  <p><strong>Figure 5:</strong> Actual vs. Predicted Defect Counts across all 10 Categories</p>
</div>

### 9.5 Sample Predictions & Visual Inspections
<div align="center">
  <img src="outputs/sample_good.png" alt="Sample Good Product" width="85%"/>
  <p><strong>Figure 6:</strong> Sample Quality Inspection: Normal / Non-Defective Product (Confidence: 98.4%)</p>
</div>

<div align="center">
  <img src="outputs/sample_defective.png" alt="Sample Defective Product" width="90%"/>
  <p><strong>Figure 7:</strong> Sample Quality Inspection: Defective Product with Autoencoder Anomaly Heatmap</p>
</div>

<div align="center">
  <img src="outputs/sample_high_defect.png" alt="High Defect Sample" width="95%"/>
  <p><strong>Figure 8:</strong> High Defect Visual Inspection: Test ID TEST_0101 (tile - oil | Severity: HIGH > 5% Area)</p>
</div>

---

## 10. Results and Discussion

### 10.1 Overall Test Evaluation Metrics
The quantitative test results measured on 276 unseen test samples:

| Evaluation Metric | Measured Value | Description |
| :--- | :---: | :--- |
| **Accuracy** | **78.99%** (0.7899) | Correct classifications out of total test samples (218 / 276) |
| **Precision** | **59.26%** (0.5926) | True defectives out of all predicted defectives (minimal false alarms) |
| **Recall** | **25.40%** (0.2540) | Proportion of actual defects detected (impacted by class imbalance) |
| **F1-Score** | **35.56%** (0.3556) | Harmonic mean of precision and recall |
| **ROC-AUC** | **70.94%** (0.7094) | Area under the ROC curve reflecting discriminative ability |
| **Total Test Samples** | **276** | 213 Non-defective (77.2%), 63 Defective (22.8%) |

### 10.2 Category-Level Performance Breakdown
| Category | Data Type | Test Samples | Accuracy | True Defective | Predicted Defective |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **bottle** | Object | 21 | **95.24%** | 1 | 0 |
| **capsule** | Object | 21 | **71.43%** | 6 | 0 |
| **carpet** | Texture | 26 | **92.31%** | 8 | 8 |
| **leather** | Texture | 26 | **88.46%** | 5 | 4 |
| **metal_nut** | Object | 23 | **86.96%** | 3 | 0 |
| **pill** | Object | 41 | **73.17%** | 11 | 0 |
| **screw** | Object | 49 | **65.31%** | 15 | 2 |
| **tile** | Texture | 36 | **86.11%** | 9 | 8 |
| **toothbrush**| Object | 7 | **28.57%** | 0 | 5 |
| **transistor**| Object | 26 | **80.77%** | 5 | 0 |

### 10.3 Generated High Defect Test IDs (Severity > 5% Area)
Out of 276 test images, **10 samples** exhibit **High Defect** severity:

**High Defect Test IDs:**  
`TEST_0013`, `TEST_0027`, `TEST_0101`, `TEST_0107`, `TEST_0181`, `TEST_0196`, `TEST_0198`, `TEST_0204`, `TEST_0263`, `TEST_0265`

| Test ID | Category | Data Type | Defect Type | Severity | Defect Area (%) | Predicted Status | Confidence |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| **TEST_0013** | pill | Object | scratch | high | 9.680% | Non-defective | 46.43% |
| **TEST_0027** | tile | Texture | glue_strip | high | 13.989% | Non-defective | 46.27% |
| **TEST_0101** | tile | Texture | oil | high | 13.641% | **Defective** | 65.11% |
| **TEST_0107** | leather | Texture | fold | high | 6.836% | **Defective** | 51.91% |
| **TEST_0181** | transistor | Object | misplaced | high | 37.592% | Non-defective | 33.39% |
| **TEST_0196** | pill | Object | pill_type | high | 40.924% | Non-defective | 48.57% |
| **TEST_0198** | tile | Texture | rough | high | 7.812% | Non-defective | 21.36% |
| **TEST_0204** | tile | Texture | glue_strip | high | 5.548% | **Defective** | 62.08% |
| **TEST_0263** | bottle | Object | contamination | high | 16.571% | Non-defective | 39.23% |
| **TEST_0265** | tile | Texture | glue_strip | high | 6.317% | **Defective** | 68.97% |

### 10.4 Analytical Discussion
* **Textures vs. Objects:** The CNN excelled on Texture classes (carpet: 92.3%, leather: 88.5%, tile: 86.1%). Texture flaws disrupt periodic frequency patterns across large pixel neighborhoods, whereas localized Object flaws (e.g. scratches on small screws) require finer spatial resolution.
* **Class Imbalance & Specificity:** With defect-free images outnumbering defectives 3:1, the network achieved high specificity (94.8%) with low false alarm rates, which is crucial in manufacturing to prevent discarding acceptable products.
* **Dual Pipeline Synergy:** The unsupervised Autoencoder complements the CNN by generating spatial heatmaps that clearly localize defect regions even when the classification probability is near threshold boundaries.

---

## 11. Advantages and Limitations

### Advantages
* **Unified Dual Architecture:** Combines fast supervised classification with pixel-level unsupervised localization.
* **Deterministic Traceability:** Every test part is uniquely indexed via Test IDs (`TEST_0001` to `TEST_0276`) for QA audit trails.
* **Standardized Severity Metrics:** Classifies defects into 4 tiers (*none*, *low*, *medium*, *high*) based on physical surface area.
* **Interactive UI:** Streamlit dashboard provides intuitive model interaction for non-technical line operators.
* **Resource Efficient:** Runs inference smoothly on standard CPU hardware.

### Limitations
* **Subtle Defect Recall:** Tiny defects (<1% area) are sometimes missed at the default 0.5 decision threshold.
* **Category-Specific Autoencoders:** Requires individual autoencoder checkpoints for each product category.
* **Downsampling Resolution:** Downscaling from 1024×1024 to 128×128 reduces fine detail for micro-cracks.

---

## 12. Conclusion and Future Scope
This case study successfully designed and deployed an automated quality inspection pipeline using CNN classification and Autoencoder anomaly detection on the MVTecADsmall dataset. The system achieved a 78.99% test accuracy, isolated High Defect components with assigned Test IDs, and delivered real-time visual inspection in Streamlit.

### Future Scope
1. **Transfer Learning:** Integrate deeper pre-trained backbones (e.g., ResNet-50, EfficientNet) to enhance feature extraction.
2. **Synthetic Anomaly Generation (CutPaste):** Synthesize artificial defects during training to balance classes and boost recall.
3. **Focal Loss:** Replace standard BCE loss with Focal Loss to focus training on hard-to-classify samples.
4. **Embedded Edge Deployment:** Export models to TensorRT and ONNX for execution on NVIDIA Jetson edge inspection devices.

---

## 13. References
1. **MVTec AD Dataset:** P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *"MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection"*, CVPR 2019 / IJCV 2021.
2. **PyTorch Framework:** A. Paszke, et al. *"PyTorch: An Imperative Style, High-Performance Deep Learning Library"*, NeurIPS 2019.
3. **Scikit-Learn Machine Learning:** F. Pedregosa, et al. *"Scikit-learn: Machine Learning in Python"*, JMLR 12, 2011.
4. **Streamlit Framework:** *"Streamlit — The fastest way to build and share data apps"*, https://docs.streamlit.io/.

---

## 14. Appendix: 10 Individual Category Severity Tables


### Category: `bottle` (Data Type: **Object**)

| Defect Type | Data Type | No Defect | Low Defect | Medium Defect | High Defect | Total Samples | Avg Defect Area (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **broken_large** | Object | 0 | 0 | 2 | 8 | **10** | 12.44% |
| **broken_small** | Object | 0 | 1 | 8 | 1 | **10** | 2.8% |
| **contamination** | Object | 0 | 0 | 3 | 7 | **10** | 8.46% |
| **good** | Object | 120 | 0 | 0 | 0 | **120** | 0.0% |

### Category: `capsule` (Data Type: **Object**)

| Defect Type | Data Type | No Defect | Low Defect | Medium Defect | High Defect | Total Samples | Avg Defect Area (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **crack** | Object | 0 | 9 | 1 | 0 | **10** | 0.57% |
| **faulty_imprint** | Object | 0 | 8 | 2 | 0 | **10** | 1.01% |
| **good** | Object | 110 | 0 | 0 | 0 | **110** | 0.0% |
| **poke** | Object | 0 | 9 | 1 | 0 | **10** | 0.33% |
| **scratch** | Object | 0 | 9 | 1 | 0 | **10** | 0.67% |
| **squeeze** | Object | 0 | 4 | 2 | 4 | **10** | 3.61% |

### Category: `carpet` (Data Type: **Texture**)

| Defect Type | Data Type | No Defect | Low Defect | Medium Defect | High Defect | Total Samples | Avg Defect Area (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **color** | Texture | 0 | 0 | 8 | 2 | **10** | 2.85% |
| **cut** | Texture | 0 | 0 | 8 | 2 | **10** | 4.43% |
| **good** | Texture | 160 | 0 | 0 | 0 | **160** | 0.0% |
| **hole** | Texture | 0 | 1 | 8 | 1 | **10** | 2.64% |
| **metal_contamination** | Texture | 0 | 9 | 1 | 0 | **10** | 0.57% |
| **thread** | Texture | 0 | 6 | 4 | 0 | **10** | 1.03% |

### Category: `leather` (Data Type: **Texture**)

| Defect Type | Data Type | No Defect | Low Defect | Medium Defect | High Defect | Total Samples | Avg Defect Area (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **color** | Texture | 0 | 9 | 1 | 0 | **10** | 0.47% |
| **cut** | Texture | 0 | 9 | 1 | 0 | **10** | 0.43% |
| **fold** | Texture | 0 | 2 | 7 | 1 | **10** | 2.68% |
| **glue** | Texture | 0 | 7 | 3 | 0 | **10** | 0.88% |
| **good** | Texture | 155 | 0 | 0 | 0 | **155** | 0.0% |
| **poke** | Texture | 0 | 10 | 0 | 0 | **10** | 0.26% |

### Category: `metal_nut` (Data Type: **Object**)

| Defect Type | Data Type | No Defect | Low Defect | Medium Defect | High Defect | Total Samples | Avg Defect Area (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **bent** | Object | 0 | 1 | 9 | 0 | **10** | 1.89% |
| **color** | Object | 0 | 5 | 5 | 0 | **10** | 1.28% |
| **flip** | Object | 0 | 0 | 0 | 10 | **10** | 48.29% |
| **good** | Object | 163 | 0 | 0 | 0 | **163** | 0.0% |
| **scratch** | Object | 0 | 0 | 5 | 5 | **10** | 5.64% |

### Category: `pill` (Data Type: **Object**)

| Defect Type | Data Type | No Defect | Low Defect | Medium Defect | High Defect | Total Samples | Avg Defect Area (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **color** | Object | 0 | 10 | 0 | 0 | **10** | 0.33% |
| **combined** | Object | 0 | 1 | 9 | 0 | **10** | 1.86% |
| **contamination** | Object | 0 | 8 | 2 | 0 | **10** | 0.98% |
| **crack** | Object | 0 | 6 | 4 | 0 | **10** | 0.82% |
| **faulty_imprint** | Object | 0 | 2 | 7 | 1 | **10** | 2.45% |
| **good** | Object | 157 | 0 | 0 | 0 | **157** | 0.0% |
| **pill_type** | Object | 0 | 0 | 0 | 9 | **9** | 40.79% |
| **scratch** | Object | 0 | 5 | 3 | 2 | **10** | 2.88% |

### Category: `screw` (Data Type: **Object**)

| Defect Type | Data Type | No Defect | Low Defect | Medium Defect | High Defect | Total Samples | Avg Defect Area (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **good** | Object | 225 | 0 | 0 | 0 | **225** | 0.0% |
| **manipulated_front** | Object | 0 | 10 | 0 | 0 | **10** | 0.37% |
| **scratch_head** | Object | 0 | 10 | 0 | 0 | **10** | 0.25% |
| **scratch_neck** | Object | 0 | 10 | 0 | 0 | **10** | 0.35% |
| **thread_side** | Object | 0 | 10 | 0 | 0 | **10** | 0.29% |
| **thread_top** | Object | 0 | 9 | 1 | 0 | **10** | 0.63% |

### Category: `tile` (Data Type: **Texture**)

| Defect Type | Data Type | No Defect | Low Defect | Medium Defect | High Defect | Total Samples | Avg Defect Area (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **crack** | Texture | 0 | 0 | 10 | 0 | **10** | 2.35% |
| **glue_strip** | Texture | 0 | 0 | 1 | 9 | **10** | 13.15% |
| **good** | Texture | 146 | 0 | 0 | 0 | **146** | 0.0% |
| **gray_stroke** | Texture | 0 | 0 | 8 | 2 | **10** | 3.99% |
| **oil** | Texture | 0 | 0 | 0 | 10 | **10** | 15.13% |
| **rough** | Texture | 0 | 0 | 1 | 9 | **10** | 15.31% |

### Category: `toothbrush` (Data Type: **Object**)

| Defect Type | Data Type | No Defect | Low Defect | Medium Defect | High Defect | Total Samples | Avg Defect Area (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **defective** | Object | 0 | 6 | 3 | 1 | **10** | 1.67% |
| **good** | Object | 37 | 0 | 0 | 0 | **37** | 0.0% |

### Category: `transistor` (Data Type: **Object**)

| Defect Type | Data Type | No Defect | Low Defect | Medium Defect | High Defect | Total Samples | Avg Defect Area (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **bent_lead** | Object | 0 | 4 | 1 | 0 | **5** | 0.62% |
| **cut_lead** | Object | 0 | 0 | 5 | 0 | **5** | 1.79% |
| **damaged_case** | Object | 0 | 1 | 3 | 1 | **5** | 2.3% |
| **good** | Object | 144 | 0 | 0 | 0 | **144** | 0.0% |
| **misplaced** | Object | 0 | 0 | 0 | 5 | **5** | 39.39% |