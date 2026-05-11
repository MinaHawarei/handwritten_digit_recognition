# EMNIST Digit Recognition — ML Project

A comprehensive machine learning project for handwritten digit classification using the **EMNIST Digits** dataset. The project benchmarks classical (SVM) and deep learning (CNN) approaches, with full evaluation pipelines, caching/checkpointing, and model comparison visualizations.

---

## 📁 Project Structure

```
ML_Project_IGSR/
│
├── final.ipynb                  # Main notebook (full pipeline)
│
├── raw_data/                    # Raw EMNIST CSV files
│   ├── emnist-digits-train.csv
│   └── emnist-digits-test.csv
│
├── preprocessed/                # Preprocessed data checkpoints
│
├── svm_models/                  # Saved SVM models & PCA transformer
│   ├── svm_baseline.pkl
│   ├── svm_pca.pkl
│   └── pca.pkl
│
├── svm_cache/                   # SVM prediction/score caches
│   ├── y_pred_baseline.npy
│   └── y_scores_baseline.npy
│
├── cnn_inputs/                  # Preprocessed CNN input arrays
│
├── cnn_baseline/                # Baseline CNN model checkpoint
│   └── cnn_baseline_final.keras
│
├── cnn_complex/                 # Complex CNN model checkpoints
│   ├── cnn_complex_best.keras
│   └── cnn_history.json
│
├── metrics/                     # Saved evaluation metrics (JSON)
│   ├── svm_metrics.json
│   ├── cnn_baseline_metrics.json
│   └── cnn_metrics.json
│
├── final_model/                 # Final selected model
└── configs/                     # Configuration files
```

---

## 🧪 Dataset

- **Source:** [EMNIST Digits](https://www.nist.gov/itl/products-and-services/emnist-dataset)
- **Format:** CSV (pixel values + label per row)
- **Classes:** 10 digits (0–9)
- **Split:** 80% Train / 20% Test
- **Image size:** 28×28 grayscale (rotated + flipped during preprocessing)

---

## 🔄 Pipeline Overview

```
Load CSV → Preprocess → EDA → SVM Pipeline → CNN Pipeline → Comparison
```

### 1. Preprocessing
- Separate features and labels
- Combined train/test split (80/20)
- Reshape to `(28, 28)` → rotate + flip to correct EMNIST orientation
- Normalize pixel values to `[0, 1]`
- Data cleaning & validation (missing values, shape, pixel range, class distribution)

### 2. Exploratory Data Analysis (EDA)
- Pixel value histograms
- Correlation matrix (mean intensity per image)
- Class distribution bar chart
- Average image per digit
- Sample images per digit

---

## 🤖 Models

### SVM Baseline (No PCA)
| Parameter | Value |
|---|---|
| Kernel | RBF |
| Input | Flattened + StandardScaler |
| `probability` | `False` (uses `decision_function` for AUC) |

### SVM + PCA
| Parameter | Value |
|---|---|
| Kernel | RBF, C=1.0, gamma=scale |
| PCA components | 100 |
| Input | Flattened + StandardScaler + PCA |

### CNN Baseline
| Layer | Detail |
|---|---|
| Conv2D | 32 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D | 64 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Dense | 128, ReLU |
| Dropout | 0.5 |
| Output | 10, Softmax |
| Optimizer | Adam |
| Loss | Categorical Crossentropy |
| Epochs | 10, Batch size 128 |

### CNN Complex
| Layer | Detail |
|---|---|
| Conv2D Block 1 | 32 filters + BatchNorm × 2, MaxPool, Dropout 0.25 |
| Conv2D Block 2 | 64 filters + BatchNorm × 2, MaxPool, Dropout 0.25 |
| Dense | 256, ReLU + BatchNorm + Dropout 0.5 |
| Output | 10, Softmax |
| Callbacks | EarlyStopping, ReduceLROnPlateau, ModelCheckpoint |

---

## 📊 Evaluation Metrics

All models are evaluated on:
- **Accuracy**
- **Precision (macro)**
- **Recall (macro)**
- **F1-score (macro)**
- **ROC-AUC (OvR)**
- **Training time (seconds)**
- **Inference speed (s/sample)**
- **Per-class accuracy**
- **Confusion matrix**

---

## 📈 Visualizations

- Confusion matrices (SVM Baseline, SVM+PCA, CNN Baseline, CNN Complex)
- Per-class Precision & Recall bar charts
- Training Accuracy & Loss curves (CNN)
- t-SNE projection of SVM predictions
- Radar plot: CNN vs SVM comparison
- Full model comparison tables
- Misclassified samples gallery

---

## ⚡ Checkpointing & Caching

The notebook uses an incremental save strategy — models and metrics are saved to disk after each training run. On re-run, cached results are loaded automatically to skip expensive recomputation (SVM training can take ~21 minutes).

---

## 🛠️ Requirements

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow joblib
```

| Library | Purpose |
|---|---|
| `scikit-learn` | SVM, PCA, metrics |
| `tensorflow / keras` | CNN models |
| `numpy / pandas` | Data handling |
| `matplotlib / seaborn` | Visualizations |
| `joblib` | Model serialization |

---

## 🚀 How to Run

1. Clone the repo and place the EMNIST CSV files inside `raw_data/`
2. Open `final.ipynb` in Jupyter or VS Code
3. Run all cells in order — cached models will be loaded automatically if they exist
4. To retrain from scratch, delete the relevant `.pkl` or `.keras` files from their directories

---

## ⚠️ Known Issues & Fixes Applied

| Issue | Fix |
|---|---|
| `predict_proba` fails on SVM without `probability=True` | Replaced with `decision_function` in all 3 evaluation locations |
| `METRICS_PATH` NameError in reload cell | Replaced with correct `SVM_METRICS_PATH` variable |
| Orphaned `os.path.join(...)` lines causing `IndentationError` in CNN cells | Removed dangling lines (variables already defined globally) |
| `format_time` NameError in comparison cell | Added helper function definition at top of relevant cell |

---

## 👤 Author

**Mina** — IGSR Master's Program, Machine Learning Project
