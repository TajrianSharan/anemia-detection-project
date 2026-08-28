# Non-Invasive Anemia Estimation from Eye Conjunctiva Images

An end-to-end computer vision and machine learning framework for non-invasive anemia screening using digital eye images from the **Eyes-Defy-Anemia** dataset.

---

## 1. Project Overview

Anemia is a major global health condition characterized by insufficient red blood cells or lower-than-normal hemoglobin ($\text{Hb}$) concentration in blood. Clinical diagnosis typically involves inspecting the conjunctival pallor (palpebral and forniceal conjunctiva), which reflects vascular hemoglobin concentration without melanin interference.

This project implements:
- **Digital Image Processing (DIP)**: Bilateral denoising, CLAHE illumination normalization, and multi-space color analysis (RGB, HSV, CIELAB, YCrCb).
- **Automated Segmentation**: Color Thresholding, Otsu Thresholding on the chromaticity $a^*$ channel, and K-Means clustering benchmarked against ground truth manual masks via **IoU** and **Dice Similarity Coefficient**.
- **Biomarker Feature Extraction**: Erythema index, $a^*$ redness channel statistics, and Gray-Level Co-occurrence Matrix (GLCM) texture descriptors.
- **Machine Learning**: 5-Fold Stratified Cross-Validation for Binary Classification (Anemic vs Normal) and Continuous Hemoglobin Regression (estimating $\text{Hb}$ in g/dL).

---

## 2. Directory Structure

```text
anemia_detection_project/
│
├── data/
│   ├── raw/
│   │   ├── Italy/              # 123 patient folders + Italy.xlsx
│   │   └── India/              # 95 patient folders + India.xlsx
│   └── processed/              # Extracted features and metadata CSVs
│
├── src/
│   ├── config.py               # Global parameters and diagnostic thresholds
│   ├── data_loader.py          # Metadata parser and image loader
│   ├── preprocessing.py        # Bilateral filter, CLAHE, and color transforms
│   ├── segmentation.py         # Segmentation methods & morphological cleanup
│   ├── evaluation_metrics.py   # IoU, Dice, Precision, and Recall formulas
│   ├── feature_extractor.py    # Color statistics and GLCM texture features
│   └── ml_models.py            # Classification & Regression models with 5-Fold CV
│
├── 01_explore_dataset.py       # Step 1: Dataset summary and cohort distribution
├── 02_test_preprocessing.py    # Step 2: Denoising and color space visualizer
├── 03_run_segmentation.py      # Step 3: Segmentation benchmark vs ground truth
├── 04_extract_features.py      # Step 4: Extract all color & texture features
├── 05_analyze_features.py      # Step 5: Correlation analysis with blood Hb
├── 06_train_ml_models.py       # Step 6: Train ML models & output evaluation tables
├── 07_predict_pipeline.py      # Step 7: End-to-end inference & diagnostic report
├── anemia_detection_pipeline.ipynb # All-in-one Jupyter Notebook
│
├── results/
│   ├── plots/                  # Visual evaluation plots and figures
│   └── metrics/                # CSV benchmark tables
│
├── requirements.txt            # Python dependencies
└── README.md
```

---

## 3. Installation & Setup

1. Install the required Python packages:
```bash
pip install -r requirements.txt
```

2. Place the unzipped dataset folders into:
   - `data/raw/Italy/`
   - `data/raw/India/`

---

## 4. Execution Workflow

You can run the entire pipeline step by step or execute the Jupyter notebook:

```bash
# 1. Dataset exploration and metadata verification
python 01_explore_dataset.py

# 2. Inspect preprocessing and color space transformations
python 02_test_preprocessing.py

# 3. Benchmark conjunctiva segmentation algorithms against ground truth
python 03_run_segmentation.py

# 4. Extract color and GLCM texture features to CSV
python 04_extract_features.py

# 5. Analyze feature correlation with hemoglobin levels
python 05_analyze_features.py

# 6. Train classifiers and regressors with 5-Fold Cross-Validation
python 06_train_ml_models.py

# 7. Run inference on a test image to generate diagnostic report
python 07_predict_pipeline.py

# 8. Train Deep Learning CNN model with 5-Fold Cross-Validation
python 08_train_cnn.py
```

Or open the interactive notebook:
```bash
jupyter notebook anemia_detection_pipeline.ipynb
```

---

## 5. Experimental Results (5-Fold Stratified Cross-Validation)

### 5.1 Binary Classification (Anemic vs Normal)
| Model | Accuracy | Sensitivity (Recall) | Specificity | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **79.60%** | **83.33%** | **76.58%** | **0.7853** | **0.8584** |
| **SVM (Linear Kernel)** | 78.11% | 80.00% | 76.58% | 0.7660 | 0.8501 |
| **SVM (RBF Kernel)** | 77.61% | 78.89% | 76.58% | 0.7594 | 0.8514 |
| **Custom CNN (PyTorch)** | **77.24%** | **82.22%** | **73.20%** | **0.7602** | **0.8492** |
| **k-NN (k=5)** | 77.11% | 80.00% | 74.77% | 0.7579 | 0.8251 |
| **Random Forest (100 Trees)** | 76.62% | 80.00% | 73.87% | 0.7539 | 0.8552 |
| **Gradient Boosting** | 72.64% | 74.44% | 71.17% | 0.7090 | 0.8468 |

### 5.2 Continuous Hemoglobin Estimation (Regression)
| Regression Model | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **SVR (RBF Kernel)** | **$1.2827\text{ g/dL}$** | **$1.6623\text{ g/dL}$** | **0.5114** |
| **Random Forest Regressor** | $1.3432\text{ g/dL}$ | $1.6984\text{ g/dL}$ | 0.4899 |
| **Ridge Regression** | $1.3818\text{ g/dL}$ | $1.7575\text{ g/dL}$ | 0.4538 |

---

## 6. References & Dataset Citation
- R. Maglietta et al., *Advances in the Automated Diagnosis of Anemia: a shared Eyes-defy-anemia dataset and a novel non-invasive system with machine learning*.
- G. Dimauro et al., *A Systematic Mapping Study on Research in Anemia Assessment with Non-Invasive Devices*, Appl. Sci. 2020.
- G. Dimauro and L. Simone, *Novel Biased Normalized Cuts Approach for the Automatic Segmentation of the Conjunctiva*, Electronics 2020.
