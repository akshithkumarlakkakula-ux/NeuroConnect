
# NeuroConnect-ML

### Explainable Machine Learning for Childhood ADHD and Brain Connectivity Analysis

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient_Boosting-2E8B57)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Explainable AI](https://img.shields.io/badge/Explainable_AI-TreeSHAP-8A2BE2)

An explainable multimodal machine learning project investigating childhood ADHD and sex classification using clinical metadata, functional brain connectivity, statistical analysis and ensemble learning.

## Interactive Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://neuroconnect.streamlit.app)

**[Launch the NeuroConnect-ML Dashboard](https://neuroconnect.streamlit.app)**

The interactive dashboard allows users to explore:

- Machine learning model comparisons
- Brain connectivity heatmaps
- Circular connectivity networks
- Brain region-pair connectivity
- Statistical relationships between ADHD and sex
- Explainable AI using TreeSHAP
- Experimental results and model evaluation

The dashboard uses aggregate research results and does not require access to raw participant data.

> This project is intended for educational and research purposes only. It is not a clinical diagnostic tool.

## Dashboard Preview

<!-- Upload your actual Streamlit dashboard screenshot here. -->

## Project Overview

Attention Deficit Hyperactivity Disorder (ADHD) is a neurodevelopmental condition associated with behavioural and cognitive differences.

NeuroConnect-ML investigates whether clinical metadata and functional brain connectivity patterns can be used to predict ADHD diagnosis and sex through traditional and explainable machine learning techniques.

The project extends an original academic machine learning study by introducing XGBoost, multimodal late fusion, statistical hypothesis testing, connectivity visualization, explainable AI and an interactive research dashboard.

## Dataset

The project uses the WiDS Datathon 2025 dataset.

| Dataset characteristic | Value |
|---|---:|
| Total participants | 1,213 |
| Brain regions | 200 |
| Functional connectivity features | 19,900 |
| Clinical metadata features | 27 |
| Development participants | 970 |
| Historical held-out participants | 243 |
| Classification targets | 2 |

### Prediction Targets

- ADHD_Outcome — ADHD classification
- Sex_F — Sex classification

The functional connectivity features represent pairwise Pearson correlations between brain regions.

For 200 brain regions, the number of unique connections is:

**200 × 199 / 2 = 19,900**

Dataset source: [WiDS Datathon 2025 — Kaggle](https://www.kaggle.com/competitions/widsdatathon2025/data)

## System Architecture

```mermaid
flowchart TD
    A[WiDS Datathon Dataset] --> B[Data Integration]
    B --> C[Clinical Metadata]
    B --> D[Functional Connectivity]

    C --> E[Imputation and Encoding]
    D --> F[Imputation and Feature Selection]

    E --> G[Metadata XGBoost]
    F --> H[Connectome XGBoost]
    F --> I[Connectome Logistic Regression]

    G --> J[Late Fusion Ensemble]
    H --> J

    G --> K[Model Evaluation]
    H --> K
    I --> K
    J --> K

    G --> L[TreeSHAP Explainability]
    H --> L

    K --> M[Streamlit Dashboard]
    L --> M
```

## Methodology

### 1. Data Preprocessing

- Participant-level dataset integration
- Missing-value imputation
- Categorical feature encoding
- Numerical feature standardization
- Participant identifier exclusion from model inputs
- Fold-specific preprocessing to prevent data leakage

### 2. Feature Engineering

The functional connectivity dataset contains significantly more features than participants.

SelectKBest with the ANOVA F-statistic is used to select 100 connectivity features separately for each classification target.

This reduces dimensionality while preserving the identities of individual brain connections.

Feature selection is performed within the training folds to prevent information leakage.

### 3. Machine Learning Models

The extended experiments include:

| Algorithm | Application |
|---|---|
| Logistic Regression | Connectivity classification |
| XGBoost | Clinical metadata classification |
| XGBoost | Functional connectivity classification |
| Late Fusion Ensemble | Multimodal probability aggregation |
| Always-Positive Classifier | Performance baseline |

### 4. XGBoost

Extreme Gradient Boosting is an ensemble learning algorithm that sequentially builds decision trees to minimize prediction loss.

The implementation uses shallow trees, learning-rate control and regularization to reduce overfitting in high-dimensional data.

### 5. Multimodal Late Fusion

Clinical metadata and brain connectivity are processed through separate models.

The final ensemble combines their predicted probabilities:

```text
P_final = (P_metadata + P_connectivity) / 2
```

This allows each model to specialize in its respective data modality.

### 6. Model Evaluation

The evaluation framework includes:

- Five-fold stratified cross-validation
- Historical held-out evaluation
- Sample-weighted positive-class F1 score
- ROC-AUC and average precision
- Confusion matrix analysis
- Subgroup performance evaluation
- Bootstrap confidence intervals

Female participants with ADHD receive double sample weight in the weighted evaluation metric.

## Experimental Results

The extended multimodal experiments preserve the original held-out participant split and use a fixed classification threshold of 0.5.

| Model | Mean CV F1 | Held-out F1 |
|---|---:|---:|
| Always-Positive Baseline | 0.738 | 0.738 |
| Metadata XGBoost | 0.647 | 0.674 |
| Connectome XGBoost | 0.652 | 0.610 |
| Connectome Logistic Regression | 0.662 | 0.654 |
| Late Fusion Ensemble | 0.665 | 0.639 |
| Original Tuned Ensemble (Historical) | **0.769** | **0.812** |

The original tuned ensemble remains the strongest overall model.

The extended experiments demonstrate that increasing model complexity does not necessarily improve predictive performance, particularly in high-dimensional datasets with limited training samples.

Earlier metadata-only experiments used a different data split and are retained separately.

### Model Performance Comparison

![Model Performance Comparison](./results/multimodal_comparison.png)

Detailed experimental results are available in [multimodal_metrics.csv](./results/multimodal_metrics.csv).

## Brain Connectivity Analysis

### Functional Connectivity Heatmaps

Group-average functional connectivity matrices are reconstructed from the 19,900 pairwise connectivity features.

The heatmaps visualize connectivity patterns for ADHD and non-ADHD groups, together with their group-level differences.

![Brain Connectivity Heatmaps](./results/connectivity.png)

### Circular Connectivity Network

The circular network visualizes the 40 connections with the largest absolute differences in group-average connectivity.

![Circular Connectivity Network](./results/network.png)

The network uses numbered brain regions rather than anatomical coordinates. The displayed connections are descriptive differences and should not be interpreted as statistically significant biomarkers.

### Statistical Connectivity Analysis

Welch's t-tests were performed across the connectivity features, followed by Benjamini-Hochberg false discovery rate correction.

| Statistical measure | Result |
|---|---:|
| Connections tested | 19,900 |
| FDR significance threshold | 0.05 |
| Significant connections after correction | 0 |

No individual connection survived multiple-testing correction in this unadjusted analysis.

This does not rule out the possibility that multivariate connectivity patterns contain predictive information.

## Explainable AI

The project implements native TreeSHAP to investigate the contribution of individual features to XGBoost predictions.

TreeSHAP provides global feature importance by calculating the mean absolute contribution of each feature across evaluated participants.

### ADHD Connectivity Explainability

![ADHD TreeSHAP Analysis](./results/edge_shap_ADHD_Outcome.png)

### Sex Classification Explainability

![Sex Classification TreeSHAP Analysis](./results/edge_shap_Sex_F.png)

SHAP contributions are expressed in log-odds units.

These explanations describe the behaviour of trained models and should not be interpreted as evidence of biological causation.

## Clinical Metadata Analysis

The correlation heatmap visualizes relationships between quantitative clinical metadata and classification targets.

![Metadata Correlation Heatmap](./results/metadata_heatmap.png)

Statistical analysis is also used to investigate the association between ADHD diagnosis and sex.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn, XGBoost |
| Statistical Analysis | SciPy, Statsmodels |
| Explainable AI | Native TreeSHAP |
| Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Testing | Pytest |
| Version Control | Git, GitHub |
| Continuous Integration | GitHub Actions |

## Repository Structure

```text
NeuroConnect-ML/
│
├── .github/
│   └── workflows/
│       └── test.yml
│
├── results/
│   ├── connectivity.png
│   ├── network.png
│   ├── group_matrices.npz
│   ├── edge_tests.csv
│   ├── metadata_heatmap.png
│   ├── multimodal_metrics.csv
│   ├── multimodal_comparison.png
│   ├── multimodal_subgroups.csv
│   ├── edge_shap_ADHD_Outcome.png
│   └── edge_shap_Sex_F.png
│
├── tests/
│   └── test_metrics.py
│
├── app.py
├── train.py
├── multimodal.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Local Installation

Python 3.11 is recommended.

### Clone the Repository

Use the HTTPS repository URL available under the GitHub Code button.

```bash
git clone YOUR_REPOSITORY_URL
cd NeuroConnect-ML
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Launch the Dashboard

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

The dashboard can be launched using the included aggregate results without downloading the original training dataset.

Alternatively, access the hosted application directly:

**[NeuroConnect-ML Live Dashboard](https://neuroconnect.streamlit.app)**

## Reproducing the Experiments

Obtain the TRAIN_NEW datasets from the WiDS Datathon 2025 competition, subject to its data-use conditions.

Place the following files inside a local `data/` directory:

```text
data/
├── TRAIN_CATEGORICAL_METADATA_new.xlsx
├── TRAIN_QUANTITATIVE_METADATA_new.xlsx
├── TRAIN_FUNCTIONAL_CONNECTOME_MATRICES_new_36P_Pearson.csv
├── TRAINING_SOLUTIONS.xlsx
└── holdout_ids.csv
```

The original private holdout ID file is required to reproduce the exact historical participant split.

Run the aligned multimodal experiments:

```bash
python multimodal.py --data data --holdout data/holdout_ids.csv
```

Run the earlier metadata-only experiments:

```bash
python train.py --data data
```

Run automated tests:

```bash
python -m pytest
```

Optional nested threshold optimization is available through the `--nested` argument. This extended multimodal experiment was not completed for the reported release.

## Limitations

- The historical held-out evaluation is retrospective and does not constitute independent external validation.
- High-dimensional connectivity features and limited sample size increase overfitting risk.
- Behavioural questionnaire features may overlap with ADHD diagnostic criteria.
- Scanner-site effects and harmonization require further investigation.
- Anatomical connectivity visualization requires verified brain atlas coordinates.
- SHAP feature importance explains model predictions rather than causal biological relationships.

## Future Scope

- Graph Neural Networks for functional brain connectivity
- Deep learning-based multimodal feature fusion
- Nested hyperparameter and threshold optimization
- Scanner-site harmonization and external validation
- Individual SHAP waterfall explanations
- Anatomical brain connectivity visualization
- Improved subgroup evaluation and probability calibration

## Data Privacy and Research Ethics

Raw participant datasets and participant identifiers are excluded from this repository.

Access to the original dataset is governed by the WiDS Datathon 2025 competition's data-use conditions.

This project is intended for educational and research purposes and is not designed for clinical diagnosis or medical decision-making.

## Acknowledgements

- WiDS Datathon 2025 for the research dataset.
- The original academic project team for the initial machine learning implementation.
- The open-source Python, Scikit-learn, XGBoost and Streamlit communities.

## Author

**Lakkakula Akshith Kumar**

B.Tech — Electronics and Communication Engineering  
IIITDM Kancheepuram  
Minor in Machine Learning

Extended development: XGBoost, multimodal learning, connectivity visualization, explainable AI and interactive dashboard integration.

---

*Exploring the intersection of machine learning, neuroscience and explainable artificial intelligence.*
