# NeuroConnect-ML

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Explainable AI](https://img.shields.io/badge/XAI-TreeSHAP-purple)

Explainable machine learning for childhood ADHD and sex classification using clinical metadata and functional connectivity.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://neuroconnect.streamlit.app)

**Research demonstration only. Not a clinical diagnostic tool.**

**Live Demo**

[Explore the interactive dashboard](https://neuroconnect.streamlit.app)

## Interactive dashboard

[Deploy on Streamlit Community Cloud](https://share.streamlit.io/) — choose your GitHub repository, branch `main`, and `app.py`. After deployment replace this link with the assigned app URL. No live app has been deployed yet.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard uses aggregate results only and does not require participant data.

## Results

![Group connectivity](results/connectivity.png)

![Circular connectivity](results/network.png)

![Connectome explainability](results/edge_shap_ADHD_Outcome.png)

The aligned experiments use 970 development and 243 historical held-out participants, five stratified folds, fixed threshold 0.5, and double sample weight for female ADHD cases. Historical holdout is retrospective, not independent external validation. The original ensemble achieved 0.769 CV and 0.812 held-out mean weighted F1; new fixed-threshold models do not surpass it. See `results/multimodal_metrics.csv`. Earlier metadata-only experiments used a different split and are kept separately.

No edge survived unadjusted Welch tests with BH FDR at 0.05. Circular network shows the largest 40 absolute group mean differences, not significant or anatomical connections.

## Reproduce

Obtain the four TRAIN_NEW files from [WiDS Datathon 2025](https://www.kaggle.com/competitions/widsdatathon2025/data) subject to its terms. Put them in `data/`, along with the original `holdout_ids.csv` from your private original results archive.

```bash
python multimodal.py --data data --holdout data/holdout_ids.csv
python -m pytest
```

Optional `--nested` enables inner-fold threshold optimization; this optional multimodal mode was not completed in the release execution. `train.py --data data` reproduces the earlier metadata experiments, not the aligned split.

## Methods

- Merge by participant ID; never use ID as predictor.
- Reconstruct symmetric 200-region matrices from verified upper triangle.
- Fit imputation, supervised selection of 100 edges, and scaling within each training fold.
- Fit metadata XGBoost, connectome XGBoost, connectome logistic regression; average XGBoost probabilities for late fusion.
- Weighted positive-class F1, ROC-AUC, average precision, confusion counts, subgroup F1 and conditional bootstrap intervals.
- Native TreeSHAP global importance in log-odds units, not causal inference.
- Group averages and edge tests on development data only.

## Limitations

No external validation, verified atlas coordinates, scanner harmonization, local SHAP waterfall, or clinical deployment. Questionnaire features may overlap with diagnostic criteria. Dashboard source is syntax checked, not browser tested. Original team members must be credited by the repository owner before publication. Review dataset terms and permission to publish derived aggregate results; raw data and participant IDs are excluded.

## Repository

`train.py`: earlier metadata pipeline. `multimodal.py`: aligned multimodal pipeline. `app.py`: dashboard. `results/`: aggregate outputs. `tests/`: unit tests. `.github/workflows/`: CI.
