
# Explainable & Calibrated ML for Probability of Default under IFRS 9

[![SSRN](https://img.shields.io/badge/SSRN-6443498-red)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6443498)

## 📌 Overview

This repository contains the complete code and methodology for the paper:

> **"Explainable and Calibrated Machine Learning Models for Probability of Default: An application to Expected Credit Loss under IFRS 9"**  
> *Mohammed Nazrul Islam* – SSRN Abstract ID: 6443498

The project develops a **regulatory‑compliant machine learning pipeline** to estimate Probability of Default (PD) under IFRS 9, with a focus on emerging markets (Bangladesh). It addresses key challenges: class imbalance, probability calibration, model explainability, and governance.

## 🔬 Key Results

| Metric | Value |
|--------|-------|
| **AUC‑ROC** (XGBoost) | 0.949 |
| **Gini Coefficient** | 0.897 |
| **Brier Score** (Isotonic) | 0.0535 |
| **Accuracy** | 93.0% |
| **Precision** (Default) | 0.96 |
| **Recall** (Default) | 0.73 |

The **Isotonic Regression** calibration method outperforms Platt Scaling (Brier 0.0562) and is selected as the champion for Point‑in‑Time PD estimation.

## 🧠 Methodology

1. **Data** – Public consumer loan dataset (32,581 obs) as a high‑fidelity proxy for retail portfolios.
2. **Class Balancing** – SMOTE (Synthetic Minority Over‑sampling).
3. **Model Training** – 12 algorithms evaluated; **XGBoost** selected as champion.
4. **Calibration** – Platt Scaling vs. Isotonic Regression (Isotonic wins).
5. **Explainability** – SHAP (global) and LIME (local) for audit‑ready reason codes.
6. **Validation & Stability** – PSI (Population Stability Index) and three‑lines‑of‑defence governance.

## 🛠️ Repository Structure

```text
.
├── IFRS_9.ipynb                    # Core pipeline: EDA, SMOTE, 12 models, XGBoost champion, SHAP, PSI
├── IFRS_9_with_calibration.ipynb   # Extended run: Platt-scaling calibration, 12-month PD, SHAP and PSI
├── requirements.txt
└── LICENSE                         # Apache 2.0
```

## 📊 Data

The notebooks load a public consumer credit dataset (32,581 loans) directly from
[GitHub](https://raw.githubusercontent.com/LEARNEREA/Data_Science/main/Data/credit_risk_dataset.csv),
so no data files are stored in this repository. The target is `loan_status` (1 = default).

## ▶️ How to run

**Google Colab (no setup):** open `IFRS_9.ipynb` on GitHub and click the *Open in Colab* badge at the top.

**Locally:**

```bash
git clone https://github.com/nazrulislam3626/IFRS-9-Expected-Credit-Loss-ECL-Modeling-using-Advanced-Machine-Learning.git
cd IFRS-9-Expected-Credit-Loss-ECL-Modeling-using-Advanced-Machine-Learning
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook IFRS_9.ipynb
```

## 📚 Citation

If you use this work, please cite:

```text
Islam, Mohammed Nazrul. "Explainable and Calibrated Machine Learning Models for Probability of Default:
An application to Expected Credit Loss under IFRS 9." SSRN, Abstract ID 6443498.
https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6443498
```

## ⚖️ Disclaimer

This is independent research on public data. It does not use any supervised institution's data, and the
views expressed are the author's own, not those of the Bangladesh Securities and Exchange Commission.
