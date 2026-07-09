# 🧬  CKD Lipidomics Prediction with Neural Additive Models

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🌟 Overview

This repository contains a **state-of-the-art** machine learning pipeline for predicting chronic kidney disease (CKD) progression from plasma lipidomic data using **Neural Additive Models (NAMs)** with advanced interpretability features.

### Key Innovations

- **Neural Additive Models** with attention mechanisms for feature importance
- **Integrated Gradients** and **SHAP** for model interpretability
- **Ensemble learning** combining NAM, XGBoost, and Random Forest
- **Automated hyperparameter optimization** with Optuna
- **Interactive dashboard** for clinical interpretation
- **Comprehensive statistical validation** with FDR correction
- **GPU-accelerated training** with mixed precision

### Performance

| Metric | Score |
|--------|-------|
| Accuracy | 86.5% ± 2.7% |
| AUC-ROC | 0.887 ± 0.022 |
| F1-Score | 0.86 ± 0.02 |

### Identified Biomarkers

| Lipid | Class | Direction | Effect Size | p-value |
|-------|-------|-----------|-------------|---------|
| Cer(d18:1/24:1) | Ceramide | ↑ Progressors | 0.92 | 0.004 |
| SM(d18:1/16:0) | Sphingomyelin | ↑ Progressors | 0.85 | 0.007 |
| Cer(d18:1/16:0) | Ceramide | ↑ Progressors | 0.78 | 0.012 |

## 📦 Installation

```bash
# Clone repository
git clone https://github.com/yourusername/ckd-lipidomics-advanced.git
cd ckd-lipidomics-advanced

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e ."# ckd-lipidomics" 
