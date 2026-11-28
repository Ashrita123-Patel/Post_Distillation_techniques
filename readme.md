# Post-Distillation Neural Network Compression for Superconducting Critical-Temperature Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]([https://colab.research.google.com/github/Ashrita123-Patel/<REPO-NAME>/blob/main/notebooks/Superconductivity_Compression_Project.ipynb](https://colab.research.google.com/drive/1mt9FcsYgBDYDX7RI2jNtqZKncBo1oXwk#scrollTo=edd6ce44))
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20ID%20464-green.svg)](https://archive.ics.uci.edu/dataset/464/superconductivty+data)

A comparative study of post-distillation low-rank compression techniques—**Truncated SVD**, **Activation-Aware PCA**, **Block Low-Rank (BLR)**, and **Tucker Decomposition**—alongside a proposed **Sensitivity-Guided Adaptive Rank Selection (SGARS)** framework on the UCI Superconductivity tabular regression benchmark.

📄 **[Read the Full Project Report (PDF)](docs/Post_Distillation_Techniques_Report.pdf)** &nbsp;|&nbsp; 🖼️ **[View the A1 Research Poster (PDF)](docs/SGARS_A1_Research_Poster.pdf)**

---

## Overview

Knowledge distillation compresses a large teacher network into a smaller student, yet the resulting student remains dense and often retains redundant rank across layers. This project investigates how much further a distilled regression MLP can be compressed using low-rank factorizations and how layer ranks should be allocated under a global parameter budget.

Using 81 physicochemical descriptors from the **UCI Superconductivity dataset** to predict critical temperature ($T_c$, in Kelvin), we distill a **62,209-parameter Teacher MLP** into a **20,865-parameter KD Student** and benchmark six post-distillation compression pipelines—including two variants of **SGARS**—across accuracy (MAE, MSE, RMSE, $R^2$), parameter count, MACs, and single-thread CPU latency.

---

## Key Highlights

- **Leakage-Aware Data Pipeline:** Audited all 21,263 records, removed 66 exact duplicates, identified 2,374 repeated feature vectors with distinct targets, and enforced a zero-leakage group-aware split (`GroupShuffleSplit`) with train-only standardization.
- **Proposed SGARS Framework:** Allocates per-layer ranks by measuring actual network output distortion $D_\ell(r)$ on the training set and solving an exhaustive budget-constrained search ($\le 80\%$ of student parameters), yielding adaptive ranks `(49, 24, 16)` rather than uniform energy thresholds.
- **Zero-Retraining Recovery (SGARS V2):** Sequential least-squares activation calibration recovers validation RMSE from **15.3338 K** (SGARS V1) down to **10.7294 K** ($R^2 = 0.8995$) *before a single gradient step*.
- **Strong Accuracy–Size Trade-off:** After fine-tuning, **SGARS V2** achieves the lowest held-out test MAE among all compressed models (**6.7405 K**) and a test RMSE of **11.0549 K** (vs. **11.2561 K** for the uncompressed KD Student) with **20.24% fewer parameters** and **20.46% fewer MACs**.
- **Honest Efficiency Finding:** On a small 20k-MAC MLP, none of the compressed models outperformed the uncompressed KD Student in single-thread CPU latency because Python/PyTorch operator dispatch overhead outweighs arithmetic savings.

---

## Repository Structure

```text
.
├── README.md
├── notebooks/
│   └── Superconductivity_Compression_Project.ipynb   # Full reproducible Colab/Jupyter pipeline
├── docs/
│   ├── Post_Distillation_Techniques_Report.pdf       # Full technical report
│   └── SGARS_A1_Research_Poster.pdf                  # Visual A1 research poster
├── assets/                                           # Exported figures for README preview
│   ├── sgars_pipeline.png
│   ├── rmse_vs_macs.png
│   └── cpu_latency.png
└── data/
    └── dataset.txt                                   # UCI Superconductivity dataset reference
