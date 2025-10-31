# Diabetic Retinopathy Classification 

A  project implementing the **Weakly-supervised Chained Distillation Network (WeCKD)** for efficient and interpretable diabetic retinopathy classification.

---

## Overview

This project builds a three-stage chained distillation pipeline based on an attention-augmented ResNet18 backbone to classify retinal fundus images into five disease severity stages.

**Classes:**
- Healthy
- Mild DR
- Moderate DR
- Proliferate DR
- Severe DR

---

##  Dataset

Dataset source:
[Diabetic Retinopathy Detection Dataset – Kaggle](https://www.kaggle.com/datasets/tanlikesmath/diabetic-retinopathy-resized)

To download automatically:
```bash
python data/download_kaggle_data.py
