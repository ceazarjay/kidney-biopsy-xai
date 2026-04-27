# Explainable AI for Kidney Biopsy Image Classification

**Student:** Ceazar Jay Mamburam
**Programme:** BSc Applied Data Science  
**Institution:** Noroff University College, Norway  
**Year:** 2026  

---

## Overview

This repository contains the full source code for a multi-stain,
explainable AI pipeline for classifying kidney biopsy whole slide
images (WSIs) into four disease classes:

| Label | Disease |
|---|---|
| AIN | Acute Interstitial Nephritis |
| ATI | Acute Tubular Injury |
| DKD | Diabetic Kidney Disease |
| HTN | Hypertensive Kidney Disease |

The pipeline uses the **Virchow2** foundation model (631M parameters,
ViT-H/14) as a patch-level feature extractor and **TransMIL** as a
slide-level multiple instance learning aggregator. GradCAM and
attention heatmaps provide explainability for each prediction.

**Final model performance (patient-level 5-fold CV):**
- Balanced accuracy: 75.47% ± 1.95%
- Macro AUC-ROC: 0.9094

---

## Repository Structure

kidney-biopsy-xai/
├── 1_densenet_baseline/     # Patch-based DenseNet-121 (3,572 WSIs)
├── 2_densenet_ablation/     # Slide-level DenseNet-121 (1,152 slides)
├── 3_virchow2_transmil/     # Main pipeline — Virchow2 + TransMIL
└── docs/                    # Pipeline diagrams and ablation figures

### Pipeline 1 — DenseNet-121 Patch Baseline
Located in `1_densenet_baseline/`

Patch-based CNN baseline trained on 3,572 WSIs across all 6 stain
types using two-stage transfer learning (frozen backbone → fine-tuning).
Evaluated at patch level. Achieved 61.25% balanced accuracy,
AUC-ROC 0.7895.

### Pipeline 2 — DenseNet-121 Slide-Level Ablation
Located in `2_densenet_ablation/`

Slide-level DenseNet-121 trained on the same 1,152 slides as the
TransMIL model using identical patient-level 5-fold CV splits
(RANDOM_SEED=42). Soft voting over patches for slide-level prediction.
Included for direct architectural comparison against TransMIL.

### Pipeline 3 — Virchow2 + TransMIL (Main Pipeline)
Located in `3_virchow2_transmil/`

Full pipeline including:
- Per-slide Otsu tissue detection and patch extraction
- Virchow2 patch encoding (2560-d embeddings)
- TransMIL slide-level classification
- Patient-level CV with leakage prevention
- Flask web application with GradCAM + attention overlays

---

## Ablation Study Results

| Model | Dataset | Split | Bal. Acc | AUC-ROC |
|---|---|---|---|---|
| DenseNet-121 (patch) | 3,572 WSIs | Slide-level† | 61.25% | 0.7895 |
| DenseNet-121 (slide) | 1,152 slides | Patient-level | — | — |
| Gold Standard TransMIL | 253 slides (PAS) | Patient-level | 77.87% | 0.8802 |
| Combined TransMIL | 1,152 slides | Patient-level | 75.47% | 0.9094 |

† Original DenseNet evaluated at patch level on slide-level labels.

---

## Data Availability

The KPMP dataset used in this project requires registration and
acceptance of a data use agreement:

**https://atlas.kpmp.org**

Extracted patch files (.h5), raw WSI files, and patient-derived
images are **not included** in this repository in compliance with
the KPMP data use agreement.

To reproduce this work:
1. Apply for KPMP data access at atlas.kpmp.org
2. Download WSI files for the four disease classes
3. Follow the pipeline in `3_virchow2_transmil/`

---

## Model Weights

Trained model weights are not included in this repository due to
file size. They are available via the project artefact submission
(OneDrive link provided in thesis appendix).

---

## Hardware Requirements

- NVIDIA GPU with CUDA support (minimum 8GB VRAM)
- Tested on RTX 5070 Ti (16GB VRAM)
- Python 3.11, CUDA 12.8

---

