# Pipeline 1 — DenseNet-121 Patch-Based Baseline

## Overview

Patch-based CNN baseline for kidney biopsy WSI classification.
Trained on 3,572 whole slide images across all 6 stain types
using two-stage transfer learning on DenseNet-121.

## Results

| Metric | Value |
|---|---|
| Overall accuracy | 61.25% |
| Macro AUC-ROC | 0.7895 |
| Evaluation level | Patch-level |
| WSIs used | 3,572 |
| Stain types | PAS, HE, Trichrome, Silver, Toluidine, Frozen |

## Folder Structure

1_densenet_baseline/
├── models/
│   ├── models.py              # DenseNet-121 architecture
│   ├── kpmp_dataset.py        # Dataset loader
│   └── macenko_normalizer.py  # Stain normalization
├── training/
│   └── train_two_stage.py     # Two-stage training pipeline
├── evaluation/
│   ├── evaluate_model.py      # Evaluation script
│   └── run_gradcam.py         # GradCAM visualization
├── preprocessing/
│   ├── extract_patches.py     # WSI patch extraction
│   ├── quality_control.py     # Patch QC
│   └── create_data_splits.py  # Train/val split creation
├── visualization/
│   ├── plot_training_curves.py
│   └── create_gradcam_figures.py
├── utils/
│   └── [helper functions]
├── requirements.txt
└── README.md

## Training Strategy

Two-stage transfer learning:

**Stage 1 — Feature extraction (frozen backbone)**
- All convolutional layers frozen
- Only classification head trained
- LR: 0.001, 15 epochs, patience 5
- Trainable params: ~1.5% of total

**Stage 2 — Fine-tuning (top layers unfrozen)**
- Unfrozen: denseblock4, transition3, norm5
- LR: 0.0001, 40 epochs, patience 10
- Trainable params: ~30.9% of total

## Setup

```bash
pip install -r requirements.txt
```

**Note:** Macenko reference images are not included.
Provide your own reference patches consistent with your
KPMP data use agreement. See `models/macenko_normalizer.py`
for usage instructions.

## Data

Requires KPMP dataset access: https://atlas.kpmp.org

Update the data path in the training script before running:
```python
# UPDATE: set your path to WSI root directory
DATASET_ROOT = r"path\to\your\wsi\files"
```
