# Pipeline 2 — DenseNet-121 Slide-Level Ablation

## Overview

Slide-level DenseNet-121 baseline trained on the same 1,152 slides
as the Virchow2 + TransMIL model. Uses identical patient-level
5-fold cross-validation splits (RANDOM_SEED=42) for direct
architectural comparison.

Predictions are made at slide level via soft voting — all patches
from a slide are forward-passed through DenseNet-121 and their
softmax probabilities are averaged to produce one prediction per slide.

## Results

| Metric | Value |
|---|---|
| Evaluation level | Slide-level (soft vote) |
| Slides used | 1,152 |
| Unique patients | 1,119 |
| CV strategy | Patient-level 5-fold (seed 42) |
| Stain types | PAS, HE, Trichrome, Silver, Toluidine, Frozen |

## Folder Structure

2_densenet_ablation/
├── train_densenet_baseline.py   # Full training pipeline
└── README.md

## Training Strategy

Same two-stage approach as Pipeline 1:

**Stage 1 — Frozen backbone**
- LR: 0.001, 15 epochs, patience 5

**Stage 2 — Top-3 blocks unfrozen**
- LR: 0.0001, 40 epochs, patience 10
- Unfrozen: denseblock4, transition3, norm5

**Key difference from Pipeline 1:**
- Evaluation is at slide level not patch level
- Patient-level CV prevents data leakage
- Same splits as Pipeline 3 (Virchow2 + TransMIL)

## Setup

```bash
# Same dependencies as Pipeline 1
pip install -r ../1_densenet_baseline/requirements.txt
```

## Usage

```bash
python train_densenet_baseline.py
```

Update paths at the top of the script before running:

```python
# UPDATE: path to Gold Standard HDF5 files
GOLD_ROOT = r"path\to\kpmp_patches"

# UPDATE: path to Silver Standard HDF5 files
SILVER_ROOT = r"path\to\kpmp_patches_silver"

# UPDATE: path to save model outputs
OUTPUT_DIR = r"path\to\output\directory"
```

## Data

Requires KPMP dataset access: https://atlas.kpmp.org

Patch HDF5 files must be generated first using the extraction
and encoding pipeline in `3_virchow2_transmil/`.

## Patient-Level CV

All slides from one participant are assigned to the same fold,
preventing data leakage. Patient identity is extracted from the
KPMP filename convention:

{UUID}S-{YEAR}-{PARTICIPANT_ID}{STAIN}

The 6-digit participant ID after `S-{YEAR}-` groups all slides
from the same patient. A set intersection assertion confirms
zero patient overlap between train and validation folds at
the start of each fold.

## Relationship to Other Pipelines

| Pipeline | Architecture | Slides | Eval level | CV |
|---|---|---|---|---|
| 1_densenet_baseline | DenseNet-121 | 3,572 | Patch | Slide-level |
| **2_densenet_ablation** | **DenseNet-121** | **1,152** | **Slide** | **Patient-level** |
| 3_virchow2_transmil | Virchow2 + TransMIL | 1,152 | Slide | Patient-level |