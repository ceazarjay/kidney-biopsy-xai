# Pipeline 3 — Virchow2 + TransMIL (Main Pipeline)

## Overview

Full end-to-end pipeline for kidney biopsy WSI classification
using the Virchow2 foundation model (631M parameters) as a
patch-level feature extractor and TransMIL as a slide-level
multiple instance learning aggregator.

Includes automated tissue detection, dual-scale patch extraction,
Virchow2 encoding, patient-level cross-validation, and a Flask
web application with GradCAM and attention heatmap overlays.

## Results

| Metric | Value |
|---|---|
| Balanced accuracy | 75.47% ± 1.95% |
| Macro AUC-ROC | 0.9094 |
| Evaluation level | Slide-level |
| Slides used | 1,152 (253 Gold + 899 Silver) |
| Unique patients | 1,119 |
| CV strategy | Patient-level 5-fold (seed 42) |
| Stain types | PAS, HE, Trichrome, Silver, Toluidine, Frozen |

## Folder Structure

3_virchow2_transmil/
├── extract_silver.py          # Silver Standard patch extraction
├── qc_silver.py               # Patch quality control
├── encode_silver.py           # Virchow2 patch encoding
├── train_transmil_combined.py # Combined Gold+Silver training
├── inference.py               # End-to-end inference engine
├── app.py                     # Flask web application
└── README.md

## Pipeline Steps

Run scripts in this order:

### Step 1 — Patch Extraction

```bash
# Test on one slide first
python extract_silver.py test

# Run full extraction
python extract_silver.py
```

Extracts 512×512 patches at 10× and 40× magnification using
per-slide Otsu tissue detection (ceiling 230). Saves patches
to HDF5 files organized by disease class and stain type.

**Key parameters (top of script):**
```python
# UPDATE: path to raw WSI files
DATASET_ROOT = r"path\to\wsi\files"

# UPDATE: path to save extracted patches
SILVER_HDF5  = r"path\to\kpmp_patches_silver"

# UPDATE: path to Gold Standard patches (for exclusion)
GOLD_HDF5    = r"path\to\kpmp_patches"
```

### Step 2 — Quality Control (optional but recommended)

```bash
python qc_silver.py
```

Generates per-stain patch count summaries, flags outlier slides,
and saves visual patch grids for manual inspection.

### Step 3 — Virchow2 Encoding

```bash
python encode_silver.py
```

Encodes all extracted patches using Virchow2 (ViT-H/14).
Embeddings (2560-d) are written back into the same HDF5 files
alongside the raw patch images.

**Requires:** Virchow2 model access via HuggingFace Hub.
The model is downloaded automatically on first run.
You may need to accept the model license at:
https://huggingface.co/paige-ai/Virchow2

**Update path:**
```python
# UPDATE: path to Silver Standard HDF5 files
SILVER_HDF5 = r"path\to\kpmp_patches_silver"
```

### Step 4 — Training

```bash
python train_transmil_combined.py
```

Trains TransMIL on combined Gold + Silver embeddings using
patient-level stratified 5-fold CV. Prints a full sanity
report per fold confirming zero patient leakage.

**Update paths:**
```python
# UPDATE: path to Gold Standard HDF5 files
GOLD_ROOT   = r"path\to\kpmp_patches"

# UPDATE: path to Silver Standard HDF5 files
SILVER_ROOT = r"path\to\kpmp_patches_silver"

# UPDATE: path to save model weights and results
OUTPUT_DIR  = r"path\to\output\directory"
```

### Step 5 — Web Application

```bash
python app.py
```

Starts the Flask web application on http://localhost:5000

**Update model path:**
```python
# UPDATE: path to trained model weights
MODEL_PATH = r"path\to\fold_1_best.pt"
```

Then open http://localhost:5000 in your browser, drag and
drop a WSI file, and click Analyse.

## Architecture

WSI input
↓
Per-slide Otsu tissue detection (adaptive threshold, ceil 230)
↓
Dual-scale patch extraction (10× and 40×, 512×512, stride 256)
↓
Virchow2 encoder (ViT-H/14, 631M params → 2560-d embedding)
↓
TransMIL aggregator
├── Linear projection (2560 → 512) + LayerNorm
├── Prepend [CLS] token
├── 2× transformer layers (8-head self-attention)
└── Attention pooling + classifier head (512 → 4 classes)
↓
Slide-level prediction + GradCAM + attention heatmap

## Patient-Level Data Leakage Prevention

885 of 1,119 participants had slides across multiple stain types.
Slide-level CV would allow the model to train on a patient's PAS
slide and validate on their HE slide — same kidney, same pathology.

Patient identity is extracted from the KPMP filename:

{UUID}S-{YEAR}-{PARTICIPANT_ID}{STAIN}

All slides from one participant are assigned to the same fold.
A set intersection assertion hard-crashes training if any overlap
is detected:

set(train_pids) ∩ set(val_pids) = ∅  ✓  (no leakage)


## HDF5 File Structure

Gold Standard patches:

{slide_id}.h5
└── embeddings/
├── glomerulus/{10x,40x}/vectors  (N, 2560)
├── tubule/{10x,40x}/vectors      (N, 2560)
└── vessel/{10x,40x}/vectors      (N, 2560)

Silver Standard patches:

{slide_id}.h5
├── metadata/
│   └── otsu_threshold    ← per-slide threshold stored
└── embeddings/
└── tissue/{10x,40x}/vectors      (N, 2560)

## Setup

```bash
pip install torch torchvision timm openslide-python h5py \
            flask numpy Pillow opencv-python scipy scikit-learn
```

OpenSlide system library (required separately):
- Windows: https://openslide.org/download — add bin/ to PATH
- Linux: sudo apt install openslide-tools libopenslide-dev

Virchow2 model:
- Requires HuggingFace account and model license acceptance
- https://huggingface.co/paige-ai/Virchow2

## Hardware Requirements

- NVIDIA GPU, minimum 8GB VRAM (tested on RTX 5070 Ti, 16GB)
- Python 3.11, CUDA 12.8
- Minimum 32GB system RAM for large WSI processing

## Data

Requires KPMP dataset access: https://atlas.kpmp.org

Gold Standard patches require KPMP segmentation annotations
(provided with the dataset for PAS slides only).

## Model Weights

Trained weights (fold_1_best.pt) are available via the
project artefact submission (OneDrive link in thesis appendix).
Place the weights file in the same directory as app.py and
update MODEL_PATH accordingly.

## Web Application Features

- Drag-and-drop WSI upload
- Real-time progress via Server-Sent Events
- Three view modes: Original / Attention / GradCAM
- Class probability bars
- Supported formats: .svs .ndpi .tiff .mrxs .scn .bif
- For research use only






