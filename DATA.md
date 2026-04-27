# Data Availability

## Dataset

This project uses the **Kidney Precision Medicine Project (KPMP) Atlas** dataset.

- **Source:** https://atlas.kpmp.org
- **Access:** Requires registration and acceptance of the KPMP data use agreement
- **WSI format:** Aperio SVS and related formats
- **Stain types used:** PAS, HE standard, HE frozen, Silver, Toluidine Blue, Masson's Trichrome
- **Disease classes:** Acute Interstitial Nephritis, Acute Tubular Injury, Diabetic Kidney Disease, Hypertensive Kidney Disease

## What Is Not Included in This Repository

In compliance with the KPMP data use agreement, the following
are not included:

- Raw WSI files (.svs, .ndpi, .tiff)
- Extracted patch files (.h5)
- Patient-derived images of any kind
- Slide-level or patient-level identifiers

## Reproducing This Work

To reproduce the full pipeline:

1. Register at https://atlas.kpmp.org and accept the data use agreement
2. Download WSI files for the four disease classes:
   - Acute Interstitial Nephritis
   - Acute Tubular Injury
   - Diabetic Kidney Disease
   - Hypertensive Kidney Disease
3. Organise files as:
   {DATASET_ROOT}
   ├── Acute_Interstitial_Nephritis
   │   ├── PAS
   │   ├── HE_standard
   │   ├── HE_frozen
   │   ├── Silver
   │   ├── Toluidine
   │   └── Trichrome
   ├── Acute_Tubular_Injury
   ├── Diabetic_Kidney_Disease
   └── Hypertensive_Kidney_Disease\
4. Follow the pipeline steps in `3_virchow2_transmil/README.md`

## Gold Standard Segmentation

The Gold Standard dataset (PAS slides) uses KPMP-provided
segmentation annotations to extract functional tissue units
(glomeruli, tubules, vessels). These annotations are available
through the KPMP Atlas portal alongside the WSI files.

## Citation

If you use the KPMP dataset, please cite the KPMP consortium:
Kidney Precision Medicine Project (KPMP).
https://www.kpmp.org
And refer to the data use agreement terms at atlas.kpmp.org
for attribution requirements specific to your use case.