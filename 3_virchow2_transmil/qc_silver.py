"""
Silver Standard QC
==================
Checks patch counts, flags outliers, and saves
a visual grid of random patches per stain.

Usage:
    python qc_silver.py
"""

import numpy as np
import h5py
import random
from pathlib import Path
from PIL import Image

SILVER_HDF5 = r"E:\kpmp_patches_silver"
QC_OUT      = r"E:\kpmp_patches_silver\qc"

DISEASE_CLASSES = [
    'Acute_Interstitial_Nephritis',
    'Acute_Tubular_Injury',
    'Diabetic_Kidney_Disease',
    'Hypertensive_Kidney_Disease',
]

STAINS = ['HE_frozen', 'HE_standard', 'Silver', 'Toluidine', 'Trichrome']

# Flag slides outside these patch count bounds
LOW_PATCH_WARN  = 10
HIGH_PATCH_WARN = 3000

# Patches to sample per stain for visual grid (5 cols x 4 rows = 20)
GRID_COLS, GRID_ROWS = 5, 4


def make_grid(patches, cols, rows, patch_size=512):
    """Assemble patches into a grid image, downscaled for display."""
    display_size = 256  # downscale each patch for the grid
    grid = Image.new('RGB', (cols * display_size, rows * display_size), (200, 200, 200))
    for idx, patch in enumerate(patches[:cols * rows]):
        r, c = divmod(idx, cols)
        img = Image.fromarray(patch).resize((display_size, display_size))
        grid.paste(img, (c * display_size, r * display_size))
    return grid


def main():
    out_root = Path(QC_OUT)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*65}")
    print(f"  SILVER STANDARD QC")
    print(f"{'='*65}\n")

    total_slides   = 0
    total_patches  = 0
    low_warnings   = []
    high_warnings  = []

    # Per-stain patch sampling for visual grid
    stain_samples  = {st: [] for st in STAINS}

    # Per-class, per-stain summary
    summary = {}

    for cls in DISEASE_CLASSES:
        summary[cls] = {}
        for stain in STAINS:
            stain_dir = Path(SILVER_HDF5) / cls / stain
            if not stain_dir.exists():
                continue

            h5_files = list(stain_dir.glob('*.h5'))
            if not h5_files:
                continue

            counts    = []
            bad_files = []

            for h5_path in h5_files:
                try:
                    with h5py.File(h5_path, 'r') as hf:
                        n = int(hf['metadata'].attrs.get('n_patches', 0))

                        # Verify images actually readable
                        readable = 0
                        for scale in ['10x', '40x']:
                            key = f'patches/tissue/{scale}/images'
                            if key in hf:
                                readable += len(hf[key])

                        if readable == 0:
                            bad_files.append(h5_path.name)
                            continue

                        counts.append(n)
                        total_patches += n
                        total_slides  += 1

                        # Flag outliers
                        if n < LOW_PATCH_WARN:
                            low_warnings.append(
                                f"{cls}/{stain}/{h5_path.stem}: {n} patches")
                        if n > HIGH_PATCH_WARN:
                            high_warnings.append(
                                f"{cls}/{stain}/{h5_path.stem}: {n} patches")

                        # Sample patches for visual grid
                        if len(stain_samples[stain]) < GRID_COLS * GRID_ROWS:
                            for scale in ['10x', '40x']:
                                key = f'patches/tissue/{scale}/images'
                                if key in hf:
                                    imgs = hf[key]
                                    idx  = random.randint(0, len(imgs) - 1)
                                    stain_samples[stain].append(imgs[idx][:])
                                    break

                except Exception as e:
                    bad_files.append(f"{h5_path.name} — {e}")

            if counts:
                summary[cls][stain] = {
                    'n_slides' : len(counts),
                    'mean'     : np.mean(counts),
                    'min'      : np.min(counts),
                    'max'      : np.max(counts),
                    'total'    : np.sum(counts),
                }
            if bad_files:
                print(f"  BAD FILES in {cls}/{stain}:")
                for f in bad_files:
                    print(f"    {f}")

    # ── Print summary ──
    print(f"  {'Class':<42} {'Stain':<12} {'Slides':>6} "
          f"{'Mean':>7} {'Min':>5} {'Max':>5} {'Total':>8}")
    print(f"  {'-'*42} {'-'*12} {'-'*6} {'-'*7} {'-'*5} {'-'*5} {'-'*8}")

    for cls in DISEASE_CLASSES:
        for stain in STAINS:
            s = summary[cls].get(stain)
            if not s:
                continue
            print(f"  {cls[:42]:<42} {stain:<12} {s['n_slides']:>6} "
                  f"{s['mean']:>7.0f} {s['min']:>5} {s['max']:>5} "
                  f"{s['total']:>8,}")

    print(f"\n  {'─'*65}")
    print(f"  Total slides  : {total_slides:,}")
    print(f"  Total patches : {total_patches:,}")

    # ── Flag outliers ──
    if low_warnings:
        print(f"\n  LOW PATCH WARNINGS (<{LOW_PATCH_WARN}):")
        for w in low_warnings[:20]:
            print(f"    {w}")
        if len(low_warnings) > 20:
            print(f"    ... and {len(low_warnings)-20} more")
    else:
        print(f"\n  No low-patch warnings (<{LOW_PATCH_WARN})")

    if high_warnings:
        print(f"\n  HIGH PATCH WARNINGS (>{HIGH_PATCH_WARN}):")
        for w in high_warnings[:20]:
            print(f"    {w}")
    else:
        print(f"  No high-patch warnings (>{HIGH_PATCH_WARN})")

    # ── Visual grids ──
    print(f"\n  Saving visual grids to {QC_OUT} ...")
    for stain, patches in stain_samples.items():
        if not patches:
            continue
        random.shuffle(patches)
        grid = make_grid(patches, GRID_COLS, GRID_ROWS)
        out  = out_root / f"grid_{stain}.jpg"
        grid.save(out, quality=90)
        print(f"    {stain:<12}: {len(patches)} patches sampled → {out.name}")

    print(f"\n  Open {QC_OUT} to inspect the grids visually.")
    print(f"{'='*65}\n")


if __name__ == '__main__':
    main()