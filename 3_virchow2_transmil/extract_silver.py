"""
Silver Standard Patch Extraction
=================================
Tissue detection:
  - Thumbnail: per-slide Otsu threshold on grayscale (auto-adapts to each slide)
  - Patch filter: gray < otsu_threshold (same threshold, patch-level verification)

Why per-slide Otsu:
  - Frozen HE glass peak ~245, tissue peak ~180 → Otsu finds ~210
  - HE standard glass peak ~242, tissue peak ~200 → Otsu finds ~212
  - Hardcoded thresholds fail because different slides have different
    staining intensities. Otsu finds the optimal split automatically.

Usage:
    python extract_silver.py test
    python extract_silver.py
"""

import os, time, random, warnings
import numpy as np
from pathlib import Path
import h5py
warnings.filterwarnings('ignore')

DATASET_ROOT     = r"F:\\"
SILVER_HDF5      = r"E:\kpmp_patches_silver"
GOLD_HDF5        = r"E:\kpmp_patches"
RESUME_LOG       = r"E:\kpmp_patches_silver\completed_slides.txt"
LOG_FILE         = r"E:\kpmp_patches_silver\extraction_log.csv"

PATCH_SIZE       = 512
GRID_STRIDE      = 256   # finer stride — tissue regions are small
THUMB_SIZE       = 2048
MIN_TISSUE_RATIO = 0.25
RANDOM_SEED      = 42

INCLUDE_STAINS = {'HE_standard', 'HE_frozen', 'Silver', 'Toluidine', 'Trichrome'}

CLASS_CAPS = {
    'Acute_Interstitial_Nephritis' : None,
    'Acute_Tubular_Injury'         : None,
    'Diabetic_Kidney_Disease'      : 300,
    'Hypertensive_Kidney_Disease'  : 200,
}

DISEASE_CLASSES = [
    'Acute_Interstitial_Nephritis',
    'Acute_Tubular_Injury',
    'Diabetic_Kidney_Disease',
    'Hypertensive_Kidney_Disease',
]

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def otsu_threshold(gray_2d):
    """
    Compute per-image Otsu threshold.
    Finds optimal split between background (bright) and tissue (dark).
    Auto-adapts to each slide's staining intensity.
    """
    hist, _ = np.histogram(gray_2d.flatten(), bins=256, range=(0, 256))
    total = gray_2d.size
    best_t, best_var = 128, 0
    w0, sum0 = 0, 0
    total_sum = float(np.sum(np.arange(256) * hist))
    for t in range(256):
        w0 += hist[t]
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            sum0 += t * hist[t]
            continue
        sum0 += t * hist[t]
        mu0 = sum0 / w0
        mu1 = (total_sum - sum0) / w1
        var = w0 * w1 * (mu0 - mu1) ** 2
        if var > best_var:
            best_var, best_t = var, t
    return best_t


def get_tissue_mask(thumbnail_rgb):
    """Per-slide Otsu on grayscale thumbnail."""
    import cv2
    from scipy.ndimage import binary_closing, binary_opening
    gray = cv2.cvtColor(thumbnail_rgb, cv2.COLOR_RGB2GRAY)
    t = otsu_threshold(gray)
    # Clamp: never go above 230 (avoid marking glass as tissue)
    t = min(t, 230)
    mask = gray < t
    mask = binary_closing(mask, iterations=5)
    mask = binary_opening(mask, iterations=3)
    return mask, t


def is_tissue_patch(patch_rgb, threshold):
    """Patch-level tissue check using the slide's own Otsu threshold."""
    import cv2
    if patch_rgb.shape != (PATCH_SIZE, PATCH_SIZE, 3):
        return False
    gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
    return (gray < threshold).mean() >= MIN_TISSUE_RATIO


def get_patch_coords(tissue_mask, slide_dims, level_dims, stride, patch_size):
    th, tw = tissue_mask.shape
    sw, sh = slide_dims
    lw, lh = level_dims
    sx, sy = lw / tw, lh / th
    dx, dy = sw / lw, sh / lh
    coords, half = [], patch_size // 2
    y = half
    while y < lh - half:
        x = half
        while x < lw - half:
            tx = min(int(x / sx), tw - 1)
            ty = min(int(y / sy), th - 1)
            if tissue_mask[ty, tx]:
                coords.append((int(x * dx), int(y * dy)))
            x += stride
        y += stride
    return coords


def extract_slide(svs_path, out_h5_path, stain_name):
    import openslide
    slide      = openslide.OpenSlide(str(svs_path))
    n_levels   = slide.level_count
    slide_dims = slide.dimensions
    level_10x  = min(1, n_levels - 1)
    levels     = {'10x': level_10x, '40x': 0}

    w, h  = slide_dims
    thumb = slide.get_thumbnail((int(w * THUMB_SIZE / max(w, h)),
                                  int(h * THUMB_SIZE / max(w, h))))
    thumb_rgb = np.array(thumb.convert('RGB'))

    tissue_mask, threshold = get_tissue_mask(thumb_rgb)

    if tissue_mask.mean() < 0.005:
        slide.close()
        return 0, f"no tissue (otsu={threshold})"

    coords = get_patch_coords(
        tissue_mask, slide_dims,
        slide.level_dimensions[level_10x],
        GRID_STRIDE, PATCH_SIZE)

    if not coords:
        slide.close()
        return 0, "no tissue coords"

    random.shuffle(coords)
    patches_10x, patches_40x, coords_used = [], [], []

    for cx, cy in coords:
        got = False
        for sname, level in levels.items():
            ds    = slide.level_downsamples[level]
            half  = PATCH_SIZE // 2
            loc_x = max(0, int(cx - half * ds))
            loc_y = max(0, int(cy - half * ds))
            try:
                patch = np.array(
                    slide.read_region((loc_x, loc_y), level,
                                      (PATCH_SIZE, PATCH_SIZE)).convert('RGB'))
                if is_tissue_patch(patch, threshold):
                    (patches_10x if sname == '10x' else patches_40x).append(patch)
                    got = True
            except Exception:
                continue
        if got:
            coords_used.append((cx, cy))

    slide.close()
    total = len(patches_10x) + len(patches_40x)
    if total == 0:
        return 0, "all patches failed tissue check"

    out_h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5_path, 'w') as hf:
        m = hf.create_group('metadata')
        m.attrs['slide_id']      = svs_path.stem
        m.attrs['source']        = 'silver_standard'
        m.attrs['stain']         = stain_name
        m.attrs['n_patches']     = total
        m.attrs['otsu_threshold']= threshold
        pg = hf.create_group('patches')
        for sname, imgs in [('10x', patches_10x), ('40x', patches_40x)]:
            if not imgs:
                continue
            g = pg.require_group(f'tissue/{sname}')
            g.create_dataset('images',
                data=np.array(imgs, dtype=np.uint8),
                compression='gzip', compression_opts=4)
            g.create_dataset('centroids',
                data=np.array(coords_used[:len(imgs)], dtype=np.int32))
    return total, None


def load_completed(path):
    if not Path(path).exists(): return set()
    return {l.strip() for l in open(path)}

def mark_completed(path, sid):
    open(path, 'a').write(sid + '\n')


def test_single_slide():
    print("\nTEST MODE — finding first available silver slide...")
    for cls in DISEASE_CLASSES:
        for stain in sorted(INCLUDE_STAINS):
            d = Path(DATASET_ROOT) / cls / stain
            if not d.exists(): continue
            slides = list(d.glob('*.svs'))
            if not slides: continue
            svs = slides[0]
            print(f"  Testing: {svs.name}\n  Class  : {cls}\n  Stain  : {stain}")
            out = Path(SILVER_HDF5) / 'test' / f'{svs.stem}.h5'
            n, err = extract_slide(svs, out, stain)
            if n == 0:
                print(f"  RESULT : FAILED — {err}")
            else:
                print(f"  RESULT : {n} patches extracted")
                with h5py.File(out) as hf:
                    t   = hf['metadata'].attrs.get('otsu_threshold', '?')
                    pt  = hf.get('patches/tissue', {})
                    n10 = len(hf['patches/tissue/10x/images']) if '10x' in pt else 0
                    n40 = len(hf['patches/tissue/40x/images']) if '40x' in pt else 0
                    print(f"  Otsu t : {t}")
                    print(f"  10x    : {n10}\n  40x    : {n40}")
            return
    print("  No silver slides found.")


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        test_single_slide(); return

    Path(SILVER_HDF5).mkdir(parents=True, exist_ok=True)
    gold_ids = set()
    for cls in DISEASE_CLASSES:
        d = Path(GOLD_HDF5) / cls
        if d.exists():
            gold_ids.update(h.stem for h in d.glob('*.h5'))

    print(f"\n{'='*65}\n  SILVER STANDARD EXTRACTION\n{'='*65}")
    print(f"  Stains: {', '.join(sorted(INCLUDE_STAINS))}")
    print(f"  Gold excluded: {len(gold_ids)}\n")

    all_tasks = []
    for cls in DISEASE_CLASSES:
        cls_tasks = []
        for stain in sorted(INCLUDE_STAINS):
            d = Path(DATASET_ROOT) / cls / stain
            if not d.exists(): continue
            cls_tasks.extend(
                (s, cls, stain) for s in sorted(d.glob('*.svs'))
                if s.stem not in gold_ids)
        random.shuffle(cls_tasks)
        cap = CLASS_CAPS.get(cls)
        if cap and len(cls_tasks) > cap:
            cls_tasks = cls_tasks[:cap]
        counts = {}
        for _, _, st in cls_tasks: counts[st] = counts.get(st, 0) + 1
        print(f"  {cls[:38]:<38}: {len(cls_tasks):>4} slides")
        for st, cnt in sorted(counts.items()): print(f"    {st:<20}: {cnt}")
        all_tasks.extend(cls_tasks)

    print(f"\n  Total: {len(all_tasks)}\n{'='*65}\n")
    completed = load_completed(RESUME_LOG)
    remaining = [(s, c, st) for s, c, st in all_tasks if s.stem not in completed]
    if completed:
        print(f"  Resuming: {len(completed)} done, {len(remaining)} remaining\n")

    log_exists = Path(LOG_FILE).exists()
    log_f = open(LOG_FILE, 'a', encoding='utf-8')
    if not log_exists:
        log_f.write('slide_id,disease_class,stain,status,n_patches,time_sec,note\n')

    global_patches, n_total = 0, len(remaining)
    for i, (svs_path, cls, stain) in enumerate(remaining):
        sid    = svs_path.stem
        out_h5 = Path(SILVER_HDF5) / cls / stain / f'{sid}.h5'
        t0     = time.time()
        print(f"  [{i+1:>4}/{n_total}] [{stain:<12}] {sid[:35]}",
              end=' ... ', flush=True)
        try:
            n, note = extract_slide(svs_path, out_h5, stain)
            el = time.time() - t0
            if n == 0:
                print(f'SKIPPED ({note}) | {el:.1f}s')
                log_f.write(f'{sid},{cls},{stain},SKIPPED,0,{el:.1f},{note}\n')
            else:
                print(f'{n} patches | {el:.1f}s')
                log_f.write(f'{sid},{cls},{stain},OK,{n},{el:.1f},\n')
                global_patches += n
            log_f.flush()
            mark_completed(RESUME_LOG, sid)
        except Exception as e:
            el = time.time() - t0
            import traceback; traceback.print_exc()
            print(f'FAILED — {str(e)[:50]}')
            log_f.write(f'{sid},{cls},{stain},FAILED,0,{el:.1f},{str(e)[:120]}\n')
            log_f.flush()

    log_f.close()
    print(f"\n  Done — {global_patches:,} patches\n  Output: {SILVER_HDF5}\n")


if __name__ == '__main__':
    main()