"""
Virchow2 Encoding — Silver Standard
======================================
Same as encode_virchow2.py but reads from silver HDF5 files
and writes embeddings under /embeddings/tissue/{scale}/

Usage:
    python encode_silver.py
"""

import time
import warnings
import numpy as np
from pathlib import Path

import torch
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from timm.layers import SwiGLUPacked
import h5py
from PIL import Image

warnings.filterwarnings('ignore')

SILVER_HDF5  = r"E:\kpmp_patches_silver"
RESUME_LOG   = r"E:\kpmp_patches_silver\encoded_slides.txt"
LOG_FILE     = r"E:\kpmp_patches_silver\encoding_log.csv"
BATCH_SIZE   = 64
DEVICE       = "cuda"

DISEASE_CLASSES = [
    "Acute_Interstitial_Nephritis",
    "Acute_Tubular_Injury",
    "Diabetic_Kidney_Disease",
    "Hypertensive_Kidney_Disease",
]


def load_virchow2():
    print("[*] Loading Virchow2...")
    model = timm.create_model(
        "hf-hub:paige-ai/Virchow2", pretrained=True,
        mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU
    )
    model = model.eval().to(DEVICE).half()
    transforms = create_transform(
        **resolve_data_config(model.pretrained_cfg, model=model))
    print(f"    Loaded — {sum(p.numel() for p in model.parameters())/1e6:.0f}M params")
    return model, transforms


def encode_batch(model, transforms, patches_np):
    tensors = []
    for patch in patches_np:
        img = Image.fromarray(patch.astype(np.uint8))
        tensors.append(transforms(img))
    batch = torch.stack(tensors).to(DEVICE).half()
    with torch.inference_mode():
        output = model(batch)
    cls_token    = output[:, 0]
    patch_tokens = output[:, 5:]
    embedding    = torch.cat([cls_token, patch_tokens.mean(1)], dim=-1)
    return embedding.float().cpu().numpy()


def load_completed(path):
    completed = set()
    if Path(path).exists():
        with open(path) as f:
            for line in f:
                completed.add(line.strip())
    return completed


def mark_completed(path, slide_id):
    with open(path, 'a') as f:
        f.write(slide_id + '\n')


def encode_slide(h5_path, model, transforms):
    total = 0
    with h5py.File(h5_path, 'a') as hf:
        if 'patches' not in hf:
            return 0

        hf.require_group('embeddings')

        for scale in ['10x', '40x']:
            img_path = f'patches/tissue/{scale}/images'
            cen_path = f'patches/tissue/{scale}/centroids'
            emb_path = f'embeddings/tissue/{scale}/vectors'

            if img_path not in hf:
                continue
            if emb_path in hf:
                total += len(hf[img_path])
                continue

            images    = hf[img_path][:]
            centroids = hf[cen_path][:]
            n = len(images)
            if n == 0:
                continue

            all_embs = []
            for i in range(0, n, BATCH_SIZE):
                embs = encode_batch(model, transforms, images[i:i+BATCH_SIZE])
                all_embs.append(embs)

            embeddings = np.concatenate(all_embs, axis=0)
            grp = hf.require_group(f'embeddings/tissue/{scale}')
            grp.create_dataset('vectors', data=embeddings.astype(np.float32),
                               compression='gzip', compression_opts=4)
            grp.create_dataset('centroids', data=centroids)
            total += n

    return total


def main():
    all_h5 = []
    for cls in DISEASE_CLASSES:
        cls_dir = Path(SILVER_HDF5) / cls
        if cls_dir.exists():
            # Scan stain subfolders: {class}/{stain}/*.h5
            for h5 in sorted(cls_dir.glob("**/*.h5")):
                all_h5.append((h5, cls))

    print(f"\n{'='*65}")
    print(f"  VIRCHOW2 ENCODING — SILVER STANDARD")
    print(f"{'='*65}")
    print(f"  Total slides: {len(all_h5)}")
    print(f"{'='*65}\n")

    if not all_h5:
        print("  No silver slides found. Run extract_silver.py first.")
        return

    model, transforms = load_virchow2()

    completed = load_completed(RESUME_LOG)
    remaining = [(h, c) for h, c in all_h5 if h.stem not in completed]

    if completed:
        print(f"  Resuming: {len(completed)} done, {len(remaining)} remaining\n")

    log_exists = Path(LOG_FILE).exists()
    log_f = open(LOG_FILE, 'a', encoding='utf-8')
    if not log_exists:
        log_f.write("slide_id,disease_class,status,total_patches,time_sec\n")

    total_patches = 0
    for i, (h5_path, cls) in enumerate(remaining):
        slide_id = h5_path.stem
        t0 = time.time()
        print(f"  [{i+1:>3}/{len(remaining)}] {slide_id[:45]}",
              end=' ... ', flush=True)
        try:
            n = encode_slide(h5_path, model, transforms)
            elapsed = time.time() - t0
            print(f"{n} patches | {elapsed:.1f}s")
            log_f.write(f"{slide_id},{cls},OK,{n},{elapsed:.1f}\n")
            log_f.flush()
            mark_completed(RESUME_LOG, slide_id)
            total_patches += n
        except Exception as e:
            elapsed = time.time() - t0
            print(f"FAILED — {str(e)[:60]}")
            log_f.write(f"{slide_id},{cls},FAILED,0,{elapsed:.1f}\n")
            log_f.flush()

    log_f.close()
    print(f"\n  Done — {total_patches:,} patches encoded")


if __name__ == '__main__':
    main()