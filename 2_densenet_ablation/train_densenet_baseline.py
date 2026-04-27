"""
DenseNet-121 Slide-Level Baseline — 1,152 slides, identical CV to TransMIL
===========================================================================
Fair ablation study companion to train_transmil_combined.py.

This script:
  1. Reuses load_all_records() and make_patient_folds() from
     train_transmil_combined.py — byte-for-byte identical fold splits
     (RANDOM_SEED = 42, patient-level stratified 5-fold CV, resolved-path
     dedup). Gold from E:\\kpmp_patches, Silver from E:\\kpmp_patches_silver.
  2. Loads raw uint8 patch images directly from the existing HDF5s.
     Gold     : patches/{glomerulus,tubule,vessel}/{10x,40x}/images
     Silver   : patches/tissue/{10x,40x}/images
     No re-extraction, no HDF5 modification.
  3. Two-stage DenseNet-121 transfer learning (ImageNet pretrained):
        Stage 1: classifier head only, LR 1e-3, 15 ep, patience 5, WD 5e-4
        Stage 2: unfreeze features.denseblock4 / transition3 / norm5 only,
                 LR 1e-4, 40 ep, patience 10, WD 5e-4
        Both stages: AdamW + cosine LR, inverse-frequency class weights,
        CrossEntropyLoss. Same knobs as TransMIL where applicable.
  4. Slide-level evaluation every epoch:
        forward all patches of a slide in mini-batches, mean softmax
        across patches, argmax → slide prediction, full prob vector used
        for AUC-ROC. Early stopping on slide-level balanced accuracy.
  5. Writes to E:\\kpmp_densenet_baseline\\:
        training_log.txt, cv_results.txt,
        cv_predictions.npy, cv_labels.npy, cv_probs.npy,
        fold_{n}_stage1_best.pt  (best Stage 1 checkpoint PER FOLD),
        fold_{n}_best.pt         (best Stage 2 checkpoint PER FOLD)

Notes on interpretation of the brief:
  * The brief listed "stage1_best.pt" (singular). That conflicts with the
    "inside each of the 5 CV folds" requirement — with one file, fold 5's
    Stage 1 would overwrite fold 1's. This script writes one Stage 1
    checkpoint per fold using the same fold_{n}_* naming convention used
    by TransMIL. Change STAGE1_CKPT_TEMPLATE below if you want a single
    shared file instead.
  * Patches are resized to 224x224 (bilinear, no antialias on GPU) before
    DenseNet forward pass — matches the resolution of the ImageNet
    pretraining so transfer works as intended. Done on-GPU from uint8
    so host->GPU bandwidth stays low.

Usage:
    python train_densenet_baseline.py
"""

from __future__ import annotations
import os, time, random, warnings, copy
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import h5py
from sklearn.metrics import (classification_report, confusion_matrix,
                              balanced_accuracy_score, roc_auc_score)
from sklearn.preprocessing import label_binarize
import torchvision.models as tvm

warnings.filterwarnings("ignore")

# ── Reuse fold logic from the TransMIL script for identical splits ────
# (importing also re-applies the same seeds — RANDOM_SEED = 42)
from train_transmil_combined import (
    load_all_records,
    make_patient_folds,
    print_fold_sanity,
    CLASS_TO_IDX,
    IDX_TO_SHORT,
    DISEASE_CLASSES,
    N_CLASSES,
    N_FOLDS,
    RANDOM_SEED,
)

# ── CONFIG ──────────────────────────────────────────────
# SMOKE_TEST = True  => 1 epoch per stage, fold 1 only, separate output dir.
# SMOKE_TEST = False => full 5-fold CV, 15 + 40 epochs per fold.
# Always do a smoke run first after any config change; set to False only
# when the smoke output looks healthy end-to-end.
SMOKE_TEST     = False

OUTPUT_DIR     = r"E:\kpmp_densenet_baseline"
SMOKE_OUTPUT_DIR = OUTPUT_DIR + "_smoke"
DEVICE         = "cuda"

# Stage 1 — head only
S1_EPOCHS      = 15
S1_LR          = 1e-3
S1_PATIENCE    = 5

# Stage 2 — unfreeze top three blocks + head
S2_EPOCHS      = 40
S2_LR          = 1e-4
S2_PATIENCE    = 10
S2_UNFREEZE_PREFIXES = (
    "features.denseblock4",
    "features.transition3",
    "features.norm5",
    "classifier",
)

WEIGHT_DECAY   = 5e-4
PATCH_BATCH    = 64             # patches per forward pass
SLIDE_WORKERS  = 6              # DataLoader num_workers for slide-level loader
PROGRESS_EVERY = 50             # print progress every N slides in train/eval

# I/O-throughput cap: random-subsample this many patches per slide at
# training time (per epoch => stochastic augmentation). Set to 0 to use
# every patch. Validation always uses all patches (slide-level soft vote
# must see the whole slide to be comparable to TransMIL).
MAX_TRAIN_PATCHES_PER_SLIDE = 128

# Preprocessing: center-crop this many pixels from the 512x512 patch,
# then bilinear-resize to INPUT_RES (224). This preserves native tissue
# resolution better than a direct 512 -> 224 resize (2.3x shrink).
# Set to 0 to disable the crop (patch goes straight to interpolate).
CENTER_CROP_BEFORE_RESIZE = 256
INPUT_RES      = 224            # DenseNet pretrain res
IMAGENET_MEAN  = (0.485, 0.456, 0.406)
IMAGENET_STD   = (0.229, 0.224, 0.225)

# Fair-ablation guard: when True, silver slides are kept only if their HDF5
# has an /embeddings group (i.e., they were encoded by Virchow2 and therefore
# seen by the TransMIL combined model). Set False to train on every silver
# HDF5 on disk, which will NOT be directly comparable to TransMIL.
MATCH_TRANSMIL_EMBEDDED_SET = True

STAGE1_CKPT_TEMPLATE = "fold_{fold}_stage1_best.pt"
STAGE2_CKPT_TEMPLATE = "fold_{fold}_best.pt"

# Reseed (import already did, but be explicit)
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)


# ── HDF5 patch loading ──────────────────────────────────
def load_all_patches_from_h5(h5_path: Path, source: str) -> np.ndarray:
    """Return all patches for a slide as (N, H, W, 3) uint8.
    Gold   : concatenates patches/{glomerulus,tubule,vessel}/{10x,40x}/images
    Silver : concatenates patches/tissue/{10x,40x}/images
    Returns empty array if the file has no patches.
    """
    bags: list[np.ndarray] = []
    try:
        with h5py.File(h5_path, "r") as hf:
            if "patches" not in hf:
                return np.empty((0, 512, 512, 3), dtype=np.uint8)
            pg = hf["patches"]
            if source == "gold":
                for ftu in pg.keys():
                    ftu_g = pg[ftu]
                    for scale in ftu_g.keys():
                        sg = ftu_g[scale]
                        if "images" in sg:
                            bags.append(sg["images"][:])
            else:  # silver
                if "tissue" in pg:
                    tg = pg["tissue"]
                    for scale in tg.keys():
                        sg = tg[scale]
                        if "images" in sg:
                            bags.append(sg["images"][:])
    except Exception:
        return np.empty((0, 512, 512, 3), dtype=np.uint8)
    if not bags:
        return np.empty((0, 512, 512, 3), dtype=np.uint8)
    return np.concatenate(bags, axis=0)


def _has_embeddings_group(h5_path: Path) -> bool:
    """True iff the HDF5 has an /embeddings group (Virchow2-encoded)."""
    try:
        with h5py.File(h5_path, "r") as hf:
            return "embeddings" in hf
    except Exception:
        return False


def filter_to_transmil_set(records):
    """Drop silver records whose HDF5 has no /embeddings group.
    Gold records are always kept (TransMIL trains on all of them).
    Returns (filtered_records, new_gold_count, new_silver_count, n_dropped).
    """
    kept, dropped = [], 0
    for r in records:
        h5_path, label, sid, source, pid = r
        if source == "gold":
            kept.append(r); continue
        if _has_embeddings_group(h5_path):
            kept.append(r)
        else:
            dropped += 1
    gc = sum(1 for r in kept if r[3] == "gold")
    sc = sum(1 for r in kept if r[3] == "silver")
    return kept, gc, sc, dropped


class SlideDataset(Dataset):
    """One slide -> all its patches as a uint8 tensor (N, H, W, 3).
    If train_mode=True and MAX_TRAIN_PATCHES_PER_SLIDE > 0, a random subset
    of at most MAX_TRAIN_PATCHES_PER_SLIDE patches is returned (sampled
    per __getitem__ call -> different subset each epoch).
    """
    def __init__(self, records, train_mode: bool = False):
        self.records = records
        self.train_mode = train_mode

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        h5_path, label, slide_id, source, pid = self.records[idx]
        patches = load_all_patches_from_h5(h5_path, source)
        if (self.train_mode
                and MAX_TRAIN_PATCHES_PER_SLIDE > 0
                and patches.shape[0] > MAX_TRAIN_PATCHES_PER_SLIDE):
            sel = np.random.choice(patches.shape[0],
                                    size=MAX_TRAIN_PATCHES_PER_SLIDE,
                                    replace=False)
            patches = patches[sel]
        return torch.from_numpy(patches), int(label), slide_id


def collate_one_slide(batch):
    # batch_size=1 by design — one slide per iteration
    patches_t, label, sid = batch[0]
    return patches_t, label, sid


# ── GPU-side preprocessing (uint8 HWC -> float CHW@224, normalized) ─
def _normalization_buffers(device):
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std  = torch.tensor(IMAGENET_STD,  device=device).view(1, 3, 1, 1)
    return mean, std


def preprocess_batch(patches_hwc_u8: torch.Tensor,
                     device, mean_buf, std_buf):
    """(B, H, W, 3) uint8 -> (B, 3, 224, 224) float, ImageNet-normalized.
    Pipeline: HWC u8 -> CHW float [0,1] -> (optional) center-crop CCB ->
    bilinear resize to INPUT_RES -> ImageNet mean/std normalize.
    """
    x = patches_hwc_u8.to(device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)  # (B, 3, H, W)
    # Center-crop to preserve native resolution before downsampling.
    if (CENTER_CROP_BEFORE_RESIZE > 0
            and x.shape[-1] > CENTER_CROP_BEFORE_RESIZE
            and x.shape[-2] > CENTER_CROP_BEFORE_RESIZE):
        h, w = x.shape[-2], x.shape[-1]
        cy, cx = h // 2, w // 2
        half = CENTER_CROP_BEFORE_RESIZE // 2
        x = x[..., cy - half:cy + half, cx - half:cx + half]
    # Resize to ImageNet pretrain resolution.
    if x.shape[-1] != INPUT_RES or x.shape[-2] != INPUT_RES:
        x = F.interpolate(x, size=INPUT_RES, mode="bilinear",
                          align_corners=False)
    x = (x - mean_buf) / std_buf
    return x


# ── MODEL ───────────────────────────────────────────────
def build_densenet(num_classes: int = N_CLASSES) -> nn.Module:
    model = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def freeze_all_but_classifier(model: nn.Module) -> None:
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("classifier")


def unfreeze_top_blocks(model: nn.Module, prefixes=S2_UNFREEZE_PREFIXES) -> None:
    for name, p in model.named_parameters():
        p.requires_grad = any(name.startswith(pref) for pref in prefixes)


def count_trainable(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    return trainable, total


# ── CLASS WEIGHTS (slide-level, like TransMIL) ──────────
def compute_class_weights(train_recs, device) -> torch.Tensor:
    counts = np.bincount([r[1] for r in train_recs],
                          minlength=N_CLASSES).astype(float)
    w = 1.0 / (counts + 1e-8)
    w = w / w.sum() * N_CLASSES
    return torch.tensor(w, dtype=torch.float32, device=device)


# ── TRAIN / EVAL ────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion,
                device, mean_buf, std_buf) -> tuple[float, int]:
    """
    Patch-level supervised training. For each slide in the loader:
      - shuffle its patches
      - split into PATCH_BATCH mini-batches
      - standard CE loss with class weights
      - optimizer.step() per mini-batch (Adam handles correlated batches OK)
    Returns (mean loss per patch, patches seen).
    """
    model.train()
    total_loss, n = 0.0, 0
    n_slides = len(loader.dataset)
    t_start = time.time()
    for slide_idx, (patches_u8, label, sid) in enumerate(loader):
        if (slide_idx + 1) % PROGRESS_EVERY == 0:
            elapsed = time.time() - t_start
            rate = (slide_idx + 1) / max(elapsed, 1e-6)
            eta = (n_slides - slide_idx - 1) / max(rate, 1e-6)
            print(f"    train: slide {slide_idx+1}/{n_slides}  "
                  f"({rate:.2f} slides/s, eta {eta/60:.1f} min)",
                  flush=True)
        if patches_u8.numel() == 0:
            continue
        # Shuffle patches within the slide
        perm = torch.randperm(patches_u8.shape[0])
        patches_u8 = patches_u8[perm]
        y_full = torch.full((patches_u8.shape[0],), label,
                             dtype=torch.long, device=device)
        for i in range(0, patches_u8.shape[0], PATCH_BATCH):
            x = preprocess_batch(patches_u8[i:i + PATCH_BATCH],
                                  device, mean_buf, std_buf)
            y = y_full[i:i + x.shape[0]]
            logits = model(x)
            loss = criterion(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.shape[0]
            n         += x.shape[0]
    return total_loss / max(n, 1), n


@torch.inference_mode()
def eval_slides(model, loader, device, mean_buf, std_buf):
    """Slide-level evaluation: mean softmax across all patches of a slide."""
    model.eval()
    slide_preds, slide_labels, slide_probs = [], [], []
    n_slides = len(loader.dataset)
    t_start = time.time()
    for slide_idx, (patches_u8, label, sid) in enumerate(loader):
        if (slide_idx + 1) % PROGRESS_EVERY == 0:
            elapsed = time.time() - t_start
            rate = (slide_idx + 1) / max(elapsed, 1e-6)
            print(f"    eval:  slide {slide_idx+1}/{n_slides}  "
                  f"({rate:.2f} slides/s)", flush=True)
        if patches_u8.numel() == 0:
            neutral = np.ones(N_CLASSES) / N_CLASSES
            slide_probs.append(neutral)
            slide_preds.append(int(np.argmax(neutral)))
            slide_labels.append(int(label))
            continue
        probs_chunks = []
        for i in range(0, patches_u8.shape[0], PATCH_BATCH):
            x = preprocess_batch(patches_u8[i:i + PATCH_BATCH],
                                  device, mean_buf, std_buf)
            probs_chunks.append(F.softmax(model(x), dim=1).cpu().numpy())
        slide_p = np.concatenate(probs_chunks, axis=0).mean(axis=0)
        slide_probs.append(slide_p)
        slide_preds.append(int(np.argmax(slide_p)))
        slide_labels.append(int(label))
    return (np.array(slide_preds),
            np.array(slide_labels),
            np.stack(slide_probs))


# ── ONE STAGE OF TRAINING WITHIN A FOLD ─────────────────
def run_stage(stage_name, fold, model, train_loader, val_loader,
              class_w, epochs, lr, patience, ckpt_path,
              device, mean_buf, std_buf, log):
    criterion = nn.CrossEntropyLoss(weight=class_w)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs)

    tr, tot = count_trainable(model)
    log(f"  [{stage_name}] trainable params: {tr:,} / {tot:,} "
        f"({100.0 * tr / tot:.2f}%)")

    best_bal = 0.0
    best_state = None
    patience_ctr = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, n_patches = train_epoch(
            model, train_loader, optimizer, criterion,
            device, mean_buf, std_buf)
        preds, labels, _ = eval_slides(
            model, val_loader, device, mean_buf, std_buf)
        val_bal = balanced_accuracy_score(labels, preds)
        val_acc = float((preds == labels).mean())
        scheduler.step()

        log(f"  [{stage_name}] Ep {epoch:>3}/{epochs} | "
            f"patches {n_patches:>6} | "
            f"tr_loss {tr_loss:.4f} | "
            f"val_acc {val_acc:.3f} | "
            f"bal_acc {val_bal:.3f} | "
            f"{time.time() - t0:.1f}s")

        if val_bal > best_bal:
            best_bal = val_bal
            best_state = {k: v.detach().cpu().clone()
                           for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                log(f"  [{stage_name}] Early stop at ep {epoch} "
                    f"(best bal_acc={best_bal:.4f})")
                break

    if best_state is None:
        # Should only happen if epochs=0 — still save final state for safety
        best_state = {k: v.detach().cpu().clone()
                       for k, v in model.state_dict().items()}
    torch.save(best_state, ckpt_path)
    model.load_state_dict(best_state)
    return best_bal


# ── MAIN ────────────────────────────────────────────────
def main():
    # Resolve SMOKE_TEST overrides up front so the banner reflects reality.
    effective_out_dir = SMOKE_OUTPUT_DIR if SMOKE_TEST else OUTPUT_DIR
    effective_s1_epochs = 1 if SMOKE_TEST else S1_EPOCHS
    effective_s2_epochs = 1 if SMOKE_TEST else S2_EPOCHS
    effective_s1_patience = max(1, 1 if SMOKE_TEST else S1_PATIENCE)
    effective_s2_patience = max(1, 1 if SMOKE_TEST else S2_PATIENCE)

    out_dir = Path(effective_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "training_log.txt"
    log_f    = open(log_path, "w", encoding="utf-8")

    def log(line: str = ""):
        print(line)
        log_f.write(line + "\n")
        log_f.flush()

    device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
    mean_buf, std_buf = _normalization_buffers(device)

    # ── Records + sanity ──
    records, gold_count, silver_count = load_all_records()

    if MATCH_TRANSMIL_EMBEDDED_SET:
        log(f"  Filtering silver to TransMIL-embedded set "
            f"(HDF5 with /embeddings group)...")
        before = len(records)
        records, gold_count, silver_count, dropped = filter_to_transmil_set(
            records)
        log(f"    dropped {dropped} silver slides lacking /embeddings "
            f"({before} -> {len(records)})")

    labels_arr  = np.array([r[1] for r in records])
    unique_pids = set(r[4] for r in records)

    mode_label = "SMOKE TEST (1 fold, 1+1 epochs)" if SMOKE_TEST else "FULL RUN"
    header = [
        f"\n{'='*65}",
        f"  DENSENET-121 SLIDE-LEVEL BASELINE (matches TransMIL CV)",
        f"  MODE             : {mode_label}",
        f"{'='*65}",
        f"  Gold slides      : {gold_count}",
        f"  Silver slides    : {silver_count}",
        f"  Total slides     : {len(records)}",
        f"  Unique patients  : {len(unique_pids)}",
        f"  Output dir       : {effective_out_dir}",
        f"  Device           : {device}",
        f"  Dedup strategy   : resolved absolute file path",
        f"  Split strategy   : patient-level stratified {N_FOLDS}-fold CV "
        f"(seed {RANDOM_SEED})",
        f"  Preprocess       : center-crop {CENTER_CROP_BEFORE_RESIZE} -> "
        f"resize {INPUT_RES} -> ImageNet norm",
        f"  Train patch cap  : {MAX_TRAIN_PATCHES_PER_SLIDE} per slide/epoch "
        f"(0 = use all)",
        f"",
    ]
    for line in header:
        log(line)

    for cls, idx in CLASS_TO_IDX.items():
        n_slides   = int((labels_arr == idx).sum())
        n_patients = len({r[4] for r in records if r[1] == idx})
        log(f"    {cls[:40]:<40}: {n_slides:>4} slides, "
            f"{n_patients:>4} patients")

    log(f"\n  Stage 1: head only | {effective_s1_epochs} ep | "
        f"patience {effective_s1_patience} | LR {S1_LR} | WD {WEIGHT_DECAY}")
    log(f"  Stage 2: top-3 blocks unfrozen | {effective_s2_epochs} ep "
        f"| patience {effective_s2_patience} | LR {S2_LR} | WD {WEIGHT_DECAY}")
    log(f"{'='*65}\n")

    # ── Identical folds to TransMIL ──
    folds, _ = make_patient_folds(records, N_FOLDS)

    cv_results      = []
    fold_preds_all  = np.zeros(len(records), dtype=int)
    fold_labels_all = labels_arr.copy()
    fold_probs_all  = np.zeros((len(records), N_CLASSES))

    for fold, (train_idx, val_idx,
               train_pids, val_pids) in enumerate(folds):
        train_recs = [records[i] for i in train_idx]
        val_recs   = [records[i] for i in val_idx]

        # Identical sanity report format to TransMIL's
        print_fold_sanity(fold + 1, N_FOLDS,
                          train_recs, val_recs,
                          train_pids, val_pids,
                          log_f=log_f)

        train_loader = DataLoader(
            SlideDataset(train_recs, train_mode=True),
            batch_size=1, shuffle=True,
            collate_fn=collate_one_slide,
            num_workers=SLIDE_WORKERS,
            persistent_workers=(SLIDE_WORKERS > 0))
        val_loader = DataLoader(
            SlideDataset(val_recs, train_mode=False),
            batch_size=1, shuffle=False,
            collate_fn=collate_one_slide,
            num_workers=SLIDE_WORKERS,
            persistent_workers=(SLIDE_WORKERS > 0))

        # Fresh model per fold (same as TransMIL)
        model = build_densenet(N_CLASSES).to(device)
        class_w = compute_class_weights(train_recs, device)

        # ── STAGE 1 — head only ──
        freeze_all_but_classifier(model)
        ckpt_s1 = out_dir / STAGE1_CKPT_TEMPLATE.format(fold=fold + 1)
        best_s1 = run_stage(
            "Stage1", fold + 1, model, train_loader, val_loader,
            class_w, effective_s1_epochs, S1_LR, effective_s1_patience,
            ckpt_s1, device, mean_buf, std_buf, log)
        log(f"  Fold {fold+1} Stage 1 best balanced accuracy : {best_s1:.4f}")

        # ── STAGE 2 — unfreeze top blocks, continue from Stage 1 best ──
        unfreeze_top_blocks(model)
        ckpt_s2 = out_dir / STAGE2_CKPT_TEMPLATE.format(fold=fold + 1)
        best_s2 = run_stage(
            "Stage2", fold + 1, model, train_loader, val_loader,
            class_w, effective_s2_epochs, S2_LR, effective_s2_patience,
            ckpt_s2, device, mean_buf, std_buf, log)

        # Final eval with best Stage 2 weights
        preds, labels, probs = eval_slides(
            model, val_loader, device, mean_buf, std_buf)
        final_bal = balanced_accuracy_score(labels, preds)

        for i, vi in enumerate(val_idx):
            fold_preds_all[vi] = preds[i]
            fold_probs_all[vi] = probs[i]

        cv_results.append({
            "fold"            : fold + 1,
            "bal_acc"         : final_bal,
            "stage1_bal_acc"  : best_s1,
            "n_val_slides"    : len(val_recs),
            "n_val_patients"  : len(val_pids),
        })

        fold_summary = (
            f"\n  Fold {fold+1} FINAL (Stage 2) balanced accuracy : "
            f"{final_bal:.4f}\n" +
            classification_report(
                labels, preds,
                target_names=["AIN", "ATI", "DKD", "HTN"],
                zero_division=0))
        log(fold_summary)

        # Free GPU memory between folds
        del model
        torch.cuda.empty_cache()

        if SMOKE_TEST:
            log("\n  SMOKE_TEST=True -> stopping after fold 1.")
            break

    # ── Aggregate CV results ──
    mean_bal = float(np.mean([r["bal_acc"] for r in cv_results]))
    std_bal  = float(np.std([r["bal_acc"]  for r in cv_results]))

    final = [
        f"\n{'='*65}",
        f"  DENSENET-121 CV RESULTS (patient-level, matches TransMIL split)",
        f"{'='*65}",
    ]
    for r in cv_results:
        final.append(
            f"  Fold {r['fold']}: Stage1 {r['stage1_bal_acc']:.4f}  ->  "
            f"Final {r['bal_acc']:.4f}  "
            f"({r['n_val_slides']} slides, {r['n_val_patients']} patients)")
    final.append(f"\n  Mean balanced accuracy : {mean_bal:.4f} ± {std_bal:.4f}")

    final.append(f"\n  Overall Confusion Matrix:")
    cm        = confusion_matrix(fold_labels_all, fold_preds_all)
    cls_short = ["AIN", "ATI", "DKD", "HTN"]
    final.append("  " + "".join(f"  {c:>5}" for c in [""] + cls_short))
    for i, row in enumerate(cm):
        final.append("  " + f"{cls_short[i]:>5}" +
                     "".join(f"  {v:>5}" for v in row))

    final.append(f"\n  Overall Classification Report:")
    final.append(classification_report(
        fold_labels_all, fold_preds_all,
        target_names=cls_short, zero_division=0))

    try:
        y_bin = label_binarize(fold_labels_all,
                               classes=list(range(N_CLASSES)))
        auc   = roc_auc_score(y_bin, fold_probs_all,
                              multi_class="ovr", average="macro")
        final.append(f"  Macro AUC-ROC : {auc:.4f}")
    except Exception as e:
        final.append(f"  Macro AUC-ROC : (skipped — {e})")

    final.append(f"\n{'='*65}")
    for line in final:
        log(line)

    np.save(out_dir / "cv_predictions.npy", fold_preds_all)
    np.save(out_dir / "cv_labels.npy",      fold_labels_all)
    np.save(out_dir / "cv_probs.npy",       fold_probs_all)

    with open(out_dir / "cv_results.txt", "w", encoding="utf-8") as f:
        f.write(f"Model           : DenseNet-121 (ImageNet pretrained)\n")
        f.write(f"Eval strategy   : slide-level mean softmax over all patches\n")
        f.write(f"Split strategy  : patient-level stratified {N_FOLDS}-fold CV\n")
        f.write(f"Random seed     : {RANDOM_SEED}\n")
        f.write(f"Dedup strategy  : resolved absolute file path\n")
        f.write(f"Unique patients : {len(unique_pids)}\n")
        f.write(f"Gold slides     : {gold_count}\n")
        f.write(f"Silver slides   : {silver_count}\n")
        f.write(f"Total slides    : {len(records)}\n\n")
        f.write(f"Mean balanced accuracy: {mean_bal:.4f} +/- {std_bal:.4f}\n")
        for r in cv_results:
            f.write(f"Fold {r['fold']}: Stage1 {r['stage1_bal_acc']:.4f} -> "
                    f"Final {r['bal_acc']:.4f} "
                    f"({r['n_val_slides']} slides, "
                    f"{r['n_val_patients']} patients)\n")

    log_f.close()
    print(f"  Full log saved to: {log_path}")
    print(f"  Results saved to : {OUTPUT_DIR}\n")


if __name__ == "__main__":
    main()
