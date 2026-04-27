"""
TransMIL Combined Training — Gold + Silver Standard
=====================================================
Patient-level stratified K-Fold to prevent data leakage.
All slides from one participant stay in the same fold.

Deduplication: by resolved absolute file path (catches filesystem
scanning duplicates without dropping legitimate multi-section slides
such as FRZ_1of2 and FRZ_2of2 from the same patient).

Fold validation: per-fold sanity report with patient/slide counts
per class, and set-intersection assertions to prove zero leakage.

Classes:
    0 - Acute_Interstitial_Nephritis  (AIN)
    1 - Acute_Tubular_Injury          (ATI)
    2 - Diabetic_Kidney_Disease       (DKD)
    3 - Hypertensive_Kidney_Disease   (HTN)

Usage:
    python train_transmil_combined.py
"""

import os, time, random, re, warnings
import numpy as np
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import h5py
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                              balanced_accuracy_score, roc_auc_score)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings('ignore')

# ── CONFIG ──────────────────────────────────────────────
GOLD_ROOT    = r"E:\kpmp_patches"
SILVER_ROOT  = r"E:\kpmp_patches_silver"
OUTPUT_DIR   = r"E:\kpmp_transmil_combined"
RANDOM_SEED  = 42
DEVICE       = "cuda"

INPUT_DIM    = 2560
HIDDEN_DIM   = 512
N_CLASSES    = 4
N_HEADS      = 8
N_LAYERS     = 2
DROPOUT      = 0.1

N_FOLDS      = 5
EPOCHS       = 50
LR           = 1e-4
WEIGHT_DECAY = 1e-5
PATIENCE     = 10
BATCH_SIZE   = 1

DISEASE_CLASSES = [
    "Acute_Interstitial_Nephritis",
    "Acute_Tubular_Injury",
    "Diabetic_Kidney_Disease",
    "Hypertensive_Kidney_Disease",
]
CLASS_TO_IDX  = {c: i for i, c in enumerate(DISEASE_CLASSES)}
IDX_TO_SHORT  = {0: 'AIN', 1: 'ATI', 2: 'DKD', 3: 'HTN'}
EXCLUDED_DIRS = {'test', 'qc'}

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)


# ── PATIENT ID EXTRACTION ────────────────────────────────
def get_patient_id(stem):
    """
    Extract 6-digit participant ID from KPMP filename.
    Format: {UUID}_S-{YEAR}-{PID}_{STAIN} or S-{YEAR}-{PID}
    Falls back to full stem if pattern not found.
    """
    m = re.search(r'S-\d{4}-(\d+)', stem)
    return m.group(1) if m else stem


# ── MODEL ────────────────────────────────────────────────
class TransformerAttention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        self.attn     = nn.MultiheadAttention(dim, heads, dropout=dropout,
                                               batch_first=True)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x):
        out, _ = self.attn(x, x, x)
        return self.out_drop(out)


class TransMILBlock(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = TransformerAttention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff    = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 4, dim), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class TransMIL(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM),
            nn.LayerNorm(HIDDEN_DIM),
            nn.Dropout(DROPOUT))
        self.cls_token  = nn.Parameter(torch.randn(1, 1, HIDDEN_DIM))
        self.pos_drop   = nn.Dropout(DROPOUT)
        self.layers     = nn.ModuleList([
            TransMILBlock(HIDDEN_DIM, N_HEADS, DROPOUT)
            for _ in range(N_LAYERS)])
        self.norm       = nn.LayerNorm(HIDDEN_DIM)
        self.attn_pool  = nn.Sequential(
            nn.Linear(HIDDEN_DIM, 128), nn.Tanh(), nn.Linear(128, 1))
        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM // 2, N_CLASSES))

    def forward(self, x, return_attention=False):
        B, N, _ = x.shape
        h        = self.pos_drop(self.projection(x))
        cls      = self.cls_token.expand(B, -1, -1)
        h        = torch.cat([cls, h], dim=1)
        for layer in self.layers:
            h = layer(h)
        h         = self.norm(h)
        patch_h   = h[:, 1:, :]
        attn_w    = torch.softmax(self.attn_pool(patch_h), dim=1)
        slide_emb = (attn_w * patch_h).sum(dim=1)
        logits    = self.classifier(slide_emb)
        if return_attention:
            return logits, attn_w.squeeze(-1)
        return logits


# ── DATASET ──────────────────────────────────────────────
def load_embeddings_from_h5(h5_path, source):
    """Load all embedding vectors from a slide HDF5."""
    embeddings = []
    with h5py.File(h5_path, 'r') as hf:
        if 'embeddings' not in hf:
            return None
        emb_group = hf['embeddings']
        if source == 'gold':
            for ftu in emb_group.keys():
                for scale in emb_group[ftu].keys():
                    key = f'{ftu}/{scale}/vectors'
                    if key in emb_group:
                        embeddings.append(emb_group[key][:])
        else:
            if 'tissue' in emb_group:
                for scale in emb_group['tissue'].keys():
                    key = f'tissue/{scale}/vectors'
                    if key in emb_group:
                        embeddings.append(emb_group[key][:])
    if not embeddings:
        return None
    return np.concatenate(embeddings, axis=0).astype(np.float32)


class KPMPCombinedDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        h5_path, label, slide_id, source, pid = self.records[idx]
        emb = load_embeddings_from_h5(h5_path, source)
        if emb is None or len(emb) == 0:
            emb = np.zeros((1, INPUT_DIM), dtype=np.float32)
        return torch.from_numpy(emb), label, slide_id


def collate_bags(batch):
    bags, labels, slide_ids = zip(*batch)
    return list(bags), torch.tensor(labels), list(slide_ids)


# ── HELPERS ──────────────────────────────────────────────
def compute_class_weights(labels):
    counts  = np.bincount(labels, minlength=N_CLASSES).astype(float)
    weights = 1.0 / (counts + 1e-8)
    weights = weights / weights.sum() * N_CLASSES
    return torch.tensor(weights, dtype=torch.float32).to(DEVICE)


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for bags, labels, _ in loader:
        optimizer.zero_grad()
        for bag, label in zip(bags, labels):
            bag    = bag.unsqueeze(0).to(DEVICE)
            label  = label.unsqueeze(0).to(DEVICE)
            logits = model(bag)
            loss   = criterion(logits, label)
            loss.backward()
            total_loss += loss.item()
            correct    += (logits.argmax(1) == label).sum().item()
            total      += 1
        optimizer.step()
    return total_loss / total, correct / total


@torch.inference_mode()
def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []
    for bags, labels, _ in loader:
        for bag, label in zip(bags, labels):
            bag    = bag.unsqueeze(0).to(DEVICE)
            label  = label.unsqueeze(0).to(DEVICE)
            logits = model(bag)
            total_loss += criterion(logits, label).item()
            all_preds.append(logits.argmax(1).item())
            all_labels.append(label.item())
            all_probs.append(F.softmax(logits, dim=1).cpu().numpy()[0])
    n       = len(all_labels)
    bal_acc = balanced_accuracy_score(all_labels, all_preds)
    acc     = sum(p == l for p, l in zip(all_preds, all_labels)) / n
    return (total_loss / n, acc, bal_acc,
            np.array(all_preds), np.array(all_labels), np.array(all_probs))


# ── RECORD LOADING ───────────────────────────────────────
def load_all_records():
    """
    Load all slide records.

    Deduplication by resolved absolute file path — catches filesystem
    scanning duplicates (same file found multiple times) without
    dropping legitimate multi-section slides (FRZ_1of2, FRZ_2of2)
    which have different paths and should both be included.
    """
    seen_paths = set()
    records    = []
    gold_count = 0
    silver_count = 0
    dup_count  = 0

    # Gold Standard
    for cls in DISEASE_CLASSES:
        cls_dir = Path(GOLD_ROOT) / cls
        if not cls_dir.exists():
            continue
        for h5 in sorted(cls_dir.glob('*.h5')):
            resolved = h5.resolve()
            if resolved in seen_paths:
                dup_count += 1
                continue
            seen_paths.add(resolved)
            pid = get_patient_id(h5.stem)
            records.append((h5, CLASS_TO_IDX[cls], h5.stem, 'gold', pid))
            gold_count += 1

    # Silver Standard
    for cls in DISEASE_CLASSES:
        cls_dir = Path(SILVER_ROOT) / cls
        if not cls_dir.exists():
            continue
        for stain_dir in sorted(cls_dir.iterdir()):
            if not stain_dir.is_dir() or stain_dir.name in EXCLUDED_DIRS:
                continue
            for h5 in sorted(stain_dir.glob('*.h5')):
                resolved = h5.resolve()
                if resolved in seen_paths:
                    dup_count += 1
                    continue
                seen_paths.add(resolved)
                pid = get_patient_id(h5.stem)
                records.append((h5, CLASS_TO_IDX[cls], h5.stem,
                                'silver', pid))
                silver_count += 1

    if dup_count:
        print(f"  [Dedup] Removed {dup_count} duplicate file paths")

    return records, gold_count, silver_count


# ── PATIENT-LEVEL FOLD CREATION ──────────────────────────
def make_patient_folds(records, n_folds):
    """
    Build folds at patient level.

    Each patient's majority class (across their slides) is used as the
    stratification label, ensuring each fold has similar class proportions
    by patient — not by slide count.

    Returns list of (train_indices, val_indices) into records.
    """
    pid_to_indices = defaultdict(list)
    for i, rec in enumerate(records):
        pid_to_indices[rec[4]].append(i)

    pids   = sorted(pid_to_indices.keys())
    labels = []
    for pid in pids:
        cls_counts = defaultdict(int)
        for i in pid_to_indices[pid]:
            cls_counts[records[i][1]] += 1
        labels.append(max(cls_counts, key=cls_counts.get))

    pids_arr   = np.array(pids)
    labels_arr = np.array(labels)

    skf   = StratifiedKFold(n_splits=n_folds, shuffle=True,
                             random_state=RANDOM_SEED)
    folds = []
    for train_pid_idx, val_pid_idx in skf.split(pids_arr, labels_arr):
        train_pids = set(pids_arr[train_pid_idx])
        val_pids   = set(pids_arr[val_pid_idx])
        train_idx  = [i for i, r in enumerate(records) if r[4] in train_pids]
        val_idx    = [i for i, r in enumerate(records) if r[4] in val_pids]
        folds.append((train_idx, val_idx, train_pids, val_pids))

    return folds, labels_arr


# ── FOLD SANITY REPORT ───────────────────────────────────
def print_fold_sanity(fold_num, n_folds, train_recs, val_recs,
                      train_pids, val_pids, log_f=None):
    """
    Print (and optionally log) a full sanity report for one fold.

    Checks:
      - Zero patient overlap between train and val (assertion + set proof)
      - Patient counts per class per fold
      - Slide counts per class per fold
    """
    lines = []
    lines.append(f"\n  {'─'*61}")
    lines.append(f"  FOLD {fold_num}/{n_folds} — SANITY REPORT")
    lines.append(f"  {'─'*61}")

    # ── Overlap check ──
    overlap = train_pids & val_pids
    assert len(overlap) == 0, \
        f"DATA LEAKAGE: {len(overlap)} patients in both train and val: {overlap}"
    lines.append(f"  set(train_pids) ∩ set(val_pids) = ∅  ✓  (no leakage)")

    # ── Patient counts ──
    lines.append(f"\n  {'':30} {'Train':>8} {'Val':>8} {'Total':>8}")
    lines.append(f"  {'─'*58}")

    # Overall
    lines.append(
        f"  {'Patients (total)':<30} {len(train_pids):>8} "
        f"{len(val_pids):>8} {len(train_pids)+len(val_pids):>8}")
    lines.append(
        f"  {'Slides (total)':<30} {len(train_recs):>8} "
        f"{len(val_recs):>8} {len(train_recs)+len(val_recs):>8}")

    lines.append(f"\n  — Patients per class —")
    for cls_idx in range(N_CLASSES):
        short = IDX_TO_SHORT[cls_idx]
        tr_p  = len({r[4] for r in train_recs if r[1] == cls_idx})
        va_p  = len({r[4] for r in val_recs   if r[1] == cls_idx})
        lines.append(
            f"  {short:<30} {tr_p:>8} {va_p:>8} {tr_p+va_p:>8}")

    lines.append(f"\n  — Slides per class —")
    for cls_idx in range(N_CLASSES):
        short = IDX_TO_SHORT[cls_idx]
        tr_s  = sum(1 for r in train_recs if r[1] == cls_idx)
        va_s  = sum(1 for r in val_recs   if r[1] == cls_idx)
        lines.append(
            f"  {short:<30} {tr_s:>8} {va_s:>8} {tr_s+va_s:>8}")

    lines.append(f"  {'─'*61}")

    output = '\n'.join(lines)
    print(output)
    if log_f:
        log_f.write(output + '\n')


# ── MAIN ─────────────────────────────────────────────────
def main():
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / 'training_log.txt'
    log_f    = open(log_path, 'w', encoding='utf-8')

    def log(line=''):
        print(line)
        log_f.write(line + '\n')

    records, gold_count, silver_count = load_all_records()
    labels_arr  = np.array([r[1] for r in records])
    unique_pids = set(r[4] for r in records)

    header = [
        f"\n{'='*65}",
        f"  TRANSMIL COMBINED TRAINING — PATIENT-LEVEL CV",
        f"{'='*65}",
        f"  Gold slides      : {gold_count}",
        f"  Silver slides    : {silver_count}",
        f"  Total slides     : {len(records)}",
        f"  Unique patients  : {len(unique_pids)}",
        f"  Dedup strategy   : resolved absolute file path",
        f"  Split strategy   : patient-level stratified {N_FOLDS}-fold CV",
        f"",
    ]
    for line in header:
        log(line)

    for cls, idx in CLASS_TO_IDX.items():
        n_slides   = (labels_arr == idx).sum()
        n_patients = len({r[4] for r in records if r[1] == idx})
        log(f"    {cls[:40]:<40}: {n_slides:>4} slides, "
            f"{n_patients:>4} patients")

    log(f"\n  Epochs : {EPOCHS} (patience={PATIENCE})")
    log(f"  Device : {DEVICE}")
    log(f"{'='*65}\n")

    folds, _ = make_patient_folds(records, N_FOLDS)

    cv_results      = []
    fold_preds_all  = np.zeros(len(records), dtype=int)
    fold_labels_all = labels_arr.copy()
    fold_probs_all  = np.zeros((len(records), N_CLASSES))

    for fold, (train_idx, val_idx,
               train_pids, val_pids) in enumerate(folds):

        train_recs = [records[i] for i in train_idx]
        val_recs   = [records[i] for i in val_idx]

        # ── Sanity report (printed + logged) ──
        print_fold_sanity(fold + 1, N_FOLDS,
                          train_recs, val_recs,
                          train_pids, val_pids,
                          log_f=log_f)

        train_loader = DataLoader(
            KPMPCombinedDataset(train_recs),
            batch_size=BATCH_SIZE, shuffle=True,
            collate_fn=collate_bags, num_workers=0)
        val_loader = DataLoader(
            KPMPCombinedDataset(val_recs),
            batch_size=BATCH_SIZE, shuffle=False,
            collate_fn=collate_bags, num_workers=0)

        model     = TransMIL().to(DEVICE)
        class_w   = compute_class_weights([r[1] for r in train_recs])
        criterion = nn.CrossEntropyLoss(weight=class_w)
        optimizer = torch.optim.AdamW(model.parameters(),
                                       lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=EPOCHS)

        best_bal_acc, best_state, patience_ctr = 0.0, None, 0

        for epoch in range(1, EPOCHS + 1):
            t0 = time.time()
            tr_loss, tr_acc = train_epoch(
                model, train_loader, optimizer, criterion)
            val_loss, val_acc, val_bal_acc, preds, gt, probs = eval_epoch(
                model, val_loader, criterion)
            scheduler.step()

            ep_line = (f"  Ep {epoch:>3}/{EPOCHS} | "
                       f"tr_loss {tr_loss:.4f} | "
                       f"val_acc {val_acc:.3f} | "
                       f"bal_acc {val_bal_acc:.3f} | "
                       f"{time.time()-t0:.1f}s")
            log(ep_line)

            if val_bal_acc > best_bal_acc:
                best_bal_acc = val_bal_acc
                best_state   = {k: v.clone()
                                for k, v in model.state_dict().items()}
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= PATIENCE:
                    log(f"  Early stopping at epoch {epoch} "
                        f"(best bal_acc={best_bal_acc:.4f})")
                    break

        model.load_state_dict(best_state)
        torch.save(best_state, out_dir / f"fold_{fold+1}_best.pt")

        _, _, final_bal, preds, gt, probs = eval_epoch(
            model, val_loader, criterion)

        for i, vi in enumerate(val_idx):
            fold_preds_all[vi] = preds[i]
            fold_probs_all[vi] = probs[i]

        cv_results.append({
            'fold'          : fold + 1,
            'bal_acc'       : final_bal,
            'n_val_slides'  : len(val_recs),
            'n_val_patients': len(val_pids),
        })

        fold_summary = (
            f"\n  Fold {fold+1} best balanced accuracy : {final_bal:.4f}\n" +
            classification_report(
                gt, preds,
                target_names=['AIN', 'ATI', 'DKD', 'HTN'],
                zero_division=0))
        log(fold_summary)

    # ── Final Results ──
    mean_bal = np.mean([r['bal_acc'] for r in cv_results])
    std_bal  = np.std([r['bal_acc']  for r in cv_results])

    final = [
        f"\n{'='*65}",
        f"  CROSS-VALIDATION RESULTS (patient-level splits)",
        f"{'='*65}",
    ]
    for r in cv_results:
        final.append(
            f"  Fold {r['fold']}: {r['bal_acc']:.4f}  "
            f"({r['n_val_slides']} slides, "
            f"{r['n_val_patients']} patients)")
    final.append(
        f"\n  Mean balanced accuracy : {mean_bal:.4f} ± {std_bal:.4f}")

    final.append(f"\n  Overall Confusion Matrix:")
    cm        = confusion_matrix(fold_labels_all, fold_preds_all)
    cls_short = ['AIN', 'ATI', 'DKD', 'HTN']
    final.append("  " + "".join(f"  {c:>5}" for c in [''] + cls_short))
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
                              multi_class='ovr', average='macro')
        final.append(f"  Macro AUC-ROC : {auc:.4f}")
    except Exception:
        pass

    final.append(f"\n{'='*65}")
    for line in final:
        log(line)

    np.save(out_dir / 'cv_predictions.npy', fold_preds_all)
    np.save(out_dir / 'cv_labels.npy',      fold_labels_all)
    np.save(out_dir / 'cv_probs.npy',       fold_probs_all)

    with open(out_dir / 'cv_results.txt', 'w') as f:
        f.write(f"Split strategy  : patient-level stratified {N_FOLDS}-fold CV\n")
        f.write(f"Dedup strategy  : resolved absolute file path\n")
        f.write(f"Unique patients : {len(unique_pids)}\n")
        f.write(f"Gold slides     : {gold_count}\n")
        f.write(f"Silver slides   : {silver_count}\n")
        f.write(f"Total slides    : {len(records)}\n\n")
        f.write(f"Mean balanced accuracy: {mean_bal:.4f} +/- {std_bal:.4f}\n")
        for r in cv_results:
            f.write(f"Fold {r['fold']}: {r['bal_acc']:.4f} "
                    f"({r['n_val_slides']} slides, "
                    f"{r['n_val_patients']} patients)\n")

    log_f.close()
    log(f"  Full log saved to: {log_path}")
    log(f"  Results saved to : {OUTPUT_DIR}\n")


if __name__ == '__main__':
    main()