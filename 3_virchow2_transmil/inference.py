"""
Kidney Biopsy Inference Engine
================================
Accepts any WSI file (.svs, .ndpi, .tiff, .mrxs, .scn, .vms)
and returns disease classification using the trained TransMIL model.

Pipeline:
    WSI → Otsu tissue detection → Grid patch extraction
    → Virchow2 encoding → TransMIL prediction
    → Disease class + confidence + attention heatmap

Usage (standalone):
    python inference.py --wsi path/to/slide.svs --model path/to/fold_1_best.pt

Usage (as module):
    from inference import KidneyBiopsyInference
    engine = KidneyBiopsyInference(model_path)
    result = engine.predict(wsi_path)

Author: Ceazar (KPMP Kidney Biopsy XAI Project)
"""

import warnings
import numpy as np
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from timm.layers import SwiGLUPacked
from PIL import Image

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
DISEASE_CLASSES = [
    "Acute Interstitial Nephritis",
    "Acute Tubular Injury",
    "Diabetic Kidney Disease",
    "Hypertensive Kidney Disease",
]
CLASS_COLORS = {
    "Acute Interstitial Nephritis" : "#E74C3C",
    "Acute Tubular Injury"         : "#E67E22",
    "Diabetic Kidney Disease"      : "#3498DB",
    "Hypertensive Kidney Disease"  : "#2ECC71",
}
SUPPORTED_EXTENSIONS = {
    '.svs', '.ndpi', '.tiff', '.tif', '.scn',
    '.mrxs', '.vms', '.vmu', '.bif'
}

INPUT_DIM   = 2560
HIDDEN_DIM  = 512
N_CLASSES   = 4
PATCH_SIZE  = 512
BATCH_SIZE  = 64
GRID_STRIDE = 256


# ─────────────────────────────────────────────
# TRANSMIL MODEL (must match training architecture)
# ─────────────────────────────────────────────
class TransformerAttention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=heads,
            dropout=dropout, batch_first=True)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x):
        out, _ = self.attn(x, x, x)
        return self.out_drop(out)


class TransMILBlock(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = TransformerAttention(dim, heads=heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff    = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(),
            nn.Dropout(dropout),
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
            nn.LayerNorm(HIDDEN_DIM), nn.Dropout(0.1))
        self.cls_token  = nn.Parameter(torch.randn(1, 1, HIDDEN_DIM))
        self.pos_drop   = nn.Dropout(0.1)
        self.layers     = nn.ModuleList([
            TransMILBlock(HIDDEN_DIM, heads=8, dropout=0.1)
            for _ in range(2)])
        self.norm       = nn.LayerNorm(HIDDEN_DIM)
        self.attn_pool  = nn.Sequential(
            nn.Linear(HIDDEN_DIM, 128), nn.Tanh(),
            nn.Linear(128, 1))
        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM // 2),
            nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(HIDDEN_DIM // 2, N_CLASSES))

    def forward(self, x, return_attention=False):
        B, N, _ = x.shape
        h   = self.projection(x)
        h   = self.pos_drop(h)
        cls = self.cls_token.expand(B, -1, -1)
        h   = torch.cat([cls, h], dim=1)
        for layer in self.layers:
            h = layer(h)
        h         = self.norm(h)
        patch_h   = h[:, 1:, :]
        attn_w    = self.attn_pool(patch_h)
        attn_w    = torch.softmax(attn_w, dim=1)
        slide_emb = (attn_w * patch_h).sum(dim=1)
        logits    = self.classifier(slide_emb)
        if return_attention:
            return logits, attn_w.squeeze(-1)
        return logits

    def gradcam(self, x, class_idx=None):
        """
        Compute GradCAM scores per patch.

        Hooks into patch_h (last transformer output) and computes
        gradient of class score w.r.t. each patch's feature vector.
        GradCAM score = mean(grad * activation) per patch → ReLU.

        Returns:
            logits      : (1, 4) class scores
            gradcam_w   : (N,) per-patch GradCAM importance
            attn_w      : (N,) per-patch attention weights
        """
        self.eval()
        x = x.requires_grad_(True)

        # Forward — keep patch_h in graph
        B, N, _ = x.shape
        h   = self.projection(x)
        h   = self.pos_drop(h)
        cls = self.cls_token.expand(B, -1, -1)
        h   = torch.cat([cls, h], dim=1)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)

        patch_h   = h[:, 1:, :]          # (1, N, 512) ← activation
        patch_h.retain_grad()

        attn_w    = self.attn_pool(patch_h)
        attn_w    = torch.softmax(attn_w, dim=1)
        slide_emb = (attn_w * patch_h).sum(dim=1)
        logits    = self.classifier(slide_emb)

        # Target class
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        # Backward for target class only
        self.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        # GradCAM: grad × activation, mean over feature dim, ReLU
        grads  = patch_h.grad           # (1, N, 512)
        acts   = patch_h.detach()       # (1, N, 512)
        gc     = (grads * acts).mean(dim=-1)   # (1, N)
        gc     = F.relu(gc).squeeze(0)         # (N,)

        # Normalize to 0-1
        if gc.max() > 0:
            gc = gc / (gc.max() + 1e-8)

        return (logits.detach(),
                gc.detach().cpu().numpy(),
                attn_w.squeeze(-1).squeeze(0).detach().cpu().numpy())


# ─────────────────────────────────────────────
# TISSUE DETECTION
# ─────────────────────────────────────────────
def otsu_tissue_mask(thumbnail_np):
    """Stain-agnostic tissue detection via Otsu thresholding."""
    from scipy.ndimage import binary_closing, binary_opening
    gray = np.array(Image.fromarray(thumbnail_np).convert('L'))
    # Otsu threshold
    hist, _ = np.histogram(gray.flatten(), bins=256, range=(0, 256))
    total   = gray.size
    best_t, best_v = 128, 0.0
    cum_n, cum_w   = 0, 0.0
    for t in range(256):
        w0 = cum_n + hist[t]
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            cum_n += hist[t]; cum_w += hist[t] * t; continue
        mu0 = (cum_w + hist[t] * t) / w0
        mu1 = (sum(hist[t+1:] * np.arange(t+1, 256)) / w1
               if w1 > 0 else 0)
        v = w0 * w1 * (mu0 - mu1) ** 2
        if v > best_v:
            best_v, best_t = v, t
        cum_n += hist[t]; cum_w += hist[t] * t
    best_t = min(best_t, 230)   # cap: prevent glass being classified as tissue
    mask = gray < best_t
    mask = binary_closing(mask, iterations=3)
    mask = binary_opening(mask, iterations=2)
    return mask


def get_patch_centroids(tissue_mask, slide_dims, level_dims,
                         stride=GRID_STRIDE, patch_size=PATCH_SIZE):
    """Generate tissue patch centroids in level-0 coordinates."""
    thumb_h, thumb_w = tissue_mask.shape
    wsi_w, wsi_h     = slide_dims
    level_w, level_h = level_dims
    scale_x  = level_w / thumb_w
    scale_y  = level_h / thumb_h
    ds_x     = wsi_w / level_w
    ds_y     = wsi_h / level_h
    centroids = []
    half = patch_size // 2
    y = half
    while y < level_h - half:
        x = half
        while x < level_w - half:
            tx = min(int(x / scale_x), thumb_w - 1)
            ty = min(int(y / scale_y), thumb_h - 1)
            if tissue_mask[ty, tx]:
                centroids.append((int(x * ds_x), int(y * ds_y)))
            x += stride
        y += stride
    return centroids


def is_tissue_patch(patch_np, threshold=0.70):
    """Reject background patches."""
    bg = np.all(patch_np > 220, axis=-1)
    return (1.0 - bg.mean()) >= threshold


# ─────────────────────────────────────────────
# MAIN INFERENCE ENGINE
# ─────────────────────────────────────────────
class KidneyBiopsyInference:
    """
    End-to-end inference engine for kidney biopsy WSI classification.

    Accepts any OpenSlide-compatible WSI format.
    Stain-agnostic via Virchow2 foundation model.
    """

    def __init__(self, model_path, device=None):
        self.device = device or (
            'cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[Inference] Device: {self.device}")
        self._load_virchow2()
        self._load_transmil(model_path)

    def _load_virchow2(self):
        print("[Inference] Loading Virchow2...")
        self.virchow = timm.create_model(
            "hf-hub:paige-ai/Virchow2", pretrained=True,
            mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
        self.virchow = self.virchow.eval().to(self.device)
        if self.device == 'cuda':
            self.virchow = self.virchow.half()
        self.transforms = create_transform(
            **resolve_data_config(
                self.virchow.pretrained_cfg, model=self.virchow))
        print("[Inference] Virchow2 ready")

    def _load_transmil(self, model_path):
        print(f"[Inference] Loading TransMIL from {model_path}...")
        self.transmil = TransMIL().to(self.device)
        state = torch.load(model_path,
                           map_location=self.device,
                           weights_only=True)
        self.transmil.load_state_dict(state)
        self.transmil.eval()
        print("[Inference] TransMIL ready")

    def _encode_patches(self, patches):
        """Encode list of numpy patches with Virchow2."""
        all_embs = []
        for i in range(0, len(patches), BATCH_SIZE):
            batch_patches = patches[i:i + BATCH_SIZE]
            tensors = []
            for p in batch_patches:
                img = Image.fromarray(p.astype(np.uint8))
                tensors.append(self.transforms(img))
            batch = torch.stack(tensors).to(self.device)
            if self.device == 'cuda':
                batch = batch.half()
            with torch.inference_mode():
                out = self.virchow(batch)
            cls    = out[:, 0]
            patch_t = out[:, 5:]
            emb    = torch.cat([cls, patch_t.mean(1)], dim=-1)
            all_embs.append(emb.float().cpu().numpy())
        return np.concatenate(all_embs, axis=0)

    def predict(self, wsi_path, progress_callback=None):
        """
        Run full inference pipeline on a WSI file.

        Returns dict with:
            predicted_class  : str
            confidence       : float (0-1)
            probabilities    : dict {class: probability}
            n_patches        : int
            attention_map    : np.ndarray (H, W) normalized attention
            thumbnail        : np.ndarray (H, W, 3) slide thumbnail
            centroids        : list of (x, y) tuples
            attn_weights     : list of float per patch
            processing_time  : float seconds
            wsi_path         : str
            error            : str or None
        """
        import openslide
        t_start = time.time()
        wsi_path = Path(wsi_path)

        if not wsi_path.exists():
            return {'error': f'File not found: {wsi_path}'}
        if wsi_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return {'error': f'Unsupported format: {wsi_path.suffix}. '
                             f'Supported: {SUPPORTED_EXTENSIONS}'}

        def _progress(msg, pct):
            if progress_callback:
                progress_callback(msg, pct)
            else:
                print(f"  [{pct:>3}%] {msg}")

        try:
            # ── Step 1: Open slide ──
            _progress("Opening slide...", 5)
            slide   = openslide.OpenSlide(str(wsi_path))
            wsi_w, wsi_h = slide.dimensions
            n_levels = slide.level_count

            _progress(f"Slide: {wsi_w}x{wsi_h}px, {n_levels} levels", 10)

            # ── Step 2: Thumbnail + tissue detection ──
            _progress("Detecting tissue regions...", 15)
            max_thumb = 1024
            scale     = max_thumb / max(wsi_w, wsi_h)
            thumb_w   = int(wsi_w * scale)
            thumb_h   = int(wsi_h * scale)
            thumb     = slide.get_thumbnail((thumb_w, thumb_h))
            thumb_np  = np.array(thumb.convert('RGB'))
            tissue_mask = otsu_tissue_mask(thumb_np)
            tissue_pct  = tissue_mask.mean() * 100
            _progress(f"Tissue coverage: {tissue_pct:.1f}%", 20)

            if tissue_pct < 2.0:
                slide.close()
                return {'error': 'Insufficient tissue detected (<2%). '
                                 'Check slide quality.'}

            # ── Step 3: Determine extraction levels ──
            # Find levels closest to 10x and 40x
            target_mpp = {
                '40x': 0.25,   # microns per pixel at 40x
                '10x': 1.00,   # microns per pixel at 10x
            }
            levels_to_use = {}
            try:
                base_mpp = float(
                    slide.properties.get(
                        openslide.PROPERTY_NAME_MPP_X, 0.25))
            except Exception:
                base_mpp = 0.25

            for scale_name, target in target_mpp.items():
                best_level = 0
                best_diff  = float('inf')
                for lvl in range(n_levels):
                    ds   = slide.level_downsamples[lvl]
                    mpp  = base_mpp * ds
                    diff = abs(mpp - target)
                    if diff < best_diff:
                        best_diff = diff
                        best_level = lvl
                levels_to_use[scale_name] = best_level

            _progress(f"Using levels: 40x→L{levels_to_use['40x']}, "
                      f"10x→L{levels_to_use['10x']}", 25)

            # ── Step 4: Generate patch centroids ──
            _progress("Generating patch grid...", 30)
            ref_level = levels_to_use['10x']
            level_dims = slide.level_dimensions[ref_level]
            centroids  = get_patch_centroids(
                tissue_mask, slide.dimensions,
                level_dims, stride=GRID_STRIDE)

            _progress(f"Found {len(centroids)} candidate patches", 35)

            if len(centroids) == 0:
                slide.close()
                return {'error': 'No valid patch locations found.'}

            # ── Step 5: Extract patches ──
            _progress("Extracting patches...", 40)
            patches_by_scale   = {'10x': [], '40x': []}
            centroids_accepted = []
            attn_centroids     = []

            for cx, cy in centroids:
                accepted = False
                for scale_name, level in levels_to_use.items():
                    ds    = slide.level_downsamples[level]
                    half  = PATCH_SIZE // 2
                    loc_x = max(0, int(cx - half * ds))
                    loc_y = max(0, int(cy - half * ds))
                    try:
                        region = slide.read_region(
                            (loc_x, loc_y), level,
                            (PATCH_SIZE, PATCH_SIZE))
                        patch = np.array(region.convert('RGB'))
                        if (patch.shape == (PATCH_SIZE, PATCH_SIZE, 3)
                                and is_tissue_patch(patch)):
                            patches_by_scale[scale_name].append(patch)
                            accepted = True
                    except Exception:
                        continue
                if accepted:
                    attn_centroids.append((cx, cy))

            slide.close()

            n_patches = sum(len(v) for v in patches_by_scale.values())
            _progress(f"Extracted {n_patches} valid patches", 55)

            if n_patches == 0:
                return {'error': 'No valid tissue patches extracted.'}

            # ── Step 6: Virchow2 encoding ──
            _progress("Encoding patches with Virchow2...", 60)
            all_embeddings = []
            for scale_name in ['10x', '40x']:
                patches = patches_by_scale[scale_name]
                if patches:
                    embs = self._encode_patches(patches)
                    all_embeddings.append(embs)

            embeddings = np.concatenate(all_embeddings, axis=0)
            _progress(f"Encoded {len(embeddings)} embeddings "
                      f"({embeddings.shape[1]}-dim)", 80)

            # ── Step 7: TransMIL prediction + GradCAM ──
            _progress("Running TransMIL + GradCAM...", 85)
            bag = torch.from_numpy(
                embeddings.astype(np.float32)).unsqueeze(0).to(self.device)

            # GradCAM requires gradients — run outside inference_mode
            logits, gradcam_w, attn_weights = self.transmil.gradcam(bag)

            probs      = F.softmax(logits, dim=1).cpu().numpy()[0]
            pred_idx   = int(probs.argmax())
            pred_class = DISEASE_CLASSES[pred_idx]
            confidence = float(probs[pred_idx])

            # ── Step 8: Build both heatmaps ──
            _progress("Building attention + GradCAM heatmaps...", 92)
            wsi_dims_tuple = (wsi_w, wsi_h)
            attn_map = _build_attention_map(
                attn_weights, attn_centroids,
                thumb_np.shape, wsi_dims_tuple,
                (thumb_w, thumb_h)
            )
            gradcam_map = _build_attention_map(
                gradcam_w, attn_centroids,
                thumb_np.shape, wsi_dims_tuple,
                (thumb_w, thumb_h)
            )

            elapsed = time.time() - t_start
            _progress(f"Done in {elapsed:.1f}s", 100)

            return {
                'predicted_class' : pred_class,
                'confidence'      : confidence,
                'probabilities'   : {
                    cls: float(p)
                    for cls, p in zip(DISEASE_CLASSES, probs)
                },
                'n_patches'       : n_patches,
                'attention_map'   : attn_map,
                'thumbnail'       : thumb_np,
                'centroids'       : attn_centroids,
                'attn_weights'    : attn_weights.tolist(),
                'gradcam_map'     : gradcam_map,
                'gradcam_weights' : gradcam_w.tolist(),
                'processing_time' : elapsed,
                'wsi_path'        : str(wsi_path),
                'wsi_dims'        : (wsi_w, wsi_h),
                'error'           : None,
            }

        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': str(e)}


def _build_attention_map(attn_weights, centroids, thumb_shape,
                          wsi_dims, thumb_dims):
    """
    Build a 2D attention heatmap at thumbnail resolution.
    Each centroid contributes its attention weight as a Gaussian blob.
    """
    if not centroids or len(attn_weights) == 0:
        return np.zeros(thumb_shape[:2])

    thumb_h, thumb_w = thumb_shape[:2]
    wsi_w,   wsi_h   = wsi_dims
    t_w,     t_h     = thumb_dims

    scale_x = t_w / wsi_w
    scale_y = t_h / wsi_h

    heatmap = np.zeros((thumb_h, thumb_w), dtype=np.float32)
    n       = min(len(attn_weights), len(centroids))
    sigma   = max(thumb_h, thumb_w) * 0.02   # blob radius

    for i in range(n):
        cx, cy = centroids[i]
        tx = int(cx * scale_x)
        ty = int(cy * scale_y)
        w  = float(attn_weights[i])

        # Gaussian blob
        r = int(sigma * 3)
        x1, x2 = max(0, tx - r), min(thumb_w, tx + r + 1)
        y1, y2 = max(0, ty - r), min(thumb_h, ty + r + 1)

        for py in range(y1, y2):
            for px in range(x1, x2):
                dist2 = (px - tx)**2 + (py - ty)**2
                heatmap[py, px] += w * np.exp(
                    -dist2 / (2 * sigma**2))

    # Normalize to 0-1
    if heatmap.max() > 0:
        heatmap = (heatmap - heatmap.min()) / (
            heatmap.max() - heatmap.min() + 1e-8)

    return heatmap


# ─────────────────────────────────────────────
# CLI ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == '__main__':
    import argparse, json

    parser = argparse.ArgumentParser(
        description='Kidney Biopsy WSI Classifier')
    parser.add_argument('--wsi',   required=True,
                        help='Path to WSI file')
    parser.add_argument('--model', required=True,
                        help='Path to trained TransMIL .pt file')
    parser.add_argument('--device', default=None,
                        help='cuda or cpu (auto-detected if omitted)')
    args = parser.parse_args()

    engine = KidneyBiopsyInference(args.model, args.device)
    result = engine.predict(args.wsi)

    if result.get('error'):
        print(f"\nERROR: {result['error']}")
    else:
        print(f"\n{'='*50}")
        print(f"  PREDICTION: {result['predicted_class']}")
        print(f"  CONFIDENCE: {result['confidence']*100:.1f}%")
        print(f"  PATCHES   : {result['n_patches']}")
        print(f"  TIME      : {result['processing_time']:.1f}s")
        print(f"\n  Class Probabilities:")
        for cls, prob in sorted(result['probabilities'].items(),
                                key=lambda x: -x[1]):
            bar = '█' * int(prob * 30)
            print(f"    {cls:<35} {prob*100:>5.1f}% {bar}")
        print(f"{'='*50}")