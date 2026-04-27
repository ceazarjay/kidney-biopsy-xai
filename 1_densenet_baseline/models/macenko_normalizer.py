"""
Macenko Stain Normalization for Multi-Stain Histopathology
Implementation per methodology Section 3.4.2
"""

import numpy as np
from PIL import Image
import cv2
from pathlib import Path
import json


class MacenkoNormalizer:
    """
    Macenko stain normalization using SVD-based stain separation
    
    Converts RGB → Optical Density → Extracts stain vectors → Normalizes to reference
    """
    
    def __init__(self, reference_images_dict=None):
        """
        Args:
            reference_images_dict: Dict mapping stain to reference image
                Example: {'PAS': 'path/to/pas_ref.png', ...}
        """
        self.normalizers = {}
        self.stain_matrices = {}
        self.max_concentrations = {}
        
        if reference_images_dict:
            self._fit_references(reference_images_dict)
    
    def _rgb_to_od(self, img):
        """Convert RGB image to Optical Density"""
        img = img.astype(np.float64)
        # Avoid log(0)
        img = np.maximum(img, 1)
        # OD = -log10(I/I0) where I0=255
        od = -np.log10(img / 255.0)
        return od
    
    def _od_to_rgb(self, od):
        """Convert Optical Density back to RGB"""
        # RGB = I0 * 10^(-OD) where I0=255
        rgb = 255 * np.power(10, -od)
        rgb = np.clip(rgb, 0, 255)
        return rgb.astype(np.uint8)
    
    def _normalize_matrix_rows(self, A):
        """Normalize rows of matrix to unit length"""
        return A / (np.linalg.norm(A, axis=1)[:, None] + 1e-10)
    
    def _get_stain_matrix(self, od, beta=0.15, alpha=1):
        """
        Extract stain matrix using SVD (Macenko method)
        
        Args:
            od: Optical density image (H, W, 3)
            beta: Percentile for OD threshold
            alpha: Percentile for stain vector angles
        """
        # Reshape to pixels x channels
        od_flat = od.reshape(-1, 3)
        
        # Remove transparent pixels (low OD)
        od_threshold = np.percentile(od_flat, 100 * beta)
        od_hat = od_flat[np.all(od_flat > od_threshold, axis=1)]
        
        if len(od_hat) < 2:
            # Fallback to default stain matrix
            return np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11]])
        
        # Compute eigenvectors (SVD)
        _, V = np.linalg.eigh(np.cov(od_hat.T))
        V = V[:, [2, 1]]  # Take top 2 eigenvectors
        
        # Project onto plane
        proj = np.dot(od_hat, V)
        
        # Find angles
        angles = np.arctan2(proj[:, 1], proj[:, 0])
        
        # Find robust extremes (alpha percentile)
        min_angle = np.percentile(angles, alpha)
        max_angle = np.percentile(angles, 100 - alpha)
        
        # Convert back to OD space
        v1 = np.dot(V, np.array([np.cos(min_angle), np.sin(min_angle)]))
        v2 = np.dot(V, np.array([np.cos(max_angle), np.sin(max_angle)]))
        
        # Normalize
        stain_matrix = np.array([v1, v2])
        stain_matrix = self._normalize_matrix_rows(stain_matrix)
        
        return stain_matrix
    
    def _fit_references(self, reference_images_dict):
        """Fit normalizer for each stain type"""
        print("\n🔬 Fitting Macenko normalizers for each stain type...")
        
        for stain, ref_path in reference_images_dict.items():
            if not Path(ref_path).exists():
                print(f"⚠️  Reference not found: {ref_path}")
                continue
            
            # Load reference image
            ref_img = np.array(Image.open(ref_path).convert('RGB'))
            
            # Convert to OD
            od = self._rgb_to_od(ref_img)
            
            # Extract stain matrix
            stain_matrix = self._get_stain_matrix(od)
            
            # Get stain concentrations
            od_flat = od.reshape(-1, 3)
            concentrations = np.linalg.lstsq(stain_matrix.T, od_flat.T, rcond=None)[0]
            
            # Store max concentrations (99th percentile)
            max_conc = np.percentile(concentrations, 99, axis=1)
            
            self.stain_matrices[stain] = stain_matrix
            self.max_concentrations[stain] = max_conc
            
            print(f"  ✅ {stain}: Fitted with stain matrix shape {stain_matrix.shape}")
    
    def normalize(self, img, stain_type, target_stain=None):
        """
        Normalize image to reference stain
        
        Args:
            img: PIL Image or numpy array (H, W, 3)
            stain_type: Source stain type
            target_stain: Target stain (default: same as source)
        
        Returns:
            Normalized PIL Image
        """
        # Convert PIL to numpy if needed
        if isinstance(img, Image.Image):
            img_np = np.array(img)
        else:
            img_np = img.copy()
        
        # Check if stain is available
        if stain_type not in self.stain_matrices:
            return Image.fromarray(img_np) if isinstance(img, Image.Image) else img_np
        
        target_stain = target_stain or stain_type
        
        if target_stain not in self.stain_matrices:
            return Image.fromarray(img_np) if isinstance(img, Image.Image) else img_np
        
        try:
            # Convert to OD
            od = self._rgb_to_od(img_np)
            
            # Get source stain matrix
            source_matrix = self.stain_matrices[stain_type]
            
            # Deconvolve (get concentrations)
            od_flat = od.reshape(-1, 3)
            concentrations = np.linalg.lstsq(source_matrix.T, od_flat.T, rcond=None)[0]
            
            # Normalize concentrations to target
            source_max = self.max_concentrations[stain_type]
            target_max = self.max_concentrations[target_stain]
            
            concentrations = concentrations * (target_max / (source_max + 1e-10))[:, None]
            
            # Reconvolve with target stain matrix
            target_matrix = self.stain_matrices[target_stain]
            od_normalized = np.dot(target_matrix.T, concentrations).T
            
            # Reshape and convert to RGB
            od_normalized = od_normalized.reshape(od.shape)
            rgb_normalized = self._od_to_rgb(od_normalized)
            
            return Image.fromarray(rgb_normalized) if isinstance(img, Image.Image) else rgb_normalized
            
        except Exception as e:
            # Return original if normalization fails
            print(f"⚠️  Normalization failed for {stain_type}: {e}")
            return Image.fromarray(img_np) if isinstance(img, Image.Image) else img_np
    
    def save_references(self, output_path):
        """Save fitted normalizer parameters"""
        data = {
            'stain_matrices': {k: v.tolist() for k, v in self.stain_matrices.items()},
            'max_concentrations': {k: v.tolist() for k, v in self.max_concentrations.items()}
        }
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"✅ Saved normalizer to {output_path}")
    
    def load_references(self, json_path):
        """Load fitted normalizer parameters"""
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        self.stain_matrices = {k: np.array(v) for k, v in data['stain_matrices'].items()}
        self.max_concentrations = {k: np.array(v) for k, v in data['max_concentrations'].items()}
        
        print(f"✅ Loaded normalizer from {json_path}")
        print(f"   Available stains: {list(self.stain_matrices.keys())}")


def select_reference_images_auto(patches_dir, output_dir='./macenko_references', num_candidates=20):
    """
    Automatically select high-quality reference images
    
    Picks patches with:
    - High tissue content (>80%)
    - Good contrast
    - Representative of each stain
    """
    import random
    from collections import defaultdict
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Stain patterns
    stain_patterns = {
        'PAS': '_PAS_',
        'HE': '_HE_',
        'TRI': '_TRI_',  # Trichrome
        'SIL': '_SIL_',  # Silver
        'TOL': '_TOL_',  # Toluidine
        'FRZ': '_FRZ_'   # Frozen
    }
    
    references = {}
    
    for stain, pattern in stain_patterns.items():
        print(f"\n{'='*60}")
        print(f"Selecting reference for {stain}")
        print(f"{'='*60}")
        
        # Find patches of this stain
        all_patches = list(Path(patches_dir).rglob(f"*{pattern}*.png"))
        
        if len(all_patches) == 0:
            print(f"⚠️  No patches found for {stain}")
            continue
        
        # Score patches by quality
        scored_patches = []
        
        for patch_path in random.sample(all_patches, min(100, len(all_patches))):
            try:
                img = np.array(Image.open(patch_path).convert('RGB'))
                
                # Compute quality metrics
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                tissue_pct = (gray < 215).sum() / gray.size
                contrast = gray.std()
                
                # Quality score
                score = tissue_pct * contrast
                
                scored_patches.append((score, patch_path))
            except:
                continue
        
        # Sort by score
        scored_patches.sort(reverse=True, key=lambda x: x[0])
        
        # Pick best
        if len(scored_patches) > 0:
            _, best_path = scored_patches[0]
            
            # Copy to references folder
            import shutil
            ref_path = output_path / f'{stain}_reference.png'
            shutil.copy(best_path, ref_path)
            
            references[stain] = str(ref_path)
            print(f"✅ Selected: {best_path.name}")
            print(f"   Saved to: {ref_path}")
    
    # Save references dict
    with open(output_path / 'references.json', 'w') as f:
        json.dump(references, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"✅ All references saved to {output_dir}/references.json")
    print(f"{'='*60}\n")
    
    return references


if __name__ == '__main__':
    # Example usage
    print("Macenko Normalizer - Ready to use!")
    print("\nTo select references:")
    print("  refs = select_reference_images_auto('path/to/patches')")
    print("\nTo create normalizer:")
    print("  normalizer = MacenkoNormalizer(refs)")