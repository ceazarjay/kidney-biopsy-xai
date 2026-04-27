"""
KPMP Kidney Biopsy Preprocessing Pipeline - Part 2: Patch Extraction
======================================================================

Level 0 patch extraction with quality control.

Author: Ceazar Jay Mamburam
Date: January 2026
"""

import numpy as np
import cv2
from PIL import Image
import openslide
from typing import Tuple, List, Dict, Optional
from pathlib import Path


# ============================================================================
# PATCH EXTRACTION AT LEVEL 0
# ============================================================================

def calculate_tissue_percentage(patch: np.ndarray, 
                                threshold: int = 220) -> float:
    """
    Calculate percentage of tissue in a patch.
    
    Args:
        patch: RGB image patch
        threshold: Pixel value threshold (higher = more likely background)
    
    Returns:
        Percentage of tissue pixels (0-1)
    """
    # Convert to grayscale
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    
    # Tissue pixels are typically darker than background
    tissue_pixels = (gray < threshold).sum()
    total_pixels = gray.size
    
    return tissue_pixels / total_pixels


def calculate_blur_score(patch: np.ndarray) -> float:
    """
    Calculate blur score using Laplacian variance.
    Higher score = sharper image.
    
    Args:
        patch: RGB image patch
    
    Returns:
        Blur score (higher = sharper)
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = laplacian.var()
    return variance


def is_patch_valid(patch: np.ndarray,
                  tissue_threshold: float = 0.7,
                  blur_threshold: float = 50.0) -> Tuple[bool, Dict]:
    """
    Check if a patch meets quality criteria.
    
    Args:
        patch: RGB image patch
        tissue_threshold: Minimum tissue percentage required
        blur_threshold: Minimum blur score required
    
    Returns:
        valid: Whether patch is valid
        metrics: Quality metrics
    """
    tissue_pct = calculate_tissue_percentage(patch)
    blur_score = calculate_blur_score(patch)
    
    metrics = {
        'tissue_percentage': tissue_pct,
        'blur_score': blur_score,
        'valid': tissue_pct >= tissue_threshold and blur_score >= blur_threshold
    }
    
    return metrics['valid'], metrics


def extract_patches_from_region(slide: openslide.OpenSlide,
                                region_bbox: Tuple[int, int, int, int],
                                patch_size: int = 512,
                                stride: int = 256,
                                tissue_threshold: float = 0.7,
                                blur_threshold: float = 50.0,
                                level: int = 0) -> List[Dict]:
    """
    Extract patches from a tissue region at specified level.
    
    Args:
        slide: OpenSlide object
        region_bbox: (x, y, width, height) in Level 0 coordinates
        patch_size: Size of patches to extract
        stride: Stride between patches (overlap if < patch_size)
        tissue_threshold: Minimum tissue percentage
        blur_threshold: Minimum blur score
        level: Pyramid level to extract from (0 = highest resolution)
    
    Returns:
        List of patch dictionaries
    """
    x, y, width, height = region_bbox
    
    patches = []
    patch_id = 0
    
    # Iterate with stride
    for py in range(y, y + height - patch_size + 1, stride):
        for px in range(x, x + width - patch_size + 1, stride):
            try:
                # Extract patch at Level 0
                patch_pil = slide.read_region(
                    location=(px, py),
                    level=level,
                    size=(patch_size, patch_size)
                )
                
                # Convert RGBA to RGB
                patch_rgb = patch_pil.convert('RGB')
                patch_array = np.array(patch_rgb)
                
                # Quality check
                is_valid, metrics = is_patch_valid(
                    patch_array, 
                    tissue_threshold, 
                    blur_threshold
                )
                
                if is_valid:
                    patches.append({
                        'image': patch_array,
                        'location': (px, py),
                        'size': patch_size,
                        'level': level,
                        'tissue_percentage': metrics['tissue_percentage'],
                        'blur_score': metrics['blur_score'],
                        'patch_id': patch_id
                    })
                    
                    patch_id += 1
                    
            except Exception as e:
                # Skip problematic patches
                continue
    
    return patches


def extract_all_patches(slide: openslide.OpenSlide,
                       regions: List[Dict],
                       patch_size: int = 512,
                       stride: int = 256,
                       tissue_threshold: float = 0.7,
                       blur_threshold: float = 50.0,
                       max_patches_per_wsi: Optional[int] = 200) -> List[Dict]:
    """
    Extract patches from all tissue regions.
    
    Args:
        slide: OpenSlide object
        regions: List of tissue regions (scaled to Level 0)
        patch_size: Patch size
        stride: Stride between patches
        tissue_threshold: Minimum tissue percentage
        blur_threshold: Minimum blur score
        max_patches_per_wsi: Maximum patches to extract per WSI
    
    Returns:
        List of all valid patches
    """
    all_patches = []
    
    for region in regions:
        region_patches = extract_patches_from_region(
            slide,
            region['bbox'],
            patch_size=patch_size,
            stride=stride,
            tissue_threshold=tissue_threshold,
            blur_threshold=blur_threshold,
            level=0
        )
        
        all_patches.extend(region_patches)
        
        # Check if we've reached the maximum
        if max_patches_per_wsi and len(all_patches) >= max_patches_per_wsi:
            all_patches = all_patches[:max_patches_per_wsi]
            break
    
    return all_patches


# ============================================================================
# STAIN NORMALIZATION (Macenko's Method)
# ============================================================================

def normalize_staining_macenko(patch: np.ndarray,
                               target_means: Optional[np.ndarray] = None,
                               target_stds: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Normalize H&E staining using Macenko's method.
    
    This is a simplified implementation. For production, consider using
    the StainTools library.
    
    Args:
        patch: RGB image patch
        target_means: Target mean values (default: standard H&E)
        target_stds: Target std values (default: standard H&E)
    
    Returns:
        Normalized patch
    """
    # Default target statistics (standard H&E)
    if target_means is None:
        target_means = np.array([0.65, 0.70, 0.90])
    if target_stds is None:
        target_stds = np.array([0.07, 0.08, 0.10])
    
    # Convert to float
    patch_float = patch.astype(np.float32) / 255.0
    
    # Avoid log(0) by clipping
    patch_float = np.clip(patch_float, 0.001, 1.0)
    
    # Standardize each channel
    for c in range(3):
        channel = patch_float[:, :, c]
        mean = channel.mean()
        std = channel.std() + 1e-8  # Avoid division by zero
        
        # Standardize
        channel = (channel - mean) / std
        
        # Scale to target distribution
        channel = channel * target_stds[c] + target_means[c]
        
        # Clip to valid range
        patch_float[:, :, c] = np.clip(channel, 0.0, 1.0)
    
    # Convert back to uint8
    normalized = (patch_float * 255).astype(np.uint8)
    
    return normalized


def apply_stain_normalization(patches: List[Dict],
                              normalize: bool = True) -> List[Dict]:
    """
    Apply stain normalization to all patches.
    
    Args:
        patches: List of patch dictionaries
        normalize: Whether to apply normalization
    
    Returns:
        Patches with normalized images
    """
    if not normalize:
        return patches
    
    for patch in patches:
        try:
            patch['image'] = normalize_staining_macenko(patch['image'])
            patch['normalized'] = True
        except Exception as e:
            # Keep original if normalization fails
            patch['normalized'] = False
    
    return patches


# ============================================================================
# PATCH SAVING
# ============================================================================

def save_patches(patches: List[Dict],
                wsi_info: Dict,
                output_dir: Path,
                save_format: str = 'png') -> Dict:
    """
    Save extracted patches with metadata.
    
    Args:
        patches: List of patch dictionaries
        wsi_info: WSI metadata (disease, stain, filename)
        output_dir: Output directory
        save_format: Image format (png, jpg)
    
    Returns:
        Summary statistics
    """
    # Create output structure
    disease = wsi_info['disease']
    stain = wsi_info['stain']
    wsi_name = wsi_info['wsi_name']
    
    patch_dir = output_dir / disease / stain
    patch_dir.mkdir(parents=True, exist_ok=True)
    
    saved_count = 0
    total_tissue = 0
    total_blur = 0
    
    for patch in patches:
        # Create filename
        patch_id = patch['patch_id']
        x, y = patch['location']
        filename = f"{wsi_name}_patch_{patch_id:04d}_x{x}_y{y}.{save_format}"
        filepath = patch_dir / filename
        
        # Save image
        try:
            Image.fromarray(patch['image']).save(filepath, quality=95)
            saved_count += 1
            
            total_tissue += patch['tissue_percentage']
            total_blur += patch['blur_score']
            
        except Exception as e:
            continue
    
    # Calculate statistics
    stats = {
        'wsi': wsi_name,
        'disease': disease,
        'stain': stain,
        'patches_saved': saved_count,
        'avg_tissue_pct': total_tissue / saved_count if saved_count > 0 else 0,
        'avg_blur_score': total_blur / saved_count if saved_count > 0 else 0,
        'output_dir': str(patch_dir)
    }
    
    return stats

# End of module