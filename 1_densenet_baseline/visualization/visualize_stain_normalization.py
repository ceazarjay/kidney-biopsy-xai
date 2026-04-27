"""
Visualize Macenko Stain Normalization: Before vs After
Creates publication-quality comparison figures for thesis

Shows original patches from different stains alongside their normalized versions
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import random

from macenko_normalizer import MacenkoNormalizer


def load_random_patches_per_stain(patches_dir, stain_type, num_samples=3):
    """
    Load random patches for a specific stain type
    
    Args:
        patches_dir: Root directory containing patches
        stain_type: Stain type (e.g., 'PAS', 'H&E', etc.)
        num_samples: Number of random samples to load
    
    Returns:
        List of (patch_path, patch_image) tuples
    """
    patches_dir = Path(patches_dir)
    
    # Find all patches for this stain
    all_patches = []
    for disease_folder in patches_dir.iterdir():
        if disease_folder.is_dir():
            # Look for patches with this stain type in filename
            stain_patches = list(disease_folder.glob(f'*{stain_type}*.png'))
            all_patches.extend(stain_patches)
    
    if len(all_patches) == 0:
        print(f"⚠️  No patches found for stain type: {stain_type}")
        return []
    
    # Randomly sample
    num_samples = min(num_samples, len(all_patches))
    selected = random.sample(all_patches, num_samples)
    
    # Load images
    patches = []
    for patch_path in selected:
        try:
            img = Image.open(patch_path).convert('RGB')
            patches.append((str(patch_path), np.array(img)))
        except Exception as e:
            print(f"Error loading {patch_path}: {e}")
            continue
    
    return patches


def create_before_after_grid(patches_dir, references_file, output_file='stain_normalization_comparison.png', 
                              stains=None, samples_per_stain=2):
    """
    Create a grid showing before/after normalization for each stain type
    
    Args:
        patches_dir: Directory containing patches
        references_file: Path to macenko references.json
        output_file: Output filename
        stains: List of stain types to include (if None, uses all from references)
        samples_per_stain: Number of examples per stain
    """
    
    # Load Macenko normalizer
    print("Loading Macenko normalizer...")
    with open(references_file, 'r') as f:
        references = json.load(f)
    
    normalizer = MacenkoNormalizer(references)
    
    # Get stain types
    if stains is None:
        stains = list(references.keys())
    
    print(f"Processing stains: {stains}")
    
    # Collect patches for each stain
    all_patches = {}
    for stain in stains:
        print(f"\nLoading patches for {stain}...")
        patches = load_random_patches_per_stain(patches_dir, stain, samples_per_stain)
        if len(patches) > 0:
            all_patches[stain] = patches
            print(f"  ✅ Loaded {len(patches)} patches")
        else:
            print(f"  ⚠️  No patches found, skipping")
    
    if len(all_patches) == 0:
        print("\n❌ No patches found for any stain type!")
        return
    
    # Create figure
    n_stains = len(all_patches)
    n_samples = max(len(patches) for patches in all_patches.values())
    
    fig, axes = plt.subplots(n_stains, n_samples * 2, figsize=(n_samples * 6, n_stains * 3))
    
    # Handle case of single stain or single sample
    if n_stains == 1:
        axes = axes.reshape(1, -1)
    if n_samples == 1:
        axes = axes.reshape(-1, 2)
    
    fig.suptitle('Macenko Stain Normalization: Before vs After', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    # Plot each stain
    for row_idx, (stain, patches) in enumerate(all_patches.items()):
        for col_idx, (patch_path, original_patch) in enumerate(patches):
            # Normalize patch
            try:
                normalized_patch = normalizer.normalize(original_patch, stain)
            except Exception as e:
                print(f"  Error normalizing {patch_path}: {e}")
                normalized_patch = original_patch
            
            # Before (original)
            ax_before = axes[row_idx, col_idx * 2]
            ax_before.imshow(original_patch)
            ax_before.axis('off')
            if col_idx == 0:
                ax_before.set_title(f'{stain}\nBefore', fontsize=12, fontweight='bold')
            else:
                ax_before.set_title('Before', fontsize=10)
            
            # After (normalized)
            ax_after = axes[row_idx, col_idx * 2 + 1]
            ax_after.imshow(normalized_patch)
            ax_after.axis('off')
            if col_idx == 0:
                ax_after.set_title('After', fontsize=12, fontweight='bold')
            else:
                ax_after.set_title('After', fontsize=10)
    
    # Hide empty subplots if uneven samples
    for row_idx, (stain, patches) in enumerate(all_patches.items()):
        for col_idx in range(len(patches), n_samples):
            axes[row_idx, col_idx * 2].axis('off')
            axes[row_idx, col_idx * 2 + 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✅ Saved comparison figure to: {output_file}")
    
    plt.close()


def create_single_stain_comparison(patches_dir, references_file, stain_type, 
                                   output_file=None, num_samples=6):
    """
    Create detailed comparison for a single stain type with multiple examples
    
    Args:
        patches_dir: Directory containing patches
        references_file: Path to macenko references.json
        stain_type: Stain type to visualize
        output_file: Output filename (auto-generated if None)
        num_samples: Number of examples to show
    """
    
    if output_file is None:
        output_file = f'stain_normalization_{stain_type.replace(" ", "_")}.png'
    
    # Load Macenko normalizer
    print(f"Loading Macenko normalizer for {stain_type}...")
    with open(references_file, 'r') as f:
        references = json.load(f)
    
    normalizer = MacenkoNormalizer(references)
    
    # Load patches
    print(f"Loading {num_samples} patches...")
    patches = load_random_patches_per_stain(patches_dir, stain_type, num_samples)
    
    if len(patches) == 0:
        print(f"❌ No patches found for {stain_type}!")
        return
    
    # Create figure with 2 rows (before/after)
    n_cols = len(patches)
    fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 3, 6))
    
    if n_cols == 1:
        axes = axes.reshape(2, 1)
    
    fig.suptitle(f'{stain_type} Stain Normalization', 
                 fontsize=16, fontweight='bold', y=0.95)
    
    for col_idx, (patch_path, original_patch) in enumerate(patches):
        # Normalize
        try:
            normalized_patch = normalizer.normalize(original_patch, stain_type)
        except Exception as e:
            print(f"Error normalizing {patch_path}: {e}")
            normalized_patch = original_patch
        
        # Before
        axes[0, col_idx].imshow(original_patch)
        axes[0, col_idx].axis('off')
        if col_idx == 0:
            axes[0, col_idx].set_ylabel('Before', fontsize=14, fontweight='bold', rotation=0, 
                                       ha='right', va='center')
        
        # After
        axes[1, col_idx].imshow(normalized_patch)
        axes[1, col_idx].axis('off')
        if col_idx == 0:
            axes[1, col_idx].set_ylabel('After', fontsize=14, fontweight='bold', rotation=0, 
                                       ha='right', va='center')
        
        # Sample number at bottom
        axes[1, col_idx].set_xlabel(f'Sample {col_idx + 1}', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved to: {output_file}")
    
    plt.close()


def create_color_distribution_comparison(patches_dir, references_file, stain_type, 
                                         output_file=None, num_samples=5):
    """
    Show color distribution before/after normalization (RGB histograms)
    
    Args:
        patches_dir: Directory containing patches
        references_file: Path to macenko references.json  
        stain_type: Stain type to analyze
        output_file: Output filename
        num_samples: Number of patches to analyze
    """
    
    if output_file is None:
        output_file = f'color_distribution_{stain_type.replace(" ", "_")}.png'
    
    # Load normalizer
    with open(references_file, 'r') as f:
        references = json.load(f)
    normalizer = MacenkoNormalizer(references)
    
    # Load patches
    patches = load_random_patches_per_stain(patches_dir, stain_type, num_samples)
    
    if len(patches) == 0:
        print(f"❌ No patches found for {stain_type}!")
        return
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(f'{stain_type}: Color Distribution Before vs After Normalization', 
                 fontsize=14, fontweight='bold')
    
    colors = ['red', 'green', 'blue']
    channel_names = ['Red', 'Green', 'Blue']
    
    # Collect pixel values
    before_pixels = {0: [], 1: [], 2: []}  # R, G, B
    after_pixels = {0: [], 1: [], 2: []}
    
    for patch_path, original_patch in patches:
        try:
            normalized_patch = normalizer.normalize(original_patch, stain_type)
            
            # Collect pixels from each channel
            for c in range(3):
                before_pixels[c].extend(original_patch[:, :, c].flatten())
                after_pixels[c].extend(normalized_patch[:, :, c].flatten())
        except Exception as e:
            print(f"Error: {e}")
            continue
    
    # Plot histograms
    for c in range(3):
        # Before
        ax_before = axes[0, c]
        ax_before.hist(before_pixels[c], bins=50, color=colors[c], alpha=0.7, edgecolor='black')
        ax_before.set_title(f'{channel_names[c]} Channel - Before', fontweight='bold')
        ax_before.set_xlabel('Pixel Intensity')
        ax_before.set_ylabel('Frequency')
        ax_before.grid(alpha=0.3)
        
        # After
        ax_after = axes[1, c]
        ax_after.hist(after_pixels[c], bins=50, color=colors[c], alpha=0.7, edgecolor='black')
        ax_after.set_title(f'{channel_names[c]} Channel - After', fontweight='bold')
        ax_after.set_xlabel('Pixel Intensity')
        ax_after.set_ylabel('Frequency')
        ax_after.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved color distribution to: {output_file}")
    
    plt.close()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize Macenko stain normalization')
    parser.add_argument('--patches-dir', type=str, required=True, 
                       help='Directory containing patches')
    parser.add_argument('--references', type=str, 
                       default='./macenko_references/references.json',
                       help='Path to Macenko references.json')
    parser.add_argument('--output-dir', type=str, default='./stain_normalization_figures',
                       help='Output directory for figures')
    parser.add_argument('--mode', type=str, default='grid', 
                       choices=['grid', 'single', 'distribution', 'all'],
                       help='Visualization mode')
    parser.add_argument('--stain', type=str, default=None,
                       help='Specific stain type for single/distribution mode')
    parser.add_argument('--samples-per-stain', type=int, default=2,
                       help='Number of samples per stain for grid mode')
    parser.add_argument('--num-samples', type=int, default=6,
                       help='Number of samples for single stain mode')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*70)
    print("MACENKO STAIN NORMALIZATION VISUALIZATION")
    print("="*70)
    print()
    
    # Load available stains from references
    with open(args.references, 'r') as f:
        references = json.load(f)
    available_stains = list(references.keys())
    
    print(f"Available stains: {available_stains}")
    print()
    
    if args.mode == 'grid' or args.mode == 'all':
        print("Creating grid comparison (all stains)...")
        create_before_after_grid(
            args.patches_dir,
            args.references,
            output_file=output_dir / 'stain_normalization_grid.png',
            stains=available_stains,
            samples_per_stain=args.samples_per_stain
        )
    
    if args.mode == 'single' or args.mode == 'all':
        stain = args.stain if args.stain else available_stains[0]
        print(f"\nCreating detailed comparison for {stain}...")
        create_single_stain_comparison(
            args.patches_dir,
            args.references,
            stain,
            output_file=output_dir / f'stain_normalization_{stain.replace(" ", "_")}.png',
            num_samples=args.num_samples
        )
    
    if args.mode == 'distribution' or args.mode == 'all':
        stain = args.stain if args.stain else available_stains[0]
        print(f"\nCreating color distribution analysis for {stain}...")
        create_color_distribution_comparison(
            args.patches_dir,
            args.references,
            stain,
            output_file=output_dir / f'color_distribution_{stain.replace(" ", "_")}.png',
            num_samples=5
        )
    
    print()
    print("="*70)
    print("VISUALIZATION COMPLETE")
    print("="*70)
    print(f"Figures saved to: {output_dir.absolute()}")


if __name__ == '__main__':
    main()
