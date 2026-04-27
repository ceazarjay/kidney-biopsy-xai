#!/usr/bin/env python3
"""
Patch Quality Analysis for KPMP Kidney Biopsy Dataset
Analyzes random sample of patches to identify problematic/low-quality patches
"""

import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import random

def compute_patch_quality_metrics(patch_path):
    """
    Compute multiple quality indicators for a patch
    
    Returns:
        dict: Quality metrics including tissue_pct, intensities, edge density, etc.
    """
    try:
        img = np.array(Image.open(patch_path))
        
        # Convert to grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img
        
        metrics = {}
        
        # 1. Tissue percentage (bright pixels = background in most stains)
        tissue_mask = gray < 215  # Tissue is darker than background
        metrics['tissue_pct'] = tissue_mask.sum() / tissue_mask.size
        
        # 2. Mean intensity (very bright or very dark is suspicious)
        metrics['mean_intensity'] = float(gray.mean())
        
        # 3. Standard deviation (low = boring/uniform)
        metrics['std_intensity'] = float(gray.std())
        
        # 4. Edge density (tissue has more edges than background)
        edges = cv2.Canny(gray, 50, 150)
        metrics['edge_density'] = float(edges.sum() / edges.size)
        
        # 5. Saturation (for detecting pure white or pure black)
        if len(img.shape) == 3:
            metrics['saturation'] = float(np.mean(img.std(axis=2)))
        else:
            metrics['saturation'] = 0.0
        
        # 6. Min and max intensity
        metrics['min_intensity'] = float(gray.min())
        metrics['max_intensity'] = float(gray.max())
        
        # 7. Intensity range
        metrics['intensity_range'] = float(gray.max() - gray.min())
        
        return metrics
    
    except Exception as e:
        print(f"Error processing {patch_path}: {e}")
        return None

def extract_metadata_from_filename(filename):
    """Extract stain type and other metadata from patch filename"""
    metadata = {}
    
    # Extract stain type
    stain_types = ['PAS', 'FRZ', 'TOL', 'HE', 'MT', 'PJ']
    metadata['stain'] = 'UNKNOWN'
    for stain in stain_types:
        if f'_{stain}_' in filename:
            metadata['stain'] = stain
            break
    
    return metadata

def analyze_dataset_quality(patches_dir, sample_size=10000, output_dir='.'):
    """
    Analyze patch quality across entire dataset
    Sample randomly to make it tractable
    """
    print(f"\n{'='*60}")
    print("KPMP Patch Quality Analysis")
    print(f"{'='*60}\n")
    
    # Find all patches
    print(f"Searching for patches in: {patches_dir}")
    all_patches = list(Path(patches_dir).rglob("*.png"))
    print(f"✓ Found {len(all_patches):,} total patches")
    
    # Random sample if too many
    if len(all_patches) > sample_size:
        print(f"  Sampling {sample_size:,} patches for analysis...")
        random.seed(42)
        sampled_patches = random.sample(all_patches, sample_size)
    else:
        print(f"  Analyzing all {len(all_patches):,} patches...")
        sampled_patches = all_patches
    
    # Analyze patches
    results = []
    skipped = 0
    
    for patch_path in tqdm(sampled_patches, desc="Analyzing patches"):
        metrics = compute_patch_quality_metrics(patch_path)
        
        if metrics is None:
            skipped += 1
            continue
        
        metrics['path'] = str(patch_path)
        metrics['filename'] = patch_path.name
        
        # Extract metadata
        metadata = extract_metadata_from_filename(patch_path.name)
        metrics.update(metadata)
        
        results.append(metrics)
    
    print(f"\n✓ Analysis complete! ({skipped} patches skipped due to errors)")
    
    df = pd.DataFrame(results)
    
    # === SUMMARY STATISTICS ===
    print(f"\n{'='*60}")
    print("SUMMARY STATISTICS")
    print(f"{'='*60}\n")
    print(df[['tissue_pct', 'mean_intensity', 'std_intensity', 'edge_density']].describe())
    
    # === PROBLEMATIC PATCH DETECTION ===
    print(f"\n{'='*60}")
    print("PROBLEMATIC PATCH DETECTION")
    print(f"{'='*60}\n")
    
    # Define criteria for suspicious patches
    criteria = {
        'low_tissue': df['tissue_pct'] < 0.3,
        'too_bright': df['mean_intensity'] > 220,
        'too_dark': df['mean_intensity'] < 30,
        'too_uniform': df['std_intensity'] < 10,
        'low_edges': df['edge_density'] < 0.01
    }
    
    # Count patches meeting each criterion
    print("Patches meeting problematic criteria:")
    for criterion_name, mask in criteria.items():
        count = mask.sum()
        pct = count / len(df) * 100
        print(f"  {criterion_name:15s}: {count:6,} ({pct:5.2f}%)")
    
    # Combined suspicious patches (meeting ANY criterion)
    suspicious_mask = pd.Series([False] * len(df))
    for mask in criteria.values():
        suspicious_mask |= mask
    
    suspicious = df[suspicious_mask]
    
    print(f"\n{'─'*60}")
    print(f"TOTAL SUSPICIOUS: {len(suspicious):,} / {len(df):,} ({len(suspicious)/len(df)*100:.2f}%)")
    print(f"{'─'*60}\n")
    
    # Breakdown by stain
    print("Suspicious patches by stain:")
    stain_breakdown = suspicious['stain'].value_counts()
    for stain, count in stain_breakdown.items():
        total_stain = (df['stain'] == stain).sum()
        pct = count / total_stain * 100 if total_stain > 0 else 0
        print(f"  {stain:8s}: {count:5,} / {total_stain:5,} ({pct:5.2f}%)")
    
    # === SAVE RESULTS ===
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Save full analysis
    analysis_file = output_path / 'patch_quality_analysis.csv'
    df.to_csv(analysis_file, index=False)
    print(f"\n✓ Saved full analysis: {analysis_file}")
    
    # Save suspicious patches
    suspicious_file = output_path / 'suspicious_patches.csv'
    suspicious.to_csv(suspicious_file, index=False)
    print(f"✓ Saved suspicious patches: {suspicious_file}")
    
    # === CREATE VISUALIZATIONS ===
    print(f"\nCreating visualizations...")
    
    # 1. Distribution plots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Patch Quality Metrics Distribution', fontsize=16, fontweight='bold')
    
    metrics_to_plot = [
        ('tissue_pct', 'Tissue Percentage'),
        ('mean_intensity', 'Mean Intensity'),
        ('std_intensity', 'Std Intensity'),
        ('edge_density', 'Edge Density'),
        ('intensity_range', 'Intensity Range'),
        ('saturation', 'Color Saturation')
    ]
    
    for idx, (metric, title) in enumerate(metrics_to_plot):
        ax = axes[idx // 3, idx % 3]
        ax.hist(df[metric], bins=50, alpha=0.7, edgecolor='black')
        ax.set_xlabel(title)
        ax.set_ylabel('Count')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    dist_file = output_path / 'quality_distributions.png'
    plt.savefig(dist_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved distributions: {dist_file}")
    plt.close()
    
    # 2. Stain comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Tissue percentage by stain
    stain_order = sorted(df['stain'].unique())
    df.boxplot(column='tissue_pct', by='stain', ax=axes[0], grid=False)
    axes[0].set_title('Tissue Percentage by Stain')
    axes[0].set_xlabel('Stain Type')
    axes[0].set_ylabel('Tissue Percentage')
    
    # Suspicious rate by stain
    suspicious_rates = []
    for stain in stain_order:
        stain_df = df[df['stain'] == stain]
        stain_suspicious = suspicious[suspicious['stain'] == stain]
        rate = len(stain_suspicious) / len(stain_df) * 100 if len(stain_df) > 0 else 0
        suspicious_rates.append(rate)
    
    axes[1].bar(stain_order, suspicious_rates, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Stain Type')
    axes[1].set_ylabel('Suspicious Patches (%)')
    axes[1].set_title('Suspicious Patch Rate by Stain')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    stain_file = output_path / 'quality_by_stain.png'
    plt.savefig(stain_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved stain comparison: {stain_file}")
    plt.close()
    
    # 3. Scatter plot: tissue_pct vs mean_intensity
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = {'PAS': 'red', 'FRZ': 'blue', 'TOL': 'green', 
              'HE': 'purple', 'MT': 'orange', 'PJ': 'brown', 'UNKNOWN': 'gray'}
    
    for stain in df['stain'].unique():
        stain_df = df[df['stain'] == stain]
        ax.scatter(stain_df['tissue_pct'], stain_df['mean_intensity'], 
                   alpha=0.5, s=10, label=stain, c=colors.get(stain, 'gray'))
    
    ax.axhline(y=220, color='red', linestyle='--', alpha=0.5, label='Too bright threshold')
    ax.axhline(y=30, color='red', linestyle='--', alpha=0.5, label='Too dark threshold')
    ax.axvline(x=0.3, color='orange', linestyle='--', alpha=0.5, label='Low tissue threshold')
    
    ax.set_xlabel('Tissue Percentage', fontsize=12)
    ax.set_ylabel('Mean Intensity', fontsize=12)
    ax.set_title('Tissue Percentage vs Mean Intensity', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    scatter_file = output_path / 'tissue_vs_intensity.png'
    plt.savefig(scatter_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved scatter plot: {scatter_file}")
    plt.close()
    
    # 4. Sample worst patches
    print(f"\nSampling worst patches for visual inspection...")
    worst_patches = df.nsmallest(50, 'tissue_pct')
    
    fig, axes = plt.subplots(5, 10, figsize=(20, 10))
    fig.suptitle('50 Patches with Lowest Tissue Percentage', fontsize=16, fontweight='bold')
    
    for idx, (_, row) in enumerate(worst_patches.iterrows()):
        if idx >= 50:
            break
        ax = axes[idx // 10, idx % 10]
        try:
            img = Image.open(row['path'])
            ax.imshow(img)
            ax.set_title(f"{row['stain']}\n{row['tissue_pct']:.2%}", fontsize=7)
        except:
            ax.text(0.5, 0.5, 'Error', ha='center', va='center')
        ax.axis('off')
    
    plt.tight_layout()
    worst_file = output_path / 'worst_50_patches.png'
    plt.savefig(worst_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved worst patches: {worst_file}")
    plt.close()
    
    # === RECOMMENDATIONS ===
    print(f"\n{'='*60}")
    print("RECOMMENDATIONS")
    print(f"{'='*60}\n")
    
    suspicious_pct = len(suspicious) / len(df) * 100
    
    if suspicious_pct < 2:
        print("✓ GOOD NEWS: Very few suspicious patches (<2%)")
        print("  → Recommendation: No filtering needed, just document in thesis")
        print("  → These patches may actually help model robustness")
    elif suspicious_pct < 5:
        print("⚠ MODERATE: Some suspicious patches (2-5%)")
        print("  → Recommendation: Add quality filter to Dataset class")
        print("  → Suggested threshold: tissue_pct > 0.4 or 0.5")
    else:
        print("⚠ HIGH: Many suspicious patches (>5%)")
        print("  → Recommendation: Implement stricter quality filtering")
        print("  → Suggested threshold: tissue_pct > 0.5")
        print("  → Consider reviewing preprocessing parameters")
    
    print(f"\nSuggested PyTorch Dataset filter:")
    print("  if patch_quality['tissue_pct'] < 0.4:")
    print("      continue  # Skip this patch")
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE!")
    print(f"{'='*60}\n")
    
    return df, suspicious

def main():
    parser = argparse.ArgumentParser(description='Analyze patch quality for KPMP dataset')
    parser.add_argument('patches_dir', type=str, 
                       help='Directory containing patch images')
    parser.add_argument('--sample-size', type=int, default=10000,
                       help='Number of patches to sample (default: 10000)')
    parser.add_argument('--output-dir', type=str, default='.',
                       help='Output directory for results (default: current directory)')
    
    args = parser.parse_args()
    
    analyze_dataset_quality(args.patches_dir, args.sample_size, args.output_dir)

if __name__ == '__main__':
    main()