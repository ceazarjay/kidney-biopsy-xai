"""
Create train/validation/test splits for KPMP dataset
Implements stratified split by disease class with WSI-level grouping
"""

import json
import random
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple
import argparse


def extract_wsi_id(filename: str) -> str:
    """
    Extract WSI ID from patch filename
    Format: UUID_S-XXXX-XXXXXX_STAIN_XofX_patch_XXXX_xXXXXX_yXXXXX.png
    WSI ID is the first part before _patch_
    """
    # Remove .png extension
    name = filename.replace('.png', '')
    
    # Split by _patch_ to get WSI portion
    parts = name.split('_patch_')
    if len(parts) > 0:
        return parts[0]
    
    # Fallback: just use filename without patch coordinates
    return '_'.join(name.split('_')[:-3])


def create_splits(
    root_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    output_file: str = 'data_splits.json'
) -> Dict[str, List[Dict]]:
    """
    Create train/val/test splits with WSI-level grouping
    
    Args:
        root_dir: Path to patches directory
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set  
        test_ratio: Proportion for test set
        random_seed: Random seed for reproducibility
        output_file: Output JSON file path
    
    Returns:
        Dictionary with 'train', 'val', 'test' splits
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Split ratios must sum to 1.0"
    
    random.seed(random_seed)
    root_path = Path(root_dir)
    
    # Class names
    class_names = [
        'Acute_Interstitial_Nephritis',
        'Acute_Tubular_Injury',
        'Diabetic_Kidney_Disease',
        'Hypertensive_Kidney_Disease'
    ]
    
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    print(f"\n{'='*70}")
    print("CREATING TRAIN/VAL/TEST SPLITS")
    print(f"{'='*70}")
    print(f"Split ratios: Train={train_ratio:.1%}, Val={val_ratio:.1%}, Test={test_ratio:.1%}")
    print(f"Random seed: {random_seed}")
    print()
    
    # Group patches by WSI ID and class
    wsi_groups = defaultdict(lambda: defaultdict(list))
    total_patches = 0
    
    for class_name in class_names:
        class_dir = root_path / class_name
        if not class_dir.exists():
            print(f"Warning: Class directory not found: {class_dir}")
            continue
        
        # Find all patches
        patch_files = list(class_dir.rglob("*.png"))
        
        print(f"Processing {class_name}...")
        print(f"  Found {len(patch_files):,} patches")
        
        # Group by WSI ID
        for patch_path in patch_files:
            wsi_id = extract_wsi_id(patch_path.name)
            
            patch_info = {
                'path': str(patch_path),
                'filename': patch_path.name,
                'class': class_name,
                'label': class_to_idx[class_name],
                'wsi_id': wsi_id
            }
            
            wsi_groups[class_name][wsi_id].append(patch_info)
            total_patches += 1
        
        print(f"  Unique WSIs: {len(wsi_groups[class_name])}")
    
    print(f"\nTotal patches: {total_patches:,}")
    print(f"Total unique WSIs: {sum(len(wsis) for wsis in wsi_groups.values())}")
    
    # Create splits
    splits = {'train': [], 'val': [], 'test': []}
    
    print(f"\n{'='*70}")
    print("CREATING STRATIFIED SPLITS")
    print(f"{'='*70}")
    
    for class_name in class_names:
        wsi_dict = wsi_groups[class_name]
        wsi_ids = list(wsi_dict.keys())
        random.shuffle(wsi_ids)
        
        # Calculate split points
        n_wsis = len(wsi_ids)
        n_train = int(n_wsis * train_ratio)
        n_val = int(n_wsis * val_ratio)
        
        # Split WSI IDs
        train_wsis = wsi_ids[:n_train]
        val_wsis = wsi_ids[n_train:n_train + n_val]
        test_wsis = wsi_ids[n_train + n_val:]
        
        # Assign patches to splits
        train_patches = [p for wsi in train_wsis for p in wsi_dict[wsi]]
        val_patches = [p for wsi in val_wsis for p in wsi_dict[wsi]]
        test_patches = [p for wsi in test_wsis for p in wsi_dict[wsi]]
        
        splits['train'].extend(train_patches)
        splits['val'].extend(val_patches)
        splits['test'].extend(test_patches)
        
        print(f"\n{class_name}:")
        print(f"  WSIs - Train: {len(train_wsis)}, Val: {len(val_wsis)}, Test: {len(test_wsis)}")
        print(f"  Patches - Train: {len(train_patches):,}, Val: {len(val_patches):,}, Test: {len(test_patches):,}")
    
    # Shuffle splits
    random.shuffle(splits['train'])
    random.shuffle(splits['val'])
    random.shuffle(splits['test'])
    
    # Print final statistics
    print(f"\n{'='*70}")
    print("FINAL SPLIT STATISTICS")
    print(f"{'='*70}")
    
    for split_name in ['train', 'val', 'test']:
        n_patches = len(splits[split_name])
        pct = n_patches / total_patches * 100
        print(f"\n{split_name.upper()}:")
        print(f"  Total patches: {n_patches:,} ({pct:.1f}%)")
        
        # Class distribution
        class_counts = defaultdict(int)
        for patch in splits[split_name]:
            class_counts[patch['class']] += 1
        
        print(f"  Class distribution:")
        for class_name in class_names:
            count = class_counts[class_name]
            class_pct = count / n_patches * 100 if n_patches > 0 else 0
            print(f"    {class_name:35s}: {count:7,} ({class_pct:5.2f}%)")
    
    # Save to JSON
    output_path = Path(output_file)
    with open(output_path, 'w') as f:
        json.dump(splits, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"✅ Splits saved to: {output_path.absolute()}")
    print(f"{'='*70}\n")
    
    return splits


def verify_splits(split_file: str):
    """Verify that splits have no overlap and proper stratification"""
    print(f"\n{'='*70}")
    print("VERIFYING SPLITS")
    print(f"{'='*70}")
    
    with open(split_file, 'r') as f:
        splits = json.load(f)
    
    # Get all patch paths
    train_paths = set(p['path'] for p in splits['train'])
    val_paths = set(p['path'] for p in splits['val'])
    test_paths = set(p['path'] for p in splits['test'])
    
    # Check for overlap
    train_val_overlap = train_paths & val_paths
    train_test_overlap = train_paths & test_paths
    val_test_overlap = val_paths & test_paths
    
    if train_val_overlap or train_test_overlap or val_test_overlap:
        print("❌ ERROR: Splits have overlapping patches!")
        print(f"  Train-Val overlap: {len(train_val_overlap)}")
        print(f"  Train-Test overlap: {len(train_test_overlap)}")
        print(f"  Val-Test overlap: {len(val_test_overlap)}")
        return False
    else:
        print("✅ No overlap between splits")
    
    # Check WSI-level separation
    train_wsis = set(p['wsi_id'] for p in splits['train'])
    val_wsis = set(p['wsi_id'] for p in splits['val'])
    test_wsis = set(p['wsi_id'] for p in splits['test'])
    
    wsi_overlap = (train_wsis & val_wsis) | (train_wsis & test_wsis) | (val_wsis & test_wsis)
    
    if wsi_overlap:
        print(f"❌ WARNING: WSIs appear in multiple splits!")
        print(f"  Overlapping WSIs: {len(wsi_overlap)}")
        return False
    else:
        print("✅ WSI-level separation maintained")
    
    print(f"\n✅ Split verification passed!\n")
    return True


def main():
    parser = argparse.ArgumentParser(description='Create train/val/test splits for KPMP dataset')
    parser.add_argument('root_dir', type=str, help='Path to patches directory')
    parser.add_argument('--train-ratio', type=float, default=0.7, help='Training set ratio')
    parser.add_argument('--val-ratio', type=float, default=0.15, help='Validation set ratio')
    parser.add_argument('--test-ratio', type=float, default=0.15, help='Test set ratio')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output', type=str, default='data_splits.json', help='Output JSON file')
    parser.add_argument('--verify', action='store_true', help='Verify splits after creation')
    
    args = parser.parse_args()
    
    # Create splits
    splits = create_splits(
        root_dir=args.root_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
        output_file=args.output
    )
    
    # Verify if requested
    if args.verify:
        verify_splits(args.output)


if __name__ == '__main__':
    main()