"""
KPMP Kidney Biopsy Dataset for PyTorch
Handles loading, augmentation, and batching of kidney biopsy patches
WITH Macenko stain normalization and stronger augmentation
"""

import os
import random
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import json

import numpy as np
import cv2
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# Import Macenko normalizer
try:
    from macenko_normalizer import MacenkoNormalizer
    MACENKO_AVAILABLE = True
except ImportError:
    MACENKO_AVAILABLE = False
    print("⚠️  macenko_normalizer not found - stain normalization disabled")


class KPMPDataset(Dataset):
    """
    PyTorch Dataset for KPMP kidney biopsy patches
    
    Args:
        root_dir: Path to patches directory
        split: 'train', 'val', or 'test'
        split_file: Path to JSON file containing split information
        transform: Optional torchvision transforms
        quality_threshold: Minimum tissue percentage (0-1), None to disable filtering
        augment: Whether to apply data augmentation (only for training)
    """
    
    # Disease class mapping
    CLASS_NAMES = [
        'Acute_Interstitial_Nephritis',
        'Acute_Tubular_Injury', 
        'Diabetic_Kidney_Disease',
        'Hypertensive_Kidney_Disease'
    ]
    
    # Stain types
    STAIN_TYPES = ['PAS', 'FRZ', 'TOL', 'HE', 'MT', 'PJ', 'SIL', 'TRI']
    
    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        split_file: Optional[str] = None,
        transform: Optional[transforms.Compose] = None,
        quality_threshold: Optional[float] = None,
        augment: bool = True,
        use_macenko: bool = True,
        macenko_normalizer: Optional[MacenkoNormalizer] = None
    ):
        self.root_dir = Path(root_dir)
        self.split = split
        self.quality_threshold = quality_threshold
        self.augment = augment and (split == 'train')
        self.use_macenko = use_macenko and MACENKO_AVAILABLE
        self.macenko_normalizer = macenko_normalizer
        
        # Create class to index mapping
        self.class_to_idx = {name: idx for idx, name in enumerate(self.CLASS_NAMES)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        
        # Load or create split
        if split_file and Path(split_file).exists():
            self.patches = self._load_split_from_file(split_file)
        else:
            self.patches = self._discover_patches()
        
        # Set up transforms
        if transform:
            self.transform = transform
        else:
            self.transform = self._get_default_transforms()
        
        print(f"\n{'='*60}")
        print(f"KPMP Dataset - {split.upper()} Split")
        print(f"{'='*60}")
        print(f"Total patches: {len(self.patches):,}")
        print(f"Number of classes: {len(self.CLASS_NAMES)}")
        print(f"Quality filtering: {'Enabled (>=' + str(quality_threshold) + ')' if quality_threshold else 'Disabled'}")
        print(f"Augmentation: {'Enabled' if self.augment else 'Disabled'}")
        print(f"Macenko normalization: {'Enabled' if self.use_macenko and self.macenko_normalizer else 'Disabled'}")
        
        # Print class distribution
        self._print_class_distribution()
    
    def _discover_patches(self) -> List[Dict]:
        """Discover all patches in the directory"""
        patches = []
        
        print(f"Discovering patches in {self.root_dir}...")
        
        for class_name in self.CLASS_NAMES:
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                print(f"Warning: Class directory not found: {class_dir}")
                continue
            
            # Find all PNG files in class directory (including subdirectories)
            patch_files = list(class_dir.rglob("*.png"))
            
            for patch_path in patch_files:
                patches.append({
                    'path': str(patch_path),
                    'class': class_name,
                    'label': self.class_to_idx[class_name]
                })
        
        print(f"Discovered {len(patches):,} patches")
        return patches
    
    def _load_split_from_file(self, split_file: str) -> List[Dict]:
        """Load pre-defined split from JSON file"""
        print(f"Loading split from {split_file}...")
        with open(split_file, 'r') as f:
            split_data = json.load(f)
        
        if self.split not in split_data:
            raise ValueError(f"Split '{self.split}' not found in {split_file}")
        
        return split_data[self.split]
    
    def _get_default_transforms(self) -> transforms.Compose:
        """Get default transforms based on split"""
        if self.augment:
            # Training: AGGRESSIVE augmentation to prevent overfitting
            return transforms.Compose([
                # Geometric augmentation
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=90),
                transforms.RandomAffine(
                    degrees=15,
                    translate=(0.15, 0.15),
                    scale=(0.85, 1.15),
                    shear=10
                ),
                # STRONG color augmentation (simulates stain variation)
                transforms.ColorJitter(
                    brightness=0.3,  # Increased from 0.2
                    contrast=0.3,    # Increased from 0.2
                    saturation=0.3,  # Increased from 0.2
                    hue=0.15         # Increased from 0.1
                ),
                # Random blur (simulates focus variation)
                transforms.RandomApply([
                    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))
                ], p=0.2),
                # Random grayscale (forces texture learning, not color)
                transforms.RandomGrayscale(p=0.1),
                # Convert to tensor
                transforms.ToTensor(),
                # ImageNet normalization (no noise - causes pickle issues)
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            # Validation/Test: only normalization
            return transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
    
    def _compute_tissue_percentage(self, image: np.ndarray) -> float:
        """Compute percentage of patch that contains tissue"""
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Tissue is darker than background (< 215)
        tissue_mask = gray < 215
        tissue_pct = tissue_mask.sum() / tissue_mask.size
        
        return tissue_pct
    
    def _is_valid_patch(self, image: np.ndarray) -> bool:
        """Check if patch passes quality threshold"""
        if self.quality_threshold is None:
            return True
        
        tissue_pct = self._compute_tissue_percentage(image)
        return tissue_pct >= self.quality_threshold
    
    def _print_class_distribution(self):
        """Print distribution of patches across classes"""
        from collections import Counter
        
        class_counts = Counter([p['class'] for p in self.patches])
        
        print(f"\nClass distribution:")
        for class_name in self.CLASS_NAMES:
            count = class_counts.get(class_name, 0)
            pct = count / len(self.patches) * 100 if len(self.patches) > 0 else 0
            print(f"  {class_name:35s}: {count:7,} ({pct:5.2f}%)")
    
    def _extract_stain_from_filename(self, filename: str) -> str:
        """Extract stain type from patch filename"""
        filename_upper = filename.upper()
        
        if '_PAS_' in filename_upper:
            return 'PAS'
        elif '_FRZ_' in filename_upper or 'FROZEN' in filename_upper:
            return 'FRZ'
        elif '_TOL_' in filename_upper or 'TOLUIDINE' in filename_upper:
            return 'TOL'
        elif '_HE_' in filename_upper:
            return 'HE'
        elif '_TRI_' in filename_upper or 'TRICHROME' in filename_upper:
            return 'TRI'
        elif '_SIL_' in filename_upper or 'SILVER' in filename_upper:
            return 'SIL'
        else:
            return 'UNKNOWN'
    
    def __len__(self) -> int:
        return len(self.patches)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a patch and its label
        
        Returns:
            image: Transformed image tensor (C, H, W)
            label: Class index
        """
        # Handle quality filtering with retry logic
        max_retries = 50
        for attempt in range(max_retries):
            current_idx = (idx + attempt) % len(self.patches)
            patch_info = self.patches[current_idx]
            
            # Load image
            image = Image.open(patch_info['path']).convert('RGB')
            image_np = np.array(image)
            
            # Check quality if filtering enabled
            if self._is_valid_patch(image_np):
                # APPLY MACENKO NORMALIZATION (before augmentation!)
                if self.use_macenko and self.macenko_normalizer is not None:
                    stain_type = self._extract_stain_from_filename(patch_info['filename'])
                    image = self.macenko_normalizer.normalize(image, stain_type)
                
                # Apply transforms (augmentation, etc.)
                if self.transform:
                    image = self.transform(image)
                
                label = patch_info['label']
                return image, label
        
        # Fallback: return without quality check after max retries
        patch_info = self.patches[idx]
        image = Image.open(patch_info['path']).convert('RGB')
        
        # Apply Macenko even in fallback
        if self.use_macenko and self.macenko_normalizer is not None:
            stain_type = self._extract_stain_from_filename(patch_info['filename'])
            image = self.macenko_normalizer.normalize(image, stain_type)
        
        if self.transform:
            image = self.transform(image)
        label = patch_info['label']
        return image, label
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Compute class weights for imbalanced dataset
        Useful for weighted loss functions
        
        Returns:
            weights: Tensor of shape (num_classes,)
        """
        from collections import Counter
        
        class_counts = Counter([p['label'] for p in self.patches])
        total = len(self.patches)
        
        # Inverse frequency weighting
        weights = torch.zeros(len(self.CLASS_NAMES))
        for class_idx in range(len(self.CLASS_NAMES)):
            count = class_counts.get(class_idx, 1)  # Avoid division by zero
            weights[class_idx] = total / (len(self.CLASS_NAMES) * count)
        
        return weights


def create_data_loaders(
    root_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    quality_threshold: Optional[float] = None,
    split_file: Optional[str] = None,
    use_balanced_sampling: bool = True,
    macenko_normalizer: Optional[MacenkoNormalizer] = None,
    use_macenko: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test data loaders
    
    Args:
        root_dir: Path to patches directory
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes for data loading
        quality_threshold: Minimum tissue percentage for quality filtering
        split_file: Path to JSON file with predefined splits
        use_balanced_sampling: Use WeightedRandomSampler for class balance
        macenko_normalizer: Fitted Macenko normalizer instance
        use_macenko: Whether to apply Macenko normalization
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # Create datasets
    train_dataset = KPMPDataset(
        root_dir=root_dir,
        split='train',
        split_file=split_file,
        quality_threshold=quality_threshold,
        augment=True,
        use_macenko=use_macenko,
        macenko_normalizer=macenko_normalizer
    )
    
    val_dataset = KPMPDataset(
        root_dir=root_dir,
        split='val',
        split_file=split_file,
        quality_threshold=quality_threshold,
        augment=False,
        use_macenko=use_macenko,
        macenko_normalizer=macenko_normalizer
    )
    
    test_dataset = KPMPDataset(
        root_dir=root_dir,
        split='test',
        split_file=split_file,
        quality_threshold=quality_threshold,
        augment=False,
        use_macenko=use_macenko,
        macenko_normalizer=macenko_normalizer
    )
    
    # Create balanced sampler for training
    train_sampler = None
    if use_balanced_sampling:
        print("\n🎯 Creating balanced sampler for class imbalance...")
        
        # Count samples per class
        from collections import Counter
        label_counts = Counter([p['label'] for p in train_dataset.patches])
        
        # Calculate weights: inverse of class frequency
        class_weights = {
            label: 1.0 / count 
            for label, count in label_counts.items()
        }
        
        # Assign weight to each sample based on its class
        sample_weights = [
            class_weights[p['label']] 
            for p in train_dataset.patches
        ]
        
        # Create sampler
        from torch.utils.data import WeightedRandomSampler
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        
        print("✅ Balanced sampling enabled")
        print(f"   Class weights: {class_weights}")
        print(f"   Each batch will have ~equal representation of all classes\n")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,  # Use sampler instead of shuffle
        shuffle=False if train_sampler else True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None
    )
    
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Test the dataset
    print("Testing KPMP Dataset...")
    
    # Update this path
    ROOT_DIR = "/path/to/your/kpmp_patches"
    
    # Create a small test dataset
    dataset = KPMPDataset(
        root_dir=ROOT_DIR,
        split='train',
        quality_threshold=None,  # No filtering for testing
        augment=True
    )
    
    print(f"\nDataset size: {len(dataset)}")
    print(f"Number of classes: {len(dataset.CLASS_NAMES)}")
    
    # Test loading a batch
    print("\nTesting batch loading...")
    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
    
    images, labels = next(iter(loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Image range: [{images.min():.3f}, {images.max():.3f}]")
    
    print("\n✅ Dataset test complete!")