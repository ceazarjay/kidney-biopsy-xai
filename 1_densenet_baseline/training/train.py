"""
Training script for KPMP kidney biopsy classification
Includes logging, checkpointing, early stopping, and evaluation
"""

import os
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from models import create_model
from kpmp_dataset import KPMPDataset, create_data_loaders


class Trainer:
    """Training manager for KPMP classification"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: Optional[optim.lr_scheduler._LRScheduler],
        device: str,
        output_dir: str,
        use_amp: bool = True
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Mixed precision training
        self.use_amp = use_amp and torch.cuda.is_available()
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_epoch = 0
        
        # Logging
        self.log_file = self.output_dir / 'training_log.txt'
        self._log(f"Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self._log(f"Output directory: {self.output_dir}")
        self._log(f"Device: {device}")
        self._log(f"Mixed precision: {self.use_amp}")
    
    def _log(self, message: str, print_msg: bool = True):
        """Log message to file and optionally print"""
        if print_msg:
            print(message)
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(f"{message}\n")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                # Backward pass
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
            
            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return {'loss': epoch_loss, 'acc': epoch_acc}
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate on validation set"""
        self.model.eval()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch} [Val]')
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / total
        epoch_acc = 100. * correct / total
        
        return {'loss': epoch_loss, 'acc': epoch_acc}
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_acc': self.best_val_acc,
            'history': self.history
        }
        
        # Save latest checkpoint
        latest_path = self.output_dir / 'checkpoint_latest.pth'
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.output_dir / 'checkpoint_best.pth'
            torch.save(checkpoint, best_path)
            self._log(f"✅ Saved best model (acc: {self.best_val_acc:.2f}%)")
        
        # Save periodic checkpoint
        if epoch % 10 == 0:
            epoch_path = self.output_dir / f'checkpoint_epoch_{epoch}.pth'
            torch.save(checkpoint, epoch_path)
    
    def train(self, num_epochs: int, early_stopping_patience: Optional[int] = None):
        """
        Main training loop
        
        Args:
            num_epochs: Number of epochs to train
            early_stopping_patience: Stop if no improvement for N epochs
        """
        self._log(f"\n{'='*70}")
        self._log(f"Starting training for {num_epochs} epochs")
        self._log(f"{'='*70}\n")
        
        epochs_without_improvement = 0
        
        for epoch in range(1, num_epochs + 1):
            epoch_start_time = time.time()
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(epoch)
            
            # Update learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler:
                self.scheduler.step(val_metrics['loss'])
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_acc'].append(train_metrics['acc'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_acc'].append(val_metrics['acc'])
            self.history['lr'].append(current_lr)
            
            # Check if best model
            is_best = val_metrics['acc'] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics['acc']
                self.best_epoch = epoch
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            
            # Save checkpoint
            self.save_checkpoint(epoch, is_best)
            
            # Logging
            epoch_time = time.time() - epoch_start_time
            self._log(
                f"Epoch {epoch}/{num_epochs} | "
                f"Time: {epoch_time:.1f}s | "
                f"LR: {current_lr:.6f} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Train Acc: {train_metrics['acc']:.2f}% | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['acc']:.2f}%"
                f"{' 🌟 BEST!' if is_best else ''}"
            )
            
            # Early stopping
            if early_stopping_patience and epochs_without_improvement >= early_stopping_patience:
                self._log(f"\n⚠️ Early stopping triggered after {epoch} epochs")
                self._log(f"No improvement for {early_stopping_patience} epochs")
                break
        
        # Training complete
        self._log(f"\n{'='*70}")
        self._log(f"Training complete!")
        self._log(f"Best validation accuracy: {self.best_val_acc:.2f}% (epoch {self.best_epoch})")
        self._log(f"{'='*70}\n")
        
        # Save final history
        history_path = self.output_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        self._log(f"Training history saved to {history_path}")


def main():
    parser = argparse.ArgumentParser(description='Train KPMP classifier')
    
    # Data arguments
    parser.add_argument('--data-dir', type=str, required=True,
                       help='Path to patches directory')
    parser.add_argument('--split-file', type=str, default=None,
                       help='Path to split JSON file')
    parser.add_argument('--quality-threshold', type=float, default=None,
                       help='Quality filtering threshold (0-1)')
    
    # Model arguments
    parser.add_argument('--backbone', type=str, default='densenet121',
                       choices=['resnet18', 'resnet34', 'resnet50', 'resnet101',
                               'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2',
                               'efficientnet_b3', 'densenet121', 'densenet169'],
                       help='Model backbone architecture (default: densenet121)')
    parser.add_argument('--pretrained', action='store_true', default=True,
                       help='Use pretrained weights')
    parser.add_argument('--dropout', type=float, default=0.6,
                       help='Dropout probability (increased to 0.6 for regularization)')
    parser.add_argument('--freeze-backbone', action='store_true',
                       help='Freeze backbone (Stage 1: feature extraction)')
    parser.add_argument('--unfreeze-layers', type=int, default=0,
                       help='Number of top layers to unfreeze (Stage 2: fine-tuning)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size (optimized for RTX 5070 Ti: 64)')
    parser.add_argument('--lr', type=float, default=0.0005,
                       help='Initial learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                       help='Weight decay')
    parser.add_argument('--num-workers', type=int, default=8,
                       help='Number of data loading workers (optimized: 8)')
    parser.add_argument('--use-class-weights', action='store_true',
                       help='Use class weights for imbalanced dataset')
    parser.add_argument('--use-balanced-sampling', action='store_true', default=True,
                       help='Use WeightedRandomSampler for balanced batches')
    parser.add_argument('--early-stopping', type=int, default=None,
                       help='Early stopping patience (epochs)')
    
    # System arguments
    parser.add_argument('--output-dir', type=str, default='./outputs/baseline',
                       help='Output directory')
    parser.add_argument('--device', type=str, default=None,
                       help='Device (cuda/cpu)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--macenko-references', type=str, default=None,
                       help='Path to Macenko references JSON file')
    parser.add_argument('--use-macenko', action='store_true', default=False,
                       help='Use Macenko stain normalization')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Device
    if args.device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"\n{'='*70}")
    print("KPMP BASELINE TRAINING")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Data directory: {args.data_dir}")
    print(f"Backbone: {args.backbone}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Epochs: {args.epochs}")
    print(f"Macenko normalization: {args.use_macenko}")
    print(f"{'='*70}\n")
    
    # Initialize Macenko normalizer if requested
    macenko_normalizer = None
    if args.use_macenko and args.macenko_references:
        try:
            from macenko_normalizer import MacenkoNormalizer
            import json
            
            print("Loading Macenko normalizer...")
            with open(args.macenko_references, 'r') as f:
                ref_dict = json.load(f)
            
            macenko_normalizer = MacenkoNormalizer(ref_dict)
            print("✅ Macenko normalizer loaded successfully\n")
        except Exception as e:
            print(f"⚠️  Failed to load Macenko normalizer: {e}")
            print("Continuing without stain normalization\n")
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        quality_threshold=args.quality_threshold,
        split_file=args.split_file,
        use_balanced_sampling=args.use_balanced_sampling,
        macenko_normalizer=macenko_normalizer,
        use_macenko=args.use_macenko
    )
    
    # Create model
    model = create_model(
        num_classes=4,
        backbone=args.backbone,
        pretrained=args.pretrained,
        dropout=args.dropout,
        device=device
    )
    
    # Stage 1: Freeze backbone for feature extraction
    if args.freeze_backbone:
        print("\n" + "="*70)
        print("STAGE 1: FEATURE EXTRACTION (Frozen Backbone)")
        print("="*70)
        print("Freezing all convolutional layers - training classifier only")
        
        # Freeze all backbone parameters
        for name, param in model.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False
        
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"✅ Backbone frozen")
        print(f"Trainable parameters: {trainable:,} / {total:,} ({trainable/total*100:.1f}%)")
        print("="*70 + "\n")
    
    # Stage 2: Unfreeze top layers for fine-tuning
    elif args.unfreeze_layers > 0:
        print("\n" + "="*70)
        print("STAGE 2: FINE-TUNING (Unfrozen Top Layers)")
        print("="*70)
        print(f"Unfreezing top {args.unfreeze_layers} blocks for fine-tuning")
        
        # Unfreeze classifier always
        for name, param in model.named_parameters():
            if 'classifier' in name:
                param.requires_grad = True
        
        # Unfreeze top blocks of backbone
        if 'densenet' in args.backbone:
            # DenseNet: unfreeze denseblock4, transition3, norm5
            unfreeze_patterns = ['features.denseblock4', 'features.transition3', 'features.norm5']
            
            for name, param in model.named_parameters():
                for pattern in unfreeze_patterns[:args.unfreeze_layers]:
                    if pattern in name:
                        param.requires_grad = True
        
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        frozen = total - trainable
        print(f"✅ Top layers unfrozen")
        print(f"Trainable: {trainable:,} ({trainable/total*100:.1f}%)")
        print(f"Frozen: {frozen:,} ({frozen/total*100:.1f}%)")
        print("="*70 + "\n")
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"\nLoading checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Loaded from epoch {checkpoint.get('epoch', '?')}, val acc: {checkpoint.get('best_val_acc', 0):.2f}%\n")
    
    # Loss function
    if args.use_class_weights:
        class_weights = train_loader.dataset.get_class_weights()
        class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"Using class weights: {class_weights.cpu().numpy()}")
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Optimizer with higher weight decay for regularization
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=5e-4  # Increased from 1e-4 for better regularization
    )
    
    # Learning rate scheduler - more aggressive for faster convergence
    scheduler_plateau = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=3,  # Reduced from 5 for faster adaptation
        min_lr=1e-7
    )
    
    # Add cosine annealing for final refinement
    scheduler_cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-7
    )
    
    # Use ReduceLROnPlateau primarily
    scheduler = scheduler_plateau
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=args.output_dir,
        use_amp=True
    )
    
    # Train
    trainer.train(
        num_epochs=args.epochs,
        early_stopping_patience=args.early_stopping
    )
    
    print("\n✅ Training complete!")
    print(f"Best model saved to: {args.output_dir}/checkpoint_best.pth")
    print(f"Best validation accuracy: {trainer.best_val_acc:.2f}%")


if __name__ == '__main__':
    main()