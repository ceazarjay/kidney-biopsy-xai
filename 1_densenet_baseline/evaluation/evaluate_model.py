"""
Model Evaluation with Confusion Matrix and Per-Class Metrics
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
import sys

sys.path.insert(0, str(Path(__file__).parent))

from models import create_model
from kpmp_dataset import create_data_loaders
from macenko_normalizer import MacenkoNormalizer
import json


def evaluate_model(checkpoint_path, data_dir, split='val', use_macenko=True):
    """
    Evaluate model and generate detailed metrics
    """
    print("="*70)
    print("MODEL EVALUATION")
    print("="*70)
    print()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load Macenko if requested
    macenko_normalizer = None
    if use_macenko:
        try:
            with open('./macenko_references/references.json', 'r') as f:
                refs = json.load(f)
            macenko_normalizer = MacenkoNormalizer(refs)
            print("✅ Macenko normalizer loaded")
        except:
            print("⚠️  Macenko normalizer not found, continuing without")
            use_macenko = False
    
    # Load data
    print("\nLoading data...")
    _, val_loader, test_loader = create_data_loaders(
        root_dir=data_dir,
        batch_size=128,
        num_workers=4,
        split_file='data_splits.json',
        use_balanced_sampling=False,
        macenko_normalizer=macenko_normalizer,
        use_macenko=use_macenko
    )
    
    loader = val_loader if split == 'val' else test_loader
    class_names = loader.dataset.CLASS_NAMES
    
    # Load model
    print("\nLoading model...")
    model = create_model(
        num_classes=4,
        backbone='densenet121',
        pretrained=False,
        dropout=0.6,
        device=device
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    epoch = checkpoint.get('epoch', '?')
    val_acc = checkpoint.get('best_val_acc', 0)
    print(f"✅ Loaded checkpoint from epoch {epoch}, val acc: {val_acc:.2f}%")
    print()
    
    # Evaluate
    print("Evaluating model...")
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Compute metrics
    accuracy = (all_preds == all_labels).mean() * 100
    
    print()
    print("="*70)
    print("RESULTS")
    print("="*70)
    print(f"Overall Accuracy: {accuracy:.2f}%")
    print()
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Normalize confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # Plot confusion matrix
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[0], cbar_kws={'label': 'Count'})
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('True Label', fontsize=12)
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    
    # Normalized percentages
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[1], cbar_kws={'label': 'Percentage'})
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('True Label', fontsize=12)
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=200, bbox_inches='tight')
    print("✅ Saved confusion matrix to: confusion_matrix.png")
    
    # Per-class metrics
    print("\nPer-Class Metrics:")
    print("-" * 70)
    
    report = classification_report(all_labels, all_preds, 
                                   target_names=class_names, 
                                   digits=4,
                                   output_dict=True)
    
    # Print formatted table
    print(f"{'Class':<40} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print("-" * 70)
    
    for class_name in class_names:
        metrics = report[class_name]
        print(f"{class_name:<40} {metrics['precision']:>10.2%}  {metrics['recall']:>10.2%}  {metrics['f1-score']:>10.2%}  {int(metrics['support']):>8,}")
    
    print("-" * 70)
    print(f"{'Accuracy':<40} {'':<12} {'':<12} {report['accuracy']:>10.2%}  {int(report['macro avg']['support']):>8,}")
    print(f"{'Macro Avg':<40} {report['macro avg']['precision']:>10.2%}  {report['macro avg']['recall']:>10.2%}  {report['macro avg']['f1-score']:>10.2%}  {int(report['macro avg']['support']):>8,}")
    print(f"{'Weighted Avg':<40} {report['weighted avg']['precision']:>10.2%}  {report['weighted avg']['recall']:>10.2%}  {report['weighted avg']['f1-score']:>10.2%}  {int(report['weighted avg']['support']):>8,}")
    
    # Analyze confusion patterns
    print("\n" + "="*70)
    print("CONFUSION ANALYSIS")
    print("="*70)
    
    for i, true_class in enumerate(class_names):
        print(f"\n{true_class}:")
        
        # Get misclassifications
        true_mask = all_labels == i
        if true_mask.sum() == 0:
            continue
        
        preds_for_class = all_preds[true_mask]
        
        # Count predictions
        unique, counts = np.unique(preds_for_class, return_counts=True)
        total = len(preds_for_class)
        
        for pred_idx, count in sorted(zip(unique, counts), key=lambda x: x[1], reverse=True):
            pct = count / total * 100
            pred_class = class_names[pred_idx]
            
            if pred_idx == i:
                print(f"  ✅ Correctly classified: {count:,} / {total:,} ({pct:.1f}%)")
            else:
                print(f"  ❌ Misclassified as {pred_class}: {count:,} / {total:,} ({pct:.1f}%)")
    
    # Save detailed report
    with open('evaluation_report.txt', 'w') as f:
        f.write("="*70 + "\n")
        f.write("MODEL EVALUATION REPORT\n")
        f.write("="*70 + "\n\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Epoch: {epoch}\n")
        f.write(f"Overall Accuracy: {accuracy:.2f}%\n\n")
        f.write(classification_report(all_labels, all_preds, target_names=class_names, digits=4))
    
    print("\n✅ Saved detailed report to: evaluation_report.txt")
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE")
    print("="*70)
    
    return accuracy, cm, report


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data-dir', type=str, 
                       default=r'C:\Users\ceaza\Documents\thesis\kpmp_patches')
    parser.add_argument('--split', type=str, default='val', choices=['val', 'test'])
    parser.add_argument('--use-macenko', action='store_true', default=True)
    
    args = parser.parse_args()
    
    evaluate_model(args.checkpoint, args.data_dir, args.split, args.use_macenko)
