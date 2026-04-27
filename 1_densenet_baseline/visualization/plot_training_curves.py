"""
Generate Training Curves from Training Log
Creates publication-quality plots for thesis
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def parse_training_log(log_file):
    """Parse training log to extract metrics"""
    
    epochs = []
    train_loss = []
    train_acc = []
    val_loss = []
    val_acc = []
    learning_rates = []
    
    with open(log_file, 'r', encoding='utf-8') as f:
        for line in f:
            # Look for epoch summary lines
            # Example: Epoch 1/40 | Time: 3429.8s | LR: 0.000100 | Train Loss: 0.4840 | Train Acc: 58.99% | Val Loss: 1.6024 | Val Acc: 43.62%
            
            if 'Epoch' in line and 'Train Loss' in line:
                try:
                    # Extract epoch number
                    epoch_match = re.search(r'Epoch (\d+)/\d+', line)
                    if epoch_match:
                        epoch = int(epoch_match.group(1))
                        epochs.append(epoch)
                    
                    # Extract learning rate
                    lr_match = re.search(r'LR: ([\d.]+)', line)
                    if lr_match:
                        lr = float(lr_match.group(1))
                        learning_rates.append(lr)
                    
                    # Extract train loss
                    train_loss_match = re.search(r'Train Loss: ([\d.]+)', line)
                    if train_loss_match:
                        tl = float(train_loss_match.group(1))
                        train_loss.append(tl)
                    
                    # Extract train accuracy
                    train_acc_match = re.search(r'Train Acc: ([\d.]+)%', line)
                    if train_acc_match:
                        ta = float(train_acc_match.group(1))
                        train_acc.append(ta)
                    
                    # Extract val loss
                    val_loss_match = re.search(r'Val Loss: ([\d.]+)', line)
                    if val_loss_match:
                        vl = float(val_loss_match.group(1))
                        val_loss.append(vl)
                    
                    # Extract val accuracy
                    val_acc_match = re.search(r'Val Acc: ([\d.]+)%', line)
                    if val_acc_match:
                        va = float(val_acc_match.group(1))
                        val_acc.append(va)
                        
                except Exception as e:
                    print(f"Error parsing line: {line}")
                    print(f"Error: {e}")
                    continue
    
    return epochs, train_loss, train_acc, val_loss, val_acc, learning_rates


def plot_training_curves(epochs, train_loss, train_acc, val_loss, val_acc, output_file='training_curves.png'):
    """Generate publication-quality training curves"""
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Two-Stage Transfer Learning: Training Curves', fontsize=16, fontweight='bold', y=0.995)
    
    # Colors
    train_color = '#2E86AB'  # Blue
    val_color = '#A23B72'    # Purple
    
    # Plot 1: Train Loss
    ax1 = axes[0, 0]
    ax1.plot(epochs, train_loss, color=train_color, linewidth=2, label='Train Loss', marker='o', markersize=3)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training Loss', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=11)
    
    # Plot 2: Validation Loss
    ax2 = axes[0, 1]
    ax2.plot(epochs, val_loss, color=val_color, linewidth=2, label='Val Loss', marker='s', markersize=3)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Validation Loss', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=11)
    
    # Find best epoch (lowest val loss)
    best_epoch = epochs[np.argmin(val_loss)]
    best_val_loss = min(val_loss)
    ax2.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5, linewidth=1.5, label=f'Best (Epoch {best_epoch})')
    ax2.legend(fontsize=11)
    
    # Plot 3: Train Accuracy
    ax3 = axes[1, 0]
    ax3.plot(epochs, train_acc, color=train_color, linewidth=2, label='Train Acc', marker='o', markersize=3)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Accuracy (%)', fontsize=12)
    ax3.set_title('Training Accuracy', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=11)
    
    # Plot 4: Validation Accuracy
    ax4 = axes[1, 1]
    ax4.plot(epochs, val_acc, color=val_color, linewidth=2, label='Val Acc', marker='s', markersize=3)
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Accuracy (%)', fontsize=12)
    ax4.set_title('Validation Accuracy', fontsize=13, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # Mark best validation accuracy
    best_val_acc_epoch = epochs[np.argmax(val_acc)]
    best_val_acc = max(val_acc)
    ax4.axvline(x=best_val_acc_epoch, color='red', linestyle='--', alpha=0.5, linewidth=1.5, label=f'Best: {best_val_acc:.2f}% (Epoch {best_val_acc_epoch})')
    ax4.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✅ Saved training curves to: {output_file}")
    
    return best_epoch, best_val_loss, best_val_acc_epoch, best_val_acc


def plot_combined_metrics(epochs, train_loss, train_acc, val_loss, val_acc, output_file='training_metrics_combined.png'):
    """Create combined plot with loss and accuracy on same axes"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Stage 2 Fine-Tuning: Training Metrics', fontsize=16, fontweight='bold')
    
    # Plot 1: Loss (Train + Val)
    ax1.plot(epochs, train_loss, color='#2E86AB', linewidth=2, label='Train Loss', marker='o', markersize=3, alpha=0.8)
    ax1.plot(epochs, val_loss, color='#A23B72', linewidth=2, label='Val Loss', marker='s', markersize=3, alpha=0.8)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training vs Validation Loss', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=11, loc='upper right')
    
    # Mark best val loss
    best_epoch = epochs[np.argmin(val_loss)]
    ax1.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
    
    # Plot 2: Accuracy (Train + Val)
    ax2.plot(epochs, train_acc, color='#2E86AB', linewidth=2, label='Train Acc', marker='o', markersize=3, alpha=0.8)
    ax2.plot(epochs, val_acc, color='#A23B72', linewidth=2, label='Val Acc', marker='s', markersize=3, alpha=0.8)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training vs Validation Accuracy', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=11, loc='lower right')
    
    # Mark best val acc
    best_val_acc_epoch = epochs[np.argmax(val_acc)]
    best_val_acc = max(val_acc)
    ax2.axvline(x=best_val_acc_epoch, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
    ax2.text(best_val_acc_epoch, best_val_acc-2, f'Best: {best_val_acc:.2f}%\n(Epoch {best_val_acc_epoch})', 
             ha='center', va='top', fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved combined metrics to: {output_file}")


def plot_train_val_gap(epochs, train_acc, val_acc, output_file='train_val_gap.png'):
    """Plot the train-validation accuracy gap to show overfitting"""
    
    gap = [t - v for t, v in zip(train_acc, val_acc)]
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    ax.plot(epochs, gap, color='#E63946', linewidth=2.5, marker='o', markersize=4, label='Train-Val Gap')
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.3)
    ax.fill_between(epochs, gap, alpha=0.3, color='#E63946')
    
    ax.set_xlabel('Epoch', fontsize=13)
    ax.set_ylabel('Accuracy Gap (%)', fontsize=13)
    ax.set_title('Train-Validation Accuracy Gap (Overfitting Indicator)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=12)
    
    # Annotate final gap
    final_gap = gap[-1]
    ax.text(epochs[-1], final_gap, f'{final_gap:.1f}%', ha='left', va='bottom', fontsize=11, 
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved train-val gap plot to: {output_file}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate training curves from log file')
    parser.add_argument('--log-file', type=str, required=True, help='Path to training_log.txt')
    parser.add_argument('--output-dir', type=str, default='.', help='Output directory for plots')
    
    args = parser.parse_args()
    
    print("="*70)
    print("TRAINING CURVES GENERATOR")
    print("="*70)
    print()
    
    # Parse log file
    print(f"Reading training log: {args.log_file}")
    epochs, train_loss, train_acc, val_loss, val_acc, learning_rates = parse_training_log(args.log_file)
    
    print(f"✅ Parsed {len(epochs)} epochs")
    print()
    
    if len(epochs) == 0:
        print("❌ No training data found in log file!")
        exit(1)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate plots
    print("Generating plots...")
    print()
    
    # 1. Four-panel plot
    best_epoch, best_val_loss, best_val_acc_epoch, best_val_acc = plot_training_curves(
        epochs, train_loss, train_acc, val_loss, val_acc,
        output_file=output_dir / 'training_curves.png'
    )
    
    # 2. Combined plot
    plot_combined_metrics(
        epochs, train_loss, train_acc, val_loss, val_acc,
        output_file=output_dir / 'training_metrics_combined.png'
    )
    
    # 3. Train-val gap plot
    plot_train_val_gap(
        epochs, train_acc, val_acc,
        output_file=output_dir / 'train_val_gap.png'
    )
    
    # Summary
    print()
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total epochs: {len(epochs)}")
    print(f"Best validation loss: {best_val_loss:.4f} (Epoch {best_epoch})")
    print(f"Best validation accuracy: {best_val_acc:.2f}% (Epoch {best_val_acc_epoch})")
    print(f"Final train accuracy: {train_acc[-1]:.2f}%")
    print(f"Final val accuracy: {val_acc[-1]:.2f}%")
    print(f"Final train-val gap: {train_acc[-1] - val_acc[-1]:.2f}%")
    print()
    print(f"✅ All plots saved to: {output_dir.absolute()}")
    print("="*70)
