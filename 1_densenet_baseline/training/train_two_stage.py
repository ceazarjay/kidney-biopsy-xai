"""
Two-Stage Transfer Learning for KPMP
Per Methodology Section 3.5.1

Stage 1: Feature Extraction (Frozen backbone)
Stage 2: Fine-tuning (Unfreeze top layers)
"""

import subprocess
import sys
from pathlib import Path

print("="*70)
print("TWO-STAGE TRANSFER LEARNING")
print("="*70)
print()
print("Per Methodology Section 3.5.1:")
print()
print("Stage 1: Feature Extraction (10-20 epochs)")
print("  - Freeze all convolutional layers")
print("  - Train only classification head")
print("  - Learning rate: 0.001")
print("  - Goal: Adapt classifier to kidney pathology")
print()
print("Stage 2: Fine-tuning (30-50 epochs)")
print("  - Unfreeze top convolutional blocks")
print("  - Fine-tune high-level features")
print("  - Learning rate: 0.0001")
print("  - Goal: Refine features for renal tissue")
print()
print("="*70)
print()

# Check Macenko setup
macenko_ref = Path('./macenko_references/references.json')
if not macenko_ref.exists():
    print("⚠️  Macenko references not found!")
    print("Run: python setup_macenko_v2.py")
    print()
    response = input("Continue WITHOUT Macenko? (y/n): ")
    if response.lower() != 'y':
        print("Setup Macenko first, then run this script.")
        sys.exit(0)
    use_macenko = False
else:
    print("✅ Macenko references found")
    use_macenko = True

print()
print("="*70)
print("STAGE 1: FEATURE EXTRACTION")
print("="*70)
print()

stage1_cmd = [
    "python", "train.py",
    "--data-dir", r"C:\Users\ceaza\Documents\thesis\kpmp_patches",
    "--split-file", "data_splits.json",
    "--backbone", "densenet121",
    "--epochs", "15",  # Stage 1: 15 epochs
    "--batch-size", "80",
    "--lr", "0.001",  # Higher LR for classifier training
    "--num-workers", "8",
    "--dropout", "0.6",
    "--output-dir", "./outputs/stage1_frozen",
    "--use-class-weights",
    "--use-balanced-sampling",
    "--freeze-backbone",  # KEY: Freeze backbone!
]

if use_macenko:
    stage1_cmd.extend([
        "--use-macenko",
        "--macenko-references", "./macenko_references/references.json"
    ])

print("Starting Stage 1...")
print("Expected time: ~6 hours (15 epochs × 24 min)")
print()
print("Command:")
print(" ".join(stage1_cmd))
print()

try:
    subprocess.run(stage1_cmd, check=True)
except KeyboardInterrupt:
    print("\n⚠️  Stage 1 interrupted by user")
    sys.exit(0)
except subprocess.CalledProcessError as e:
    print(f"\n❌ Stage 1 failed: {e}")
    sys.exit(1)

print()
print("="*70)
print("✅ STAGE 1 COMPLETE!")
print("="*70)
print()
print("Stage 1 model saved to: outputs/stage1_frozen/best_model.pth")
print()

# Check if user wants to continue to Stage 2
response = input("Continue to Stage 2 (Fine-tuning)? (y/n): ")
if response.lower() != 'y':
    print("Stopping. Run Stage 2 manually when ready.")
    sys.exit(0)

print()
print("="*70)
print("STAGE 2: FINE-TUNING")
print("="*70)
print()

stage2_cmd = [
    "python", "train.py",
    "--data-dir", r"C:\Users\ceaza\Documents\thesis\kpmp_patches",
    "--split-file", "data_splits.json",
    "--backbone", "densenet121",
    "--epochs", "40",  # Stage 2: 40 epochs
    "--batch-size", "80",
    "--lr", "0.0001",  # Lower LR for fine-tuning
    "--num-workers", "8",
    "--dropout", "0.6",
    "--output-dir", "./outputs/stage2_finetuned",
    "--use-class-weights",
    "--use-balanced-sampling",
    "--unfreeze-layers", "4",  # Unfreeze top 4 dense blocks
    "--resume", "./outputs/stage1_frozen/best_model.pth",  # Load Stage 1 weights
]

if use_macenko:
    stage2_cmd.extend([
        "--use-macenko",
        "--macenko-references", "./macenko_references/references.json"
    ])

print("Starting Stage 2...")
print("Expected time: ~16 hours (40 epochs × 24 min)")
print()
print("Command:")
print(" ".join(stage2_cmd))
print()

try:
    subprocess.run(stage2_cmd, check=True)
except KeyboardInterrupt:
    print("\n⚠️  Stage 2 interrupted by user")
    sys.exit(0)
except subprocess.CalledProcessError as e:
    print(f"\n❌ Stage 2 failed: {e}")
    sys.exit(1)

print()
print("="*70)
print("✅ TWO-STAGE TRAINING COMPLETE!")
print("="*70)
print()
print("Stage 1 (Frozen):     outputs/stage1_frozen/")
print("Stage 2 (Fine-tuned): outputs/stage2_finetuned/")
print()
print("Compare results to see improvement from fine-tuning!")
print()