"""
Grad-CAM Visualization for Kidney Biopsy Classification
Visualizes which regions the model focuses on for predictions
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import json
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from models import create_model
from kpmp_dataset import KPMPDataset
import torchvision.transforms as transforms


class GradCAM:
    """Grad-CAM implementation for CNNs"""
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_image, class_idx=None):
        """Generate Grad-CAM heatmap"""
        # Forward pass
        model_output = self.model(input_image)
        
        if class_idx is None:
            class_idx = model_output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(model_output)
        one_hot[0][class_idx] = 1
        model_output.backward(gradient=one_hot, retain_graph=True)
        
        # Generate CAM
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        
        for i in range(self.activations.shape[1]):
            self.activations[:, i, :, :] *= pooled_gradients[i]
        
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        heatmap = F.relu(heatmap)
        heatmap /= torch.max(heatmap)
        
        return heatmap.cpu().numpy(), class_idx


def overlay_heatmap(img, heatmap, alpha=0.4, colormap=cv2.COLORMAP_JET):
    """Overlay heatmap on image"""
    # Resize heatmap to match image size
    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # Apply colormap
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), colormap)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    
    # Overlay
    overlayed = cv2.addWeighted(img, 1-alpha, heatmap_colored, alpha, 0)
    
    return overlayed, heatmap_colored


def visualize_gradcam(checkpoint_path, patches_dir, num_samples=12, output_dir='./gradcam_results', use_macenko=True):
    """
    Visualize Grad-CAM for kidney biopsy model
    
    Args:
        checkpoint_path: Path to model checkpoint
        patches_dir: Path to patches directory
        num_samples: Number of samples to visualize
        output_dir: Where to save visualizations
        use_macenko: Whether to use Macenko normalization (default: True)
    """
    print("="*70)
    print("GRAD-CAM VISUALIZATION")
    print("="*70)
    print()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    print("Loading model...")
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
    
    # Get target layer (last conv layer in DenseNet)
    # Access through backbone since model is wrapped in KPMPClassifier
    if hasattr(model, 'backbone'):
        target_layer = model.backbone.features[-1]  # DenseNet features through backbone
    else:
        target_layer = model.features[-1]  # Direct DenseNet
    
    # Create Grad-CAM
    grad_cam = GradCAM(model, target_layer)
    
    # Load Macenko normalizer if requested
    macenko_normalizer = None
    if use_macenko:
        print("\nLoading Macenko normalizer...")
        try:
            import json
            with open('./macenko_references/references.json', 'r') as f:
                refs = json.load(f)
            from macenko_normalizer import MacenkoNormalizer
            macenko_normalizer = MacenkoNormalizer(refs)
            print("✅ Macenko normalizer loaded")
        except Exception as e:
            print(f"⚠️  Could not load Macenko normalizer: {e}")
            print("   Continuing without Macenko normalization")
            use_macenko = False
    
    # Load dataset
    print("\nLoading validation dataset...")
    
    # Simple transforms for visualization
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_dataset = KPMPDataset(
        root_dir=patches_dir,
        split='val',
        split_file='data_splits.json',
        transform=transform,
        augment=False,
        macenko_normalizer=macenko_normalizer,
        use_macenko=use_macenko
    )
    
    class_names = val_dataset.CLASS_NAMES
    print(f"Classes: {class_names}")
    print()
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Sample patches from each class
    print("Generating Grad-CAM visualizations...")
    samples_per_class = num_samples // 4
    
    visualizations = []
    
    for class_idx, class_name in enumerate(class_names):
        # Get patches from this class
        class_patches = [i for i, p in enumerate(val_dataset.patches) if p['label'] == class_idx]
        
        # Sample random patches
        import random
        random.seed(42)
        selected = random.sample(class_patches, min(samples_per_class, len(class_patches)))
        
        for idx in selected[:samples_per_class]:
            # Load original image
            patch_info = val_dataset.patches[idx]
            original_img = Image.open(patch_info['path']).convert('RGB')
            original_np = np.array(original_img)
            
            # Get model input
            input_tensor, label = val_dataset[idx]
            input_tensor = input_tensor.unsqueeze(0).to(device)
            
            # Generate Grad-CAM
            with torch.no_grad():
                output = model(input_tensor)
                pred_class = output.argmax(dim=1).item()
                confidence = F.softmax(output, dim=1)[0][pred_class].item()
            
            heatmap, _ = grad_cam.generate_cam(input_tensor, class_idx=pred_class)
            
            # Overlay heatmap
            overlayed, heatmap_colored = overlay_heatmap(original_np, heatmap)
            
            # Store visualization
            visualizations.append({
                'original': original_np,
                'heatmap': heatmap_colored,
                'overlayed': overlayed,
                'true_label': class_name,
                'pred_label': class_names[pred_class],
                'confidence': confidence,
                'correct': (pred_class == class_idx)
            })
    
    # Create visualization grid
    print(f"\nCreating visualization grid with {len(visualizations)} samples...")
    
    n_samples = len(visualizations)
    n_cols = 3  # original, heatmap, overlayed
    n_rows = n_samples
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3*n_rows))
    
    for idx, vis in enumerate(visualizations):
        # Original
        axes[idx, 0].imshow(vis['original'])
        axes[idx, 0].set_title(f"Original\nTrue: {vis['true_label']}", fontsize=9)
        axes[idx, 0].axis('off')
        
        # Heatmap
        axes[idx, 1].imshow(vis['heatmap'])
        axes[idx, 1].set_title("Grad-CAM Heatmap", fontsize=9)
        axes[idx, 1].axis('off')
        
        # Overlayed
        axes[idx, 2].imshow(vis['overlayed'])
        title_color = 'green' if vis['correct'] else 'red'
        title = f"Pred: {vis['pred_label']}\nConf: {vis['confidence']:.2%}"
        axes[idx, 2].set_title(title, fontsize=9, color=title_color)
        axes[idx, 2].axis('off')
    
    plt.tight_layout()
    
    # Save
    output_file = output_path / 'gradcam_visualization.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Saved visualization to: {output_file}")
    
    # Also create individual high-res versions
    print("\nSaving individual visualizations...")
    for idx, vis in enumerate(visualizations):
        fig_single, axes_single = plt.subplots(1, 3, figsize=(12, 4))
        
        axes_single[0].imshow(vis['original'])
        axes_single[0].set_title(f"Original - True: {vis['true_label']}", fontsize=12)
        axes_single[0].axis('off')
        
        axes_single[1].imshow(vis['heatmap'])
        axes_single[1].set_title("Grad-CAM Heatmap", fontsize=12)
        axes_single[1].axis('off')
        
        axes_single[2].imshow(vis['overlayed'])
        title = f"Prediction: {vis['pred_label']} ({vis['confidence']:.1%})"
        color = 'green' if vis['correct'] else 'red'
        axes_single[2].set_title(title, fontsize=12, color=color)
        axes_single[2].axis('off')
        
        plt.tight_layout()
        
        single_file = output_path / f'gradcam_{idx:02d}_{vis["true_label"]}.png'
        plt.savefig(single_file, dpi=200, bbox_inches='tight')
        plt.close()
    
    print(f"✅ Saved {len(visualizations)} individual visualizations")
    
    # Print summary
    correct = sum(1 for v in visualizations if v['correct'])
    accuracy = correct / len(visualizations) * 100
    
    print()
    print("="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total samples: {len(visualizations)}")
    print(f"Correct predictions: {correct} / {len(visualizations)} ({accuracy:.1f}%)")
    print()
    print("Grad-CAM shows which regions the model focuses on:")
    print("  - Red/Yellow: High importance regions")
    print("  - Blue/Purple: Low importance regions")
    print()
    print("Check the visualizations to see if the model is:")
    print("  ✅ Focusing on tissue structures (good!)")
    print("  ❌ Focusing on background/artifacts (bad!)")
    print()
    print(f"Output directory: {output_path.absolute()}")
    print("="*70)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate Grad-CAM visualizations')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--patches-dir', type=str, 
                       default=r'C:\Users\ceaza\Documents\thesis\kpmp_patches',
                       help='Path to patches directory')
    parser.add_argument('--num-samples', type=int, default=12,
                       help='Number of samples to visualize')
    parser.add_argument('--output-dir', type=str, default='./gradcam_results',
                       help='Output directory')
    
    args = parser.parse_args()
    
    visualize_gradcam(
        checkpoint_path=args.checkpoint,
        patches_dir=args.patches_dir,
        num_samples=args.num_samples,
        output_dir=args.output_dir
    )