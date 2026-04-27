"""
Create Macenko Reference Images Figure for Thesis
Shows the 6 reference images used for stain normalization
"""

import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

# Reference image paths (adjust if needed)
references = {
    'PAS': r'C:\Users\ceaza\Documents\thesis\macenko_references/PAS_reference.png',
    'H&E': r'C:\Users\ceaza\Documents\thesis\macenko_references/HE_reference.png',
    'Trichrome': r'C:\Users\ceaza\Documents\thesis\macenko_references/TRI_reference.png',
    'Silver': r'C:\Users\ceaza\Documents\thesis\macenko_references/SIL_reference.png',
    'Toluidine Blue': r'C:\Users\ceaza\Documents\thesis\macenko_references/TOL_reference.png',
    'Frozen': r'C:\Users\ceaza\Documents\thesis\macenko_references/FRZ_reference.png'
}

# Create figure with 2 rows, 3 columns
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
axes = axes.flatten()

fig.suptitle('Macenko Stain Normalization Reference Images', 
             fontsize=16, fontweight='bold', y=0.98)

for idx, (stain_name, img_path) in enumerate(references.items()):
    try:
        # Load image
        img = Image.open(img_path)
        img_array = np.array(img)
        
        # Display
        axes[idx].imshow(img_array)
        axes[idx].set_title(stain_name, fontsize=14, fontweight='bold')
        axes[idx].axis('off')
        
    except Exception as e:
        print(f"Error loading {stain_name}: {e}")
        axes[idx].text(0.5, 0.5, f'{stain_name}\nNot Found', 
                      ha='center', va='center', fontsize=12)
        axes[idx].axis('off')

plt.tight_layout()
plt.savefig('thesis_figures/macenko_reference_images.png', dpi=300, bbox_inches='tight')
print("Saved reference images figure to: thesis_figures/macenko_reference_images.png")
plt.show()