"""
Image Preprocessing & Color Space Inspection
"""

import os
import matplotlib.pyplot as plt
from src.config import PLOTS_DIR
from src.data_loader import load_dataset, load_patient_data
from src.preprocessing import apply_bilateral_filter, apply_clahe, extract_color_spaces

def main():
    print("[INFO] Loading sample patient for preprocessing pipeline inspection...")
    df = load_dataset()
    if len(df) == 0:
        print("[ERROR] Dataset metadata is empty.")
        return
        
    sample = df[df["has_image"]].iloc[0]
    img, _, _, _ = load_patient_data(sample)
    
    if img is None:
        print("[ERROR] Could not read image for patient.")
        return
        
    print(f"[INFO] Processing image for Patient {sample['patient_id']} ({sample['country']})")
    
    denoised = apply_bilateral_filter(img)
    enhanced = apply_clahe(denoised)
    spaces = extract_color_spaces(enhanced)
    
    lab_l, lab_a, lab_b = spaces["LAB"][:, :, 0], spaces["LAB"][:, :, 1], spaces["LAB"][:, :, 2]
    hsv_s = spaces["HSV"][:, :, 1]
    y_chan, cr_chan, cb_chan = spaces["YCrCb"][:, :, 0], spaces["YCrCb"][:, :, 1], spaces["YCrCb"][:, :, 2]
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    
    axes[0, 0].imshow(img)
    axes[0, 0].set_title("Original RGB")
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(denoised)
    axes[0, 1].set_title("Bilateral Filtered")
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(enhanced)
    axes[0, 2].set_title("CLAHE Enhanced")
    axes[0, 2].axis('off')
    
    axes[0, 3].imshow(spaces["GRAY"], cmap='gray')
    axes[0, 3].set_title("Grayscale")
    axes[0, 3].axis('off')
    
    axes[1, 0].imshow(lab_l, cmap='gray')
    axes[1, 0].set_title("LAB - L (Lightness)")
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(lab_a, cmap='coolwarm')
    axes[1, 1].set_title("LAB - a* (Redness Index)")
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(lab_b, cmap='viridis')
    axes[1, 2].set_title("LAB - b* (Yellow/Blue)")
    axes[1, 2].axis('off')
    
    axes[1, 3].imshow(hsv_s, cmap='magma')
    axes[1, 3].set_title("HSV - Saturation")
    axes[1, 3].axis('off')
    
    axes[2, 0].imshow(y_chan, cmap='gray')
    axes[2, 0].set_title("YCrCb - Y (Luma)")
    axes[2, 0].axis('off')
    
    axes[2, 1].imshow(cr_chan, cmap='Reds')
    axes[2, 1].set_title("YCrCb - Cr (Red Chrominance)")
    axes[2, 1].axis('off')
    
    axes[2, 2].imshow(cb_chan, cmap='Blues')
    axes[2, 2].set_title("YCrCb - Cb (Blue Chrominance)")
    axes[2, 2].axis('off')
    
    axes[2, 3].hist(img[:, :, 0].ravel(), bins=50, color='red', alpha=0.5, label='R')
    axes[2, 3].hist(img[:, :, 1].ravel(), bins=50, color='green', alpha=0.5, label='G')
    axes[2, 3].hist(img[:, :, 2].ravel(), bins=50, color='blue', alpha=0.5, label='B')
    axes[2, 3].set_title("RGB Pixel Histogram")
    axes[2, 3].legend()
    
    plt.tight_layout()
    plot_path = os.path.join(PLOTS_DIR, "preprocessing_comparison.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[INFO] Preprocessing plot saved to: {plot_path}")

if __name__ == "__main__":
    main()
