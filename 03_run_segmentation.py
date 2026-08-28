"""
Conjunctiva Segmentation Benchmark against Ground Truth Masks
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.config import PLOTS_DIR, METRICS_DIR
from src.data_loader import load_dataset, load_patient_data
from src.segmentation import (
    color_threshold_segmentation,
    otsu_segmentation,
    kmeans_segmentation,
    get_roi
)
from src.evaluation_metrics import get_mask_metrics

def main():
    print("[INFO] Loading dataset for segmentation evaluation...")
    df = load_dataset()
    if len(df) == 0:
        print("[ERROR] No dataset records found.")
        return
        
    valid_df = df[df["has_image"] & (df["has_palpebral"] | df["has_combined"])].copy()
    print(f"[INFO] Evaluating segmentation algorithms across {len(valid_df)} ground-truth samples...")
    
    algorithms = {
        "Color Thresholding": color_threshold_segmentation,
        "Otsu Thresholding (a*)": otsu_segmentation,
        "K-Means Clustering": kmeans_segmentation
    }
    
    scores = {algo: {"iou": [], "dice": [], "precision": [], "recall": []} for algo in algorithms}
    sample_visual = {}
    
    for idx, (_, row) in enumerate(valid_df.iterrows()):
        img, _, _, comb_mask = load_patient_data(row)
        if img is None or comb_mask is None:
            continue
            
        preds = {}
        for name, func in algorithms.items():
            try:
                pred_mask = func(img)
                m = get_mask_metrics(pred_mask, comb_mask)
                scores[name]["iou"].append(m["iou"])
                scores[name]["dice"].append(m["dice"])
                scores[name]["precision"].append(m["precision"])
                scores[name]["recall"].append(m["recall"])
                preds[name] = pred_mask
            except Exception:
                pass
                
        if idx == 0:
            sample_visual = {"img": img, "gt": comb_mask, "preds": preds}
            
    summary = []
    for name, s in scores.items():
        summary.append({
            "Method": name,
            "Mean IoU": round(np.mean(s["iou"]), 4) if s["iou"] else 0.0,
            "Mean Dice": round(np.mean(s["dice"]), 4) if s["dice"] else 0.0,
            "Mean Precision": round(np.mean(s["precision"]), 4) if s["precision"] else 0.0,
            "Mean Recall": round(np.mean(s["recall"]), 4) if s["recall"] else 0.0
        })
        
    df_results = pd.DataFrame(summary).sort_values(by="Mean Dice", ascending=False)
    print("\n--- Segmentation Performance Summary ---")
    print(df_results.to_string(index=False))
    
    out_csv = os.path.join(METRICS_DIR, "segmentation_benchmark.csv")
    df_results.to_csv(out_csv, index=False)
    print(f"\n[INFO] Benchmark metrics saved to: {out_csv}")
    
    if sample_visual:
        img = sample_visual["img"]
        gt = sample_visual["gt"]
        preds = sample_visual["preds"]
        
        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        
        axes[0, 0].imshow(img)
        axes[0, 0].set_title("Input Image")
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(gt, cmap='gray')
        axes[0, 1].set_title("Ground Truth Mask")
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(get_roi(img, gt))
        axes[0, 2].set_title("Ground Truth ROI")
        axes[0, 2].axis('off')
        
        axes[0, 3].barh(df_results["Method"], df_results["Mean Dice"], color=['#2980b9', '#27ae60', '#e67e22'])
        axes[0, 3].set_xlim(0, 1.0)
        axes[0, 3].set_title("Mean Dice Score")
        axes[0, 3].set_xlabel("Dice Index")
        
        col = 0
        for name, p_mask in preds.items():
            axes[1, col].imshow(get_roi(img, p_mask))
            axes[1, col].set_title(f"{name} ROI")
            axes[1, col].axis('off')
            col += 1
            if col >= 4:
                break
                
        if col < 4:
            for j in range(col, 4):
                axes[1, j].axis('off')
                
        plt.tight_layout()
        plot_path = os.path.join(PLOTS_DIR, "segmentation_comparison.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"[INFO] Segmentation plot saved to: {plot_path}")

if __name__ == "__main__":
    main()
