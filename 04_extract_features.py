"""
Feature Extraction across Dataset (Ground Truth Masks + Automated Segmentation Masks)
"""

import os
import pandas as pd
import numpy as np
from src.config import PROCESSED_DATA_DIR
from src.data_loader import load_dataset, load_patient_data
from src.preprocessing import apply_bilateral_filter, apply_clahe
from src.segmentation import color_threshold_segmentation
from src.feature_extractor import extract_patient_features

def main():
    print("[INFO] Loading dataset for feature extraction...")
    df = load_dataset()
    if len(df) == 0:
        print("[ERROR] Dataset metadata not loaded.")
        return
        
    gt_records = []
    auto_records = []
    
    print(f"[INFO] Extracting features for {len(df)} patients (both Ground Truth and Automated masks)...")
    
    for _, row in df.iterrows():
        img, _, _, comb_mask = load_patient_data(row)
        if img is None:
            continue
            
        # 1. Feature extraction using Ground-Truth mask (isolating feature predictive power)
        if comb_mask is not None and np.sum(comb_mask) > 0:
            f_gt = extract_patient_features(img, comb_mask, metadata=row.to_dict())
            if f_gt:
                gt_records.append(f_gt)
                
        # 2. Feature extraction using Automated segmentation mask (Color Thresholding)
        enhanced = apply_clahe(apply_bilateral_filter(img))
        auto_mask = color_threshold_segmentation(enhanced)
        if auto_mask is not None and np.sum(auto_mask) > 0:
            f_auto = extract_patient_features(img, auto_mask, metadata=row.to_dict())
            if f_auto:
                auto_records.append(f_auto)
                
    df_gt = pd.DataFrame(gt_records)
    df_auto = pd.DataFrame(auto_records)
    
    # Save standard feature dataset (Ground Truth) and Automated dataset
    out_gt = os.path.join(PROCESSED_DATA_DIR, "features_dataset.csv")
    df_gt.to_csv(out_gt, index=False)
    
    out_auto = os.path.join(PROCESSED_DATA_DIR, "features_dataset_automated.csv")
    df_auto.to_csv(out_auto, index=False)
    
    print(f"[INFO] Ground-Truth feature matrix saved to: {out_gt} ({len(df_gt)} samples)")
    print(f"[INFO] Automated-Segmentation feature matrix saved to: {out_auto} ({len(df_auto)} samples)")

if __name__ == "__main__":
    main()
