"""
Interactive & Batch Prediction Pipeline
Allows testing any specific patient interactively or evaluating all 218 patients at once.
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor

from src.config import PROCESSED_DATA_DIR, PLOTS_DIR, RANDOM_STATE
from src.data_loader import load_dataset, load_patient_data
from src.preprocessing import apply_bilateral_filter, apply_clahe
from src.segmentation import color_threshold_segmentation, get_roi
from src.feature_extractor import extract_color_features, extract_glcm_features

def train_production_models(csv_path):
    df = pd.read_csv(csv_path).dropna(subset=["target", "hb"])
    ignore = ["country", "patient_id", "sex", "hb", "target"]
    feat_cols = [c for c in df.columns if c not in ignore]
    
    X = df[feat_cols]
    y_cls = df["target"].astype(int)
    y_reg = df["hb"].astype(float)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    clf = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    clf.fit(X_scaled, y_cls)
    
    reg = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=RANDOM_STATE)
    reg.fit(X_scaled, y_reg)
    
    return clf, reg, scaler, feat_cols

def predict_patient(img, clf, reg, scaler, feat_cols, manual_mask=None):
    denoised = apply_bilateral_filter(img)
    enhanced = apply_clahe(denoised)
    
    seg_mask = manual_mask if manual_mask is not None else color_threshold_segmentation(enhanced)
    roi = get_roi(enhanced, seg_mask)
    
    c_feats = extract_color_features(enhanced, seg_mask)
    t_feats = extract_glcm_features(enhanced, seg_mask)
    
    f_dict = {}
    f_dict.update(c_feats)
    f_dict.update(t_feats)
    
    vec = pd.DataFrame([[f_dict.get(c, 0.0) for c in feat_cols]], columns=feat_cols)
    vec_scaled = scaler.transform(vec)
    
    pred_label = clf.predict(vec_scaled)[0]
    pred_probs = clf.predict_proba(vec_scaled)[0]
    pred_hb = reg.predict(vec_scaled)[0]
    
    return {
        "label": pred_label,
        "anemia_prob": pred_probs[1] * 100,
        "normal_prob": pred_probs[0] * 100,
        "predicted_hb": pred_hb,
        "mask": seg_mask,
        "roi": roi,
        "features": f_dict
    }

def save_patient_report(sample, res, img, out_path):
    diagnosis = "ANEMIA DETECTED" if res["label"] == 1 else "NORMAL (HEALTHY)"
    conf = res["anemia_prob"] if res["label"] == 1 else res["normal_prob"]
    
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    
    # 1. Input Image
    axes[0, 0].imshow(img)
    actual_diag = 'Anemic' if sample.get('target') == 1 else ('Normal' if sample.get('target') == 0 else 'Unknown')
    axes[0, 0].set_title(f"Patient ID: {sample['patient_id']} ({sample['country']})\nActual State: {actual_diag}")
    axes[0, 0].axis('off')
    
    # 2. Extracted ROI
    axes[0, 1].imshow(res["roi"])
    axes[0, 1].set_title(f"Segmented Conjunctiva ROI\nRedness (a*): {res['features'].get('mean_a', 0):.2f}")
    axes[0, 1].axis('off')
    
    # 3. Confidence Bar
    bar_colors = ['#27ae60', '#e74c3c']
    bars = axes[1, 0].bar(["Normal", "Anemic"], [res["normal_prob"], res["anemia_prob"]], color=bar_colors, width=0.45)
    axes[1, 0].set_ylim(0, 100)
    axes[1, 0].set_ylabel("Confidence (%)")
    axes[1, 0].set_title("AI Diagnostic Probabilities")
    for b in bars:
        yv = b.get_height()
        axes[1, 0].text(b.get_x() + b.get_width()/2.0, yv + 2, f"{yv:.1f}%", ha='center', fontweight='bold')
        
    # 4. Prescription Summary Card
    axes[1, 1].axis('off')
    act_hb = f"{sample['hb']} g/dL" if pd.notna(sample.get('hb')) else "Not Recorded"
    card_text = (
        f"====================================\n"
        f"     AI CLINICAL DIAGNOSTIC REPORT  \n"
        f"====================================\n\n"
        f"Patient ID      : {sample['patient_id']} ({sample['country']})\n"
        f"Age / Gender    : {sample.get('age', 'N/A')} yrs / {sample.get('sex', 'N/A')}\n\n"
        f"Actual Lab Hb   : {act_hb}\n"
        f"Predicted Hb    : {res['predicted_hb']:.2f} g/dL\n\n"
        f"Diagnosis       : {diagnosis}\n"
        f"Confidence Score: {conf:.1f}%\n"
        f"Erythema Index  : {res['features'].get('erythema_index', 0):.4f}\n"
        f"Conjunctiva a*  : {res['features'].get('mean_a', 0):.2f}\n"
        f"===================================="
    )
    axes[1, 1].text(0.05, 0.5, card_text, fontsize=11, family='monospace', verticalalignment='center',
                     bbox=dict(boxstyle='round,pad=1', facecolor='#f8f9fa', edgecolor='#ced4da'))
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def main():
    print("=" * 60)
    print("  AI ANEMIA DIAGNOSTIC SYSTEM (INDIVIDUAL & BATCH PREDICTION)")
    print("=" * 60)
    
    csv_path = os.path.join(PROCESSED_DATA_DIR, "features_dataset.csv")
    if not os.path.exists(csv_path):
        print("[ERROR] features_dataset.csv not found.")
        return
        
    clf, reg, scaler, feat_cols = train_production_models(csv_path)
    df = load_dataset()
    
    # Check arguments
    patient_query = "2"
    country_query = "Italy"
    
    if len(sys.argv) > 1:
        patient_query = sys.argv[1]
        if len(sys.argv) > 2:
            country_query = sys.argv[2]
            
    try:
        pid_int = int(patient_query)
        match = df[(df["patient_id"] == pid_int) & (df["country"].str.lower() == country_query.lower())]
        if len(match) == 0:
            match = df[df["patient_id"] == pid_int]
    except ValueError:
        match = df[df["has_image"]].iloc[:1]
        
    if len(match) == 0:
        print(f"[ERROR] Patient ID '{patient_query}' not found.")
        return
        
    sample = match.iloc[0]
    img, _, _, mask = load_patient_data(sample)
    
    if img is None:
        print(f"[ERROR] Could not load image for Patient ID {sample['patient_id']}.")
        return
        
    res = predict_patient(img, clf, reg, scaler, feat_cols, manual_mask=mask)
    
    print(f"\n[INFO] Evaluating Patient {sample['patient_id']} ({sample['country']})...")
    actual_hb = f"{sample['hb']} g/dL" if pd.notna(sample['hb']) else "N/A"
    actual_status = 'Anemic' if sample['target'] == 1 else ('Normal' if sample['target'] == 0 else 'Unknown')
    print(f"  - Actual Blood Hb : {actual_hb} | Actual Clinical State: {actual_status}")
    
    diag_str = "ANEMIC" if res["label"] == 1 else "NORMAL"
    conf_val = res["anemia_prob"] if res["label"] == 1 else res["normal_prob"]
    print(f"  - AI Prediction   : {diag_str} (Confidence: {conf_val:.1f}%)")
    print(f"  - Estimated Hb    : {res['predicted_hb']:.2f} g/dL")
    print(f"  - Redness (a*)    : {res['features'].get('mean_a', 'N/A')}")
    
    report_file = os.path.join(PLOTS_DIR, f"patient_{sample['patient_id']}_{sample['country']}_report.png")
    save_patient_report(sample, res, img, report_file)
    print(f"\n[SUCCESS] Patient report card saved: {report_file}")
    
    default_report = os.path.join(PLOTS_DIR, "prediction_sample_report.png")
    save_patient_report(sample, res, img, default_report)
    
    print("\n" + "-" * 60)
    print("  TIPS: To test any specific patient in viva / presentation, run:")
    print("        python 07_predict_pipeline.py <Patient_ID> <Country>")
    print("  Examples:")
    print("        python 07_predict_pipeline.py 10 Italy")
    print("        python 07_predict_pipeline.py 25 India")
    print("-" * 60)

if __name__ == "__main__":
    main()
