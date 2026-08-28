"""
Machine Learning Training & Cross-Validation Evaluation
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import PROCESSED_DATA_DIR, PLOTS_DIR, METRICS_DIR
from src.ml_models import run_classification_cv, run_regression_cv, save_confusion_matrices

def main():
    print("[INFO] Loading features dataset for model training...")
    csv_path = os.path.join(PROCESSED_DATA_DIR, "features_dataset.csv")
    if not os.path.exists(csv_path):
        print("[ERROR] features_dataset.csv not found.")
        return
        
    df = pd.read_csv(csv_path)
    clean_df = df.dropna(subset=["target", "hb"]).copy()
    print(f"[INFO] Clean samples available for cross-validation: {len(clean_df)}")
    
    ignore = ["country", "patient_id", "sex", "hb", "target"]
    feature_cols = [c for c in clean_df.columns if c not in ignore]
    
    X = clean_df[feature_cols]
    y = clean_df["target"].astype(int)
    y_hb = clean_df["hb"].astype(float)
    
    print("\n[INFO] Running 5-Fold Stratified Cross-Validation for Classification...")
    df_cls = run_classification_cv(X, y)
    
    cls_csv = os.path.join(METRICS_DIR, "classification_results.csv")
    df_cls.to_csv(cls_csv, index=False)
    
    # Pretty print with percentage (%) for easy understanding
    df_cls_display = df_cls.copy()
    for col in ["Accuracy", "Sensitivity", "Specificity", "Precision", "ROC-AUC"]:
        df_cls_display[col] = df_cls_display[col].apply(lambda x: f"{x * 100:.2f}%")
        
    print("\n--- Classification Performance ---")
    print(df_cls_display.to_string(index=False))
    
    print("\n[INFO] Running 5-Fold Cross-Validation for Hemoglobin Level Regression...")
    df_reg = run_regression_cv(X, y_hb)
    print("\n--- Regression Performance ---")
    print(df_reg.to_string(index=False))
    
    reg_csv = os.path.join(METRICS_DIR, "regression_results.csv")
    df_reg.to_csv(reg_csv, index=False)
    
    # Save plots
    cm_path = save_confusion_matrices(X, y)
    print(f"\n[INFO] Confusion matrices saved to: {cm_path}")
    
    plt.figure(figsize=(10, 5))
    sns.barplot(x="Model", y="Accuracy", data=df_cls, hue="Model", palette="Blues_r", legend=False)
    plt.ylim(0, 1.0)
    plt.title("Model Accuracy Comparison (5-Fold Stratified CV)")
    plt.ylabel("Accuracy Score")
    plt.xticks(rotation=15)
    
    for idx, row in df_cls.reset_index().iterrows():
        plt.text(idx, row["Accuracy"] + 0.02, f"{row['Accuracy']*100:.1f}%", ha='center')
        
    plt.tight_layout()
    comp_plot = os.path.join(PLOTS_DIR, "classifier_accuracy_comparison.png")
    plt.savefig(comp_plot, dpi=300)
    plt.close()
    print(f"[INFO] Comparison chart saved to: {comp_plot}")

if __name__ == "__main__":
    main()
