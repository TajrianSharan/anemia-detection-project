"""
Feature Correlation & Statistical Analysis with Hemoglobin
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import PROCESSED_DATA_DIR, PLOTS_DIR, METRICS_DIR

def main():
    print("[INFO] Loading extracted features dataset...")
    csv_path = os.path.join(PROCESSED_DATA_DIR, "features_dataset.csv")
    if not os.path.exists(csv_path):
        print("[ERROR] features_dataset.csv not found. Run 04_extract_features.py first.")
        return
        
    df = pd.read_csv(csv_path)
    clean_df = df.dropna(subset=["hb"]).copy()
    
    ignore = ["country", "patient_id", "age", "sex", "hb", "target"]
    feat_cols = [c for c in clean_df.columns if c not in ignore]
    
    corr_map = {}
    for col in feat_cols:
        corr_map[col] = clean_df[col].corr(clean_df["hb"])
        
    df_corr = pd.DataFrame(list(corr_map.items()), columns=["Feature", "Pearson_Corr"])
    df_corr["Abs_Corr"] = df_corr["Pearson_Corr"].abs()
    df_corr = df_corr.sort_values(by="Abs_Corr", ascending=False).drop(columns=["Abs_Corr"])
    
    print("\n--- Top 10 Features Correlated with Hemoglobin (Hb) ---")
    print(df_corr.head(10).to_string(index=False))
    
    out_csv = os.path.join(METRICS_DIR, "feature_correlations.csv")
    df_corr.to_csv(out_csv, index=False)
    print(f"\n[INFO] Correlation table saved to: {out_csv}")
    
    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    top_10 = df_corr.head(10)
    colors = ['#c0392b' if x > 0 else '#2980b9' for x in top_10["Pearson_Corr"]]
    sns.barplot(x="Pearson_Corr", y="Feature", data=top_10, ax=axes[0, 0], palette=colors)
    axes[0, 0].set_title("Top 10 Feature Correlations with Hemoglobin")
    axes[0, 0].set_xlabel("Pearson Correlation (r)")
    
    if "mean_a" in clean_df.columns:
        sns.regplot(x="mean_a", y="hb", data=clean_df, ax=axes[0, 1], color='#c0392b', scatter_kws={'alpha': 0.6})
        axes[0, 1].set_title("Conjunctival Redness (LAB a*) vs Hemoglobin")
        axes[0, 1].set_xlabel("Mean a* Channel Value")
        axes[0, 1].set_ylabel("Laboratory Hb (g/dL)")
        
    if "erythema_index" in clean_df.columns:
        sns.regplot(x="erythema_index", y="hb", data=clean_df, ax=axes[1, 0], color='#d35400', scatter_kws={'alpha': 0.6})
        axes[1, 0].set_title("Erythema Index vs Hemoglobin")
        axes[1, 0].set_xlabel("Erythema Index [log10(R) - log10(G)]")
        axes[1, 0].set_ylabel("Laboratory Hb (g/dL)")
        
    if "mean_a" in clean_df.columns and "target" in clean_df.columns:
        sns.boxplot(x="target", y="mean_a", data=clean_df, ax=axes[1, 1], palette=["#27ae60", "#e74c3c"])
        axes[1, 1].set_title("Conjunctival Redness: Normal vs Anemic")
        axes[1, 1].set_xticklabels(["Normal (0)", "Anemic (1)"])
        axes[1, 1].set_xlabel("Diagnosis")
        axes[1, 1].set_ylabel("Mean a*")
        
    plt.tight_layout()
    plot_path = os.path.join(PLOTS_DIR, "feature_correlations.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[INFO] Correlation plots saved to: {plot_path}")

if __name__ == "__main__":
    main()
