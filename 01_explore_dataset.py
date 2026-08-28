"""
Dataset Exploration & Demographics Summary
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import PLOTS_DIR, PROCESSED_DATA_DIR
from src.data_loader import load_dataset

def main():
    print("[INFO] Loading dataset metadata from Italy and India sheets...")
    df = load_dataset()
    
    if len(df) == 0:
        print("[ERROR] No data found. Please ensure 'data/raw/Italy' and 'data/raw/India' folders exist.")
        return
        
    print(f"[INFO] Total patient records loaded: {len(df)}")
    print("\n--- Cohort Breakdown by Country ---")
    print(df["country"].value_counts().to_string())
    
    print("\n--- Gender Distribution ---")
    print(df["sex"].value_counts().to_string())
    
    valid_hb = df["hb"].dropna()
    missing_hb = df[df["hb"].isna()]
    print(f"\n--- Hemoglobin (Hb) Summary ---")
    print(f"Mean Hb: {valid_hb.mean():.2f} g/dL (Min: {valid_hb.min()}, Max: {valid_hb.max()})")
    print(f"Missing Hb records: {len(missing_hb)}")
    if len(missing_hb) > 0:
        for _, r in missing_hb.iterrows():
            print(f"  - Patient ID {r['patient_id']} ({r['country']})")
            
    print("\n--- Clinical Target Distribution ---")
    print(df["target"].value_counts().rename(index={0.0: "Normal", 1.0: "Anemic"}).to_string())
    
    print("\n--- Ground Truth Mask Availability ---")
    print(f"Original Images: {df['has_image'].sum()}")
    print(f"Palpebral Masks: {df['has_palpebral'].sum()}")
    print(f"Forniceal Masks: {df['has_forniceal'].sum()}")
    print(f"Combined Masks:  {df['has_combined'].sum()}")
    
    # Generate visualization plots
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    
    sns.histplot(df["hb"].dropna(), kde=True, ax=axes[0, 0], color='#c0392b', bins=15)
    axes[0, 0].set_title("Distribution of Hemoglobin (Hb)")
    axes[0, 0].set_xlabel("Hemoglobin (g/dL)")
    
    sns.countplot(x="country", hue="target", data=df, ax=axes[0, 1], palette=["#27ae60", "#e74c3c"])
    axes[0, 1].set_title("Anemia Distribution by Cohort")
    axes[0, 1].legend(["Normal", "Anemic"])
    
    sns.scatterplot(x="age", y="hb", hue="sex", data=df, ax=axes[1, 0], palette="Set1", s=60)
    axes[1, 0].set_title("Age vs Hemoglobin Level")
    axes[1, 0].set_xlabel("Age (years)")
    axes[1, 0].set_ylabel("Hb (g/dL)")
    
    sns.countplot(x="sex", hue="target", data=df, ax=axes[1, 1], palette=["#2980b9", "#d35400"])
    axes[1, 1].set_title("Diagnosis by Gender")
    axes[1, 1].legend(["Normal", "Anemic"])
    
    plt.tight_layout()
    plot_path = os.path.join(PLOTS_DIR, "dataset_overview.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\n[INFO] Overview plot saved to: {plot_path}")
    
    csv_path = os.path.join(PROCESSED_DATA_DIR, "dataset_metadata.csv")
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Metadata summary saved to: {csv_path}")

if __name__ == "__main__":
    main()
