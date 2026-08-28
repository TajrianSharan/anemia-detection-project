"""
Step 8: CNN-Based Anemia Classification using Conjunctiva Images
CNN Architecture: Conv2D -> MaxPooling -> Conv2D -> MaxPooling -> Flatten -> Dense
Dataset: Eyes-Defy-Anemia (Italy + India cohorts, N=218)
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score,
    f1_score, roc_auc_score, confusion_matrix
)

from src.config import PROCESSED_DATA_DIR, PLOTS_DIR, RANDOM_STATE, CV_FOLDS
from src.data_loader import load_dataset, load_patient_data
from src.preprocessing import apply_bilateral_filter, apply_clahe
from src.segmentation import color_threshold_segmentation, get_roi

# ─────────────────────────────────────────────
# 1. Dataset Class
# ─────────────────────────────────────────────

class ConjunctivaDataset(Dataset):
    """
    Loads conjunctiva ROI images and their corresponding Anemia labels.
    Each image is resized to 64x64 and normalized to [0, 1].
    """
    def __init__(self, images, labels):
        self.images = images   # numpy array: (N, 3, 64, 64)
        self.labels = labels   # numpy array: (N,) binary labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = torch.tensor(self.images[idx], dtype=torch.float32)
        lbl = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, lbl


# ─────────────────────────────────────────────
# 2. CNN Architecture
# ─────────────────────────────────────────────

class AnemiaCNN(nn.Module):
    """
    Simple 2-block CNN for binary anemia classification.

    Architecture:
        Input: (batch, 3, 64, 64)
        Block 1: Conv2d(3->32, 3x3) -> ReLU -> MaxPool(2x2)  -> (batch, 32, 31, 31)
        Block 2: Conv2d(32->64, 3x3) -> ReLU -> MaxPool(2x2) -> (batch, 64, 14, 14)
        Block 3: Conv2d(64->128, 3x3) -> ReLU -> MaxPool(2x2) -> (batch, 128, 6, 6)
        Flatten -> FC(128*6*6 -> 256) -> ReLU -> Dropout(0.5) -> FC(256->2)
    """
    def __init__(self):
        super(AnemiaCNN, self).__init__()

        # Convolutional Block 1
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Convolutional Block 2
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Convolutional Block 3
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Activation and Regularization
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.5)

        # Fully Connected Layers
        # Input size: 64x64 -> pool1 -> 32x32 -> pool2 -> 16x16 -> pool3 -> 8x8
        # So flattened size = 128 channels * 8 * 8 = 8192
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 2)   # 2 output classes: Normal=0, Anemic=1

    def forward(self, x):
        # Block 1: Convolution + ReLU + MaxPooling
        x = self.pool1(self.relu(self.conv1(x)))

        # Block 2: Convolution + ReLU + MaxPooling
        x = self.pool2(self.relu(self.conv2(x)))

        # Block 3: Convolution + ReLU + MaxPooling
        x = self.pool3(self.relu(self.conv3(x)))

        # Flatten the feature maps to a 1D vector (128 * 8 * 8 = 8192)
        x = x.view(x.size(0), -1)

        # Fully Connected Layers
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


# ─────────────────────────────────────────────
# 3. Dataset Loading & Preprocessing
# ─────────────────────────────────────────────

def load_cnn_dataset(img_size=64):
    """
    Loads all patient images, segments the conjunctiva ROI,
    resizes to (img_size x img_size), and returns as numpy arrays.
    """
    df = load_dataset()
    df_valid = df[df["has_image"] & df["hb"].notna() & df["target"].notna()].reset_index(drop=True)

    images = []
    labels = []
    patient_ids = []

    print(f"[INFO] Loading and preprocessing {len(df_valid)} patient images for CNN...")
    for i, (_, row) in enumerate(df_valid.iterrows()):
        img, _, _, mask = load_patient_data(row)
        if img is None:
            continue

        # Preprocess: denoise + enhance
        denoised = apply_bilateral_filter(img)
        enhanced = apply_clahe(denoised)

        # Segment conjunctiva ROI using automated color thresholding
        seg_mask = mask if mask is not None else color_threshold_segmentation(enhanced)
        roi = get_roi(enhanced, seg_mask)

        # Resize ROI to fixed size for CNN input
        roi_resized = cv2.resize(roi, (img_size, img_size))

        # Normalize pixel values to [0, 1] and convert to (C, H, W) format
        roi_norm = roi_resized.astype(np.float32) / 255.0
        roi_chw = np.transpose(roi_norm, (2, 0, 1))   # (H, W, C) -> (C, H, W)

        images.append(roi_chw)
        labels.append(int(row["target"]))
        patient_ids.append(row["patient_id"])

        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(df_valid)} patients...")

    print(f"[INFO] Total images loaded for CNN: {len(images)}")
    return np.array(images), np.array(labels)


# ─────────────────────────────────────────────
# 4. Training & Evaluation Functions
# ─────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for imgs, lbls in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, lbls)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = softmax(outputs)
            preds = torch.argmax(probs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())
            all_labels.extend(lbls.numpy())

    return np.array(all_preds), np.array(all_probs), np.array(all_labels)


# ─────────────────────────────────────────────
# 5. 5-Fold Cross Validation
# ─────────────────────────────────────────────

def run_cnn_cv(images, labels, folds=CV_FOLDS, epochs=20, batch_size=16):
    """
    Runs 5-Fold Stratified Cross Validation for the CNN model.
    Reports: Accuracy, Sensitivity, Specificity, F1-Score, ROC-AUC.
    """
    device = torch.device("cpu")
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)

    fold_results = []
    all_train_losses = []

    print(f"\n[INFO] Running {folds}-Fold Cross Validation on CNN (Device: CPU)...")
    print(f"       Epochs per fold: {epochs} | Batch size: {batch_size}")
    print("-" * 60)

    for fold, (tr_idx, te_idx) in enumerate(skf.split(images, labels)):
        print(f"\n  [Fold {fold + 1}/{folds}] Training CNN...")

        X_tr, X_te = images[tr_idx], images[te_idx]
        y_tr, y_te = labels[tr_idx], labels[te_idx]

        train_dataset = ConjunctivaDataset(X_tr, y_tr)
        test_dataset = ConjunctivaDataset(X_te, y_te)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        model = AnemiaCNN().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

        epoch_losses = []
        for epoch in range(epochs):
            loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            scheduler.step()
            epoch_losses.append(loss)
            if (epoch + 1) % 5 == 0:
                print(f"    Epoch [{epoch + 1:2d}/{epochs}]  Loss: {loss:.4f}")

        all_train_losses.append(epoch_losses)

        preds, probs, true_labels = evaluate(model, test_loader, device)

        acc = accuracy_score(true_labels, preds)
        sens = recall_score(true_labels, preds, zero_division=0)
        prec = precision_score(true_labels, preds, zero_division=0)
        f1 = f1_score(true_labels, preds, zero_division=0)
        auc = roc_auc_score(true_labels, probs) if len(np.unique(true_labels)) > 1 else 0.0

        cm = confusion_matrix(true_labels, preds)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        spec = float(tn) / float(tn + fp) if (tn + fp) > 0 else 0.0

        print(f"    Fold {fold + 1} Results -> Acc: {acc:.4f} | Sens: {sens:.4f} | Spec: {spec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

        fold_results.append({
            "Fold": fold + 1,
            "Accuracy": round(acc, 4),
            "Sensitivity": round(sens, 4),
            "Specificity": round(spec, 4),
            "Precision": round(prec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(auc, 4)
        })

    return pd.DataFrame(fold_results), all_train_losses


# ─────────────────────────────────────────────
# 6. Save Results and Plots
# ─────────────────────────────────────────────

def save_cnn_results(df_results, all_train_losses):
    # Summary
    summary = {
        "Metric": ["Accuracy", "Sensitivity", "Specificity", "Precision", "F1-Score", "ROC-AUC"],
        "Mean": [
            round(df_results["Accuracy"].mean(), 4),
            round(df_results["Sensitivity"].mean(), 4),
            round(df_results["Specificity"].mean(), 4),
            round(df_results["Precision"].mean(), 4),
            round(df_results["F1-Score"].mean(), 4),
            round(df_results["ROC-AUC"].mean(), 4),
        ],
        "Std": [
            round(df_results["Accuracy"].std(), 4),
            round(df_results["Sensitivity"].std(), 4),
            round(df_results["Specificity"].std(), 4),
            round(df_results["Precision"].std(), 4),
            round(df_results["F1-Score"].std(), 4),
            round(df_results["ROC-AUC"].std(), 4),
        ]
    }
    df_summary = pd.DataFrame(summary)
    df_summary["Percentage"] = df_summary["Mean"].apply(lambda x: f"{x * 100:.2f}%")

    print("\n" + "=" * 60)
    print("  CNN 5-Fold Cross Validation Summary")
    print("=" * 60)
    print(df_summary.to_string(index=False))

    # Save CSV
    out_csv = os.path.join(PROCESSED_DATA_DIR, "cnn_results.csv")
    df_results.to_csv(out_csv, index=False)
    print(f"\n[INFO] Per-fold CNN results saved to: {out_csv}")

    # Plot training loss curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    for i, losses in enumerate(all_train_losses):
        axes[0].plot(range(1, len(losses) + 1), losses, label=f"Fold {i + 1}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("CNN Training Loss per Fold")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    metrics = ["Accuracy", "Sensitivity", "Specificity", "F1-Score", "ROC-AUC"]
    means = [df_results[m].mean() for m in metrics]
    axes[1].bar(metrics, means, color=["#3498db", "#e74c3c", "#2ecc71", "#9b59b6", "#f39c12"], width=0.5)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("Score")
    axes[1].set_title("CNN Mean Performance (5-Fold CV)")
    for i, v in enumerate(means):
        axes[1].text(i, v + 0.02, f"{v:.3f}", ha='center', fontsize=9, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    out_plot = os.path.join(PLOTS_DIR, "cnn_performance.png")
    plt.savefig(out_plot, dpi=300)
    plt.close()
    print(f"[INFO] CNN performance plot saved to: {out_plot}")

    return df_summary


# ─────────────────────────────────────────────
# 7. Main
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  STEP 8: CNN-BASED ANEMIA CLASSIFICATION")
    print("  Architecture: Conv -> MaxPool -> Conv -> MaxPool -> Dense")
    print("=" * 60)

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    # Load dataset
    images, labels = load_cnn_dataset(img_size=64)

    if len(images) == 0:
        print("[ERROR] No images loaded. Check dataset path.")
        return

    print(f"\n[INFO] Dataset shape: {images.shape}")
    print(f"[INFO] Class distribution -> Normal: {(labels==0).sum()} | Anemic: {(labels==1).sum()}")

    # Run 5-Fold CV
    df_results, train_losses = run_cnn_cv(images, labels, folds=CV_FOLDS, epochs=20, batch_size=16)

    # Save and display results
    df_summary = save_cnn_results(df_results, train_losses)


if __name__ == "__main__":
    main()
