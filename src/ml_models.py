import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
)

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

from src.config import PLOTS_DIR, RANDOM_STATE, CV_FOLDS

def get_classifiers():
    return {
        "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "SVM (Linear)": SVC(kernel='linear', random_state=RANDOM_STATE),
        "SVM (RBF)": SVC(kernel='rbf', random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE)
    }

def get_regressors():
    return {
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "SVR (RBF)": SVR(kernel='rbf', C=10.0, epsilon=0.1),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=6, random_state=RANDOM_STATE)
    }

def run_classification_cv(X, y, folds=CV_FOLDS):
    """
    Evaluates classifiers using Stratified K-Fold Cross Validation.
    NOTE: StandardScaler is fitted strictly on X_train of each fold to prevent Data Leakage.
    """
    models = get_classifiers()
    results = []
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    
    for name, clf in models.items():
        preds = np.zeros(len(y))
        scores = np.zeros(len(y))
        
        for tr_idx, te_idx in skf.split(X, y):
            X_tr, X_te = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
            y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
            
            # Fit scaler ONLY on training fold (Zero Data Leakage)
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_tr)
            X_te_scaled = scaler.transform(X_te)
            
            clf.fit(X_tr_scaled, y_tr)
            preds[te_idx] = clf.predict(X_te_scaled)
            
            # Decision function or probability for ROC-AUC
            if hasattr(clf, "decision_function"):
                scores[te_idx] = clf.decision_function(X_te_scaled)
            elif hasattr(clf, "predict_proba"):
                scores[te_idx] = clf.predict_proba(X_te_scaled)[:, 1]
            else:
                scores[te_idx] = preds[te_idx]
                
        acc = accuracy_score(y, preds)
        rec = recall_score(y, preds, zero_division=0)
        prec = precision_score(y, preds, zero_division=0)
        f1 = f1_score(y, preds, zero_division=0)
        auc = roc_auc_score(y, scores) if len(np.unique(y)) > 1 else 0.0
        
        cm = confusion_matrix(y, preds)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        spec = float(tn) / float(tn + fp) if (tn + fp) > 0 else 0.0
        
        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Sensitivity": round(rec, 4),
            "Specificity": round(spec, 4),
            "Precision": round(prec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(auc, 4)
        })
        
    return pd.DataFrame(results).sort_values(by="F1-Score", ascending=False)

def run_regression_cv(X, y_hb, folds=CV_FOLDS):
    """
    Evaluates regression models for continuous Hemoglobin estimation.
    NOTE: StandardScaler is fitted strictly on X_train of each fold to prevent Data Leakage.
    """
    models = get_regressors()
    results = []
    kf = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    
    for name, reg in models.items():
        preds = np.zeros(len(y_hb))
        
        for tr_idx, te_idx in kf.split(X):
            X_tr, X_te = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
            y_tr, y_te = y_hb.iloc[tr_idx], y_hb.iloc[te_idx]
            
            # Fit scaler ONLY on training fold
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_tr)
            X_te_scaled = scaler.transform(X_te)
            
            reg.fit(X_tr_scaled, y_tr)
            preds[te_idx] = reg.predict(X_te_scaled)
            
        mae = mean_absolute_error(y_hb, preds)
        rmse = np.sqrt(mean_squared_error(y_hb, preds))
        r2 = r2_score(y_hb, preds)
        
        results.append({
            "Model": name,
            "MAE (g/dL)": round(mae, 4),
            "RMSE (g/dL)": round(rmse, 4),
            "R2 Score": round(r2, 4)
        })
        
    return pd.DataFrame(results).sort_values(by="MAE (g/dL)")

def save_confusion_matrices(X, y, folds=CV_FOLDS):
    models = get_classifiers()
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    
    fig, axes = plt.subplots(1, len(models), figsize=(20, 3.5))
    for idx, (name, clf) in enumerate(models.items()):
        preds = np.zeros(len(y))
        for tr_idx, te_idx in skf.split(X, y):
            X_tr, X_te = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
            y_tr = y.iloc[tr_idx]
            
            scaler = StandardScaler()
            X_tr_scaled = scaler.fit_transform(X_tr)
            X_te_scaled = scaler.transform(X_te)
            
            clf.fit(X_tr_scaled, y_tr)
            preds[te_idx] = clf.predict(X_te_scaled)
            
        cm = confusion_matrix(y, preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False)
        axes[idx].set_title(name, fontsize=10)
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")
        axes[idx].set_xticklabels(["Normal", "Anemic"])
        axes[idx].set_yticklabels(["Normal", "Anemic"])
        
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, "confusion_matrices.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path
