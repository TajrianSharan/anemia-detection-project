import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

def extract_color_features(img, mask):
    """Computes color statistics across RGB, HSV, LAB, and YCrCb within the masked region."""
    if img is None or mask is None or np.sum(mask) == 0:
        return {}
        
    m = (mask > 0)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    
    r = img[:, :, 0][m]
    g = img[:, :, 1][m]
    b = img[:, :, 2][m]
    
    h = hsv[:, :, 0][m]
    s = hsv[:, :, 1][m]
    v = hsv[:, :, 2][m]
    
    l = lab[:, :, 0][m]
    a = lab[:, :, 1][m]
    b_lab = lab[:, :, 2][m]
    
    y = ycrcb[:, :, 0][m]
    cr = ycrcb[:, :, 1][m]
    cb = ycrcb[:, :, 2][m]
    
    mean_r = np.mean(r)
    mean_g = np.mean(g)
    mean_b = np.mean(b)
    
    rg_ratio = (mean_r / (mean_g + 1e-6))
    erythema = np.log10(mean_r + 1e-6) - np.log10(mean_g + 1e-6)
    
    return {
        "mean_R": round(float(mean_r), 3),
        "std_R": round(float(np.std(r)), 3),
        "mean_G": round(float(mean_g), 3),
        "std_G": round(float(np.std(g)), 3),
        "mean_B": round(float(mean_b), 3),
        "std_B": round(float(np.std(b)), 3),
        "rg_ratio": round(float(rg_ratio), 4),
        "erythema_index": round(float(erythema), 4),
        "mean_H": round(float(np.mean(h)), 3),
        "mean_S": round(float(np.mean(s)), 3),
        "std_S": round(float(np.std(s)), 3),
        "mean_V": round(float(np.mean(v)), 3),
        "mean_L": round(float(np.mean(l)), 3),
        "mean_a": round(float(np.mean(a)), 3),
        "std_a": round(float(np.std(a)), 3),
        "median_a": round(float(np.median(a)), 3),
        "mean_b_lab": round(float(np.mean(b_lab)), 3),
        "mean_Cr": round(float(np.mean(cr)), 3),
        "std_Cr": round(float(np.std(cr)), 3),
        "mean_Cb": round(float(np.mean(cb)), 3)
    }

def extract_glcm_features(img, mask):
    """Computes Gray-Level Co-occurrence Matrix texture descriptors."""
    if img is None or mask is None or np.sum(mask) == 0:
        return {}
        
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    y_idx, x_idx = np.where(mask > 0)
    if len(y_idx) == 0:
        return {}
        
    y_min, y_max = np.min(y_idx), np.max(y_idx)
    x_min, x_max = np.min(x_idx), np.max(x_idx)
    roi_gray = gray[y_min:y_max+1, x_min:x_max+1]
    
    glcm = graycomatrix(roi_gray, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], levels=256, symmetric=True, normed=True)
    
    return {
        "glcm_contrast": round(float(np.mean(graycoprops(glcm, 'contrast'))), 4),
        "glcm_dissimilarity": round(float(np.mean(graycoprops(glcm, 'dissimilarity'))), 4),
        "glcm_homogeneity": round(float(np.mean(graycoprops(glcm, 'homogeneity'))), 4),
        "glcm_energy": round(float(np.mean(graycoprops(glcm, 'energy'))), 4),
        "glcm_correlation": round(float(np.mean(graycoprops(glcm, 'correlation'))), 4),
        "glcm_asm": round(float(np.mean(graycoprops(glcm, 'ASM'))), 4)
    }

def extract_patient_features(img, mask, metadata=None):
    """Combines metadata, color stats, and GLCM texture features into one dictionary."""
    color_dict = extract_color_features(img, mask)
    texture_dict = extract_glcm_features(img, mask)
    
    feats = {}
    if metadata is not None:
        for k in ["country", "patient_id", "age", "sex", "hb", "target"]:
            if k in metadata:
                feats[k] = metadata[k]
                
    feats.update(color_dict)
    feats.update(texture_dict)
    return feats
