import cv2
import numpy as np

def apply_bilateral_filter(img, d=9, sigma_color=75, sigma_space=75):
    """Smooths noise while preserving structural edges and vascular lines."""
    if img is None:
        return None
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    filtered = cv2.bilateralFilter(bgr, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return cv2.cvtColor(filtered, cv2.COLOR_BGR2RGB)

def apply_clahe(img, clip_limit=2.0, tile_size=(8, 8)):
    """Applies CLAHE on the Lightness channel of LAB color space to normalize lighting."""
    if img is None:
        return None
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l_eq = clahe.apply(l)
    
    merged = cv2.merge((l_eq, a, b))
    enhanced_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)

def extract_color_spaces(img):
    """Converts RGB input to HSV, CIELAB, and YCrCb representations."""
    if img is None:
        return {}
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return {
        "RGB": img,
        "HSV": cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV),
        "LAB": cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB),
        "YCrCb": cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb),
        "GRAY": cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    }

def preprocess_pipeline(img):
    """Standard pipeline: Bilateral filtering followed by CLAHE enhancement."""
    if img is None:
        return None
    denoised = apply_bilateral_filter(img)
    enhanced = apply_clahe(denoised)
    return enhanced
