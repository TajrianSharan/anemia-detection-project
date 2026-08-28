import cv2
import numpy as np

def postprocess_mask(binary_mask, kernel_size=5, min_area=300):
    """Applies morphological opening/closing and removes small isolated components."""
    if binary_mask is None or np.sum(binary_mask) == 0:
        return binary_mask
        
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    clean = np.zeros_like(binary_mask)
    
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 255
            
    return clean

def color_threshold_segmentation(img):
    """Segmentation based on color bounds in LAB and HSV spaces."""
    if img is None:
        return None
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    
    _, a, _ = cv2.split(lab)
    _, s, v = cv2.split(hsv)
    
    mask = (a > 133) & (s > 30) & (v > 50)
    raw = (mask.astype(np.uint8)) * 255
    return postprocess_mask(raw)

def otsu_segmentation(img):
    """Otsu automated thresholding on the redness (a*) channel."""
    if img is None:
        return None
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    _, a, _ = cv2.split(lab)
    
    blurred = cv2.GaussianBlur(a, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return postprocess_mask(thresh)

def kmeans_segmentation(img, k=3):
    """Fast K-Means clustering in LAB color space; extracts the highest redness cluster."""
    if img is None:
        return None
        
    h, w = img.shape[:2]
    # Downscale for rapid convergence
    small = cv2.resize(img, (w // 4, h // 4))
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    
    pixels = lab.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_RANDOM_CENTERS)
    
    red_cluster = np.argmax(centers[:, 1])
    small_mask = (labels.flatten() == red_cluster).astype(np.uint8) * 255
    small_mask = small_mask.reshape((small.shape[0], small.shape[1]))
    
    # Upscale back to original resolution
    full_mask = cv2.resize(small_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return postprocess_mask(full_mask)

def get_roi(img, mask):
    """Masks original image to keep only conjunctival region."""
    if img is None or mask is None:
        return None
    mask_3d = cv2.merge([mask, mask, mask])
    return cv2.bitwise_and(img, mask_3d)
