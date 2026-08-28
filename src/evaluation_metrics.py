import numpy as np

def compute_iou(mask_pred, mask_gt):
    """Calculate Intersection over Union (Jaccard Index)."""
    p = (mask_pred > 0).astype(bool)
    g = (mask_gt > 0).astype(bool)
    
    intersection = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection) / float(union)

def compute_dice(mask_pred, mask_gt):
    """Calculate Dice Similarity Coefficient."""
    p = (mask_pred > 0).astype(bool)
    g = (mask_gt > 0).astype(bool)
    
    intersection = np.logical_and(p, g).sum()
    total = p.sum() + g.sum()
    
    if total == 0:
        return 1.0 if intersection == 0 else 0.0
    return (2.0 * intersection) / float(total)

def get_mask_metrics(mask_pred, mask_gt):
    """Compute IoU, Dice, Precision, and Recall between predicted and ground truth masks."""
    p = (mask_pred > 0).astype(bool)
    g = (mask_gt > 0).astype(bool)
    
    tp = np.logical_and(p, g).sum()
    fp = np.logical_and(p, np.logical_not(g)).sum()
    fn = np.logical_and(np.logical_not(p), g).sum()
    
    iou = compute_iou(mask_pred, mask_gt)
    dice = compute_dice(mask_pred, mask_gt)
    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    
    return {
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4)
    }
