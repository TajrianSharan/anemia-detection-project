import os
import glob
import cv2
import pandas as pd
import numpy as np
from src.config import ITALY_DIR, INDIA_DIR, ANEMIA_THRESHOLD_MALE, ANEMIA_THRESHOLD_FEMALE, ANEMIA_THRESHOLD_OVERALL

def get_anemia_status(hb, sex=None):
    """Determine binary anemia label based on clinical thresholds."""
    if pd.isna(hb):
        return np.nan
    try:
        hb_val = float(hb)
    except (ValueError, TypeError):
        return np.nan

    if isinstance(sex, str) and sex.strip().upper() == 'M':
        return 1 if hb_val < ANEMIA_THRESHOLD_MALE else 0
    elif isinstance(sex, str) and sex.strip().upper() == 'F':
        return 1 if hb_val < ANEMIA_THRESHOLD_FEMALE else 0
    else:
        return 1 if hb_val < ANEMIA_THRESHOLD_OVERALL else 0

def load_dataset(base_raw_dir=None):
    """Load metadata from Italy and India excel sheets and pair with patient image folders."""
    italy_path = os.path.join(base_raw_dir, "Italy") if base_raw_dir else ITALY_DIR
    india_path = os.path.join(base_raw_dir, "India") if base_raw_dir else INDIA_DIR
    
    datasets = [
        ("Italy", italy_path),
        ("India", india_path)
    ]
    
    records = []
    
    for country, path in datasets:
        if not os.path.exists(path):
            continue
            
        excel_files = glob.glob(os.path.join(path, "*.xlsx")) + glob.glob(os.path.join(path, "*.xls"))
        if not excel_files:
            continue
            
        df_meta = pd.read_excel(excel_files[0])
        df_meta.columns = [str(c).strip() for c in df_meta.columns]
        
        id_col = next((c for c in df_meta.columns if c.lower() in ['number', 'id', 'patient']), df_meta.columns[0])
        hb_col = next((c for c in df_meta.columns if 'hb' in c.lower() or 'hgb' in c.lower()), None)
        age_col = next((c for c in df_meta.columns if 'age' in c.lower()), None)
        sex_col = next((c for c in df_meta.columns if 'sex' in c.lower() or 'gender' in c.lower()), None)
        
        for idx, row in df_meta.iterrows():
            patient_id_raw = row[id_col]
            try:
                patient_id = int(patient_id_raw)
            except (ValueError, TypeError):
                patient_id = idx + 1
                
            folder = os.path.join(path, str(patient_id))
            folder_exists = os.path.exists(folder)
            
            orig_path = None
            palpebral_path = None
            forniceal_path = None
            combined_path = None
            
            if folder_exists:
                for f in os.listdir(folder):
                    f_lower = f.lower()
                    full_p = os.path.join(folder, f)
                    
                    if "forniceal_palpebral" in f_lower or "palpebral_forniceal" in f_lower or ("forniceal" in f_lower and "palpebral" in f_lower):
                        combined_path = full_p
                    elif "palpebral" in f_lower:
                        palpebral_path = full_p
                    elif "forniceal" in f_lower:
                        forniceal_path = full_p
                    elif f_lower.endswith(('.jpg', '.jpeg', '.png')):
                        orig_path = full_p
                        
            hb_val = pd.to_numeric(row[hb_col], errors='coerce') if hb_col else np.nan
            age_val = pd.to_numeric(row[age_col], errors='coerce') if age_col else np.nan
            sex_val = str(row[sex_col]).strip().upper() if (sex_col and pd.notna(row[sex_col])) else "UNKNOWN"
            if sex_val not in ['M', 'F']:
                sex_val = "M" if 'm' in sex_val.lower() else ("F" if 'f' in sex_val.lower() else "UNKNOWN")
                
            label = get_anemia_status(hb_val, sex_val)
            
            records.append({
                "country": country,
                "patient_id": patient_id,
                "age": age_val,
                "sex": sex_val,
                "hb": hb_val,
                "target": label,
                "has_image": orig_path is not None,
                "has_palpebral": palpebral_path is not None,
                "has_forniceal": forniceal_path is not None,
                "has_combined": combined_path is not None,
                "image_path": orig_path,
                "palpebral_path": palpebral_path,
                "forniceal_path": forniceal_path,
                "combined_path": combined_path
            })
            
    return pd.DataFrame(records)

def load_patient_data(record, target_shape=(1067, 800)):
    """Read original image and ground truth masks from disk, standardizing dimensions."""
    orig_img = None
    mask_palp = None
    mask_forn = None
    mask_comb = None
    
    # 1. Read masks first to determine resolution
    if record["has_combined"] and os.path.exists(record["combined_path"]):
        m = cv2.imread(record["combined_path"], cv2.IMREAD_GRAYSCALE)
        if m is not None:
            mask_comb = (m > 10).astype(np.uint8) * 255
            
    if record["has_palpebral"] and os.path.exists(record["palpebral_path"]):
        m = cv2.imread(record["palpebral_path"], cv2.IMREAD_GRAYSCALE)
        if m is not None:
            mask_palp = (m > 10).astype(np.uint8) * 255
            
    if record["has_forniceal"] and os.path.exists(record["forniceal_path"]):
        m = cv2.imread(record["forniceal_path"], cv2.IMREAD_GRAYSCALE)
        if m is not None:
            mask_forn = (m > 10).astype(np.uint8) * 255
            
    # Assemble combined mask if not directly present
    if mask_comb is None:
        if mask_palp is not None and mask_forn is not None:
            if mask_palp.shape == mask_forn.shape:
                mask_comb = np.bitwise_or(mask_palp, mask_forn)
            else:
                mask_comb = mask_palp
        elif mask_palp is not None:
            mask_comb = mask_palp

    # Reference resolution from mask
    ref_h, ref_w = None, None
    for m in [mask_comb, mask_palp, mask_forn]:
        if m is not None:
            ref_h, ref_w = m.shape[:2]
            break
            
    # 2. Read image and align with mask dimensions
    if record["has_image"] and os.path.exists(record["image_path"]):
        bgr = cv2.imread(record["image_path"])
        if bgr is not None:
            if ref_w is not None and ref_h is not None and (bgr.shape[0] != ref_h or bgr.shape[1] != ref_w):
                bgr = cv2.resize(bgr, (ref_w, ref_h), interpolation=cv2.INTER_AREA)
            orig_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            
    return orig_img, mask_palp, mask_forn, mask_comb
