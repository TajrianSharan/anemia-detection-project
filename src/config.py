import os

# Project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset paths
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

ITALY_DIR = os.path.join(RAW_DATA_DIR, "Italy")
INDIA_DIR = os.path.join(RAW_DATA_DIR, "India")

# Output directories
RESULTS_DIR = os.path.join(BASE_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")

for folder in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, PLOTS_DIR, METRICS_DIR]:
    os.makedirs(folder, exist_ok=True)

# Image acquisition resolution
IMAGE_WIDTH = 1067
IMAGE_HEIGHT = 800

# Diagnostic thresholds based on WHO criteria
ANEMIA_THRESHOLD_OVERALL = 11.5
ANEMIA_THRESHOLD_MALE = 13.0
ANEMIA_THRESHOLD_FEMALE = 12.0

# Experiment parameters
RANDOM_STATE = 42
CV_FOLDS = 5
