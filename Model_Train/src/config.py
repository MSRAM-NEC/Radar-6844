"""
src/config.py — Configuration and Hyperparameters for In-Cabin Radar Occupancy Project

Defines paths, class mappings, feature specifications, split ratios,
and hyperparameter search spaces for ensemble tuning.
"""

import os
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT.parent / "Dataset"

SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"

# Output Artifacts
MODEL_PATH = MODELS_DIR / "trained_model.pkl"
ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
FEATURE_COLS_PATH = MODELS_DIR / "feature_columns.json"

# Results / Plots
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PATH = RESULTS_DIR / "feature_importance.png"
CLASS_DISTRIBUTION_PATH = RESULTS_DIR / "class_distribution.png"
CORRELATION_HEATMAP_PATH = RESULTS_DIR / "correlation_heatmap.png"
CLASSIFICATION_REPORT_PATH = RESULTS_DIR / "classification_report.txt"

# Logs
LOG_FILE_PATH = LOGS_DIR / "training.log"

# Dataset File to Class Name Mapping
CLASS_FILE_MAPPING = {
    "Driver.csv": "Driver",
    "Passenger_seat.csv": "Passenger Seat",
    "Middle_Seat.csv": "Middle Seat",
    "Driver_back.csv": "Driver Rear",
    "Passenger_back.csv": "Passenger Rear",
    "Empty_Cabin.csv": "Empty Cabin",
}

# Radar Point Cloud CSV Columns
RAW_COLUMNS = [
    "timestamp",
    "frame_number",
    "point_index",
    "x",
    "y",
    "z",
    "doppler",
    "range_m",
    "snr",
    "elevation_rad",
    "azimuth_rad",
]

# Random state for reproducibility
RANDOM_STATE = 42

# Train / Validation / Test Split Ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Hyperparameter search config
N_ITER_SEARCH = 8
CV_FOLDS = 3
