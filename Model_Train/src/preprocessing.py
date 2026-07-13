"""
src/preprocessing.py — Data Loading, Cleaning, Encoding, Splitting, and Scaling

Handles loading dataset CSV files, extracting aggregated frame features,
removing invalid or duplicate frames, encoding multi-class occupancy labels,
stratified 70/15/15 train/val/test splitting, and feature standardization.
"""

import json
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Any
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from src import config
from src.feature_extraction import extract_features_from_dataframe

logger = logging.getLogger(__name__)


def load_raw_dataset_and_extract_features(
    dataset_dir: Path = config.DATASET_DIR,
    class_mapping: Dict[str, str] = config.CLASS_FILE_MAPPING,
) -> pd.DataFrame:
    """
    Load all occupancy CSV files from the dataset directory, extract frame-level
    features for each class, and combine them into a single dataset.

    Args:
        dataset_dir: Directory containing raw occupancy CSV files.
        class_mapping: Mapping from CSV filename to human-readable class name.

    Returns:
        Combined DataFrame containing frame features and target occupancy_class.
    """
    frame_dfs: List[pd.DataFrame] = []

    for filename, class_name in class_mapping.items():
        file_path = dataset_dir / filename
        if not file_path.exists():
            logger.warning("Dataset file not found: %s — skipping class '%s'", file_path, class_name)
            continue

        logger.info("Loading dataset file: %s (Class: %s)", file_path.name, class_name)
        try:
            df_raw = pd.read_csv(file_path)
            if df_raw.empty:
                logger.warning("File %s is empty — skipping", file_path.name)
                continue

            # Extract frame-level aggregated features
            df_frame = extract_features_from_dataframe(df_raw, show_progress=False)
            df_frame["occupancy_class"] = class_name
            df_frame["source_file"] = filename
            frame_dfs.append(df_frame)
            logger.info("Extracted %d frame samples for class '%s'", len(df_frame), class_name)
        except Exception as e:
            logger.error("Failed to process %s: %s", file_path, e, exc_info=True)

    if not frame_dfs:
        raise RuntimeError(f"No valid dataset CSV files loaded from {dataset_dir}")

    full_df = pd.concat(frame_dfs, ignore_index=True)
    logger.info("Combined dataset contains %d total frame samples across %d classes.",
                len(full_df), full_df["occupancy_class"].nunique())
    return full_df


def clean_dataframe(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """
    Clean dataset by handling NaNs, infinite values, invalid frames, and duplicates.

    Args:
        df: Raw combined frame DataFrame.
        feature_cols: Numerical feature column names.

    Returns:
        Cleaned DataFrame.
    """
    initial_len = len(df)

    # 1. Replace inf / -inf with NaN, then impute with 0.0
    df = df.copy()
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    df[feature_cols] = df[feature_cols].fillna(0.0)

    # 2. Filter invalid frames (must have at least 1 point)
    if "num_points" in df.columns:
        df = df[df["num_points"] > 0]

    # 3. Drop exact duplicate feature frames
    df = df.drop_duplicates(subset=feature_cols, keep="first")

    dropped = initial_len - len(df)
    if dropped > 0:
        logger.info("Cleaned dataset: removed %d invalid/duplicate frames (%d remaining)",
                    dropped, len(df))
    return df.reset_index(drop=True)


def prepare_datasets(
    df: pd.DataFrame,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    List[str], LabelEncoder, StandardScaler
]:
    """
    Execute complete preprocessing pipeline:
      - Feature/target separation
      - Label encoding
      - Stratified 70/15/15 train/validation/test split
      - Feature standardization

    Args:
        df: Combined cleaned dataset DataFrame.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, feature_cols, label_encoder, scaler
    """
    # Identify feature columns (exclude IDs, metadata, and labels)
    exclude_cols = {"frame_number", "occupancy_class", "source_file"}
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    logger.info("Cleaning dataset and selecting %d numerical features...", len(feature_cols))
    df_clean = clean_dataframe(df, feature_cols)

    X = df_clean[feature_cols].to_numpy(dtype=np.float32)
    y_raw = df_clean["occupancy_class"].to_numpy()

    # Encode target labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    classes = label_encoder.classes_
    logger.info("Encoded %d occupancy classes: %s", len(classes), list(classes))

    # Save feature columns and encoder
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.FEATURE_COLS_PATH, "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)
    joblib.dump(label_encoder, config.ENCODER_PATH)

    # Stratified Split: 70% Train, 30% Temp -> 15% Val, 15% Test
    logger.info("Splitting dataset into 70%% Train, 15%% Val, 15%% Test...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=0.30,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=0.50,
        random_state=config.RANDOM_STATE,
        stratify=y_temp,
    )

    logger.info("Split sizes -> Train: %d | Val: %d | Test: %d",
                len(X_train), len(X_val), len(X_test))

    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, config.SCALER_PATH)
    logger.info("StandardScaler fitted on Train set and saved to %s", config.SCALER_PATH)

    return (
        X_train_scaled, X_val_scaled, X_test_scaled,
        y_train, y_val, y_test,
        feature_cols, label_encoder, scaler
    )
