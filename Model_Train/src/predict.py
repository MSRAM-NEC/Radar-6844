"""
src/predict.py — Prediction Script for In-Cabin Radar Occupancy Classification

Loads trained Stacking Ensemble model and preprocessing artifacts, ingests an
unlabeled radar point cloud CSV file, extracts frame-level geometric and
statistical features, and outputs occupancy predictions per frame with confidence.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
import joblib
import numpy as np
import pandas as pd

from src import config
from src import utils
from src.feature_extraction import extract_features_from_dataframe
from src.preprocessing import clean_dataframe

logger = logging.getLogger(__name__)


def load_artifacts() -> Tuple[Any, Any, Any, List[str]]:
    """
    Load saved model, label encoder, standard scaler, and feature column list.

    Returns:
        Tuple of (model, label_encoder, scaler, feature_cols)
    """
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {config.MODEL_PATH}. Run 'python train.py' first."
        )

    logger.info("Loading model artifacts from %s...", config.MODELS_DIR)
    model = joblib.load(config.MODEL_PATH)
    label_encoder = joblib.load(config.ENCODER_PATH)
    scaler = joblib.load(config.SCALER_PATH)

    with open(config.FEATURE_COLS_PATH, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)

    return model, label_encoder, scaler, feature_cols


def predict_from_csv(
    csv_path: Path,
    output_csv: Path = None,
) -> pd.DataFrame:
    """
    Run occupancy classification on an unannotated point cloud CSV file.

    Args:
        csv_path: Path to input point cloud CSV file.
        output_csv: Optional destination path to save predictions CSV.

    Returns:
        DataFrame containing Frame Number, Predicted Class, and Confidence Score.
    """
    logger = utils.setup_logging()
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV file not found: {csv_path}")

    logger.info("Reading raw point cloud data from: %s", csv_path)
    df_raw = pd.read_csv(csv_path)

    if df_raw.empty:
        raise ValueError(f"Input CSV file {csv_path} is empty.")

    # 1. Extract frame-level aggregated features
    logger.info("Extracting frame-level features...")
    df_frames = extract_features_from_dataframe(df_raw, show_progress=False)

    # 2. Load model artifacts
    model, label_encoder, scaler, feature_cols = load_artifacts()

    # 3. Ensure all required feature columns exist
    for col in feature_cols:
        if col not in df_frames.columns:
            df_frames[col] = 0.0

    # Clean NaNs/Infs
    df_clean = clean_dataframe(df_frames, feature_cols)

    X = df_clean[feature_cols].to_numpy(dtype=np.float32)
    frame_numbers = df_clean["frame_number"].to_numpy()

    # 4. Standardize features
    X_scaled = scaler.transform(X)

    # 5. Predict class and confidence probabilities
    logger.info("Running stacking ensemble predictions across %d frames...", len(X_scaled))
    pred_indices = model.predict(X_scaled)
    prob_matrix = model.predict_proba(X_scaled)

    confidence_scores = np.max(prob_matrix, axis=1)
    predicted_classes = label_encoder.inverse_transform(pred_indices)

    result_df = pd.DataFrame({
        "Frame Number": frame_numbers,
        "Predicted Class": predicted_classes,
        "Confidence Score": np.round(confidence_scores, 4),
    })

    # Print clean console table of first 20 frames
    print("\n========================================================")
    print(" IN-CABIN OCCUPANCY PREDICTION RESULTS")
    print("========================================================")
    print(result_df.head(20).to_string(index=False))
    if len(result_df) > 20:
        print(f"\n... and {len(result_df) - 20} more frames.")
    print("========================================================\n")

    if output_csv:
        output_csv = Path(output_csv)
        result_df.to_csv(output_csv, index=False)
        logger.info("Predictions saved to %s", output_csv)

    return result_df


def main():
    parser = argparse.ArgumentParser(
        description="Predict in-cabin occupancy class per frame from radar point cloud CSV."
    )
    parser.add_argument(
        "csv_path",
        type=str,
        help="Path to input point cloud CSV file (e.g. /path/to/test.csv)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Optional path to save frame predictions to CSV file.",
    )

    args = parser.parse_args()
    predict_from_csv(Path(args.csv_path), output_csv=args.output)


if __name__ == "__main__":
    main()
