"""
src/train.py — Complete Training Pipeline for In-Cabin Radar Occupancy

Orchestrates dataset loading, feature extraction, stratified data splitting,
hyperparameter tuning, stacking ensemble training, comprehensive evaluation,
artifact persistence, and evaluation plot generation.
"""

import logging
from pathlib import Path
from typing import Dict, Any, List
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

from src import config
from src import utils
from src.preprocessing import load_raw_dataset_and_extract_features, prepare_datasets
from src.ensemble import tune_and_train_ensemble

logger = logging.getLogger(__name__)


def evaluate_model(
    model: Any,
    X: np.ndarray,
    y_true: np.ndarray,
    class_names: List[str],
    dataset_name: str = "Test",
) -> Dict[str, float]:
    """
    Evaluate trained classifier and compute comprehensive metrics.

    Args:
        model: Trained classifier.
        X: Scaled feature matrix.
        y_true: Ground truth class indices.
        class_names: Display names of classes.
        dataset_name: Identifier string ('Validation' or 'Test').

    Returns:
        Dictionary of computed performance metrics.
    """
    y_pred = model.predict(X)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS — %s SET", dataset_name.upper())
    logger.info("=" * 60)
    logger.info("Accuracy:          %.4f (%.2f%%)", acc, acc * 100)
    logger.info("Balanced Accuracy: %.4f (%.2f%%)", bal_acc, bal_acc * 100)
    logger.info("Precision (macro): %.4f", precision_macro)
    logger.info("Recall (macro):    %.4f", recall_macro)
    logger.info("F1 Score (macro):  %.4f", f1_macro)
    logger.info("F1 Score (weight): %.4f", f1_weighted)

    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    logger.info("Classification Report:\n%s", report)

    # Save test classification report to file
    if dataset_name.lower() == "test":
        utils.save_classification_report(report, config.CLASSIFICATION_REPORT_PATH)
        utils.plot_confusion_matrix(
            y_true, y_pred,
            class_names=class_names,
            output_path=config.CONFUSION_MATRIX_PATH,
        )
        logger.info("Confusion matrix saved to %s", config.CONFUSION_MATRIX_PATH)

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
    }


def extract_and_plot_feature_importance(
    model: Any,
    feature_names: List[str],
):
    """
    Extract aggregated feature importances from base tree estimators
    within the stacking ensemble and plot top features.

    Args:
        model: Fitted StackingClassifier.
        feature_names: List of feature column names.
    """
    importances_list = []
    for name, estimator in model.named_estimators_.items():
        if hasattr(estimator, "feature_importances_"):
            importances_list.append(estimator.feature_importances_)

    if importances_list:
        mean_imp = np.mean(np.array(importances_list), axis=0)
        utils.plot_feature_importance(
            feature_names=feature_names,
            importances=mean_imp,
            output_path=config.FEATURE_IMPORTANCE_PATH,
            top_k=25,
        )
        logger.info("Feature importance plot saved to %s", config.FEATURE_IMPORTANCE_PATH)


def run_pipeline():
    """Execute the full end-to-end training and evaluation pipeline."""
    utils.ensure_directories()
    logger = utils.setup_logging()

    logger.info("==========================================================")
    logger.info("STARTING IN-CABIN mmWAVE RADAR OCCUPANCY MODEL TRAINING")
    logger.info("==========================================================")

    # 1. Load dataset & extract frame features
    df_dataset = load_raw_dataset_and_extract_features()

    # 2. Exploratory Plots
    utils.plot_class_distribution(df_dataset["occupancy_class"], config.CLASS_DISTRIBUTION_PATH)
    logger.info("Class distribution plot saved to %s", config.CLASS_DISTRIBUTION_PATH)

    exclude_cols = {"frame_number", "occupancy_class", "source_file"}
    num_cols = [c for c in df_dataset.columns if c not in exclude_cols]
    utils.plot_correlation_heatmap(df_dataset[num_cols], config.CORRELATION_HEATMAP_PATH)
    logger.info("Correlation heatmap saved to %s", config.CORRELATION_HEATMAP_PATH)

    # 3. Preprocessing & Split
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        feature_cols, label_encoder, scaler
    ) = prepare_datasets(df_dataset)

    # 4. Hyperparameter Search & Stacking Ensemble Training
    best_stacking_model = tune_and_train_ensemble(
        X_train, y_train,
        n_iter=config.N_ITER_SEARCH,
        cv_folds=config.CV_FOLDS,
    )

    # 5. Save final trained ensemble
    joblib.dump(best_stacking_model, config.MODEL_PATH)
    logger.info("Final Stacking Ensemble model saved to %s", config.MODEL_PATH)

    # 6. Evaluation
    class_names = list(label_encoder.classes_)
    evaluate_model(best_stacking_model, X_val, y_val, class_names, dataset_name="Validation")
    test_metrics = evaluate_model(best_stacking_model, X_test, y_test, class_names, dataset_name="Test")

    # 7. Feature Importances
    extract_and_plot_feature_importance(best_stacking_model, feature_cols)

    logger.info("==========================================================")
    logger.info("PIPELINE COMPLETE! FINAL TEST ACCURACY: %.2f%%", test_metrics["accuracy"] * 100)
    logger.info("Model Artifacts:   %s", config.MODELS_DIR)
    logger.info("Evaluation Plots:  %s", config.RESULTS_DIR)
    logger.info("Log File:          %s", config.LOG_FILE_PATH)
    logger.info("==========================================================")
    return test_metrics


if __name__ == "__main__":
    run_pipeline()
