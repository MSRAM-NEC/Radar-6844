"""
src/utils.py — Helper Utilities for Logging, Filesystem, and Plotting

Provides reusable logging setup, directory initialization, and
production-grade plotting routines for model evaluation.
"""

import logging
import os
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src import config


def ensure_directories():
    """Create project output directories if they do not exist."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)


def setup_logging(log_level: int = logging.INFO) -> logging.Logger:
    """
    Configure root logger to write to console and log file.

    Args:
        log_level: Logging severity level.

    Returns:
        Configured Logger instance.
    """
    ensure_directories()
    logger = logging.getLogger("RadarInCabin")
    logger.setLevel(log_level)

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        # Console Handler
        ch = logging.StreamHandler()
        ch.setLevel(log_level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # File Handler
        fh = logging.FileHandler(config.LOG_FILE_PATH, mode="a")
        fh.setLevel(log_level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Path,
):
    """
    Plot and save the confusion matrix heatmap.

    Args:
        y_true: Ground truth class indices or names.
        y_pred: Predicted class indices or names.
        class_names: Ordered list of class display names.
        output_path: Path to save PNG image.
    """
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(9, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )
    plt.title("Confusion Matrix — Stacking Ensemble", fontsize=14, pad=12)
    plt.xlabel("Predicted Occupancy Class", fontsize=12)
    plt.ylabel("True Occupancy Class", fontsize=12)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    output_path: Path,
    top_k: int = 25,
):
    """
    Plot and save horizontal bar chart of top feature importances.

    Args:
        feature_names: Names of features.
        importances: Importance values (normalized or mean decrease impurity).
        output_path: Destination PNG file path.
        top_k: Number of top features to display.
    """
    df_imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
    }).sort_values(by="Importance", ascending=False).head(top_k)

    plt.figure(figsize=(10, 8))
    sns.barplot(
        x="Importance",
        y="Feature",
        hue="Feature",
        data=df_imp,
        palette="viridis",
        legend=False,
    )
    plt.title(f"Top {top_k} Feature Importances", fontsize=14, pad=12)
    plt.xlabel("Importance Score", fontsize=12)
    plt.ylabel("Feature Name", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_class_distribution(y_labels: pd.Series, output_path: Path):
    """
    Plot and save bar chart of class label counts.

    Args:
        y_labels: Series containing class names.
        output_path: Destination PNG file path.
    """
    plt.figure(figsize=(9, 5))
    counts = y_labels.value_counts().sort_index()
    sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette="crest",
        legend=False,
    )
    plt.title("Dataset Sample Distribution Across Occupancy Classes", fontsize=14, pad=12)
    plt.xlabel("In-Cabin Occupancy Class", fontsize=12)
    plt.ylabel("Number of Frames (Samples)", fontsize=12)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_correlation_heatmap(df_features: pd.DataFrame, output_path: Path):
    """
    Plot and save correlation heatmap of top features.

    Args:
        df_features: DataFrame containing numerical features.
        output_path: Destination PNG file path.
    """
    # Select subset of most informative features for clarity
    selected_cols = [c for c in df_features.columns if any(
        sub in c for sub in ["mean", "std", "bbox", "num_points", "spread", "density"]
    )][:20]
    if not selected_cols:
        selected_cols = df_features.columns[:20]

    corr = df_features[selected_cols].corr()
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        annot=False,
        cbar=True,
        square=True,
    )
    plt.title("Correlation Heatmap of Key Radar Frame Features", fontsize=14, pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_classification_report(report_str: str, output_path: Path):
    """Save the text classification report to file."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("==================================================\n")
        f.write("IN-CABIN mmWAVE RADAR OCCUPANCY CLASSIFICATION\n")
        f.write("==================================================\n\n")
        f.write(report_str)
