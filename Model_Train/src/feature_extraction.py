"""
src/feature_extraction.py — Frame-Level Feature Extraction from Point Clouds

Aggregates individual radar point cloud detections into frame-level feature
vectors suitable for machine learning classifiers. Handles standard statistical
aggregations, spatial bounding boxes, densities, 3D geometric spread,
Convex Hull volume, and PCA eigenvalues.
"""

import logging
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError
from tqdm import tqdm

logger = logging.getLogger(__name__)


def compute_frame_pca_and_hull(frame_points: np.ndarray) -> Dict[str, float]:
    """
    Compute PCA eigenvalues, explained variance ratios, and Convex Hull volume
    for a single frame's 3D coordinates (x, y, z).

    Args:
        frame_points: Array of shape (N, 3) representing (x, y, z) coordinates.

    Returns:
        Dictionary of PCA and Convex Hull features.
    """
    n_pts = len(frame_points)
    res = {
        "convex_hull_volume": 0.0,
        "pca_eig_1": 0.0,
        "pca_eig_2": 0.0,
        "pca_eig_3": 0.0,
        "pca_exp_var_ratio_1": 0.0,
        "pca_exp_var_ratio_2": 0.0,
        "pca_exp_var_ratio_3": 0.0,
    }

    if n_pts >= 3:
        # Compute PCA eigenvalues of 3D covariance matrix
        centered = frame_points - np.mean(frame_points, axis=0)
        cov = np.cov(centered, rowvar=False)
        if cov.shape == (3, 3):
            try:
                eigvals = np.linalg.eigvalsh(cov)
                eigvals = np.sort(np.maximum(eigvals, 0.0))[::-1]
                total_var = np.sum(eigvals)
                res["pca_eig_1"] = float(eigvals[0])
                res["pca_eig_2"] = float(eigvals[1])
                res["pca_eig_3"] = float(eigvals[2])
                if total_var > 1e-12:
                    res["pca_exp_var_ratio_1"] = float(eigvals[0] / total_var)
                    res["pca_exp_var_ratio_2"] = float(eigvals[1] / total_var)
                    res["pca_exp_var_ratio_3"] = float(eigvals[2] / total_var)
            except np.linalg.LinAlgError:
                pass

    if n_pts >= 4:
        try:
            hull = ConvexHull(frame_points)
            res["convex_hull_volume"] = float(hull.volume)
        except (QhullError, ValueError):
            res["convex_hull_volume"] = 0.0

    return res


def extract_features_from_dataframe(
    df: pd.DataFrame,
    show_progress: bool = True,
) -> pd.DataFrame:
    """
    Group point cloud rows by frame_number and compute comprehensive
    frame-level statistical and geometric features.

    Args:
        df: Input DataFrame containing raw point cloud detections.
        show_progress: Whether to display a tqdm progress bar during advanced geometry extraction.

    Returns:
        DataFrame where each row represents one aggregated frame.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty — cannot extract features.")

    logger.info("Extracting frame-level statistical aggregations...")

    # Calculate radial distance for each point
    df = df.copy()
    df["radial_dist"] = np.sqrt(df["x"]**2 + df["y"]**2 + df["z"]**2)

    # Standard statistical aggregations
    agg_funcs_full = ["mean", "std", "min", "max", "median"]
    agg_funcs_short = ["mean", "std", "min", "max"]

    agg_dict = {
        "x": agg_funcs_full,
        "y": agg_funcs_full,
        "z": agg_funcs_full,
        "doppler": agg_funcs_full,
        "range_m": agg_funcs_full,
        "snr": agg_funcs_full,
        "elevation_rad": agg_funcs_short,
        "azimuth_rad": agg_funcs_short,
        "radial_dist": ["var"],
    }

    grouped = df.groupby("frame_number", sort=False)
    df_agg = grouped.agg(agg_dict)

    # Flatten MultiIndex columns
    df_agg.columns = [f"{col}_{stat}" for col, stat in df_agg.columns]

    # Add point count per frame
    df_agg["num_points"] = grouped.size()

    # Fill NaN std/var values (arising from single-point frames) with 0.0
    df_agg = df_agg.fillna(0.0)

    # ── Additional Geometric Features (Vectorized) ──────────────────────────
    logger.info("Computing geometric bounding box and spatial spread features...")

    df_agg["bbox_dx"] = df_agg["x_max"] - df_agg["x_min"]
    df_agg["bbox_dy"] = df_agg["y_max"] - df_agg["y_min"]
    df_agg["bbox_dz"] = df_agg["z_max"] - df_agg["z_min"]
    df_agg["bbox_volume"] = df_agg["bbox_dx"] * df_agg["bbox_dy"] * df_agg["bbox_dz"]

    df_agg["centroid_dist"] = np.sqrt(
        df_agg["x_mean"]**2 + df_agg["y_mean"]**2 + df_agg["z_mean"]**2
    )

    df_agg["spatial_spread"] = np.sqrt(
        df_agg["x_std"]**2 + df_agg["y_std"]**2 + df_agg["z_std"]**2
    )

    df_agg["point_density"] = df_agg["num_points"] / np.maximum(df_agg["bbox_volume"], 1e-6)
    df_agg["dist_variance"] = df_agg["radial_dist_var"]
    df_agg.drop(columns=["radial_dist_var"], inplace=True)

    df_agg["var_3d"] = (df_agg["x_std"]**2) * (df_agg["y_std"]**2) * (df_agg["z_std"]**2)

    # ── Advanced Convex Hull and PCA Features per Frame ─────────────────────
    logger.info("Computing 3D Convex Hull volumes and PCA eigenvalues per frame...")
    advanced_features: List[Dict[str, float]] = []

    frame_groups = df.groupby("frame_number", sort=False)
    iterator = tqdm(frame_groups, desc="Geometry/PCA", disable=not show_progress)

    for _, group in iterator:
        pts = group[["x", "y", "z"]].to_numpy(dtype=np.float64)
        adv = compute_frame_pca_and_hull(pts)
        advanced_features.append(adv)

    df_adv = pd.DataFrame(advanced_features, index=df_agg.index)
    df_features = pd.concat([df_agg, df_adv], axis=1)

    # Ensure clean numeric data
    df_features.replace([np.inf, -np.inf], 0.0, inplace=True)
    df_features.fillna(0.0, inplace=True)

    df_features.reset_index(inplace=True)
    return df_features
