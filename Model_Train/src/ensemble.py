"""
src/ensemble.py — Stacking Ensemble Model Construction and Hyperparameter Tuning

Builds a production-grade Stacking Ensemble combining tree-based learners
(RandomForest, ExtraTrees, XGBoost, LightGBM) with a Logistic Regression
meta-learner. Automatically falls back to scikit-learn GradientBoosting
if third-party boosting libraries are unavailable. Performs RandomizedSearchCV
to tune hyperparameters across estimators.
"""

import logging
from typing import List, Tuple, Dict, Any
import numpy as np
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src import config

logger = logging.getLogger(__name__)


def get_base_estimators(random_state: int = config.RANDOM_STATE, n_jobs: int = 1) -> List[Tuple[str, Any]]:
    """
    Construct base classifiers for the stacking ensemble.
    Attempts to use XGBoost and LightGBM; falls back cleanly to scikit-learn
    gradient boosting models if unavailable.

    Args:
        random_state: Random seed.
        n_jobs: Number of parallel jobs per base estimator.

    Returns:
        List of (name, estimator) tuples.
    """
    estimators = [
        ("rf", RandomForestClassifier(
            n_estimators=120,
            max_depth=16,
            min_samples_split=4,
            min_samples_leaf=2,
            n_jobs=n_jobs,
            random_state=random_state,
        )),
        ("et", ExtraTreesClassifier(
            n_estimators=120,
            max_depth=16,
            min_samples_split=4,
            min_samples_leaf=2,
            n_jobs=n_jobs,
            random_state=random_state,
        )),
    ]

    # Try XGBoost
    try:
        xgb = XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=n_jobs,
            eval_metric="mlogloss",
        )
        estimators.append(("xgb", xgb))
        logger.info("Included XGBoost classifier in stacking base estimators.")
    except ImportError:
        logger.warning("XGBoost not available — substituting GradientBoostingClassifier.")
        gb = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            random_state=random_state,
        )
        estimators.append(("gb_xgb_fallback", gb))

    # Try LightGBM
    try:
        lgbm = LGBMClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=-1,
        )
        estimators.append(("lgbm", lgbm))
        logger.info("Included LightGBM classifier in stacking base estimators.")
    except ImportError:
        logger.warning("LightGBM not available — substituting HistGradientBoostingClassifier.")
        hgb = HistGradientBoostingClassifier(
            max_iter=100,
            max_depth=6,
            learning_rate=0.08,
            random_state=random_state,
        )
        estimators.append(("hgb_lgbm_fallback", hgb))

    return estimators


def build_stacking_ensemble(random_state: int = config.RANDOM_STATE, n_jobs: int = 1) -> StackingClassifier:
    """
    Build StackingClassifier with base tree models and Logistic Regression meta-learner.

    Args:
        random_state: Random seed.
        n_jobs: Number of parallel jobs per stacking stage.

    Returns:
        Unfitted StackingClassifier instance.
    """
    base_models = get_base_estimators(random_state=random_state, n_jobs=n_jobs)
    meta_learner = LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    stack = StackingClassifier(
        estimators=base_models,
        final_estimator=meta_learner,
        cv=3,
        n_jobs=n_jobs,
        passthrough=False,
    )
    return stack


def tune_and_train_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_iter: int = config.N_ITER_SEARCH,
    cv_folds: int = config.CV_FOLDS,
    random_state: int = config.RANDOM_STATE,
) -> StackingClassifier:
    """
    Perform RandomizedSearchCV to tune base model hyperparameter combinations
    for the Stacking Ensemble on the training dataset.

    Args:
        X_train: Standardized training feature matrix.
        y_train: Ground truth class labels.
        n_iter: Number of randomized search combinations.
        cv_folds: Cross-validation fold count.
        random_state: Random seed.

    Returns:
        Best fitted StackingClassifier model.
    """
    logger.info("Constructing base stacking ensemble architecture...")
    stacking_model = build_stacking_ensemble(random_state=random_state)

    # Hyperparameter search grid across base tree depth and estimators
    param_distributions: Dict[str, Any] = {
        "rf__n_estimators": [80, 120, 160],
        "rf__max_depth": [12, 16, 20, None],
        "rf__min_samples_split": [2, 4, 8],
        "rf__min_samples_leaf": [1, 2, 4],
        "et__n_estimators": [80, 120, 160],
        "et__max_depth": [12, 16, 20, None],
        "et__min_samples_split": [2, 4, 8],
    }

    # Include booster params conditionally based on available base models
    base_names = [name for name, _ in stacking_model.estimators]
    if "xgb" in base_names:
        param_distributions.update({
            "xgb__max_depth": [4, 6, 8],
            "xgb__learning_rate": [0.03, 0.08, 0.15],
            "xgb__subsample": [0.7, 0.8, 0.9],
        })
    if "lgbm" in base_names:
        param_distributions.update({
            "lgbm__max_depth": [4, 6, 8],
            "lgbm__learning_rate": [0.03, 0.08, 0.15],
            "lgbm__subsample": [0.7, 0.8, 0.9],
        })

    logger.info("Starting RandomizedSearchCV hyperparameter tuning (%d iterations, %d-fold CV)...",
                n_iter, cv_folds)

    cv_strategy = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=stacking_model,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="accuracy",
        cv=cv_strategy,
        random_state=random_state,
        n_jobs=-1,
        verbose=1,
    )

    search.fit(X_train, y_train)

    logger.info("RandomizedSearchCV completed!")
    logger.info("Best Cross-Validation Accuracy: %.4f", search.best_score_)
    logger.info("Best Hyperparameter Configuration:\n%s", search.best_params_)

    return search.best_estimator_
