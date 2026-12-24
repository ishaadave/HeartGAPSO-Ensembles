"""Unified model definitions and factory functions for HeartGAPSO."""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
    BaggingClassifier,
    AdaBoostClassifier,
)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from src.random_forest import InferencePipeline, make_random_forest


def build_classifier(
    model_name: str,
    params: dict[str, Any] | None = None,
    seed: int = 42,
) -> Any:
    """Build a classifier by name with optional hyperparameters and random seed.
    
    Supported names:
    - 'random_forest' / 'rf'
    - 'extra_trees' / 'et'
    - 'xgboost' / 'xgb'
    - 'bagging', 'adaboost', 'gradient_boosting'
    - 'svm'
    - 'logistic_regression' / 'lr'
    - 'stacked_ensemble' / 'stack'
    """
    params = params or {}
    key = model_name.lower().replace("-", "_")

    if key in ("random_forest", "rf"):
        rf_params = {"n_estimators": 100, "random_state": seed, "n_jobs": 1, **params}
        return RandomForestClassifier(**rf_params)

    elif key in ("extra_trees", "et"):
        et_params = {"n_estimators": 100, "random_state": seed, "n_jobs": 1, **params}
        return ExtraTreesClassifier(**et_params)

    elif key == "bagging":
        return BaggingClassifier(**{"estimator": DecisionTreeClassifier(max_depth=5, random_state=seed),
                                    "n_estimators": 100, "random_state": seed, "n_jobs": 1, **params})

    elif key == "adaboost":
        return AdaBoostClassifier(**{"n_estimators": 100, "learning_rate": 0.05,
                                     "random_state": seed, **params})

    elif key in ("gradient_boosting", "gb"):
        return GradientBoostingClassifier(**{"n_estimators": 100, "learning_rate": 0.05,
                                             "max_depth": 2, "random_state": seed, **params})

    elif key in ("xgboost", "xgb"):
        if HAS_XGBOOST:
            xgb_params = {"random_state": seed, "eval_metric": "logloss", "n_jobs": 1, **params}
            return XGBClassifier(**xgb_params)
        raise ImportError("XGBoost is not installed. Install xgboost or select gradient_boosting explicitly.")

    elif key == "svm":
        base_svc = SVC(random_state=seed, **params)
        return CalibratedClassifierCV(base_svc, ensemble=False)

    elif key in ("logistic_regression", "lr"):
        lr_params = {"random_state": seed, "solver": "liblinear", **params}
        return LogisticRegression(**lr_params)

    elif key in ("stacked_ensemble", "stack"):
        return get_stacked_ensemble(random_state=seed, **params)

    else:
        raise ValueError(
            f"Unknown model name: '{model_name}'. "
            f"Available: ['rf', 'extra_trees', 'xgboost', 'svm', 'logistic_regression', 'stacked_ensemble', 'bagging', 'adaboost', 'gradient_boosting']"
        )


def get_models(random_state: int = 42) -> dict[str, Any]:
    """Return dictionary of benchmark models."""
    models = {
        "LogisticRegression": LogisticRegression(random_state=random_state, solver="liblinear"),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "NaiveBayes": GaussianNB(),
        "DecisionTree": DecisionTreeClassifier(random_state=random_state, max_depth=5),
        "SVM": CalibratedClassifierCV(SVC(random_state=random_state), ensemble=False),
        "RandomForest": RandomForestClassifier(random_state=random_state, n_estimators=100, n_jobs=1),
        "ExtraTrees": ExtraTreesClassifier(random_state=random_state, n_estimators=100, n_jobs=1),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(random_state=random_state, eval_metric="logloss", n_jobs=1)

    for name, key in [("Bagging", "bagging"), ("AdaBoost", "adaboost"),
                      ("GradientBoosting", "gradient_boosting")]:
        models[name] = build_classifier(key, seed=random_state)
    return models


def get_stacked_ensemble(
    base_models: dict[str, Any] | None = None,
    meta_learner: Any | None = None,
    random_state: int = 42,
) -> StackingClassifier:
    """Build the high-performing Stacked Ensemble (SVM + XGBoost + ExtraTrees meta-learned by Logistic Regression)."""
    if base_models is None:
        base_models = get_models(random_state=random_state)
    if meta_learner is None:
        meta_learner = LogisticRegression(random_state=random_state, solver="liblinear")

    xgb_clf = base_models.get("XGBoost")
    if xgb_clf is None:
        if HAS_XGBOOST:
            xgb_clf = XGBClassifier(random_state=random_state, eval_metric="logloss", n_jobs=1)
        else:
            xgb_clf = GradientBoostingClassifier(random_state=random_state, n_estimators=100)

    estimators = [
        ("svm", base_models.get("SVM", CalibratedClassifierCV(SVC(random_state=random_state), ensemble=False))),
        ("xgb" if HAS_XGBOOST else "gradient_boosting", xgb_clf),
        ("et", base_models.get("ExtraTrees", ExtraTreesClassifier(random_state=random_state, n_estimators=100, n_jobs=1))),
    ]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=meta_learner,
        cv=3,
        stack_method="predict_proba",
        n_jobs=1,
    )
