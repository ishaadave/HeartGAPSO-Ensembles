"""High-level ModelBuilder interface to train, assemble, and evaluate Heart Disease prediction models."""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression

from src.data_loader import FEATURE_NAMES
from src.evaluation import evaluate_model
from src.fitness import FitnessConfig
from src.gapso_optimizer import optimize
from src.genetic_algorithm import GAConfig
from src.models import build_classifier
from src.preprocessing import make_preprocessor
from src.random_forest import InferencePipeline, make_random_forest
from src.statistical_analysis import analyze_features


class ModelBuilder:
    """Simple, modular interface to train, assemble, and evaluate models."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def train_gapso_rf(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        generations: int = 10,
        population: int = 12,
        pso_iterations: int = 2,
        cv_folds: int = 5,
        cv_repeats: int = 2,
        max_evaluations: int = 90,
        fast_promotions: int = 15,
        stability_candidates: int = 3,
        stability_seeds: int = 3,
    ) -> tuple[InferencePipeline, dict[str, Any]]:
        """Run hybrid GA-PSO optimization for joint feature selection and RF tuning."""
        statistical_analysis = analyze_features(X_train, y_train)
        fitness_config = FitnessConfig(folds=cv_folds, repeats=cv_repeats)
        ga_config = GAConfig(
            population_size=population,
            generations=generations,
            pso_iterations=pso_iterations,
            max_evaluations=max_evaluations,
            pso_particles=20,
        )

        result = optimize(
            X_train,
            y_train,
            self.seed,
            ga_config,
            fitness_config,
            high_fidelity_candidate_limit=10,
            stability_candidates=stability_candidates,
            fast_promotions=fast_promotions,
            stability_seeds=stability_seeds,
            statistical_analysis=statistical_analysis,
        )

        selected = [i for i, bit in enumerate(result["features"]) if bit]
        if not selected:
            raise RuntimeError("Optimizer returned an empty feature subset.")

        preprocessor = make_preprocessor()
        X_train_proc = preprocessor.fit_transform(X_train.iloc[:, selected])

        model = make_random_forest(result["params"], self.seed)
        model.fit(X_train_proc, y_train)

        pipeline = InferencePipeline(
            preprocessing=preprocessor,
            classifier=model,
            indices=selected,
            threshold=result["threshold"],
            feature_names=[FEATURE_NAMES[i] for i in selected],
        )

        metadata = {
            "model_type": "gapso_random_forest",
            "selected_features": [FEATURE_NAMES[i] for i in selected],
            "feature_indices": selected,
            "best_rf_parameters": result["params"],
            "threshold": result["threshold"],
            "fitness": result["fitness"],
            "evaluations": result.get("evaluations", 0),
        }
        return pipeline, metadata

    def train_stacked_ensemble(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        use_rfe: bool = True,
        n_features_to_select: int = 9,
    ) -> tuple[InferencePipeline, dict[str, Any]]:
        """Train top-performing Stacked Ensemble (SVM + XGBoost + ExtraTrees) with optional RFE."""
        if use_rfe:
            # Impute and scale before RFE feature selection
            temp_prep = make_preprocessor()
            X_temp = temp_prep.fit_transform(X_train)
            rfe = RFE(
                estimator=LogisticRegression(random_state=self.seed, solver="liblinear"),
                n_features_to_select=n_features_to_select,
            )
            rfe.fit(X_temp, y_train)
            selected = [i for i, supp in enumerate(rfe.support_) if supp]
        else:
            selected = list(range(X_train.shape[1]))

        preprocessor = make_preprocessor()
        X_train_proc = preprocessor.fit_transform(X_train.iloc[:, selected])

        stack_model = build_classifier("stacked_ensemble", seed=self.seed)
        stack_model.fit(X_train_proc, y_train)

        pipeline = InferencePipeline(
            preprocessing=preprocessor,
            classifier=stack_model,
            indices=selected,
            threshold=0.5,
            feature_names=[FEATURE_NAMES[i] for i in selected],
        )

        metadata = {
            "model_type": "stacked_ensemble",
            "selected_features": [FEATURE_NAMES[i] for i in selected],
            "feature_indices": selected,
            "threshold": 0.5,
        }
        return pipeline, metadata

    def train_custom(
        self,
        model_name: str,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        selected_features: Sequence[str] | Sequence[int] | None = None,
        threshold: float = 0.5,
        params: dict[str, Any] | None = None,
    ) -> tuple[InferencePipeline, dict[str, Any]]:
        """Train any standard model (e.g. 'extra_trees', 'rf', 'xgboost', 'svm') with selected features."""
        if selected_features is None:
            selected = list(range(X_train.shape[1]))
        elif isinstance(selected_features[0], str):
            selected = [FEATURE_NAMES.index(name) for name in selected_features]
        else:
            selected = list(selected_features)

        preprocessor = make_preprocessor()
        X_train_proc = preprocessor.fit_transform(X_train.iloc[:, selected])

        model = build_classifier(model_name, params=params, seed=self.seed)
        model.fit(X_train_proc, y_train)

        pipeline = InferencePipeline(
            preprocessing=preprocessor,
            classifier=model,
            indices=selected,
            threshold=threshold,
            feature_names=[FEATURE_NAMES[i] for i in selected],
        )

        metadata = {
            "model_type": model_name,
            "selected_features": [FEATURE_NAMES[i] for i in selected],
            "feature_indices": selected,
            "threshold": threshold,
        }
        return pipeline, metadata

    @staticmethod
    def evaluate(
        pipeline: InferencePipeline,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        output_dir: str | Path | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate inference pipeline on a test set."""
        eval_threshold = threshold if threshold is not None else pipeline.threshold
        out_dir = Path(output_dir) if output_dir else Path("results")
        return evaluate_model(
            pipeline=pipeline,
            X=X_test,
            y=y_test,
            selected_indices=pipeline.indices,
            output_dir=out_dir,
            threshold=eval_threshold,
        )

    @staticmethod
    def save(pipeline: InferencePipeline, path: str | Path) -> None:
        """Serialize InferencePipeline to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as file:
            pickle.dump(pipeline, file)

    @staticmethod
    def load(path: str | Path) -> InferencePipeline:
        """Load serialized InferencePipeline from disk."""
        with Path(path).open("rb") as file:
            return pickle.load(file)
