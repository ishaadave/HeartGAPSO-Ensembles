"""Fitness configuration for the GAPSO Random Forest search."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FitnessConfig:
    folds: int = 5
    repeats: int = 2
    roc_auc_weight: float = 0.45   # Maximize ROC-AUC (strongest accuracy predictor)
    f1_weight: float = 0.25        # Balanced precision/recall
    sensitivity_weight: float = 0.15   # Equal weight to avoid sensitivity-only bias
    specificity_weight: float = 0.15   # Equal weight to sensitivity for balanced accuracy
    feature_penalty: float = 0.001     # Lighter penalty — allow more features if they help
    stability_penalty: float = 0.015   # Moderate CV stability requirement

    def __post_init__(self) -> None:
        if self.folds < 3:
            raise ValueError("At least three stratified folds are required")
        if self.repeats < 1:
            raise ValueError("CV repeats must be positive")
        if min(self.roc_auc_weight, self.f1_weight, self.sensitivity_weight, self.specificity_weight) < 0:
            raise ValueError("Fitness weights must be non-negative")
