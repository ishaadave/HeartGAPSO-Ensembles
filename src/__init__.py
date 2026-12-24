"""HeartGAPSO machine-learning package."""

from src.builder import ModelBuilder
from src.data_loader import FEATURE_NAMES, load_cleveland
from src.evaluation import evaluate_model
from src.models import build_classifier, get_models, get_stacked_ensemble
from src.preprocessing import make_preprocessor
from src.random_forest import InferencePipeline, make_random_forest

__all__ = [
    "ModelBuilder",
    "InferencePipeline",
    "FEATURE_NAMES",
    "load_cleveland",
    "make_preprocessor",
    "make_random_forest",
    "build_classifier",
    "get_models",
    "get_stacked_ensemble",
    "evaluate_model",
]