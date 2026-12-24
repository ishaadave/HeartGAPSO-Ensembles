"""Evaluate fixed soft voting using matched out-of-fold baseline predictions."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from research_compare import MODELS, metrics
from src.data_loader import FEATURE_NAMES, load_cleveland

BASE = Path("research_results/four_models_v1")
OUT = Path("research_results/voting_v1")
SITES = {"Hungarian": "hungarian", "Swiss": "switzerland", "VA": "va"}
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = [c for c in FEATURE_NAMES if c not in NUMERIC]


def pipeline(classifier):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore"))
    return make_pipeline(ColumnTransformer([
        ("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)
    ]), classifier)


def fit_extra(x, y, seed):
    # Calibration folds fit their own imputer, encoder and scaler.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return {
        "Logistic": pipeline(LogisticRegression(C=1, max_iter=2000)).fit(x, y),
        "RBF": CalibratedClassifierCV(pipeline(SVC(C=1, gamma="scale")),
                                      method="sigmoid", cv=cv, ensemble=True).fit(x, y)
    }


def combine(scores):
    trees = np.mean([scores[name] for name in MODELS], axis=0)
    return {**scores, "TreeVote": trees,
            "HybridVote": (trees + scores["Logistic"] + scores["RBF"]) / 3}


def infer(models, x):
    return combine({k: v.predict_proba(x)[:, 1] for k, v in models.items()})


def load_models(base=BASE, out=OUT):
    """Only call with trusted local model files."""
    models = {}
    for name in MODELS:
        with (base / f"{name}_development.pkl").open("rb") as f:
            models[name] = pickle.load(f)
    with (out / "additional.pkl").open("rb") as f:
        models.update(pickle.load(f))
    return models


def evaluate(base, out):
    manifest = json.loads((base / "manifest.json").read_text())
    cfg = manifest["configuration"]
    x, y = load_cleveland(cfg["data"])
    dev = manifest["development_rows"]
    if set(dev) & set(manifest["reserved_rows"]) or manifest["reserved_holdout_scored"]:
        raise ValueError("Invalid holdout")
    predictions = pd.read_csv(base / "outer_predictions.csv", float_precision="round_trip")
    rows, records, external = [], [], []
    for fold in range(cfg["outer_folds"] * cfg["repeats"]):
        group = predictions[predictions.fold == fold]
        matrix = group.pivot(index="row_id", columns="model", values="probability")
        valid = matrix.index
        train = [i for i in dev if i not in valid]
        if set(matrix.columns) != set(MODELS) or not np.isfinite(matrix.values).all():
            raise ValueError("Incomplete baseline scores")
        for name in MODELS:
            audit = json.loads((base / f"fold_{fold:02d}" / f"{name}.json").read_text())
            if set(train) != set(audit["train_row_ids"]) or set(valid) != set(audit["validation_row_ids"]):
                raise ValueError("Baseline splits disagree")
        extra = fit_extra(x.loc[train], y.loc[train], cfg["seed"] + fold)
        scores = {name: matrix[name].to_numpy() for name in MODELS}
        scores.update({k: v.predict_proba(x.loc[valid])[:, 1] for k, v in extra.items()})
        scores = combine(scores)
        repeat = fold // cfg["outer_folds"]
        records.append(pd.DataFrame(dict(fold=fold, repeat=repeat, row_id=valid,
                                         target=y.loc[valid].values, **scores)))
        for name, p in scores.items():
            rows.append(dict(model=name, fold=fold, repeat=repeat,
                             **metrics(y.loc[valid], p, .5)))
    oof = pd.concat(records, ignore_index=True)
    for repeat in range(cfg["repeats"]):
        if sorted(oof.loc[oof.repeat == repeat, "row_id"]) != sorted(dev):
            raise ValueError("Expected each development row exactly once per repeat")
    folds = pd.DataFrame(rows)
    columns = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "f1", "roc_auc", "brier"]
    summary = folds.groupby("model")[columns].mean().sort_values("accuracy", ascending=False)
    # Compare predictions in pairs, resampling whole rows across both repeats.
    correct = oof[list(scores)].ge(.5).eq(oof.target, axis=0).groupby(oof.row_id).mean()
    delta = correct.rsub(correct.HybridVote, axis=0)
    indices = np.random.default_rng(42).integers(len(delta), size=(5000, len(delta)))
    bounds = np.quantile(delta.values[indices].mean(axis=1), [.025, .975], axis=0)
    paired = pd.DataFrame(dict(delta=delta.mean(), low=bounds[0], high=bounds[1]))
    out.mkdir(parents=True, exist_ok=False)
    folds.to_csv(out / "fold_metrics.csv", index=False)
    oof.to_csv(out / "predictions.csv", index=False)
    paired.to_csv(out / "paired_accuracy.csv")
    summary.to_csv(out / "summary.csv")
    print(summary.round(4).to_string())
    with (out / "additional.pkl").open("wb") as f:
        pickle.dump(fit_extra(x.loc[dev], y.loc[dev], cfg["seed"]), f)
    models = load_models(base, out)
    keys = set(map(tuple, x.fillna(-99999).assign(target=y).values))
    for site, suffix in SITES.items():
        xx, yy = load_cleveland(f"heart+disease/processed.{suffix}.data")
        keep = [tuple(row) not in keys for row in xx.fillna(-99999).assign(target=yy).values]
        for name, p in infer(models, xx.loc[keep]).items():
            external.append(dict(cohort=site, model=name, samples=len(p),
                                 **metrics(yy.loc[keep], p, .5)))
    pd.DataFrame(external).to_csv(out / "external.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output directory")
    if not (args.base / "external_metrics.csv").exists():
        parser.error("Train the baseline models with --external first")
    evaluate(args.base, args.output)

