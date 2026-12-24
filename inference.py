"""Score UCI-coded examples with the six-model voting ensemble."""
import argparse
import json
import pickle
import sys

import numpy as np
import pandas as pd

from ensemble import BASE, OUT, infer, load_models
from src.data_loader import FEATURE_NAMES, load_cleveland

CODES = {"sex": [0, 1], "cp": [1, 2, 3, 4], "fbs": [0, 1],
         "restecg": [0, 1, 2], "exang": [0, 1], "slope": [1, 2, 3],
         "ca": [0, 1, 2, 3], "thal": [3, 6, 7]}


def validate(frame):
    missing = set(FEATURE_NAMES) - set(frame)
    extra = set(frame) - set(FEATURE_NAMES) - {"target"}
    if missing or extra:
        raise ValueError(f"Missing columns {sorted(missing)}, unexpected columns {sorted(extra)}")
    x = frame[FEATURE_NAMES].replace("?", np.nan).apply(pd.to_numeric, errors="raise")
    if x.empty or x.isna().all(axis=1).any() or np.isinf(x.to_numpy()).any():
        raise ValueError("Empty records and infinite values are invalid")
    for col, allowed in CODES.items():
        if not x[col].dropna().isin(allowed).all():
            raise ValueError(f"Invalid {col} code. Expected {allowed} or ?")
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Public or synthetic UCI-format CSV")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--components", action="store_true")
    parser.add_argument("--method", choices=["HybridVote", "AdaptiveVote", "SimpleVote", "RoutedLR"],
                        default="HybridVote")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("Threshold must be between 0 and 1")
    print("Research demonstration only. Scores are not diagnostic probabilities.", file=sys.stderr)
    try:
        if args.input:
            data = pd.read_csv(args.input, na_values=["?"])
        else:
            data, _ = load_cleveland("heart+disease/processed.cleveland.data")
            data = data.iloc[:4]
            print("Known Cleveland rows, not an accuracy test.", file=sys.stderr)
        x = validate(data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    scores = infer(load_models(BASE, OUT), x)
    if args.method != "HybridVote":
        from adaptive import DEST, predict
        with (DEST / "panels.pkl").open("rb") as f:
            scores.update(predict(pickle.load(f), x, scores["HybridVote"]))
    for i, score in enumerate(scores[args.method]):
        row = dict(row=i, score=float(score), threshold=args.threshold,
                   prediction=int(score >= args.threshold))
        if args.components:
            row["components"] = {k: float(v[i]) for k, v in scores.items() if k != args.method}
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()

