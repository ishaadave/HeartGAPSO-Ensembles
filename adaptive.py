"""Availability-aware voting study. Uses saved, matched outer tree predictions."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from ensemble import BASE, OUT, SITES, MODELS, pipeline, load_models, infer
from research_compare import metrics
from src.data_loader import load_cleveland

DEST = Path("research_results/adaptive_v2")
FIELDS = ("ca", "thal")
CS = (.01, .1, 1., 10.)
PANELS = ((), ("ca",), ("thal",), FIELDS)


def restrict(x, excluded):
    # Constant columns remove excluded measurements without changing schema.
    return x.assign(**{name: 0. for name in excluded})


def fit_members(x, y):
    prep = pipeline(LogisticRegression())[0]
    z = prep.fit_transform(x)
    members = [LogisticRegression(C=c, max_iter=2000).fit(z, y) for c in CS]
    members.append(SVC(C=1, gamma="scale").fit(z, y))
    return prep, members


def scores(fitted, x):
    from scipy.special import expit
    prep, models = fitted
    z = prep.transform(x)
    p = [m.predict_proba(z)[:, 1] for m in models[:-1]]
    # Fixed sigmoid margin transform. No probability calibration claim.
    return np.column_stack(p + [expit(models[-1].decision_function(z))])


def fit_panel(x, y, excluded, seed):
    data = restrict(x, excluded)
    predictions = np.empty((len(y), len(CS) + 1))
    splits = StratifiedKFold(5, shuffle=True, random_state=seed)
    for tr, va in splits.split(data, y):
        inner = fit_members(data.iloc[tr], y.iloc[tr])
        predictions[va] = scores(inner, data.iloc[va])
    loss = lambda w: np.mean((predictions @ w - y.to_numpy()) ** 2)
    result = minimize(loss, np.full(5, .2), method="SLSQP",
                      bounds=[(0., 1.)] * 5, constraints={"type": "eq", "fun": lambda w: w.sum()-1},
                      options={"ftol": 1e-10})
    if not result.success:
        raise RuntimeError(result.message)
    best = np.argmin(((predictions[:, :-1] - y.to_numpy()[:, None]) ** 2).mean(axis=0))
    return fit_members(data, y), result.x, int(best)


def train(x, y, seed):
    return {fields: fit_panel(x, y, fields, seed) for fields in PANELS}


def predict(bundle, x, hybrid):
    output = {}
    for fields, (members, weights, best) in bundle.items():
        matrix = scores(members, restrict(x, fields))
        if not fields:
            output["Logistic"] = matrix[:, 2]
            output["TunedLR"] = matrix[:, best]
            output["FullStack"] = matrix @ weights
            output["RoutedLR"] = matrix[:, best].copy()
            output["RoutedStack"] = output["FullStack"].copy()
        else:
            mask = np.ones(len(x), dtype=bool)
            for name in FIELDS:
                mask &= x[name].isna().to_numpy() == (name in fields)
            output["RoutedLR"][mask] = matrix[mask, best]
            output["RoutedStack"][mask] = matrix[mask] @ weights
    output["HybridVote"] = np.asarray(hybrid)
    # Include the original six-model vote only on complete panels.
    complete = x[list(FIELDS)].notna().all(axis=1)
    output["AdaptiveVote"] = np.where(complete, .75 * output["RoutedStack"] + .25 * hybrid,
                                      output["RoutedStack"])
    # Secondary analysis added after inspecting the primary comparison.
    output["SimpleVote"] = np.where(complete, .75 * output["RoutedLR"] + .25 * hybrid,
                                    output["RoutedLR"])
    return output


def run(out):
    if out.exists():
        raise FileExistsError("Use an unused output directory")
    manifest = json.loads((BASE / "manifest.json").read_text())
    x, y = load_cleveland(manifest["configuration"]["data"])
    dev = manifest["development_rows"]
    if set(dev) & set(manifest["reserved_rows"]) or len(set(dev)) != 242:
        raise ValueError("Unexpected development partition")
    oof = pd.read_csv(OUT / "predictions.csv", float_precision="round_trip")
    if len(oof) != 484 or set(oof.row_id) != set(dev) or set(oof.fold) != set(range(10)):
        raise ValueError("Unexpected validation records")
    rows, records, weights, external, stress = [], [], [], [], []
    for fold, val in oof.groupby("fold"):
        tr = [i for i in dev if i not in set(val.row_id)]
        for name in MODELS:
            info = json.loads((BASE / f"fold_{fold:02d}/{name}.json").read_text())
            if set(tr) != set(info["train_row_ids"]) or sorted(val.row_id) != sorted(info["validation_row_ids"]):
                raise ValueError("Training or validation mismatch")
        bundle = train(x.loc[tr], y.loc[tr], 42 + fold)
        for fields, (_, w, best) in bundle.items():
            weights.append([fold, "+".join(fields) or "none", CS[best], *w])
        p = predict(bundle, x.loc[val.row_id], val.HybridVote.to_numpy())
        np.testing.assert_allclose(p["Logistic"], val.Logistic, atol=1e-6)
        target = y.loc[val.row_id].to_numpy()
        # Paired masking isolates availability from changes in site and case mix.
        for omitted in PANELS[1:]:
            masked = x.loc[val.row_id].assign(**{k: np.nan for k in omitted})
            simulated = predict(bundle, masked, np.zeros(len(masked)))
            for k in ("Logistic", "TunedLR", "FullStack", "RoutedLR", "RoutedStack"):
                stress.append(dict(fold=fold, masked="+".join(omitted), model=k,
                                   **metrics(target, simulated[k], .5)))
        np.testing.assert_array_equal(target, val.target)
        records.append(pd.DataFrame(dict(fold=fold, row_id=val.row_id.values, target=target, **p)))
        for name, prob in p.items():
            rows.append(dict(model=name, fold=fold, **metrics(target, prob, .5)))
    frame = pd.concat(records, ignore_index=True)
    folds = pd.DataFrame(rows)
    cols = ["accuracy", "sensitivity", "specificity", "roc_auc", "brier"]
    summary = folds.groupby("model")[cols].mean().sort_values("accuracy", ascending=False)
    print(summary.round(5).to_string(), flush=True)
    bundle = train(x.loc[dev], y.loc[dev], 42)
    old = load_models()
    for site, suffix in SITES.items():
        xx, yy = load_cleveland(f"heart+disease/processed.{suffix}.data")
        pred = predict(bundle, xx, infer(old, xx)["HybridVote"])
        for name, prob in pred.items():
            external.append(dict(site=site, model=name, **metrics(yy, prob, .5)))
    sites = pd.DataFrame(external)
    print(sites[["site", "model", *cols]].round(4).to_string(index=False))
    out.mkdir(parents=True)
    frame.to_csv(out / "predictions.csv", index=False)
    folds.to_csv(out / "folds.csv", index=False)
    summary.to_csv(out / "summary.csv")
    sites.to_csv(out / "external.csv", index=False)
    pd.DataFrame(stress).to_csv(out / "masked_folds.csv", index=False)
    paired = []
    correct = frame[list(p)].ge(.5).eq(frame.target, axis=0)
    for method in ("AdaptiveVote", "SimpleVote"):
        for ref in ("Logistic", "RoutedLR", "HybridVote"):
            delta = correct[method].astype(int) - correct[ref].astype(int)
            grouped = delta.groupby(frame.row_id).mean().values
            draws = np.random.default_rng(42).choice(grouped, (5000, len(grouped))).mean(axis=1)
            paired.append(dict(method=method, reference=ref, gained=(delta == 1).sum(),
                               lost=(delta == -1).sum(), difference=delta.mean(),
                               low=np.quantile(draws, .025), high=np.quantile(draws, .975)))
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    pd.DataFrame(weights, columns=["fold", "omitted", "best_C", *[f"C_{c}" for c in CS], "SVM"]).to_csv(
        out / "weights.csv", index=False)
    with (out / "panels.pkl").open("wb") as f:
        pickle.dump(bundle, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output)

