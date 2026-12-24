"""Four-model nested evaluation, reusing HeartGAPSO's data and optimizer code.

No historical Cleveland holdout is scored. Every outer prediction is made by
a model whose preprocessing, feature search and threshold exclude that row.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import pickle
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline

from src.data_loader import FEATURE_NAMES, load_cleveland
from src.fitness import FitnessConfig
from src.gapso_optimizer import optimize
from src.genetic_algorithm import GAConfig
from src.models import build_classifier
from src.preprocessing import make_preprocessor
from src.random_forest import InferencePipeline, make_random_forest
from src.statistical_analysis import analyze_features

MODELS = ('RandomForest', 'GAPSO_RF', 'Bagging', 'GradientBoosting')


def metrics(y, p, threshold):
    pred = np.asarray(p) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=float(accuracy_score(y, pred)),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                sensitivity=float(tp / (tp + fn)) if tp + fn else None,
                specificity=float(tn / (tn + fp)) if tn + fp else None,
                precision=float(precision_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                roc_auc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
                brier=float(brier_score_loss(y, p)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def choose_threshold(y, p, min_sensitivity):
    # All tuning probabilities come exclusively from the current training set.
    rows = [dict(threshold=float(t), **metrics(y, p, t))
            for t in np.round(np.arange(.10, .901, .01), 2)]
    feasible = [r for r in rows if r['sensitivity'] >= min_sensitivity]
    winner = max(feasible or rows,
                 key=lambda r: (r['balanced_accuracy'], r['sensitivity'], -abs(r['threshold']-.5)))
    return winner['threshold'], rows


def space(name):
    if name == 'RandomForest':
        return dict(clf__n_estimators=[100, 200, 300], clf__max_depth=[None, 3, 5, 8, 12],
                    clf__min_samples_leaf=[1, 2, 4, 8], clf__min_samples_split=[2, 5, 10],
                    clf__max_features=['sqrt', .5, 1.0], clf__class_weight=[None, 'balanced'])
    if name == 'Bagging':
        return dict(clf__n_estimators=[50, 100, 200], clf__max_samples=[.6, .8, 1.0],
                    clf__max_features=[.7, 1.0],
                    clf__estimator__max_depth=[None, 2, 3, 5, 8],
                    clf__estimator__min_samples_leaf=[1, 2, 4, 8])
    return dict(clf__n_estimators=[50, 100, 200], clf__learning_rate=[.02, .05, .1],
                clf__max_depth=[1, 2, 3], clf__min_samples_leaf=[2, 5, 10, 20],
                clf__subsample=[.7, 1.0], clf__max_features=[None, 'sqrt'])


def fit_model(name, X, y, seed, args):
    inner = StratifiedKFold(args.inner_folds, shuffle=True, random_state=seed)
    history = {}
    if name == 'GAPSO_RF':
        result = optimize(X, y, seed,
                          GAConfig(population_size=6, generations=args.ga_generations,
                                   max_evaluations=args.ga_budget, pso_iterations=2, pso_particles=3),
                          FitnessConfig(folds=args.inner_folds, repeats=1),
                          statistical_analysis=analyze_features(X, y),
                          high_fidelity_candidate_limit=3, fast_promotions=3,
                          stability_candidates=2, stability_seeds=2)
        selected = np.flatnonzero(result['features']).tolist()
        base = make_random_forest(result['params'], seed)
        params = result['params']
        history = {key: result[key] for key in ('history', 'pso_history', 'candidate_audit', 'evaluations')}
    else:
        key = {'RandomForest': 'rf', 'Bagging': 'bagging',
               'GradientBoosting': 'gradient_boosting'}[name]
        selected = list(range(X.shape[1]))
        estimator = Pipeline([('prep', make_preprocessor()), ('clf', build_classifier(key, seed=seed))])
        search = RandomizedSearchCV(estimator, space(name), n_iter=args.search_candidates,
                                    scoring='roc_auc', cv=inner, random_state=seed,
                                    n_jobs=1, error_score='raise', refit=True)
        search.fit(X, y)
        base = clone(search.best_estimator_.named_steps['clf'])
        params = search.best_params_
        history = {'inner_best_auc': float(search.best_score_),
                   'candidates': [{'parameters': p, 'mean_auc': float(v)} for p, v in
                                  zip(search.cv_results_['params'], search.cv_results_['mean_test_score'])]}
    features = X.columns[selected].tolist()
    candidate = Pipeline([('prep', make_preprocessor()), ('clf', base)])
    oof = cross_val_predict(candidate, X[features], y, cv=inner,
                           method='predict_proba', n_jobs=1)[:, 1]
    threshold, threshold_rows = choose_threshold(y, oof, args.min_sensitivity)
    candidate.fit(X[features], y)
    fitted = InferencePipeline(candidate.named_steps['prep'], candidate.named_steps['clf'],
                               selected, threshold, features)
    return fitted, dict(features=features, parameters=params, threshold=threshold,
                        threshold_analysis=threshold_rows, search=history)


def summarize(out):
    folds = pd.read_csv(out/'fold_metrics.csv')
    rows = []
    keys = ['accuracy', 'balanced_accuracy', 'sensitivity', 'specificity', 'precision',
            'f1', 'roc_auc', 'brier', 'runtime_seconds', 'feature_count']
    for name, group in folds.groupby('model', sort=False):
        row = {'model': name}
        for key in keys:
            row[key+'_mean'] = float(group[key].mean())
            row[key+'_std'] = float(group[key].std()) if len(group) > 1 else 0.
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/'summary.csv', index=False)
    predictions = pd.read_csv(out/'outer_predictions.csv')
    repeat_rows = []
    for (name, repeat), group in predictions.groupby(['model', 'repeat']):
        # thresholds differ by outer fold; score classifications separately.
        labels = group.probability.to_numpy() >= group.threshold.to_numpy()
        result = metrics(group.target, group.probability, .5)
        result.update(accuracy=float(accuracy_score(group.target, labels)),
                      balanced_accuracy=float(balanced_accuracy_score(group.target, labels)),
                      f1=float(f1_score(group.target, labels)))
        tn, fp, fn, tp = confusion_matrix(group.target, labels, labels=[0, 1]).ravel()
        result.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                      sensitivity=float(tp/(tp+fn)), specificity=float(tn/(tn+fp)),
                      precision=float(precision_score(group.target, labels, zero_division=0)))
        repeat_rows.append({'model': name, 'repeat': repeat, **result})
    pd.DataFrame(repeat_rows).to_csv(out/'repeat_metrics.csv', index=False)
    selected = Counter()
    for p in out.glob('fold_*/GAPSO_RF.json'):
        selected.update(json.loads(p.read_text())['features'])
    (out/'feature_selection_frequency.json').write_text(json.dumps(dict(selected), indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='heart+disease/processed.cleveland.data')
    parser.add_argument('--output', type=Path, default=Path('research_results/four_models'))
    parser.add_argument('--outer-folds', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--inner-folds', type=int, default=3)
    parser.add_argument('--search-candidates', type=int, default=12)
    parser.add_argument('--ga-budget', type=int, default=30)
    parser.add_argument('--ga-generations', type=int, default=5)
    parser.add_argument('--min-sensitivity', type=float, default=.8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--external', action='store_true', help='Refit development models and evaluate other UCI cohorts once')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists. Use a new output folder to preserve experiments.')
    if args.inner_folds < 3 or args.search_candidates < 1 or args.ga_budget < 6 or args.ga_generations < 1:
        parser.error('Require inner-folds >= 3, search-candidates >= 1, ga-budget >= 6 and ga-generations >= 1')
    if not 0 < args.min_sensitivity <= 1:
        parser.error('min-sensitivity must be in (0,1]')
    out = args.output
    out.mkdir(parents=True)
    Xall, yall = load_cleveland(args.data)
    # Preserve exactly the historical seed-42 holdout, regardless of outer CV seed.
    X, reserved, y, _ = train_test_split(Xall, yall, test_size=.2, stratify=yall, random_state=42)
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    manifest = dict(configuration=configuration, models=MODELS, development_rows=X.index.tolist(),
                    reserved_rows=reserved.index.tolist(), reserved_holdout_scored=False,
                    data_sha256=hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
                    source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in [Path(__file__), *sorted(Path('src').glob('*.py'))]},
                    sklearn=sklearn.__version__, python=platform.python_version(),
                    threshold_policy='Maximize inner OOF balanced accuracy subject to sensitivity >= target; no outer labels used',
                    limitation='Threshold OOF uses hyperparameters/features selected on the same outer-training data; outer validation remains separate. Search budgets differ by algorithm.')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    audit = []
    for name, file in [('Cleveland', args.data), ('Hungarian', 'heart+disease/processed.hungarian.data'),
                       ('Swiss', 'heart+disease/processed.switzerland.data'), ('VA', 'heart+disease/processed.va.data')]:
        xx, yy = load_cleveland(file)
        audit.append(dict(cohort=name, rows=len(xx), positive=int(yy.sum()), negative=int((yy==0).sum()),
                          duplicate_feature_rows=int(xx.duplicated().sum()),
                          missing_fraction=xx.isna().mean().to_dict(),
                          data_sha256=hashlib.sha256(Path(file).read_bytes()).hexdigest()))
    (out/'data_audit.json').write_text(json.dumps(audit, indent=2))
    splitter = RepeatedStratifiedKFold(n_splits=args.outer_folds, n_repeats=args.repeats, random_state=args.seed)
    scores, predictions = [], []
    for fold, (tr, va) in enumerate(splitter.split(X, y)):
        fold_dir = out/f'fold_{fold:02d}'
        fold_dir.mkdir()
        for name in MODELS:
            print(f'Outer fold {fold+1}/{args.outer_folds*args.repeats}: {name}', flush=True)
            start = time.perf_counter()
            model, info = fit_model(name, X.iloc[tr], y.iloc[tr], args.seed+fold, args)
            p = model.predict_proba(X.iloc[va])[:, 1]
            tuned = metrics(y.iloc[va], p, model.threshold)
            default = metrics(y.iloc[va], p, .5)
            scores.append(dict(model=name, fold=fold, repeat=fold//args.outer_folds,
                               threshold=model.threshold, feature_count=len(model.indices),
                               runtime_seconds=time.perf_counter()-start, **tuned,
                               default_accuracy=default['accuracy'], default_sensitivity=default['sensitivity'],
                               default_specificity=default['specificity'], default_balanced_accuracy=default['balanced_accuracy']))
            info.update(train_row_ids=X.index[tr].tolist(), validation_row_ids=X.index[va].tolist())
            (fold_dir/f'{name}.json').write_text(json.dumps(info, indent=2))
            for row, target, probability in zip(X.index[va], y.iloc[va], p):
                predictions.append(dict(model=name, fold=fold, repeat=fold//args.outer_folds,
                                        row_id=int(row), target=int(target), probability=float(probability),
                                        threshold=model.threshold, sex=int(Xall.loc[row, 'sex']), age=float(Xall.loc[row, 'age'])))
            pd.DataFrame(scores).to_csv(out/'fold_metrics.csv', index=False)
            pd.DataFrame(predictions).to_csv(out/'outer_predictions.csv', index=False)
    summary = summarize(out)
    print(summary[['model', 'accuracy_mean', 'sensitivity_mean', 'specificity_mean', 'roc_auc_mean']].to_string(index=False), flush=True)
    if args.external:
        external_rows = []
        for name in MODELS:
            print(f'Refitting {name} on {len(X)} development rows for external testing', flush=True)
            model, info = fit_model(name, X, y, args.seed, args)
            (out/f'{name}_development.pkl').write_bytes(pickle.dumps(model))
            (out/f'{name}_development.json').write_text(json.dumps(info, indent=2))
            for cohort, file in [('Hungarian', 'heart+disease/processed.hungarian.data'),
                                 ('Swiss', 'heart+disease/processed.switzerland.data'),
                                 ('VA', 'heart+disease/processed.va.data')]:
                xx, yy = load_cleveland(file)
                # Exclude identical feature+target records shared with Cleveland.
                cleveland_keys = set(map(tuple, Xall.fillna(-99999).assign(target=yall).to_numpy()))
                keys = list(map(tuple, xx.fillna(-99999).assign(target=yy).to_numpy()))
                keep = np.array([key not in cleveland_keys for key in keys])
                xx, yy = xx.loc[keep], yy.loc[keep]
                p = model.predict_proba(xx)[:, 1]
                external_rows.append(dict(model=name, cohort=cohort, samples=len(xx),
                                          exact_overlap_removed=int((~keep).sum()),
                                          threshold=model.threshold, **metrics(yy, p, model.threshold)))
            pd.DataFrame(external_rows).to_csv(out/'external_metrics.csv', index=False)
    (out/'COMPLETED.json').write_text(json.dumps({'completed': True, 'outer_fits': len(scores)}, indent=2))


if __name__ == '__main__':
    main()
