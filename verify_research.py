"""Audit saved evidence: outer isolation, coverage, hashes and metric consistency."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from research_compare import MODELS, metrics
from src.data_loader import load_cleveland


def main():
    if not __debug__:
        raise RuntimeError('Verification requires assertions enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('research_results/four_models_v1'))
    args = parser.parse_args()
    run = args.run
    assert (run/'COMPLETED.json').exists(), 'Run is incomplete'
    manifest = json.loads((run/'manifest.json').read_text())
    X, y = load_cleveland(manifest['configuration']['data'])
    assert hashlib.sha256(Path(manifest['configuration']['data']).read_bytes()).hexdigest() == manifest['data_sha256']
    for file, expected in manifest['source_sha256'].items():
        source = Path(file.replace(chr(92), "/"))
        # The runner's own __file__ was absolute; check the current copy for portability.
        if source.is_absolute() or ':' in file:
            source = Path(source.name)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == expected, f'Source changed: {source}'
    reserved = set(manifest['reserved_rows'])
    development = set(manifest['development_rows'])
    assert not reserved & development
    assert reserved | development == set(X.index)
    assert manifest['reserved_holdout_scored'] is False
    predictions = pd.read_csv(run/'outer_predictions.csv')
    folds = pd.read_csv(run/'fold_metrics.csv')
    expected_folds = manifest['configuration']['outer_folds'] * manifest['configuration']['repeats']
    assert set(predictions.model) == set(MODELS)
    assert len(folds) == expected_folds*4
    assert np.isfinite(predictions.probability).all()
    assert predictions.probability.between(0, 1).all()
    assert not set(predictions.row_id) & reserved
    for (name, repeat), group in predictions.groupby(['model', 'repeat']):
        assert len(group) == len(development)
        assert group.row_id.nunique() == len(development)
        assert set(group.row_id) == development
    for _, row in folds.iterrows():
        group = predictions[(predictions.model == row.model) & (predictions.fold == row.fold)]
        info = json.loads((run/f'fold_{int(row.fold):02d}'/f'{row.model}.json').read_text())
        train = set(info['train_row_ids'])
        validation = set(info['validation_row_ids'])
        assert not train & validation
        assert train | validation == development
        assert not train & reserved and not validation & reserved
        assert set(group.row_id) == validation
        assert (group.target.to_numpy() == y.loc[group.row_id].to_numpy()).all()
        assert np.allclose(group.threshold, info['threshold'])
        cm = confusion_matrix(group.target, group.probability >= group.threshold, labels=[0, 1]).ravel()
        assert np.array_equal(cm, [row.tn, row.fp, row.fn, row.tp])
        assert np.isclose((cm[0]+cm[3])/cm.sum(), row.accuracy)
        assert set(info['features']).issubset(X.columns)
        if row.model == 'GAPSO_RF':
            assert info['search']['evaluations'] > 0
    result = dict(passed=True, outer_models=len(folds), outer_predictions=len(predictions),
                  development_records=len(development), historical_holdout_records=len(reserved),
                  checks=['source/data hashes', 'training-validation separation', 'historical holdout exclusion',
                          'one OOF prediction per record per repeat per model', 'labels match source data',
                          'finite probability range', 'confusion matrices and accuracy recomputed'])
    if (run/'external_metrics.csv').exists():
        external = pd.read_csv(run/'external_metrics.csv')
        cohort_files = {'Hungarian': 'processed.hungarian.data', 'Swiss': 'processed.switzerland.data',
                        'VA': 'processed.va.data'}
        cleveland = set(map(tuple, X.fillna(-99999).assign(target=y).to_numpy()))
        saved_predictions = []
        for name in MODELS:
            with (run/f'{name}_development.pkl').open('rb') as file:
                model = pickle.load(file)
            info = json.loads((run/f'{name}_development.json').read_text())
            assert model.feature_names == info['features']
            assert model.threshold == info['threshold']
            for cohort, filename in cohort_files.items():
                xx, yy = load_cleveland(Path('heart+disease')/filename)
                keys = list(map(tuple, xx.fillna(-99999).assign(target=yy).to_numpy()))
                keep = np.array([key not in cleveland for key in keys])
                xx, yy = xx.loc[keep], yy.loc[keep]
                probabilities = model.predict_proba(xx)[:, 1]
                actual = metrics(yy, probabilities, model.threshold)
                expected = external[(external.model == name) & (external.cohort == cohort)].iloc[0]
                assert len(xx) == expected.samples
                for key, value in actual.items():
                    assert np.isclose(value, expected[key]), f'Serialized external inference mismatch: {name}, {cohort}, {key}'
                for row_id, label, probability in zip(xx.index, yy, probabilities):
                    saved_predictions.append(dict(model=name, cohort=cohort, row_id=int(row_id),
                                                  target=int(label), probability=float(probability),
                                                  threshold=model.threshold))
        pd.DataFrame(saved_predictions).to_csv(run/'external_predictions.csv', index=False)
        result['external_predictions'] = len(saved_predictions)
        result['checks'].append('all four serialized models reproduce all external metrics')
    (run/'VERIFICATION.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
