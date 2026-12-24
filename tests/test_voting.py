"""Checks for the published run. Run with python -m unittest discover -s tests."""
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ensemble import BASE, OUT, MODELS, SITES, combine, infer, load_models
from inference import validate
from research_compare import metrics
from src.data_loader import load_cleveland


class VotingTests(unittest.TestCase):
    def test_weights(self):
        scores = dict.fromkeys(MODELS, np.zeros(2))
        scores["GAPSO_RF"] = np.array([1., 0.])
        scores.update(Logistic=np.ones(2), RBF=np.zeros(2))
        np.testing.assert_allclose(combine(scores)["HybridVote"], [5/12, 1/3])

    def test_input(self):
        sample = pd.read_csv("examples/demo.csv")
        self.assertEqual(validate(sample).shape[1], 13)
        for invalid in [sample.drop(columns="age"), sample.assign(cp=9),
                        sample.assign(age=np.inf), sample.assign(identifier=123)]:
            with self.assertRaises(ValueError):
                validate(invalid)

    def test_inputs_unchanged(self):
        for row in json.loads((BASE / "data_audit.json").read_text()):
            name = SITES.get(row["cohort"], "cleveland")
            data = Path(f"heart+disease/processed.{name}.data")
            self.assertEqual(hashlib.sha256(data.read_bytes()).hexdigest(), row["data_sha256"])

    def test_published_predictions(self):
        m = json.loads((BASE / "manifest.json").read_text())
        _, y = load_cleveland(m["configuration"]["data"])
        pred = pd.read_csv(OUT / "predictions.csv", float_precision="round_trip")
        self.assertEqual(set(pred.repeat), {0, 1})
        self.assertEqual(set(pred.fold), set(range(10)))
        for _, part in pred.groupby("repeat"):
            self.assertEqual(sorted(part.row_id), sorted(m["development_rows"]))
        self.assertFalse(set(pred.row_id) & set(m["reserved_rows"]))
        np.testing.assert_array_equal(y.loc[pred.row_id], pred.target)
        base = pd.read_csv(BASE / "outer_predictions.csv")
        joined = pred.set_index(["fold", "row_id"])
        for name in MODELS:
            expected = base[base.model == name].set_index(["fold", "row_id"])
            np.testing.assert_allclose(joined[name], expected.loc[joined.index, "probability"])
        self.assertTrue(pred.iloc[:, 4:].apply(lambda col: col.between(0, 1).all()).all())
        hybrid = (pred[list(MODELS)].mean(axis=1) + pred.Logistic + pred.RBF) / 3
        np.testing.assert_allclose(hybrid, pred.HybridVote)
        summary = pd.read_csv(OUT / "summary.csv", index_col=0)
        for name, row in summary.iterrows():
            fold = pd.DataFrame([metrics(g.target, g[name], .5) for _, g in pred.groupby("fold")])
            np.testing.assert_allclose(fold.mean()[row.index], row)

    def test_external_models(self):
        models = load_models()
        saved = pd.read_csv(OUT / "external.csv").set_index(["cohort", "model"])
        for site, suffix in SITES.items():
            x, y = load_cleveland(f"heart+disease/processed.{suffix}.data")
            for model, score in infer(models, x).items():
                expected = saved.loc[(site, model)]
                self.assertEqual(len(y), expected.samples)
                for key, value in metrics(y, score, .5).items():
                    self.assertAlmostEqual(value, expected[key])

