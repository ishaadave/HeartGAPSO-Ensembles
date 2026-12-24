import pickle
import unittest
import numpy as np
import pandas as pd

from adaptive import DEST, predict
from ensemble import SITES, OUT, infer, load_models
from research_compare import metrics
from src.data_loader import load_cleveland


class AdaptiveChecks(unittest.TestCase):
    def test_matched_results(self):
        v1 = pd.read_csv(OUT / "predictions.csv")
        v2 = pd.read_csv(DEST / "predictions.csv")
        for col in ("fold", "row_id", "target", "Logistic", "HybridVote"):
            np.testing.assert_allclose(v1[col], v2[col], atol=1e-6)
        summary = pd.read_csv(DEST / "summary.csv", index_col=0)
        for method, row in summary.iterrows():
            m = pd.DataFrame([metrics(g.target, g[method], .5) for _, g in v2.groupby("fold")])
            np.testing.assert_allclose(m.mean()[row.index], row)

    def test_weight_constraints(self):
        w = pd.read_csv(DEST / "weights.csv").iloc[:, 3:].values
        self.assertEqual(w.shape, (40, 5))
        self.assertTrue((w >= -1e-9).all())
        np.testing.assert_allclose(w.sum(axis=1), 1.)

    def test_routing_and_external_results(self):
        with (DEST / "panels.pkl").open("rb") as f:
            bundle = pickle.load(f)
        models = load_models()
        saved = pd.read_csv(DEST / "external.csv").set_index(["site", "model"])
        for site, name in SITES.items():
            x, y = load_cleveland(f"heart+disease/processed.{name}.data")
            p = predict(bundle, x, infer(models, x)["HybridVote"])
            missing = x[["ca", "thal"]].isna().any(axis=1)
            np.testing.assert_allclose(p["AdaptiveVote"][missing], p["RoutedStack"][missing])
            np.testing.assert_allclose(p["SimpleVote"][missing], p["RoutedLR"][missing])
            for method, prob in p.items():
                for key, value in metrics(y, prob, .5).items():
                    self.assertAlmostEqual(value, saved.loc[(site, method), key])

