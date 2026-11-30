import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from mcpstudy.calibration import balanced_bins, conformal_threshold, fixed_bins, predict
from mcpstudy.data import read_scored_csv
from mcpstudy.demo import generate
from mcpstudy.pipeline import run
from mcpstudy.live import load_bundle, decisions


class CalibrationTests(unittest.TestCase):
    def test_finite_sample_rank_and_sparse_group(self):
        self.assertEqual(conformal_threshold(np.arange(199), .005), 198)
        self.assertTrue(math.isinf(conformal_threshold(np.arange(198), .005)))
        self.assertEqual(conformal_threshold(np.arange(1000), .01), 990)

    def test_equal_lengths_stay_in_same_bin(self):
        bins = balanced_bins(np.array([2, 2, 3, 3, 7, 7, 10, 10]), 4, 12)
        self.assertEqual(bins.count, 4)
        for length in (2, 3, 7, 10):
            self.assertEqual(len(set(bins.assign(np.array([length] * 3)))), 1)

    def test_strict_threshold_and_sparse_infinite(self):
        bins = fixed_bins(9, 5)
        labels, _, _ = predict(np.array([.8, .81, 1.0]), np.array([2, 2, 7]),
                               bins, np.array([.8, math.inf]))
        self.assertEqual(labels.tolist(), [0, 1, 0])


class PipelineTests(unittest.TestCase):
    def test_reject_group_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            pd.DataFrame({"id": [1, 2], "text": ["human one", "ai two"],
                          "label": [0, 1], "split": ["design", "test"],
                          "group_id": ["same", "same"],
                          "score_likelihood": [.1, .2],
                          "length_likelihood": [5, 5]}).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "span splits"):
                read_scored_csv(str(path), ("likelihood",))

    def test_end_to_end_outputs_for_both_methods(self):
        with tempfile.TemporaryDirectory() as tmp:
            input_path = str(Path(tmp) / "demo.csv")
            out = str(Path(tmp) / "results")
            generate(input_path, n_human=170, n_ai=50, max_tokens=200)
            result = run(input_path, out, ("binoculars", "logrank", "likelihood"),
                         alphas=(.1,), seeds=(42, 43), width=50, max_tokens=200,
                         n_design=30, n_cal=100, n_test_human=30, n_test_ai=30,
                         charts=False)
            self.assertEqual(len(result), 12)
            self.assertEqual(set(result.method), {"fixed", "balanced"})
            self.assertTrue((Path(out) / "predictions.csv").exists())
            prediction = pd.read_csv(Path(out) / "predictions.csv")
            self.assertEqual(len(prediction), 2 * 3 * 2 * 60)
            self.assertTrue((result.fpr >= 0).all())
            bundle = load_bundle(out, seed=42, alpha=.1)
            live = decisions(bundle, {
                name: (.4, 45, 10.0) for name in ("binoculars", "logrank", "likelihood")
            })
            self.assertEqual(len(live), 6)
            self.assertEqual(set(live.metode), {"fixed", "balanced"})


if __name__ == "__main__":
    unittest.main()
