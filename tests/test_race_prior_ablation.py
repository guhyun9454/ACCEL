from pathlib import Path
import importlib.util
import json
import tempfile
import unittest

import numpy as np


_spec = importlib.util.spec_from_file_location(
    "race_prior_ablation",
    Path(__file__).resolve().parents[1] / "code" / "race_prior_ablation.py",
)
_ablation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ablation)


class TestRacePriorAblation(unittest.TestCase):
    def test_prediction_report_separates_prefix_and_pairwise_wins(self):
        labels = np.asarray([0, 1, 2, 3])
        predictions = {
            "raw": np.asarray([0, 0, 2, 0]),
            "pride_arithmetic": np.asarray([0, 0, 1, 3]),
            "accel_geometric_mu_only": np.asarray([0, 1, 1, 0]),
            "accel_empirical_mixture": np.asarray([0, 1, 2, 0]),
        }

        report = _ablation.build_prediction_report(
            labels=labels,
            predictions_by_variant=predictions,
            prefix_ids=[0],
            k=4,
        )

        empirical = report["all"]["accel_empirical_mixture"]
        self.assertEqual(empirical["w2c_vs_pride_count"], 2)
        self.assertEqual(empirical["c2w_vs_pride_count"], 1)
        self.assertAlmostEqual(empirical["accuracy_delta_vs_pride"], 0.25)
        self.assertEqual(
            report["nonprefix"]["pride_arithmetic"]["n"],
            3,
        )

    def test_prediction_report_requires_matching_lengths(self):
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            _ablation.build_prediction_report(
                labels=np.asarray([0, 1]),
                predictions_by_variant={
                    "pride_arithmetic": np.asarray([0]),
                },
                prefix_ids=[],
                k=2,
            )

    def _load(self, sample_ids):
        rows = [
            {"type": "result", "data": {"idx": i, "probs": probs, "ideal": ideal}}
            for i, (probs, ideal) in zip(
                sample_ids,
                [([[0.9, 0.1]], "A"), ([[0.9, 0.1]], "B"), ([[0.2, 0.8]], "B")],
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "race.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return _ablation.load_results(path, "AB")

    def test_load_results_keeps_distinct_rows(self):
        probs, labels = self._load([0, 1, 2])
        self.assertEqual(len(probs), 3)
        self.assertEqual(list(labels), [0, 1, 1])

    def test_load_results_rejects_duplicate_idx(self):
        # A question scored twice would be counted twice in every accuracy.
        with self.assertRaisesRegex(ValueError, "duplicate result idx: 0"):
            self._load([0, 1, 0])


if __name__ == "__main__":
    unittest.main()
