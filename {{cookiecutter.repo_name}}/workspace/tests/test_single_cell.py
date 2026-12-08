"""The grouped classifier must work when a treatment has too few wells to be split."""

import unittest

import numpy as np

from hca_pipeline.single_cell import train_lgbm_classifier_with_shap


class GroupedClassifierTests(unittest.TestCase):
    def test_a_treatment_in_a_single_well_does_not_crash_any_split(self):
        rng = np.random.default_rng(0)
        labels = np.repeat(["A", "B", "C"], [80, 80, 20])
        groups = np.repeat([f"w{i}" for i in range(9)], 20)  # A and B: 4 wells, C: 1 well
        X = rng.normal(size=(len(labels), 3)) + (labels == "B")[:, None] * 3
        for seed in range(12):  # some seeds put the C well in the test split
            with self.subTest(seed=seed):
                result = train_lgbm_classifier_with_shap(
                    X, labels, groups, feature_names=["f1", "f2", "f3"],
                    random_state=seed, n_estimators=5,
                )
                self.assertNotIn("message", result)
                self.assertIn("C", result["untested_labels"] + list(labels[result["test_idx"]]))
                self.assertFalse(result["train_wells"] & result["test_wells"])


if __name__ == "__main__":
    unittest.main()
