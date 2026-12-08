"""Leave-one-plate-out LDA with designs that used to crash NB05."""

import unittest

import numpy as np
import pandas as pd

from hca_pipeline.modelling import run_modelling_space


def _space(conditions, doses=None, seed=0):
    """Wells for ``{name: plates}``, four wells per name and plate, well-separated classes."""
    rng = np.random.default_rng(seed)
    rows, matrix = [], []
    for code, (name, plates) in enumerate(conditions.items()):
        for plate in plates:
            for _ in range(4):
                rows.append({"treatment": name, "plate": plate, "dose": (doses or {}).get(name, 1.0)})
                matrix.append(rng.normal(0, 0.1, 5) + 3 * np.eye(5)[code])
    return np.array(matrix), pd.DataFrame(rows)


def _run(matrix, metadata):
    return run_modelling_space(
        space_name="original", space_label="Original", X_latent=matrix, metadata_df=metadata,
        treatment_col="treatment", plate_col="plate",
        dose_col="dose", n_qc_permutations=9, run_umap=False,
    )


class LeaveOnePlateOutTests(unittest.TestCase):
    def test_condition_on_one_plate_is_left_unscored_not_counted_as_wrong(self):
        matrix, metadata = _space(
            {"DMSO": ["P1", "P2"], "A": ["P1", "P2"], "B": ["P1"]}, doses={"A": 10.0}
        )
        result = _run(matrix, metadata)
        for key in ("treatment_lda", "dose_lda"):
            cv = result[key]["cv"].set_index("held_out_plate")
            self.assertEqual(cv.loc["P1", "n_wells_scored"], 8)
            self.assertEqual(cv.loc["P1", "n_wells_not_scored"], 4)
            self.assertEqual(cv.loc["P2", "n_wells_not_scored"], 0)
            self.assertTrue((cv["accuracy"] == 1.0).all())
        self.assertEqual(result["dose_lda"]["confusion_matrix"].to_numpy().sum(), 16)

    def test_no_condition_shared_between_plates_skips_cross_validation(self):
        matrix, metadata = _space({"DMSO": ["P1"], "A": ["P2"]}, doses={"A": 10.0})
        result = _run(matrix, metadata)
        self.assertIn("message", result["treatment_lda"]["cv"])
        self.assertIn("message", result["dose_lda"]["cv"])
        self.assertIsNone(result["dose_lda"]["confusion_matrix"])
        self.assertTrue(np.isnan(result["summary"]["treatment_cv_accuracy"]))

    def test_text_doses_become_class_names(self):
        matrix, metadata = _space(
            {"DMSO": ["P1", "P2"], "A": ["P1", "P2"]}, doses={"DMSO": np.nan, "A": "10 uM"}
        )
        metadata.loc[metadata["treatment"] == "A", "dose"] = (["10 uM"] * 4 + ["1 uM"] * 4)
        result = _run(matrix, metadata)
        self.assertEqual(result["dose_lda"]["dose_classes"], ["A | 1 uM", "A | 10 uM", "DMSO"])


if __name__ == "__main__":
    unittest.main()
