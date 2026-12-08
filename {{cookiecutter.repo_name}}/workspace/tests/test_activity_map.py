"""Known-answer tests for phenotypic-activity mAP (GitHub issue #4)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from hca_pipeline.metrics_qc import run_treatment_vs_control

FEATURES = [f"Cells_Intensity_Feature{i}_AOPI" for i in range(40)]


def simulate(groups, *, seed=0, n_plates=2):
    """Build well profiles. ``groups`` rows are (treatment, control type, dose, wells, shift).

    ``shift`` is added to the first 10 features, so groups with the same
    positive shift share one phenotype and ``shift=0`` looks like the controls.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for treatment, control_type, dose, n_wells, shift in groups:
        for i in range(n_wells):
            values = rng.normal(size=len(FEATURES))
            values[:10] += shift
            rows.append({
                "Metadata_Plate": f"P{i % n_plates + 1}", "Metadata_Treatment": treatment,
                "Metadata_Control_Type": control_type, "Metadata_Concentration": dose,
                **dict(zip(FEATURES, values)),
            })
    return pd.DataFrame(rows)


KNOWN_ANSWER = [
    ("DMSO", "negcon", np.nan, 16, 0.0),
    ("A", "poscon", 10.0, 4, 6.0),
    ("B", "trt", 10.0, 4, 6.0),
    ("inactive", "trt", 10.0, 4, 0.0),
]


def run(df, **kwargs):
    return run_treatment_vs_control(
        df, FEATURES, "Metadata_Treatment", "Metadata_Control_Type",
        negcon_values=["negcon"], poscon_values=["poscon"], plate_col="Metadata_Plate",
        null_size_copairs=2000, **kwargs,
    )


def check(result, name):
    return next(c for c in result["sc22_status"]["checks"] if c["check"] == name)


class ActivityMapTests(unittest.TestCase):
    def test_actives_sharing_a_phenotype_are_active_and_the_inactive_one_is_not(self):
        rows = run(simulate(KNOWN_ANSWER))["results"].set_index("treatment")

        for name in ("A", "B"):
            self.assertGreater(rows.loc[name, "mAP_vs_negcon"], 0.9, name)
            self.assertLess(rows.loc[name, "fdr_p_value"], 0.05, name)
        # 3 replicates ranked among 16 controls: random retrieval is near 0.25.
        self.assertLess(rows.loc["inactive", "mAP_vs_negcon"], 0.5)
        self.assertGreaterEqual(rows.loc["inactive", "fdr_p_value"], 0.05)
        self.assertNotIn("DMSO", rows.index)  # controls are references, never queries

    def test_each_dose_is_its_own_condition(self):
        df = simulate([
            ("DMSO", "negcon", np.nan, 16, 0.0),
            ("A", "trt", 1.0, 4, 0.0),
            ("A", "trt", 10.0, 4, 6.0),
            ("untreated-like", "trt", np.nan, 4, 6.0),
        ])
        rows = run(df, dose_col="Metadata_Concentration")["results"].set_index("condition")

        self.assertEqual(sorted(rows.index), ["A | 1", "A | 10", "untreated-like"])
        self.assertFalse(rows.loc["A | 1", "fdr_significant"])
        self.assertTrue(rows.loc["A | 10", "fdr_significant"])
        self.assertEqual(rows.loc["A | 10", "dose"], 10.0)
        self.assertEqual(rows.loc["A | 10", "n_wells"], 4)
        self.assertEqual(rows.loc["A | 10", "n_plates"], 2)

    def test_experiment_without_a_concentration_column(self):
        df = simulate(KNOWN_ANSWER).drop(columns="Metadata_Concentration")
        rows = run(df, dose_col=None)["results"]

        self.assertEqual(sorted(rows["condition"]), ["A", "B", "inactive"])
        self.assertTrue(rows["dose"].isna().all())

    def test_pseudo_treatment_from_control_wells_is_not_active(self):
        result = run(simulate(KNOWN_ANSWER))
        pseudo = check(result, "pseudo_treatment")

        self.assertTrue(pseudo["pass"], pseudo["description"])
        self.assertGreaterEqual(pseudo["value"], 0.05)
        self.assertTrue(result["sc22_status"]["sc22_pass"])
        self.assertEqual(pseudo, check(run(simulate(KNOWN_ANSWER)), "pseudo_treatment"))  # seeded

    def test_pseudo_treatment_that_cannot_be_built_fails(self):
        df = simulate([("DMSO", "negcon", np.nan, 2, 0.0), ("A", "poscon", 10.0, 4, 6.0)])

        self.assertFalse(check(run(df), "pseudo_treatment")["pass"])

    def test_inactive_positive_control_fails(self):
        df = simulate([("DMSO", "negcon", np.nan, 16, 0.0), ("A", "poscon", 10.0, 4, 0.0)])

        self.assertFalse(check(run(df), "poscon_separation")["pass"])

    def test_single_well_condition_is_listed_as_not_testable(self):
        df = simulate(KNOWN_ANSWER + [("single", "trt", 10.0, 1, 6.0)])
        row = run(df)["results"].set_index("treatment").loc["single"]

        self.assertTrue(np.isnan(row["mAP_vs_negcon"]))
        self.assertFalse(row["fdr_significant"])
        self.assertEqual(row["effect_detectability_quadrant"], "Not testable (fewer than 2 wells)")

    def test_no_replicated_condition_gives_not_testable_rows_not_a_crash(self):
        df = simulate([("DMSO", "negcon", np.nan, 16, 0.0), ("A", "poscon", 10.0, 1, 6.0)])
        result = run(df)

        self.assertTrue(result["results"]["mAP_vs_negcon"].isna().all())
        self.assertFalse(check(result, "poscon_separation")["pass"])


if __name__ == "__main__":
    unittest.main()
