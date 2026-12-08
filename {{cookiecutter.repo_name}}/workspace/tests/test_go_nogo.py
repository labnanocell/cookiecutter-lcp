"""Known-answer tests for the NB03 Go/No-Go rules."""

from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from hca_pipeline.metrics_qc import (
    generate_go_nogo_dashboard,
    run_cross_plate_batch,
    run_dose_response,
    run_per_plate_qc,
    run_treatment_vs_control,
)
from test_activity_map import FEATURES, simulate

COLUMNS = ("Metadata_Treatment", "Metadata_Plate", "Metadata_Control_Type")
GOOD_SCREEN = [
    ("DMSO", "negcon", np.nan, 16, 0.0),
    ("POS", "poscon", 10.0, 8, 6.0),
    ("A", "trt", 1.0, 8, 1.5),
    ("A", "trt", 10.0, 8, 4.0),
    ("A", "trt", 100.0, 8, 10.0),
]


def screen(rows=GOOD_SCREEN, **kwargs):
    """``simulate``, with the positive control moved to its own features.

    If it shares compound A's phenotype, PR's cross-treatment null contains
    near-identical pairs and PR fails on a good screen.
    """
    df = simulate(rows, **kwargs)
    pos = df["Metadata_Treatment"] == "POS"
    df.loc[pos, FEATURES] = np.roll(df.loc[pos, FEATURES].to_numpy(), 20, axis=1)
    return df


def dashboard(df, dose_col="Metadata_Concentration", **pr_thresholds):
    """Run the NB03 steps on ``df`` and return the dashboard."""
    treatment, plate, control = COLUMNS
    kw = {"negcon_values": ["negcon"], "poscon_values": ["poscon"]}
    qc = run_per_plate_qc(
        df, FEATURES, treatment, plate, control, n_null=500, null_size_copairs=500,
        **kw, **pr_thresholds,
    )
    batch = run_cross_plate_batch(
        df, FEATURES, treatment, plate, control, n_null=500, null_size_copairs=500, **kw,
    )
    dose = run_dose_response(df, FEATURES, treatment, dose_col, null_size_copairs=500)
    tvc = run_treatment_vs_control(
        df, FEATURES, treatment, control, plate_col=plate, dose_col=dose_col,
        null_size_copairs=2000, **kw,
    )
    return generate_go_nogo_dashboard(qc, batch, dose, tvc)


def status(result):
    return result["checks"].set_index("check_id")["status"].to_dict()


class GoNoGoTests(unittest.TestCase):
    def test_good_screen_is_go_and_json_friendly(self):
        result = dashboard(screen(GOOD_SCREEN))
        checks = status(result)

        self.assertEqual(result["decision"], "GO", result["rationale"])
        for check_id in ("SC-22", "SC-20", "SC-21"):
            self.assertEqual(checks[check_id], "PASS", check_id)
        critical = result["checks"].query("critical")["check_id"].tolist()
        self.assertEqual(critical, ["SC-22"])
        json.dumps(
            {**{k: result[k] for k in ("decision", "rationale", "critical_failed",
                                       "critical_not_testable", "warnings", "not_testable")},
             "checks": result["checks"].to_dict("records")},
            allow_nan=False,
        )

    def test_inactive_positive_control_is_no_go(self):
        rows = [r if r[0] != "POS" else ("POS", "poscon", 10.0, 8, 0.0) for r in GOOD_SCREEN]
        result = dashboard(screen(rows))

        self.assertEqual(result["decision"], "NO-GO")
        self.assertEqual(result["critical_failed"], ["SC-22"])

    def test_low_percent_replicating_alone_is_not_no_go(self):
        # Thresholds nothing can reach, so both PR checks fail.
        result = dashboard(
            screen(GOOD_SCREEN), poscon_pr_threshold=1.01, pr_fraction_threshold=1.01,
        )

        self.assertEqual(result["decision"], "GO WITH CAUTION", result["rationale"])
        self.assertEqual(result["warnings"], ["SC-19", "PR-25%"])

    def test_no_positive_control_is_not_testable_and_not_go(self):
        result = dashboard(screen([r for r in GOOD_SCREEN if r[0] != "POS"]))

        self.assertEqual(status(result)["SC-22"], "NOT TESTABLE")
        self.assertEqual(status(result)["SC-19"], "NOT TESTABLE")
        self.assertEqual(result["decision"], "NO-GO")
        self.assertEqual(result["critical_not_testable"], ["SC-22"])
        self.assertEqual(result["critical_failed"], [])

    def test_single_well_positive_control_is_not_testable_not_failed(self):
        rows = [r if r[0] != "POS" else ("POS", "poscon", 10.0, 1, 6.0) for r in GOOD_SCREEN]

        self.assertEqual(status(dashboard(screen(rows)))["SC-22"], "NOT TESTABLE")

    def test_pseudo_treatment_that_cannot_be_built_is_not_testable(self):
        rows = [("DMSO", "negcon", np.nan, 2, 0.0), *GOOD_SCREEN[1:]]
        result = dashboard(screen(rows))

        self.assertEqual(status(result)["SC-22"], "NOT TESTABLE")
        self.assertEqual(result["decision"], "NO-GO")

    def test_one_plate_makes_the_cross_plate_check_not_testable(self):
        result = dashboard(screen(GOOD_SCREEN, n_plates=1))

        self.assertEqual(status(result)["SC-20"], "NOT TESTABLE")
        self.assertEqual(result["decision"], "GO", result["rationale"])
        self.assertIn("SC-20", result["not_testable"])
        self.assertIn("SC-20", result["rationale"])

    def test_no_dose_column_or_two_doses_makes_dose_trend_not_testable(self):
        two_doses = [r for r in GOOD_SCREEN if r[2] != 100.0]
        without_column = screen(GOOD_SCREEN[:2]).drop(columns="Metadata_Concentration")

        for result in (dashboard(screen(two_doses)), dashboard(without_column, dose_col=None)):
            self.assertEqual(status(result)["SC-21"], "NOT TESTABLE")
            self.assertFalse(result["checks"].set_index("check_id").loc["SC-21", "pass"])
            self.assertEqual(result["decision"], "GO", result["rationale"])

    def test_effect_that_falls_with_dose_is_a_warning(self):
        rows = [GOOD_SCREEN[0], GOOD_SCREEN[1],
                ("A", "trt", 1.0, 8, 10.0), ("A", "trt", 10.0, 8, 4.0), ("A", "trt", 100.0, 8, 0.0)]
        result = dashboard(screen(rows))

        self.assertEqual(status(result)["SC-21"], "WARN")
        self.assertEqual(result["decision"], "GO WITH CAUTION")

    def test_phenotype_that_differs_between_plates_is_a_warning(self):
        df = screen(GOOD_SCREEN[:2] + [("B", "trt", 10.0, 8, 0.0)])
        for plate, features in (("P1", FEATURES[10:20]), ("P2", FEATURES[20:30])):
            df.loc[(df["Metadata_Treatment"] == "B") & (df["Metadata_Plate"] == plate), features] += 6.0
        result = dashboard(df)

        self.assertEqual(status(result)["SC-20"], "WARN")
        self.assertIn("B | 10", result["checks"].set_index("check_id").loc["SC-20", "details"])
        self.assertEqual(result["decision"], "GO WITH CAUTION")


if __name__ == "__main__":
    unittest.main()
