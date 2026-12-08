"""Tests for the activity gate between NB03 and NB05-NB07 (hca_pipeline.activity)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hca_pipeline.activity import load_activity_gate, write_activity_outputs
from hca_pipeline.metrics_qc import run_treatment_vs_control

COLUMNS = ["condition", "treatment", "dose", "n_wells", "n_plates", "mAP", "q_value", "active"]
DASHBOARD = {
    "decision": "GO", "reported_decision": "GO", "rationale": "All critical checks pass",
    "analysis_mode": "final", "critical_failed": [], "critical_not_testable": [],
    "warnings": [], "not_testable": [],
}


def nb03_results(rows):
    """The columns of ``run_treatment_vs_control()["results"]`` that the gate uses."""
    return pd.DataFrame(
        rows, columns=["condition", "treatment", "dose", "n_wells", "n_plates",
                       "mAP_vs_negcon", "fdr_p_value", "fdr_significant"],
    )


RESULTS = nb03_results([
    ("A | 1", "A", 1.0, 4, 2, 0.30, 0.40, False),
    ("A | 10", "A", 10.0, 4, 2, 1.00, 0.001, True),
    ("B | 1", "B", 1.0, 1, 1, np.nan, np.nan, False),
])
# C | 1 is in the profile but not in the NB03 results.
WELLS = pd.DataFrame({
    "Metadata_Treatment": ["DMSO", "DMSO", "A", "A", "A", "B", "C"],
    "Metadata_Concentration": [0, 0, 1, 10, 10, 1, 1],
})
NEGCON = WELLS["Metadata_Treatment"].eq("DMSO")


class ActivityGateTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.qc_dir = Path(folder.name) / "quality_metrics"
        self.profile = Path(folder.name) / "per_well_features_selected.parquet"
        self.profile.write_bytes(b"profile of the first NB02 run")

    def write(self, results=RESULTS, dashboard=DASHBOARD, overwrite=False, dose_col="Metadata_Concentration"):
        return write_activity_outputs(
            results, dashboard, qc_dir=self.qc_dir, profile_path=self.profile,
            treatment_col="Metadata_Treatment", dose_col=dose_col, overwrite=overwrite,
        )

    def gate(self, wells=WELLS, negcon=NEGCON, **kwargs):
        return load_activity_gate(
            self.qc_dir, self.profile, wells, negcon,
            treatment_col="Metadata_Treatment", dose_col="Metadata_Concentration", **kwargs,
        )

    def statuses(self, gate):
        return dict(zip(gate.conditions["condition"], gate.conditions["status"]))

    def test_files_hold_the_documented_columns_and_the_decision(self):
        self.write()
        table = pd.read_parquet(self.qc_dir / "activity.parquet")
        self.assertEqual(list(table.columns), COLUMNS)
        self.assertEqual(table["active"].tolist(), [False, True, False])
        record = json.loads((self.qc_dir / "go_nogo.json").read_text(encoding="utf-8"))
        self.assertEqual(record["decision"], "GO")

    def test_only_active_conditions_and_negative_controls_are_kept(self):
        self.write()
        gate = self.gate()
        self.assertEqual(gate.keep.tolist(), [True, True, False, True, True, False, False])
        self.assertEqual(self.statuses(gate), {
            "A | 1": "inactive", "A | 10": "active",
            "B | 1": "not testable", "C | 1": "not in NB03 results",
        })
        self.assertEqual((gate.n_included, gate.n_left_out), (1, 3))
        self.assertEqual(gate.not_active["condition"].tolist(), ["A | 1", "B | 1", "C | 1"])
        self.assertEqual(gate.decision, "GO")
        self.assertIn("1 included, 3 left out", gate.message)

    def test_include_all_keeps_everything_and_still_labels_it(self):
        self.write()
        gate = self.gate(include_all=True)
        self.assertTrue(gate.keep.all())
        self.assertEqual((gate.n_included, gate.n_left_out), (4, 0))
        self.assertEqual(self.statuses(gate)["A | 1"], "inactive")
        self.assertEqual(len(gate.not_active), 3)

    def test_missing_outputs_analyse_all_and_say_so(self):
        gate = self.gate()
        self.assertTrue(gate.keep.all())
        self.assertFalse(gate.applied)
        self.assertIn("Run NB03", gate.message)
        self.assertTrue(gate.decision.startswith("unknown"))
        self.assertEqual(gate.kind, "danger")

    def test_a_new_nb02_profile_makes_the_outputs_stale(self):
        self.write()
        self.profile.write_bytes(b"profile of a second NB02 run")
        gate = self.gate()
        self.assertTrue(gate.keep.all())
        self.assertFalse(gate.applied)
        self.assertIn("older", gate.message)
        self.assertTrue(gate.decision.startswith("unknown"))

    def test_an_activity_table_from_another_run_is_not_used(self):
        self.write()
        pd.DataFrame(columns=COLUMNS).to_parquet(self.qc_dir / "activity.parquet")
        self.assertFalse(self.gate().applied)

    def test_unreadable_decision_file_is_not_used(self):
        self.write()
        (self.qc_dir / "go_nogo.json").write_text("{", encoding="utf-8")
        self.assertFalse(self.gate().applied)

    def test_no_active_condition_keeps_the_controls_only(self):
        self.write(RESULTS.assign(fdr_significant=False))
        gate = self.gate()
        self.assertEqual(gate.keep.tolist(), NEGCON.tolist())
        self.assertEqual(gate.n_included, 0)
        self.assertIn("No active condition", gate.message)

    def test_experiment_without_a_dose_column(self):
        self.write(nb03_results([("A", "A", np.nan, 4, 2, 1.0, 0.001, True),
                                 ("B", "B", np.nan, 4, 2, 0.2, 0.8, False)]), dose_col=None)
        wells = WELLS.drop(columns="Metadata_Concentration")
        gate = self.gate(wells)
        self.assertEqual(gate.keep.tolist(), [True, True, True, True, True, False, False])

    def test_doses_that_mix_numbers_and_text(self):
        results = nb03_results([("A | 10", "A", 10, 4, 2, 1.0, 0.001, True),
                                ("B | 5 ug/mL", "B", "5 ug/mL", 4, 2, 1.0, 0.001, True)])
        self.write(results)
        wells = pd.DataFrame({"Metadata_Treatment": ["A", "B"], "Metadata_Concentration": [10, "5 ug/mL"]})
        self.assertEqual(self.gate(wells, [False, False]).keep.tolist(), [True, True])

    def test_identical_rerun_is_quiet_and_a_new_decision_is_protected(self):
        self.write()
        self.assertEqual(set(self.write().values()), {"unchanged"})
        with self.assertRaises(FileExistsError):
            self.write(dashboard={**DASHBOARD, "decision": "NO-GO"})
        self.write(dashboard={**DASHBOARD, "reported_decision": "NO-GO"}, overwrite=True)
        self.assertEqual(self.gate().decision, "NO-GO")


class ActivityGateFromProfilesTest(unittest.TestCase):
    """Known answer: only the treatment with a real phenotype passes the gate."""

    def test_shifted_treatment_is_included_and_null_treatment_is_left_out(self):
        rng = np.random.default_rng(0)
        features = [f"Cells_Intensity_F{i}_AOGFP" for i in range(20)]
        shift = np.r_[np.full(10, 8.0), np.zeros(10)]
        rows = []
        for plate in ("P1", "P2"):
            for treatment, control, n in (("DMSO", "negcon", 12), ("hit", "trt", 4), ("null", "trt", 4)):
                for _ in range(n):
                    values = rng.normal(size=20) + (shift if treatment == "hit" else 0)
                    rows.append({"Metadata_Plate": plate, "Metadata_Treatment": treatment,
                                 "Metadata_Control_Type": control, **dict(zip(features, values))})
        wells = pd.DataFrame(rows)
        results = run_treatment_vs_control(
            wells, features, "Metadata_Treatment", "Metadata_Control_Type", "negcon",
            plate_col="Metadata_Plate", null_size_copairs=1000,
        )["results"]
        negcon = wells["Metadata_Control_Type"].eq("negcon")
        with tempfile.TemporaryDirectory() as folder:
            profile = Path(folder) / "profile.parquet"
            wells.to_parquet(profile)
            write_activity_outputs(
                results, DASHBOARD, qc_dir=Path(folder), profile_path=profile,
                treatment_col="Metadata_Treatment", dose_col=None, overwrite=False,
            )
            gate = load_activity_gate(Path(folder), profile, wells, negcon, treatment_col="Metadata_Treatment")
        self.assertEqual(sorted(wells.loc[gate.keep, "Metadata_Treatment"].unique()), ["DMSO", "hit"])


if __name__ == "__main__":
    unittest.main()
