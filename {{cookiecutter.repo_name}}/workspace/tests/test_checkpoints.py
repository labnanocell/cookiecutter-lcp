"""NB02 reuses a checkpoint only when its settings and inputs are unchanged (issue #6)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from hca_pipeline.checkpoints import (
    checkpoint_sidecar,
    checkpoint_stale_reason,
    nb02_checkpoint_settings,
    writing_checkpoint,
)
from hca_pipeline.config import ExperimentConfig
from hca_pipeline.io import write_parquet_protected
from hca_pipeline.metadata import parse_well_exclusions
from hca_pipeline.provenance import file_record

STAGES = ["annotated", "ready", "aggregated", "normalized", "feature_selected"]
LAYOUT = "plate_map_name,well_position,Treatment,Control_Type\nmap,B02,DMSO,negcon\n"


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.input = self.root / "single_cell_profiles_qc.parquet"
        self.input.write_bytes(b"cells v1")
        self.barcode = self.root / "barcode_platemap.csv"
        self.barcode.write_text("Assay_Plate_Barcode,Plate_Map_Name\nP1,map.csv\n", encoding="utf-8")
        (self.root / "map.csv").write_text(LAYOUT, encoding="utf-8")

    def settings(self, config=None, exclude="", **changes):
        arguments = {
            "input_sha256": file_record(self.input, role="input")["sha256"],
            "plates": ["P1"],
            "barcode_platemap_csv": self.barcode,
            "platemap_dir": self.root,
            "exclude_wells": parse_well_exclusions(exclude)[0],
            "norm_control": "negcon",
            "max_missing_fraction": 0.2,
            "mad_epsilon": 1e-3,
            "max_normalized_magnitude": 100.0,
            **changes,
        }
        return nb02_checkpoint_settings(config or ExperimentConfig(experiment_id="E"), **arguments)

    def save_all(self):
        """Write one checkpoint per stage with the current settings."""
        for stage, settings in self.settings().items():
            path = self.root / f"{stage}.parquet"
            with writing_checkpoint(path, settings):
                pd.DataFrame({"Metadata_Plate": ["P1"]}).to_parquet(path)

    def stale(self, settings):
        return [
            stage for stage in STAGES
            if checkpoint_stale_reason(self.root / f"{stage}.parquet", settings[stage])
        ]

    def test_identical_rerun_reuses_every_checkpoint(self):
        self.save_all()
        self.assertEqual(self.stale(self.settings()), [])

    def test_well_exclusion_invalidates_from_the_ready_step_on(self):
        self.save_all()
        changed = self.settings(exclude="P1:B2")
        self.assertEqual(self.stale(changed), STAGES[1:])
        reason = checkpoint_stale_reason(self.root / "ready.parquet", changed["ready"])
        self.assertIn("exclude_wells", reason)
        self.assertIn("P1:B02", reason)

    def test_same_wells_written_differently_are_the_same_setting(self):
        self.assertEqual(
            self.settings(exclude="P1:B2\nP1:c03"), self.settings(exclude=" P1 : C3\nP1:B02\nP1:B02")
        )

    def test_changed_input_with_the_same_size_invalidates_everything(self):
        self.save_all()
        self.input.write_bytes(b"cells v2")
        self.assertEqual(self.stale(self.settings()), STAGES)

    def test_edited_platemap_layout_invalidates_everything(self):
        self.save_all()
        (self.root / "map.csv").write_text(LAYOUT.replace("DMSO", "Torin"), encoding="utf-8")
        self.assertEqual(self.stale(self.settings()), STAGES)

    def test_each_setting_invalidates_its_step_and_all_later_steps(self):
        self.save_all()
        config = ExperimentConfig(experiment_id="E")
        cases = {
            "annotated": [{"plates": ["P1", "P2"]}],
            "aggregated": [
                {"config": ExperimentConfig(experiment_id="E", treatment_col="Metadata_Compound")},
                {"config": ExperimentConfig(experiment_id="E", time_col="Metadata_Time")},
            ],
            "normalized": [
                {"norm_control": "con"},
                {"config": ExperimentConfig(experiment_id="E", negcon_values=["negcon"])},
                {"max_missing_fraction": 0.5},
                {"mad_epsilon": 1e-2},
                {"max_normalized_magnitude": 50.0},
            ],
        }
        self.assertEqual(self.settings(config), self.settings())
        for first_stale, changes in cases.items():
            for change in changes:
                with self.subTest(change=change):
                    self.assertEqual(
                        self.stale(self.settings(**change)), STAGES[STAGES.index(first_stale):]
                    )

    def test_missing_unreadable_or_old_sidecar_means_recompute(self):
        self.save_all()
        settings = self.settings()["ready"]
        path = self.root / "ready.parquet"
        sidecar = checkpoint_sidecar(path)
        record = json.loads(sidecar.read_text(encoding="utf-8"))
        for text in ("", "{not json", "[1, 2]", "{}", json.dumps({**record, "version": 0})):
            with self.subTest(text=text):
                sidecar.write_text(text, encoding="utf-8")
                self.assertIsNotNone(checkpoint_stale_reason(path, settings))
        sidecar.unlink()
        self.assertIsNotNone(checkpoint_stale_reason(path, settings))

    def test_half_written_or_replaced_checkpoint_is_not_trusted(self):
        self.save_all()
        settings = self.settings()["ready"]
        path = self.root / "ready.parquet"
        with self.assertRaises(KeyboardInterrupt):
            with writing_checkpoint(path, settings):
                path.write_bytes(bytes(path.stat().st_size))  # same size, wrong content
                raise KeyboardInterrupt
        self.assertIsNotNone(checkpoint_stale_reason(path, settings))

        self.save_all()
        path.write_bytes(b"replaced by something else")
        self.assertIsNotNone(checkpoint_stale_reason(path, settings))
        path.unlink()
        self.assertIsNotNone(checkpoint_stale_reason(path, settings))

    def test_refused_overwrite_keeps_the_settings_of_the_old_file(self):
        self.save_all()
        path = self.root / "feature_selected.parquet"
        changed = self.settings(exclude="P1:B2")["feature_selected"]
        with self.assertRaises(FileExistsError):
            with writing_checkpoint(path, changed):
                write_parquet_protected(pd.DataFrame({"Metadata_Plate": []}), path, overwrite=False)
        self.assertIsNone(checkpoint_stale_reason(path, self.settings()["feature_selected"]))
        self.assertIn("exclude_wells", checkpoint_stale_reason(path, changed))

    def test_malformed_exclusion_lines_are_reported(self):
        self.assertEqual(
            parse_well_exclusions("P1:B2\n\nB03\n"), ({"P1": ["B02"]}, ["B03"])
        )


if __name__ == "__main__":
    unittest.main()
