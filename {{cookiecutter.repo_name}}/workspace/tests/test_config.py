"""NB02 choices must survive a new session, or excluded wells come back."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from hca_pipeline.config import ExperimentConfig


class NB02SettingsTests(unittest.TestCase):
    def test_settings_survive_save_load_and_a_later_notebook(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            replace(
                ExperimentConfig(experiment_id="E"), exclude_wells=["P1:C02"],
                norm_control="con", mad_epsilon=0.0, max_normalized_magnitude=500.0,
            ).save(root)
            # a later notebook loads the file, changes its own setting and saves
            replace(ExperimentConfig.load(root, "E"), min_cells_per_well=5).save(root)
            config = ExperimentConfig.load(root, "E")
        self.assertEqual(config.exclude_wells, ["P1:C02"])
        self.assertEqual(config.norm_control, "con")
        self.assertEqual((config.mad_epsilon, config.max_normalized_magnitude), (0.0, 500.0))


if __name__ == "__main__":
    unittest.main()
