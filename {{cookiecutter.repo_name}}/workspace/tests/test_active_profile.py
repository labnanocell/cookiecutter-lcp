"""The cell-count corrected copy is used only while it matches the NB02 files it came from."""

import tempfile
import unittest
from pathlib import Path

from hca_pipeline.checkpoints import active_profile_path, set_active_profile

NAMES = ("per_well_features_selected.parquet", "single_cell_ready.parquet")


class ActiveProfileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.profile_dir = Path(folder.name) / "profiles" / "E"
        self.nb02 = {name: self.profile_dir / "outputs" / name for name in NAMES}
        self.copies = {name: self.profile_dir / "cell_count_qc" / "run1" / name for name in NAMES}
        for files, content in ((self.nb02, b"nb02"), (self.copies, b"corrected")):
            for path in files.values():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)

    def test_without_activation_the_nb02_files_are_used(self):
        for path in self.nb02.values():
            self.assertEqual(active_profile_path(path), path)

    def test_activation_switches_both_files_and_keep_switches_back(self):
        set_active_profile(self.profile_dir, self.copies, "exclude")
        for name, path in self.nb02.items():
            self.assertEqual(active_profile_path(path), self.copies[name])
        set_active_profile(self.profile_dir, None, "keep")
        for path in self.nb02.values():
            self.assertEqual(active_profile_path(path), path)

    def test_a_copy_made_from_older_nb02_files_is_refused(self):
        set_active_profile(self.profile_dir, self.copies, "exclude")
        self.nb02[NAMES[0]].write_bytes(b"NB02 ran again")
        with self.assertRaisesRegex(ValueError, "NB02 ran again.*cell_count_confounder_qc"):
            active_profile_path(self.nb02[NAMES[0]])

    def test_a_missing_or_edited_copy_is_refused(self):
        set_active_profile(self.profile_dir, self.copies, "regress")
        self.copies[NAMES[1]].write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "missing or was changed"):
            active_profile_path(self.nb02[NAMES[1]])
        self.copies[NAMES[0]].unlink()
        with self.assertRaisesRegex(ValueError, "missing or was changed"):
            active_profile_path(self.nb02[NAMES[0]])


if __name__ == "__main__":
    unittest.main()
