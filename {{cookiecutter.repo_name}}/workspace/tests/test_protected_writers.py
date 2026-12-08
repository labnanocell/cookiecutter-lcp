"""The protected table writers must never keep stale values without saying so (issue #5).

``overwrite=True`` always writes. ``overwrite=False`` keeps a file with the same content and
raises when the content differs.
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from hca_pipeline.io import (
    save_figure_protected,
    write_csv_protected,
    write_model_protected,
    write_parquet_protected,
    write_summary_table_protected,
)

FEATURE = "Nuclei_Intensity_MeanIntensity_AOGFP"
WRITERS = [
    (write_parquet_protected, pd.read_parquet, "profiles.parquet"),
    (write_csv_protected, pd.read_csv, "profiles.csv"),
    (write_summary_table_protected, pd.read_csv, "summary.csv"),
]


def profiles() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Metadata_Plate": ["P1", "P1", "P1"],
            "Metadata_Well": ["A01", "A02", "A03"],
            "Metadata_image_qc_reason": ["", "blurred (AOGFP)", ""],
            "Metadata_Cell_Count": [100, 120, 90],
            FEATURE: [0.5, np.nan, -1.25],
        }
    )


def changed(column: str, row: int, value) -> pd.DataFrame:
    df = profiles()
    df.loc[row, column] = value
    return df


# Same row count and column names as profiles(): the case the old shape check missed.
CHANGES = {
    "one number": changed(FEATURE, 0, 0.75),
    "number to NaN": changed(FEATURE, 0, np.nan),
    "NaN to number": changed(FEATURE, 1, 0.0),
    "one text value": changed("Metadata_Well", 2, "B03"),
    "dtype": profiles().astype({"Metadata_Cell_Count": float}),
    "column name": profiles().rename(columns={FEATURE: "Cells_AreaShape_Area"}),
    "column order": profiles().iloc[:, ::-1],
    "row order": profiles().iloc[::-1],
}


class ProtectedWriterTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def each_writer(self):
        for write, read, name in WRITERS:
            path = self.folder / write.__name__ / name
            with self.subTest(writer=write.__name__):
                yield write, read, path

    def test_new_file_is_created(self):
        for write, _, path in self.each_writer():
            self.assertEqual(write(profiles(), path, overwrite=False), "created")

    def test_identical_rerun_is_unchanged_and_leaves_the_file_alone(self):
        for write, _, path in self.each_writer():
            write(profiles(), path, overwrite=False)
            before = path.read_bytes()
            self.assertEqual(write(profiles(), path, overwrite=False), "unchanged")
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(path.parent.iterdir()), [path])  # no temporary files left

    def test_overwrite_true_writes_the_new_values(self):
        for write, read, path in self.each_writer():
            for change, new in CHANGES.items():
                with self.subTest(change=change):
                    write(profiles(), path, overwrite=True)
                    self.assertEqual(write(new, path, overwrite=True), "replaced")
                    stored = read(path)
                    self.assertEqual(list(stored.columns), list(new.columns))
                    # CSV stores "" as an empty field, which is read back as missing
                    pd.testing.assert_frame_equal(
                        stored.replace("", np.nan).fillna(np.nan),
                        new.reset_index(drop=True).replace("", np.nan).fillna(np.nan),
                        check_exact=True,
                    )

    def test_overwrite_false_refuses_to_replace_different_content(self):
        for write, _, path in self.each_writer():
            for change, new in CHANGES.items():
                with self.subTest(change=change):
                    write(profiles(), path, overwrite=True)
                    before = path.read_bytes()
                    with self.assertRaises(FileExistsError) as caught:
                        write(new, path, overwrite=False)
                    self.assertIn(str(path), str(caught.exception))
                    self.assertIn("Overwrite existing outputs", str(caught.exception))
                    self.assertEqual(path.read_bytes(), before)
                    self.assertEqual(list(path.parent.iterdir()), [path])

    def test_parquet_layout_does_not_count_as_a_change(self):
        # another pyarrow version may split the same table into other row groups
        path = self.folder / "profiles.parquet"
        profiles().to_parquet(path, index=False, row_group_size=1)
        self.assertEqual(write_parquet_protected(profiles(), path, overwrite=False), "unchanged")

    def test_summary_overwrite_true_writes_a_change_below_the_float_tolerance(self):
        path = self.folder / "p_values.csv"
        write_summary_table_protected(pd.DataFrame({"p_value": [1e-9]}), path, overwrite=True)
        write_summary_table_protected(pd.DataFrame({"p_value": [5e-9]}), path, overwrite=True)
        self.assertEqual(pd.read_csv(path)["p_value"].iloc[0], 5e-9)

    def test_summary_empty_text_column_that_gains_text_raises_a_clear_error(self):
        # NB01 site_qc.csv: every site passed before, one fails after a threshold change
        path = self.folder / "site_qc.csv"
        passed = pd.DataFrame({"Metadata_image_qc_reason": ["", ""]})
        failed = pd.DataFrame({"Metadata_image_qc_reason": ["", "saturated (AOPI)"]})
        write_summary_table_protected(passed, path, overwrite=False)
        self.assertEqual(write_summary_table_protected(passed, path, overwrite=False), "unchanged")
        with self.assertRaises(FileExistsError):
            write_summary_table_protected(failed, path, overwrite=False)


class FigureAndModelTests(unittest.TestCase):
    """Models follow the rule of tables; a changed figure is saved and the old file is kept."""

    def test_changed_figure_is_saved_and_the_old_one_is_kept(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figures = []
        for values in ([1, 2, 3], [1, 2, 4]):
            figure, axis = plt.subplots(figsize=(2, 2))
            axis.plot(values)
            figures.append(figure)
        self.addCleanup(plt.close, "all")
        first, changed = figures
        for name in ("plot.png", "plot.pdf", "plot.svg"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / name
                previous = Path(folder) / "previous"
                self.assertEqual(save_figure_protected(first, path, overwrite=False), "created")
                original = path.read_bytes()
                self.assertEqual(save_figure_protected(first, path, overwrite=False), "unchanged")
                self.assertFalse(previous.exists())
                self.assertEqual(save_figure_protected(changed, path, overwrite=False), "replaced")
                self.assertNotEqual(path.read_bytes(), original)
                (kept,) = previous.iterdir()
                self.assertEqual(kept.read_bytes(), original)
                self.assertEqual(kept.suffix, path.suffix)

    def check(self, save, first, changed, name):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / name
            self.assertEqual(save(first, path, overwrite=False), "created")
            original = path.read_bytes()
            self.assertEqual(save(first, path, overwrite=False), "unchanged")
            with self.assertRaisesRegex(FileExistsError, name):
                save(changed, path, overwrite=False)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(save(changed, path, overwrite=True), "replaced")
            self.assertNotEqual(path.read_bytes(), original)

    def test_models(self):
        self.check(write_model_protected, {"weights": np.arange(3.0)}, {"weights": np.arange(1, 4.0)}, "model.pkl")


if __name__ == "__main__":
    unittest.main()
