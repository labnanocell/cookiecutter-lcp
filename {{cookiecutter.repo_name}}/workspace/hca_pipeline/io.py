"""Path resolution and protected file I/O for the LCP pipeline.

``find_repo_root`` lets every notebook work regardless of the current working
directory (VS Code / Jupyter / marimo all differ on this). The protected
write helpers share one rule: ``overwrite=True`` always writes;
``overwrite=False`` keeps a file with the same content. When the new content
differs, tables and models raise ``FileExistsError``; figures are written and
the old file is moved to a ``previous/`` folder next to it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Sequence

import filecmp
import sqlite3
import tempfile
from contextlib import closing
from datetime import datetime

import numpy as np
import pandas as pd


SQLITE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}
MERGED_PARQUET = "all_plates.parquet"  # NB00's optional merged table, next to the per-plate files


def converted_files(folder: Path) -> list[Path]:
    """Return the NB00 Parquet files to read: the merged table if NB00 made one, else one file per plate."""
    folder = Path(folder)
    merged = folder / MERGED_PARQUET
    return [merged] if merged.is_file() else sorted(folder.glob("*.parquet"))


def discover_single_cell_inputs(
    backend_dir: Path,
    *,
    previous_parquet: Path | None = None,
    converted_dir: Path | None = None,
) -> dict[str, list[Path]]:
    """Discover supported samples-retrieval inputs without treating absent outputs as errors.

    ``converted`` lists the Parquet files written by NB00 in ``converted_dir`` (see
    :func:`converted_files`). SQLite databases and CellProfiler CSV exports in ``backend_dir`` are
    raw inputs. A parquet produced by an earlier samples-retrieval run is an optional resume
    source; its absence is the normal state on a first run.
    """
    backend_dir = Path(backend_dir)
    files = sorted(p for p in backend_dir.iterdir() if p.is_file()) if backend_dir.is_dir() else []
    discovered = {
        "converted": converted_files(converted_dir) if converted_dir is not None else [],
        "sqlite": [p for p in files if p.suffix.lower() in SQLITE_SUFFIXES],
        "csv": [p for p in files if p.suffix.lower() == ".csv"],
        "parquet": [],
    }
    if previous_parquet is not None and Path(previous_parquet).is_file():
        discovered["parquet"] = [Path(previous_parquet)]
    return discovered


def select_single_cell_input(discovered: dict[str, list[Path]]) -> tuple[str | None, list[Path]]:
    """Pick one input kind from :func:`discover_single_cell_inputs`.

    NB00 Parquet comes first: it holds the same cells data QC labelled, so every QC label
    finds its cell. Raw SQLite and CSV follow for experiments without NB00 output; the
    earlier samples-retrieval parquet is the last resort. Returns ``(None, [])`` if nothing
    was found.
    """
    for kind in ("converted", "sqlite", "csv", "parquet"):
        if discovered.get(kind):
            return kind, discovered[kind]
    return None, []


def nucleus_link(cytoplasm_columns: Iterable[str], nuclei_columns: Iterable[str]) -> tuple[str, str]:
    """Return the columns that link each cytoplasm to its own nucleus, without the table name.

    Parameters
    ----------
    cytoplasm_columns, nuclei_columns : iterable of str
        Column names of the Cytoplasm and Nuclei tables, with the table name
        (``Cytoplasm_Parent_Nuclei``, ExportToDatabase) or without it (``Parent_Nuclei``, ExportToSpreadsheet).

    Returns
    -------
    tuple of str
        The cytoplasm column and the nuclei column that hold the same number for a cytoplasm and its nucleus:

        - ``("Parent_Nuclei", "Number_Object_Number")`` when the cytoplasm was made from the final nuclei;
        - ``("Parent_NucleiWithBorders", "Parent_NucleiWithBorders")`` when the pipeline filtered the
          nuclei (``NucleiWithBorders`` -> ``Nuclei``) and made the cytoplasm from the nuclei before the
          filter. The filter numbers the nuclei again, so only the number from before the filter matches
          (issue #22).

    Raises
    ------
    ValueError
        If neither pair is present. Matching the number from before the filter to the new nucleus
        number would give cells the nucleus of another cell.
    """
    cytoplasm = {c.removeprefix("Cytoplasm_") for c in cytoplasm_columns}
    nuclei = {c.removeprefix("Nuclei_") for c in nuclei_columns}
    if "Parent_Nuclei" in cytoplasm and "Number_Object_Number" in nuclei:
        return "Parent_Nuclei", "Number_Object_Number"
    if "Parent_NucleiWithBorders" in cytoplasm and "Parent_NucleiWithBorders" in nuclei:
        return "Parent_NucleiWithBorders", "Parent_NucleiWithBorders"
    raise ValueError(
        "Cannot find the nucleus of each cytoplasm. The Cytoplasm table needs Parent_Nuclei, or the Cytoplasm "
        "and Nuclei tables both need Parent_NucleiWithBorders. Parent columns found: "
        f"Cytoplasm {sorted(c for c in cytoplasm if c.startswith('Parent_'))}, "
        f"Nuclei {sorted(c for c in nuclei if c.startswith('Parent_'))}."
    )


def _read_cellprofiler_tables(
    tables: dict[str, pd.DataFrame],
    *,
    source_label: str,
) -> pd.DataFrame:
    """Merge CellProfiler Image/Cells/Cytoplasm/Nuclei tables by object IDs."""
    required = {"image", "cells", "cytoplasm", "nuclei"}
    missing = sorted(required - tables.keys())
    if missing:
        raise ValueError(f"{source_label}: missing CellProfiler tables: {missing}")

    image = tables["image"]
    cells = tables["cells"]
    cytoplasm = tables["cytoplasm"]
    nuclei = tables["nuclei"]
    for name, frame in tables.items():
        if frame.empty:
            raise ValueError(f"{source_label}: table {name!r} is empty")
        if "ImageNumber" not in frame.columns:
            raise ValueError(f"{source_label}: table {name!r} has no ImageNumber column")

    cell_object = "Cells_Number_Object_Number"
    cyto_cell = "Cytoplasm_Parent_Cells"
    cyto_nucleus, nucleus_key = nucleus_link(cytoplasm.columns, nuclei.columns)
    cyto_nucleus, nucleus_key = f"Cytoplasm_{cyto_nucleus}", f"Nuclei_{nucleus_key}"
    missing_links = [
        name
        for name, present in (
            (cell_object, cell_object in cells),
            (cyto_cell, cyto_cell in cytoplasm),
        )
        if not present
    ]
    if missing_links:
        raise ValueError(f"{source_label}: missing object-link columns: {missing_links}")

    merged = cytoplasm.merge(
        cells,
        left_on=["ImageNumber", cyto_cell],
        right_on=["ImageNumber", cell_object],
        how="inner",
        validate="one_to_one",
    )
    merged = merged.merge(
        nuclei,
        left_on=["ImageNumber", cyto_nucleus],
        right_on=["ImageNumber", nucleus_key],
        how="inner",
        validate="one_to_one",
    )
    merged = merged.merge(image, on="ImageNumber", how="left", validate="many_to_one")
    if merged.empty:
        raise ValueError(f"{source_label}: compartment merge produced zero cells")
    return merged


def read_cellprofiler_sqlite(
    path: Path,
    *,
    progress: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Read and merge a standard CellProfiler SQLite database."""
    path = Path(path)
    progress(f"Opening CellProfiler SQLite: {path.name}")
    with closing(sqlite3.connect(path)) as connection:  # closing(), so Windows can delete or replace the file later
        available = {
            row[0].lower(): row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        aliases = {
            "image": ("per_image", "image"),
            "cells": ("per_cells", "cells"),
            "cytoplasm": ("per_cytoplasm", "cytoplasm"),
            "nuclei": ("per_nuclei", "nuclei"),
        }
        tables = {}
        for logical_name, candidates in aliases.items():
            table_name = next((available[c] for c in candidates if c in available), None)
            if table_name is None:
                continue
            progress(f"  Reading {table_name} …")
            tables[logical_name] = pd.read_sql_query(f'SELECT * FROM "{table_name}"', connection)
    result = _read_cellprofiler_tables(tables, source_label=path.name)
    progress(f"  ✓ Merged {len(result):,} cells × {result.shape[1]:,} columns")
    return result


def read_cellprofiler_csvs(
    paths: Sequence[Path],
    *,
    progress: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Read either one merged profile CSV or four CellProfiler table CSVs."""
    paths = [Path(path) for path in paths]
    if len(paths) == 1:
        progress(f"Reading merged single-cell CSV: {paths[0].name}")
        return pd.read_csv(paths[0], low_memory=False)

    aliases = {
        "image": ("per_image", "image"),
        "cells": ("per_cells", "cells"),
        "cytoplasm": ("per_cytoplasm", "cytoplasm"),
        "nuclei": ("per_nuclei", "nuclei"),
    }
    tables = {}
    for path in paths:
        normalized_stem = path.stem.lower()
        logical_name = next(
            (name for name, candidates in aliases.items() if normalized_stem in candidates),
            None,
        )
        if logical_name is not None:
            progress(f"  Reading {path.name} …")
            tables[logical_name] = pd.read_csv(path, low_memory=False)
    return _read_cellprofiler_tables(tables, source_label="CellProfiler CSV folder")


def find_repo_root(
    start: Path,
    markers: Sequence[str] = (".git", "pyproject.toml", "pixi.toml"),
) -> Path:
    """Walk up from *start* to find the repo root.

    Returns the first parent directory containing any of the marker files.
    Falls back to a best-guess ancestor if no marker is found.
    """
    start = start.resolve()
    for p in (start, *start.parents):
        if any((p / m).exists() for m in markers):
            return p
    return start.parents[5] if len(start.parents) > 5 else start


def checkpoint_matches_plate_scope(
    path: Path,
    included_plates,
    *,
    plate_col: str = "Metadata_Plate",
) -> bool:
    """Return whether a Parquet checkpoint contains exactly the requested plates."""
    path = Path(path)
    if not path.exists():
        return False
    try:
        observed = set(pd.read_parquet(path, columns=[plate_col])[plate_col].dropna().astype(str))
    except (KeyError, ValueError):
        return False
    return observed == {str(plate) for plate in included_plates}


def _write_protected(
    path: Path,
    write: Callable[[Path], None],
    same: Callable[[Path, Path], bool],
    *,
    overwrite: bool,
    keep_previous: bool = False,
) -> str:
    """Apply the overwrite rule of the module docstring to one file.

    With ``overwrite=False`` the new file is written to a temporary folder next to
    ``path`` and compared with the existing file by ``same(existing, new)``.
    ``keep_previous`` replaces a different file after moving it to ``previous/``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists():
        write(path)
        return "created"
    if overwrite:
        write(path)
        return "replaced"

    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        new = Path(folder) / path.name
        write(new)
        if same(path, new):
            return "unchanged"
        if keep_previous:
            old = path.parent / "previous" / f"{path.stem}_{datetime.now():%Y%m%d-%H%M%S-%f}{path.suffix}"
            old.parent.mkdir(exist_ok=True)
            path.replace(old)
            new.replace(path)
            print(f"WARNING: {path.name} changed. The earlier file is now {old}")
            return "replaced"
    raise FileExistsError(
        f"Not replaced, because the new result differs from the existing file: {path}. "
        "To replace it, turn on 'Overwrite existing outputs' and run again. "
        "To keep it, move or rename it first."
    )


def _same_parquet(old: Path, new: Path) -> bool:
    """Compare column names, types and values, one column at a time to save memory."""
    import pyarrow.parquet as pq

    with pq.ParquetFile(old) as a, pq.ParquetFile(new) as b:
        return (
            a.schema_arrow.equals(b.schema_arrow)
            and a.metadata.num_rows == b.metadata.num_rows
            and all(a.read([c]).equals(b.read([c])) for c in a.schema_arrow.names)
        )


def _same_csv(old: Path, new: Path) -> bool:
    """Compare the two CSV files byte by byte."""
    return filecmp.cmp(old, new, shallow=False)


def write_parquet_protected(df: pd.DataFrame, path: Path, *, overwrite: bool) -> str:
    """Write *df* to *path* as Parquet, without the index.

    Parameters
    ----------
    df : pd.DataFrame
        Table to write.
    path : Path
        Output file. Missing parent folders are created.
    overwrite : bool
        True always writes. False never replaces an existing file.

    Returns
    -------
    str
        ``"created"``, ``"replaced"``, or ``"unchanged"`` (``overwrite=False`` and the file
        already holds the same column names, column order, types and values, in the same row order).

    Raises
    ------
    FileExistsError
        The existing file differs and ``overwrite=False``.
    """
    return _write_protected(
        path, lambda p: df.to_parquet(p, index=False), _same_parquet, overwrite=overwrite
    )


def write_csv_protected(df: pd.DataFrame, path: Path, *, overwrite: bool) -> str:
    """Write *df* to *path* as CSV, without the index.

    Parameters
    ----------
    df : pd.DataFrame
        Table to write.
    path : Path
        Output file. Missing parent folders are created.
    overwrite : bool
        True always writes. False never replaces an existing file.

    Returns
    -------
    str
        ``"created"``, ``"replaced"``, or ``"unchanged"`` (``overwrite=False`` and the file
        is byte for byte what *df* would write).

    Raises
    ------
    FileExistsError
        The existing file differs and ``overwrite=False``.
    """
    return _write_protected(
        path, lambda p: df.to_csv(p, index=False), _same_csv, overwrite=overwrite
    )


def _tables_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Full-content comparison for small summary tables.

    Float columns are compared with a numeric tolerance (``np.allclose``,
    NaN-aware); everything else is compared as exact strings. This is what
    the original notebooks did ad hoc for cell-count and feature-integrity
    tables -- generalized here into one reusable check.
    """
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return False
    for col in a.columns:
        if pd.api.types.is_float_dtype(a[col]) and pd.api.types.is_float_dtype(b[col]):
            if not np.allclose(
                a[col].to_numpy(dtype=float),
                b[col].to_numpy(dtype=float),
                equal_nan=True,
            ):
                return False
        elif not a[col].astype(str).equals(b[col].astype(str)):
            return False
    return True


def _same_figure(old: Path, new: Path) -> bool:
    """PNG: same pixels, so a new library version in the metadata does not count. Else: same bytes."""
    if new.suffix.lower() == ".png":
        from matplotlib.image import imread

        try:
            a = imread(old)
        except (OSError, SyntaxError, ValueError):  # a damaged old file is not the same figure
            return False
        b = imread(new)
        return a.shape == b.shape and np.array_equal(a, b)
    return _same_csv(old, new)


def save_figure_protected(figure, path: Path, *, overwrite: bool, **savefig_kwargs) -> str:
    """Save a Matplotlib figure and never lose the earlier one.

    Returns ``"created"``, ``"replaced"`` or ``"unchanged"``. With ``overwrite=False``
    a figure that differs is saved, and the earlier file is moved to ``previous/``.
    Other keywords go to ``savefig``.
    """
    import matplotlib

    path = Path(path)
    dates = {".pdf": "CreationDate", ".svg": "Date"}  # a time stamp would always differ
    if path.suffix.lower() in dates:
        savefig_kwargs.setdefault("metadata", {dates[path.suffix.lower()]: None})

    def write(target: Path) -> None:
        with matplotlib.rc_context({"svg.hashsalt": "hca_pipeline"}):
            figure.savefig(target, **savefig_kwargs)

    return _write_protected(path, write, _same_figure, overwrite=overwrite, keep_previous=True)


def write_model_protected(model, path: Path, *, overwrite: bool) -> str:
    """Save a fitted model with joblib, with the rule of :func:`write_parquet_protected`."""
    import joblib

    return _write_protected(
        path, lambda p: joblib.dump(model, p), _same_csv, overwrite=overwrite
    )


def resolve_resume_stage(
    stage_paths: Sequence[tuple[str, Path]],
) -> tuple[str | None, Path | None]:
    """Given ``(stage_name, path)`` pairs ordered from most- to least-advanced,
    return the first stage whose checkpoint file exists on disk, or
    ``(None, None)`` if none do.

    Generalizes the resume ladder used by NB02 (six hardcoded ``elif``
    branches checking each checkpoint parquet in turn) into a single
    reusable, order-driven lookup.
    """
    for stage_name, path in stage_paths:
        if Path(path).exists():
            return stage_name, Path(path)
    return None, None


def validate_checkpoint_df(
    df: pd.DataFrame,
    label: str,
    feature_cols: Sequence[str],
    *,
    strict: bool = False,
) -> None:
    """Validate a resumed checkpoint DataFrame before reuse.

    ``strict=True`` raises if any feature value is missing/infinite (for
    stages -- e.g. "normalized", "feature_selected" -- where that should
    already have been resolved); ``strict=False`` allows it silently, since
    downstream cleaning steps haven't run yet.
    """
    if df.empty:
        raise ValueError(f"Checkpoint '{label}' loaded an empty DataFrame.")
    if not feature_cols:
        raise ValueError(f"Checkpoint '{label}' has no feature columns.")

    feature_values = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    n_invalid = int(feature_values.isna().sum().sum())
    if n_invalid > 0 and strict:
        raise ValueError(
            f"Checkpoint '{label}' contains {n_invalid} missing or infinite "
            "feature values. Delete or regenerate this checkpoint."
        )

    unnamed_columns = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed_columns:
        raise ValueError(f"Checkpoint '{label}' contains exported index columns: {unnamed_columns}")


def _same_summary(old: Path, new: Path) -> bool:
    """Same bytes, or same values within the float tolerance of :func:`_tables_equal`."""
    return _same_csv(old, new) or _tables_equal(pd.read_csv(old), pd.read_csv(new))


def write_summary_table_protected(df: pd.DataFrame, path: Path, *, overwrite: bool) -> str:
    """Write a small summary table (cell counts, feature-integrity report, ...) as CSV.

    Same rule and return values as :func:`write_csv_protected`, except that
    ``overwrite=False`` also reports ``"unchanged"`` when the numbers differ only within
    the ``np.allclose`` default tolerance (relative 1e-5, absolute 1e-8).
    """
    return _write_protected(
        path, lambda p: df.to_csv(p, index=False), _same_summary, overwrite=overwrite
    )


def write_text_protected(text: str, path: Path, *, overwrite: bool) -> str:
    """Write a small text file (UTF-8). Same rule and return values as :func:`write_csv_protected`."""
    return _write_protected(
        path, lambda p: p.write_text(text, encoding="utf-8"), _same_csv, overwrite=overwrite
    )
