import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    def print(*values, sep=" ", end="\n"):
        """Display console-style progress in both notebook and App mode."""
        message = sep.join(str(value) for value in values) + end
        mo.output.append(mo.plain_text(message))

    return mo, print


@app.cell
def _(mo):
    mo.md(r"""
    # 00 — Convert CellProfiler output to Parquet (CytoTable)

    **Pipeline step:** 0 (first step)
    **Position in pipeline:** CellProfiler output → **NB00 (convert to Parquet)** → NB01 (data quality control)
    **Purpose:** turn the raw CellProfiler output into Parquet files with one row per cell, using
    [CytoTable](https://github.com/cytomining/CytoTable). NB01 reads these files.

    > This notebook **converts only**. It does no quality control (QC) and no normalisation,
    > and it does not change the raw files.

    **Input:** raw CellProfiler output in `workspace/backend/<EXPERIMENT_ID>/`. The notebook also
    searches subfolders, so each plate can have its own folder.

    | CellProfiler module | Files | CytoTable preset | Output |
    |---|---|---|---|
    | ExportToDatabase | `<name>.db` or `<name>.sqlite` (tables `Per_Image`, `Per_Cells`, `Per_Cytoplasm`, `Per_Nuclei`) | `cellprofiler_sqlite` | `<name>.parquet` |
    | ExportToSpreadsheet | a folder with `Image.csv`, `Cells.csv`, `Cytoplasm.csv`, `Nuclei.csv` | `cellprofiler_csv` | `<folder>.parquet` |

    Each SQLite file or CSV folder is one CellProfiler *run* (usually one plate) and becomes one
    Parquet file. If the folder holds both SQLite and CSV files, only the SQLite files are converted.
    The plate column of each file holds the run's name (`250123_142801_Plate_1.sqlite` gives plate
    `250123_142801_Plate_1`), not CellProfiler's own plate value, which is often the same
    (`Plate_1`) in every run.

    **Output:** `analysis/<EXPERIMENT_ID>/outputs/parquet/<name>.parquet`; optionally all plates merged
    into one table, `all_plates.parquet` (only the features every plate has).

    ## Execution logic

    1. Choose the experiment.
    2. Convert with one call to `convert_to_parquet` (CytoTable).
    3. Write provenance.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 0 — Imports and shared utilities
    """)
    return


@app.cell
def _():
    from datetime import datetime, timezone
    from pathlib import Path
    import platform

    import pandas as pd
    import pyarrow.parquet as pq

    return Path, datetime, pd, platform, pq, timezone


@app.cell
def _(Path, mo):
    # Find the repo root from this file (not the working directory), then make hca_pipeline importable.
    import sys

    _notebook_path = Path(__file__).resolve()
    REPO_ROOT = next(
        (p for p in _notebook_path.parents if (p / "pixi.toml").exists() or (p / ".git").exists()), None
    )
    if REPO_ROOT is None:
        raise FileNotFoundError(f"Could not find the repo root (pixi.toml or .git) above {_notebook_path}.")
    sys.path.insert(0, str(REPO_ROOT / "workspace"))

    from hca_pipeline.config import ExperimentConfig
    from hca_pipeline.cytotable_convert import convert_to_parquet, merge_parquet, parquet_dir
    from hca_pipeline.io import MERGED_PARQUET, SQLITE_SUFFIXES

    mo.callout(mo.md(f"✅ Loaded `hca_pipeline` from `{REPO_ROOT / 'workspace'}`."), kind="success")
    return (
        ExperimentConfig,
        MERGED_PARQUET,
        REPO_ROOT,
        SQLITE_SUFFIXES,
        convert_to_parquet,
        merge_parquet,
        parquet_dir,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 1 — Experiment configuration

    Pick the experiment folder under `workspace/backend/`. An existing Parquet file is kept
    unless **Overwrite existing outputs** is on. Turn it on after you replace the raw files.
    """)
    return


@app.cell
def _(REPO_ROOT, mo):
    _backend_dir = REPO_ROOT / "workspace" / "backend"
    _ids = sorted(p.name for p in _backend_dir.iterdir() if p.is_dir()) if _backend_dir.is_dir() else []
    experiment_id_input = mo.ui.dropdown(
        options=_ids or ["SET_EXPERIMENT_ID_HERE"],
        value=_ids[0] if _ids else "SET_EXPERIMENT_ID_HERE",
        label="Experiment ID",
    )
    experiment_id_input
    return (experiment_id_input,)


@app.cell
def _(ExperimentConfig, REPO_ROOT, experiment_id_input, mo):
    _config = ExperimentConfig.load(REPO_ROOT, experiment_id_input.value)
    overwrite_input = mo.ui.checkbox(value=_config.overwrite_existing_outputs, label="Overwrite existing outputs")
    overwrite_input
    return (overwrite_input,)


@app.cell
def _(REPO_ROOT, experiment_id_input, mo, overwrite_input, parquet_dir):
    EXPERIMENT_ID = experiment_id_input.value
    OVERWRITE = bool(overwrite_input.value)
    DB_ROOT = REPO_ROOT / "workspace" / "backend" / EXPERIMENT_ID
    ANALYSIS_DIR = REPO_ROOT / "workspace" / "analysis" / EXPERIMENT_ID
    PARQUET_DIR = parquet_dir(ANALYSIS_DIR)  # read by NB01 and NB04
    RESULTS_DIR = ANALYSIS_DIR / "results" / "parquet_conversion"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    mo.callout(
        mo.md(
            f"""
            | Setting | Value |
            |---|---|
            | Raw CellProfiler input | `{DB_ROOT}` |
            | Parquet output (read by NB01 and NB04) | `{PARQUET_DIR}` |
            | Overwrite existing outputs | {OVERWRITE} |
            """
        ),
        kind="info",
    )
    return DB_ROOT, EXPERIMENT_ID, OVERWRITE, PARQUET_DIR, RESULTS_DIR


@app.cell
def _(MERGED_PARQUET, PARQUET_DIR, mo):
    # starts ticked if an earlier run merged, so reopening the notebook keeps the merged table
    merge_input = mo.ui.checkbox(
        value=(PARQUET_DIR / MERGED_PARQUET).exists(), label="Merge all plates into one table"
    )
    mo.vstack(
        [
            merge_input,
            mo.callout(
                mo.md(
                    f"""
                    Each plate is converted to its own file, and its plate column holds the raw file's name.
                    Ticked, the plates are also stacked into one table, `{MERGED_PARQUET}`, and the next
                    notebooks read that table.

                    **Merging keeps only the features measured in every plate.** A feature that is missing
                    from even one plate is dropped from the merged table. The dropped features are listed
                    after the merge. The per-plate files are kept and keep all their features.
                    """
                ),
                kind="warn",
            ),
        ]
    )
    return (merge_input,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2 — Convert with CytoTable

    CytoTable uses a *preset*: a saved set of settings for one data layout. There is one preset
    for each CellProfiler export (see the table above). CytoTable reads the Image, Cells, Cytoplasm
    and Nuclei tables in chunks of 10,000 rows. It then *joins* them: it combines the four tables
    into one row per cell. A cell is kept when its cytoplasm object has a parent cell, a parent
    nucleus and an image.

    This notebook changes one preset setting: **the join**. The preset join keeps only the image
    file names from the Image table (the SQLite preset also keeps well and plate). Data QC also
    needs plate, well and site, `Image_ImageQuality_*` (blur and saturation) and `Image_PathName_*`.
    The join used here therefore keeps every image column.

    Column names are the ones CytoTable writes. NB01 renames the plate, well and site columns when
    it loads the files.
    """)
    return


@app.cell
def _(DB_ROOT, OVERWRITE, PARQUET_DIR, convert_to_parquet, mo, print):
    PARQUET_FILES = convert_to_parquet(DB_ROOT, PARQUET_DIR, overwrite=OVERWRITE, progress=print)

    mo.stop(
        not PARQUET_FILES,
        mo.callout(
            mo.md(f"**Nothing to convert:** no `.db`/`.sqlite` file or `Image.csv` from CellProfiler under `{DB_ROOT}`."),
            kind="warn",
        ),
    )
    return (PARQUET_FILES,)


@app.cell
def _(PARQUET_FILES, pd, pq):
    pd.DataFrame(
        [
            {
                "file": _p.name,
                "cells": pq.ParquetFile(_p).metadata.num_rows,
                "columns": pq.ParquetFile(_p).metadata.num_columns,
                "size_mb": round(_p.stat().st_size / 1e6, 1),
            }
            for _p in PARQUET_FILES
        ]
    )
    return


@app.cell
def _(MERGED_PARQUET, PARQUET_DIR, PARQUET_FILES, merge_input, merge_parquet, mo, pq):
    MERGED_FILE = PARQUET_DIR / MERGED_PARQUET
    if not merge_input.value:
        MERGED_FILE.unlink(missing_ok=True)  # otherwise NB01 and NB04 would keep reading an old merge
        _out = mo.callout(mo.md(f"Plates kept as **{len(PARQUET_FILES)} separate files**."), kind="info")
    else:
        _dropped = merge_parquet(PARQUET_FILES, MERGED_FILE)
        _list = ", ".join(f"`{c}`" for c in _dropped[:50]) + (" …" if len(_dropped) > 50 else "")
        _out = mo.callout(
            mo.md(
                f"**Merged {len(PARQUET_FILES)} plates** into `{MERGED_FILE.name}`: "
                f"{pq.ParquetFile(MERGED_FILE).metadata.num_rows:,} cells, "
                f"{pq.ParquetFile(MERGED_FILE).metadata.num_columns:,} columns.\n\n"
                + (
                    f"⚠️ **{len(_dropped)} features dropped** because at least one plate does not have them: {_list}"
                    if _dropped
                    else "Every plate has the same features; none were dropped."
                )
            ),
            kind="warn" if _dropped else "success",
        )
    _out
    return (MERGED_FILE,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3 — Provenance

    Raw inputs and Parquet outputs with SHA-256, software versions and git state.
    """)
    return


@app.cell
def _(
    DB_ROOT,
    EXPERIMENT_ID,
    MERGED_FILE,
    OVERWRITE,
    PARQUET_FILES,
    REPO_ROOT,
    RESULTS_DIR,
    SQLITE_SUFFIXES,
    datetime,
    platform,
    print,
    timezone,
):
    import duckdb
    from hca_pipeline.cytotable_convert import load_cytotable
    from hca_pipeline.provenance import canonicalize_provenance, provenance_json

    cytotable = load_cytotable()  # a plain import fails on Windows (parsl needs fork)

    _raw = sorted(p for p in DB_ROOT.rglob("*") if p.suffix.lower() in SQLITE_SUFFIXES | {".csv"})
    _record = canonicalize_provenance(
        {
            "pipeline": {"executed_at_utc": datetime.now(timezone.utc).isoformat()},
            "configuration": {
                "converter": "CytoTable",
                "overwrite_existing_outputs": OVERWRITE,
                "merged_plates": MERGED_FILE.exists(),
            },
            "environment": {
                "python_version": platform.python_version(),
                "cytotable_version": getattr(cytotable, "__version__", "unknown"),
                "duckdb_version": duckdb.__version__,
            },
        },
        notebook="00_convert_to_parquet.py",
        experiment_id=EXPERIMENT_ID,
        repo_root=REPO_ROOT,
        dependencies=_raw,
        outputs=PARQUET_FILES + ([MERGED_FILE] if MERGED_FILE.exists() else []),
    )
    _path = RESULTS_DIR / "provenance_nb00_latest.json"
    _path.write_text(provenance_json(_record), encoding="utf-8")
    print(f"✓ Provenance written: {_path}")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Notebook complete

    The raw CellProfiler output is now Parquet, one row per cell, in
    `analysis/<EXPERIMENT_ID>/outputs/parquet/`. NB01 and NB04 read the merged table if you made one,
    otherwise the per-plate files. Next: open NB01 (data QC).
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Save the analysis record

    Save the notebook's **current session** as HTML (code and outputs) and PDF (reading copy)
    to the experiment's `reports/` folder.
    """)
    return


@app.cell
def _(EXPERIMENT_ID, mo):
    from hca_pipeline.report_export import SessionReportSaver

    _report_saver = SessionReportSaver(
        basename=f"{EXPERIMENT_ID}_00_convert_to_parquet",
        suggested_directory=f"workspace/analysis/{EXPERIMENT_ID}/reports",
    )
    mo.ui.anywidget(_report_saver)
    return


if __name__ == "__main__":
    app.run()
