"""Convert raw CellProfiler output to Parquet files with CytoTable.

This module turns the tables that CellProfiler writes into one Parquet file per CellProfiler run,
with one row per cell. The notebook ``00_convert_to_parquet.py`` calls :func:`convert_to_parquet`.
The data quality control (QC) notebook, ``01_data_qc.py``, reads the result with
:func:`read_qc_columns`.

Notes
-----
Terms used in this module:

run
    One execution of a CellProfiler pipeline, usually one plate. CellProfiler restarts
    ``ImageNumber`` at 1 in every run, so each run is converted on its own.
preset
    A saved set of CytoTable settings for one data layout: which tables hold cells, nuclei and
    cytoplasm, and which columns identify an object.
join
    The step that combines the Image, Cells, Cytoplasm and Nuclei tables into one row per cell. The
    columns that link a cytoplasm to its nucleus depend on the pipeline (see ``io.nucleus_link``).

CytoTable has one preset for each CellProfiler export module:

=====================  ==========================================================  =======================
CellProfiler module    Files                                                       CytoTable preset
=====================  ==========================================================  =======================
ExportToDatabase       ``<name>.sqlite`` with the tables Per_Image, Per_Cells,     ``cellprofiler_sqlite``
                       Per_Cytoplasm and Per_Nuclei
ExportToSpreadsheet    a folder with Image.csv, Cells.csv, Cytoplasm.csv and       ``cellprofiler_csv``
                       Nuclei.csv
=====================  ==========================================================  =======================

This module uses both presets as they are, except for the join. The preset joins keep only the
image file names from the Image table (the SQLite preset also keeps well and plate). Data QC needs
more image columns: plate, well and site, ``Image_ImageQuality_*`` (blur and saturation) and
``Image_PathName_*``. The joins in this module therefore keep every image column. They keep a cell
under the same rule as the presets: its cytoplasm object must have a parent cell, a parent nucleus
and an image.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import sys
import warnings
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .io import SQLITE_SUFFIXES, nucleus_link

# CytoTable and Parsl are imported inside the functions that convert: `import parsl` fails on Windows
# (issue #20), and the reading helpers below, used by NB01 and NB04, need neither package.
# On Windows, DuckDB does the conversion instead of CytoTable (see _convert_with_duckdb).
USE_DUCKDB = sys.platform == "win32"

# CytoTable finds a CSV table by its file name without the extension, in any case.
CSV_TABLES = ("image", "cells", "cytoplasm", "nuclei")

# Setting modified join queries for CytoTable. The preset joins keep only the image
# file names from the Image table (the SQLite preset also keeps well and plate).
# Data QC needs more image columns: plate, well and site, "Image_ImageQuality_*"
# (blur and saturation) and "Image_PathName_*". (required for qc notebook)

# Join for ExportToDatabase (SQLite). Column names already start with the table name
# (Cells_Number_Object_Number). The preset renames ImageNumber to Metadata_ImageNumber;
# this join names it ImageNumber again, because the data-QC notebook matches cells on it.
# The plate column is set to the run's file name (see _plate_sql), whether or not CellProfiler stored one.
SQLITE_JOIN = """
SELECT image.*,
       cytoplasm.* EXCLUDE (Metadata_ImageNumber),
       cells.* EXCLUDE (Metadata_ImageNumber),
       nuclei.* EXCLUDE (Metadata_ImageNumber)
FROM read_parquet('per_cytoplasm.parquet') AS cytoplasm
JOIN read_parquet('per_cells.parquet') AS cells
  ON cells.Metadata_ImageNumber = cytoplasm.Metadata_ImageNumber
 AND cells.Cells_Number_Object_Number = cytoplasm.Cytoplasm_Parent_Cells
JOIN read_parquet('per_nuclei.parquet') AS nuclei
  ON nuclei.Metadata_ImageNumber = cytoplasm.Metadata_ImageNumber
 AND {nucleus_link}
JOIN (SELECT Metadata_ImageNumber AS ImageNumber, {plate} AS Image_Metadata_Plate,
             COLUMNS(c -> c NOT IN ('Metadata_ImageNumber', 'Image_Metadata_Plate'))
      FROM read_parquet('per_image.parquet')) AS image
  ON image.ImageNumber = cytoplasm.Metadata_ImageNumber
"""

# Join for ExportToSpreadsheet (CSV). Column names do not start with the table name; the preset
# adds it (AreaShape_Area in Cells.csv becomes Cells_AreaShape_Area) and renames ObjectNumber and
# Parent_* to Metadata_ObjectNumber and Metadata_<Table>_Parent_*.
CSV_JOIN = """
SELECT image.*,
       cytoplasm.* EXCLUDE (Metadata_ImageNumber),
       cells.* EXCLUDE (Metadata_ImageNumber, Metadata_ObjectNumber),
       nuclei.* EXCLUDE (Metadata_ImageNumber, Metadata_ObjectNumber)
FROM read_parquet('cytoplasm.parquet') AS cytoplasm
JOIN read_parquet('cells.parquet') AS cells
  ON cells.Metadata_ImageNumber = cytoplasm.Metadata_ImageNumber
 AND cells.Metadata_ObjectNumber = cytoplasm.Metadata_Cytoplasm_Parent_Cells
JOIN read_parquet('nuclei.parquet') AS nuclei
  ON nuclei.Metadata_ImageNumber = cytoplasm.Metadata_ImageNumber
 AND {nucleus_link}
JOIN ({image_columns} FROM read_parquet('image.parquet')) AS image
  ON image.ImageNumber = cytoplasm.Metadata_ImageNumber
"""
# The CSV preset adds "Image_" only to image columns that do not already start with "Image".
# ImageQuality_PowerLogLogSlope_DNA therefore keeps its raw name. These two parts of the image
# query rename it to Image_ImageQuality_PowerLogLogSlope_DNA, the name the SQLite output uses.
# The CSV preset names the plate column Metadata_Plate; it is set to the run's folder name.
CSV_IMAGE_COLUMNS = (
    "SELECT Metadata_ImageNumber AS ImageNumber, {plate} AS Metadata_Plate, "
    "COLUMNS(c -> c NOT IN ('Metadata_ImageNumber', 'Metadata_Plate') AND NOT starts_with(c, 'ImageQuality_'))"
)
CSV_IMAGE_QUALITY = r", COLUMNS('^ImageQuality_(.*)') AS 'Image_ImageQuality_\1'"


def parquet_dir(analysis_dir: Path) -> Path:
    """Return the folder for the converted Parquet files of one experiment.

    Parameters
    ----------
    analysis_dir : Path
        The experiment's analysis folder, ``workspace/analysis/<EXPERIMENT_ID>``.

    Returns
    -------
    Path
        ``<analysis_dir>/outputs/parquet``. The data-QC and samples-retrieval notebooks read
        their input from here.
    """
    return Path(analysis_dir) / "outputs" / "parquet"


def convert_to_parquet(
    source_dir: Path,
    dest_dir: Path,
    *,
    overwrite: bool = False,
    chunk_size: int = 10_000,
    max_threads: int = 4,
    progress: Callable[[str], None] = print,
) -> list[Path]:
    """Convert every CellProfiler run in a folder to one Parquet file per run.

    The function searches ``source_dir`` and its subfolders. Each SQLite file (``.sqlite``, ``.db``
    or ``.sqlite3``) is one run.
    Each folder that holds Image.csv is one run. CytoTable converts each run with its CellProfiler
    preset and the join of this module (see the module notes).

    Parameters
    ----------
    source_dir : Path
        Folder with the raw CellProfiler output, usually ``workspace/backend/<EXPERIMENT_ID>``.
    dest_dir : Path
        Folder for the Parquet files. It is created if it does not exist.
    overwrite : bool, default False
        If False, an existing Parquet file is kept and not converted again. Set it to True after
        you replace the raw files.
    chunk_size : int, default 10_000
        Number of rows CytoTable reads at a time. A larger value is faster and uses more memory.
    max_threads : int, default 4
        Number of threads CytoTable uses.
    progress : callable, default print
        Receives one line of text for each step, for example
        ``"wrote      PlateA.parquet: 48,210 cells"``.

    Returns
    -------
    list of Path
        One Parquet file per run, including files that were kept. The file name is the run's path
        below ``source_dir``, joined with "_": ``PlateA/P1.sqlite`` gives ``PlateA_P1.parquet``.
        The list is empty if the folder holds no CellProfiler output.

    Raises
    ------
    ValueError
        If a CSV folder misses one of the four tables, if one CSV run folder lies inside another,
        or if two runs would get the same file name (``A/B_C.sqlite`` and ``A_B/C.db`` both give
        ``A_B_C.parquet``). These checks run before any file is converted.

    Notes
    -----
    If the folder holds both SQLite files and CSV files, only the SQLite files are converted.
    The function writes temporary files to ``dest_dir/.cytotable_work_<name>`` and deletes them
    afterwards, also when the conversion fails.

    On Windows, CytoTable cannot run, because its task runner Parsl cannot be imported there. DuckDB
    then converts each run and writes the same table (same columns, order, types and values; tested
    in ``tests/test_cytotable_convert.py``). ``chunk_size`` and ``max_threads`` apply only to CytoTable.

    Examples
    --------
    >>> convert_to_parquet(Path("workspace/backend/EXP"), Path("workspace/analysis/EXP/outputs/parquet"))
    [PosixPath('workspace/analysis/EXP/outputs/parquet/PlateA.parquet')]
    """

    # setting paths
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # iterating over the runs in the source folder
    outputs = []
    for name, source, kind in find_runs(source_dir):
        final = dest_dir / f"{name}.parquet"
        outputs.append(final)
        if final.exists() and not overwrite:
            progress(
                f"kept       {final.name} (exists; turn on overwrite to convert again)"
            )
            continue

        # set up the temporary folder and the progress message
        progress(f"converting {source.name} ({kind}) -> {final.name}")
        work = (
            dest_dir / f".cytotable_work_{name}"
        )  # temporary: CytoTable chunks and parsl logs, or DuckDB's spill files
        shutil.rmtree(work, ignore_errors=True)

        # run conversion; the temporary folder is not needed afterwards, also when the conversion fails
        try:
            if USE_DUCKDB:
                _convert_with_duckdb(source, kind, name, final, work)
            else:
                _convert_with_cytotable(source, kind, name, final, work, chunk_size, max_threads)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        progress(
            f"wrote      {final.name}: {pq.ParquetFile(final).metadata.num_rows:,} cells"
        )
    return outputs


def read_qc_columns(
    paths: Sequence[Path], prefixes: Sequence[str], exact: Sequence[str] = ()
) -> pd.DataFrame:
    """Read selected columns from one or more Parquet files into one table.

    Parquet stores each column separately, so reading 200 of 3,000 columns reads only those 200.

    Parameters
    ----------
    paths : sequence of Path
        Parquet files, for example the list returned by :func:`convert_to_parquet`.
    prefixes : sequence of str
        Read every column whose name starts with one of these, for example ``"Image_ImageQuality_"``.
    exact : sequence of str, default ()
        Read these columns as well. A name that no file has is skipped.

    Returns
    -------
    pandas.DataFrame
        The rows of all files, one below the other. If a column is missing from one file (for
        example a Hoechst channel that only plate B has), its values are NaN for that file's rows.
        The table is empty if ``paths`` is empty.
    """
    # setting the columns to read: every column that starts with one of the prefixes, plus the exact names
    starts, names = tuple(prefixes), set(exact)
    frames = []

    # iterate over the paths, read the schema of each file, then read only the wanted columns.
    # The schema is small and fast to read.
    for path in map(Path, paths):
        wanted = [
            c for c in pq.read_schema(path).names if c.startswith(starts) or c in names
        ]
        frames.append(pq.read_table(path, columns=wanted).to_pandas())

    # return the concatenation of all frames, or an empty frame if there are no frames.
    # The concatenation keeps all columns, even if some frames do not have them. Missing values are NaN.
    return (
        pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    )


def merge_parquet(paths: Sequence[Path], dest: Path) -> list[str]:
    """Stack per-plate Parquet files into one file with only the columns every plate has.

    Parameters
    ----------
    paths : sequence of Path
        The per-plate files, for example the list returned by :func:`convert_to_parquet`.
    dest : Path
        The merged file. It is rewritten only when it is missing or older than an input, or
        holds other rows or columns than the inputs give.

    Returns
    -------
    list of str
        The columns left out because at least one plate lacks them, sorted. Empty when every
        plate has the same columns.

    Raises
    ------
    ValueError
        If ``dest`` is also one of ``paths`` (a plate file with the merged file's name).

    Notes
    -----
    Rows are read in batches, so memory stays small. A column with different types in two
    plates (int in one, float in the other) gets the wider type.
    """
    paths, dest = [Path(p) for p in paths], Path(dest)
    if dest in paths:
        raise ValueError(f"A plate file is named {dest.name}, like the merged file. Rename that plate's raw file.")

    schemas = [pq.read_schema(p) for p in paths]
    shared = [n for n in schemas[0].names if all(n in s.names for s in schemas[1:])]
    dropped = sorted({n for s in schemas for n in s.names} - set(shared))
    n_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in paths)

    if dest.exists() and all(dest.stat().st_mtime >= p.stat().st_mtime for p in paths):
        merged = pq.ParquetFile(dest)
        if merged.schema_arrow.names == shared and merged.metadata.num_rows == n_rows:
            return dropped  # up to date

    schema = pa.unify_schemas(
        [pa.schema([s.field(n) for n in shared]) for s in schemas], promote_options="permissive"
    )
    tmp = dest.with_name(f".{dest.name}.tmp")
    try:
        with pq.ParquetWriter(tmp, schema) as writer:
            for path in paths:
                for batch in pq.ParquetFile(path).iter_batches(columns=shared):
                    writer.write_table(pa.Table.from_batches([batch]).select(shared).cast(schema))
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dropped


def find_runs(source_dir: Path) -> list[tuple[str, Path, str]]:
    """List the CellProfiler runs :func:`convert_to_parquet` would convert, with all its checks.

    Use it to show the user what was found before converting anything.

    Parameters
    ----------
    source_dir : Path
        Folder with the raw CellProfiler output.

    Returns
    -------
    list of tuple (str, Path, str)
        For each run: the output name (also the plate name), the source (a ``.sqlite`` file or a
        CSV folder) and the kind, ``"sqlite"`` or ``"csv"``. Empty if the folder does not exist or
        holds no CellProfiler output.

    Raises
    ------
    ValueError
        For the problems listed in :func:`convert_to_parquet`, before any file is written.
    """
    runs = _find_runs(Path(source_dir))
    # a name clash would skip or overwrite one run
    names = [name for name, _, _ in runs]
    clashes = sorted({n for n in names if names.count(n) > 1})
    if clashes:
        raise ValueError(
            f"Two runs in {source_dir} would both be saved as {clashes[0]}.parquet. Rename one of them."
        )
    return runs


# --------------------------------------------------------------------------- helpers
def _find_runs(source_dir: Path) -> list[tuple[str, Path, str]]:
    """Find the CellProfiler runs in a folder and its subfolders.

    Parameters
    ----------
    source_dir : Path
        Folder with the raw CellProfiler output.

    Returns
    -------
    list of tuple (str, Path, str)
        For each run: the output name, the source (a ``.sqlite``, ``.db`` or ``.sqlite3`` file, or
        a CSV folder) and the kind, ``"sqlite"`` or ``"csv"``. The list is empty if the folder does
        not exist or holds no CellProfiler output.

    Raises
    ------
    ValueError
        If a CSV folder misses one of the four tables, or if one CSV run folder lies inside another
        (CytoTable reads subfolders too, so the two runs would be mixed).
    """
    if not source_dir.is_dir():
        return []

    def name(path: Path) -> str:
        parts = path.relative_to(source_dir).parts
        if path.is_file():
            parts = (*parts[:-1], path.stem)
        return "_".join(parts) or source_dir.name

    databases = sorted(p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in SQLITE_SUFFIXES)
    if databases:
        return [(name(p), p, "sqlite") for p in databases]

    # sorted, so runs are converted and listed in the same order every time
    folders = sorted(
        {p.parent for p in source_dir.rglob("*.csv") if p.stem.lower() == "image"}
    )

    for folder in folders:
        # set found and missing tables. The CSV preset finds tables by their file name without
        # the extension, in any case.
        found = {p.stem.lower() for p in folder.glob("*.csv")}
        missing = [f"{t.capitalize()}.csv" for t in CSV_TABLES if t not in found]

        # raise an error if a table is missing
        if missing:
            raise ValueError(
                f"{folder} has Image.csv but no {', '.join(missing)} (CellProfiler ExportToSpreadsheet)."
            )

        # raise an error if another run is in a subfolder. CytoTable reads subfolders too,
        # so the two runs would be mixed.
        if any(other != folder and folder in other.parents for other in folders):
            raise ValueError(
                f"{folder} holds a CellProfiler run and another run in a subfolder. Give each run its own folder."
            )

    return [(name(f), f, "csv") for f in folders]


def _sqlite_alias(path: Path, alias: Path) -> Path:
    """Make ``alias`` (a ``.sqlite`` name) point to the database ``path`` and return it.

    A hard link costs no disk space and leaves the raw file as it is. If the two folders are on
    different drives, where a hard link is impossible, the database is copied instead.
    """
    alias.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(path, alias)
    except OSError:
        shutil.copy2(path, alias)
    return alias


def _convert_with_cytotable(
    source: Path, kind: str, name: str, final: Path, work: Path, chunk_size: int, max_threads: int
) -> None:
    """Convert one run with CytoTable and move the Parquet file to ``final``.

    ``work`` is a temporary folder for CytoTable's chunks and Parsl's logs; the caller deletes it.
    """
    import cytotable
    from parsl.config import Config
    from parsl.executors.threads import ThreadPoolExecutor

    # stop any parsl session left from an earlier conversion
    _reset_parsl()
    try:
        # CytoTable reads SQLite only with the .sqlite extension; give a .db file that name
        if kind == "sqlite" and source.suffix.lower() != ".sqlite":
            source = _sqlite_alias(source, work / f"{name}.sqlite")
        with warnings.catch_warnings():
            # shortcut: hides CytoTable 1.3.1's DuckDB deprecation warning; remove when a CytoTable release
            # includes cytomining/CytoTable#532 ("Support DuckDB 2.0"), then raise the duckdb pin in pixi.toml.
            warnings.filterwarnings("ignore", r"fetch_arrow_table\(\) is deprecated", DeprecationWarning)
            result = cytotable.convert(
                source_path=str(source),
                dest_path=str(work / final.name),
                dest_datatype="parquet",
                source_datatype=kind,
                preset=f"cellprofiler_{kind}",
                joins=(
                    SQLITE_JOIN.format(plate=_plate_sql(name), nucleus_link=_nucleus_join(source, kind))
                    if kind == "sqlite"
                    else _csv_join(source, name)
                ),
                chunk_size=chunk_size,
                # Threads instead of separate processes. Parsl (the task runner CytoTable uses) writes its
                # logs to the temporary folder, not to ./runinfo.
                parsl_config=Config(
                    executors=[
                        ThreadPoolExecutor(max_threads=max_threads, label="cytotable")
                    ],
                    run_dir=str(work / "parsl_run"),
                ),
            )
        # With a join, CytoTable returns the path of the one Parquet file it wrote (a Path, although
        # its type hint says str; other settings return a list or a dict). The file is in the
        # temporary folder; move it to its final place.
        if not isinstance(result, (str, os.PathLike)):
            raise TypeError(
                f"CytoTable returned {type(result).__name__}, expected the path of one Parquet file."
            )
        _check_one_row_per_object(Path(result))
        os.replace(result, final)
    finally:
        # stop parsl before the caller deletes the folder it writes to
        _reset_parsl()


# CytoTable's identifying columns for each preset (CONFIG_IDENTIFYING_COLUMNS in cytotable/presets.py,
# CytoTable 1.3). Copied, because cytotable cannot be imported on Windows.
IDENTIFYING_COLUMNS = {
    "sqlite": ("ImageNumber", "Metadata_Well", "Parent_Cells", "Parent_Nuclei"),
    "csv": ("ImageNumber", "ObjectNumber", "Metadata_Well", "Metadata_Plate", "Parent_Cells", "Parent_Nuclei"),
}


def _convert_with_duckdb(source: Path, kind: str, name: str, final: Path, work: Path) -> None:
    """Convert one run with DuckDB alone, without CytoTable and Parsl (used on Windows, issue #20).

    It gives the same table as :func:`_convert_with_cytotable`: each table is read with the reader
    CytoTable uses (DuckDB's ``sqlite_scan`` or ``read_csv_auto``), its columns get CytoTable's names
    (:func:`_cytotable_column_name`), and the join of this module runs on the result. Rows are sorted
    by image and cell, so the file is the same on every run. ``work`` holds DuckDB's database file
    and the unfinished Parquet file; the caller deletes it.
    """
    import duckdb

    if kind == "sqlite":
        with closing(sqlite3.connect(source)) as db:  # closing(), so Windows can delete the file later
            tables = {t.lower(): t for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        missing = [f"Per_{t.capitalize()}" for t in CSV_TABLES if f"per_{t}" not in tables]
        if missing:
            raise ValueError(f"{source} has no table {', '.join(missing)} (CellProfiler ExportToDatabase).")
        readers = {f"per_{t}": f"sqlite_scan({_sql_text(source)}, {_sql_text(tables[f'per_{t}'])})" for t in CSV_TABLES}
        join = SQLITE_JOIN.format(plate=_plate_sql(name), nucleus_link=_nucleus_join(source, kind))
    else:
        files = {p.stem.lower(): p for p in source.glob("*.csv")}
        readers = {t: f"read_csv_auto({_sql_text(files[t])}, header=TRUE, delim=',')" for t in CSV_TABLES}
        join = _csv_join(source, name)

    work.mkdir(parents=True)
    # A database file in `work` keeps a large plate on disk, not in memory. Each table is read once:
    # DuckDB guesses the columns of a CSV again at every read, about 4 s for a CSV with 1,000 features.
    with duckdb.connect(str(work / "convert.duckdb")) as con:
        for view, reader in readers.items():
            table = view.removeprefix("per_").capitalize()
            con.execute(f"CREATE TABLE raw_{view} AS SELECT * FROM {reader}")
            columns = [row[0] for row in con.execute(f"DESCRIBE raw_{view}").fetchall()]
            renamed = ", ".join(
                f"{_sql_name(c)} AS {_sql_name(_cytotable_column_name(c, table, kind))}" for c in columns
            )
            con.execute(f"CREATE VIEW {view} AS SELECT {renamed} FROM raw_{view}")
        # the join reads CytoTable's per-table files, read_parquet('cells.parquet'); here it reads the views
        query = re.sub(r"read_parquet\('(\w+)\.parquet'\)", r"\1", join)
        columns = [row[0] for row in con.execute(f"DESCRIBE {query}").fetchall()]
        ordered = ", ".join(_sql_name(c) for c in _cytotable_column_order(columns))
        con.execute(
            f"COPY (SELECT {ordered} FROM ({query}) ORDER BY ImageNumber, Cells_Number_Object_Number) "
            f"TO {_sql_text(work / final.name)} (FORMAT parquet)"
        )
    _check_one_row_per_object(work / final.name)
    os.replace(work / final.name, final)


def _cytotable_column_order(columns: Sequence[str]) -> list[str]:
    """Sort columns as CytoTable sorts a joined table (``_column_sort`` in cytotable/utils.py, CytoTable 1.3).

    ImageNumber and object numbers come first, then every column with "metadata" in its name, then the
    Image, Cytoplasm, Cells and Nuclei columns. Each group is in alphabetical order.
    """
    first = ["tablenumber", "metadata_tablenumber", "imagenumber", "metadata_imagenumber", "objectnumber", "object_number"]
    later = ["image", "cytoplasm", "cells", "nuclei"]

    def group(column: str) -> int:
        name = column.lower()
        if name in first:
            return first.index(name)
        if "metadata" in name:
            return len(first)
        return next((len(first) + 1 + i for i, t in enumerate(later) if name.startswith(t)), len(first) + len(later) + 1)

    return sorted(sorted(columns), key=group)


def _cytotable_column_name(column: str, table: str, kind: str) -> str:
    """Return the name CytoTable gives a column of ``table`` ("Image", "Cells", ...).

    The rules are those of ``_prepend_column_name`` in cytotable/convert.py (CytoTable 1.3). For
    example, ``AreaShape_Area`` in Cells.csv becomes ``Cells_AreaShape_Area``, ``ImageNumber``
    becomes ``Metadata_ImageNumber`` and ``Parent_Cells`` in Cytoplasm.csv becomes
    ``Metadata_Cytoplasm_Parent_Cells``.
    """
    identifying = column in IDENTIFYING_COLUMNS[kind]
    if not identifying and not column.startswith(table):
        return f"{table}_{column}"
    if identifying and column.startswith(table):
        return f"Metadata_{column}"
    if (
        identifying
        and not column.startswith("Metadata_")
        and "Image" not in column
        and not any(key in column for key in ("ObjectNumber", "TableNumber"))
    ):
        return f"Metadata_{table}_{column}"
    if identifying and not column.startswith("Metadata_"):
        return f"Metadata_{column}"
    return column


def _sql_text(value: object) -> str:
    """Return ``value`` as an SQL text literal, for example a file path."""
    return "'" + str(value).replace("'", "''") + "'"


def _sql_name(name: str) -> str:
    """Return ``name`` as a quoted SQL column name."""
    return '"' + name.replace('"', '""') + '"'


def _plate_sql(name: str) -> str:
    """Return the run name as an SQL text literal, the value of the plate column.

    CellProfiler's own plate value is often generic ("Plate_1" in every run); the file name
    is specific, so plates stay apart when their tables are merged.
    """
    return "'" + name.replace("'", "''") + "'"


def _csv_join(folder: Path, name: str) -> str:
    """Build the join query for one CSV run.

    Parameters
    ----------
    folder : Path
        The run's folder with Image.csv, Cells.csv, Cytoplasm.csv and Nuclei.csv.
    name : str
        The run's output name, written to the plate column.

    Returns
    -------
    str
        ``CSV_JOIN`` with the image query filled in. The query renames ``ImageQuality_*`` columns
        only if Image.csv has them, because DuckDB stops with an error when the rename finds no
        column (for example, in a pipeline without the MeasureImageQuality module).
    """
    # set the image query in the join. If Image.csv has ImageQuality_* columns, rename them to Image_ImageQuality_*.
    image_csv = next(p for p in folder.glob("*.csv") if p.stem.lower() == "image")

    # check if Image.csv has any ImageQuality_* columns. DuckDB stops with an error when the rename finds no column.
    has_quality = any(
        c.startswith("ImageQuality_") for c in pd.read_csv(image_csv, nrows=0).columns
    )

    # return the join query with the image query filled in. The query renames ImageQuality_* columns only if Image.csv has them.
    return CSV_JOIN.format(
        image_columns=CSV_IMAGE_COLUMNS.format(plate=_plate_sql(name))
        + (CSV_IMAGE_QUALITY if has_quality else ""),
        nucleus_link=_nucleus_join(folder, "csv"),
    )


def _nucleus_join(source: Path, kind: str) -> str:
    """Return the SQL condition that joins each cytoplasm to its own nucleus in one run.

    The columns come from :func:`hca_pipeline.io.nucleus_link`, with the names CytoTable gives them:
    ``nuclei.Nuclei_Number_Object_Number = cytoplasm.Cytoplasm_Parent_Nuclei`` (SQLite) or
    ``... = cytoplasm.Metadata_Cytoplasm_Parent_Nuclei`` (CSV) for most pipelines, and
    ``nuclei.Nuclei_Parent_NucleiWithBorders = cytoplasm.Cytoplasm_Parent_NucleiWithBorders`` when the
    nuclei were filtered and numbered again (issue #22).
    """
    if kind == "sqlite":
        with closing(sqlite3.connect(source)) as db:  # closing(), so Windows can delete the file later
            tables = {t.lower(): t for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            cytoplasm, nuclei = (
                [row[1] for row in db.execute(f"PRAGMA table_info({_sql_name(tables[t])})")]
                for t in ("per_cytoplasm", "per_nuclei")
            )
    else:
        files = {p.stem.lower(): p for p in source.glob("*.csv")}
        cytoplasm, nuclei = (list(pd.read_csv(files[t], nrows=0).columns) for t in ("cytoplasm", "nuclei"))
    cytoplasm_column, nuclei_column = nucleus_link(cytoplasm, nuclei)

    def name(column: str, table: str) -> str:
        # SQLite columns carry the table name; CSV columns get CytoTable's name for them
        return _sql_name(_cytotable_column_name(column if kind == "csv" else f"{table}_{column}", table, kind))

    return f"nuclei.{name(nuclei_column, 'Nuclei')} = cytoplasm.{name(cytoplasm_column, 'Cytoplasm')}"


def _check_one_row_per_object(path: Path) -> None:
    """Raise if a cell or a nucleus is in more than one row of a converted run.

    The SQL join, unlike the pandas reader, does not check that each cytoplasm finds at most one
    nucleus. Two nuclei with the same link number would give their cell two rows.
    """
    columns = ["ImageNumber", "Cells_Number_Object_Number", "Nuclei_Number_Object_Number"]
    table = pq.read_table(path, columns=columns).to_pandas()
    for column in columns[1:]:
        if table.duplicated(["ImageNumber", column]).any():
            raise ValueError(
                f"{path.name}: some {column.split('_')[0].lower()} are in more than one row, so the nucleus of "
                "a cytoplasm is not clear. Check the Parent_ columns of the Cytoplasm and Nuclei tables."
            )


def _reset_parsl() -> None:
    """Stop any parsl session left from an earlier conversion.

    Parsl is the task runner that CytoTable uses. After a failed conversion it keeps its session
    open, and the next conversion in the same notebook session stops with an error. This function
    closes that session. It does nothing if no session is open.
    """
    import parsl
    from parsl.errors import NoDataFlowKernelError

    try:
        session = parsl.dfk()
    except NoDataFlowKernelError:
        return  # no session is open: nothing to close
    if not session.cleanup_called:  # cleanup() raises if it already ran
        session.cleanup()
    parsl.clear()
