"""Activity gate between NB03 and NB05-NB07.

NB03 saves which conditions differ from the negative controls (``activity.parquet``) and its
Go/No-Go decision (``go_nogo.json``). NB05-NB07 read both here and analyse the active
conditions only, unless the user asks for all. ``go_nogo.json`` also holds the SHA-256 of the
profile NB03 used, so results from before a newer NB02 run are not applied.

A condition is one treatment at one dose; time points and cell types are pooled in it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .io import write_parquet_protected, write_text_protected
from .metrics_qc import condition_labels
from .provenance import file_record

ACTIVITY_FILE = "activity.parquet"
GO_NOGO_FILE = "go_nogo.json"
SCHEMA_VERSION = 1


def _sha256(path: Path) -> str | None:
    return file_record(path, role="input").get("sha256")


def write_activity_outputs(
    results: pd.DataFrame,
    dashboard: Mapping[str, Any],
    *,
    qc_dir: Path,
    profile_path: Path,
    treatment_col: str,
    dose_col: str | None,
    overwrite: bool,
) -> dict[str, str]:
    """Save the NB03 activity table and Go/No-Go decision for NB05-NB07.

    Parameters
    ----------
    results : pandas.DataFrame
        ``run_treatment_vs_control(...)["results"]``.
    dashboard : mapping
        ``generate_go_nogo_dashboard(...)``, with NB03's ``analysis_mode`` and
        ``reported_decision``.
    qc_dir : Path
        NB03 results folder.
    profile_path : Path
        Per-well profile that NB03 read.
    treatment_col, dose_col : str
        Columns that define a condition; ``dose_col`` is ``None`` without a dose.
    overwrite : bool
        Rule of the protected writers in :mod:`hca_pipeline.io`.

    Returns
    -------
    dict
        File name to ``"created"``, ``"replaced"`` or ``"unchanged"``.

    Raises
    ------
    FileExistsError
        An existing file differs and ``overwrite=False``.
    """
    table = results.rename(
        columns={"mAP_vs_negcon": "mAP", "fdr_p_value": "q_value", "fdr_significant": "active"}
    )[["condition", "treatment", "dose", "n_wells", "n_plates", "mAP", "q_value", "active"]].copy()
    table["treatment"] = table["treatment"].astype(str)
    if table["dose"].dtype == object:  # numbers mixed with text cannot be stored in Parquet
        table["dose"] = table["dose"].map(str, na_action="ignore")

    activity_path = Path(qc_dir) / ACTIVITY_FILE
    activity_status = write_parquet_protected(table, activity_path, overwrite=overwrite)
    record = {
        "schema_version": SCHEMA_VERSION,
        **{
            key: dashboard[key]
            for key in (
                "decision", "reported_decision", "rationale", "analysis_mode", "critical_failed",
                "critical_not_testable", "warnings", "not_testable",
            )
        },
        "treatment_col": treatment_col,
        "dose_col": dose_col,
        "input_file": Path(profile_path).name,
        "input_sha256": _sha256(profile_path),
        "activity_sha256": _sha256(activity_path),
    }
    decision_status = write_text_protected(
        json.dumps(record, indent=2) + "\n", Path(qc_dir) / GO_NOGO_FILE, overwrite=overwrite
    )
    return {ACTIVITY_FILE: activity_status, GO_NOGO_FILE: decision_status}


def _read_outputs(qc_dir: Path, profile_path: Path):
    """Return ``(record, activity table, problem)``; ``problem`` is ``None`` if both are usable."""
    activity_path = Path(qc_dir) / ACTIVITY_FILE
    try:
        record = json.loads((Path(qc_dir) / GO_NOGO_FILE).read_text(encoding="utf-8"))
        needed = {"reported_decision", "rationale", "treatment_col", "dose_col"}
        if record["schema_version"] != SCHEMA_VERSION or not needed <= record.keys():
            raise ValueError("unknown format")
        table = pd.read_parquet(activity_path)
    except FileNotFoundError:
        return None, None, f"No NB03 activity results in {qc_dir}. Run NB03."
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, None, f"The NB03 activity results in {qc_dir} cannot be read ({error}). Run NB03 again."
    if record.get("input_sha256") != _sha256(profile_path):
        return record, None, (
            f"The NB03 results are older than, or not made from, {Path(profile_path).name} "
            "(NB02 ran again, or its output is missing). Run NB03 again."
        )
    if record.get("activity_sha256") != _sha256(activity_path):
        return record, None, f"{ACTIVITY_FILE} and {GO_NOGO_FILE} are from different runs. Run NB03 again."
    return record, table, None


@dataclass(frozen=True)
class ActivityGate:
    """Which conditions a notebook analyses, and why.

    Attributes
    ----------
    keep : pandas.Series
        One boolean per row of the input table: negative controls and included conditions.
    conditions : pandas.DataFrame
        One row per condition in the input table (negative controls excluded), with
        ``status`` (``active``, ``inactive``, ``not testable``, ``not in NB03 results`` or
        ``unknown``) and ``included``.
    decision, rationale : str
        NB03 Go/No-Go decision; ``decision`` starts with ``unknown`` without a current one.
    problem : str or None
        Why the gate is off (all conditions are then included).
    include_all : bool
        The user asked for all conditions.
    files : tuple of Path
        The two NB03 files, for provenance records.
    """

    keep: pd.Series
    conditions: pd.DataFrame
    decision: str
    rationale: str
    problem: str | None
    include_all: bool
    files: tuple[Path, Path]

    @property
    def applied(self) -> bool:
        return self.problem is None

    @property
    def n_included(self) -> int:
        return int(self.conditions["included"].sum())

    @property
    def n_left_out(self) -> int:
        return len(self.conditions) - self.n_included

    @property
    def not_active(self) -> pd.DataFrame:
        """Conditions that are not shown as active, whether or not they are included."""
        return self.conditions[self.conditions["status"] != "active"]

    @property
    def record(self) -> dict[str, Any]:
        """What the notebook stores in its provenance file."""
        return {
            "applied": self.applied, "include_all": self.include_all, "go_nogo_decision": self.decision,
            "conditions_included": self.n_included, "conditions_left_out": self.n_left_out,
        }

    @property
    def message(self) -> str:
        """Markdown summary for the notebook."""
        lines = [f"**NB03 Go/No-Go: {self.decision}**"]
        if self.rationale:
            lines.append(self.rationale)
        if self.decision.endswith("NO-GO"):
            lines.append("Read the NB03 report before you interpret any result below.")
        if self.problem:
            lines.append(f"**WARNING: the activity gate is OFF, all conditions are analysed.** {self.problem}")
        counts = ", ".join(f"{n} {status}" for status, n in self.conditions["status"].value_counts().items())
        lines.append(
            f"**Conditions: {self.n_included} included, {self.n_left_out} left out** ({counts}). "
            "Negative-control wells are always kept as the reference."
        )
        if self.applied and self.include_all:
            lines.append("'Include all conditions' is on: inactive conditions are analysed too.")
        elif self.applied and self.n_included == 0:
            lines.append("**No active condition.** Turn on 'Include all conditions' to analyse them anyway.")
        return "\n\n".join(lines)

    @property
    def kind(self) -> str:
        """marimo callout kind."""
        if self.problem or self.decision.endswith("NO-GO"):
            return "danger"
        return "success" if self.decision == "GO" and self.n_included else "warn"


def load_activity_gate(
    qc_dir: Path,
    profile_path: Path,
    wells: pd.DataFrame,
    negcon_mask,
    *,
    treatment_col: str,
    dose_col: str | None = None,
    include_all: bool = False,
) -> ActivityGate:
    """Read the NB03 results and choose the rows to analyse.

    Parameters
    ----------
    qc_dir : Path
        NB03 results folder.
    profile_path : Path
        Current per-well profile from NB02, to detect outdated NB03 results.
    wells : pandas.DataFrame
        Table to filter: one row per well, or one row per cell.
    negcon_mask : array-like of bool
        Negative-control rows of ``wells``.
    treatment_col, dose_col : str
        Used only without NB03 results; otherwise NB03's columns define the conditions.
    include_all : bool
        Keep every condition; the labels stay.

    Returns
    -------
    ActivityGate
        Without usable NB03 results every row is kept and ``problem`` says why.
    """
    record, table, problem = _read_outputs(qc_dir, profile_path)
    if problem is None:
        treatment_col, dose_col = record["treatment_col"], record["dose_col"]
        missing = [c for c in (treatment_col, dose_col) if c and c not in wells.columns]
        if missing:
            problem = f"This table has no column {missing}, which NB03 used. Run NB02 and NB03 again."
    if dose_col not in wells.columns:
        dose_col = None

    negcon = np.asarray(negcon_mask, dtype=bool)
    labels = condition_labels(wells, treatment_col, dose_col)
    conditions = pd.DataFrame({
        "condition": labels,
        "treatment": wells[treatment_col].astype(str),
        "dose": wells[dose_col].astype(object) if dose_col else np.nan,
    })[~negcon].drop_duplicates("condition")
    conditions = (
        conditions.assign(_dose=pd.to_numeric(conditions["dose"], errors="coerce"))
        .sort_values(["treatment", "_dose", "condition"])
        .drop(columns="_dose")
        .reset_index(drop=True)
    )

    values = ["n_wells", "n_plates", "mAP", "q_value", "active"]
    if problem is None:
        conditions = conditions.merge(table[["condition", *values]], on="condition", how="left")
        conditions["status"] = np.select(
            [conditions["n_wells"].isna(), conditions["mAP"].isna(), conditions["active"].eq(True)],
            ["not in NB03 results", "not testable", "active"],
            default="inactive",
        )
        conditions = conditions.drop(columns="active")
    else:
        conditions = conditions.assign(**{c: np.nan for c in values[:-1]}, status="unknown")
    conditions["included"] = problem is not None or include_all or conditions["status"].eq("active")

    keep = negcon | labels.isin(conditions.loc[conditions["included"], "condition"]).to_numpy()
    if record is None:
        decision, rationale = "unknown (no NB03 result)", ""
    elif problem:
        decision, rationale = f"unknown (outdated NB03 result said {record['reported_decision']})", ""
    else:
        decision, rationale = record["reported_decision"], record["rationale"]
    return ActivityGate(
        keep=pd.Series(keep, index=wells.index), conditions=conditions,
        decision=decision, rationale=rationale, problem=problem, include_all=include_all,
        files=(Path(qc_dir) / ACTIVITY_FILE, Path(qc_dir) / GO_NOGO_FILE),
    )
