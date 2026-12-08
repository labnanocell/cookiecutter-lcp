"""Reuse rules for the NB02 checkpoints.

Each checkpoint has a small JSON file next to it (``<name>.settings.json``) with the settings
and the SHA-256 of the inputs that produced it. NB02 reuses a checkpoint only when that file
matches the current run. A file hash (not size and date) is used for inputs: it also finds a
change that keeps the size, and NB02 already reads the whole input.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from .config import ExperimentConfig
from .feature_select import DEFAULT_FEATURE_SELECT_OPERATIONS
from .metadata import read_barcode_platemap
from .provenance import file_record

# shortcut: code and library versions are not recorded, so raise this number by hand when a
# change in the code makes NB02 compute a checkpoint differently.
CHECKPOINT_VERSION = 1


def nb02_checkpoint_settings(
    config: ExperimentConfig,
    *,
    input_sha256: str,
    plates: Sequence[str],
    barcode_platemap_csv: Path,
    platemap_dir: Path,
    exclude_wells: Mapping[str, Sequence[str]],
    norm_control: str,
    max_missing_fraction: float,
    mad_epsilon: float,
    max_normalized_magnitude: float,
) -> dict[str, dict[str, Any]]:
    """List what affects each NB02 checkpoint.

    Each step also holds the settings of all earlier steps, so a change to one step
    invalidates every later checkpoint.

    Parameters
    ----------
    config : ExperimentConfig
        Configuration of this run (column names and negative-control values).
    input_sha256 : str
        Hash of the single-cell input file, taken when the file was read.
    plates : sequence of str
        Plates in the analysis.
    barcode_platemap_csv, platemap_dir : Path
        Platemap index and layout folder. The layout of each plate is hashed.
    exclude_wells : mapping
        Manual exclusions, as returned by :func:`~hca_pipeline.metadata.parse_well_exclusions`.
    norm_control : str
        Control value used for normalization.
    max_missing_fraction, mad_epsilon, max_normalized_magnitude : float
        Cleaning thresholds around normalization.

    Returns
    -------
    dict
        Settings for ``annotated``, ``ready``, ``aggregated``, ``normalized`` and
        ``feature_selected``.
    """
    layouts = {}
    if Path(barcode_platemap_csv).is_file():
        index = read_barcode_platemap(barcode_platemap_csv)
        layouts = dict(zip(index["Metadata_Plate"], index["filename"]))

    annotated = {
        "input_sha256": input_sha256,
        "plates": sorted(map(str, plates)),
        "plate_col": config.plate_col,
        "platemap_sha256": {
            str(plate): file_record(
                Path(platemap_dir) / layouts.get(str(plate), ""), role="input"
            ).get("sha256", "missing")
            for plate in plates
        },
    }
    ready = {
        **annotated,
        "exclude_wells": sorted(f"{p}:{w}" for p, wells in exclude_wells.items() for w in wells),
    }
    aggregated = {
        **ready,
        "well_col": config.well_col,
        "control_type_col": config.control_type_col,
        "treatment_col": config.treatment_col,
        "concentration_col": config.concentration_col,
        "time_col": config.time_col,
    }
    normalized = {
        **aggregated,
        "negcon_values": list(config.negcon_values),
        "norm_control": norm_control,
        "max_missing_fraction": float(max_missing_fraction),
        "mad_epsilon": float(mad_epsilon),
        "max_normalized_magnitude": float(max_normalized_magnitude),
    }
    feature_selected = {
        **normalized,
        "feature_select_operations": list(DEFAULT_FEATURE_SELECT_OPERATIONS),
    }
    return {
        "annotated": annotated,
        "ready": ready,
        "aggregated": aggregated,
        "normalized": normalized,
        "feature_selected": feature_selected,
    }


def checkpoint_sidecar(path: Path) -> Path:
    """Return the settings file that belongs to a checkpoint."""
    return Path(path).with_suffix(".settings.json")


def checkpoint_stale_reason(path: Path, settings: Mapping[str, Any]) -> str | None:
    """Say why the checkpoint at *path* cannot be reused; ``None`` means it can."""
    path = Path(path)
    if not path.is_file():
        return "there is no checkpoint file yet"
    try:
        record = json.loads(checkpoint_sidecar(path).read_text(encoding="utf-8"))
        version, size, saved = record["version"], record["size_bytes"], dict(record["settings"])
    except FileNotFoundError:
        return "it has no settings file, so its settings are unknown"
    except (OSError, ValueError, KeyError, TypeError):
        return "its settings file cannot be read"
    if version != CHECKPOINT_VERSION:
        return "its settings file is from another version of the pipeline"
    if size != path.stat().st_size:
        return "the checkpoint file changed after it was written"

    current = json.loads(json.dumps(dict(settings)))  # compare as JSON stores it
    changed = [
        key if key.endswith("sha256") else f"{key} (was {saved.get(key)!r}, now {current.get(key)!r})"
        for key in {**saved, **current}
        if saved.get(key) != current.get(key)
    ]
    return "changed since it was written: " + ", ".join(changed) if changed else None


@contextmanager
def writing_checkpoint(path: Path, settings: Mapping[str, Any]) -> Iterator[None]:
    """Write a checkpoint inside this block; its settings file is saved only if the block succeeds.

    The old settings file is removed first, so a half-written checkpoint is never reused.
    """
    sidecar = checkpoint_sidecar(path)
    previous = sidecar.read_bytes() if sidecar.is_file() else None
    sidecar.unlink(missing_ok=True)
    try:
        yield
    except FileExistsError:  # a protected writer refused, so the old checkpoint is untouched
        if previous is not None:
            sidecar.write_bytes(previous)
        raise
    record = {
        "version": CHECKPOINT_VERSION,
        "size_bytes": Path(path).stat().st_size,
        "settings": dict(settings),
    }
    sidecar.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
