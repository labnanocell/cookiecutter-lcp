# Live Cell Painting Analysis Pipeline

## Overview

This pipeline processes Live Cell Painting (Acridine Orange, GFP/PI ± Hoechst)
data from raw CellProfiler outputs through quality-controlled phenotypic
profiles and single-cell analysis. It follows the `cookiecutter-lcp`
directory structure for reproducibility.

The pipeline notebooks are **marimo notebooks** (plain `.py` files, not
`.ipynb`) — see [Marimo Notebooks](#marimo-notebooks) below for how that
changes the way you run and edit them. Superseded Jupyter versions are kept
under each experiment's `analysis/legacy_ipynb/` for reference, not deleted.

## Pipeline Flow

```
NB00 → NB01 → NB02 → NB03 → NB04 → NB05 → NB06
                       ↑
                  Go/No-Go gate

Optional cell-count review:
NB04 → extras/cell_count_confounder_qc.py → NB03 → NB05 → NB06 → NB07
```

NB03 has protocol-defined, objective pass/fail criteria and is safe to run
headlessly (`pixi run python <path>` — see
[Marimo Notebooks](#marimo-notebooks)). NB04–NB06 involve judgment calls
(interpreting a UMAP, choosing a modelling space, evaluating a cluster) and
are meant to be run interactively (`pixi run marimo edit <path>`), with a
human looking at every figure before moving on — don't treat a headless run
of those notebooks as a substitute for actually reviewing them.

| Step | Notebook | Input | Output | What it does |
|------|----------|-------|--------|-------------|
| 0 | `00_convert_to_parquet.py` | CellProfiler SQLite (ExportToDatabase) or CSVs (ExportToSpreadsheet) in `backend/{EXPERIMENT_ID}/` | `outputs/parquet/*.parquet` (one row per cell), `results/parquet_conversion/provenance_nb00_latest.json` | Convert with CytoTable (one call to `convert_to_parquet`) — see [Convert to Parquet](#convert-to-parquet-nb00) |
| 1 | `01_data_qc.py` | `outputs/parquet/*.parquet` (from `00_convert_to_parquet.py`); optional raw images | `results/data_qc/excluded_sites.csv`, `excluded_cells.parquet`, `site_qc.csv`, `cell_qc.parquet`, DNA-content tables, `figures/data_qc/*.pdf`, `*.png` | Flags only: image QC (blur, saturation per site and channel), single-cell QC with coSMicQC, DNA-content (G1/G2) check; montages and cell crops for review — see [Data QC (NB00)](#data-qc-nb00) |
| 1 of 6 | `01_samples_retrieval.py` | NB00 Parquet files in `outputs/parquet/` (fallback for legacy experiments: SQLite or single-cell CSV in `backend/`); optional NB00 `site_qc.csv` and `cell_qc.parquet` (and the image-quality extra's `excluded_sites.csv`) | `single_cell_profiles_qc.parquet` (+ `Metadata_image_qc`, `Metadata_profile_qc`) | Read/consolidate all discovered plates, label every cell pass/fail from NB00 (and the image-quality extra) and remove the failing cells (checkboxes), select the analysis plate scope, check required-reference coverage, structural sanity checks (SC-01→SC-05) |
| 2 of 6 | `02_aggregate_normalize_featureselect.py` | `single_cell_profiles_qc.parquet` | `per_well_features_selected.parquet` | Filter to NB01's selected plate scope, annotate with platemap, aggregate to well-level, mad_robustize normalization, feature selection (SC-06→SC-10) |
| 3 of 6 | `03_quality_metrics.py` | `per_well_features_selected.parquet` | `results/quality_metrics/*.csv`, `activity.parquet`, `go_nogo.json`, `figures/quality_metrics/*.png` | Activity mAP vs controls, cross-plate replicate mAP, dose trend, Percent Replicating (secondary), Go/No-Go decision (SC-18→SC-22) — runs **before** biological interpretation, so profiling/fingerprints/single-cell analysis only happen on data whose controls already passed |
| 4 of 6 | `04_phenotypic_profiling.py` | `per_well_features_selected.parquet`, NB03 [activity files](#activity-gate) | LDA/PCA/UMAP figures, models, CSVs, `results/activity_gate_nb05.csv` | PCA, UMAP, LDA with leave-one-plate-out CV, Cohen's d, KMeans clustering, uncorrected-vs-Harmony comparison (SC-11→SC-13) |
| 5 of 6 | `05_phenotypic_fingerprints.py` | `per_well_features_selected.parquet`, NB03 [activity files](#activity-gate) | `results/phenotypic_fingerprints/*` (with `tables/activity_gate_nb06.csv`), `figures/phenotypic_fingerprints/*` | Feature taxonomy, per-condition Cohen's d fingerprints, heatmaps/radar plots — dose-optional |
| 6 of 6 | `06_single_cell_analysis.py` | `single_cell_ready.parquet` (NB02 cache), NB03 [activity files](#activity-gate) | SHAP CSVs, classification report, single-cell figures, `results/activity_gate_nb07.csv` | Single-cell PCA/UMAP, HDBSCAN + KMeans clustering, LightGBM + SHAP, Mahalanobis distance (SC-14→SC-17) |

### Project-specific extras

These notebooks live under `analysis/extras/` and are copied separately from
the general NB00–NB06 sequence:

- `extras/image_quality.py` performs raw-image blur, saturation, SNR and focus
  QC when raw microscopy images are available. NB00 now covers blur and
  saturation (from CellProfiler `MeasureImageQuality`, or the same pixel
  metrics as a fallback); use this extra only if you also need its SNR
  thresholds. NB01 applies the exclusion lists of both.
- `extras/cell_count_confounder_qc.py` is opened only when NB04 flags a
  plausible cell-count association. It diagnoses global and within-control
  associations and requires an explicit reviewed decision before saving a
  corrected copy under `profiles/{EXPERIMENT_ID}/cell_count_qc/` and activating
  it in `profiles/{EXPERIMENT_ID}/active_profile_checkpoint.json`. NB03, NB05,
  NB06, NB07 and the recovery notebook then read the copy. Run NB03 again after
  a decision. **Keep** goes back to the NB02 profile, and a later NB02 run makes
  the copy out of date, so the notebooks stop until a new decision is applied.
- `extras/recovery_axis_analysis.py`
computes a geometric "recovery axis" between two named reference states
(e.g. a dormancy baseline and a proliferative/recovered state). It is **not**
part of the required 00→06 sequence — it only applies to datasets built
around that specific two-reference-state design, and gracefully skips itself
if the two reference labels aren't configured. Do not treat it as a required
step for datasets without that biology.

## Go/No-Go Decision Point

**NB03 is the quality gate**, and it now runs right after aggregation —
*before* any biological interpretation — rather than after it. It produces a
Go/No-Go decision based on:

| Check | ID | Critical? | Pass condition |
|-------|----|-----------|----------------|
| Profile integrity | SC-18 | Yes | One finite profile per well with complete metadata |
| Phenotype detectability | SC-22 | Yes | Every positive control is active at one or more doses AND the pseudo-treatment is not active |
| Cross-plate reproducibility | SC-20 | No | Every active condition on 2+ plates has cross-plate replicate mAP with q < 0.05 |
| Dose trend | SC-21 | No | Every treatment with 3+ doses and an active dose: highest dose active AND Spearman correlation of effect size with dose ≥ 0.5 |
| Control Percent Replicating | SC-19 | No | Per plate: negcon PR ≤ 0.10 AND poscon PR > 0.50 |
| PR fraction | PR-25% | No | Per plate: ≥ 25% of treatments pass PR |

The limits of SC-20, SC-21, SC-19 and PR-25% are our own choices; q < 0.05 follows the copairs recipe.
Percent Replicating (PR) is secondary because Live Cell Painting designs often have 3–4 replicates per plate.

A check is PASS, FAIL (critical), WARN (non-critical) or NOT TESTABLE. NOT TESTABLE means the design gives
no evidence (no positive control, one plate, fewer than 3 doses); it is never counted as a pass.

| Decision | When |
|----------|------|
| NO-GO | A critical check fails or is not testable |
| GO WITH CAUTION | Critical checks pass; at least one warning |
| GO | Critical checks pass; no warning (not-testable non-critical checks are named in the rationale) |

**Activity (NB03, Application D).** A *condition* is one treatment at one dose (the treatment alone if
there is no dose). Its replicate wells are ranked against the negative-control wells only (copairs
phenotypic-activity mAP); it is *active* when the FDR-corrected p-value is below 0.05. A condition with
one well cannot be tested. The *pseudo-treatment* is a seeded random half of the negative-control wells
of each plate, tested against the other half. It should not be active. A pass is weak evidence: with 6 or
more control wells a random half is very rarely called active (with 4, in about 1 run in 5, by chance).

## Activity gate

**What.** `03_quality_metrics.py` writes two files to `results/quality_metrics/`:

| File | Holds |
|---|---|
| `activity.parquet` | One row per condition: `condition`, `treatment`, `dose`, `n_wells`, `n_plates`, `mAP`, `q_value`, `active` |
| `go_nogo.json` | The decision, rationale and failed checks, the columns that define a condition, and the SHA-256 of the NB02 profile that NB03 read |

`05_phenotypic_profiling.py`, `06_phenotypic_fingerprints.py` and `07_single_cell_analysis.py` read both
(`hca_pipeline/activity.py`), show the decision, and by default analyse the **active** conditions only.
Negative-control wells are always kept as the reference. Technical QC (Sections 1–5 of `05_`, SC-14 to
SC-16 of `07_`) still uses all wells or cells.

**Reason.** The shape of a profile that is not different from the controls is mostly noise, so comparing,
classifying or clustering it can mislead.

**Assumptions and limits.**

- Filtering to active conditions is a **selection step**. Later statistics on the kept conditions (LDA or
  classifier accuracy, silhouette, clustering, effect sizes) are not independent of it.
- A condition is one treatment at one dose. Time points and cell types are pooled in it.
- Activity is tested on well profiles. A response in a small group of cells can be missed.

Each of the three notebooks has a switch, **Include all conditions**, prints how many conditions were
included and left out, and lists the others with a status:

| Status | Meaning |
|---|---|
| inactive | Tested; q ≥ 0.05 |
| not testable | Fewer than two wells, so there is no mAP. This is not evidence of no effect |
| not in NB03 results | The condition is in this table but NB03 did not test it |
| unknown | The gate is off (next paragraph) |

If the NB03 files are missing, cannot be read, or were made from another NB02 profile (NB02 ran again but
NB03 did not), the gate is **off**: every condition is analysed, a warning is shown and the decision is
reported as unknown. If no condition is active, the notebook says so and stops before the analysis sections.

The gate changes the results of these notebooks. After you rerun NB03 or use the switch, turn on
**Overwrite existing outputs** (see [Overwriting outputs](#overwriting-outputs)).

## Quality Metrics Reference

| Metric | Question | Range | Good signal | Reference |
|--------|----------|-------|-------------|-----------|
| PR (Percent Replicating, secondary) | What fraction of treatments replicate above null? | 0–1 | > 0.25 | Caicedo et al. 2020 [doi:10.1038/s41592-020-0851-3] |
| PM (Percent Matching) | What fraction of profiles match same treatment? | 0–1 | > 0.50 | Caicedo et al. 2020 |
| mAP (Mean Average Precision) | How well can we retrieve replicates from ranking? | 0–1 | > 0.50, FDR-significant | Kalinin et al. 2025 [doi:10.1038/s41467-025-60306-2] |

## Convert to Parquet (NB00)

`00_convert_to_parquet.py` converts raw CellProfiler output in `backend/{EXPERIMENT_ID}/` to Parquet with
[CytoTable](https://github.com/cytomining/CytoTable)'s CellProfiler presets. It changes no raw file.
Later notebooks read only the columns they need, which is fast even for thousands of features.

| CellProfiler module | Files in `backend/{EXPERIMENT_ID}/` (subfolders searched) | Preset | Output in `outputs/parquet/` |
|---|---|---|---|
| ExportToDatabase | `<name>.sqlite` with `Per_Image`, `Per_Cells`, `Per_Cytoplasm`, `Per_Nuclei` | `cellprofiler_sqlite` | `<name>.parquet` |
| ExportToSpreadsheet | a folder with `Image.csv`, `Cells.csv`, `Cytoplasm.csv`, `Nuclei.csv` | `cellprofiler_csv` | `<folder>.parquet` |

Each SQLite file or CSV folder is one CellProfiler run and becomes one Parquet file; runs are converted
separately because `ImageNumber` restarts in every run. If there are SQLite files, CSV files are not used.
`.db`, `.sqlite` and `.sqlite3` files are all accepted; a `.db` file is linked under a `.sqlite` name in a
temporary folder, because CytoTable reads only that extension (the raw file is not changed). A file that
already exists is kept unless **Overwrite existing outputs** is on.

The notebook makes one call, `convert_to_parquet(DB_ROOT, PARQUET_DIR, overwrite=...)` from
`hca_pipeline.cytotable_convert`, which holds the only `cytotable.convert` call.

**Windows:** CytoTable does not run on Windows, because its task runner, Parsl, cannot be imported there
(issue #20). On Windows, `convert_to_parquet` converts with DuckDB instead. DuckDB reads the tables with the
same readers, gives the columns CytoTable's names and order, and runs the same join, so the Parquet file
has the same columns, types and values. A test compares the two on Linux and macOS.

- **Plate name:** the plate column holds the run's name, i.e. the raw file or folder name
  (`250123_142801_Plate_1.sqlite` → `250123_142801_Plate_1`), not CellProfiler's own value, which is
  often the same (`Plate_1`) in every run. `barcode_platemap.csv` must use these names.
- **Merge (optional):** a checkbox stacks all plates into `outputs/parquet/all_plates.parquet`. It keeps
  only the features every plate has and lists the dropped ones; the per-plate files are kept. NB01 and
  the samples-retrieval notebook read the merged table when it exists, otherwise the per-plate files.
- **Join:** the presets are used as they are except for the join. The preset joins keep only the image file
  names (and, for SQLite, well and plate), so they drop plate/well/site, `Image_ImageQuality_*` and
  `Image_PathName_*`, which data QC needs. The replacement joins keep every image column, with the presets'
  rule: a cell is kept when its cytoplasm object has a parent cell, a parent nucleus and an image.
- **Column names** are CytoTable's. For CSV input, `ImageQuality_*` is renamed to `Image_ImageQuality_*`
  (CytoTable does not prefix columns that already start with "Image"), so both presets give the names
  data QC reads.
- **Tested:** `tests/test_cytotable_convert.py`: the SQLite output equals the pandas reader; the CSV output
  of the same run has the same cells and values; plates in separate folders stay separate; small chunks
  neither drop nor duplicate cells.
- **Environment:** CytoTable 1.x needs DuckDB below 2 (`pixi.toml` pins `duckdb<2`).

**Outputs:** `outputs/parquet/<name>.parquet`; `results/parquet_conversion/provenance_nb00_latest.json`.

## Data QC (NB01)

`01_data_qc.py` runs on the Parquet files from `00_convert_to_parquet.py` (not on the raw files). It
**flags** problems and writes QC tables; the samples-retrieval notebook labels every cell and removes the failures.
Nothing in `backend/` is changed.

| Check | Unit | Features | Rule (defaults) | Source |
|---|---|---|---|---|
| Blur | site × channel | `Image_ImageQuality_PowerLogLogSlope_<ch>` (fallback: `log10` Laplacian variance from raw pixels) | robust z (per plate) < −5 | Panc1-hPSC pilot QC |
| Saturation | site × channel | `Image_ImageQuality_PercentMaximal_<ch>`, `Image_ImageQuality_MaxIntensity_<ch>` | > 1 % of pixels at the ceiling (MaxIntensity ≥ 0.99) | Panc1-hPSC pilot QC |
| `under_segmented_nuclei` | cell | `Nuclei_Intensity_MassDisplacement_<DNA>`, `Nuclei_Intensity_IntegratedIntensity_<DNA>` | z > +0.05 **and** z > +1.5 | coSMicQC paper / Panc1 |
| `poorly_segmented_nuclei` | cell | `Nuclei_AreaShape_Solidity` | z < −1.6 | coSMicQC paper / Panc1 |
| `under_segmented_cells` | cell | `Cells_Intensity_IntegratedIntensity_<DNA>` | z > +0.5 | coSMicQC paper / Panc1 |
| DNA content | plate, well, cell | `Nuclei_Intensity_IntegratedIntensity_<DNA>` | G2/M peak at 1.6–2.5× G1; descriptive only | Panc1-hPSC pilot QC |

- **coSMicQC z-scores are per plate** (`cosmicqc.analyze.label_outliers` is
  called once per plate, on cells with finite QC features).
- **`<DNA>` channel:** Hoechst if the experiment has it, else `AOGFP`.
  Acridine orange green also stains RNA, so with `AOGFP` the DNA-content
  check is a proxy; NB00 says so in its output.
- **Known trade-off:** `under_segmented_cells` (+0.5 SD of cell DNA) also
  flags healthy G2/M cells. NB00 reports the flag rate per DNA-content group
  and warns above 25 %. Turn the condition off under *Advanced settings* if
  the crops show normal dividing cells.
- **Treatment check:** NB00 compares fail rates of each treatment with the
  negative controls on the same plate. A treatment with ≥ 2× the control rate
  may have a real phenotype that coSMicQC reads as an error.

**CellProfiler requirement.** The image-QC features come from the
`MeasureImageQuality` module (module 2 of `pipelines/templates/analysis.cppipe`:
blur, saturation and intensity for all loaded images, before `FlagImage`).
Experiments processed with an older copy of the pipeline lack these columns.
NB00 then falls back to raw-pixel metrics if the raw image folder is set, or
skips image QC with a warning.

**Outputs** (`analysis/{EXPERIMENT_ID}/results/data_qc/`):

| File | Rows | Read by |
|---|---|---|
| `excluded_sites.csv` | sites failing image QC (Plate/Well/Site + reason) | NB01 |
| `excluded_cells.parquet` | cells failing profile QC (Plate/Well/Site/ImageNumber/Cells object number + reason) | NB01 (checkbox, on by default) |
| `site_qc.csv`, `cell_qc.parquet` | every site / cell with all flags | review |
| `dna_content_peaks.csv`, `dna_content_per_well.csv` | G1/G2 peaks per plate; cell-cycle fractions per well | review |
| `provenance_nb00_latest.json` | schema-v2 provenance | audit |

**Figures** (`analysis/{EXPERIMENT_ID}/figures/data_qc/`) follow the `publication-figures` skill. The
drawing code is in `hca_pipeline/data_qc_figures.py`; the style and export helper is
`hca_pipeline/pubfig.py`. Each figure is saved three ways: `<name>.pdf` and `<name>.png` at paper size
(no title; the caption carries the finding) and `<name>_explained.png` with a plain-language headline and
how-to-read line, as shown in the notebook. Compared images share one brightness scale, pixels at the
detector ceiling are magenta, and scale bars appear when the pixel size is set under Advanced settings.
A figure that changes never destroys the earlier file (see [Overwriting outputs](#overwriting-outputs)).

**QC labels on every cell.** NB01 adds two columns to `single_cell_profiles_qc.parquet`
(and the CSV copy). Both are `pass`, `fail` or `not assessed` (that QC was not run):

| Column | `fail` when | Set from |
|---|---|---|
| `Metadata_image_qc` | the cell's site is blurred or saturated in any channel | `site_qc.csv` (and `image_quality/excluded_sites.csv`, if present) |
| `Metadata_profile_qc` | coSMicQC flags the cell (under- or poorly segmented) | `cell_qc.parquet` |

NB01 has one checkbox per label (both on by default) that removes the `fail` cells. With a box
off, those cells stay in the table, labelled `fail`. A reason column is in the NB00 tables
(`Metadata_image_qc_reason`, `Metadata_profile_qc_reason`).

## Marimo Notebooks

Create the per-experiment workspace before opening a notebook:

```bash
pixi run new-experiment <EXPERIMENT_ID>
```

This safely copies every `.py` template into
`workspace/analysis/<EXPERIMENT_ID>/analysis/`, creates the associated working
directories, and refuses to overwrite an existing analysis. Place CellProfiler
outputs under `workspace/backend/<EXPERIMENT_ID>/` afterward.

Every notebook is a plain Python file (`app = marimo.App()`, one function per
cell), not a `.ipynb`. This matters for how you work with them:

- **Edit interactively:** `pixi run marimo edit workspace/analysis/<EXPERIMENT_ID>/analysis/01_samples_retrieval.py`
  opens the reactive editor in your browser. Widgets you see at the top of
  each notebook (experiment picker, thresholds, checkboxes) are `mo.ui`
  elements — change one and every cell that depends on it re-runs
  automatically.
- **Run headlessly / as a script:** `pixi run python workspace/analysis/<EXPERIMENT_ID>/analysis/01_samples_retrieval.py`
  executes every cell in dependency order with no browser attached. Every
  `mo.ui` widget falls back to its default `value`, so a plain script run is
  fully deterministic — this is what CI or a "just run the whole pipeline"
  workflow should use.
- **Validate a notebook's structure** (catches unresolved names, duplicate
  variable definitions, etc. — cheaper than a full run): `pixi run marimo check --strict <path>`.
- **No `globals()`-based "resume from wherever the kernel happens to be"
  tricks.** Marimo forbids redefining the same variable across cells, and a
  full script run always executes the whole graph — so notebooks use plain,
  explicit read-cache-or-compute cells for expensive steps (e.g. NB02's
  per-stage checkpoint parquets) instead.
- **One gotcha worth knowing if you edit these notebooks:** a variable name
  starting with `_` is treated by marimo as private to its own cell (the
  convention loop/scratch variables should use). If a name needs to be read
  by a *different* cell, it must not start with `_`, or `marimo check --fix`
  will silently drop it from that cell's exports.

### Overwriting outputs

**Overwrite existing outputs** is a checkbox in the notebooks (saved as
`overwrite_existing_outputs` in `experiment_config.json`, off by default). For the
result tables and saved models written by the `io.py` writers:

| Setting | What a rerun does to an existing table or saved model |
|---|---|
| on | always writes the new file |
| off, same content | keeps the file and reports `unchanged` |
| off, different content | keeps the file and stops with an error that names it |

"Same content" means, for tables, the same columns, column order, types and values, in the
same row order; for PNG figures the same pixels; for other files the same bytes. The small summary tables (`write_summary_table_protected`) also treat very small
float differences (`np.allclose` defaults) as the same. After you change a setting or the
input data, turn the checkbox on, or move the old results first. With the checkbox off,
the check writes a temporary copy next to the file, so it needs free disk space.

Figures do not stop a notebook, so you can change a plot setting and run again. With the
checkbox off, a figure that differs is saved and the earlier file is moved to a `previous/`
folder next to it, with the time in its name. Delete that folder when you do not need it.
If a table next to a new figure then stops the notebook, the table is still the old one.

The rule does not cover every file. Provenance files are kept without any comparison, so
they can be older than the results. Some figures are always written again. NB00 keeps an existing converted Parquet file. NB02 has its own rule for
its checkpoints (below).

### NB02 checkpoints

NB02 saves the result of each expensive step and, next to it, a `<name>.settings.json`
file with the settings and the file hashes (SHA-256) that produced it. With **Reuse
on-disk checkpoints** on, a checkpoint is reused only when these are unchanged.
Otherwise NB02 computes the step again and prints the reason.

| Checkpoint | Computed again when one of these changes |
|---|---|
| `single_cell_annotated` | the input file, the included plates, the plate column, a platemap layout |
| `single_cell_ready` | all of the above, and the manual well exclusions |
| `per_well_aggregated` | all of the above, and the well, control-type, treatment, dose or time column |
| `per_well_normalized` | all of the above, and the negative-control values, the normalization control, and the missing-value, MAD and magnitude thresholds |
| `per_well_features_selected` | all of the above, and the feature-selection operations |

NB02 saves the normalization control, the manual well exclusions and its thresholds in
`experiment_config.json` and fills them in again in the next session, so an excluded well
stays excluded until you delete its line.

NB07 and `recovery_axis_analysis.py` check `single_cell_ready.parquet` against its settings
file. They stop and name the change if NB02 has to be run again.

- A missing or unreadable settings file, or a checkpoint whose size changed after it was
  written, also means: compute again. A run that stops while it writes a file leaves no
  settings file for it.
- QC options of earlier notebooks act through the input file: if they change it, every
  checkpoint is computed again.
- NB02 does **not save the well exclusions, the normalization control or the
  thresholds** between sessions. Enter them again in a new session. Otherwise NB02
  computes the checkpoints with the default values, so excluded wells come back.
- Changes to the pipeline code or to library versions are not detected. After an update,
  turn **Reuse on-disk checkpoints** off for one run.
- `per_well_features_selected.parquet` is also a result table: when the new content
  differs, it is replaced only as the overwrite rule above allows (or when its set of
  plates changes). The other checkpoints, including `single_cell_ready.parquet`, are
  replaced without asking. If NB02 stops on a protected table, they are already new while
  the final profile and summary tables are still old. Turn the checkbox on and run NB02
  again before you run later notebooks.

### Saving an HTML + PDF analysis record

Every pipeline notebook ends with one **"Save report (HTML + PDF)"** control.
It captures the outputs and widget state currently rendered in the browser;
it does not execute notebook cells or start a second kernel. One click writes
a timestamp-matched pair under `analysis/{EXPERIMENT_ID}/reports/`:

```text
04_phenotypic_profiling_20260814T153000Z.html
04_phenotypic_profiling_20260814T153000Z.pdf
```

The HTML is the complete session record. The PDF is printed from that exact
HTML file, with page numbers and print CSS that opens disclosure sections,
removes scroll/max-height clipping, wraps long lines and fits tables/images to
the page. Interactive controls are necessarily static in PDF but remain
represented in HTML.

`pixi run export-report <notebook.py> -o <report.pdf>` remains available as a
legacy/headless option. Unlike the in-notebook control, the CLI deliberately
executes the notebook in a fresh process and should only be used when a clean
reproducible rerun is desired.

### New content style: explain-the-why + basic/advanced options

Starting with NB04's batch-correction section (Harmony vs. ComBat), **new**
algorithmic sections should follow the shape below. This is *not* a
retroactive rewrite — existing sections keep their current (leaner) style
until a deliberate later pass updates the whole pipeline to match; only new
work should use it from here on.

**1. Explain more, and say why — including the assumptions.**
Every markdown cell introducing a new algorithmic choice should cover:

- **What** it does, in one or two plain-language sentences.
- **Reason:** why this approach (or these alternatives) exist here
  specifically — the problem being solved, and the tradeoff each
  alternative makes. Cite the paper/benchmark behind a claim rather than
  just asserting it.
- **Assumptions:** state them explicitly (as bullets, if there's more than
  one) so a future reader can tell *when the assumption breaks* and the
  method stops being appropriate — not just that the method exists.

See `04_phenotypic_profiling.py`'s "Section 5" markdown cell for the
worked example: it explains Harmony vs. ComBat, each one's
**Assumption:**, and the assumption both share (plate is a valid batch
proxy; treatment and plate aren't confounded with each other).

**2. Split options into basic (visible) and advanced (accordion).**
Not every knob deserves equal visibility. A choice made *every run* (which
method, which spaces to compare) stays a plain, always-visible `mo.ui`
widget. A tuning knob that only matters in an edge case — one most runs
should leave at its default — goes inside `mo.accordion({...})`, collapsed
by default:

```python
@app.cell
def _(mo):
    advanced_a_input = mo.ui.checkbox(value=True, label="...")
    advanced_b_input = mo.ui.checkbox(value=True, label="...")
    mo.accordion(
        {
            "Advanced: <method> parameters (only used if '<method>' is selected above)": mo.vstack(
                [advanced_a_input, advanced_b_input]
            ),
        }
    )
    return advanced_a_input, advanced_b_input
```

Widgets inside the accordion work exactly as normal — `mo.accordion` only
changes how they're *displayed* (collapsed by default), not how marimo
wires their `.value` to other cells. Give the accordion label enough
context to say what it's for and when it matters (the "only used if X is
selected above" phrasing above is deliberate).

**Applied so far:** NB04 Section 5 (Harmony vs. ComBat batch correction;
ComBat's `mean_only`/`par_prior` are the accordion's advanced options).
Apply this to new sections/notebooks as they're written — retrofitting
existing sections is a separate, deliberate pass, not something to do
opportunistically while passing through for an unrelated change.

## Experiment Configuration

Dataset-agnostic settings (control-type vocabulary, resolved column names,
plate format, imaging channels, whether a dose or time axis is present) live
in one file per experiment:

```
workspace/metadata/{EXPERIMENT_ID}/experiment_config.json
```

NB01's config wizard creates/updates this file; every later notebook loads
it via `ExperimentConfig.load(repo_root, experiment_id)` and calls
`CONFIG.resolve_columns(df)` after loading its input data, so column names
are auto-detected against what's actually present rather than hardcoded.
Control vocabulary (`negcon_values`/`poscon_values`/`trt_values`) is a
**list** per role, not a single literal — different platemap conventions use
different labels for the same role.

NB01 also owns the **analysis plate scope**. Its plate selector writes
`included_plates`, `excluded_plate_reasons`, `required_reference_treatments`,
and `analysis_mode` to the experiment config. An empty `included_plates` list
remains backward-compatible and means “use every discovered plate.” NB01's
single-cell parquet deliberately retains every plate, preserving the raw
analytical asset; NB02 applies the scope before annotation and aggregation,
and computes its checkpoints again when the selection changes. This makes it possible to inspect one or two early plates—or
temporarily exclude a plate with a missing control—without deleting data.

Use `analysis_mode: "preliminary"` for incomplete acquisitions. NB03 still
runs the objective QC checks, but labels its reported decision as preliminary
so an early GO/NO-GO result cannot be mistaken for the final experiment-level
decision. Switch to `"final"` and include all intended plates for the final
run.

`has_dose_axis`/`has_time_axis` are derived automatically: a notebook that
depends on a dose or time axis checks these flags and skips (with a clear
message) rather than assuming every dataset has that dimension.

`image_root` follows the same optional-field pattern: it's `None` unless set
via NB01's config wizard, in which case it should point at the experiment's
raw-image directory relative to the repo root (e.g.
`images/{EXPERIMENT_ID}/images`). `extras/image_quality.py` self-skips with a
clear message when it's unset, and NB01 only applies an image-QC exclusion
list when `extras/image_quality.py` has actually produced one.

## Shared Pipeline Library

`workspace/hca_pipeline/` is a Python package (not a single flat
file) imported by every notebook:

| Module | What it holds |
|--------|---------------|
| `config.py` | `ExperimentConfig`, plate-format table, `validate_configuration`, `find_column` |
| `io.py` | Repo-root discovery, protected parquet/CSV/table writers (see *Overwriting outputs*), checkpoint resume helpers |
| `checkpoints.py` | Which settings and inputs make an NB02 checkpoint stale (see *NB02 checkpoints*) |
| `metadata.py` | Core metadata normalization, platemap reading/annotation, manual well exclusions |
| `feature_select.py` | Feature-column detection, pycytominer `feature_select` wrapper |
| `normalize.py` | Missingness filtering/imputation, per-plate `mad_robustize` normalization |
| `taxonomy.py` | Canonical CellProfiler feature-family/compartment/channel/biological-signature classifier (channels/prefixes are parameters, not hardcoded) |
| `stats.py` | Cohen's d, PERMANOVA/PERMDISP, fingerprint-matrix aggregation |
| `metrics_qc.py` | From-scratch and `copairs`-based PR/PM/mAP, the Go/No-Go dashboard |
| `activity.py` | The [activity gate](#activity-gate): files written by NB03 and read by NB05–NB07 |
| `modelling.py` | Reusable PCA/UMAP/LDA/KMeans "run one modelling space" runner, balanced sampling |
| `single_cell.py` | Mahalanobis within-well outlier QC, single-cell feature curation, HDBSCAN helpers, LightGBM+SHAP classifier |
| `plotting.py` | Generic heatmap/radar/scatter plotting helpers |
| `image_qc.py` | Per-image quality-control toolkit — scan/aggregate/threshold raw microscopy images, used by `extras/image_quality.py` |
| `cell_count_qc.py` | Conservative cell-count evidence gate, audited well filtering and control-based residualization used by the optional advanced extra |
| `schema.py` | Parquet schema consistency checks (duplicate-column detection, cross-file comparison) — see "Cross-experiment schema consistency" below |
| `report_export.py` | Live browser snapshot → timestamp-matched HTML/PDF analysis record, plus the legacy headless PDF CLI |
| `provenance.py` | Shared schema-v2 provenance records, dependency/output hashes and validation |

Import from the specific submodule you need
(`from hca_pipeline.config import ExperimentConfig`), or from the top-level
package for the most commonly used names.

## Cross-experiment schema consistency (DuckDB-readiness)

Every notebook writes Parquet checkpoints, and the eventual goal is to
compare/query many students' experiments together (e.g. with DuckDB's
`read_parquet('workspace/analysis/*/outputs/*.parquet')` over many
experiment folders at once). That only works if the files actually share a
schema — or at least don't contain columns that look like the *same* thing
under different names.

**Which checkpoint to compare on:** use `per_well_aggregated.parquet`
(`workspace/profiles/{EXPERIMENT_ID}/outputs/cache/`) for cross-student
comparison, not `per_well_features_selected.parquet`. Feature *selection*
(NB02) legitimately keeps a different subset of columns per experiment —
different channels, different CellProfiler modules run, different
variance/quality-filtering outcomes — so the selected-features file is
*expected* to have a different schema per student. The pre-selection
aggregated profile is the least likely to have already diverged.

**Two different checks, on purpose** (`hca_pipeline.schema`):

- `find_duplicate_like_columns` / `validate_checkpoint` — structural
  hygiene that should hold for *every* file, unconditionally: no column
  should look like a merge/duplicate artifact (`Metadata_Plate.1`,
  `Foo_x`/`Foo_y`, ...). This is exactly the bug `dedupe_meta` fixes (see
  below) — `validate_checkpoint` is the test that would have caught it
  before it reached a downstream notebook.
- `compare_schemas` — a wide column × file dtype comparison across several
  files at once, for judging whether *feature* differences between
  students are expected drift or an actual problem.

Run it from the CLI: `pixi run schema-check <file1.parquet> <file2.parquet> ...`
(add `--compare` for the wide comparison instead of per-file validation).

**Where the duplicate-column bug actually came from:** some CellProfiler
exports horizontally merge per-compartment (Nuclei/Cytoplasm/Cells) tables
without dropping each one's own copy of Plate/Well/Site/QCFlag — pandas
silently re-labels the repeats as `Metadata_Plate.1`, `Metadata_Plate.2`,
... on read to keep column names unique, and without cleanup they ride
along into every downstream file. `hca_pipeline.metadata.dedupe_meta` is
called right after NB01 reads a raw single-cell CSV, before anything is
saved, so this never reaches `single_cell_profiles_qc.parquet` in the first
place — the fix belongs at the point of ingestion, not scattered across
every consumer. Since this is a property of the *raw data a student
provides* (not something this pipeline's own code introduces), expect it to
recur across different students' submissions in different amounts; run
`validate_checkpoint` on a new student's checkpoint before trusting it.

## Directory Structure

```
<repo_root>/
├── pixi.toml                          # environment definition
├── workspace/
│   ├── pipelines/
│   │   └── hca_pipeline/              # shared package (imported by all notebooks)
│   ├── metadata/{EXPERIMENT_ID}/
│   │   ├── barcode_platemap.csv
│   │   ├── platemap/
│   │   └── experiment_config.json     # dataset-agnostic config, created by NB01
│   ├── backend/{EXPERIMENT_ID}/       # legacy single-cell CSV / SQLite databases (NB01 input)
│   ├── images/{EXPERIMENT_ID}/        # raw microscopy images (image-quality extra input, if configured)
│   ├── analysis/{EXPERIMENT_ID}/
│   │   ├── analysis/                  # the marimo notebooks themselves
│   │   │   ├── 00_...py → 06_...py   # general pipeline (00 = data QC)
│   │   │   ├── extras/                # project-specific optional notebooks
│   │   │   │   ├── image_quality.py
│   │   │   │   ├── cell_count_confounder_qc.py
│   │   │   │   └── recovery_axis_analysis.py
│   │   │   └── legacy_ipynb/          # superseded Jupyter versions, kept for reference
│   │   ├── outputs/                   # NB01 output (single_cell_profiles_qc.parquet)
│   │   │   └── parquet/               # NB00: raw CellProfiler output as Parquet (read by data QC)
│   │   ├── results/
│   │   │   ├── parquet_conversion/    # NB00 (provenance)
│   │   │   ├── data_qc/               # NB00 (exclusion lists read by NB01)
│   │   │   ├── image_quality/         # optional image-quality extra
│   │   │   ├── cv_summary.csv         # NB02
│   │   │   ├── quality_metrics/       # NB03 (with activity.parquet, go_nogo.json)
│   │   │   ├── lda_*.csv              # NB04
│   │   │   ├── phenotypic_fingerprints/ # NB05
│   │   │   └── recovery_axis/         # optional recovery-axis extra
│   │   ├── figures/
│   │   │   ├── data_qc/               # NB00
│   │   │   ├── image_quality/         # optional image-quality extra
│   │   │   ├── sample_retrieval/      # NB01
│   │   │   ├── aggregation/           # NB02
│   │   │   ├── quality_metrics/       # NB03
│   │   │   ├── phenotypic_profiling/  # NB04
│   │   │   ├── phenotypic_fingerprints/ # NB05
│   │   │   ├── single_cell/           # NB06
│   │   │   └── recovery_axis/         # optional recovery-axis extra
│   │   └── reports/                   # timestamp-matched live-session HTML + PDF records
│   ├── profiles/{EXPERIMENT_ID}/
│   │   ├── outputs/
│   │   │   ├── per_well_features_selected.parquet  # NB02 → NB03/NB04/NB05
│   │   │   ├── single_cell_ready.parquet            # NB02 → NB06/recovery-axis extra
│   │   │   └── cache/                 # NB02's internal per-stage checkpoints (+ .settings.json)
│   └── models/{EXPERIMENT_ID}/outputs/ # NB04 models (.pkl)
```

## Provenance and reference tests

Every core notebook writes a schema-v2 provenance JSON with consistent
`pipeline`, `configuration`, `dataset`, `dependencies`, `version_control`,
`environment`, `outputs`, and `analysis` blocks. Declared dependencies and
outputs include existence, size, SHA-256 and source-notebook information.

Run `pixi run test-pipeline` after changing shared statistics, provenance, or
plotting utilities. The lightweight reference suite checks Cohen's d,
permutation PERMANOVA/PERMDISP, phenotypic-consistency mAP, provenance hashes,
and categorical palettes.

## Control Type Vocabulary

| Label | Meaning | Example |
|-------|---------|---------|
| `con` | Untreated negative control | Non-treated cells |
| `negcon` | Vehicle/matched negative control | Lactose (sugar vehicle) |
| `poscon` | Positive control (strong phenotype) | Amiodarone |
| `trt` | Treatment | NPPS, Bafilomicin, etc. |

Both `con` and `negcon` are treated as negative controls for quality metrics.
These are **defaults**, not fixed literals — each experiment's actual
vocabulary (which labels mean negcon/poscon/trt for *this* platemap) lives in
`experiment_config.json` and is editable via NB01's config wizard.

NB03 validates positive controls and each candidate negative-control treatment
explicitly. If candidate negative controls do not behave as one baseline, the
user can select the valid treatment(s) as the active reference. The decision is
saved to `workspace/metadata/{EXPERIMENT_ID}/control_reference_selection.json`;
excluded candidates remain in the data for diagnosis instead of being silently
deleted. NB04 and NB05 reuse that exact reference. To renormalize the profiles
after changing the reference, rerun NB02 with checkpoint reuse disabled.

## Training Curriculum

Before running the pipeline, complete the training sessions:

| Session | Topic | Tier |
|---------|-------|------|
| 01 | Python environment setup | Tier 0 |
| 02 | Pandas basics | Tier 1a |
| 03 | Metadata and platemap handling | Tier 1b |
| 04 | Feature inspection | Tier 1c |
| 05 | Normalization | Tier 2a |
| 06 | Aggregation | Tier 2b |
| 07 | PCA and visualization | Tier 3a |
| 08 | LDA and clustering | Tier 3b/4a |
| 09 | SHAP and Mahalanobis distance | Tier 4b/5 |
| 10 | Quality metrics concepts (PR, mAP, copairs) | Tier 5 |

Sessions 01–09 use relative paths (`Path("data")`). The pipeline uses
`find_repo_root()` for absolute paths. Session 09 includes a bridge note
explaining the transition.

## Environment

All dependencies are pinned in `pixi.toml`:

```toml
[dependencies]
python = ">=3.11,<3.13"
ipykernel = ">=6.0"
pandas = ">=2.0"
numpy = ">=1.24"
matplotlib = ">=3.7"
seaborn = ">=0.12"
scikit-learn = ">=1.3"
pycytominer = ">=0.3"
umap-learn = ">=0.5"
joblib = ">=1.3"
lightgbm = ">=4.0"
shap = ">=0.44"
scipy = ">=1.11"
ipywidgets = ">=8.0"
jupyterlab = ">=4.0"
nbformat = ">=5.9"
pillow = ">=10.0"
tifffile = ">=2026.7.14,<2027"
harmonypy = ">=2.0.0,<3"
hdbscan = ">=0.8.44,<0.9"
marimo = ">=0.23"

[pypi-dependencies]
copairs = ">=0.5"
```

`jupyterlab`/`ipykernel`/`nbformat` remain because the `legacy_ipynb/`
reference notebooks are still openable if you want to compare against the
pre-marimo version of a given step; they aren't required to run the current
pipeline.

Install with: `pixi install`, then install the browser runtime used for PDF
reports with `pixi run install-browser`, and verify imports with
`pixi run check`. Edit or run a notebook with
`pixi run marimo edit <path>` / `pixi run python <path>` (see
[Marimo Notebooks](#marimo-notebooks) above).

Harmony 2.x does not publish Windows wheels, so Pixi builds it from source on
that platform. Install the Visual Studio C++ workload with ClangCL and run
`scripts\\install_windows.bat`; the wrapper selects the CMake generator and
toolset known to work for this project. Subsequent Git Bash commands should use
`bash scripts/pixi_windows.sh ...`, because `pixi run` may synchronize the
environment and rebuild Harmony before starting the requested command.
