# 🔬 Scientific Project Scaffold — Reproducible Research Template (NanoCell)

This repository provides a **structured and reproducible foundation** for scientific projects (MSc, PhD, or independent research).
It is designed as an **umbrella repository**, grouping experiments, metadata, and analyses in a consistent layout.

> 🔬 This template reflects the organizational, analytical, and reproducibility practices of the NanoCell Interactions Lab (UNICAMP).

---

## 💡 Why a single umbrella repository?

- Keeps your **entire research history** (metadata, pipelines, notebooks, analyses) in one place.
- Enables **comparison between experiments** and consistent reuse of tools.
- Supports **FAIR and reproducible research** — lightweight data and code are versioned; heavy data are stored externally.

> 📘 The repository name should be **general**, not experiment-specific.

Examples:
- `hca-nanotoxicology`
- `bioinfo-transcriptomics`
- `cp-senescence-multi-cell`

If using multiple cell lines, use underscores (e.g., `Huh7_Caco2`). Avoid spaces and special characters.

---

## 📂 Repository layout

Each experiment is stored in a folder named:

`YYYY_MM_DD_CellLine_Perturbation_Time`

Example:
`2025_05_09_Huh7_NPPS_24h`

```
<repo_root>/
├─ images/
│  └─ <experiment>/
│     ├─ images/         # raw microscopy images
│     └─ illum/          # illumination correction (optional)
├─ workspace/
│  ├─ metadata/
│  │  ├─ templates/               # generic barcode_platemap/platemap starting point
│  │  └─ <experiment>/            # copied from templates/, filled in
│  ├─ load_data_csv/<experiment>/
│  ├─ pipelines/
│  │  ├─ templates/               # generic assaydev/analysis .cppipe starting point
│  │  └─ <experiment>/            # this experiment's adapted .cppipe files
│  ├─ hca_pipeline/                # shared, assay-agnostic Python package (vendored, not per-experiment)
│  ├─ assaydev/<experiment>/outlines_qc/
│  ├─ segmentation/
│  │  └─ cellpose/
│  │     ├─ model/                # pretrained, consumable-as-is segmentation models
│  │     ├─ training/             # training data / reference
│  │     └─ objects/<experiment>/ # per-experiment segmentation outputs
│  ├─ analysis/
│  │  ├─ templates/               # generic notebook starting point
│  │  └─ <experiment>/analysis/   # this experiment's notebook copies + results/figures
│  ├─ profiles/<experiment>/
│  ├─ backend/<experiment>/
│  └─ models/<experiment>/        # trained ML analysis models (PCA/UMAP/LDA/etc.)
└─ workspace_dl/
   └─ <experiment>/notebooks/
```

> The `templates/` subfolders are permanent library assets, not one-off
> examples — copy from them into a new `<experiment>/` folder every time you
> start a new experiment, then adapt as needed. `hca_pipeline/` and
> `segmentation/cellpose/model|training/` hold things that are used as-is
> (shared code, pretrained models) and are never per-experiment.

---

## 🧪 Computational environment (NanoCell standard)

This template uses **Pixi** to manage a reproducible computational environment for HCI/HCA data analysis.

The standard NanoCell environment, `hca-analysis`, is designed for:

- notebooks (marimo — the analysis notebooks under `workspace/analysis/`; JupyterLab is also available for any legacy `.ipynb`)
- tabular profile analysis
- quality control (QC)
- pycytominer workflows
- copairs / mAP analysis
- classical machine learning
- visualization and statistics

Core files:

```
pixi.toml   # environment recipe
pixi.lock   # exact resolved versions
.pixi/      # local environment (not versioned)
```

### CellProfiler on Windows

Prefer the official stable CellProfiler installer for Windows. It provides
precompiled components and normally **does not require** a C/C++ compiler.

If installing from source, or if `pip` cannot find a binary package and tries
to compile a dependency, open **Visual Studio Installer**, select the **Desktop
development with C++** workload, and confirm these individual components:

- **MSVC Build Tools for x64/x86** (latest stable release);
- **Windows 11 SDK, 10.0.26100 series**. The servicing revision shown by the
  installer may be `10.0.26100.8249` or a newer revision in the same series.

The full Visual Studio IDE is not required. Free disk space before starting:
depending on existing components and the selected options, the download and
installation may use approximately **10–20 GB**.

After CellProfiler has been installed, opened, and tested successfully, the
build tools can be removed through **Visual Studio Installer** (`Modify` to
remove the workload or `More > Uninstall`). The already compiled CellProfiler
installation will normally continue to work. However, the tools must be
reinstalled to rebuild, repair, or update a source-based installation, so
keeping them avoids future work when disk space permits. Do not remove the
**Microsoft Visual C++ Redistributable**, which may be required at runtime.

References: [CellProfiler](https://github.com/CellProfiler/CellProfiler) and
[Microsoft C++ Build Tools](https://learn.microsoft.com/cpp/overview/acquire-msvc).

### Harmony on Windows

Check your version with `pixi --version`. Use Pixi **0.85 or later**.
To update an older version, run `pixi self-update`.

On Windows, installation builds `harmonypy` 2.x from source. In Visual Studio
Installer, install **Desktop development with C++** and select both components:

- **C++ Clang Compiler for Windows**
- **MSBuild support for LLVM (clang-cl) toolset**

From the project root, run in Command Prompt:

```bat
scripts\install_windows.bat
```

The installer detects Visual Studio/Build Tools 2022 or 2026 and prints
`Using Visual Studio … with ClangCL`. With the project's lockfile, the final
two lines should be `harmonypy 2.1.0` and `inmoose imported`.

> **For everyday commands in Command Prompt, use `scripts\pixi_windows.bat` in place of `pixi`.**
> In Git Bash, use `bash scripts/pixi_windows.sh`.
> Even `pixi run` can synchronize the environment and rebuild Harmony.

```bash
# Git Bash
bash scripts/pixi_windows.sh run marimo edit workspace/analysis/$EXP/analysis/00_convert_to_parquet.py
```

```bat
rem Command Prompt
scripts\pixi_windows.bat run marimo edit workspace\analysis\%EXP%\analysis\00_convert_to_parquet.py
```

#### Common issues

| Error | Fix |
| --- | --- |
| `failed to fetch conda-pypi mapping` | Check your network connection and try again. Keep `conda-pypi-map` enabled. |
| `botocore` and `python-dateutil` conflict | If your Pixi version is older than 0.85, run `pixi self-update`. |
| `ClangCL is not installed` | Install both Clang components listed above. |
| `installation is incomplete` or `could not find any instance of Visual Studio` | In Visual Studio Installer, choose **Continue** or **More → Repair**. |
| `Does not match the generator used previously` | Delete the old `C:\tmp\harmonypy-build` directory and run the installer again. |
| `download failed!` when fetching Armadillo | Retry the download. If the network blocks SourceForge, follow the steps below. |

With `armadillo-14.2.2.tar.xz` available locally, extract it to `C:\deps`
and run the installer from the same Command Prompt:

```bat
mkdir C:\deps
tar -xf armadillo-14.2.2.tar.xz -C C:\deps
set "CMAKE_ARGS=-DFETCHCONTENT_SOURCE_DIR_ARMADILLO=C:/deps/armadillo-14.2.2"
scripts\install_windows.bat
```

### Updating an older project

1. Create a new project with `pixi exec cruft create https://github.com/labnanocell/cookiecutter-lcp`.
2. Under `workspace/`, copy each experiment's folders to the same paths in the new project: `metadata/{EXP}/`, `backend/{EXP}/`, `images/{EXP}/`, `pipelines/{EXP}/`, `analysis/{EXP}/`, `profiles/{EXP}/`, and `models/{EXP}/`. Keep the originals during migration.
3. Use the new project's `hca_pipeline/`, `templates/` directories, `scripts/`, and `pixi.*` files.
4. For experiments still awaiting analysis, use the new notebooks from `workspace/analysis/templates/` in the experiment's analysis folder and start with NB00 (`00_convert_to_parquet.py`).
5. Delete the old project only after checking the copied files and results in the new project.

### Usage

Install environment:

```bash
pixi install
pixi run install-browser  # installs Chromium for PDF report export
pixi run check
```

Edit a notebook (marimo, reactive editor in the browser):

```bash
pixi run marimo edit workspace/analysis/<EXPERIMENT_ID>/analysis/01_samples_retrieval.py
```

Run a notebook headlessly (deterministic, e.g. for CI or a full pipeline run):

```bash
pixi run python workspace/analysis/<EXPERIMENT_ID>/analysis/01_samples_retrieval.py
```

Start JupyterLab (only needed for legacy `.ipynb` files, if any remain):

```bash
pixi run lab
```

Check the environment again when needed:

```bash
pixi run check
```

### Best practices

- **Never commit `.pixi/`**
- **Always version `pixi.toml` and `pixi.lock`**
- **Do not update the main environment casually**

> ⚠️ Always test updates in a separate branch before modifying the main environment.

---

## ⚙️ Cookiecutter prompts

When creating the project:

- **Required fields:** used for naming
- **Optional fields:** help describe the project
- **Defaults:** used if you press Enter
- **Multiple cell lines:** use underscores (`Huh7_Caco2`)

---

## 🚀 Step 1 — Define experiment

Each experiment must have a unique identifier:

```
YYYY_MM_DD_CellLine_Perturbation_Time
```

Example:

```bash
EXP=2025_06_28_Huh7_NPPS_24h
```

---

## 🚀 Step 2 — Create structure

```bash
mkdir -p images/$EXP/images
mkdir -p images/$EXP/illum

mkdir -p workspace/metadata/$EXP/platemap
cp workspace/metadata/templates/* workspace/metadata/$EXP/

mkdir -p workspace/load_data_csv/$EXP

mkdir -p workspace/pipelines/$EXP
cp workspace/pipelines/templates/* workspace/pipelines/$EXP/

mkdir -p workspace/assaydev/$EXP/outlines_qc
mkdir -p workspace/segmentation/cellpose/objects/$EXP

mkdir -p workspace/analysis/$EXP/analysis
cp workspace/analysis/templates/* workspace/analysis/$EXP/analysis/

mkdir -p workspace/backend/$EXP
mkdir -p workspace/profiles/$EXP
mkdir -p workspace/models/$EXP

mkdir -p workspace_dl/$EXP/notebooks
```

`workspace/hca_pipeline/` and `workspace/segmentation/cellpose/{model,training}/`
are not created per-experiment — they already exist once at the repo root and
are shared/imported, not copied.

---

## ✅ Best practices

- **Naming:** `YYYY_MM_DD_CellLine_Treatment_Condition`
- **Version control:** track scripts, metadata, and environment
- **Heavy data:** store externally (e.g., REDU)
- **Reproducibility:** version pipelines, notebooks, and environment

---

## 🔗 Useful links

- CellProfiler: https://cellprofiler.org
- pycytominer: https://github.com/cytomining/pycytominer
- Cell Painting Gallery: https://broadinstitute.github.io/cellpainting-gallery/data_structure.html
- REDU (Unicamp): https://redu.unicamp.br
