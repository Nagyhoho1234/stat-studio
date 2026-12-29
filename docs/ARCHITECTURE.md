# StatStudio Architecture & Parallel Development Guide

StatStudio is a native C++23 / Qt 6 statistical analysis and data visualization suite implementing the procedures described in 290 specification documents (not included; listed in `docs/SPEC_CATALOG.json`).

## 1. Fusion Compatibility with Geostatistics Workbench (a separate application)

StatStudio intentionally mirrors `geostat-workbench`'s engineering contracts so both applications can be fused into a single unified platform with minimal adapter code:

| Layer | `geostat-workbench` | `StatStudio` | Fusion Path |
|---|---|---|---|
| Build & Toolchain | MSVC (VS 2026), C++23, CMake >= 3.28, Ninja, Qt 6.8.3, vcpkg (`d7d5eee...`) | Identical | Direct CMake `add_subdirectory` |
| PDB & Link Pool | `/Z7` embedded PDB, Ninja link pool = 8, `/W4 /WX` | Identical (`cmake/st_helpers.cmake`) | Drop-in |
| Core Contracts | `gs::core::Result<T>`, `Error`, `ErrorCode`, `JobContext`, `ICommand`, `kNoDataValue` | `st::core::Result<T>`, `Error`, `ErrorCode`, `JobContext`, `ICommand`, `kNoDataValue` | Type aliases / thin adapter |
| Data Model | `gw::Dataset` (`Column`, `ColumnRole`, `WeightSet`, `TransformTable`) | `st::model::Datasheet` / `DataBook` (26 sheets A–Z, `Column`, `ColumnRole`, `WeightSet`, `TransformTable`) | Direct 1:1 field mapping |
| Binary / Project Bridge | `.gwcol` & `.gwproj` v1 (`docs/gwproj-v1.md`) | `st_gw_bridge` (`read_gwcol`, `write_gwcol`, `import_gwproj_datasets`, `export_datasheet_to_gwproj`, `inspect_gwproj`) | Byte-exact round-trip |
| Undo / Staleness | `gw::Project` with `ICommand`, revision tracking, `RunRecord` | `st::model::Session` (StatFolio) with `ICommand`, revision tracking, `RunRecord` | Unified project workspace |
| UI Stack | Qt 6 Core/Gui/Widgets/Charts/Test | Qt 6 Core/Gui/Widgets/Charts/Svg/PrintSupport/OpenGL/Test | Unified ribbon / MDI dock shell |

## 2. Parallel-Optimized Modular Architecture

```text
st_core       (Contract C1 — Result<T>, Error, JobContext, ICommand)
   ▲
st_model      (Contract C2 — DataBook A..Z, Column, WeightSet, TransformTable, Session, Preferences, Profile)
   ▲
st_engine     (Contract C3 — IProcedure, Schema, TableOutput, PlotSpec, ProcedureRegistry, AnalysisRunner)
   ▲
st_math       (Shared Math — Distributions, Linear Algebra, Optimizers, Nonparametrics, FFT, KDE, RNG)
   ▲
   ├── st_expr              (Wave 1A — Expression lexer/parser/AST/evaluator & Select filters, AND/OR + &/|)
   ├── st_io                (Wave 1B — CSV/TSV, GeoEAS .dat, JSON, .stproj, HTML StatPublish, sample datasets)
   ├── st_xmlscript         (Wave 1C — XML Scripting Language .sgs parser, executor & serializer, ProcedureRunnerCallback)
   ├── st_gw_bridge         (Wave 4B — Byte-exact .gwcol / .gwproj v1 GeostatWorkbench fusion bridge)
   │
   ├── proc_describe        (Wave 2A — Descriptive, Categorical, Distributions, Tolerance, Power/Box-Cox)
   ├── proc_compare         (Wave 2B — Hypothesis Tests, 2/Paired/Multi Sample, ANOVA, GLM, Equivalence, Sample Size)
   ├── proc_relate          (Wave 2C/4A — Regression, GLM/NB2 ZINB, Multivariate, ML/CART/Forest/SVM/NN/TextMining)
   ├── proc_spc             (Wave 2D — Control Charts, Capability, Gage R&R, Acceptance Sampling, Six Sigma/QFD)
   ├── proc_forecast_life   (Wave 3A — Time Series, ARIMA, Survival/Weibull/Cox/Reliability, Monte Carlo, Kriging)
   ├── proc_doe             (Wave 3B — DOE Create/Wizard, Augment, Optimize, Analyze, Multi-Response Desirability)
   └── proc_plots_snapstats (Wave 3C — 45+ Plot procs, SnapStats, Statlets, Data Viewer, Python/R bridges)
          ▲
st_app        (Wave 3D/4 — auto-registers all present proc_* libs via ST_HAS_PROC_* macros + AppService)
   ▲
   ├── apps/statcli         (CLI: list, describe, run, script, import-gwproj, self-test)
   └── st_ui + apps/stat_studio (Qt 6 Desktop App: MainWindow, DataBook, AnalysisWindow, StatReporter, StatGallery, Dashboard, StatWizard)
```

### Zero-Conflict Parallel Rules
1. Every library owns exclusively `libs/<name>/` and `tests/<name>/`.
2. Root `CMakeLists.txt`, `libs/CMakeLists.txt`, and `tests/CMakeLists.txt` pre-register every library via `st_add_optional_subdirectory`. Parallel workers **never** edit shared CMake files.
3. No `proc_*` library may depend on another `proc_*` library. Shared statistical routines live in `st_math`.
4. Every procedure exposes `ProcedureMetadata`, `InputFieldSpec[]`, `OptionSpec[]`, `OutputPaneSpec[]`, and `SaveItemSpec[]` declaratively so CLI, XML Scripting, HTML StatPublish, StatWizard, and Qt 6 UI dialogs work automatically for every new procedure.

## 3. End-to-End Wiring Guarantees
- **On-the-fly expression inputs:** `AppService::run_procedure` detects expression tokens (e.g. `LOG(Temperature)`) in single or list inputs, evaluates them via `st_expr` into a temporary working `DataBook`, and runs the procedure seamlessly without mutating the user's sheet.
- **Unified boolean syntax:** `st_expr` accepts both `&`/`|` and case-insensitive `AND`/`OR` keywords across expressions and `Select` row filters.
- **Consistent XML script execution:** `st_xmlscript::execute_xml_script` accepts a `ProcedureRunnerCallback`; `AppService::run_xml_script` runs procedures the same way as `AppService::run_procedure` and loads `.csv`, `.dat`/GeoEAS, `.gwcol`, and `sample:*` sources.
- **Undo / Redo:** every change to a sheet (edits, imports, computed and saved columns, scripts) goes through one `ICommand` that stores only the columns that changed.
- **Background runs:** the GUI runs procedures and scripts with `st::ui::Job` on a worker thread, on a snapshot of the `DataBook` (`AnalysisRun`) or of the session (`ScriptRun`). Results are applied on the UI thread; deleting the owner cancels the job and drops its result.
- **Prompts:** message boxes, file dialogs and `exec()` go through `st::ui::prompts()`, which tests replace.
- **External code:** `AppService::external_code()` decides whether `PYTHON_EXEC`/`R_EXEC` may run and overrides whatever a request says. The GUI approves one exact program text at a time, for the current process only. Nothing of this is stored in a project. Procedures with the tag `side-effects` (`has_side_effects()`) are never run when a project is opened. Pictures from scripts (`ProcedureOutput::images`) are untrusted: `st::ui::decodeImage` limits their size and removes external references from SVG.
- **Full menu & session persistence:** `MainWindow` dynamically populates all 261 procedures (including `Tools` and `Interfaces`), opens `ProcedureOptionsDialog` directly for zero-input parameter procedures, records executed analyses and Reporter/Gallery/Dashboard entries into `Session`, and restores them on `.stproj` reload.

## 4. Verification & Portable Packaging
- **Unit & UI tests:** `700` CTest tests on Windows, `699` on macOS and Linux (`1` optional external `.gwproj` sample `SKIP`), including offscreen Qt 6 `st_ui_tests` and `st_gw_bridge_tests`.
- **Numerical oracle:** `tools/oracle_verify.py` verifies all `261 / 261` procedures via CLI smoke/JSON/HTML export and `60 / 60` assertions against NumPy/SciPy/Statsmodels/scikit-learn (`docs/ORACLE_REPORT.md`).
- **Continuous integration:** `.github/workflows/ci.yml` builds, tests and packages on Windows, macOS and Linux. The packages of a release come from one such run, see the README.
- **macOS and Linux packages:** `tools/package_unix.sh` builds the disk image or `.tar.gz` and tests the finished package.
- **Portable install (Windows):** `cmake/st_install.cmake` + CPack `ZIP` bundle `StatStudio.exe`, `statcli.exe`, vcpkg DLLs, app-local MSVC runtime, Qt 6 runtime (`windeployqt`), `qoffscreen.dll`, and docs; `tools/package_smoke.ps1` (loads the MSVC environment itself) verifies standalone execution with a stripped `PATH`.
