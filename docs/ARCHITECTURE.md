# StatStudio Architecture & Parallel Development Guide

StatStudio is a native C++23 / Qt 6 statistical analysis and data visualization suite implementing the 290 specification documents in `C:\statistics\md\.original_md`.

## 1. Fusion Compatibility with Geostatistics Workbench (`C:\gridding\geostat-workbench`)

StatStudio intentionally mirrors `geostat-workbench`'s engineering contracts so both applications can be fused into a single unified platform with minimal adapter code:

| Layer | `geostat-workbench` | `StatStudio` | Fusion Path |
|---|---|---|---|
| Build & Toolchain | MSVC (VS 2026), C++23, CMake >= 3.28, Ninja, Qt 6.8.3, vcpkg (`d7d5eee...`) | Identical | Direct CMake `add_subdirectory` |
| PDB & Link Pool | `/Z7` embedded PDB, Ninja link pool = 8, `/W4 /WX` | Identical (`cmake/st_helpers.cmake`) | Drop-in |
| Core Contracts | `gs::core::Result<T>`, `Error`, `ErrorCode`, `JobContext`, `ICommand`, `kNoDataValue` | `st::core::Result<T>`, `Error`, `ErrorCode`, `JobContext`, `ICommand`, `kNoDataValue` | Type aliases / thin adapter |
| Data Model | `gw::Dataset` (`Column`, `ColumnRole`, `WeightSet`, `TransformTable`) | `st::model::Datasheet` / `DataBook` (26 sheets A–Z, `Column`, `ColumnRole`, `WeightSet`, `TransformTable`) | Direct 1:1 field mapping |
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
   ├── st_expr              (Wave 1A — Expression lexer/parser/AST/evaluator & Select filters)
   ├── st_io                (Wave 1B — CSV/TSV, GeoEAS .dat, JSON, .stproj, HTML StatPublish, sample datasets)
   ├── st_xmlscript         (Wave 1C — XML Scripting Language .sgs parser, executor & serializer)
   │
   ├── proc_describe        (Wave 2A — Descriptive, Categorical, Distributions, Tolerance, Power/Box-Cox)
   ├── proc_compare         (Wave 2B — Hypothesis Tests, 2/Paired/Multi Sample, ANOVA, GLM, Equivalence, Sample Size)
   ├── proc_relate          (Wave 2C — Regression, GLM/Count, Multivariate, ML/CART/Forest/SVM/NN/TextMining)
   ├── proc_spc             (Wave 2D — Control Charts, Capability, Gage R&R, Acceptance Sampling, Six Sigma/QFD)
   ├── proc_forecast_life   (Wave 3A — Time Series, ARIMA, Survival/Weibull/Cox/Reliability, Monte Carlo, Kriging)
   ├── proc_doe             (Wave 3B — DOE Create/Wizard, Augment, Optimize, Analyze, Multi-Response Desirability)
   └── proc_plots_snapstats (Wave 3C — 45+ Plot procs, 9 SnapStats, Statlets, Data Viewer, Python/R bridges)
          ▲
st_app        (Wave 3D — auto-registers all present proc_* libs via ST_HAS_PROC_* macros + SessionService)
   ▲
   ├── apps/statcli         (CLI: list, describe, run, script, export-html, self-test)
   └── st_ui + apps/stat_studio (Qt 6 Desktop App: MainWindow, DataBook, AnalysisWindow, StatReporter, StatGallery, Dashboard, StatWizard)
```

### Zero-Conflict Parallel Rules
1. Every library owns exclusively `libs/<name>/` and `tests/<name>/`.
2. Root `CMakeLists.txt`, `libs/CMakeLists.txt`, and `tests/CMakeLists.txt` pre-register every library via `st_add_optional_subdirectory`. Parallel workers **never** edit shared CMake files.
3. No `proc_*` library may depend on another `proc_*` library. Shared statistical routines live in `st_math`.
4. Every procedure exposes `ProcedureMetadata`, `InputFieldSpec[]`, `OptionSpec[]`, `OutputPaneSpec[]`, and `SaveItemSpec[]` declaratively so CLI, XML Scripting, HTML StatPublish, StatWizard, and Qt 6 UI dialogs work automatically for every new procedure.
