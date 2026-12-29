# StatStudio

A native C++23 / Qt 6 statistical analysis and data visualization suite implementing the 290 specification documents in `C:\statistics\md\.original_md` (261 registered procedures across 7 independent domain libraries), engineered for **maximum parallel development** and **seamless future fusion with `C:\gridding\geostat-workbench`**.

## Architecture & Parallel-Optimized Layout

Every library owns exclusively its own `libs/<name>/` and `tests/<name>/` directory. Root `CMakeLists.txt`, `libs/CMakeLists.txt`, and `tests/CMakeLists.txt` pre-register every optional subdirectory via `st_add_optional_subdirectory`, and `st_app` auto-links and auto-registers every present `proc_*` domain library using `ST_HAS_<UPPER_LIB>` compile definitions.

| Layer | Libraries | Scope |
|---|---|---|
| Locked Contracts | `st_core`, `st_model`, `st_engine` | `Result<T>`/`Error`/`JobContext`/`ICommand`, 26-sheet `DataBook` (A–Z) + `WeightSet`/`TransformTable`, `Session` (StatFolio) undo/redo & staleness, declarative `IProcedure` + `ProcedureRegistry` |
| Shared Math | `st_math` | Descriptive (all 33 stats), 20+ distributions (Boost.Math), Eigen OLS/WLS/Ridge, Nelder-Mead/LM/Brent optimizers, nonparametrics, time series/FFT/Holt-Winters/AR, goodness-of-fit, `StatRng` |
| Platform | `st_expr`, `st_io`, `st_xmlscript`, `st_gw_bridge` | Expression & `Select` evaluator (70+ operators, `AND`/`OR` & `&`/`\|`), CSV/TSV/GeoEAS/`.stproj`/HTML+SVG StatPublish + 7 sample datasets, `tinyxml2` XML Scripting Language (`.sgs`) execute & serialize (with `<Select>` & `.gwcol` support), byte-exact `.gwcol`/`.gwproj` v1 GeostatWorkbench fusion bridge |
| Procedure Domains | `proc_describe` (22), `proc_compare` (25), `proc_relate` (34, incl. NB2 `ZINB`), `proc_spc` (51), `proc_forecast_life` (20), `proc_doe` (29), `proc_plots_snapstats` (80) | 261 unique registered procedures covering 100% of `docs/SPEC_CATALOG.json` (0 missing) |
| App & UI | `st_app`, `st_ui`, `apps/statcli`, `apps/stat_studio` | `AppService` (on-the-fly expression inputs, undoable sheet changes), `statcli.exe` CLI, and `StatStudio.exe` Qt 6 desktop app (all 261 procedures in dynamic menus, 26-sheet `DataBookWidget`, schema dialogs, multi-pane `AnalysisWindow`, custom `QPainter` `PlotCanvasWidget`, `StatReporter`, `StatGallery`, `Dashboard`, `StatWizard`, XML Script dialog, Expression Evaluator, Preferences, full `.stproj` session persistence) |

## Fusion Compatibility with Geostatistics Workbench

StatStudio shares the exact same toolchain and contract shapes as `C:\gridding\geostat-workbench`:
- MSVC (VS 2026), C++23, CMake >= 3.28, Ninja, `/Z7` embedded PDB, Ninja link pool = 8, `/W4 /WX`, Qt 6.8.3, vcpkg baseline `d7d5eee2611cd25a114e65ac4d148738f206be81`.
- Matching `Result<T>`, `ErrorCode`, `kNoDataValue` (`1.70141e+038`), `JobContext`, `ICommand`, `Column`/`ColumnRole`, `WeightSet`, `TransformTable`, and GeoEAS `.dat` format.
- Byte-exact `.gwcol` / `.gwproj` v1 binary & project interoperability via `st_gw_bridge` (`File` menu in `StatStudio.exe`, `--data *.gwcol` and `import-gwproj` in `statcli.exe`, `<data Source="...gwcol"/>` in XML scripts).
- `KRIGING` in `proc_forecast_life` uses its own `OrdinaryKrigingEngine`.

## Build & Verify (Windows MSVC + Ninja)

```bat
tools\run_msvc.bat cmake --preset msvc-local
tools\run_msvc.bat cmake --build --preset msvc-local
tools\run_msvc.bat ctest --preset msvc-local --output-on-failure
```

### CLI (`statcli.exe`)
```bat
C:\statistics\build\msvc-local\bin\statcli.exe list
C:\statistics\build\msvc-local\bin\statcli.exe describe ONEVAR
C:\statistics\build\msvc-local\bin\statcli.exe run ONEVAR --sample bodytemp --input Data="LOG(Temperature)" --select "Gender = \"Female\" AND Temperature > 98.0" --html report.html
C:\statistics\build\msvc-local\bin\statcli.exe run ONEVAR --data points.gwcol --input Data=Cu --json
C:\statistics\build\msvc-local\bin\statcli.exe import-gwproj OreBody.gwproj
C:\statistics\build\msvc-local\bin\statcli.exe script analysis.sgs
C:\statistics\build\msvc-local\bin\statcli.exe self-test
```

- `statcli <command> --help` lists the arguments. `run --save out.csv` writes the data with the result columns; `script` accepts `--json` and `--html`.
- Exit codes: `0` success, `1` failure, `2` wrong command line, `130` cancelled with Ctrl+C. Errors go to stderr.
- `PYTHON_EXEC` and `R_EXEC` run their script only with `--allow-scripts`. `--python`, `--rscript` and `--script-timeout` choose the interpreter and the time limit; `run --images-dir DIR` saves the pictures a script wrote and never replaces a file.
- `run --encoding NAME` sets the encoding of a text file that is not recognised. File names and `name=value` arguments may contain any Unicode text.

### GUI (`StatStudio.exe`)
```bat
C:\statistics\build\msvc-local\bin\StatStudio.exe
set QT_QPA_PLATFORM=offscreen&& C:\statistics\build\msvc-local\bin\StatStudio.exe --self-test
```

- A project, script or data file can be given on the command line or dropped on the window. `Ctrl+N/O/S`, `Ctrl+Shift+S`, `Ctrl+Z/Y` and `Ctrl+K` (StatWizard) work as usual.
- Analyses run in the background and can be cancelled. Results whose data changed are marked as outdated until `Update` is pressed.
- Unsaved work is copied every two minutes to `recovery` in the per-user application data folder and offered at the next start after a crash.
- Python and R scripts run only after a confirmation that shows the script; opening a project or an XML script never runs them. Analyses that run a script or write a file open as "not run yet" with a `Run` button. `Edit > Preferences` sets the interpreters, the time limit and the random seed.

### Verification & Portable Packaging
```bat
python tools\generate_spec_catalog.py --verify --statcli C:\statistics\build\msvc-local\bin\statcli.exe
python tools\oracle_verify.py --statcli C:\statistics\build\msvc-local\bin\statcli.exe --report docs\ORACLE_REPORT.md
powershell -NoProfile -ExecutionPolicy Bypass -File tools\package_smoke.ps1 -BuildDir C:\statistics\build\msvc-local -StageDir C:\statistics\build\stage
```

macOS and Linux packages are built on those systems, from a Release build without tests; the script tests the finished package:
```sh
bash tools/package_unix.sh <build folder> <output folder>
```
- **Windows** (64-bit): `.zip`, start `bin\StatStudio.exe`.
- **macOS** 13.3 or newer, Apple silicon: `.dmg`. For macOS 13.3, build with `CMAKE_OSX_DEPLOYMENT_TARGET=13.3` and a tinyxml2 built the same way.
  The app has no Apple Developer signature, so the first start must be allowed under System Settings > Privacy & Security.
- **Linux** x86-64: `.tar.gz`, start `bin/StatStudio`. Needs glibc 2.28 (Ubuntu 20.04, Debian 10, RHEL 8 or newer) when linked against that version, and
  from the system OpenGL, X11, fontconfig and xkbcommon (`libopengl0 libegl1 libxkbcommon-x11-0` on a minimal Ubuntu).

The tools take their locations from the environment when set: `ST_VCVARS`, `VCPKG_ROOT`, `ST_VCPKG_INSTALLED`, `ST_QT_DIR`, `ST_BUILD_ROOT`, `ST_STATCLI`, `ST_SPEC_DIR`. `package_smoke.ps1` loads the Visual Studio environment itself, refuses to replace a stage folder it did not create, and replaces the old package only when the new one passes. Map data: U.S. Census Bureau and Natural Earth, see [docs/CHANGES_AUDIT_2026-12.md](docs/CHANGES_AUDIT_2026-12.md).

Current verified status:
- **CTest**: `699 / 699` runnable tests passing on Windows (`1` optional external `.gwproj` sample test `SKIP`, `700` total), including Qt 6 offscreen `st_ui_tests` and `st_gw_bridge_tests`.
- **Linux** (Ubuntu, GCC) and **macOS** (Apple silicon, Clang): built with warnings as errors, `698 / 698` runnable tests passing (`1` optional external `.gwproj` sample test `SKIP`, `699` total), including the R and Python scripts.
- **CLI / GUI self-tests**: `statcli.exe self-test` (`10 passed, 0 failed`, including `DOEFIT`); `StatStudio.exe --self-test` (`5 passed, 0 failed`).
- **Exhaustive smoke & oracle** ([docs/ORACLE_REPORT.md](docs/ORACLE_REPORT.md)): `261 / 261` procedures smoke-verified + `60 / 60` SciPy/Statsmodels/NumPy/scikit-learn checks passing (`0 FAIL`, `0 SKIP`).
- **Spec coverage**: `290 / 290` specs indexed, `261` registered procedures, `0` missing.
- **Portable package** (`cmake/st_install.cmake`): staged with `tools\package_smoke.ps1` (`25` files, `82.89 MB`), verified with stripped `PATH` (`C:\Windows\System32;C:\Windows`).

See [docs/CHANGES_AUDIT_2026-12.md](docs/CHANGES_AUDIT_2026-12.md) for changed results and known gaps, and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/ORACLE_REPORT.md](docs/ORACLE_REPORT.md), and [docs/SPEC_CATALOG.json](docs/SPEC_CATALOG.json) for full architectural, verification, and specification details.
