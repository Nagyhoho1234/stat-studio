# Audit and fixes, December 2026

378 audit findings (some reported by several areas) were worked through on the branch `audit-fixes`.
This page lists what can change existing results or scripts, and what is still missing.

## Results that differ from earlier versions
- **Trigonometric functions** use degrees.
- **Percentiles, quartiles and box plots** follow the documented percentile rule; whiskers end at 1.5 IQR.
- **Censoring columns:** 0 = uncensored, 1 = right-censored, -1 = left-censored (where supported).
  Older data with 1 = event need `CensorCoding=EventIs1`.
- **Distribution fits** use maximum likelihood, so rankings can change.
- **Regression** uses n - rank for error degrees of freedom; collinear terms are named and left blank.
- **RIDGEREG** lambda and R-squared, **REGSELECT** criteria: as documented.
- **ORDINALREG** orders text levels by first appearance unless `level_order` is given.
- **EQUIVVAR1/2** limits apply to the standard deviation. **EQUIVCROSSED** reports test - reference.
  Other equivalence tests show the documented interval; `CI1Minus2Alpha` gives the earlier one.
- **Rank tests** correct for ties and use exact p-values for small samples. Proportion tests are exact binomial.
- **Designs** (fractional, blocked, central composite, optimal) differ from earlier ones even with the same seed.
- **Tests that cannot be computed** say so instead of showing p = 1.

## Procedures whose inputs or options changed
`BOXCOXREG` (regression with Y and X; the one-column version is `POWERTRANS`), `FTABLE` (column of counts),
`SAMPDIST` (tail areas, critical values), `SIXSIGMA` (`metric` option), `SAMSIZECAP` (`RelativeError` replaces `Margin`),
`MILSTD105E` (named levels, tabled AQL), `MILSTD414` (AQL in percent), `MILSTD1916_*` (tabled plans),
`GAGE_RISK` (attribute agreement), `GAGE_SIGNAL` (signal theory), `GAGE_ANALYTIC` (LSL/USL),
`GAGE_ANOVA` (balanced data only; otherwise `GAGE_GLM`). Capability procedures and `ACCEPTCHART` require
specification limits. Unknown columns and invalid option values are errors; unknown options give a warning.

## Python and R
`PYTHON_EXEC` and `R_EXEC` run scripts with the user's own permissions; they are not sandboxed.
- App: the script is shown and must be confirmed. Opening a project never runs it.
- Command line: `--allow-scripts`, optionally `--python`, `--rscript`, `--script-timeout`, `--images-dir`.
- The selected data are in `data`. `results.csv` in the working folder becomes a table and columns to save; PNG/SVG plots are shown.
- An XML script that the user runs can replace a `.csv` file through `PYTHON_EXCHANGE`/`R_EXCHANGE` without a further question.

## Deviations from printed examples
Where a printed value contradicts the document's own formula or data, the formula is followed. Known cases:
HYPTEST1 proportion p, EQUIVONE upper p, TWOSAM Mann-Whitney p and Wald-Wolfowitz z, SAMSIZETOL n (simulated in the document),
Kaplan-Meier SE of the mean (1282.885, printed 1304.1), Weibull KS distance (printed value is one-sided),
GAGE_AVGRANGE appraiser variation, attribute agreement for operator A, T-squared limit for earlier subgroups,
CAPCHARTV OC text, one-variable t-test p (2.41e-7, printed 4.37e-7).
The Cpm sample-size formula was unreadable in the converted document and was reconstructed; it has no example to confirm it.

## Not implemented
- **Describe:** mixtures with more than 2 components, goodness of fit for censored data, some secondary plots and options.
- **Compare:** GLM random slopes, user-chosen error terms, MANOVA and stepwise selection; non-normal `SAMSIZETOL`.
- **SPC:** MA and seasonal terms in `ARIMACHART`, extra or nested factors in `GAGE_GLM`, bootstrap capability limits,
  MIL-STD-1916 alternative clearance pairs, revised MIL-STD-414 tables (reported as not available).
- **Forecast and life data:** more LIFEREG distributions and variogram models; `X13ARIMASEATS` applies only the X-11 filters.
- **Plots:** optimal powers in `STATLETSURFACE`, unequal sample sizes in `STATLETSAMSIZE`, sunflower petals, city coordinates, state outlines.
- Kolmogorov-Smirnov p-values with fitted parameters are approximate and labelled so.
- SVM stops after a fixed amount of work; on very large data the result can be poor, with a warning.
- Not tested: high-DPI and hands-on desktop use, a byte comparison with a file written by GeostatWorkbench, Linux and macOS builds.
