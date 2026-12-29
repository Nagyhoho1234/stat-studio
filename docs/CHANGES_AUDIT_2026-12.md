# Audit and fixes, December 2026

All of this is part of version 0.1.0, the first public release.

378 audit findings (some reported by several areas) were worked through.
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

## Second round: the gaps of the audit
Added after the first round. New options are off or keep the earlier behaviour unless listed under "Results that change".

- **Describe:** mixtures with up to 10 components; censored fits and goodness of fit for 50 distributions; `DISTFIT` rootograms,
  symmetry plot and tolerance limits; `TOLERANCE` for 12 distributions; mosaic and sky charts; `MULTVAR` pairwise deletion,
  scatterplot matrix, star and sun ray plots, correlation plot options; `PROBDIST` random numbers, hazard, up to 5 parameter sets;
  `BOXCOXREG` one-sided, shaded and saved limits.
- **Compare:** `GLM` random slopes, `ErrorTerms`, `IncludeMANOVA`, stepwise selection, Box-Cox, square, cube and trellis plots;
  `SAMSIZETOL` for 11 more distributions (simulated, therefore approximate and slower).
- **SPC:** `ARIMACHART` with moving-average and seasonal terms, warning limits, transformations and non-normal limits; `GAGE_GLM` extra,
  nested and fixed factors; capability analyses with bootstrap limits, non-normal distributions, Pearson indices, probability plots,
  control charts and tolerance limits.
- **Acceptance sampling:** `MILSTD1916_ATTR` option `TargetClearance`; `MILSTD414` option `RevisedPlans=Derived`, levels S3 and S4.
- **Forecast and life data:** `X13ARIMASEATS` with regARIMA, X-11, quality measures and SEATS; `LIFEREG` with 7 distributions and all
  censoring codes; `KRIGING` and `STATLETKRIGING` with 6 variogram models, nugget and neighbourhoods.
- **Plots:** hexagonal sunflower plots with petals; maps with outlines (US states, world, French departments, own `.shp` and `.bna` files),
  city coordinates, time slider and selection; optimal powers in `STATLETSURFACE`; unequal samples in `STATLETSAMSIZE`; graph size,
  data frame name and time limit for `PYTHON_EXEC` and `R_EXEC` (the time limit can only shorten the one in Preferences).
- **App:** light colours also in Windows dark mode, windows fit small screens, more keyboard access; `tools/package_smoke.ps1` works from any
  terminal and replaces the old package only when the new one passes.

### Results that change
- `X13ARIMASEATS` runs the full adjustment by default. `Method=X11Filters` gives the earlier calculation.
- `ARIMACHART` uses exact maximum likelihood, so estimates and limits change. The first p residuals are charted too.
- `CAPABILITY2` with unequal subgroups and `Rbar` or `Sbar`: short-term sigma, Cp and Cpk change.
- `MILSTD1916_ATTR` reduced inspection showed the clearance number of the wrong plan; it now shows the one of normal inspection.
- `STATLETKRIGING` with automatic parameters uses the documented weights, so estimates change slightly.
- `LIFEREG` limits for sigma are log-normal; the fitted plot shows exp(mu).
- Mixtures use several starting points and can find a better solution. Components are sorted by mean.
- `SUNFLOWERPLOT` uses 50 hexagonal bins. Cities whose name is not unique are listed, not placed, unless `ambiguous_cities` says otherwise.
- HTML export: histograms were drawn far too low, and infinite values were shown as "NA".

### Changes after the second review
The second round was reviewed again; each finding was checked against the code, the specification and, for X-13, the source of the
Census program. These results change:
- `CAPABILITY1/2`: limits of a negative Cpk with given parameters were exchanged; the parameter count of Johnson curves is 4 (SL: 3).
- `CAPABILITYMVNEW`: Royston's H ignores the sign of the correlations. `ARIMACHART`: a suppressed limit is no longer drawn at the median.
- `MILSTD414`: the inspection level defaults to `Automatic` (IV, or II with the revised code letters).
- `X13ARIMASEATS` with square root, inverse or logistic transformation: information criteria, calendar effects in SEATS and the X-11 irregular.
  A Henderson filter longer than the series is refused; moving average roots of SEATS stay below 0.99 for every order.
- `GLM`: backward selection and an estimated Box-Cox power drop saturated two-way interactions first, or say that nothing is left for the error.
- `SAMSIZETOL`: the limit for an unlimited sample now agrees with the printed formula of the two-parameter exponential distribution.
- `CENSORED`, `DISTFIT`: no P-value for an infinite Anderson-Darling statistic; simulated P-values refit each distribution the way it was fitted;
  Type I censoring refuses values outside its limits. Expected counts of discrete histogram classes were shifted by one value.
- `CENSOREDONEVAR`: Q-Q positions ignore the mass beyond the last value; the table ends where the estimate reaches 1.
- `PROBDIST`: the density of the noncentral t distribution was 0 for a noncentrality of about 1000 and more. A discrete distribution has
  mass 0 between whole numbers. `ROWSTATS`: percentiles only when asked for.
- `LIFEREG`: saved predictions include the forecast rows. Optimal designs use 40 random starts instead of 8 (about 15 s for 12 factors and 100 runs).
- Plots: histograms keep a given Y range in HTML, confidence bands stop at missing values, infinite key figures are shown as such.

### Known limits
- With the same seed, random results (bootstrap, simulated P-values, designs) differ between Windows, macOS and Linux.
- The two-parameter exponential lower tolerance limit follows the printed formula, which is conservative for large samples; a note says so.
- Bootstrap limits of Cp and Cpk are too narrow for small samples: nominal 95% limits covered 87% at n = 30, 90% at n = 100 (simulation).
- Tolerance limits for Cauchy data reach about 71% instead of 95% confidence at n = 5. The output says so.
- `X13ARIMASEATS` agrees with the Census program to 0.006% on 15 reference series. On short series (5-10 years) it chose the same model in
  110 of 119 cases. Where SEATS has to replace the model, adjusted values can differ by up to 4% at the ends of the series; the output names both models.
- Plans from `RevisedPlans=Derived` are calculated, not the published tables, and are labelled so.

## Not implemented
- **Describe:** the SVD start for mixtures (named but not defined in the documentation); smoother in the scatterplot matrix;
  distribution-specific p-values where no published table was found (blank; `gof_simulations` gives simulated ones).
- **SPC:** colour zones in the capability control charts; `ARIMACHART` transformations need the observations, not subgroup statistics.
- **MIL-STD-414 revised scheme:** the published tables belong to ANSI/ASQC Z1.9, which is copyrighted. Tightened and reduced plans are
  reported as not available.
- **X-13:** Chinese New Year and Diwali effects (the documentation names them without defining them).
- **Plots:** moved map labels are not saved with the plot; no "hold scaling constant" in `USMAP` (give the limits instead);
  selecting a point in `STATLETSURFACE`; identifier files in `.sgd` format. Most small US places have no built-in coordinates.
- Kolmogorov-Smirnov p-values with fitted parameters are approximate and labelled so, unless a specific table exists.
- SVM stops after a fixed amount of work; on very large data the result can be poor, with a warning.
- Not tested: use on a real desktop (high DPI and all dialogs were tested offscreen), a byte comparison with a file written by
  GeostatWorkbench.

## Map data
Outlines and places come from the U.S. Census Bureau (2023 cartographic boundary files, Gazetteer and population estimates) and
from Natural Earth (public domain). This product uses U.S. Census Bureau data but is not endorsed or certified by the Census Bureau.
`tools/generate_map_data.py` lists the addresses and terms and rebuilds the data.
