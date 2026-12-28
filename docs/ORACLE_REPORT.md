# StatStudio Oracle & Smoke Verification Report

- **Generated:** 2026-12-28 19:50:02
- **CLI Binary:** `C:\statistics\build\msvc-local\bin\statcli.exe`
- **Python Packages:** NumPy 2.4.6, SciPy (installed), Statsmodels installed, scikit-learn installed

## 1. Exhaustive Procedure Smoke Check

- **Total Procedures:** 261
- **Passed:** 261 (100.0%)
- **Failed:** 0

### Category Summary

| Category | Total | Pass | Fail |
|---|---:|---:|---:|
| Compare | 25 | 25 | 0 |
| DOE | 29 | 29 | 0 |
| Describe | 32 | 32 | 0 |
| Forecast | 5 | 5 | 0 |
| Interfaces | 4 | 4 | 0 |
| Plot | 42 | 42 | 0 |
| Relate | 34 | 34 | 0 |
| SPC | 51 | 51 | 0 |
| SnapStats | 7 | 7 | 0 |
| Statlets | 25 | 25 | 0 |
| Tools | 7 | 7 | 0 |

### HTML Export Check (10/10 passed)

| Procedure | Status | Details |
|---|---|---|
| `ONEVAR` | PASS | 65417 bytes |
| `TWOSAM` | PASS | 18676 bytes |
| `SREG` | PASS | 45303 bytes |
| `LOGISTIC` | PASS | 12190 bytes |
| `PCA` | PASS | 19392 bytes |
| `XBARRCHART` | PASS | 19329 bytes |
| `CAPABILITY1` | PASS | 14353 bytes |
| `TSDESCRIBE` | PASS | 39274 bytes |
| `WEIBULL` | PASS | 25028 bytes |
| `DOEFIT` | PASS | 58613 bytes |

## 2. Numerical Oracle (22 Flagship Procedures)

- **Metrics Checked:** 60 (PASS: 60, FAIL: 0, SKIP: 0)

| Procedure | Metric | StatStudio | Python Ref | Abs Diff | Tol | Status | Note |
|---|---|---:|---:|---:|---:|---|---|
| `ONEVAR` | `mean` | 15.6133 | 15.6133 | 1.776e-15 | 1.0e-06 | **PASS** |  |
| `ONEVAR` | `stddev` | 1.93497 | 1.93497 | 0.000e+00 | 1.0e-06 | **PASS** |  |
| `ONEVAR` | `median` | 15.4 | 15.4 | 0.000e+00 | 1.0e-06 | **PASS** |  |
| `ONEVAR` | `min` | 12.4 | 12.4 | 0.000e+00 | 1.0e-06 | **PASS** |  |
| `ONEVAR` | `max` | 19 | 19 | 0.000e+00 | 1.0e-06 | **PASS** |  |
| `TWOSAM` | `t_stat` | 7.02937 | 7.02937 | 0.000e+00 | 1.0e-05 | **PASS** |  |
| `TWOSAM` | `p_value` | 1.46868e-06 | 1.46868e-06 | 1.014e-16 | 1.0e-05 | **PASS** |  |
| `TWOSAM` | `diff` | 3.15 | 3.15 | 0.000e+00 | 1.0e-05 | **PASS** |  |
| `PAIRED` | `t_stat` | -8.78824 | -8.78824 | 0.000e+00 | 1.0e-05 | **PASS** |  |
| `PAIRED` | `p_value` | 1.03697e-05 | 1.03697e-05 | 6.776e-21 | 1.0e-05 | **PASS** |  |
| `ONEWAY` | `f_stat` | 123.685 | 123.685 | 2.558e-13 | 1.0e-04 | **PASS** |  |
| `ONEWAY` | `p_value` | 4.7733e-10 | 4.7733e-10 | 2.309e-17 | 1.0e-05 | **PASS** |  |
| `ANOVA` | `F(FA)` | 1025.68 | 1025.68 | 1.137e-12 | 1.0e-04 | **PASS** |  |
| `ANOVA` | `F(FB)` | 356.841 | 356.841 | 2.842e-13 | 1.0e-04 | **PASS** |  |
| `ANOVA` | `F(FA:FB)` | 37.2466 | 37.2466 | 4.903e-13 | 1.0e-04 | **PASS** |  |
| `ANOVA` | `r_squared` | 0.994397 | 0.994397 | 0.000e+00 | 1.0e-05 | **PASS** |  |
| `SREG` | `intercept` | 1.70667 | 1.70667 | 2.220e-15 | 1.0e-06 | **PASS** |  |
| `SREG` | `slope` | 2.50606 | 2.50606 | 8.882e-16 | 1.0e-06 | **PASS** |  |
| `SREG` | `r_squared` | 0.999767 | 0.999767 | 1.110e-16 | 1.0e-06 | **PASS** |  |
| `MREG` | `beta_0` | 7.3839 | 7.3839 | 3.553e-15 | 1.0e-05 | **PASS** |  |
| `MREG` | `beta_1` | 1.36638 | 1.36638 | 6.661e-16 | 1.0e-05 | **PASS** |  |
| `MREG` | `beta_2` | -0.672143 | -0.672143 | 1.776e-15 | 1.0e-05 | **PASS** |  |
| `MREG` | `r_squared` | 0.989852 | 0.989852 | 0.000e+00 | 1.0e-06 | **PASS** |  |
| `POLYREG` | `beta_0` | 2.99301 | 2.99301 | 4.441e-15 | 1.0e-05 | **PASS** |  |
| `POLYREG` | `beta_1` | -2.20727 | -2.20727 | 2.220e-15 | 1.0e-05 | **PASS** |  |
| `POLYREG` | `beta_2` | 1.5007 | 1.5007 | 6.661e-16 | 1.0e-05 | **PASS** |  |
| `RIDGEREG` | `r_squared` | 0.998591 | 0.998591 | 1.110e-16 | 1.0e-03 | **PASS** |  |
| `RIDGEREG` | `beta_1` | 1.107 | 1.107 | 1.621e-14 | 5.0e-02 | **PASS** |  |
| `RIDGEREG` | `beta_2` | 1.12921 | 1.12921 | 1.688e-14 | 5.0e-02 | **PASS** |  |
| `LOGISTIC` | `beta_0` | -0.198429 | -0.198429 | 0.000e+00 | 1.0e-03 | **PASS** |  |
| `LOGISTIC` | `beta_1` | 1.78168 | 1.78168 | 6.661e-16 | 1.0e-03 | **PASS** |  |
| `LOGISTIC` | `log_likelihood` | -6.58228 | -6.58228 | 0.000e+00 | 1.0e-03 | **PASS** |  |
| `LOGISTIC` | `auc` | 0.93 | 0.93 | 1.110e-16 | 1.0e-03 | **PASS** |  |
| `POISSONREG` | `beta_0` | 0.331458 | 0.331458 | 1.110e-15 | 1.0e-04 | **PASS** |  |
| `POISSONREG` | `beta_1` | 0.820103 | 0.820103 | 7.772e-16 | 1.0e-04 | **PASS** |  |
| `POISSONREG` | `log_likelihood` | -28.5146 | -28.5146 | 1.421e-14 | 1.0e-03 | **PASS** |  |
| `POISSONREG` | `deviance` | 2.42422 | 2.42422 | 1.110e-14 | 1.0e-03 | **PASS** |  |
| `POISSONREG` | `aic` | 61.0292 | 61.0292 | 2.842e-14 | 1.0e-03 | **PASS** |  |
| `PCA` | `eigenvalue_1` | 2.99213 | 2.99213 | 0.000e+00 | 1.0e-04 | **PASS** |  |
| `PCA` | `pct_var_1` | 99.7375 | 99.7375 | 1.421e-14 | 1.0e-03 | **PASS** |  |
| `KMEANS` | `silhouette` | 0.977075 | 0.977075 | 3.331e-16 | 1.0e-03 | **PASS** |  |
| `KMEANS` | `between_ss_pct` | 99.9674 | 99.9674 | 0.000e+00 | 1.0e-02 | **PASS** |  |
| `DISTFIT` | `normal_ll` | -9.87554 | -9.87554 | 1.776e-15 | 1.0e-03 | **PASS** | StatStudio uses ddof=1 |
| `DISTFIT` | `normal_mu` | 10.2067 | 10.2067 | 1.776e-15 | 1.0e-05 | **PASS** |  |
| `DISTFIT` | `normal_sd` | 0.483243 | 0.483243 | 0.000e+00 | 1.0e-05 | **PASS** | ddof=1 (MLE=0.4669) |
| `CONTINGENCY` | `chi2` | 13.6054 | 13.6054 | 0.000e+00 | 1.0e-03 | **PASS** |  |
| `CONTINGENCY` | `p_value` | 0.00111075 | 0.00111075 | 5.182e-17 | 1.0e-04 | **PASS** |  |
| `XBARRCHART` | `center_xbar` | 50.4817 | 50.4817 | 1.421e-14 | 1.0e-03 | **PASS** |  |
| `CAPABILITY1` | `pp` | 1.61491 | 1.61491 | 0.000e+00 | 1.0e-02 | **PASS** |  |
| `CAPABILITY1` | `ppk` | 1.52609 | 1.52609 | 0.000e+00 | 1.0e-02 | **PASS** |  |
| `TSDESCRIBE` | `mean` | 19.62 | 19.62 | 0.000e+00 | 1.0e-04 | **PASS** |  |
| `WEIBULL` | `shape` | 2.29014 | 2.29012 | 2.773e-05 | 1.0e-02 | **PASS** |  |
| `WEIBULL` | `scale` | 50.3391 | 50.3387 | 3.803e-04 | 1.0e-02 | **PASS** |  |
| `COXPH` | `beta(X)` | 1.68258 | 1.68258 | 1.105e-07 | 5.0e-03 | **PASS** |  |
| `COXPH` | `hr(X)` | 5.37944 | 5.37944 | 5.945e-07 | 2.0e-02 | **PASS** |  |
| `DOEFIT` | `r_squared` | 1 | 1 | 0.000e+00 | 1.0e-04 | **PASS** |  |
| `DOEFIT` | `coef(F1)` | 4 | 4 | 3.109e-15 | 1.0e-03 | **PASS** |  |
| `KRIGING` | `center_pred` | 15 | 15 | 2.659e-10 | 1.0e-04 | **PASS** |  |
| `KRIGING` | `pred_min` | 10 | 10 | 2.835e-10 | 1.0e-04 | **PASS** |  |
| `KRIGING` | `pred_max` | 16.5 | 16.5 | 2.339e-10 | 1.0e-04 | **PASS** |  |
