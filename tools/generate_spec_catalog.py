#!/usr/bin/env python3
"""
Generate docs/SPEC_CATALOG.json mapping the specification markdown files to
StatStudio domain libraries and procedure IDs.

The files are read from --spec-dir, else $ST_SPEC_DIR, else md/.original_md next to
the repository. `--verify` writes nothing: it compares the procedure IDs the
specifications call for with those registered in statcli. `--scan-sources` takes the
registered IDs from the C++ sources instead, which finds only part of them.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC_DIR = pathlib.Path(os.environ.get("ST_SPEC_DIR") or REPO_ROOT.parent / "md" / ".original_md")
OUT_PATH = REPO_ROOT / "docs" / "SPEC_CATALOG.json"
DEFAULT_STATCLI = pathlib.Path(
    os.environ.get("ST_STATCLI")
    or pathlib.Path(os.environ.get("ST_BUILD_ROOT") or REPO_ROOT.parent / "build")
    / "msvc-local" / "bin" / ("statcli.exe" if os.name == "nt" else "statcli")
)

# Canonical classification of every .original_md filename into a domain library
# and one or more StatStudio procedure IDs (or "platform" for UI/docs/scripting).
def classify_spec(name: str) -> tuple[str, str, list[str]]:
    stem = name[:-3] if name.lower().endswith(".md") else name
    low = stem.lower()

    # Platform / UI / Manual / Operators / Scripting docs
    platform_exact = {
        "main", "analysis procedures", "edit menu", "file menu", "home menu",
        "preferences", "settings", "tabular options", "graphics options",
        "graphics profile designer", "toolbar shortcuts", "statfolios",
        "statfolio alerts", "statgallery", "statpublish", "statreporter",
        "statwizard", "dashboard", "dashboard gage", "deviation dashboard",
        "data files and statlink", "dynamic data processing and analysis",
        "expression evaluator", "statgraphics operators", "xml scripting language",
        "references", "customer support", "statgraphics stratus",
        "python - installation and configuration", "r - installation and configuration",
    }
    if low in platform_exact:
        return ("platform", "platform", [])

    # External interfaces & Data viewer / Big Data
    if low in {"data viewer"}:
        return ("proc_plots_snapstats", "Tools", ["DATATABLE"])
    if low in {"big data"}:
        return ("proc_plots_snapstats", "Tools", ["BIGDATA"])
    if low.startswith("interface to python"):
        return ("proc_plots_snapstats", "Interfaces", ["PYTHON_EXCHANGE" if "exchange" in low else "PYTHON_EXEC"])
    if low.startswith("interface to r"):
        return ("proc_plots_snapstats", "Interfaces", ["R_EXCHANGE" if "exchange" in low else "R_EXEC"])

    # SnapStats
    if "snapstat" in low:
        snap_map = {
            "one sample analysis snapstat": "SNAPONESAM",
            "two sample comparison snapstat": "SNAPTWOSAM",
            "paired sample comparison snapstat": "SNAPPAIREDSAM",
            "multiple sample comparison snapstat": "SNAPMULTSAM",
            "curve fitting snapstat": "SNAPCURVEFIT",
            "capability assessment snapstat": "SNAPCAPABILITY",
            "gage r&r snapstat": "SNAPGAGERR",
            "automatic forecasting snapstat": "SNAPAUTOCAST",
        }
        pid = snap_map.get(low, "SNAP_" + re.sub(r"[^A-Z0-9]+", "_", stem.upper()).strip("_"))
        return ("proc_plots_snapstats", "SnapStats", [pid])

    # Statlets
    if "statlet" in low:
        statlet_map = {
            "bivariate density statlet": "STATLETBIVARIATE",
            "trivariate density statlet": "STATLETTRIVARIATE",
            "capability control chart design statlet": "STATLETCONTROL",
            "curve-fitting statlet": "STATLETREGRESSION",
            "exponential smoothing statlet": "STATLETSMOOTHING",
            "interactive histogram (statlet)": "STATLETHISTOGRAM",
            "kriging statlet": "STATLETKRIGING",
            "multiple violin plot statlet": "STATLETMVIOLIN",
            "open-high-low-close candlestick plot (statlet)": "STATLETOHLC",
            "power transformations statlet": "STATLETTRANSFORM",
            "probabilistic fractal (statlet)": "STATLETFRACTAL",
            "process capability analysis statlet": "STATLETCAPABILITY",
            "sample size determination statlet": "STATLETSAMSIZE",
            "spiral plot statlet": "STATLETSPIRAL",
            "surface-fitting statlet": "STATLETSURFACE",
            "violin plot statlet": "VIOLINPLOT",
            "wind rose statlet": "STATLETWINDROSE",
        }
        pid = statlet_map.get(low, "STATLET_" + re.sub(r"[^A-Z0-9]+", "_", stem.upper()).strip("_"))
        return ("proc_plots_snapstats", "Statlets", [pid])

    # Visualizers & Demographic maps
    if low in {
        "one-dimensional visualizer", "two-dimensional visualizer",
        "three-dimensional visualizer", "multivariate visualizer",
        "demographic map", "demographic map brushing",
        "demographic map visualizer (locations)", "demographic map visualizer (regions)",
    }:
        vis_map = {
            "one-dimensional visualizer": "STATLETVISUALIZE1D",
            "two-dimensional visualizer": "STATLETVISUALIZE2D",
            "three-dimensional visualizer": "STATLETVISUALIZE3D",
            "multivariate visualizer": "STATLETVISUALIZEMV",
            "demographic map": "USMAP",
            "demographic map brushing": "STATLETUSMAP",
            "demographic map visualizer (locations)": "STATLETVISUALIZEUS2",
            "demographic map visualizer (regions)": "STATLETVISUALIZEUS",
        }
        return ("proc_plots_snapstats", "Statlets", [vis_map[low]])

    # DOE
    if low.startswith("doe") or low in {"design of experiments", "design of experiments wizard", "screening design selection"}:
        doe_map = {
            "design of experiments": ["DOECREATE", "DOEFIT"],
            "design of experiments wizard": ["DOEWIZARD"],
            "doe - augment design": ["DOEAUGMENT"],
            "doe - optimize design": ["DOEOPTIMIZE"],
            "doe - multiple response optimization": ["DOEMULTRESPONSE"],
            "doe - screening designs": ["DOE_SCREENING"],
            "doe - response surface designs": ["DOE_RSM"],
            "doe - mixture designs": ["DOE_MIXTURE"],
            "doe - multilevel factorial designs": ["DOE_MULTILEVEL"],
            "doe - single factor categorical designs": ["DOE_SINGLECAT"],
            "doe - multi-factor categorical designs": ["DOE_MULTICAT"],
            "doe - inner-outer arrays": ["DOE_INNEROUTER"],
            "doe - variance component designs": ["DOE_VARCOMP"],
            "screening design selection": ["SCREENINGSELECT"],
        }
        if low in doe_map:
            return ("proc_doe", "DOE", doe_map[low])
        if low.startswith("doe wizard - "):
            tag = re.sub(r"[^A-Z0-9]+", "_", stem[13:].upper()).strip("_")
            return ("proc_doe", "DOE", [f"DOEWIZ_{tag}"])
        return ("proc_doe", "DOE", ["DOECREATE"])

    # Forecasting, Time Series, Life Data, Reliability, Monte Carlo, Kriging
    forecast_exact = {
        "forecasting": ["TSFORECAST"],
        "seasonal adjustment using x-13arima-seats": ["X13ARIMASEATS"],
        "seasonal decomposition": ["TSDECOMP"],
        "time series - descriptive methods": ["TSDESCRIBE"],
        "time series - smoothing": ["TSSMOOTH"],
        "weibull analysis": ["WEIBULL"],
        "life data regression": ["LIFEREG"],
        "cox proportional hazards": ["COXPH"],
        "life tables (intervals)": ["LIFETABLE_INT"],
        "life tables (times)": ["LIFETABLE_TIME"],
        "repairable systems (intervals)": ["REPAIRABLE_INT"],
        "repairable systems (times)": ["REPAIRABLE_TIME"],
        "reliability demonstrationtest plan": ["RELDEMO"],
        "stability study": ["STABILITY"],
        "point processes (one dimensional)": ["POINTPROC"],
        "monte carlo simulation (arima time series models)": ["MC_ARIMA"],
        "monte carlo simulation (general simulation models)": ["MC_GENERAL"],
        "monte carlo simulation (random number generation)": ["MC_RNG"],
        "multivariate normal random numbers": ["MVNORM_RNG"],
        "kriging": ["KRIGING"],
    }
    if low in forecast_exact:
        cat = "Forecast" if low.startswith(("forecast", "seasonal", "time series")) else (
            "Tools" if low.startswith(("monte carlo", "multivariate normal", "kriging")) else "Describe"
        )
        return ("proc_forecast_life", cat, forecast_exact[low])

    # SPC, Capability, Gage, Acceptance Sampling
    spc_exact = {
        "arima charts": ["ARIMACHART"],
        "c chart": ["CCHART"],
        "capability analysis (defects per unit)": ["ATTCAPABILITY2"],
        "capability analysis (percent defective)": ["ATTCAPABILITY1"],
        "capability analysis (variable data)": ["CAPABILITY1", "CAPABILITY2"],
        "capability control chart for attributes": ["CAPCHARTA"],
        "capability control chart for variables": ["CAPCHARTV"],
        "cause-and-effect diagram": ["CAUSEEFFECT"],
        "control chart design": ["CTRLDESIGN"],
        "cost-of-quality trend analysis": ["COQ"],
        "cuscore charts": ["CUSCORECHART"],
        "cusum charts (tabular)": ["TABULARCUSUM"],
        "cusum charts (v-mask)": ["CUSUMCHART"],
        "ewma charts": ["EWMA"],
        "g chart": ["GCHART"],
        "gage linearity and accuracy": ["GAGELINEARITY"],
        "gage studies - analytic method": ["GAGE_ANALYTIC"],
        "gage studies - anova method": ["GAGE_ANOVA"],
        "gage studies - average and range method": ["GAGE_AVGRANGE"],
        "gage studies - glm method": ["GAGE_GLM"],
        "gage studies - range method": ["GAGE_RANGE"],
        "gage studies - risk analysis method": ["GAGE_RISK"],
        "gage studies - signal theory method": ["GAGE_SIGNAL"],
        "gage study setup": ["GAGESETUP"],
        "individuals control charts": ["XCHART"],
        "median and range charts": ["MEDIANRCHART"],
        "mil-std-105e (acceptance sampling for attributes)": ["MILSTD105E"],
        "mil-std-1916 (acceptance sampling for attributes)": ["MILSTD1916_ATTR"],
        "mil-std-1916 (acceptance sampling for variables)": ["MILSTD1916_VAR"],
        "mil-std-414 (acceptance sampling for variables)": ["MILSTD414"],
        "moving average (ma) charts": ["MACHART"],
        "multivariate capability analysis": ["CAPABILITYMVNEW"],
        "multivariate ewma control chart": ["MEWMA"],
        "multivariate t-squared control chart": ["TSQUARED"],
        "multivariate tolerance limits": ["MVTOLERANCE"],
        "np chart": ["NPCHART"],
        "p chart": ["PCHART"],
        "p-prime chart": ["PPRIMECHART"],
        "process mapping": ["PROCESSMAP"],
        "qfd matrix": ["QFD"],
        "run chart": ["RUNCHART"],
        "sequential sampling": ["SEQSAMPLING"],
        "t chart": ["TCHART"],
        "toolwear charts": ["TOOLWEARCHART"],
        "u chart": ["UCHART"],
        "u-prime chart": ["UPRIMECHART"],
        "x-bar and r charts": ["XBARRCHART"],
        "x-bar and s charts": ["XBARSCHART"],
        "x-bar and s-squared charts": ["XBARSSCHART"],
    }
    if low in spc_exact:
        return ("proc_spc", "SPC", spc_exact[low])

    # Relate: Regression, Multivariate & ML
    relate_exact = {
        "calibration models": ["CALIBRATE"],
        "canonical correlations": ["CANONICAL"],
        "classification and regression trees": ["CART"],
        "cluster analysis": ["CLUSTER"],
        "comparison of regression lines": ["COMPAREREG"],
        "correspondence analysis": ["CORRESP"],
        "decision forests": ["FOREST"],
        "discriminant analysis": ["DISCRIM"],
        "factor analysis": ["FACTOR"],
        "k-means clustering": ["KMEANS"],
        "logistic regression": ["LOGISTIC"],
        "multidimensional scaling": ["MDS"],
        "multinomial logistic regression": ["MULTILOGISTIC"],
        "multiple correspondence analysis": ["MCORRESP"],
        "multiple regression": ["MREG"],
        "multivariate normality test": ["MVNORM"],
        "negative binomial regression": ["NEGBINREG"],
        "neural network classifier": ["NNCLASS"],
        "nonlinear regression": ["NONLINREG"],
        "ordinal regression": ["ORDINALREG"],
        "orthogonal regression": ["ORTHOREG"],
        "partial least squares": ["PLS"],
        "piecewise linear regression": ["PIECEWISE"],
        "poisson regression": ["POISSONREG"],
        "polynomial regression": ["POLYREG"],
        "principal components": ["PCA"],
        "probit analysis": ["PROBIT"],
        "quantile regression": ["QUANTILEREG"],
        "regression model selection": ["REGSELECT"],
        "ridge regression": ["RIDGEREG"],
        "simple regression": ["SREG"],
        "support vector machines": ["SVM"],
        "text mining": ["TEXTMINING"],
        "zero inflated count regression": ["ZINB"],
    }
    if low in relate_exact:
        return ("proc_relate", "Relate", relate_exact[low])

    # Compare: Hypothesis Tests, ANOVA, GLM, Equivalence, Sample Size
    compare_exact = {
        "comparison of proportions": ["COMPAREPROPORTIONS"],
        "comparison of rates": ["COMPARERATES"],
        "equivalence & noninferiority tests (2x2 crossover study)": ["EQUIVCROSSED"],
        "equivalence & noninferiority tests (comparing mean to target)": ["EQUIVONE"],
        "equivalence & noninferiority tests (comparing paired samples)": ["EQUIVPAIRED"],
        "equivalence & noninferiority tests (comparing two means)": ["EQUIVTWO"],
        "equivalence & noninferiority tests (comparing two variances)": ["EQUIVVAR2"],
        "equivalence & noninferiority tests (comparing variance to target)": ["EQUIVVAR1"],
        "factorial repeated measures anova": ["RM_FACTORIAL"],
        "general linear models": ["GLM"],
        "hypothesis tests (one sample)": ["HYPTEST1"],
        "hypothesis tests (two samples)": ["HYPTEST2"],
        "item reliability analysis": ["ITEMRELIABILITY"],
        "median polish": ["MEDIANPOLISH"],
        "multifactor anova": ["ANOVA"],
        "multiple sample comparison": ["MULTSAM"],
        "one-way anova": ["ONEWAY"],
        "one-way repeated measures anova": ["RM_ONEWAY"],
        "paired sample comparison": ["PAIRED"],
        "sample size determination (capability indices)": ["SAMSIZECAP"],
        "sample size determination (one sample)": ["SAMSIZE1"],
        "sample size determination (tolerance limits)": ["SAMSIZETOL"],
        "sample size determination (two samples)": ["SAMSIZE2"],
        "two sample comparison": ["TWOSAM"],
        "variance components analysis": ["VARCOMPS"],
    }
    if low in compare_exact:
        return ("proc_compare", "Compare", compare_exact[low])

    # Describe: Descriptive, Categorical, Distributions, Tolerance, Transformations
    describe_exact = {
        "box-cox transformations": ["BOXCOXREG"],
        "contingency tables": ["CONTINGENCY"],
        "crosstabulation": ["CROSSTABS"],
        "distribution fitting (arbitrarily censored data)": ["CENSOREDONEVAR"],
        "distribution fitting (bivariate mixture distributions)": ["MIXTURE_BIV"],
        "distribution fitting (censored data)": ["CENSORED"],
        "distribution fitting (non-normal mixture distributions)": ["MIXTURE_NONNORM"],
        "distribution fitting (uncensored data)": ["DISTFIT"],
        "distribution fitting (univariate mixture distributions)": ["MIXTURE_UNIV"],
        "frequency tables": ["FTABLE"],
        "multiple variable analysis": ["MULTVAR"],
        "one variable analysis": ["ONEVAR"],
        "outlier identification": ["OUTLIERS"],
        "pareto analysis": ["PARETO"],
        "power transformations": ["POWERTRANS"],
        "probability distributions": ["PROBDIST"],
        "rowwise statistics": ["ROWSTATS"],
        "sampling distributions": ["SAMPDIST"],
        "six sigma calculator": ["SIXSIGMA"],
        "statistical tolerance limits": ["TOLERANCELIMS"],
        "statistical tolerance limits (observations)": ["TOLERANCE"],
        "subset analysis": ["SUBSET"],
        "tabulation": ["TABULATION"],
    }
    if low in describe_exact:
        return ("proc_describe", "Describe", describe_exact[low])

    # Dedicated Plots
    plot_exact = {
        "chernoff faces": ["CHERNOFF"],
        "component line chart": ["COMPONENTLINE"],
        "cubic spline": ["CUBICSPLINE"],
        "custom chart": ["CUSTOMCHART"],
        "diamond plot": ["DIAMONDPLOT"],
        "dot diagram": ["DOTDIAGRAM"],
        "factor means plot": ["FACTORMEANS"],
        "frequency histogram": ["HISTOGRAM"],
        "heat map": ["HEATMAP"],
        "high-low-close plot": ["HIGHLOWCLOSE"],
        "likert plot": ["LIKERT"],
        "matrix plot": ["MATRIXPLOT"],
        "multi-vari chart": ["MULTIVARI"],
        "multiple barchart": ["MBARCHART"],
        "multiple box-and-whisker plot": ["MBOXPLOT"],
        "multiple diamond plot": ["MDIAMONDPLOT"],
        "multiple dot diagram": ["MDOTDIAGRAM"],
        "multiple x-y plot": ["MXYPLOT"],
        "multiple x-y-z plot": ["MXYZPLOT"],
        "normal probability plot": ["NORMALPLOT"],
        "ordered waterfall plots": ["WATERFALL_ORD"],
        "parallel coordinates plot": ["PARALLELCOORDS"],
        "piechart": ["PIECHART"],
        "polar coordinates plot": ["POLARPLOT"],
        "population pyramid": ["POPPYRAMID"],
        "probability plots": ["PROBPLOT"],
        "quantile plot": ["QUANTILEPLOT"],
        "radar-spider plot": ["RADARPLOT"],
        "dynamic radar-spider plot": ["RADARPLOT"],
        "dynamic pareto chart": ["PARETO"],
        "sequential waterfall plots": ["WATERFALL_SEQ"],
        "spherical coordinates plot": ["SPHERICALPLOT"],
        "star glyphs and sunray plots": ["STARGLYPHS"],
        "sunflower plot": ["SUNFLOWERPLOT"],
        "surface and contour plots": ["SURFACEPLOT"],
        "ternary plot": ["TERNARYPLOT"],
        "three dimensional waterfall plots": ["WATERFALL_3D"],
        "time series baseline plot": ["BASELINEPLOT"],
        "tornado and butterfly plots": ["TORNADOPLOT"],
        "trellis plots": ["TRELLIS"],
        "venn and euler diagrams": ["VENNEULER"],
        "x plot": ["XPLOT"],
        "x-y plot": ["XYPLOT"],
        "x-y-z plot": ["XYZPLOT"],
    }
    if low in plot_exact:
        return ("proc_plots_snapstats", "Plot", plot_exact[low])

    return ("unclassified", "Other", [re.sub(r"[^A-Z0-9]+", "_", stem.upper()).strip("_")])


def generate_catalog(spec_dir: pathlib.Path) -> dict:
    files = sorted(spec_dir.glob("*.md"), key=lambda p: p.name.lower())
    entries = []
    domain_counts: dict[str, int] = {}
    for f in files:
        domain, menu, proc_ids = classify_spec(f.name)
        domain_counts[domain] = domain_counts.get(domain, 0) + 1
        entries.append({
            "file": f.name,
            "title": f.stem,
            "size_bytes": f.stat().st_size,
            "domain": domain,
            "menu": menu,
            "procedure_ids": proc_ids,
        })

    return {
        "source_dir": str(spec_dir),
        "total_specs": len(entries),
        "domain_counts": dict(sorted(domain_counts.items())),
        "unique_procedure_ids": sorted({pid for e in entries for pid in e["procedure_ids"]}),
        "specs": entries,
    }


def verify_catalog(catalog: dict, statcli_path: pathlib.Path | None) -> int:
    """statcli_path None: scan the sources."""
    registered: set[str] = set()
    if statcli_path is not None:
        try:
            res = subprocess.run([str(statcli_path), "list", "--json"], capture_output=True,
                                 encoding="utf-8", timeout=120, check=True)
            registered = {item["id"].upper() for item in json.loads(res.stdout)}
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            print(f"ERROR: cannot list procedures with {statcli_path}: {exc}", file=sys.stderr)
            return 2
    else:
        for cpp in (REPO_ROOT / "libs").rglob("*.cpp"):
            text = cpp.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r'meta\.id\s*=\s*"([A-Z0-9_]+)"', text):
                registered.add(m.group(1))
            for m in re.finditer(r'\bmake_meta\s*\(\s*"([A-Z0-9_]+)"', text):
                registered.add(m.group(1))

    expected = {pid.upper() for pid in catalog["unique_procedure_ids"]}
    missing = sorted(expected - registered)
    extra = sorted(registered - expected)
    print(f"Specs indexed: {catalog['total_specs']}")
    print(f"Expected procedure IDs: {len(expected)}")
    print(f"Registered procedure IDs: {len(registered)}")
    print(f"Missing ({len(missing)}): {missing}")
    print(f"Extra ({len(extra)}): {extra}")
    return 0 if not missing else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="check only, write nothing")
    parser.add_argument("--statcli", type=pathlib.Path, default=DEFAULT_STATCLI)
    parser.add_argument("--scan-sources", action="store_true")
    parser.add_argument("--spec-dir", type=pathlib.Path, default=SPEC_DIR)
    parser.add_argument("--out", type=pathlib.Path, default=OUT_PATH)
    args = parser.parse_args()

    catalog = generate_catalog(args.spec_dir)
    if not catalog["specs"]:
        print(f"ERROR: no specification files (*.md) in {args.spec_dir}", file=sys.stderr)
        return 2
    if args.verify:
        return verify_catalog(catalog, None if args.scan_sources else args.statcli)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    print(f"Wrote {args.out} ({catalog['total_specs']} specs, {len(catalog['unique_procedure_ids'])} unique proc IDs)")
    print("Domain counts:", json.dumps(catalog["domain_counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
