#!/usr/bin/env python3
"""
StatStudio Verification & Numerical Oracle Suite.

1. Exhaustive Smoke Check across every registered procedure (via `statcli list --json`
   and `statcli describe <ID> --json`), verifying exit code 0, valid JSON, non-empty
   tables or plots, plus `--html` export on a representative subset.
2. Numerical Oracle comparing 22 flagship procedures against NumPy / SciPy /
   Statsmodels / scikit-learn reference implementations on deterministic datasets.

Usage:
    python tools/oracle_verify.py [--statcli PATH] [--skip-smoke] [--skip-oracle] [--report PATH]

Exits 1 if any smoke, HTML or oracle check fails. A run with --skip-* writes a report
only when --report is given, so that docs/ORACLE_REPORT.md always describes a full run.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import optimize, stats

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    HAS_STATSMODELS = True
except ImportError as exc:
    HAS_STATSMODELS = False
    STATSMODELS_ERR = str(exc)

try:
    from sklearn.cluster import KMeans
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score, silhouette_score
    HAS_SKLEARN = True
except ImportError as exc:
    HAS_SKLEARN = False
    SKLEARN_ERR = str(exc)

REPO_ROOT = Path(__file__).resolve().parent.parent
# ST_STATCLI, else the msvc-local preset under ST_BUILD_ROOT, which defaults to
# the build folder next to the repository.
DEFAULT_STATCLI = os.environ.get("ST_STATCLI") or str(
    Path(os.environ.get("ST_BUILD_ROOT") or REPO_ROOT.parent / "build")
    / "msvc-local" / "bin" / ("statcli.exe" if os.name == "nt" else "statcli")
)
DEFAULT_REPORT = REPO_ROOT / "docs" / "ORACLE_REPORT.md"

HTML_SUBSET = [
    "ONEVAR", "TWOSAM", "SREG", "LOGISTIC", "PCA",
    "XBARRCHART", "CAPABILITY1", "TSDESCRIBE", "WEIBULL", "DOEFIT",
]


@dataclass
class SmokeResult:
    proc_id: str
    category: str
    status: str  # PASS, FAIL
    tables: int = 0
    plots: int = 0
    message: str = ""
    args_used: str = ""


@dataclass
class OracleMetric:
    proc_id: str
    metric: str
    statstudio: Optional[float]
    python_ref: Optional[float]
    diff: Optional[float]
    tol: float
    status: str  # PASS, FAIL, SKIP
    note: str = ""


def write_csv(path: Path, columns: Dict[str, List[Any]]) -> None:
    keys = list(columns.keys())
    n = len(columns[keys[0]])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for i in range(n):
            writer.writerow([columns[k][i] for k in keys])


def run_cli(statcli: str, args: List[str], timeout: int = 45) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [statcli] + args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def run_proc_json(
    statcli: str,
    proc_id: str,
    csv_path: Path,
    inputs: Dict[str, str],
    opts: Optional[Dict[str, Any]] = None,
    timeout: int = 45,
) -> Tuple[Optional[Dict[str, Any]], str]:
    cmd = ["run", proc_id, "--data", str(csv_path)]
    for k, v in inputs.items():
        cmd.extend(["--input", f"{k}={v}"])
    if opts:
        for k, v in opts.items():
            if isinstance(v, bool):
                vstr = "true" if v else "false"
            else:
                vstr = str(v)
            cmd.extend(["--opt", f"{k}={vstr}"])
    cmd.append("--json")
    try:
        cp = run_cli(statcli, cmd, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"TIMEOUT ({timeout}s)"
    except Exception as exc:
        return None, f"EXCEPTION: {exc}"
    if cp.returncode != 0:
        err = (cp.stderr.strip() or cp.stdout.strip()).replace("\n", " | ")
        return None, f"exit={cp.returncode}: {err[:240]}"
    try:
        data = json.loads(cp.stdout)
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc} | stdout={cp.stdout[:180]!r}"
    return data, ""


def table_by_key(data: Dict[str, Any], key: str) -> Optional[Dict[str, Any]]:
    for t in data.get("tables", []):
        if t.get("key") == key:
            return t
    return None


def find_table_cell(
    table: Optional[Dict[str, Any]],
    row_match: str,
    col_header: str,
    row_col: int = 0,
) -> Optional[float]:
    if not table:
        return None
    headers = table.get("headers", [])
    col_idx: Optional[int] = None
    col_low = col_header.lower()
    for i, h in enumerate(headers):
        if str(h).lower() == col_low:
            col_idx = i
            break
    if col_idx is None:
        for i, h in enumerate(headers):
            if col_low in str(h).lower():
                col_idx = i
                break
    if col_idx is None:
        return None
    rm_low = row_match.lower()
    for row in table.get("rows", []):
        if row_col < len(row) and str(row[row_col]).lower() == rm_low:
            return _to_float(row[col_idx]) if col_idx < len(row) else None
    for row in table.get("rows", []):
        if row_col < len(row) and rm_low in str(row[row_col]).lower():
            return _to_float(row[col_idx]) if col_idx < len(row) else None
    return None


def find_kv_in_any_table(data: Dict[str, Any], label_substr: str) -> Optional[float]:
    target = label_substr.lower()
    for t in data.get("tables", []):
        for row in t.get("rows", []):
            if len(row) >= 2 and isinstance(row[0], str) and target in row[0].lower():
                val = _to_float(row[1])
                if val is not None:
                    return val
    return None


def _to_float(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip().rstrip("%")
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def build_smoke_csv(path: Path) -> None:
    rng = np.random.default_rng(12345)
    n = 60
    idx = np.arange(n, dtype=float)
    x1 = np.round(idx * 0.5 + rng.normal(0.0, 0.3, n), 4)
    x2 = np.round(np.sin(idx * 0.35) * 4.0 + 5.0 + rng.normal(0.0, 0.4, n), 4)
    x3 = np.round(np.cos(idx * 0.25) * 3.0 + 10.0 + rng.normal(0.0, 0.5, n), 4)
    x = x1
    y = np.round(5.0 + 1.8 * x1 - 0.6 * x2 + rng.normal(0.0, 0.8, n), 4)
    z = np.round(10.0 + 0.5 * x1 + 0.7 * x2 + rng.normal(0.0, 0.5, n), 4)
    time_col = np.round(np.linspace(1.0, 60.0, n), 2)
    event = [1 if rng.random() > 0.25 else 0 for _ in range(n)]
    cens = [0 if e == 1 else 1 for e in event]
    count = [int(max(0, round(v))) for v in np.exp(0.8 + 0.04 * idx + rng.normal(0.0, 0.3, n))]
    count_zero = [0 if i % 3 == 0 else int(max(1, c)) for i, c in enumerate(count)]
    total = [int(20 + (i % 5) * 2) for i in range(n)]
    defects = [int(min(total[i], max(0, round(rng.poisson(3.0))))) for i in range(n)]
    lower = np.round(y - 2.5, 4)
    upper = np.round(y + 2.5, 4)
    subgroup = [(i // 5) + 1 for i in range(n)]
    close_p = np.round(100.0 + np.cumsum(rng.normal(0.2, 1.2, n)), 3)
    open_p = np.round(close_p + rng.normal(0.0, 0.5, n), 3)
    high_p = np.round(np.maximum(open_p, close_p) + np.abs(rng.normal(0.8, 0.3, n)), 3)
    low_p = np.round(np.minimum(open_p, close_p) - np.abs(rng.normal(0.8, 0.3, n)), 3)
    direction = np.round((idx * 23.0) % 360.0, 2)
    spd = np.round(np.abs(rng.normal(8.0, 2.5, n)), 3)
    a_col = np.round(rng.normal(50.0, 4.0, n), 4)
    b_col = np.round(rng.normal(53.0, 4.2, n), 4)
    c_col = np.round(rng.normal(48.0, 3.8, n), 4)
    before = np.round(a_col, 4)
    after = np.round(a_col + rng.normal(2.2, 1.5, n), 4)
    freq = [int(1 + (i % 7)) for i in range(n)]
    ref = np.round(a_col, 4)
    obs = np.round(a_col + rng.normal(0.3, 0.8, n), 4)
    stage = [1 if i < 30 else 2 for i in range(n)]
    cost = np.round(np.abs(rng.normal(120.0, 25.0, n)), 2)

    group = ["G1" if i % 2 == 0 else "G2" for i in range(n)]
    factor_a = ["A1" if (i % 4) < 2 else "A2" for i in range(n)]
    factor_b = ["B1" if i % 2 == 0 else "B2" for i in range(n)]
    part = [f"P{((i // 3) % 5) + 1}" for i in range(n)]
    operator = [f"Op{(i % 3) + 1}" for i in range(n)]
    category = [f"Cat{(i % 4) + 1}" for i in range(n)]
    us_states = ["CA", "TX", "NY", "FL", "IL", "PA", "OH", "GA", "NC", "MI", "NJ", "VA"]
    state = [us_states[i % len(us_states)] for i in range(n)]
    binary = ["OK" if i % 3 != 0 else "NG" for i in range(n)]
    likert = [str((i % 5) + 1) for i in range(n)]
    subject = [f"S{(i % 15) + 1}" for i in range(n)]
    period = [f"Per{(i % 2) + 1}" for i in range(n)]
    seq = ["AB" if i % 2 == 0 else "BA" for i in range(n)]
    batch = [f"Batch{(i % 4) + 1}" for i in range(n)]
    treat = ["T1" if i % 3 == 0 else ("T2" if i % 3 == 1 else "T3") for i in range(n)]
    text_pool = [
        "statistical quality control process capability chart",
        "regression model analysis variance hypothesis test",
        "experimental design factorial response surface optimization",
        "reliability survival weibull hazard censoring analysis",
        "time series forecast seasonal arima exponential smoothing",
        "multivariate principal component cluster discriminant analysis",
    ]
    text_col = [text_pool[i % len(text_pool)] for i in range(n)]
    dates = [(dt.date(2025, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(n)]

    # Attribute gage study: Part x Operator with 4 trials each. Parts at or below 1 are
    # accepted by everyone, those above 2 by nobody, the one between by some.
    part_ref = [float(((i // 3) % 5) + 1) - 0.5 for i in range(n)]
    appraisal = [1 if r < 1.0 else (i % 2 if r < 2.0 else 0) for i, r in enumerate(part_ref)]
    # Analytic method: 20 trials for each of eight reference values, other rows blank
    counts_of_20 = [0, 2, 5, 9, 13, 16, 19, 20]
    ref_value = [0.05 * i if i < 8 else "" for i in range(n)]
    # The first 15 rows measure every part once by every operator.
    one_pass = [v if i < 15 else "" for i, v in enumerate(obs.tolist())]
    accepts = [counts_of_20[i] if i < 8 else "" for i in range(n)]

    # Crossover study: 30 subjects, one row for each of the two periods
    cross_subject = [f"C{i // 2 + 1}" for i in range(n)]
    cross_period = [i % 2 + 1 for i in range(n)]
    cross_seq = ["AB" if (i // 2) % 2 == 0 else "BA" for i in range(n)]

    columns: Dict[str, List[Any]] = {
        "X": x.tolist(),
        "Y": y.tolist(),
        "Z": z.tolist(),
        "X1": x1.tolist(),
        "X2": x2.tolist(),
        "X3": x3.tolist(),
        "Time": time_col.tolist(),
        "Event": event,
        "Count": count,
        "CountZ": count_zero,
        "Total": total,
        "Defects": defects,
        "Lower": lower.tolist(),
        "Upper": upper.tolist(),
        "Subgroup": subgroup,
        "Open": open_p.tolist(),
        "High": high_p.tolist(),
        "Low": low_p.tolist(),
        "Close": close_p.tolist(),
        "Dir": direction.tolist(),
        "Spd": spd.tolist(),
        "A": a_col.tolist(),
        "B": b_col.tolist(),
        "C": c_col.tolist(),
        "Set1": "placeholder",
        "Set2": "placeholder",
        "Freq": freq,
        "Ref": ref.tolist(),
        "Obs": obs.tolist(),
        "Stage": stage,
        "Before": before.tolist(),
        "After": after.tolist(),
        "Cens": cens,
        "Cost": cost.tolist(),
        "Date": dates,
        "Group": group,
        "FactorA": factor_a,
        "FactorB": factor_b,
        "Part": part,
        "Operator": operator,
        "Category": category,
        "State": state,
        "Binary": binary,
        "Likert": likert,
        "Subject": subject,
        "Period": period,
        "Seq": seq,
        "Text": text_col,
        "Batch": batch,
        "Treat": treat,
        "PartRef": part_ref,
        "Appraisal": appraisal,
        "RefValue": ref_value,
        "Accepts": accepts,
        "OnePass": one_pass,
        "CrossSubject": cross_subject,
        "CrossPeriod": cross_period,
        "CrossSeq": cross_seq,
    }
    columns["Set1"] = x1.tolist()
    columns["Set2"] = x2.tolist()
    write_csv(path, columns)


def _pick_input_value(proc_id: str, spec: Dict[str, Any], used_idx: int) -> Optional[str]:
    key = spec["key"]
    k_low = key.lower()
    kind = spec["kind"]
    default_val = spec.get("default_value", "")
    required = spec.get("required", False)

    # Skip optional inputs unless they are critical (e.g. TWOSAM Sample1/Sample2)
    if not required and not (proc_id == "TWOSAM" and k_low in ("sample1", "sample2")):
        return None

    if kind == "ScalarNumber":
        return default_val if default_val else "1.0"
    if kind == "Integer":
        return default_val if default_val else "5"
    if kind == "Expression":
        return default_val if default_val else "x^2"
    if kind == "DateTimeColumn":
        return "Date"

    # Special semantic matches by key name
    semantic_map: List[Tuple[Tuple[str, ...], str]] = [
        (("text", "doc", "document", "corpus"), "Text"),
        (("censor",), "Cens"),  # 0 = failure, 1 = censored
        (("event", "status", "failed"), "Event"),
        (("subgroup", "sampleid"), "Subgroup"),
        (("freq", "weight", "count_freq"), "Freq"),
        (("defect", "nonconform", "count", "failure"), "Defects"),
        (("total", "sample_size", "trials", "denominator", "inspected", "unit"), "Total"),
        (("lower", "lsl", "min", "left"), "Lower"),
        (("upper", "usl", "max", "right"), "Upper"),
        (("open",), "Open"),
        (("high",), "High"),
        (("low",), "Low"),
        (("close",), "Close"),
        (("dir", "angle", "bearing", "azimuth"), "Dir"),
        (("spd", "speed", "magnitude", "velocity"), "Spd"),
        (("before", "pre"), "Before"),
        (("after", "post"), "After"),
        (("ref", "standard", "true", "target"), "Ref"),
        (("obs", "meas", "actual"), "Obs"),
        (("stage", "phase"), "Stage"),
        (("cost", "price", "loss"), "Cost"),
        (("part", "item", "unit_id"), "Part"),
        (("oper", "appraiser", "rater", "judge"), "Operator"),
        (("subj", "block", "patient"), "Subject"),
        (("period",), "Period"),
        (("seq",), "Seq"),
        (("batch", "lot"), "Batch"),
        (("treat",), "Treat"),
        (("time", "date", "index", "t"), "Time"),
        (("likert", "rating", "ord"), "Likert"),
        (("row",), "FactorA"),
        (("col",), "FactorB"),
        (("set1",), "X1,X2"),
        (("set2",), "X3,Y"),
        (("sample1", "data1", "x1", "group1", "var1"), "A"),
        (("sample2", "data2", "x2", "group2", "var2"), "B"),
    ]

    if kind == "NumericColumnList":
        if "set1" in k_low:
            return "X1,X2"
        if "set2" in k_low:
            return "X3,Y"
        if "factor" in k_low:
            return "X1,X2"
        if "predictor" in k_low or k_low == "x":
            return "X1,X2,X3"
        if "var" in k_low or "data" in k_low or "cols" in k_low or "columns" in k_low:
            return "A,B,C"
        return "X1,X2,X3"

    if kind == "AnyColumnList":
        if "factor" in k_low:
            return "FactorA,FactorB"
        if "predictor" in k_low or k_low == "x":
            return "X1,X2"
        if "var" in k_low or "cols" in k_low or "columns" in k_low:
            return "FactorA,FactorB,Group"
        return "FactorA,FactorB"

    if kind == "CategoricalColumn":
        for pats, col in semantic_map:
            if any(p in k_low for p in pats):
                if col in ("Group", "FactorA", "FactorB", "Part", "Operator", "Category", "State", "Likert", "Subject", "Period", "Seq", "Text", "Batch", "Treat"):
                    return col
        cat_cycle = ["Group", "FactorA", "FactorB", "Category"]
        return cat_cycle[used_idx % len(cat_cycle)]

    # NumericColumn or AnyColumn
    for pats, col in semantic_map:
        if any(p == k_low or p in k_low for p in pats):
            if proc_id == "ZINB" and k_low == "y":
                return "CountZ"
            if proc_id in ("POISSONREG", "NEGBINREG") and k_low == "y":
                return "Count"
            if kind == "NumericColumn" and col in ("Text", "Group", "FactorA", "FactorB", "Part", "Operator", "Category", "State", "Likert", "Subject", "Period", "Seq", "Batch", "Treat"):
                continue
            return col

    if kind == "AnyColumn":
        if proc_id in ("LOGISTIC", "FOREST", "SVM", "NNCLASS") and k_low == "y":
            return "Binary"
        if k_low in ("group", "factor", "category", "class", "label", "by"):
            return "Group"
        if k_low == "y":
            return "Y"
        if k_low == "x":
            return "X1"
        if k_low == "z":
            return "Z"
        return ["A", "B", "Group", "FactorA"][used_idx % 4]

    # Default NumericColumn mapping
    if k_low == "y":
        return "Y"
    if k_low == "x":
        return "X"
    if k_low == "z":
        return "Z"
    if k_low in ("dose",):
        return "X1"
    if k_low in ("response",):
        return "Defects"
    if "data" in k_low or "value" in k_low or "var" in k_low:
        return ["A", "B", "C", "X1"][used_idx % 4]
    return ["X1", "X2", "X3", "Y", "Z"][used_idx % 5]


def _pick_options(proc_id: str, opt_specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    opts: Dict[str, Any] = {}
    if proc_id == "CAPABILITY1":
        opts["LSL"] = "40"
        opts["USL"] = "60"
        opts["Target"] = "50"
    elif proc_id in ("ACCEPTCHART", "CAPCHARTV"):
        opts["LSL"] = "30"
        opts["USL"] = "70"
    elif proc_id in ("SNAPCAPABILITY", "STATLETCAPABILITY"):
        opts["lsl"] = "30"
        opts["usl"] = "70"
    elif proc_id == "EQUIVCROSSED":
        opts["LowerLimit"] = "-5"
        opts["UpperLimit"] = "5"
    elif proc_id in ("PYTHON_EXEC", "R_EXEC"):
        # Without --allow-scripts the report says that nothing was run.
        opts["script"] = "print(1)"
    elif proc_id == "CAPABILITYMVNEW":
        opts["LSLList"] = "30,30,30"
        opts["USLList"] = "70,70,70"
    elif proc_id == "CAPABILITY2":
        opts["LSL"] = "40"
        opts["USL"] = "60"
    elif proc_id == "MULTINOMIAL":
        opts["k"] = 3
    elif proc_id == "PROBIT":
        opts["confidence"] = 95.0
    elif proc_id == "FOREST":
        opts["n_trees"] = 10
    elif proc_id == "NNCLASS":
        opts["epochs"] = 20
        opts["hidden_units"] = 4
    elif proc_id == "MULTILOGISTIC":
        opts["max_iter"] = 50
    return opts


def smoke_one(statcli: str, meta: Dict[str, Any], csv_path: Path) -> SmokeResult:
    pid = meta["id"]
    cat = meta.get("category", "")
    cp = run_cli(statcli, ["describe", pid, "--json"])
    if cp.returncode != 0:
        return SmokeResult(pid, cat, "FAIL", message=f"describe failed: {cp.stderr.strip()[:200]}")
    try:
        desc = json.loads(cp.stdout)
    except json.JSONDecodeError as exc:
        return SmokeResult(pid, cat, "FAIL", message=f"describe invalid JSON: {exc}")

    inputs: Dict[str, str] = {}
    used = 0
    for fspec in desc.get("inputs", []):
        val = _pick_input_value(pid, fspec, used)
        if val is not None:
            inputs[fspec["key"]] = val
            used += 1

    # Ensure well-known special procedures get clean inputs
    if pid == "ZINB":
        inputs = {"Y": "CountZ", "X": "X1"}
    elif pid in ("POISSONREG", "NEGBINREG"):
        inputs = {"Y": "Count", "X": "X1,X2"}
    elif pid == "PROBIT":
        inputs = {"Dose": "X1", "Response": "Defects", "Total": "Total"}
    elif pid == "LOGISTIC":
        inputs = {"Y": "Binary", "X": "X1,X2"}
    elif pid == "MULTILOGISTIC":
        inputs = {"Y": "Treat", "X": "X1,X2"}
    elif pid == "ORDINALREG":
        inputs = {"Y": "Likert", "X": "X1,X2"}
    elif pid == "CONTINGENCY":
        inputs = {"RowVar": "FactorA", "ColVar": "FactorB"}
    elif pid == "CORRESP":
        inputs = {"RowVar": "FactorA", "ColVar": "FactorB"}
    elif pid == "TEXTMINING":
        inputs = {"Text": "Text"}
    elif pid == "TWOSAM":
        inputs = {"Sample1": "A", "Sample2": "B"}
    elif pid == "PAIRED":
        inputs = {"Sample1": "Before", "Sample2": "After"}
    elif pid == "EQUIVPAIRED":
        inputs = {"Sample1": "Before", "Sample2": "After"}
    elif pid == "EQUIVCROSSED":
        inputs = {"Y": "A", "Subject": "CrossSubject", "Period": "CrossPeriod", "Sequence": "CrossSeq"}
    elif pid == "RM_FACTORIAL":
        inputs = {"Y": "A", "Subject": "CrossSubject", "WithinFactor": "CrossPeriod"}
    elif pid == "TOLERANCELIMS":
        inputs = {"Data": "A"}
    elif pid == "TERNARYPLOT":
        inputs = {"A": "A", "B": "B", "C": "C"}
    elif pid == "TORNADOPLOT":
        inputs = {"Left": "Defects", "Right": "Total"}
    elif pid in ("GAGE_ANOVA", "GAGE_AVGRANGE", "GAGE_GLM"):
        inputs = {"Measurement": "Obs", "Part": "Part", "Operator": "Operator"}
    elif pid == "WEIBULL":
        inputs = {"Time": "Time", "Censoring": "Cens"}
    elif pid in ("COXPH", "LIFEREG"):
        inputs = {"Time": "Time", "Censoring": "Cens", "Predictors": "X1,X2"}
    elif pid == "X13ARIMASEATS":
        inputs = {"Data": "Close"}  # the Time column is an exact line, which has nothing to estimate
    elif pid == "CANONICAL":
        inputs = {"Set1": "X1,X2", "Set2": "X3,Y"}
    elif pid == "GLM":
        inputs = {"Y": "Y", "Factors": "FactorA,FactorB", "Covariates": "X1"}
    elif pid == "GAGE_RANGE":
        inputs = {"Measurement": "OnePass", "Part": "Part", "Operator": "Operator"}
    elif pid == "TOOLWEARCHART":
        inputs = {"Data": "Y", "Time": "Time"}
    elif pid == "GAGE_RISK":
        inputs = {"Measurement": "Appraisal", "Part": "Part", "Operator": "Operator"}
    elif pid == "GAGE_SIGNAL":
        inputs = {"Measurement": "Appraisal", "Part": "Part", "Operator": "Operator", "Reference": "PartRef"}
    elif pid == "GAGE_ANALYTIC":
        inputs = {"Reference": "RefValue", "AcceptCount": "Accepts"}
    elif pid in ("MEDIANPOLISH", "RM_ONEWAY"):
        inputs = {"Data": "A,B,C"}
    elif pid in ("STATLETUSMAP", "STATLETVISUALIZEUS", "STATLETVISUALIZEUS2", "USMAP"):
        inputs = {"Region": "State", "Value": "Cost"}

    opts = _pick_options(pid, desc.get("options", []))
    args_str = " ".join(f"{k}={v}" for k, v in inputs.items())

    data, err = run_proc_json(statcli, pid, csv_path, inputs, opts, timeout=45)
    if data is None:
        return SmokeResult(pid, cat, "FAIL", message=err, args_used=args_str)

    n_tables = len(data.get("tables", []))
    n_plots = len(data.get("plots", []))
    if n_tables == 0 and n_plots == 0:
        return SmokeResult(pid, cat, "FAIL", 0, 0, "empty tables AND plots", args_str)
    return SmokeResult(pid, cat, "PASS", n_tables, n_plots, "", args_str)


def run_smoke_suite(statcli: str, tmpdir: Path) -> Tuple[List[SmokeResult], List[Tuple[str, bool, str]]]:
    cp = run_cli(statcli, ["list", "--json"])
    if cp.returncode != 0:
        raise RuntimeError(f"statcli list --json failed: {cp.stderr}")
    procs = json.loads(cp.stdout)

    csv_path = tmpdir / "smoke_data.csv"
    build_smoke_csv(csv_path)

    results: List[SmokeResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(smoke_one, statcli, meta, csv_path) for meta in procs]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    results.sort(key=lambda r: (r.category, r.proc_id))

    # HTML export smoke check on representative subset
    html_checks: List[Tuple[str, bool, str]] = []
    html_inputs: Dict[str, Tuple[Dict[str, str], Dict[str, Any]]] = {
        "ONEVAR": ({"Data": "A"}, {}),
        "TWOSAM": ({"Sample1": "A", "Sample2": "B"}, {}),
        "SREG": ({"Y": "Y", "X": "X1"}, {}),
        "LOGISTIC": ({"Y": "Binary", "X": "X1,X2"}, {}),
        "PCA": ({"Variables": "X1,X2,X3"}, {}),
        "XBARRCHART": ({"Data": "A", "Subgroup": "Subgroup"}, {}),
        "CAPABILITY1": ({"Data": "A"}, {"LSL": "40", "USL": "60", "Target": "50"}),
        "TSDESCRIBE": ({"Data": "Close"}, {}),
        "WEIBULL": ({"Time": "Time", "Censoring": "Cens"}, {}),
        "DOEFIT": ({"Y": "Y", "Factors": "X1,X2"}, {}),
    }
    for pid in HTML_SUBSET:
        out_html = tmpdir / f"{pid}.html"
        ins, opts = html_inputs[pid]
        cmd = ["run", pid, "--data", str(csv_path)]
        for k, v in ins.items():
            cmd.extend(["--input", f"{k}={v}"])
        for k, v in opts.items():
            cmd.extend(["--opt", f"{k}={v}"])
        cmd.extend(["--html", str(out_html)])
        cp_h = run_cli(statcli, cmd, timeout=45)
        ok = cp_h.returncode == 0 and out_html.exists() and out_html.stat().st_size > 200
        msg = f"{out_html.stat().st_size} bytes" if ok else f"exit={cp_h.returncode}: {cp_h.stderr.strip()[:120]}"
        html_checks.append((pid, ok, msg))

    return results, html_checks


def check_metric(
    proc_id: str,
    metric: str,
    ss_val: Optional[float],
    ref_val: float,
    tol: float,
    note: str = "",
) -> OracleMetric:
    if ss_val is None or not math.isfinite(ss_val):
        return OracleMetric(proc_id, metric, ss_val, ref_val, None, tol, "FAIL", note or "missing scalar/table value")
    diff = abs(ss_val - ref_val)
    status = "PASS" if diff <= tol else "FAIL"
    return OracleMetric(proc_id, metric, ss_val, ref_val, diff, tol, status, note)


def _coxph_breslow_fit(time: np.ndarray, event: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Maximize exact Cox PH Breslow partial log-likelihood via Newton/BFGS."""
    order = np.argsort(time)
    t = time[order]
    e = event[order]
    Xs = X[order]
    n, p = Xs.shape

    def neg_partial_ll(beta: np.ndarray) -> float:
        eta = np.clip(Xs @ beta, -30.0, 30.0)
        exp_eta = np.exp(eta)
        risk_sum = np.cumsum(exp_eta[::-1])[::-1]
        ll = 0.0
        for i in range(n):
            if e[i] > 0.5:
                # Tied risk set starts at first index j with t[j] == t[i]
                first = int(np.searchsorted(t, t[i], side="left"))
                ll += eta[i] - math.log(max(risk_sum[first], 1e-300))
        return -ll

    res = optimize.minimize(neg_partial_ll, np.zeros(p), method="BFGS")
    return res.x


def _ordinary_kriging_predict(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    qx: np.ndarray,
    qy: np.ndarray,
    nugget: float,
    sill: float,
    rng_val: float,
) -> np.ndarray:
    """Spherical ordinary kriging reference predictor."""
    n = len(xs)
    c_total = sill + nugget

    def cov(h: np.ndarray) -> np.ndarray:
        hr = h / rng_val
        gamma = np.where(
            h <= 1e-12,
            0.0,
            np.where(h < rng_val, nugget + sill * (1.5 * hr - 0.5 * hr ** 3), c_total),
        )
        return c_total - gamma

    dx = xs[:, None] - xs[None, :]
    dy = ys[:, None] - ys[None, :]
    H = np.hypot(dx, dy)
    A = np.ones((n + 1, n + 1))
    A[:n, :n] = cov(H)
    np.fill_diagonal(A[:n, :n], c_total)
    A[n, n] = 0.0
    rhs_base = np.ones(n + 1)

    preds = np.empty(len(qx))
    for i in range(len(qx)):
        h0 = np.hypot(xs - qx[i], ys - qy[i])
        rhs_base[:n] = cov(h0)
        w = np.linalg.solve(A, rhs_base)
        preds[i] = float(np.dot(w[:n], zs))
    return preds


def run_oracle_suite(statcli: str, tmpdir: Path) -> List[OracleMetric]:
    metrics: List[OracleMetric] = []

    # 1. ONEVAR
    x_ov = np.array([12.4, 15.1, 14.3, 18.2, 13.7, 16.5, 19.0, 14.8, 17.2, 15.9, 13.2, 16.8, 15.4, 17.7, 14.0])
    p_ov = tmpdir / "o_onevar.csv"
    write_csv(p_ov, {"Data": x_ov.tolist()})
    d, err = run_proc_json(statcli, "ONEVAR", p_ov, {"Data": "Data"})
    if d:
        sc = d.get("scalars", {})
        metrics.append(check_metric("ONEVAR", "mean", sc.get("mean"), float(np.mean(x_ov)), 1e-6))
        metrics.append(check_metric("ONEVAR", "stddev", sc.get("stddev"), float(np.std(x_ov, ddof=1)), 1e-6))
        metrics.append(check_metric("ONEVAR", "median", sc.get("median"), float(np.median(x_ov)), 1e-6))
        metrics.append(check_metric("ONEVAR", "min", sc.get("min"), float(np.min(x_ov)), 1e-6))
        metrics.append(check_metric("ONEVAR", "max", sc.get("max"), float(np.max(x_ov)), 1e-6))
    else:
        metrics.append(OracleMetric("ONEVAR", "run", None, None, None, 0, "FAIL", err))

    # 2. TWOSAM
    s1 = np.array([23.1, 24.5, 22.8, 25.2, 23.9, 24.1, 22.4, 25.6, 23.7, 24.8])
    s2 = np.array([19.8, 21.2, 20.4, 22.1, 19.5, 20.9, 21.7, 20.1, 22.3, 20.6])
    p_ts = tmpdir / "o_twosam.csv"
    write_csv(p_ts, {"S1": s1.tolist(), "S2": s2.tolist()})
    d, err = run_proc_json(statcli, "TWOSAM", p_ts, {"Sample1": "S1", "Sample2": "S2"}, {"EqualVar": True})
    if d:
        sc = d.get("scalars", {})
        tt = stats.ttest_ind(s1, s2, equal_var=True)
        metrics.append(check_metric("TWOSAM", "t_stat", sc.get("t_stat", sc.get("t")), float(tt.statistic), 1e-5))
        metrics.append(check_metric("TWOSAM", "p_value", sc.get("p_value", sc.get("p")), float(tt.pvalue), 1e-5))
        metrics.append(check_metric("TWOSAM", "diff", sc.get("diff", sc.get("mean_diff")), float(np.mean(s1) - np.mean(s2)), 1e-5))
    else:
        metrics.append(OracleMetric("TWOSAM", "run", None, None, None, 0, "FAIL", err))

    # 3. PAIRED
    b1 = np.array([82.0, 78.5, 90.2, 85.1, 76.4, 88.0, 91.3, 79.8, 84.6, 87.2])
    b2 = np.array([85.4, 80.1, 92.8, 86.0, 79.2, 91.5, 93.0, 82.4, 87.9, 89.1])
    p_pa = tmpdir / "o_paired.csv"
    write_csv(p_pa, {"Before": b1.tolist(), "After": b2.tolist()})
    d, err = run_proc_json(statcli, "PAIRED", p_pa, {"Sample1": "Before", "Sample2": "After"})
    if d:
        sc = d.get("scalars", {})
        pt = stats.ttest_rel(b1, b2)
        metrics.append(check_metric("PAIRED", "t_stat", sc.get("t_stat", sc.get("t")), float(pt.statistic), 1e-5))
        metrics.append(check_metric("PAIRED", "p_value", sc.get("p_value", sc.get("p")), float(pt.pvalue), 1e-5))
    else:
        metrics.append(OracleMetric("PAIRED", "run", None, None, None, 0, "FAIL", err))

    # 4. ONEWAY
    g1 = [10.2, 11.4, 9.8, 10.9, 11.1, 10.5]
    g2 = [13.5, 14.2, 12.9, 13.8, 14.0, 13.1]
    g3 = [15.8, 16.4, 15.1, 16.9, 15.5, 16.2]
    p_ow = tmpdir / "o_oneway.csv"
    write_csv(p_ow, {"G1": g1, "G2": g2, "G3": g3})
    d, err = run_proc_json(statcli, "ONEWAY", p_ow, {"Data": "G1,G2,G3"})
    if d:
        sc = d.get("scalars", {})
        ow = stats.f_oneway(g1, g2, g3)
        metrics.append(check_metric("ONEWAY", "f_stat", sc.get("f_stat", sc.get("F")), float(ow.statistic), 1e-4))
        metrics.append(check_metric("ONEWAY", "p_value", sc.get("p_value", sc.get("p")), float(ow.pvalue), 1e-5))
    else:
        metrics.append(OracleMetric("ONEWAY", "run", None, None, None, 0, "FAIL", err))

    # 5. ANOVA (balanced 2x2 factorial)
    fa = ["L", "L", "L", "L", "L", "L", "H", "H", "H", "H", "H", "H"]
    fb = ["X", "X", "X", "Y", "Y", "Y", "X", "X", "X", "Y", "Y", "Y"]
    ya = np.array([10.1, 11.0, 10.4, 14.2, 13.8, 14.5, 18.0, 17.5, 18.3, 25.1, 24.4, 25.8])
    p_an = tmpdir / "o_anova.csv"
    write_csv(p_an, {"Y": ya.tolist(), "FA": fa, "FB": fb})
    d, err = run_proc_json(statcli, "ANOVA", p_an, {"Y": "Y", "Factors": "FA,FB"}, {"MaxOrder": 2})
    if not HAS_STATSMODELS:
        metrics.append(OracleMetric("ANOVA", "statsmodels", None, None, None, 0, "SKIP", STATSMODELS_ERR))
    elif d:
        import pandas as pd
        df = pd.DataFrame({"Y": ya, "FA": fa, "FB": fb})
        fit = smf.ols("Y ~ C(FA) * C(FB)", data=df).fit()
        atab = sm.stats.anova_lm(fit, typ=2)
        f_fa = float(atab.loc["C(FA)", "F"])
        f_fb = float(atab.loc["C(FB)", "F"])
        sc_an = d.get("scalars", {})
        ss_f_fa = sc_an.get("f_FA", find_table_cell(table_by_key(d, "anova"), "FA", "F-Ratio"))
        ss_f_fb = sc_an.get("f_FB", find_table_cell(table_by_key(d, "anova"), "FB", "F-Ratio"))
        ss_f_int = sc_an.get("f_FA:FB", find_table_cell(table_by_key(d, "anova"), "FA:FB", "F-Ratio"))
        metrics.append(check_metric("ANOVA", "F(FA)", ss_f_fa, f_fa, 1e-4))
        metrics.append(check_metric("ANOVA", "F(FB)", ss_f_fb, f_fb, 1e-4))
        if "C(FA):C(FB)" in atab.index:
            metrics.append(check_metric("ANOVA", "F(FA:FB)", ss_f_int, float(atab.loc["C(FA):C(FB)", "F"]), 1e-4))
        metrics.append(check_metric("ANOVA", "r_squared", sc_an.get("r_squared"), float(fit.rsquared), 1e-5))
    else:
        metrics.append(OracleMetric("ANOVA", "run", None, None, None, 0, "FAIL", err))

    # 6. SREG
    xr = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    yr = np.array([4.1, 6.8, 9.2, 11.7, 14.3, 16.9, 19.1, 21.8, 24.4, 26.6])
    p_sr = tmpdir / "o_sreg.csv"
    write_csv(p_sr, {"X": xr.tolist(), "Y": yr.tolist()})
    d, err = run_proc_json(statcli, "SREG", p_sr, {"Y": "Y", "X": "X"}, {"model": "linear"})
    if d:
        sc = d.get("scalars", {})
        lr = stats.linregress(xr, yr)
        metrics.append(check_metric("SREG", "intercept", sc.get("intercept"), float(lr.intercept), 1e-6))
        metrics.append(check_metric("SREG", "slope", sc.get("slope"), float(lr.slope), 1e-6))
        metrics.append(check_metric("SREG", "r_squared", sc.get("r_squared"), float(lr.rvalue ** 2), 1e-6))
    else:
        metrics.append(OracleMetric("SREG", "run", None, None, None, 0, "FAIL", err))

    # 7. MREG
    x1m = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=float)
    x2m = np.array([2, 5, 1, 8, 3, 7, 4, 9, 2, 6, 8, 3], dtype=float)
    ym = np.array([7.2, 7.9, 10.1, 7.5, 12.0, 10.8, 14.2, 12.1, 18.5, 16.9, 16.6, 22.4])
    p_mr = tmpdir / "o_mreg.csv"
    write_csv(p_mr, {"X1": x1m.tolist(), "X2": x2m.tolist(), "Y": ym.tolist()})
    d, err = run_proc_json(statcli, "MREG", p_mr, {"Y": "Y", "X": "X1,X2"})
    if d:
        sc = d.get("scalars", {})
        Xm = np.column_stack([np.ones_like(x1m), x1m, x2m])
        beta, *_ = np.linalg.lstsq(Xm, ym, rcond=None)
        yhat = Xm @ beta
        r2 = 1.0 - float(np.sum((ym - yhat) ** 2) / np.sum((ym - np.mean(ym)) ** 2))
        metrics.append(check_metric("MREG", "beta_0", sc.get("beta_0"), float(beta[0]), 1e-5))
        metrics.append(check_metric("MREG", "beta_1", sc.get("beta_1"), float(beta[1]), 1e-5))
        metrics.append(check_metric("MREG", "beta_2", sc.get("beta_2"), float(beta[2]), 1e-5))
        metrics.append(check_metric("MREG", "r_squared", sc.get("r_squared"), r2, 1e-6))
    else:
        metrics.append(OracleMetric("MREG", "run", None, None, None, 0, "FAIL", err))

    # 8. POLYREG
    xp = np.arange(-5, 6, dtype=float)
    yp = 3.0 - 2.2 * xp + 1.5 * xp ** 2 + np.array([0.1, -0.2, 0.3, -0.1, 0.0, 0.2, -0.3, 0.1, -0.2, 0.2, -0.1])
    p_pr = tmpdir / "o_polyreg.csv"
    write_csv(p_pr, {"X": xp.tolist(), "Y": yp.tolist()})
    d, err = run_proc_json(statcli, "POLYREG", p_pr, {"Y": "Y", "X": "X"}, {"degree": 2})
    if d:
        sc = d.get("scalars", {})
        c2, c1, c0 = np.polyfit(xp, yp, 2)
        metrics.append(check_metric("POLYREG", "beta_0", sc.get("beta_0"), float(c0), 1e-5))
        metrics.append(check_metric("POLYREG", "beta_1", sc.get("beta_1"), float(c1), 1e-5))
        metrics.append(check_metric("POLYREG", "beta_2", sc.get("beta_2"), float(c2), 1e-5))
    else:
        metrics.append(OracleMetric("POLYREG", "run", None, None, None, 0, "FAIL", err))

    # 9. RIDGEREG
    x1r = np.arange(1, 21, dtype=float)
    x2r = x1r + np.array([0.1 if i % 2 == 0 else -0.1 for i in range(20)])
    yr_r = 2.0 + 1.5 * x1r + 0.8 * x2r + np.array([(-1) ** i * 0.4 for i in range(20)])
    p_rr = tmpdir / "o_ridge.csv"
    write_csv(p_rr, {"X1": x1r.tolist(), "X2": x2r.tolist(), "Y": yr_r.tolist()})
    d, err = run_proc_json(statcli, "RIDGEREG", p_rr, {"Y": "Y", "X": "X1,X2"}, {"lambda": 1.0})
    if not HAS_SKLEARN:
        metrics.append(OracleMetric("RIDGEREG", "sklearn", None, None, None, 0, "SKIP", SKLEARN_ERR))
    elif d:
        # Lambda acts on the correlation matrix and R2 = b'X'y / y'y. This reproduces the
        # VIF and R-squared table of the "Ridge Regression" page.
        Xr = np.column_stack([x1r, x2r])
        mu_x = Xr.mean(axis=0)
        sd_x = Xr.std(axis=0, ddof=1)
        Z = (Xr - mu_x) / sd_x
        yc = yr_r - yr_r.mean()
        b_z = np.linalg.solve(Z.T @ Z + (len(yr_r) - 1) * 1.0 * np.eye(2), Z.T @ yc)
        b_orig = b_z / sd_x
        r2_r = float(b_z @ Z.T @ yc / (yc @ yc))
        metrics.append(check_metric("RIDGEREG", "r_squared", d.get("scalars", {}).get("r_squared"), r2_r, 1e-3))
        ct = table_by_key(d, "coefficients")
        if ct and len(ct.get("rows", [])) >= 3:
            metrics.append(check_metric("RIDGEREG", "beta_1", _to_float(ct["rows"][1][1]), float(b_orig[0]), 5e-2))
            metrics.append(check_metric("RIDGEREG", "beta_2", _to_float(ct["rows"][2][1]), float(b_orig[1]), 5e-2))
    else:
        metrics.append(OracleMetric("RIDGEREG", "run", None, None, None, 0, "FAIL", err))

    # 10. LOGISTIC
    xl = np.array([-3.0, -2.5, -2.2, -1.8, -1.4, -1.0, -0.8, -0.5, -0.2, 0.0,
                   0.2, 0.5, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.6, 3.0])
    yl = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0, 1,
                   0, 1, 0, 1, 1, 1, 1, 1, 1, 1], dtype=float)
    p_lg = tmpdir / "o_logistic.csv"
    write_csv(p_lg, {"X": xl.tolist(), "Y": yl.tolist()})
    d, err = run_proc_json(statcli, "LOGISTIC", p_lg, {"Y": "Y", "X": "X"})
    if not HAS_STATSMODELS:
        metrics.append(OracleMetric("LOGISTIC", "statsmodels", None, None, None, 0, "SKIP", STATSMODELS_ERR))
    elif d:
        sc = d.get("scalars", {})
        lg_fit = sm.Logit(yl, sm.add_constant(xl)).fit(disp=False)
        metrics.append(check_metric("LOGISTIC", "beta_0", sc.get("beta_0"), float(lg_fit.params[0]), 1e-3))
        metrics.append(check_metric("LOGISTIC", "beta_1", sc.get("beta_1"), float(lg_fit.params[1]), 1e-3))
        metrics.append(check_metric("LOGISTIC", "log_likelihood", sc.get("log_likelihood"), float(lg_fit.llf), 1e-3))
        if HAS_SKLEARN:
            auc_ref = float(roc_auc_score(yl, lg_fit.predict(sm.add_constant(xl))))
            metrics.append(check_metric("LOGISTIC", "auc", sc.get("auc"), auc_ref, 1e-3))
    else:
        metrics.append(OracleMetric("LOGISTIC", "run", None, None, None, 0, "FAIL", err))

    # 11. POISSONREG
    xpo = np.linspace(0.0, 3.0, 16)
    ypo = np.array([1, 2, 1, 3, 2, 4, 3, 5, 6, 5, 8, 9, 11, 10, 14, 16], dtype=float)
    p_po = tmpdir / "o_poisson.csv"
    write_csv(p_po, {"X": xpo.tolist(), "Y": ypo.tolist()})
    d, err = run_proc_json(statcli, "POISSONREG", p_po, {"Y": "Y", "X": "X"})
    if not HAS_STATSMODELS:
        metrics.append(OracleMetric("POISSONREG", "statsmodels", None, None, None, 0, "SKIP", STATSMODELS_ERR))
    elif d:
        sc = d.get("scalars", {})
        pf = sm.GLM(ypo, sm.add_constant(xpo), family=sm.families.Poisson()).fit()
        metrics.append(check_metric("POISSONREG", "beta_0", sc.get("beta_0"), float(pf.params[0]), 1e-4))
        metrics.append(check_metric("POISSONREG", "beta_1", sc.get("beta_1"), float(pf.params[1]), 1e-4))
        metrics.append(check_metric("POISSONREG", "log_likelihood", sc.get("log_likelihood"), float(pf.llf), 1e-3))
        metrics.append(check_metric("POISSONREG", "deviance", sc.get("deviance"), float(pf.deviance), 1e-3))
        metrics.append(check_metric("POISSONREG", "aic", sc.get("aic"), float(pf.aic), 1e-3))
    else:
        metrics.append(OracleMetric("POISSONREG", "run", None, None, None, 0, "FAIL", err))

    # 12. PCA
    t_pca = np.arange(1, 21, dtype=float)
    e_pca = np.array([0.2 if i % 2 == 0 else -0.2 for i in range(20)])
    p1 = t_pca + e_pca
    p2 = 2.0 * t_pca - 0.5 * e_pca
    p3 = -1.2 * t_pca + np.sin(t_pca)
    X_pca = np.column_stack([p1, p2, p3])
    p_pc = tmpdir / "o_pca.csv"
    write_csv(p_pc, {"X1": p1.tolist(), "X2": p2.tolist(), "X3": p3.tolist()})
    d, err = run_proc_json(statcli, "PCA", p_pc, {"Variables": "X1,X2,X3"}, {"standardize": True})
    if d:
        sc = d.get("scalars", {})
        corr = np.corrcoef(X_pca, rowvar=False)
        evals = np.sort(np.linalg.eigvalsh(corr))[::-1]
        pct = 100.0 * evals / np.sum(evals)
        metrics.append(check_metric("PCA", "eigenvalue_1", sc.get("eigenvalue_1"), float(evals[0]), 1e-4))
        metrics.append(check_metric("PCA", "pct_var_1", sc.get("pct_var_1"), float(pct[0]), 1e-3))
    else:
        metrics.append(OracleMetric("PCA", "run", None, None, None, 0, "FAIL", err))

    # 13. KMEANS
    kx = np.array([0.0, 0.2, -0.1, 0.1, 10.0, 10.2, 9.9, 10.1, 20.0, 20.1, 19.9, 20.2])
    ky = np.array([0.0, -0.1, 0.2, 0.1, 0.0, 0.1, -0.2, 0.1, 10.0, 10.2, 9.8, 10.1])
    p_km = tmpdir / "o_kmeans.csv"
    write_csv(p_km, {"X": kx.tolist(), "Y": ky.tolist()})
    d, err = run_proc_json(statcli, "KMEANS", p_km, {"Variables": "X,Y"}, {"k": 3, "n_init": 10, "seed": 42, "standardize": False})
    if not HAS_SKLEARN:
        metrics.append(OracleMetric("KMEANS", "sklearn", None, None, None, 0, "SKIP", SKLEARN_ERR))
    elif d:
        sc = d.get("scalars", {})
        Xkm = np.column_stack([kx, ky])
        km = KMeans(n_clusters=3, n_init=20, random_state=42).fit(Xkm)
        sil_ref = float(silhouette_score(Xkm, km.labels_))
        tss = float(np.sum((Xkm - Xkm.mean(axis=0)) ** 2))
        bss_pct = 100.0 * (1.0 - float(km.inertia_) / tss)
        metrics.append(check_metric("KMEANS", "silhouette", sc.get("silhouette"), sil_ref, 1e-3))
        metrics.append(check_metric("KMEANS", "between_ss_pct", sc.get("between_ss_pct"), bss_pct, 1e-2))
    else:
        metrics.append(OracleMetric("KMEANS", "run", None, None, None, 0, "FAIL", err))

    # 14. DISTFIT (Normal)
    xd = np.array([9.8, 10.2, 10.5, 9.4, 11.1, 10.0, 9.9, 10.7, 10.3, 9.6, 10.8, 10.1, 9.7, 10.4, 10.6])
    p_df = tmpdir / "o_distfit.csv"
    write_csv(p_df, {"Data": xd.tolist()})
    d, err = run_proc_json(statcli, "DISTFIT", p_df, {"Data": "Data"}, {"distribution": "Normal"})
    if d:
        mu_ref, sd_mle_ref = stats.norm.fit(xd)
        sd_samp_ref = float(np.std(xd, ddof=1))
        ll_ref = float(np.sum(stats.norm.logpdf(xd, loc=mu_ref, scale=sd_mle_ref)))
        sc = d.get("scalars", {})
        ss_ll = sc.get("best_ll")
        if ss_ll is None:
            ss_ll = find_table_cell(table_by_key(d, "comparison"), "Normal", "Log-Likelihood")
        metrics.append(check_metric("DISTFIT", "normal_ll", ss_ll, ll_ref, 1e-5))
        ss_mu = find_kv_in_any_table(d, "mean")
        ss_sd = find_kv_in_any_table(d, "std_dev")
        metrics.append(check_metric("DISTFIT", "normal_mu", ss_mu, float(mu_ref), 1e-5))
        metrics.append(check_metric("DISTFIT", "normal_sd", ss_sd, sd_samp_ref, 1e-5, f"ddof=1 (MLE={sd_mle_ref:.4f})"))
    else:
        metrics.append(OracleMetric("DISTFIT", "run", None, None, None, 0, "FAIL", err))

    # 15. CONTINGENCY
    obs_mat = np.array([[20, 10, 5], [8, 22, 15]])
    rows_c, cols_c, freqs_c = [], [], []
    for ri, rn in enumerate(["R1", "R2"]):
        for ci, cn in enumerate(["C1", "C2", "C3"]):
            rows_c.append(rn)
            cols_c.append(cn)
            freqs_c.append(int(obs_mat[ri, ci]))
    p_ct = tmpdir / "o_contingency.csv"
    write_csv(p_ct, {"R": rows_c, "C": cols_c, "F": freqs_c})
    d, err = run_proc_json(statcli, "CONTINGENCY", p_ct, {"RowVar": "R", "ColVar": "C", "Frequencies": "F"})
    if d:
        chi2_ref, p_ref, _, _ = stats.chi2_contingency(obs_mat, correction=False)
        sc = d.get("scalars", {})
        ss_chi2 = sc.get("chi2", sc.get("chi_square", find_kv_in_any_table(d, "Pearson Chi")))
        ss_p = sc.get("p_value", find_table_cell(table_by_key(d, "tests"), "Pearson", "P-Value"))
        metrics.append(check_metric("CONTINGENCY", "chi2", ss_chi2, float(chi2_ref), 1e-3))
        if ss_p is not None:
            metrics.append(check_metric("CONTINGENCY", "p_value", ss_p, float(p_ref), 1e-4))
    else:
        metrics.append(OracleMetric("CONTINGENCY", "run", None, None, None, 0, "FAIL", err))

    # 16. XBARRCHART (10 subgroups of n=5)
    rng_spc = np.random.default_rng(99)
    vals_x = np.round(50.0 + rng_spc.normal(0.0, 2.0, 50), 3)
    sg = [(i // 5) + 1 for i in range(50)]
    p_xb = tmpdir / "o_xbarr.csv"
    write_csv(p_xb, {"Data": vals_x.tolist(), "Subgroup": sg})
    d, err = run_proc_json(statcli, "XBARRCHART", p_xb, {"Data": "Data", "Subgroup": "Subgroup"})
    if d:
        mat = vals_x.reshape(10, 5)
        xbar_bar = float(np.mean(mat.mean(axis=1)))
        r_bar = float(np.mean(mat.max(axis=1) - mat.min(axis=1)))
        ucl_x = xbar_bar + 0.577 * r_bar
        lcl_x = xbar_bar - 0.577 * r_bar
        sc = d.get("scalars", {})
        metrics.append(check_metric("XBARRCHART", "center_xbar", sc.get("center_xbar", sc.get("xbar_bar", find_kv_in_any_table(d, "Center"))), xbar_bar, 1e-3))
        ss_ucl = sc.get("ucl_xbar", sc.get("ucl", find_table_cell(table_by_key(d, "limits"), "X-bar", "UCL")))
        ss_lcl = sc.get("lcl_xbar", sc.get("lcl", find_table_cell(table_by_key(d, "limits"), "X-bar", "LCL")))
        if ss_ucl is not None:
            metrics.append(check_metric("XBARRCHART", "ucl_xbar", ss_ucl, ucl_x, 5e-2))
        if ss_lcl is not None:
            metrics.append(check_metric("XBARRCHART", "lcl_xbar", ss_lcl, lcl_x, 5e-2))
    else:
        metrics.append(OracleMetric("XBARRCHART", "run", None, None, None, 0, "FAIL", err))

    # 17. CAPABILITY1
    xc = np.array([10.1, 10.3, 9.8, 10.0, 10.2, 9.9, 10.4, 9.7, 10.1, 10.2,
                   10.0, 9.8, 10.3, 10.1, 9.9, 10.2, 10.0, 10.1, 9.7, 10.3])
    lsl, usl = 9.0, 11.0
    p_cp = tmpdir / "o_cap1.csv"
    write_csv(p_cp, {"Data": xc.tolist()})
    d, err = run_proc_json(statcli, "CAPABILITY1", p_cp, {"Data": "Data"}, {"LSL": str(lsl), "USL": str(usl), "Target": "10.0"})
    if d:
        sc = d.get("scalars", {})
        mu_c = float(np.mean(xc))
        sd_c = float(np.std(xc, ddof=1))
        pp_ref = (usl - lsl) / (6.0 * sd_c)
        ppk_ref = min(usl - mu_c, mu_c - lsl) / (3.0 * sd_c)
        ss_pp = sc.get("pp", find_kv_in_any_table(d, "Pp"))
        ss_ppk = sc.get("ppk", find_kv_in_any_table(d, "Ppk"))
        metrics.append(check_metric("CAPABILITY1", "pp", ss_pp, pp_ref, 1e-2))
        metrics.append(check_metric("CAPABILITY1", "ppk", ss_ppk, ppk_ref, 1e-2))
    else:
        metrics.append(OracleMetric("CAPABILITY1", "run", None, None, None, 0, "FAIL", err))

    # 18. TSDESCRIBE
    ts = np.array([10.0, 12.1, 14.5, 13.8, 15.2, 17.0, 16.4, 18.1, 19.3, 20.5,
                   19.8, 21.2, 22.7, 21.9, 23.4, 24.1, 25.0, 24.3, 26.1, 27.0])
    p_tsd = tmpdir / "o_tsdesc.csv"
    write_csv(p_tsd, {"Data": ts.tolist()})
    d, err = run_proc_json(statcli, "TSDESCRIBE", p_tsd, {"Data": "Data"}, {"MaxLag": 5})
    if d:
        sc = d.get("scalars", {})
        ts_c = ts - ts.mean()
        denom = float(np.sum(ts_c ** 2))
        acf1_ref = float(np.sum(ts_c[:-1] * ts_c[1:]) / denom)
        metrics.append(check_metric("TSDESCRIBE", "mean", sc.get("mean", find_kv_in_any_table(d, "Mean")), float(np.mean(ts)), 1e-4))
        ss_acf1 = sc.get("acf_1", find_table_cell(table_by_key(d, "acf"), "1", "ACF"))
        if ss_acf1 is not None:
            metrics.append(check_metric("TSDESCRIBE", "acf_1", ss_acf1, acf1_ref, 1e-3))
    else:
        metrics.append(OracleMetric("TSDESCRIBE", "run", None, None, None, 0, "FAIL", err))

    # 19. WEIBULL (uncensored MLE)
    wt = np.array([12.3, 18.5, 24.1, 27.6, 31.2, 35.8, 39.4, 44.0, 48.2, 53.7, 60.1, 68.4, 75.0, 84.2])
    p_wb = tmpdir / "o_weibull.csv"
    write_csv(p_wb, {"Time": wt.tolist()})
    d, err = run_proc_json(statcli, "WEIBULL", p_wb, {"Time": "Time"})
    if d:
        shape_ref, _, scale_ref = stats.weibull_min.fit(wt, floc=0)
        sc = d.get("scalars", {})
        ss_shape = sc.get("shape", sc.get("beta", find_kv_in_any_table(d, "Shape")))
        ss_scale = sc.get("scale", sc.get("eta", find_kv_in_any_table(d, "Scale")))
        metrics.append(check_metric("WEIBULL", "shape", ss_shape, float(shape_ref), 1e-2))
        metrics.append(check_metric("WEIBULL", "scale", ss_scale, float(scale_ref), 1e-2))
    else:
        metrics.append(OracleMetric("WEIBULL", "run", None, None, None, 0, "FAIL", err))

    # 20. COXPH (non-separated survival dataset for finite unique MLE)
    ct_t = np.array([5, 8, 12, 15, 18, 22, 25, 28, 30, 35, 38, 42, 46, 50, 55, 60], dtype=float)
    ct_e = np.array([1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0], dtype=float)
    ct_x = np.array([1.8, 0.4, 1.5, 0.2, -0.3, 1.2, 0.8, 1.0, -0.5, 0.6, -0.8, -0.2, 0.3, -1.1, -0.9, -1.4])
    p_cx = tmpdir / "o_coxph.csv"
    write_csv(p_cx, {"Time": ct_t.tolist(), "Cens": (1 - ct_e).astype(int).tolist(), "X": ct_x.tolist()})
    d, err = run_proc_json(statcli, "COXPH", p_cx, {"Time": "Time", "Censoring": "Cens", "Predictors": "X"})
    if d:
        beta_ref = float(_coxph_breslow_fit(ct_t, ct_e, ct_x[:, None])[0])
        sc = d.get("scalars", {})
        ss_b = sc.get("beta_1", sc.get("beta_0"))
        if ss_b is None:
            ss_b = find_table_cell(table_by_key(d, "coefficients"), "X", "Beta")
        metrics.append(check_metric("COXPH", "beta(X)", ss_b, beta_ref, 5e-3))
        if sc.get("hr_1") is not None:
            metrics.append(check_metric("COXPH", "hr(X)", sc.get("hr_1"), float(np.exp(beta_ref)), 2e-2))
    else:
        metrics.append(OracleMetric("COXPH", "run", None, None, None, 0, "FAIL", err))

    # 21. DOEFIT (2^3 full factorial)
    f1 = np.array([-1, 1, -1, 1, -1, 1, -1, 1], dtype=float)
    f2 = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=float)
    f3 = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=float)
    ydoe = 50.0 + 4.0 * f1 - 2.5 * f2 + 1.5 * f3 + 1.0 * f1 * f2
    p_doe = tmpdir / "o_doefit.csv"
    write_csv(p_doe, {"Y": ydoe.tolist(), "F1": f1.tolist(), "F2": f2.tolist(), "F3": f3.tolist()})
    d, err = run_proc_json(statcli, "DOEFIT", p_doe, {"Y": "Y", "Factors": "F1,F2,F3"}, {"model_order": "2fi"})
    if d:
        sc = d.get("scalars", {})
        ss_r2 = sc.get("r_squared", find_kv_in_any_table(d, "R-squared"))
        metrics.append(check_metric("DOEFIT", "r_squared", ss_r2, 1.0, 1e-4))
        ss_f1 = find_table_cell(table_by_key(d, "coefficients"), "F1", "Coef")
        if ss_f1 is None:
            ss_f1 = find_table_cell(table_by_key(d, "coefficients"), "F1", "Estimate")
        if ss_f1 is not None:
            metrics.append(check_metric("DOEFIT", "coef(F1)", ss_f1, 4.0, 1e-3))
    else:
        metrics.append(OracleMetric("DOEFIT", "run", None, None, None, 0, "FAIL", err))

    # 22. KRIGING (exact interpolation sanity + reference spherical prediction)
    kx_s = np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 0.0, 1.0, 2.0])
    ky_s = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    kz_s = np.array([10.0, 12.5, 14.0, 11.2, 15.0, 16.5, 10.8, 13.8, 15.5])
    p_kr = tmpdir / "o_kriging.csv"
    write_csv(p_kr, {"X": kx_s.tolist(), "Y": ky_s.tolist(), "Z": kz_s.tolist()})
    d, err = run_proc_json(
        statcli, "KRIGING", p_kr, {"X": "X", "Y": "Y", "Z": "Z"},
        {"Variogram": "Spherical", "Nugget": 0.0, "Sill": 4.0, "Range": 2.5, "GridX": 5, "GridY": 5},
    )
    if d:
        gx = np.linspace(0.0, 2.0, 5)
        gy = np.linspace(0.0, 2.0, 5)
        qxx, qyy = np.meshgrid(gx, gy)
        preds = _ordinary_kriging_predict(kx_s, ky_s, kz_s, qxx.ravel(), qyy.ravel(), 0.0, 4.0, 2.5)
        center_ref = float(_ordinary_kriging_predict(kx_s, ky_s, kz_s, np.array([1.0]), np.array([1.0]), 0.0, 4.0, 2.5)[0])
        sc = d.get("scalars", {})
        metrics.append(check_metric("KRIGING", "center_pred", sc.get("center_pred"), center_ref, 1e-4))
        metrics.append(check_metric("KRIGING", "pred_min", sc.get("pred_min"), float(np.min(preds)), 1e-4))
        metrics.append(check_metric("KRIGING", "pred_max", sc.get("pred_max"), float(np.max(preds)), 1e-4))
    else:
        metrics.append(OracleMetric("KRIGING", "run", None, None, None, 0, "FAIL", err))

    return metrics


def write_report(
    report_path: Path,
    statcli: str,
    smoke_results: Optional[List[SmokeResult]],
    html_checks: Optional[List[Tuple[str, bool, str]]],
    oracle_metrics: Optional[List[OracleMetric]],
) -> None:
    lines: List[str] = [
        "# StatStudio Oracle & Smoke Verification Report",
        "",
        f"- **Generated:** {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **CLI Binary:** `{statcli}`",
        f"- **Python Packages:** NumPy {np.__version__}, SciPy (installed), "
        f"Statsmodels {'installed' if HAS_STATSMODELS else 'MISSING'}, "
        f"scikit-learn {'installed' if HAS_SKLEARN else 'MISSING'}",
        "",
    ]

    if smoke_results is not None:
        n_total = len(smoke_results)
        n_pass = sum(1 for r in smoke_results if r.status == "PASS")
        n_fail = n_total - n_pass
        lines.extend([
            "## 1. Exhaustive Procedure Smoke Check",
            "",
            f"- **Total Procedures:** {n_total}",
            f"- **Passed:** {n_pass} ({100.0 * n_pass / max(n_total, 1):.1f}%)",
            f"- **Failed:** {n_fail}",
            "",
        ])
        if n_fail > 0:
            lines.extend([
                "### Smoke Failures (verbatim)",
                "",
                "| ID | Category | Inputs Used | Error |",
                "|---|---|---|---|",
            ])
            for r in smoke_results:
                if r.status != "PASS":
                    msg = r.message.replace("|", "\\|").replace("\n", " ")
                    lines.append(f"| `{r.proc_id}` | {r.category} | `{r.args_used}` | {msg} |")
            lines.append("")

        lines.extend([
            "### Category Summary",
            "",
            "| Category | Total | Pass | Fail |",
            "|---|---:|---:|---:|",
        ])
        cats = sorted({r.category for r in smoke_results})
        for c in cats:
            sub = [r for r in smoke_results if r.category == c]
            p = sum(1 for r in sub if r.status == "PASS")
            lines.append(f"| {c} | {len(sub)} | {p} | {len(sub) - p} |")
        lines.append("")

        if html_checks:
            h_pass = sum(1 for _, ok, _ in html_checks if ok)
            lines.extend([
                f"### HTML Export Check ({h_pass}/{len(html_checks)} passed)",
                "",
                "| Procedure | Status | Details |",
                "|---|---|---|",
            ])
            for pid, ok, msg in html_checks:
                lines.append(f"| `{pid}` | {'PASS' if ok else 'FAIL'} | {msg} |")
            lines.append("")

    if oracle_metrics is not None:
        o_pass = sum(1 for m in oracle_metrics if m.status == "PASS")
        o_fail = sum(1 for m in oracle_metrics if m.status == "FAIL")
        o_skip = sum(1 for m in oracle_metrics if m.status == "SKIP")
        lines.extend([
            "## 2. Numerical Oracle (22 Flagship Procedures)",
            "",
            f"- **Metrics Checked:** {len(oracle_metrics)} (PASS: {o_pass}, FAIL: {o_fail}, SKIP: {o_skip})",
            "",
            "| Procedure | Metric | StatStudio | Python Ref | Abs Diff | Tol | Status | Note |",
            "|---|---|---:|---:|---:|---:|---|---|",
        ])
        for m in oracle_metrics:
            ss_s = f"{m.statstudio:.6g}" if m.statstudio is not None else "—"
            ref_s = f"{m.python_ref:.6g}" if m.python_ref is not None else "—"
            diff_s = f"{m.diff:.3e}" if m.diff is not None else "—"
            tol_s = f"{m.tol:.1e}" if m.tol > 0 else "—"
            note_s = m.note.replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{m.proc_id}` | `{m.metric}` | {ss_s} | {ref_s} | {diff_s} | {tol_s} | **{m.status}** | {note_s} |")
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="StatStudio Smoke & Numerical Oracle Verifier")
    parser.add_argument("--statcli", default=DEFAULT_STATCLI, help="Path to statcli.exe")
    parser.add_argument("--skip-smoke", action="store_true", help="Skip 261-procedure smoke check")
    parser.add_argument("--skip-oracle", action="store_true", help="Skip 22-procedure numerical oracle")
    parser.add_argument("--report", default=None,
                        help=f"Output Markdown report path (default for a full run: {DEFAULT_REPORT})")
    args = parser.parse_args()
    if args.skip_smoke and args.skip_oracle:
        parser.error("nothing left to check")

    if not Path(args.statcli).exists():
        print(f"ERROR: statcli binary not found: {args.statcli}", file=sys.stderr)
        return 2

    smoke_results: Optional[List[SmokeResult]] = None
    html_checks: Optional[List[Tuple[str, bool, str]]] = None
    oracle_metrics: Optional[List[OracleMetric]] = None

    with tempfile.TemporaryDirectory(prefix="statstudio_oracle_") as td:
        tmpdir = Path(td)
        if not args.skip_smoke:
            print("[1/2] Running exhaustive procedure smoke check...")
            smoke_results, html_checks = run_smoke_suite(args.statcli, tmpdir)
            s_pass = sum(1 for r in smoke_results if r.status == "PASS")
            print(f"      Smoke: {s_pass}/{len(smoke_results)} passed")
        if not args.skip_oracle:
            print("[2/2] Running 22-procedure numerical oracle...")
            oracle_metrics = run_oracle_suite(args.statcli, tmpdir)
            o_pass = sum(1 for m in oracle_metrics if m.status == "PASS")
            o_fail = sum(1 for m in oracle_metrics if m.status == "FAIL")
            o_skip = sum(1 for m in oracle_metrics if m.status == "SKIP")
            print(f"      Oracle: {o_pass} PASS, {o_fail} FAIL, {o_skip} SKIP")

    report = args.report
    if report is None and not (args.skip_smoke or args.skip_oracle):
        report = DEFAULT_REPORT
    if report is not None:
        write_report(Path(report), args.statcli, smoke_results, html_checks, oracle_metrics)
        print(f"Report written to {report}")

    return exit_code(smoke_results, html_checks, oracle_metrics)


def exit_code(
    smoke_results: Optional[List[SmokeResult]],
    html_checks: Optional[List[Tuple[str, bool, str]]],
    oracle_metrics: Optional[List[OracleMetric]],
) -> int:
    """List the failures on stderr; 1 if there are any, or if a suite checked nothing."""
    failed = False
    for name, results in (("smoke", smoke_results), ("HTML", html_checks), ("oracle", oracle_metrics)):
        if results is not None and not results:
            print(f"FAILED: the {name} suite ran no checks", file=sys.stderr)
            failed = True
    for r in smoke_results or []:
        if r.status != "PASS":
            print(f"FAILED smoke: {r.proc_id}: {r.message}", file=sys.stderr)
            failed = True
    for pid, ok, msg in html_checks or []:
        if not ok:
            print(f"FAILED HTML: {pid}: {msg}", file=sys.stderr)
            failed = True
    if oracle_metrics is not None and any(m.status == "FAIL" for m in oracle_metrics):
        failed = True
        print("FAILED oracle checks:", file=sys.stderr)
        for m in oracle_metrics:
            if m.status == "FAIL":
                print(f"  - {m.proc_id}.{m.metric}: ss={m.statstudio} ref={m.python_ref} diff={m.diff} tol={m.tol} {m.note}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
