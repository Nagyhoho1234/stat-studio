// =============================================================================
//  compare_equiv.cpp — EQUIVONE, EQUIVTWO, EQUIVPAIRED, EQUIVCROSSED,
//                      EQUIVVAR1, EQUIVVAR2
// =============================================================================

#include "compare_common.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {
namespace {

using namespace st::engine;

PlotSpec make_equiv_ci_plot(const std::string& title,
                            const std::string& est_label,
                            double est,
                            double ci_lo,
                            double ci_hi,
                            double lower_lim,
                            double upper_lim,
                            double alpha) {
    PlotSpec p;
    p.key = "equiv_plot";
    p.title = title;
    p.kind = PlotKind::ErrorBar;
    p.x_label = "";
    p.y_label = "Effect";
    PlotSeries s;
    s.name = fmt_num((1.0 - 2.0 * alpha) * 100.0, 4) + "% TOST CI";
    s.kind = PlotKind::ErrorBar;
    s.x = {1.0};
    s.y = {est};
    s.lower = {ci_lo};
    s.upper = {ci_hi};
    s.labels = {est_label};
    s.color = (ci_lo >= lower_lim && ci_hi <= upper_lim) ? "#16A34A" : "#DC2626";
    p.series.push_back(std::move(s));
    p.ref_lines.push_back({true, lower_lim, "L = " + fmt_num(lower_lim, 4), "#DC2626", "dash"});
    p.ref_lines.push_back({true, upper_lim, "U = " + fmt_num(upper_lim, 4), "#DC2626", "dash"});
    return p;
}

ProcedureOutput build_tost_output(const std::string& proc_id,
                                  const std::string& title,
                                  const std::string& est_label,
                                  double est,
                                  double se,
                                  double df,
                                  double lower_lim,
                                  double upper_lim,
                                  double alpha,
                                  const std::string& extra_note = {}) {
    const double t1 = (se > 0.0) ? (est - lower_lim) / se : 0.0;
    const double t2 = (se > 0.0) ? (upper_lim - est) / se : 0.0;
    const double p1 = 1.0 - st::math::t_cdf(t1, df);
    const double p2 = 1.0 - st::math::t_cdf(t2, df);
    const double p_tost = std::max(p1, p2);
    const double tc = st::math::t_quantile(1.0 - alpha, df);  // 1 - 2*alpha two-sided CI
    const double ci_lo = est - tc * se;
    const double ci_hi = est + tc * se;
    const bool equiv = (p_tost < alpha);

    ProcedureOutput out;
    out.procedure_id = proc_id;
    out.title = title;

    TableOutput t;
    t.key = "tost_results";
    t.title = "TOST Equivalence & Noninferiority Tests";
    t.headers = {"Test", "Null Hypothesis", "t-Statistic", "DF", "P-Value", "Decision"};
    t.rows = {
        {cell_str("Lower Bound (Noninferiority)"), cell_str("param <= " + fmt_num(lower_lim, 4)),
         cell_num(t1), cell_num(df), cell_num(p1), cell_str(p1 < alpha ? "Reject H0" : "Fail to reject")},
        {cell_str("Upper Bound (Non-superiority)"), cell_str("param >= " + fmt_num(upper_lim, 4)),
         cell_num(t2), cell_num(df), cell_num(p2), cell_str(p2 < alpha ? "Reject H0" : "Fail to reject")},
        {cell_str("TOST Overall Equivalence"), cell_str("outside [" + fmt_num(lower_lim, 4) + ", " + fmt_num(upper_lim, 4) + "]"),
         cell_num(std::min(t1, t2)), cell_num(df), cell_num(p_tost),
         cell_str(equiv ? "Equivalent" : "Not equivalent")}
    };
    if (!extra_note.empty()) t.footnotes.push_back(extra_note);
    out.tables.push_back(std::move(t));

    TableOutput ci;
    ci.key = "confidence_interval";
    ci.title = fmt_num((1.0 - 2.0 * alpha) * 100.0, 4) + "% Equivalence Confidence Interval";
    ci.headers = {"Parameter", "Estimate", "Std. Error", "Lower CI", "Upper CI", "Equiv. Margin"};
    ci.rows = {{
        cell_str(est_label), cell_num(est), cell_num(se), cell_num(ci_lo), cell_num(ci_hi),
        cell_str("[" + fmt_num(lower_lim, 4) + ", " + fmt_num(upper_lim, 4) + "]")
    }};
    out.tables.push_back(std::move(ci));

    out.plots.push_back(make_equiv_ci_plot(
        title + " — Equivalence Plot", est_label, est, ci_lo, ci_hi, lower_lim, upper_lim, alpha));

    out.scalars = {
        {"estimate", est}, {"std_error", se}, {"df", df},
        {"t_lower", t1}, {"t_upper", t2},
        {"p_lower", p1}, {"p_upper", p2}, {"p_tost", p_tost},
        {"ci_lower", ci_lo}, {"ci_upper", ci_hi},
        {"lower_limit", lower_lim}, {"upper_limit", upper_lim},
        {"equivalent", equiv ? 1.0 : 0.0}
    };
    out.analysis_summary =
        title + ": est = " + fmt_num(est) + ", " +
        fmt_num((1.0 - 2.0 * alpha) * 100.0, 4) + "% CI [" + fmt_num(ci_lo) + ", " +
        fmt_num(ci_hi) + "], TOST p = " + fmt_pval(p_tost) + " (" +
        (equiv ? "Equivalent" : "Not equivalent") + ").";
    return out;
}

// -----------------------------------------------------------------------------
// 14. EQUIVONE — Equivalence Test (Mean to Target)
// -----------------------------------------------------------------------------
class EquivOneProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "EQUIVONE",
            "Equivalence Test (Mean to Target)",
            "Compare/Equivalence & Noninferiority/Mean to Target",
            "Compare",
            "Two one-sided tests (TOST) for equivalence and noninferiority of a population mean "
            "against a target interval [LowerLimit, UpperLimit].",
            "Equivalence & Noninferiority Tests (Comparing Mean to Target).md",
            {"equivalence", "noninferiority", "tost", "one sample"},
            {"EQUIV_ONE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Column (optional)", InputKind::NumericColumn, false, "Sample numeric column (or use summary options)"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LowerLimit", "Lower Equivalence Limit", OptionKind::Double, -1.0, 0.0, 0.0, false, {}, "Lower bound L"},
            {"UpperLimit", "Upper Equivalence Limit", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Upper bound U"},
            {"Target", "Target Value", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Center target (margin = target + [L, U] if relative)"},
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "One-sided TOST alpha"},
            {"SampleMean", "Sample Mean (summary)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Summary mean if no column"},
            {"StdDev", "Std. Dev. (summary)", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Summary std dev if no column"},
            {"N", "Sample Size (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n if no column"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"tost_results", "TOST Results", OutputKind::Table, true, {}},
            {"confidence_interval", "Equivalence CI", OutputKind::Table, true, {}},
            {"equiv_plot", "Equivalence Interval Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        double est = 0.0, se = 0.0, df = 0.0;
        const std::string cname = req.input_str("Data");
        if (!cname.empty()) {
            const auto* col = databook.resolve_column(cname);
            if (!col) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + cname);
            const auto vals = extract_numeric(*col, req).values;
            if (vals.size() < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >= 2 values");
            const auto st = st::math::compute_summary_stats(vals);
            est = st.mean;
            se = st.std_error;
            df = static_cast<double>(st.count - 1);
        } else {
            const double n = req.option_double("N", 30.0);
            if (n < 2.0) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "N must be >= 2");
            est = req.option_double("SampleMean", 0.0);
            se = req.option_double("StdDev", 1.0) / std::sqrt(n);
            df = n - 1.0;
        }
        const double target = req.option_double("Target", 0.0);
        const double lo = target + req.option_double("LowerLimit", -1.0);
        const double hi = target + req.option_double("UpperLimit", 1.0);
        if (lo >= hi) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "LowerLimit must be < UpperLimit");
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 1e-4, 0.25);
        return build_tost_output("EQUIVONE", "Equivalence Test (Mean to Target)", "Mean", est, se, df, lo, hi, alpha);
    }
};

// -----------------------------------------------------------------------------
// 15. EQUIVTWO — Equivalence Test (Two Means)
// -----------------------------------------------------------------------------
class EquivTwoProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "EQUIVTWO",
            "Equivalence Test (Two Means)",
            "Compare/Equivalence & Noninferiority/Two Means",
            "Compare",
            "TOST equivalence and noninferiority test comparing two independent sample means within [LowerLimit, UpperLimit].",
            "Equivalence & Noninferiority Tests (Comparing Two Means).md",
            {"equivalence", "noninferiority", "tost", "two sample"},
            {"EQUIV_TWO"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Sample1", "Sample 1 (optional)", InputKind::NumericColumn, false, "First numeric sample column"},
            {"Sample2", "Sample 2 (optional)", InputKind::NumericColumn, false, "Second numeric sample column"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LowerLimit", "Lower Equivalence Limit", OptionKind::Double, -1.0, 0.0, 0.0, false, {}, "Lower bound L"},
            {"UpperLimit", "Upper Equivalence Limit", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Upper bound U"},
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "One-sided TOST alpha"},
            {"EqualVar", "Assume Equal Variances", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Pooled vs Welch"},
            {"Mean1", "Mean 1 (summary)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Summary mean 1"},
            {"Mean2", "Mean 2 (summary)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Summary mean 2"},
            {"StdDev1", "Std. Dev. 1 (summary)", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Summary SD 1"},
            {"StdDev2", "Std. Dev. 2 (summary)", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Summary SD 2"},
            {"N1", "N1 (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n1"},
            {"N2", "N2 (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n2"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"tost_results", "TOST Results", OutputKind::Table, true, {}},
            {"confidence_interval", "Equivalence CI", OutputKind::Table, true, {}},
            {"equiv_plot", "Equivalence Interval Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        double m1 = 0.0, m2 = 0.0, v1 = 1.0, v2 = 1.0, n1 = 30.0, n2 = 30.0;
        const std::string s1 = req.input_str("Sample1");
        const std::string s2 = req.input_str("Sample2");
        if (!s1.empty() && !s2.empty()) {
            const auto* c1 = databook.resolve_column(s1);
            const auto* c2 = databook.resolve_column(s2);
            if (!c1 || !c2) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Sample columns not found");
            const auto st1 = st::math::compute_summary_stats(extract_numeric(*c1, req).values);
            const auto st2 = st::math::compute_summary_stats(extract_numeric(*c2, req).values);
            if (st1.count < 2 || st2.count < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >= 2 per sample");
            m1 = st1.mean; m2 = st2.mean;
            v1 = st1.variance; v2 = st2.variance;
            n1 = static_cast<double>(st1.count); n2 = static_cast<double>(st2.count);
        } else {
            m1 = req.option_double("Mean1", 0.0);
            m2 = req.option_double("Mean2", 0.0);
            const double sd1 = req.option_double("StdDev1", 1.0);
            const double sd2 = req.option_double("StdDev2", 1.0);
            v1 = sd1 * sd1; v2 = sd2 * sd2;
            n1 = req.option_double("N1", 30.0);
            n2 = req.option_double("N2", 30.0);
        }
        const bool eq_var = req.option_bool("EqualVar", true);
        const double est = m1 - m2;
        double se = 0.0, df = 0.0;
        if (eq_var) {
            df = n1 + n2 - 2.0;
            const double sp2 = ((n1 - 1.0) * v1 + (n2 - 1.0) * v2) / df;
            se = std::sqrt(sp2 * (1.0 / n1 + 1.0 / n2));
        } else {
            const double a = v1 / n1, b = v2 / n2;
            se = std::sqrt(a + b);
            const double den = (a * a) / (n1 - 1.0) + (b * b) / (n2 - 1.0);
            df = (den > 0.0) ? ((a + b) * (a + b)) / den : (n1 + n2 - 2.0);
        }
        const double lo = req.option_double("LowerLimit", -1.0);
        const double hi = req.option_double("UpperLimit", 1.0);
        if (lo >= hi) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "LowerLimit must be < UpperLimit");
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 1e-4, 0.25);
        return build_tost_output("EQUIVTWO", "Equivalence Test (Two Means)", "mu1 - mu2", est, se, df, lo, hi, alpha,
                                 eq_var ? "Method: pooled variance" : "Method: Welch unequal variance");
    }
};

// -----------------------------------------------------------------------------
// 16. EQUIVPAIRED — Equivalence Test (Paired Samples)
// -----------------------------------------------------------------------------
class EquivPairedProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "EQUIVPAIRED",
            "Equivalence Test (Paired Samples)",
            "Compare/Equivalence & Noninferiority/Paired Samples",
            "Compare",
            "TOST equivalence and noninferiority test for paired sample differences within [LowerLimit, UpperLimit].",
            "Equivalence & Noninferiority Tests (Comparing Paired Samples).md",
            {"equivalence", "noninferiority", "tost", "paired"},
            {"EQUIV_PAIRED"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Sample1", "Sample 1", InputKind::NumericColumn, true, "First paired measurement column"},
            {"Sample2", "Sample 2", InputKind::NumericColumn, true, "Second paired measurement column"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LowerLimit", "Lower Equivalence Limit", OptionKind::Double, -1.0, 0.0, 0.0, false, {}, "Lower bound L"},
            {"UpperLimit", "Upper Equivalence Limit", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Upper bound U"},
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "One-sided TOST alpha"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"tost_results", "TOST Results", OutputKind::Table, true, {}},
            {"confidence_interval", "Equivalence CI", OutputKind::Table, true, {}},
            {"equiv_plot", "Equivalence Interval Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto* c1 = databook.resolve_column(req.input_str("Sample1"));
        const auto* c2 = databook.resolve_column(req.input_str("Sample2"));
        if (!c1 || !c2) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Need Sample1 and Sample2");
        const auto pv = extract_paired(*c1, *c2, req);
        if (pv.diff.size() < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >= 2 pairs");
        const auto sd = st::math::compute_summary_stats(pv.diff);
        const double lo = req.option_double("LowerLimit", -1.0);
        const double hi = req.option_double("UpperLimit", 1.0);
        if (lo >= hi) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "LowerLimit must be < UpperLimit");
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 1e-4, 0.25);
        return build_tost_output("EQUIVPAIRED", "Equivalence Test (Paired Samples)",
                                 "Mean Diff", sd.mean, sd.std_error, static_cast<double>(sd.count - 1), lo, hi, alpha);
    }
};

// -----------------------------------------------------------------------------
// 17. EQUIVCROSSED — 2x2 Crossover Bioequivalence TOST
// -----------------------------------------------------------------------------
class EquivCrossedProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "EQUIVCROSSED",
            "Equivalence Test (2x2 Crossover Study)",
            "Compare/Equivalence & Noninferiority/2x2 Crossover Study",
            "Compare",
            "Standard 2x2 crossover bioequivalence analysis estimating treatment, period, and "
            "sequence (carryover) effects with 90% CI and TOST equivalence test.",
            "Equivalence & Noninferiority Tests (2x2 Crossover Study).md",
            {"bioequivalence", "crossover", "tost", "2x2", "carryover"},
            {"EQUIV_CROSSED"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Response", InputKind::NumericColumn, true, "Measured response column"},
            {"Subject", "Subject", InputKind::AnyColumn, true, "Subject ID column"},
            {"Period", "Period (1/2)", InputKind::AnyColumn, true, "Period column (2 levels)"},
            {"Sequence", "Sequence (TR/RT)", InputKind::AnyColumn, true, "Sequence column (2 levels)"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LowerLimit", "Lower Bioequivalence Limit", OptionKind::Double, -0.22314355, 0.0, 0.0, false, {}, "Default ln(0.80) for log scale"},
            {"UpperLimit", "Upper Bioequivalence Limit", OptionKind::Double, 0.22314355, 0.0, 0.0, false, {}, "Default ln(1.25) for log scale"},
            {"LogTransform", "Natural Log Transform", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Analyze ln(Y) and report GMR"},
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "Default 0.05 (90% CI)"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"tost_results", "TOST Bioequivalence Results", OutputKind::Table, true, {}},
            {"effects", "Crossover Effects (Treatment / Period / Sequence)", OutputKind::Table, true, {}},
            {"confidence_interval", "Equivalence CI", OutputKind::Table, true, {}},
            {"equiv_plot", "Bioequivalence Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto* ycol = databook.resolve_column(req.input_str("Y", req.input_str("Data")));
        const auto* scol = databook.resolve_column(req.input_str("Subject"));
        const auto* pcol = databook.resolve_column(req.input_str("Period"));
        const auto* qcol = databook.resolve_column(req.input_str("Sequence"));
        if (!ycol || !scol || !pcol || !qcol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "EQUIVCROSSED requires Y, Subject, Period, and Sequence");
        }
        const bool log_tf = req.option_bool("LogTransform", false);
        const std::size_t n = std::min({ycol->size(), scol->size(), pcol->size(), qcol->size()});

        // Map subject -> (sequence, {period -> value})
        std::map<std::string, std::pair<std::string, std::map<std::string, double>>> data;
        std::vector<std::string> seq_levels, per_levels;
        auto add_unique = [](std::vector<std::string>& v, const std::string& s) {
            if (std::find(v.begin(), v.end(), s) == v.end()) v.push_back(s);
        };
        for (std::size_t i = 0; i < n; ++i) {
            if (req.is_row_excluded(i)) continue;
            double yv = ycol->as_double(i);
            if (!st::core::is_finite_data(yv) || scol->is_missing(i) || pcol->is_missing(i) || qcol->is_missing(i)) continue;
            if (log_tf) {
                if (yv <= 0.0) continue;
                yv = std::log(yv);
            }
            const std::string sub = format_factor_value(*scol, i);
            const std::string per = format_factor_value(*pcol, i);
            const std::string seq = format_factor_value(*qcol, i);
            add_unique(seq_levels, seq);
            add_unique(per_levels, per);
            data[sub].first = seq;
            data[sub].second[per] = yv;
        }
        std::sort(seq_levels.begin(), seq_levels.end());
        std::sort(per_levels.begin(), per_levels.end());
        if (seq_levels.size() != 2 || per_levels.size() != 2) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "EQUIVCROSSED requires exactly 2 sequences and 2 periods");
        }

        // Grizzle 2x2 crossover: period differences d_i = y_{i,1} - y_{i,2}, totals t_i = y_{i,1} + y_{i,2}
        std::vector<double> d1, d2, t1, t2;
        for (const auto& [sub, pair] : data) {
            (void)sub;
            const auto& m = pair.second;
            if (m.count(per_levels[0]) == 0 || m.count(per_levels[1]) == 0) continue;
            const double y1 = m.at(per_levels[0]);
            const double y2 = m.at(per_levels[1]);
            if (pair.first == seq_levels[0]) {
                d1.push_back(y1 - y2);
                t1.push_back(y1 + y2);
            } else {
                d2.push_back(y1 - y2);
                t2.push_back(y1 + y2);
            }
        }
        if (d1.size() < 2 || d2.size() < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Each sequence requires at least 2 complete subjects");
        }
        const auto sd1 = st::math::compute_summary_stats(d1);
        const auto sd2 = st::math::compute_summary_stats(d2);
        const auto st1 = st::math::compute_summary_stats(t1);
        const auto st2 = st::math::compute_summary_stats(t2);
        const double n1 = static_cast<double>(d1.size());
        const double n2 = static_cast<double>(d2.size());
        const double df = n1 + n2 - 2.0;

        // Within-subject variance of d
        const double s2_d = ((n1 - 1.0) * sd1.variance + (n2 - 1.0) * sd2.variance) / df;
        const double se_half = 0.5 * std::sqrt(s2_d * (1.0 / n1 + 1.0 / n2));
        const double trt_eff = 0.5 * (sd1.mean - sd2.mean);
        const double per_eff = 0.5 * (sd1.mean + sd2.mean);

        // Sequence (carryover) effect from subject totals
        const double s2_t = ((n1 - 1.0) * st1.variance + (n2 - 1.0) * st2.variance) / df;
        const double seq_eff = st1.mean - st2.mean;
        const double se_seq = std::sqrt(s2_t * (1.0 / n1 + 1.0 / n2));
        const double t_seq = (se_seq > 0.0) ? seq_eff / se_seq : 0.0;
        const double p_seq = 2.0 * (1.0 - st::math::t_cdf(std::abs(t_seq), df));
        const double t_per = (se_half > 0.0) ? per_eff / se_half : 0.0;
        const double p_per = 2.0 * (1.0 - st::math::t_cdf(std::abs(t_per), df));
        const double t_trt = (se_half > 0.0) ? trt_eff / se_half : 0.0;
        const double p_trt = 2.0 * (1.0 - st::math::t_cdf(std::abs(t_trt), df));

        const double lo = req.option_double("LowerLimit", -0.22314355);
        const double hi = req.option_double("UpperLimit", 0.22314355);
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 1e-4, 0.25);

        std::string note = log_tf
            ? ("GMR = " + fmt_num(std::exp(trt_eff), 4) +
               " (" + fmt_num(std::exp(trt_eff) * 100.0, 4) + "%)")
            : ("Treatment contrast (" + seq_levels[0] + " vs " + seq_levels[1] + ")");

        auto out = build_tost_output("EQUIVCROSSED", "2x2 Crossover Bioequivalence TOST",
                                     log_tf ? "ln(T/R)" : "Treatment Effect",
                                     trt_eff, se_half, df, lo, hi, alpha, note);

        TableOutput eff;
        eff.key = "effects";
        eff.title = "Crossover Effects Analysis";
        eff.headers = {"Effect", "Estimate", "Std. Error", "t-Statistic", "DF", "P-Value"};
        eff.rows = {
            {cell_str("Treatment"), cell_num(trt_eff), cell_num(se_half), cell_num(t_trt), cell_num(df), cell_num(p_trt)},
            {cell_str("Period"), cell_num(per_eff), cell_num(se_half), cell_num(t_per), cell_num(df), cell_num(p_per)},
            {cell_str("Sequence (Carryover)"), cell_num(seq_eff), cell_num(se_seq), cell_num(t_seq), cell_num(df), cell_num(p_seq)}
        };
        out.tables.push_back(std::move(eff));

        out.scalars["treatment_effect"] = trt_eff;
        out.scalars["period_effect"] = per_eff;
        out.scalars["sequence_effect"] = seq_eff;
        out.scalars["p_sequence"] = p_seq;
        out.scalars["p_period"] = p_per;
        if (log_tf) out.scalars["gmr"] = std::exp(trt_eff);
        return out;
    }
};

// -----------------------------------------------------------------------------
// 18. EQUIVVAR1 — Equivalence Test (Variance to Target)
// -----------------------------------------------------------------------------
class EquivVar1Procedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "EQUIVVAR1",
            "Equivalence Test (Variance to Target)",
            "Compare/Equivalence & Noninferiority/Variance to Target",
            "Compare",
            "TOST equivalence and noninferiority test comparing sample variance (or std. dev.) "
            "against [LowerLimit, UpperLimit] using the chi-squared distribution.",
            "Equivalence & Noninferiority Tests (Comparing Variance to Target).md",
            {"equivalence", "variance", "chi-squared", "tost"},
            {"EQUIV_VAR1"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Column (optional)", InputKind::NumericColumn, false, "Numeric column (or summary options)"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LowerLimit", "Lower Variance Limit", OptionKind::Double, 0.5, 1e-12, 1e12, true, {}, "Lower bound L (>0)"},
            {"UpperLimit", "Upper Variance Limit", OptionKind::Double, 2.0, 1e-12, 1e12, true, {}, "Upper bound U (>L)"},
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "One-sided alpha"},
            {"StdDev", "Sample Std. Dev. (summary)", OptionKind::Double, 1.0, 0.0, 1e12, true, {}, "Summary std dev"},
            {"N", "Sample Size (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"tost_results", "Variance Equivalence Results", OutputKind::Table, true, {}},
            {"equiv_plot", "Variance Equivalence Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        double s2 = 1.0, df = 29.0;
        const std::string cname = req.input_str("Data");
        if (!cname.empty()) {
            const auto* col = databook.resolve_column(cname);
            if (!col) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found");
            const auto st = st::math::compute_summary_stats(extract_numeric(*col, req).values);
            if (st.count < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >= 2 obs");
            s2 = st.variance;
            df = static_cast<double>(st.count - 1);
        } else {
            const double sd = req.option_double("StdDev", 1.0);
            const double n = req.option_double("N", 30.0);
            s2 = sd * sd;
            df = n - 1.0;
        }
        const double lo = req.option_double("LowerLimit", 0.5);
        const double hi = req.option_double("UpperLimit", 2.0);
        if (lo <= 0.0 || lo >= hi) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Require 0 < LowerLimit < UpperLimit");
        }
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 1e-4, 0.25);

        const double chi2_lo = df * s2 / lo;
        const double chi2_hi = df * s2 / hi;
        const double p_lo = 1.0 - st::math::chi2_cdf(chi2_lo, df);
        const double p_hi = st::math::chi2_cdf(chi2_hi, df);
        const double p_tost = std::max(p_lo, p_hi);
        const double ci_lo = df * s2 / st::math::chi2_quantile(1.0 - alpha, df);
        const double ci_hi = df * s2 / st::math::chi2_quantile(alpha, df);
        const bool equiv = (p_tost < alpha);

        ProcedureOutput out;
        out.procedure_id = "EQUIVVAR1";
        out.title = "Equivalence Test (Variance to Target)";
        TableOutput t;
        t.key = "tost_results";
        t.title = "Chi-Squared Variance TOST Results";
        t.headers = {"Test", "Null", "Chi-Squared", "DF", "P-Value", "Decision"};
        t.rows = {
            {cell_str("Lower Bound"), cell_str("sigma^2 <= " + fmt_num(lo, 4)), cell_num(chi2_lo), cell_num(df), cell_num(p_lo), cell_str(p_lo < alpha ? "Reject" : "Fail")},
            {cell_str("Upper Bound"), cell_str("sigma^2 >= " + fmt_num(hi, 4)), cell_num(chi2_hi), cell_num(df), cell_num(p_hi), cell_str(p_hi < alpha ? "Reject" : "Fail")},
            {cell_str("TOST Overall"), cell_str("outside [" + fmt_num(lo, 4) + ", " + fmt_num(hi, 4) + "]"), cell_blank(), cell_num(df), cell_num(p_tost), cell_str(equiv ? "Equivalent" : "Not equivalent")}
        };
        t.footnotes.push_back(fmt_num((1.0 - 2.0 * alpha) * 100.0, 4) + "% CI: [" + fmt_num(ci_lo) + ", " + fmt_num(ci_hi) + "]");
        out.tables.push_back(std::move(t));
        out.plots.push_back(make_equiv_ci_plot("Variance Equivalence Plot", "s^2", s2, ci_lo, ci_hi, lo, hi, alpha));
        out.scalars = {
            {"variance", s2}, {"df", df}, {"chi2_lower", chi2_lo}, {"chi2_upper", chi2_hi},
            {"p_lower", p_lo}, {"p_upper", p_hi}, {"p_tost", p_tost},
            {"ci_lower", ci_lo}, {"ci_upper", ci_hi}, {"equivalent", equiv ? 1.0 : 0.0}
        };
        out.analysis_summary = "Variance Equivalence Test: s^2 = " + fmt_num(s2) + ", TOST p = " + fmt_pval(p_tost) + ".";
        return out;
    }
};

// -----------------------------------------------------------------------------
// 19. EQUIVVAR2 — Equivalence Test (Two Variances)
// -----------------------------------------------------------------------------
class EquivVar2Procedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "EQUIVVAR2",
            "Equivalence Test (Two Variances)",
            "Compare/Equivalence & Noninferiority/Two Variances",
            "Compare",
            "TOST equivalence and noninferiority test comparing the ratio of two population "
            "variances (sigma1^2 / sigma2^2) against [LowerLimit, UpperLimit] via F-distribution.",
            "Equivalence & Noninferiority Tests (Comparing Two Variances).md",
            {"equivalence", "variance ratio", "f-test", "tost"},
            {"EQUIV_VAR2"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Sample1", "Sample 1 (optional)", InputKind::NumericColumn, false, "First sample column"},
            {"Sample2", "Sample 2 (optional)", InputKind::NumericColumn, false, "Second sample column"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LowerLimit", "Lower Ratio Limit", OptionKind::Double, 0.5, 1e-12, 1e12, true, {}, "Lower variance ratio bound"},
            {"UpperLimit", "Upper Ratio Limit", OptionKind::Double, 2.0, 1e-12, 1e12, true, {}, "Upper variance ratio bound"},
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "One-sided alpha"},
            {"StdDev1", "Std. Dev. 1 (summary)", OptionKind::Double, 1.0, 0.0, 1e12, true, {}, "Summary SD 1"},
            {"StdDev2", "Std. Dev. 2 (summary)", OptionKind::Double, 1.0, 0.0, 1e12, true, {}, "Summary SD 2"},
            {"N1", "N1 (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n1"},
            {"N2", "N2 (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n2"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"tost_results", "Variance Ratio Equivalence Results", OutputKind::Table, true, {}},
            {"equiv_plot", "Variance Ratio Equivalence Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        double v1 = 1.0, v2 = 1.0, df1 = 29.0, df2 = 29.0;
        const std::string s1 = req.input_str("Sample1");
        const std::string s2 = req.input_str("Sample2");
        if (!s1.empty() && !s2.empty()) {
            const auto* c1 = databook.resolve_column(s1);
            const auto* c2 = databook.resolve_column(s2);
            if (!c1 || !c2) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Columns not found");
            const auto st1 = st::math::compute_summary_stats(extract_numeric(*c1, req).values);
            const auto st2 = st::math::compute_summary_stats(extract_numeric(*c2, req).values);
            if (st1.count < 2 || st2.count < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "Need >= 2 per sample");
            v1 = st1.variance; v2 = st2.variance;
            df1 = static_cast<double>(st1.count - 1);
            df2 = static_cast<double>(st2.count - 1);
        } else {
            const double sd1 = req.option_double("StdDev1", 1.0);
            const double sd2 = req.option_double("StdDev2", 1.0);
            v1 = sd1 * sd1; v2 = sd2 * sd2;
            df1 = req.option_double("N1", 30.0) - 1.0;
            df2 = req.option_double("N2", 30.0) - 1.0;
        }
        const double lo = req.option_double("LowerLimit", 0.5);
        const double hi = req.option_double("UpperLimit", 2.0);
        if (v2 <= 0.0 || lo <= 0.0 || lo >= hi) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Invalid variance ratio inputs");
        }
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 1e-4, 0.25);

        const double ratio = v1 / v2;
        const double f_lo = ratio / lo;
        const double f_hi = ratio / hi;
        const double p_lo = 1.0 - st::math::f_cdf(f_lo, df1, df2);
        const double p_hi = st::math::f_cdf(f_hi, df1, df2);
        const double p_tost = std::max(p_lo, p_hi);
        const double ci_lo = ratio / st::math::f_quantile(1.0 - alpha, df1, df2);
        const double ci_hi = ratio / st::math::f_quantile(alpha, df1, df2);
        const bool equiv = (p_tost < alpha);

        ProcedureOutput out;
        out.procedure_id = "EQUIVVAR2";
        out.title = "Equivalence Test (Two Variances)";
        TableOutput t;
        t.key = "tost_results";
        t.title = "F-Test Variance Ratio TOST Results";
        t.headers = {"Test", "Null", "F-Statistic", "DF", "P-Value", "Decision"};
        const std::string df_s = fmt_num(df1, 4) + ", " + fmt_num(df2, 4);
        t.rows = {
            {cell_str("Lower Bound"), cell_str("ratio <= " + fmt_num(lo, 4)), cell_num(f_lo), cell_str(df_s), cell_num(p_lo), cell_str(p_lo < alpha ? "Reject" : "Fail")},
            {cell_str("Upper Bound"), cell_str("ratio >= " + fmt_num(hi, 4)), cell_num(f_hi), cell_str(df_s), cell_num(p_hi), cell_str(p_hi < alpha ? "Reject" : "Fail")},
            {cell_str("TOST Overall"), cell_str("outside [" + fmt_num(lo, 4) + ", " + fmt_num(hi, 4) + "]"), cell_blank(), cell_str(df_s), cell_num(p_tost), cell_str(equiv ? "Equivalent" : "Not equivalent")}
        };
        t.footnotes.push_back(fmt_num((1.0 - 2.0 * alpha) * 100.0, 4) + "% CI: [" + fmt_num(ci_lo) + ", " + fmt_num(ci_hi) + "]");
        out.tables.push_back(std::move(t));
        out.plots.push_back(make_equiv_ci_plot("Variance Ratio Equivalence Plot", "s1^2/s2^2", ratio, ci_lo, ci_hi, lo, hi, alpha));
        out.scalars = {
            {"ratio", ratio}, {"df1", df1}, {"df2", df2},
            {"p_lower", p_lo}, {"p_upper", p_hi}, {"p_tost", p_tost},
            {"ci_lower", ci_lo}, {"ci_upper", ci_hi}, {"equivalent", equiv ? 1.0 : 0.0}
        };
        out.analysis_summary = "Two-Variance Equivalence Test: ratio = " + fmt_num(ratio) + ", TOST p = " + fmt_pval(p_tost) + ".";
        return out;
    }
};

}  // namespace

void register_compare_equiv(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<EquivOneProcedure>());
    registry.register_procedure(std::make_shared<EquivTwoProcedure>());
    registry.register_procedure(std::make_shared<EquivPairedProcedure>());
    registry.register_procedure(std::make_shared<EquivCrossedProcedure>());
    registry.register_procedure(std::make_shared<EquivVar1Procedure>());
    registry.register_procedure(std::make_shared<EquivVar2Procedure>());
}

}  // namespace st::proc::detail
