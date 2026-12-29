// =============================================================================
//  compare_equiv.cpp — EQUIVONE, EQUIVTWO, EQUIVPAIRED, EQUIVCROSSED,
//                      EQUIVVAR1, EQUIVVAR2
// =============================================================================

#include "compare_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {
namespace {

using namespace st::engine;

// Which null hypothesis is tested.
enum class Hypothesis { Equivalence, NotBelowLower, NotAboveUpper };

OptionSpec hypothesis_option() {
    return {"Hypothesis", "Goal", OptionKind::Enum, "equivalence", 0.0, 0.0, false,
            {"equivalence", "noninferior-lower", "noninferior-upper"},
            "equivalence: inside both limits; noninferior-lower: not below the lower limit; "
            "noninferior-upper: not above the upper limit"};
}

OptionSpec interval_option(bool standard = false) {
    return {"CI1Minus2Alpha", "Display 100(1-2alpha)% C.I.", OptionKind::Bool, standard, 0.0, 0.0, false, {},
            "On: the usual 100(1-2 alpha)% interval. Off: the 100(1-alpha)% interval for equivalence tests, which always "
            "reaches the point of exact equality"};
}

struct EquivSettings {
    Hypothesis hypothesis{Hypothesis::Equivalence};
    double alpha{0.05};
    bool usual_interval{false};
};

st::core::Result<EquivSettings> read_settings(const ProcedureRequest& req, bool usual_interval = false) {
    auto h = choice_option(req, "Hypothesis", "equivalence", {"equivalence", "noninferior-lower", "noninferior-upper"});
    if (!h) return h.error();
    EquivSettings s;
    if (*h == "noninferior-lower") s.hypothesis = Hypothesis::NotBelowLower;
    if (*h == "noninferior-upper") s.hypothesis = Hypothesis::NotAboveUpper;
    s.alpha = req.option_double("Alpha", 0.05);
    if (!(s.alpha > 0.0 && s.alpha < 0.5)) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Alpha must be between 0 and 0.5");
    }
    s.usual_interval = req.option_bool("CI1Minus2Alpha", usual_interval);
    return s;
}

// Everything the result tables need for one comparison, whatever distribution the two one-sided tests use.
struct EquivResult {
    std::string label;      // what is estimated
    std::string df_text;
    std::string note;
    double est{kNaN};
    double se{kNaN};
    double equality{0.0};   // value of the parameter when there is no difference at all
    double lower_limit{0.0};
    double upper_limit{0.0};
    double stat_lower{kNaN};
    double stat_upper{kNaN};
    double p_lower{kNaN};
    double p_upper{kNaN};
    double ci_lower{kNaN};  // one-sided 1 - alpha bounds; together a 1 - 2 alpha interval
    double ci_upper{kNaN};
    std::map<std::string, double> extra;  // further scalars
};

struct EquivText {
    std::string id;
    std::string title;
    std::string stat_name;  // column header of the test statistic
    std::string parameter;  // vertical axis when there is more than one comparison
};

// Joint outcome of the two one-sided tests; fills in the interval that is displayed.
struct EquivOutcome {
    double p{kNaN};
    bool shown{false};
    std::string verdict;
};

EquivOutcome conclude(const EquivSettings& cfg, EquivResult& r, bool reach_equality) {
    const bool use_lower = cfg.hypothesis != Hypothesis::NotAboveUpper;
    const bool use_upper = cfg.hypothesis != Hypothesis::NotBelowLower;
    const bool both = use_lower && use_upper;
    EquivOutcome out;
    out.p = use_lower ? r.p_lower : r.p_upper;
    if (both) out.p = (std::isnan(r.p_lower) || std::isnan(r.p_upper)) ? kNaN : std::max(r.p_lower, r.p_upper);
    out.shown = out.p < cfg.alpha;
    if (!use_lower) r.ci_lower = kNaN;
    if (!use_upper) r.ci_upper = kNaN;
    if (reach_equality) {
        if (!std::isnan(r.ci_lower)) r.ci_lower = std::min(r.equality, r.ci_lower);
        if (!std::isnan(r.ci_upper)) r.ci_upper = std::max(r.equality, r.ci_upper);
    }
    if (std::isnan(out.p)) out.verdict = "Not computable";
    else if (out.shown) out.verdict = both ? "Equivalent" : "Noninferior";
    else out.verdict = both ? "Not shown to be equivalent" : "Not shown to be noninferior";
    return out;
}

ProcedureOutput render_equivalence(const ProcedureRequest& req, const EquivSettings& cfg, const EquivText& text,
                                   std::vector<EquivResult> results) {
    const bool use_lower = cfg.hypothesis != Hypothesis::NotAboveUpper;
    const bool use_upper = cfg.hypothesis != Hypothesis::NotBelowLower;
    const bool both = use_lower && use_upper;
    // Limits that leave out the point of equality (for example absolute limits without a target) need the usual interval.
    const bool reach_equality = both && !cfg.usual_interval && results.front().equality > results.front().lower_limit &&
                                results.front().equality < results.front().upper_limit;
    const double level = (both && !reach_equality ? 1.0 - 2.0 * cfg.alpha : 1.0 - cfg.alpha) * 100.0;
    const std::string ci_name = fmt_num(level, 4) + "% " + (both ? "confidence interval" : "confidence bound");
    std::vector<EquivOutcome> outcomes;
    for (auto& r : results) outcomes.push_back(conclude(cfg, r, reach_equality));

    ProcedureOutput out;
    out.procedure_id = text.id;
    out.title = text.title;
    if (std::any_of(outcomes.begin(), outcomes.end(), [](const auto& o) { return std::isnan(o.p); })) {
        out.warnings.push_back(not_computable_note());
    }

    const bool single = results.size() == 1;
    const auto& r0 = results.front();
    const std::string lo_s = fmt_num(r0.lower_limit, 5);
    const std::string hi_s = fmt_num(r0.upper_limit, 5);
    if (req.output_enabled("tost_results")) {
        TableOutput t;
        t.key = "tost_results";
        t.title = both ? "Equivalence Test (Two One-Sided Tests)" : "Noninferiority Test";
        if (single) {
            const auto& o = outcomes.front();
            t.headers = {"Test", "Null Hypothesis", text.stat_name, "DF", "P-Value", "Decision"};
            if (use_lower) {
                t.rows.push_back({cell_str("Lower limit"), cell_str(r0.label + " <= " + lo_s), cell_num(r0.stat_lower),
                                  cell_str(r0.df_text), cell_num(r0.p_lower), cell_str(decision_text(r0.p_lower, cfg.alpha))});
            }
            if (use_upper) {
                t.rows.push_back({cell_str("Upper limit"), cell_str(r0.label + " >= " + hi_s), cell_num(r0.stat_upper),
                                  cell_str(r0.df_text), cell_num(r0.p_upper), cell_str(decision_text(r0.p_upper, cfg.alpha))});
            }
            t.rows.push_back({cell_str("Overall"),
                              cell_str(both ? "outside [" + lo_s + ", " + hi_s + "]" : "inferior"),
                              cell_blank(), cell_str(r0.df_text), cell_num(o.p), cell_str(o.verdict)});
        } else {
            t.headers = {"Comparison", "DF"};
            if (use_lower) t.headers.insert(t.headers.end(), {"Lower " + text.stat_name, "Lower P-Value"});
            if (use_upper) t.headers.insert(t.headers.end(), {"Upper " + text.stat_name, "Upper P-Value"});
            if (both) t.headers.push_back("Maximum P-Value");
            t.headers.push_back("Conclusion (alpha=" + fmt_num(cfg.alpha, 3) + ")");
            for (std::size_t i = 0; i < results.size(); ++i) {
                const auto& r = results[i];
                std::vector<CellValue> row = {cell_str(r.label), cell_str(r.df_text)};
                if (use_lower) row.insert(row.end(), {cell_num(r.stat_lower), cell_num(r.p_lower)});
                if (use_upper) row.insert(row.end(), {cell_num(r.stat_upper), cell_num(r.p_upper)});
                if (both) row.push_back(cell_num(outcomes[i].p));
                row.push_back(cell_str(outcomes[i].verdict));
                t.rows.push_back(std::move(row));
            }
            t.footnotes.push_back("Each comparison is tested at alpha = " + fmt_num(cfg.alpha, 3) +
                                  "; there is no adjustment for the number of comparisons.");
        }
        if (!r0.note.empty()) t.footnotes.push_back(r0.note);
        out.tables.push_back(std::move(t));
    }
    if (req.output_enabled("confidence_interval")) {
        TableOutput t;
        t.key = "confidence_interval";
        t.title = ci_name;
        t.headers = {single ? "Parameter" : "Comparison", "Estimate", "Std. Error", "Lower CI", "Upper CI", "Lower Limit", "Upper Limit"};
        for (const auto& r : results) {
            t.rows.push_back({cell_str(r.label), cell_num(r.est), cell_num(r.se), cell_num(r.ci_lower), cell_num(r.ci_upper),
                              use_lower ? cell_num(r.lower_limit) : cell_blank(), use_upper ? cell_num(r.upper_limit) : cell_blank()});
        }
        if (reach_equality) {
            t.footnotes.push_back("The interval always reaches " + fmt_num(r0.equality) +
                                  ", the value for exact equality (Hsu et al., 1994).");
        }
        out.tables.push_back(std::move(t));
    }
    if (req.output_enabled("equiv_plot")) {
        PlotSpec p_out;
        p_out.key = "equiv_plot";
        p_out.title = text.title + ": Equivalence Plot";
        p_out.kind = PlotKind::ErrorBar;
        p_out.y_label = single ? r0.label : text.parameter;
        for (const bool passed : {true, false}) {
            PlotSeries s;
            s.name = single ? ci_name : ci_name + (passed ? ", passed" : ", not shown");
            s.kind = PlotKind::ErrorBar;
            s.color = passed ? "#16A34A" : "#DC2626";
            for (std::size_t i = 0; i < results.size(); ++i) {
                const auto& r = results[i];
                if (outcomes[i].shown != passed) continue;
                s.x.push_back(static_cast<double>(i + 1));
                s.y.push_back(r.est);
                s.lower.push_back(std::isfinite(r.ci_lower) ? r.ci_lower : r.est);
                s.upper.push_back(std::isfinite(r.ci_upper) ? r.ci_upper : r.est);
                s.labels.push_back(r.label);
            }
            if (!s.x.empty()) p_out.series.push_back(std::move(s));
        }
        if (use_lower) p_out.ref_lines.push_back({true, r0.lower_limit, "L = " + lo_s, "#DC2626", "dash"});
        if (use_upper) p_out.ref_lines.push_back({true, r0.upper_limit, "U = " + hi_s, "#DC2626", "dash"});
        out.plots.push_back(std::move(p_out));
    }

    double passed = 0.0;
    for (std::size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        const std::string suffix = single ? "" : "_" + std::to_string(i + 1);  // numbered in table order
        const std::map<std::string, double> values = {
            {"estimate", r.est}, {"p_lower", r.p_lower}, {"p_upper", r.p_upper}, {"p_tost", outcomes[i].p},
            {"ci_lower", r.ci_lower}, {"ci_upper", r.ci_upper}, {"equivalent", outcomes[i].shown ? 1.0 : 0.0}};
        for (const auto& [k, v] : values) out.scalars[k + suffix] = v;
        for (const auto& [k, v] : r.extra) out.scalars[k + suffix] = v;
        if (outcomes[i].shown) passed += 1.0;
    }
    out.scalars["lower_limit"] = r0.lower_limit;
    out.scalars["upper_limit"] = r0.upper_limit;
    if (single) {
        const auto& o = outcomes.front();
        out.analysis_summary = text.title + ": " + r0.label + " = " + fmt_num(r0.est) + ", " + ci_name + " [" +
                               fmt_num(r0.ci_lower) + ", " + fmt_num(r0.ci_upper) + "], p = " + fmt_pval(o.p) + " (" +
                               o.verdict + ").";
    } else {
        out.scalars["comparisons"] = static_cast<double>(results.size());
        out.scalars["comparisons_passed"] = passed;
        out.analysis_summary = text.title + ": " + fmt_num(passed) + " of " + std::to_string(results.size()) +
                               " comparisons shown to be " + (both ? "equivalent" : "noninferior") + " at alpha = " +
                               fmt_num(cfg.alpha, 3) + ".";
    }
    return out;
}

// Two one-sided t-tests, or z-tests when df is infinite.
EquivResult location_test(const EquivSettings& cfg, const std::string& label, double est, double se, double df,
                          double lower_lim, double upper_lim, double equality, const std::string& note = {}) {
    const bool is_z = std::isinf(df);
    EquivResult r;
    r.label = label;
    r.df_text = is_z ? "" : fmt_num(df);
    r.note = note;
    r.est = est;
    r.se = se;
    r.equality = equality;
    r.lower_limit = lower_lim;
    r.upper_limit = upper_lim;
    const double scale = std::max({std::abs(est), std::abs(lower_lim), std::abs(upper_lim)});
    r.stat_lower = t_ratio(est - lower_lim, se, scale);
    r.stat_upper = t_ratio(upper_lim - est, se, scale);
    r.p_lower = is_z ? normal_upper(r.stat_lower) : t_upper(r.stat_lower, df);
    r.p_upper = is_z ? normal_upper(r.stat_upper) : t_upper(r.stat_upper, df);
    const double crit = is_z ? st::math::normal_quantile(1.0 - cfg.alpha) : st::math::t_quantile(1.0 - cfg.alpha, df);
    r.ci_lower = est - crit * se;
    r.ci_upper = est + crit * se;
    r.extra = {{"std_error", se}, {"df", is_z ? kNaN : df}, {"t_lower", r.stat_lower}, {"t_upper", r.stat_upper}};
    return r;
}

// Summary-statistics input: a sample size of at least 2 and a non-negative standard deviation.
std::string check_summary(const std::string& n_name, double n, const std::string& sd_name, double sd) {
    if (!(n >= 2.0) || !std::isfinite(n)) return n_name + " must be at least 2";
    if (!(sd >= 0.0) || !std::isfinite(sd)) return sd_name + " must not be negative";
    return {};
}

struct SampleSummary {
    std::string name;
    double n{0.0};
    double mean{0.0};
    double sd{0.0};
    double minimum{kNaN};  // unknown for summary statistics
    double maximum{kNaN};
};

SampleSummary summarize(const std::string& name, const std::vector<double>& values) {
    const auto st = st::math::compute_summary_stats(values);
    return {name, static_cast<double>(st.count), st.mean, st.stddev, st.minimum, st.maximum};
}

std::vector<InputFieldSpec> sample_statistics_inputs() {
    return {
        {"Group", "Sample Code (stacked)", InputKind::AnyColumn, false, "Column that says which sample each data value belongs to"},
        {"Sizes", "Sample Sizes", InputKind::NumericColumn, false, "Summary statistics: one sample size per row"},
        {"Means", "Sample Means", InputKind::NumericColumn, false, "Summary statistics: one mean per row"},
        {"StdDevs", "Sample Std. Deviations", InputKind::NumericColumn, false, "Summary statistics: one standard deviation per row"},
        {"Labels", "Sample Labels", InputKind::AnyColumn, false, "Summary statistics: optional sample names"}
    };
}

std::vector<InputFieldSpec> two_or_more_inputs() {
    std::vector<InputFieldSpec> in = {
        {"Sample1", "Sample 1 (optional)", InputKind::NumericColumn, false, "First numeric sample column"},
        {"Sample2", "Sample 2 (optional)", InputKind::NumericColumn, false, "Second numeric sample column"},
        {"Data", "Data Column(s)", InputKind::NumericColumnList, false,
         "Two or more sample columns, or one stacked column together with a sample code"}
    };
    const auto more = sample_statistics_inputs();
    in.insert(in.end(), more.begin(), more.end());
    return in;
}

// Samples given as data columns, as data with a code column, or as columns of summary statistics.
// Empty when none of these inputs is filled in.
st::core::Result<std::vector<SampleSummary>> read_samples(const st::model::DataBook& databook, const ProcedureRequest& req,
                                                          bool need_means) {
    using st::core::ErrorCode;
    using st::core::make_error;
    std::vector<SampleSummary> out;
    std::vector<std::string> columns = req.input_list("Data");
    const std::string s1 = req.input_str("Sample1");
    const std::string s2 = req.input_str("Sample2");
    const std::string sizes = req.input_str("Sizes");
    if (s1.empty() != s2.empty()) {
        return make_error(ErrorCode::InvalidArgument,
                          std::string(s1.empty() ? "Sample1" : "Sample2") + " is missing: choose both sample columns, or neither to use summary statistics");
    }
    if ((!columns.empty() ? 1 : 0) + (!s1.empty() ? 1 : 0) + (!sizes.empty() ? 1 : 0) > 1) {
        return make_error(ErrorCode::InvalidArgument,
                          "Use only one kind of input: Sample1 with Sample2, data columns, or columns of summary statistics");
    }
    if (!s1.empty()) columns = {s1, s2};

    if (!req.input_str("Group").empty()) {
        if (columns.size() != 1) return make_error(ErrorCode::InvalidArgument, "A sample code needs exactly one data column");
        const auto gd = extract_grouped_data(databook, req, "Data", "Group");
        if (!gd) return gd.error();
        for (std::size_t g = 0; g < gd->groups.size(); ++g) out.push_back(summarize(gd->labels[g], gd->groups[g]));
        if (out.empty()) return make_error(ErrorCode::InsufficientData, "The data column has no usable values");
    } else if (!columns.empty()) {
        for (const auto& name : columns) {
            const auto* col = databook.resolve_column(name);
            if (!col) return make_error(ErrorCode::InvalidArgument, "Column not found: " + name);
            out.push_back(summarize(col->name, extract_numeric(*col, req).values));
        }
    } else if (!sizes.empty()) {
        const auto* n_col = databook.resolve_column(sizes);
        const auto* m_col = databook.resolve_column(req.input_str("Means"));
        const auto* s_col = databook.resolve_column(req.input_str("StdDevs"));
        const std::string label_name = req.input_str("Labels");
        const auto* l_col = label_name.empty() ? nullptr : databook.resolve_column(label_name);
        if (!n_col || !s_col || (need_means && !m_col)) {
            return make_error(ErrorCode::InvalidArgument, std::string("Summary statistics need the columns Sizes, ") +
                                                              (need_means ? "Means and StdDevs" : "and StdDevs"));
        }
        if (!label_name.empty() && !l_col) return make_error(ErrorCode::InvalidArgument, "Column not found: " + label_name);
        std::size_t rows = std::min(n_col->size(), s_col->size());
        if (m_col) rows = std::min(rows, m_col->size());
        for (std::size_t i = 0; i < rows; ++i) {
            if (req.is_row_excluded(i)) continue;
            SampleSummary s;
            s.n = n_col->as_double(i);
            s.mean = m_col ? m_col->as_double(i) : kNaN;
            s.sd = s_col->as_double(i);
            if (!st::core::is_finite_data(s.n) && !st::core::is_finite_data(s.sd)) continue;  // empty row
            const std::string at = " in row " + std::to_string(i + 1);
            const std::string msg = check_summary("Sizes" + at, s.n, "StdDevs" + at, s.sd);
            if (!msg.empty()) return make_error(ErrorCode::InvalidArgument, msg);
            if (need_means && !st::core::is_finite_data(s.mean)) return make_error(ErrorCode::InvalidArgument, "Means" + at + " is missing");
            s.name = (l_col && i < l_col->size() && !l_col->is_missing(i)) ? format_factor_value(*l_col, i)
                                                                           : "Sample " + std::to_string(out.size() + 1);
            out.push_back(std::move(s));
        }
        if (out.empty()) return make_error(ErrorCode::InsufficientData, "The summary statistics columns have no usable rows");
    }
    for (const auto& s : out) {
        if (s.n < 2.0) return make_error(ErrorCode::InsufficientData, "Sample " + s.name + " needs at least 2 values");
    }
    return out;
}

// At least two samples; the two sets of summary options are used when there is no other input.
st::core::Result<std::vector<SampleSummary>> read_two_or_more(const st::model::DataBook& databook, const ProcedureRequest& req,
                                                              bool need_means) {
    using st::core::ErrorCode;
    using st::core::make_error;
    auto samples = read_samples(databook, req, need_means);
    if (!samples) return samples.error();
    if (samples->empty()) {
        for (const std::string i : {"1", "2"}) {
            SampleSummary s;
            s.name = i;
            s.mean = need_means ? req.option_double("Mean" + i, 0.0) : kNaN;
            s.sd = req.option_double("StdDev" + i, 1.0);
            s.n = req.option_double("N" + i, 30.0);
            const std::string msg = check_summary("N" + i, s.n, "StdDev" + i, s.sd);
            if (!msg.empty()) return make_error(ErrorCode::InvalidArgument, msg);
            samples->push_back(std::move(s));
        }
    }
    if (samples->size() < 2) return make_error(ErrorCode::InsufficientData, "At least 2 samples are needed");
    return samples;
}

// Every pair of samples; one row of output each, so keep the number readable.
st::core::Result<std::vector<std::pair<std::size_t, std::size_t>>> sample_pairs(std::size_t k) {
    if (k > 100) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    std::to_string(k) + " samples give too many pairs; at most 100 samples can be compared");
    }
    std::vector<std::pair<std::size_t, std::size_t>> out;
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = i + 1; j < k; ++j) out.emplace_back(i, j);
    }
    return out;
}

const OutputPaneSpec& sample_stats_pane() {
    static const OutputPaneSpec pane{"sample_stats", "Sample Statistics", OutputKind::Table, true, {}};
    return pane;
}

void add_sample_stats(ProcedureOutput& out, const ProcedureRequest& req, const std::vector<SampleSummary>& samples) {
    if (!req.output_enabled("sample_stats")) return;
    TableOutput t;
    t.key = "sample_stats";
    t.title = "Sample Statistics";
    t.headers = {"Sample", "n", "Minimum", "Maximum", "Mean", "Std. Deviation"};
    for (const auto& s : samples) {
        auto known = [](double v) { return std::isnan(v) ? cell_blank() : cell_num(v); };
        t.rows.push_back({cell_str(s.name), cell_num(s.n), known(s.minimum), known(s.maximum), known(s.mean), cell_num(s.sd)});
    }
    out.tables.insert(out.tables.begin(), std::move(t));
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
        std::vector<InputFieldSpec> in = {
            {"Data", "Data Column(s) (optional)", InputKind::NumericColumnList, false,
             "One column per sample, or one stacked column with a sample code (or use summary options)"}
        };
        const auto more = sample_statistics_inputs();
        in.insert(in.end(), more.begin(), more.end());
        return in;
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LowerLimit", "Lower Equivalence Limit", OptionKind::Double, -1.0, 0.0, 0.0, false, {}, "Lower bound L"},
            {"UpperLimit", "Upper Equivalence Limit", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Upper bound U"},
            {"Target", "Target Value", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Center target (margin = target + [L, U] if relative)"},
            hypothesis_option(),
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "One-sided TOST alpha"},
            {"UseZ", "Use z Instead of t", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Normal instead of Student's t distribution"},
            interval_option(),
            {"SampleMean", "Sample Mean (summary)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Summary mean if no column"},
            {"StdDev", "Std. Dev. (summary)", OptionKind::Double, 1.0, 0.0, 1e300, true, {}, "Summary std dev if no column"},
            {"N", "Sample Size (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n if no column"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            sample_stats_pane(),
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
        const auto cfg = read_settings(req);
        if (!cfg) return cfg.error();
        auto samples = read_samples(databook, req, true);
        if (!samples) return samples.error();
        if (samples->empty()) {
            SampleSummary s;
            s.name = "Sample";
            s.n = req.option_double("N", 30.0);
            s.sd = req.option_double("StdDev", 1.0);
            s.mean = req.option_double("SampleMean", 0.0);
            const std::string msg = check_summary("N", s.n, "StdDev", s.sd);
            if (!msg.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, msg);
            samples->push_back(std::move(s));
        }
        const double target = req.option_double("Target", 0.0);
        const double lo = target + req.option_double("LowerLimit", -1.0);
        const double hi = target + req.option_double("UpperLimit", 1.0);
        if (lo >= hi) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "LowerLimit must be < UpperLimit");
        const bool use_z = req.option_bool("UseZ", false);
        std::vector<EquivResult> results;
        for (const auto& s : *samples) {
            const std::string label = samples->size() == 1 ? "Mean" : s.name + " v target";
            results.push_back(location_test(*cfg, label, s.mean, s.sd / std::sqrt(s.n), use_z ? kInf : s.n - 1.0, lo, hi, target,
                                            "Estimates and limits are on the scale of the mean; target = " + fmt_num(target) + "."));
            results.back().extra["difference"] = s.mean - target;
        }
        const EquivText text{"EQUIVONE", "Equivalence Test (Mean to Target)", use_z ? "z-Statistic" : "t-Statistic", "Mean"};
        auto out = render_equivalence(req, *cfg, text, std::move(results));
        add_sample_stats(out, req, *samples);
        return out;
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

    std::vector<InputFieldSpec> inputs() const override { return two_or_more_inputs(); }

    std::vector<OptionSpec> options() const override {
        return {
            {"LowerLimit", "Lower Equivalence Limit", OptionKind::Double, -1.0, 0.0, 0.0, false, {}, "Lower bound L"},
            {"UpperLimit", "Upper Equivalence Limit", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Upper bound U"},
            hypothesis_option(),
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "One-sided TOST alpha"},
            {"StandardError", "Standard Error", OptionKind::Enum, nullptr, 0.0, 0.0, false,
             {"pool-two", "pool-all", "unequal", "z"},
             "pool-two: pool the 2 variances compared; pool-all: pool the variances of all samples; unequal: Welch; "
             "z: normal distribution with separate variances. If not set, EqualVar decides"},
            {"EqualVar", "Assume Equal Variances", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Used when Standard Error is not set: on = pool-two, off = unequal"},
            interval_option(),
            {"Mean1", "Mean 1 (summary)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Summary mean 1"},
            {"Mean2", "Mean 2 (summary)", OptionKind::Double, 0.0, 0.0, 0.0, false, {}, "Summary mean 2"},
            {"StdDev1", "Std. Dev. 1 (summary)", OptionKind::Double, 1.0, 0.0, 1e300, true, {}, "Summary SD 1"},
            {"StdDev2", "Std. Dev. 2 (summary)", OptionKind::Double, 1.0, 0.0, 1e300, true, {}, "Summary SD 2"},
            {"N1", "N1 (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n1"},
            {"N2", "N2 (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n2"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            sample_stats_pane(),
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
        const auto cfg = read_settings(req);
        if (!cfg) return cfg.error();
        const auto method_res = choice_option(req, "StandardError", req.option_bool("EqualVar", true) ? "pool-two" : "unequal",
                                              {"pool-two", "pool-all", "unequal", "z"});
        if (!method_res) return method_res.error();
        const std::string method = *method_res;
        const double lo = req.option_double("LowerLimit", -1.0);
        const double hi = req.option_double("UpperLimit", 1.0);
        if (lo >= hi) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "LowerLimit must be < UpperLimit");
        const auto samples = read_two_or_more(databook, req, true);
        if (!samples) return samples.error();
        const auto pairs = sample_pairs(samples->size());
        if (!pairs) return pairs.error();
        double ss_all = 0.0, df_all = 0.0;
        for (const auto& s : *samples) {
            ss_all += (s.n - 1.0) * s.sd * s.sd;
            df_all += s.n - 1.0;
        }

        std::vector<EquivResult> results;
        for (const auto& [i, j] : *pairs) {
            const auto& s1 = (*samples)[i];
            const auto& s2 = (*samples)[j];
            double se = 0.0, df = 0.0;
            std::string note;
            if (method == "pool-two" || method == "pool-all") {
                const bool all = method == "pool-all";
                df = all ? df_all : s1.n + s2.n - 2.0;
                const double ss = all ? ss_all : (s1.n - 1.0) * s1.sd * s1.sd + (s2.n - 1.0) * s2.sd * s2.sd;
                se = std::sqrt(ss / df * (1.0 / s1.n + 1.0 / s2.n));
                note = all ? "Method: variance pooled over all samples" : "Method: pooled variance";
            } else {
                const double a = s1.sd * s1.sd / s1.n, b = s2.sd * s2.sd / s2.n;
                se = std::sqrt(a + b);
                const double den = a * a / (s1.n - 1.0) + b * b / (s2.n - 1.0);
                df = (den > 0.0) ? (a + b) * (a + b) / den : s1.n + s2.n - 2.0;
                note = "Method: Welch unequal variance";
                if (method == "z") {
                    df = kInf;
                    note = "Method: normal distribution with separate variances";
                }
            }
            const std::string label = pairs->size() == 1 ? "mu1 - mu2" : s1.name + " v " + s2.name;
            results.push_back(location_test(*cfg, label, s1.mean - s2.mean, se, df, lo, hi, 0.0, note));
        }
        const EquivText text{"EQUIVTWO", "Equivalence Test (Two Means)", method == "z" ? "z-Statistic" : "t-Statistic",
                             "Difference between means"};
        auto out = render_equivalence(req, *cfg, text, std::move(results));
        add_sample_stats(out, req, *samples);
        return out;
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
            {"Sample1", "Sample 1", InputKind::NumericColumn, false, "First paired measurement column"},
            {"Sample2", "Sample 2", InputKind::NumericColumn, false, "Second paired measurement column"},
            {"Data", "Data Columns", InputKind::NumericColumnList, false,
             "Instead of Sample 1 and 2: two or more columns with one row per subject; every pair is compared"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LowerLimit", "Lower Equivalence Limit", OptionKind::Double, -1.0, 0.0, 0.0, false, {}, "Lower bound L"},
            {"UpperLimit", "Upper Equivalence Limit", OptionKind::Double, 1.0, 0.0, 0.0, false, {}, "Upper bound U"},
            hypothesis_option(),
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "One-sided TOST alpha"},
            {"UseZ", "Use z Instead of t", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Normal instead of Student's t distribution"},
            interval_option()
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            sample_stats_pane(),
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
        const auto cfg = read_settings(req);
        if (!cfg) return cfg.error();
        const std::string s1 = req.input_str("Sample1");
        const std::string s2 = req.input_str("Sample2");
        std::vector<std::string> names = req.input_list("Data");
        if (names.empty()) {
            if (s1.empty() || s2.empty()) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Need Sample1 and Sample2, or at least 2 data columns");
            }
            names = {s1, s2};
        } else if (!s1.empty() || !s2.empty()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Use either Sample1 with Sample2, or data columns, not both");
        }
        if (names.size() < 2) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "At least 2 data columns are needed");
        std::vector<const st::model::Column*> cols;
        std::vector<SampleSummary> samples;
        for (const auto& name : names) {
            const auto* col = databook.resolve_column(name);
            if (!col) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + name);
            cols.push_back(col);
            samples.push_back(summarize(col->name, extract_numeric(*col, req).values));
        }
        const double lo = req.option_double("LowerLimit", -1.0);
        const double hi = req.option_double("UpperLimit", 1.0);
        if (lo >= hi) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "LowerLimit must be < UpperLimit");
        const auto pairs = sample_pairs(cols.size());
        if (!pairs) return pairs.error();
        const bool use_z = req.option_bool("UseZ", false);
        std::vector<EquivResult> results;
        for (const auto& [i, j] : *pairs) {
            job.throw_if_cancelled();
            const auto pv = extract_paired(*cols[i], *cols[j], req);
            if (pv.diff.size() < 2) {
                return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                            "Need >= 2 pairs for " + cols[i]->name + " and " + cols[j]->name);
            }
            const auto sd = st::math::compute_summary_stats(pv.diff);
            const std::string label = pairs->size() == 1 ? "Mean Diff" : cols[i]->name + " v " + cols[j]->name;
            results.push_back(location_test(*cfg, label, sd.mean, sd.std_error, use_z ? kInf : static_cast<double>(sd.count - 1),
                                            lo, hi, 0.0, "Each comparison uses the rows that have both values."));
            results.back().extra["n_pairs"] = static_cast<double>(sd.count);
        }
        const EquivText text{"EQUIVPAIRED", "Equivalence Test (Paired Samples)", use_z ? "z-Statistic" : "t-Statistic", "Mean difference"};
        auto out = render_equivalence(req, *cfg, text, std::move(results));
        add_sample_stats(out, req, samples);
        return out;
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
            {"Sequence", "Sequence", InputKind::AnyColumn, true,
             "Sequence column (2 levels). Treatment 1 (the reference) is the one given first in the sequence that appears first."}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Comparison", "Comparison", OptionKind::Enum, "difference", 0.0, 0.0, false, {"difference", "ratio"},
             "difference: treatment 2 - treatment 1; ratio: treatment 2 / treatment 1 (Fieller's method)"},
            {"LowerLimit", "Lower Bioequivalence Limit", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Automatic: 0.9 for a ratio, otherwise ln(0.80)"},
            {"UpperLimit", "Upper Bioequivalence Limit", OptionKind::Double, nullptr, 0.0, 0.0, false, {},
             "Automatic: 1.1 for a ratio, otherwise ln(1.25)"},
            {"LogTransform", "Natural Log Transform", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Analyze ln(Y) and report the geometric mean ratio; limits are on the log scale"},
            hypothesis_option(),
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "Default 0.05 (90% CI)"},
            interval_option(true)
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
        const auto cfg = read_settings(req, true);
        if (!cfg) return cfg.error();
        const auto* ycol = databook.resolve_column(req.input_str("Y", req.input_str("Data")));
        const auto* scol = databook.resolve_column(req.input_str("Subject"));
        const auto* pcol = databook.resolve_column(req.input_str("Period"));
        const auto* qcol = databook.resolve_column(req.input_str("Sequence"));
        if (!ycol || !scol || !pcol || !qcol) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "EQUIVCROSSED requires Y, Subject, Period, and Sequence");
        }
        using st::core::ErrorCode;
        using st::core::make_error;
        const bool log_tf = req.option_bool("LogTransform", false);
        const auto comparison = choice_option(req, "Comparison", "difference", {"difference", "ratio"});
        if (!comparison) return comparison.error();
        const bool ratio = (*comparison == "ratio");
        if (ratio && log_tf) {
            return make_error(ErrorCode::InvalidArgument,
                              "Choose either Comparison = ratio or LogTransform; the log analysis already estimates a ratio");
        }
        const double lo = req.option_double("LowerLimit", ratio ? 0.9 : -0.22314355);
        const double hi = req.option_double("UpperLimit", ratio ? 1.1 : 0.22314355);
        if (lo >= hi) return make_error(ErrorCode::InvalidArgument, "LowerLimit must be < UpperLimit");

        const std::size_t n = std::min({ycol->size(), scol->size(), pcol->size(), qcol->size()});
        std::map<std::string, std::pair<std::string, std::map<std::string, double>>> data;
        std::vector<std::string> seq_levels, per_levels;
        auto add_unique = [](std::vector<std::string>& v, const std::string& s) {
            if (std::find(v.begin(), v.end(), s) == v.end()) v.push_back(s);
        };
        double y_max = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (req.is_row_excluded(i)) continue;
            double yv = ycol->as_double(i);
            if (!st::core::is_finite_data(yv) || scol->is_missing(i) || pcol->is_missing(i) || qcol->is_missing(i)) continue;
            if (log_tf) {
                if (yv <= 0.0) {
                    return make_error(ErrorCode::InvalidArgument,
                                      "The log transform needs positive responses; row " + std::to_string(i + 1) + " is " + fmt_num(yv));
                }
                yv = std::log(yv);
            }
            const std::string sub = format_factor_value(*scol, i);
            const std::string per = format_factor_value(*pcol, i);
            const std::string seq = format_factor_value(*qcol, i);
            add_unique(seq_levels, seq);
            add_unique(per_levels, per);
            auto& rec = data[sub];
            if (!rec.second.empty() && rec.first != seq) {
                return make_error(ErrorCode::InvalidArgument, "Subject '" + sub + "' appears in two sequences");
            }
            rec.first = seq;
            if (!rec.second.emplace(per, yv).second) {
                return make_error(ErrorCode::InvalidArgument,
                                  "Subject '" + sub + "' has more than one value in period '" + per + "'");
            }
            y_max = std::max(y_max, std::abs(yv));
        }
        if (seq_levels.size() != 2 || per_levels.size() != 2) {
            return make_error(ErrorCode::InvalidArgument, "EQUIVCROSSED requires exactly 2 sequences and 2 periods");
        }
        std::sort(per_levels.begin(), per_levels.end());
        per_levels = sorted_levels(per_levels);

        // Treatment 1 is given first in the first sequence found and second in the other one.
        // Labels such as RT / TR also tell us the treatment names.
        std::string name1 = "treatment 1", name2 = "treatment 2";
        if (seq_levels[0].size() == 2 && seq_levels[1].size() == 2 && seq_levels[0][0] != seq_levels[0][1] &&
            seq_levels[0][0] == seq_levels[1][1] && seq_levels[0][1] == seq_levels[1][0]) {
            name1 = seq_levels[0].substr(0, 1);
            name2 = seq_levels[0].substr(1, 1);
        }

        // Values by sequence: period 1, period 2, and the two treatments
        std::array<std::vector<double>, 2> diff, total;       // period 2 - period 1, and their sum
        std::array<std::vector<Eigen::Vector2d>, 2> treated;  // (treatment 1, treatment 2)
        std::size_t incomplete = 0;
        for (const auto& [sub, rec] : data) {
            (void)sub;
            if (rec.second.size() != 2) {
                ++incomplete;
                continue;
            }
            const double y1 = rec.second.at(per_levels[0]);
            const double y2 = rec.second.at(per_levels[1]);
            const std::size_t s = (rec.first == seq_levels[0]) ? 0 : 1;
            diff[s].push_back(y2 - y1);
            total[s].push_back(y1 + y2);
            treated[s].push_back(s == 0 ? Eigen::Vector2d(y1, y2) : Eigen::Vector2d(y2, y1));
        }
        if (diff[0].size() < 2 || diff[1].size() < 2) {
            return make_error(ErrorCode::InsufficientData, "Each sequence requires at least 2 complete subjects");
        }
        const double n1 = static_cast<double>(diff[0].size());
        const double n2 = static_cast<double>(diff[1].size());
        const double df = n1 + n2 - 2.0;
        const double size = 1.0 / n1 + 1.0 / n2;
        auto pooled = [&](const std::array<std::vector<double>, 2>& v, double& m0, double& m1) {
            const auto a = st::math::compute_summary_stats(v[0]);
            const auto b = st::math::compute_summary_stats(v[1]);
            m0 = a.mean;
            m1 = b.mean;
            return ((n1 - 1.0) * a.variance + (n2 - 1.0) * b.variance) / df;
        };
        double d0 = 0.0, d1 = 0.0, u0 = 0.0, u1 = 0.0;
        const double se_half = 0.5 * std::sqrt(pooled(diff, d0, d1) * size);
        const double se_seq = std::sqrt(pooled(total, u0, u1) * size);
        const double trt_eff = 0.5 * (d0 - d1);  // treatment 2 - treatment 1
        const double per_eff = 0.5 * (d0 + d1);  // period 2 - period 1
        const double seq_eff = u1 - u0;          // second sequence - first sequence
        const double t_trt = t_ratio(trt_eff, se_half, y_max);
        const double t_per = t_ratio(per_eff, se_half, y_max);
        const double t_seq = t_ratio(seq_eff, se_seq, y_max);
        const double p_trt = p_from_t(t_trt, df, Tail::TwoSided);
        const double p_per = p_from_t(t_per, df, Tail::TwoSided);
        const double p_seq = p_from_t(t_seq, df, Tail::TwoSided);

        std::string note = "Treatment 1 = " + name1 + ", treatment 2 = " + name2 + ": sequence '" + seq_levels[0] +
                           "' appears first in the data, so the treatment it gives first is treatment 1.";
        const EquivText text{"EQUIVCROSSED", "2x2 Crossover Equivalence Test", "t-Statistic", "Treatment effect"};
        ProcedureOutput out;
        if (ratio) {
            // Locke (1984) / Fieller: test treatment 2 - delta * treatment 1 = 0 within subjects
            Eigen::Vector2d mean = Eigen::Vector2d::Zero();
            Eigen::Matrix2d V = Eigen::Matrix2d::Zero();
            for (const auto& group : treated) {
                Eigen::Vector2d m = Eigen::Vector2d::Zero();
                for (const auto& v : group) m += v;
                m /= static_cast<double>(group.size());
                mean += 0.5 * m;
                for (const auto& v : group) V += (v - m) * (v - m).transpose();
            }
            V *= 0.25 * size / df;  // covariance matrix of the two treatment means
            if (!(mean(0) > 0.0)) {
                return make_error(ErrorCode::InvalidArgument, "A ratio needs a positive mean for " + name1);
            }
            auto t_at = [&](double delta) {
                const double var = V(1, 1) - 2.0 * delta * V(0, 1) + delta * delta * V(0, 0);
                return t_ratio(mean(1) - delta * mean(0), std::sqrt(std::max(var, 0.0)), y_max);
            };
            EquivResult r;
            r.label = name2 + " / " + name1;
            r.equality = 1.0;
            r.df_text = fmt_num(df);
            r.est = mean(1) / mean(0);
            r.lower_limit = lo;
            r.upper_limit = hi;
            r.stat_lower = t_at(lo);
            r.stat_upper = -t_at(hi);
            r.p_lower = t_upper(r.stat_lower, df);
            r.p_upper = t_upper(r.stat_upper, df);
            const double tc = st::math::t_quantile(1.0 - cfg->alpha, df);
            const double a = mean(0) * mean(0) - tc * tc * V(0, 0);
            const double b = mean(0) * mean(1) - tc * tc * V(0, 1);
            const double c = mean(1) * mean(1) - tc * tc * V(1, 1);
            if (a > 0.0) {
                const double root = std::sqrt(std::max(b * b - a * c, 0.0));
                r.ci_lower = (b - root) / a;
                r.ci_upper = (b + root) / a;
            } else {
                note += " The mean of " + name1 + " is too close to zero for a finite confidence interval.";
            }
            r.note = note;
            out = render_equivalence(req, *cfg, text, {r});
            out.scalars["ratio"] = r.est;
            out.scalars["t_lower"] = r.stat_lower;
            out.scalars["t_upper"] = r.stat_upper;
            out.scalars["df"] = df;
        } else {
            if (log_tf) note += " Geometric mean ratio = " + fmt_num(std::exp(trt_eff), 5) + ".";
            const std::string label = log_tf ? "ln(" + name2 + "/" + name1 + ")" : name2 + " - " + name1;
            out = render_equivalence(req, *cfg, text, {location_test(*cfg, label, trt_eff, se_half, df, lo, hi, 0.0, note)});
        }
        if (name1 == "T" && name2 == "R") {
            out.warnings.push_back("Sequence 'TR' appears first, so results are R relative to T. "
                                   "For the usual test-versus-reference comparison, list an RT subject first.");
        }
        if (incomplete > 0) {
            out.warnings.push_back(std::to_string(incomplete) + " subject(s) without a value in both periods were left out.");
        }

        if (req.output_enabled("effects")) {
            TableOutput eff;
            eff.key = "effects";
            eff.title = "Crossover Effects Analysis";
            eff.headers = {"Effect", "Estimate", "Std. Error", "t-Statistic", "DF", "P-Value"};
            eff.rows = {
                {cell_str("Carryover (" + seq_levels[1] + " - " + seq_levels[0] + ")"), cell_num(seq_eff), cell_num(se_seq),
                 cell_num(t_seq), cell_num(df), cell_num(p_seq)},
                {cell_str("Treatment (" + name2 + " - " + name1 + ")"), cell_num(trt_eff), cell_num(se_half),
                 cell_num(t_trt), cell_num(df), cell_num(p_trt)},
                {cell_str("Period (" + per_levels[1] + " - " + per_levels[0] + ")"), cell_num(per_eff), cell_num(se_half),
                 cell_num(t_per), cell_num(df), cell_num(p_per)}
            };
            out.tables.push_back(std::move(eff));
        }

        out.scalars["treatment_effect"] = trt_eff;
        out.scalars["period_effect"] = per_eff;
        out.scalars["sequence_effect"] = seq_eff;
        out.scalars["p_sequence"] = p_seq;
        out.scalars["p_period"] = p_per;
        out.scalars["p_treatment"] = p_trt;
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
            "Equivalence and noninferiority test comparing a standard deviation "
            "with a target: equivalent when sigma - target lies within [LowerLimit, UpperLimit] (chi-squared distribution).",
            "Equivalence & Noninferiority Tests (Comparing Variance to Target).md",
            {"equivalence", "variance", "chi-squared", "tost"},
            {"EQUIV_VAR1"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        std::vector<InputFieldSpec> in = {
            {"Data", "Data Column(s) (optional)", InputKind::NumericColumnList, false,
             "One column per sample, or one stacked column with a sample code (or use summary options)"}
        };
        const auto more = sample_statistics_inputs();
        in.insert(in.end(), more.begin(), more.end());
        return in;
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Target", "Target Standard Deviation", OptionKind::Double, 1.0, 1e-12, 1e12, true, {}, "Target value for sigma"},
            {"LowerLimit", "Lower Equivalence Differential", OptionKind::Double, -0.2, 0.0, 0.0, false, {},
             "Smallest acceptable sigma - target"},
            {"UpperLimit", "Upper Equivalence Differential", OptionKind::Double, 0.2, 0.0, 0.0, false, {},
             "Largest acceptable sigma - target"},
            hypothesis_option(),
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "One-sided alpha"},
            interval_option(),
            {"StdDev", "Sample Std. Dev. (summary)", OptionKind::Double, 1.0, 0.0, 1e12, true, {}, "Summary std dev"},
            {"N", "Sample Size (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            sample_stats_pane(),
            {"tost_results", "Variance Equivalence Results", OutputKind::Table, true, {}},
            {"confidence_interval", "Equivalence CI", OutputKind::Table, true, {}},
            {"equiv_plot", "Variance Equivalence Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto cfg = read_settings(req);
        if (!cfg) return cfg.error();
        auto samples = read_samples(databook, req, false);
        if (!samples) return samples.error();
        if (samples->empty()) {
            SampleSummary s;
            s.name = "Sample";
            s.n = req.option_double("N", 30.0);
            s.sd = req.option_double("StdDev", 1.0);
            s.mean = kNaN;
            const std::string msg = check_summary("N", s.n, "StdDev", s.sd);
            if (!msg.empty()) return st::core::make_error(st::core::ErrorCode::InvalidArgument, msg);
            samples->push_back(std::move(s));
        }
        const double target = req.option_double("Target", 1.0);
        const double lo = target + req.option_double("LowerLimit", -0.2);
        const double hi = target + req.option_double("UpperLimit", 0.2);
        if (!(lo > 0.0) || !(lo < hi)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "LowerLimit must be < UpperLimit, and Target + LowerLimit must be positive");
        }

        std::vector<EquivResult> results;
        for (const auto& s : *samples) {
            const double df = s.n - 1.0;
            const double s2 = s.sd * s.sd;
            EquivResult r;
            r.label = samples->size() == 1 ? "sigma" : s.name + " v target";
            r.df_text = fmt_num(df);
            r.note = "Limits are on the standard deviation: target " + fmt_num(target) + " plus the lower and upper differentials.";
            r.est = s.sd;
            r.equality = target;
            r.lower_limit = lo;
            r.upper_limit = hi;
            r.stat_lower = df * s2 / (lo * lo);
            r.stat_upper = df * s2 / (hi * hi);
            r.p_lower = chi2_upper(r.stat_lower, df);
            r.p_upper = st::math::chi2_cdf(r.stat_upper, df);
            r.ci_lower = std::sqrt(df * s2 / st::math::chi2_quantile(1.0 - cfg->alpha, df));
            r.ci_upper = std::sqrt(df * s2 / st::math::chi2_quantile(cfg->alpha, df));
            r.extra = {{"std_dev", s.sd}, {"variance", s2}, {"difference", s.sd - target}, {"df", df},
                       {"chi2_lower", r.stat_lower}, {"chi2_upper", r.stat_upper}};
            results.push_back(std::move(r));
        }
        const EquivText text{"EQUIVVAR1", "Equivalence Test (Variance to Target)", "Chi-Squared", "Standard deviation"};
        auto out = render_equivalence(req, *cfg, text, std::move(results));
        add_sample_stats(out, req, *samples);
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
            "Equivalence and noninferiority test comparing the ratio of two standard deviations "
            "(sigma1 / sigma2) with [LowerLimit, UpperLimit] via the F distribution.",
            "Equivalence & Noninferiority Tests (Comparing Two Variances).md",
            {"equivalence", "variance ratio", "f-test", "tost"},
            {"EQUIV_VAR2"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return two_or_more_inputs(); }

    std::vector<OptionSpec> options() const override {
        return {
            {"LowerLimit", "Lower Ratio Limit", OptionKind::Double, 0.8, 1e-12, 1e12, true, {}, "Smallest acceptable sigma1 / sigma2"},
            {"UpperLimit", "Upper Ratio Limit", OptionKind::Double, 1.2, 1e-12, 1e12, true, {}, "Largest acceptable sigma1 / sigma2"},
            hypothesis_option(),
            {"Alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, "One-sided alpha"},
            interval_option(),
            {"StdDev1", "Std. Dev. 1 (summary)", OptionKind::Double, 1.0, 0.0, 1e12, true, {}, "Summary SD 1"},
            {"StdDev2", "Std. Dev. 2 (summary)", OptionKind::Double, 1.0, 0.0, 1e12, true, {}, "Summary SD 2"},
            {"N1", "N1 (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n1"},
            {"N2", "N2 (summary)", OptionKind::Double, 30.0, 2.0, 1e9, true, {}, "Summary n2"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            sample_stats_pane(),
            {"tost_results", "Variance Ratio Equivalence Results", OutputKind::Table, true, {}},
            {"confidence_interval", "Equivalence CI", OutputKind::Table, true, {}},
            {"equiv_plot", "Variance Ratio Equivalence Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        const auto cfg = read_settings(req);
        if (!cfg) return cfg.error();
        const double lo = req.option_double("LowerLimit", 0.8);
        const double hi = req.option_double("UpperLimit", 1.2);
        if (!(lo > 0.0) || !(lo < hi)) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Require 0 < LowerLimit < UpperLimit");
        }
        const auto samples = read_two_or_more(databook, req, false);
        if (!samples) return samples.error();
        const auto pairs = sample_pairs(samples->size());
        if (!pairs) return pairs.error();

        std::vector<EquivResult> results;
        for (const auto& [i, j] : *pairs) {
            const auto& s1 = (*samples)[i];
            const auto& s2 = (*samples)[j];
            if (!(s2.sd > 0.0)) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            pairs->size() == 1 ? "The second sample has no variation, so the ratio of standard deviations is undefined"
                                                               : "Sample " + s2.name + " has no variation, so its ratios of standard deviations are undefined");
            }
            const double df1 = s1.n - 1.0, df2 = s2.n - 1.0;
            EquivResult r;
            r.label = pairs->size() == 1 ? "sigma1 / sigma2" : s1.name + " v " + s2.name;
            r.df_text = fmt_num(df1) + ", " + fmt_num(df2);
            r.note = "Limits are on the ratio of standard deviations.";
            r.est = s1.sd / s2.sd;
            const double vr = r.est * r.est;
            r.equality = 1.0;
            r.lower_limit = lo;
            r.upper_limit = hi;
            r.stat_lower = vr / (lo * lo);
            r.stat_upper = vr / (hi * hi);
            r.p_lower = f_upper(r.stat_lower, df1, df2);
            r.p_upper = st::math::f_cdf(r.stat_upper, df1, df2);
            r.ci_lower = std::sqrt(vr / st::math::f_quantile(1.0 - cfg->alpha, df1, df2));
            r.ci_upper = std::sqrt(vr / st::math::f_quantile(cfg->alpha, df1, df2));
            r.extra = {{"ratio", r.est}, {"variance_ratio", vr}, {"df1", df1}, {"df2", df2},
                       {"f_lower", r.stat_lower}, {"f_upper", r.stat_upper}};
            results.push_back(std::move(r));
        }
        const EquivText text{"EQUIVVAR2", "Equivalence Test (Two Variances)", "F-Statistic", "Ratio of standard deviations"};
        auto out = render_equivalence(req, *cfg, text, std::move(results));
        add_sample_stats(out, req, *samples);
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
