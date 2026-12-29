#include "spc_common.hpp"

#include "st/math/goodness_of_fit.hpp"
#include "st/math/linalg.hpp"

#include <cmath>
#include <numeric>
#include <random>

namespace st::proc::spc {

namespace {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::JobContext;
using st::core::Result;
using st::model::DataBook;

Result<ProcedureOutput> build_capability_output(
    const std::string& proc_id,
    const std::string& title,
    const std::vector<double>& all_x,
    double sigma_within,
    double sigma_overall,
    std::optional<double> lsl,
    std::optional<double> usl,
    std::optional<double> target,
    int n_subgroups,
    bool check_normality) {
    const auto ss = st::math::compute_summary_stats(all_x);
    const double mu = ss.mean;
    const double sw = sigma_within;
    const double so = sigma_overall;
    if (!std::isfinite(mu) || !std::isfinite(sw) || !std::isfinite(so)) {
        return st::core::make_error(ErrorCode::InvalidArgument, "The data values are too large to compute a standard deviation.");
    }
    if (!(so > 0.0)) {
        return st::core::make_error(ErrorCode::InsufficientData,
            "All values are equal, so capability indices cannot be computed.");
    }
    const bool has_within = sw > 0.0;

    const bool has_lsl = lsl.has_value();
    const bool has_usl = usl.has_value();
    const double nom = target.value_or(
        (has_lsl && has_usl) ? 0.5 * (*lsl + *usl) : mu);

    double cp = std::numeric_limits<double>::quiet_NaN();
    double cpk = std::numeric_limits<double>::quiet_NaN();
    double cpu = std::numeric_limits<double>::quiet_NaN();
    double cpl = std::numeric_limits<double>::quiet_NaN();
    double pp = std::numeric_limits<double>::quiet_NaN();
    double ppk = std::numeric_limits<double>::quiet_NaN();
    double ppu = std::numeric_limits<double>::quiet_NaN();
    double ppl = std::numeric_limits<double>::quiet_NaN();
    double cpm = std::numeric_limits<double>::quiet_NaN();

    if (has_usl) {
        if (has_within) cpu = (*usl - mu) / (3.0 * sw);
        ppu = (*usl - mu) / (3.0 * so);
    }
    if (has_lsl) {
        if (has_within) cpl = (mu - *lsl) / (3.0 * sw);
        ppl = (mu - *lsl) / (3.0 * so);
    }
    if (has_lsl && has_usl) {
        if (has_within) cp = (*usl - *lsl) / (6.0 * sw);
        cpk = std::min(cpu, cpl);
        pp = (*usl - *lsl) / (6.0 * so);
        ppk = std::min(ppu, ppl);
        const double denom = 6.0 * std::sqrt(so * so + (mu - nom) * (mu - nom));
        cpm = (*usl - *lsl) / denom;
    } else if (has_usl) {
        cpk = cpu;
        ppk = ppu;
    } else if (has_lsl) {
        cpk = cpl;
        ppk = ppl;
    }

    // Observed & expected out-of-spec
    size_t obs_below = 0, obs_above = 0;
    for (double v : all_x) {
        if (has_lsl && v < *lsl) ++obs_below;
        if (has_usl && v > *usl) ++obs_above;
    }
    const double obs_pct = 100.0 * static_cast<double>(obs_below + obs_above) / static_cast<double>(all_x.size());

    // Upper tails are computed directly: 1 - cdf loses every digit for a capable process.
    const double exp_p_below = has_lsl ? st::math::normal_cdf((*lsl - mu) / so) : 0.0;
    const double exp_p_above = has_usl ? st::math::normal_cdf((mu - *usl) / so) : 0.0;
    const double exp_p_total = std::min(1.0, exp_p_below + exp_p_above);
    const double dpmo = exp_p_total * 1e6;
    const auto z_bench = z_from_tail(exp_p_total);

    std::vector<std::pair<std::string, CellValue>> kv = {
        {"Sample Size (n)", static_cast<int64_t>(all_x.size())},
        {"Subgroups", static_cast<int64_t>(n_subgroups)},
        {"Mean", mu},
        {"Sigma (Within)", sw},
        {"Sigma (Overall)", so}
    };
    if (has_lsl) kv.push_back({"LSL", *lsl});
    if (has_usl) kv.push_back({"USL", *usl});
    if (target) kv.push_back({"Target", *target});
    if (std::isfinite(cp)) kv.push_back({"Cp", cp});
    if (std::isfinite(cpk)) kv.push_back({"Cpk", cpk});
    if (std::isfinite(cpu)) kv.push_back({"CPU", cpu});
    if (std::isfinite(cpl)) kv.push_back({"CPL", cpl});
    if (std::isfinite(pp)) kv.push_back({"Pp", pp});
    if (std::isfinite(ppk)) kv.push_back({"Ppk", ppk});
    if (std::isfinite(cpm)) kv.push_back({"Cpm (Taguchi)", cpm});
    if (z_bench) {
        kv.push_back({"Z-Bench (overall)", *z_bench});
        kv.push_back({"Sigma Level (Z + 1.5)", *z_bench + 1.5});
    }
    kv.push_back({"Expected % Out of Spec", exp_p_total * 100.0});
    kv.push_back({"Expected DPMO / PPM", dpmo});
    kv.push_back({"Observed % Out of Spec", obs_pct});

    if (check_normality && all_x.size() >= 8) {
        const auto ad = st::math::anderson_darling_normal(all_x);
        kv.push_back({"Anderson-Darling A^2*", ad.a2_star});
        kv.push_back({"AD Normality p-value", ad.p_value});
    }

    // Build histogram + normal curve + spec limits plot
    const auto hist = st::math::compute_histogram(all_x, 0);
    PlotSpec plot;
    plot.key = "plot";
    plot.title = title;
    plot.kind = PlotKind::Histogram;
    plot.x_label = "Value";
    plot.y_label = "Density";

    PlotSeries bars;
    bars.name = "Histogram";
    bars.kind = PlotKind::Bar;
    bars.color = "#93C5FD";
    for (size_t i = 0; i < hist.midpoints.size(); ++i) {
        bars.x.push_back(hist.midpoints[i]);
        bars.y.push_back(hist.bin_width > 0.0 ? hist.rel_freq[i] / hist.bin_width : 0.0);
    }
    plot.series.push_back(std::move(bars));

    // Normal PDF curves (overall & within)
    const double lo_x = std::min(ss.minimum, has_lsl ? *lsl : ss.minimum) - 0.5 * so;
    const double hi_x = std::max(ss.maximum, has_usl ? *usl : ss.maximum) + 0.5 * so;
    constexpr int kGrid = 80;
    PlotSeries norm_overall, norm_within;
    norm_overall.name = "Overall Normal";
    norm_overall.kind = PlotKind::Line;
    norm_overall.color = "#1D4ED8";
    norm_overall.show_line = true;
    norm_overall.show_markers = false;
    norm_within.name = "Within Normal";
    norm_within.kind = PlotKind::Line;
    norm_within.color = "#DC2626";
    norm_within.line_style = "dash";
    norm_within.show_line = true;
    norm_within.show_markers = false;
    for (int i = 0; i < kGrid; ++i) {
        const double xv = lo_x + (hi_x - lo_x) * static_cast<double>(i) / static_cast<double>(kGrid - 1);
        norm_overall.x.push_back(xv);
        norm_overall.y.push_back(st::math::normal_pdf(xv, mu, so));
        if (has_within) {
            norm_within.x.push_back(xv);
            norm_within.y.push_back(st::math::normal_pdf(xv, mu, sw));
        }
    }
    plot.series.push_back(std::move(norm_overall));
    if (has_within) plot.series.push_back(std::move(norm_within));

    if (has_lsl) plot.ref_lines.push_back({false, *lsl, "LSL = " + fmt_num(*lsl), "#DC2626", "dash"});
    if (has_usl) plot.ref_lines.push_back({false, *usl, "USL = " + fmt_num(*usl), "#DC2626", "dash"});
    if (target) plot.ref_lines.push_back({false, *target, "Target = " + fmt_num(*target), "#16A34A", "dot"});

    ProcedureOutput out;
    out.procedure_id = proc_id;
    out.title = title;
    if (std::isfinite(cp)) out.scalars["cp"] = cp;
    if (std::isfinite(cpk)) out.scalars["cpk"] = cpk;
    if (std::isfinite(pp)) out.scalars["pp"] = pp;
    if (std::isfinite(ppk)) out.scalars["ppk"] = ppk;
    if (std::isfinite(cpm)) out.scalars["cpm"] = cpm;
    if (z_bench) out.scalars["z_bench"] = *z_bench;
    out.scalars["dpmo"] = dpmo;
    out.scalars["pct_oos_obs"] = obs_pct;
    out.scalars["sigma_within"] = sw;
    out.scalars["sigma_overall"] = so;
    const double judged = has_within ? cpk : ppk;
    out.alert_status = (judged < 1.0) ? "alert" : (judged < 1.33 ? "warning" : "ok");
    if (!has_within) {
        out.warnings.push_back("There is no short-term variation, so Cp and Cpk cannot be computed.");
    }

    out.analysis_summary = title + ": mean=" + fmt_num(mu) + ", sigma_within=" + fmt_num(sw) +
                           ", sigma_overall=" + fmt_num(so) +
                           (std::isfinite(cp) ? (", Cp=" + fmt_num(cp)) : "") +
                           (std::isfinite(cpk) ? (", Cpk=" + fmt_num(cpk)) : "") +
                           (std::isfinite(ppk) ? (", Ppk=" + fmt_num(ppk)) : "") +
                           ", DPMO=" + fmt_num(dpmo, 6) + ".";
    out.tables.push_back(make_kv_table("summary", "Capability Indices", kv, out.analysis_summary));
    out.plots.push_back(std::move(plot));
    return out;
}

// =============================================================================
// 1. CAPABILITY1 — Process Capability Analysis (Individuals)
// =============================================================================
class Capability1Proc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CAPABILITY1", "Capability Analysis (Individuals)",
            "SPC/Capability Analysis/Variables (Individuals)", "SPC",
            "Process capability analysis (Cp, Cpk, Pp, Ppk, Cpm, Z-bench, DPMO) for individual measurements.",
            "Capability Analysis (Variable Data).md",
            {"spc", "capability", "cp", "cpk", "ppk", "cpm", "dpmo"},
            {"CAPABILITY"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Measurements", InputKind::NumericColumn, true, "Column of process measurements.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LSL", "Lower Spec Limit (LSL)", OptionKind::String, "", 0.0, 0.0, false, {}, "Lower specification limit (leave blank if one-sided)."},
            {"USL", "Upper Spec Limit (USL)", OptionKind::String, "", 0.0, 0.0, false, {}, "Upper specification limit (leave blank if one-sided)."},
            {"Target", "Target / Nominal (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Nominal value for Cpm."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Capability Indices", OutputKind::Table, true, {}},
            {"plot", "Capability Histogram", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto col_res = require_column(db, req, "Data");
        if (!col_res) return col_res.error();
        const auto series = extract_series(**col_res, req);
        const auto& x = series.values;
        if (x.size() < 3) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 3 observations.");
        OptionReader opt(req);
        const auto lsl = opt.optional("LSL");
        const auto usl = opt.optional("USL");
        const auto tgt = opt.optional("Target");
        if (opt.failed()) return opt.error();
        if (!lsl && !usl) {
            return st::core::make_error(ErrorCode::InvalidArgument, "Specify at least one of LSL or USL.");
        }
        if (lsl && usl && *usl <= *lsl) {
            return st::core::make_error(ErrorCode::InvalidArgument, "USL must be greater than LSL.");
        }

        const auto ss = st::math::compute_summary_stats(x);
        const double sigma_w = series.moving_ranges().mean() / const_d2(2);
        return build_capability_output("CAPABILITY1", "Capability Analysis (Individuals)",
                                       x, sigma_w, ss.stddev,
                                       lsl, usl, tgt, static_cast<int>(x.size()), true);
    }
};

// =============================================================================
// 2. CAPABILITY2 — Process Capability Analysis (Subgrouped / Multiple Data)
// =============================================================================
class Capability2Proc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CAPABILITY2", "Capability Analysis (Subgrouped)",
            "SPC/Capability Analysis/Variables (Subgrouped)", "SPC",
            "Within-subgroup and overall process capability analysis (Cp, Cpk, Pp, Ppk, Cpm, DPMO).",
            "Capability Analysis (Variable Data).md",
            {"spc", "capability", "subgrouped", "cp", "cpk", "ppk"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Data Column(s)", InputKind::NumericColumnList, true, "Single column or wide subgroup columns.", ""},
            {"Subgroup", "Subgroup ID Column", InputKind::AnyColumn, false, "Optional subgroup ID column.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SubgroupSize", "Subgroup Size", OptionKind::Int, 5, 2.0, 200.0, true, {}, "Fixed subgroup size."},
            {"LSL", "Lower Spec Limit (LSL)", OptionKind::String, "", 0.0, 0.0, false, {}, "Lower spec limit."},
            {"USL", "Upper Spec Limit (USL)", OptionKind::String, "", 0.0, 0.0, false, {}, "Upper spec limit."},
            {"Target", "Target / Nominal", OptionKind::String, "", 0.0, 0.0, false, {}, "Nominal value."},
            {"WithinMethod", "Within-Sigma Method", OptionKind::Enum, "Rbar", 0.0, 0.0, false, {"Rbar", "Sbar", "PooledSD"}, "Method for within-subgroup sigma."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Capability Indices", OutputKind::Table, true, {}},
            {"plot", "Capability Histogram", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5);
        if (!sg_res) return sg_res.error();
        const auto& sgs = sg_res->groups;
        OptionReader opt(req);
        const auto lsl = opt.optional("LSL");
        const auto usl = opt.optional("USL");
        const auto tgt = opt.optional("Target");
        const std::string meth = opt.choice("WithinMethod", "Rbar", {"Rbar", "Sbar", "PooledSD"});
        if (opt.failed()) return opt.error();
        if (!lsl && !usl) return st::core::make_error(ErrorCode::InvalidArgument, "Specify at least one of LSL or USL.");
        if (lsl && usl && *usl <= *lsl) return st::core::make_error(ErrorCode::InvalidArgument, "USL must exceed LSL.");

        std::vector<double> all_x;
        double sum_sig_r = 0.0, sum_sig_s = 0.0, num_p = 0.0, den_p = 0.0;
        for (const auto& sg : sgs) {
            for (double v : sg.values) all_x.push_back(v);
            const auto ss = st::math::compute_summary_stats(sg.values);
            const int ni = static_cast<int>(ss.count);
            sum_sig_r += ss.range / const_d2(ni);
            sum_sig_s += ss.stddev / const_c4(ni);
            num_p += static_cast<double>(ni - 1) * ss.variance;
            den_p += static_cast<double>(ni - 1);
        }
        const double k = static_cast<double>(sgs.size());
        double sigma_w = sum_sig_r / k;
        if (meth == "Sbar") sigma_w = sum_sig_s / k;
        else if (meth == "PooledSD" && den_p > 0.0) sigma_w = std::sqrt(num_p / den_p) / const_c4(static_cast<int>(den_p + 1.0));

        const double sigma_o = st::math::compute_summary_stats(all_x).stddev;
        auto out = build_capability_output("CAPABILITY2", "Capability Analysis (Subgrouped)",
                                       all_x, sigma_w, sigma_o,
                                       lsl, usl, tgt, static_cast<int>(sgs.size()), true);
        if (out) out->warnings.insert(out->warnings.end(), sg_res->notes.begin(), sg_res->notes.end());
        return out;
    }
};

// =============================================================================
// 3. CAPABILITYMVNEW — Multivariate Capability Analysis (MCpk from the joint yield)
// =============================================================================
struct BoxProbability {
    double outside{0.0};         // probability of falling outside the box
    double standard_error{0.0};  // of `outside`
};

// Probability that a multivariate normal vector with this correlation matrix falls outside
// the box [lo, hi] (standardized limits, infinite where there is none). Genz's sequential
// conditioning on a randomly shifted Richtmyer lattice; the seed is fixed, so a given
// analysis always reports the same number.
Result<BoxProbability> mvn_outside_box(const Eigen::MatrixXd& corr, const std::vector<double>& lo,
                                       const std::vector<double>& hi, const JobContext& job) {
    const Eigen::Index p = corr.rows();
    const Eigen::LLT<Eigen::MatrixXd> llt(corr);
    if (llt.info() != Eigen::Success) {
        return st::core::make_error(ErrorCode::SingularMatrix, "Correlation matrix is singular.");
    }
    const Eigen::MatrixXd L = llt.matrixL();
    std::vector<double> generator;
    for (int candidate = 2; static_cast<Eigen::Index>(generator.size()) < p; ++candidate) {
        bool prime = true;
        for (int q = 2; q * q <= candidate; ++q) prime = prime && candidate % q != 0;
        if (prime) generator.push_back(std::sqrt(static_cast<double>(candidate)));
    }
    constexpr int kShifts = 12;
    constexpr int kPoints = 8192;
    std::mt19937_64 rng(20240601);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<double> y(static_cast<size_t>(p)), shift(static_cast<size_t>(p));
    double sum = 0.0, sum_sq = 0.0;
    for (int s = 0; s < kShifts; ++s) {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        for (double& v : shift) v = unit(rng);
        double total = 0.0;
        for (int i = 1; i <= kPoints; ++i) {
            double inside = 1.0, outside = 0.0;
            for (Eigen::Index j = 0; j < p; ++j) {
                const size_t sj = static_cast<size_t>(j);
                double center = 0.0;
                for (Eigen::Index l = 0; l < j; ++l) center += L(j, l) * y[static_cast<size_t>(l)];
                const double below = st::math::normal_cdf((lo[sj] - center) / L(j, j));
                const double above = st::math::normal_cdf((center - hi[sj]) / L(j, j));
                // Accumulate the outside probability itself, so that a tiny one keeps its digits.
                outside += inside * std::min(1.0, below + above);
                const double width = std::max(0.0, 1.0 - below - above);
                inside *= width;
                double u = i * generator[sj] + shift[sj];
                u = std::abs(2.0 * (u - std::floor(u)) - 1.0);  // tent transform
                y[sj] = st::math::normal_quantile(std::clamp(below + u * width, 1e-300, 1.0 - 1e-16));
            }
            total += outside;
        }
        const double mean = total / kPoints;
        sum += mean;
        sum_sq += mean * mean;
    }
    BoxProbability r;
    r.outside = sum / kShifts;
    r.standard_error = std::sqrt(std::max(0.0, sum_sq / kShifts - r.outside * r.outside) / (kShifts - 1));
    return r;
}

// "3, , 7.5" -> {3, none, 7.5}. A wholly blank text means no limits at all.
std::vector<std::optional<double>> parse_limit_list(const std::string& key, const std::string& text, size_t p,
                                                    OptionReader& opt) {
    std::vector<std::optional<double>> out;
    if (text.find_first_not_of(" \t,;") == std::string::npos) return std::vector<std::optional<double>>(p);
    size_t pos = 0;
    while (true) {
        const size_t end = std::min(text.find_first_of(",;", pos), text.size());
        const std::string item = text.substr(pos, end - pos);
        if (item.find_first_not_of(" \t") == std::string::npos) {
            out.push_back(std::nullopt);
        } else {
            out.push_back(parse_finite_number(item));
            if (!out.back()) opt.fail(key + ": '" + item + "' is not a number.");
        }
        if (end == text.size()) break;
        pos = end + 1;
    }
    if (out.size() != p) {
        opt.fail(key + " has " + std::to_string(out.size()) + " entries for " + std::to_string(p) +
                 " variables; leave an entry blank when a variable has no such limit.");
        out.resize(p);
    }
    return out;
}

class CapabilityMvProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CAPABILITYMVNEW", "Multivariate Capability Analysis",
            "SPC/Capability Analysis/Multivariate Capability", "SPC",
            "Joint probability of meeting all specification limits under a multivariate normal distribution, with DPM, Z, MCpk and MCr.",
            "Multivariate Capability Analysis.md",
            {"spc", "capability", "multivariate", "mcr", "mcpk"},
            {"CAPABILITYMV"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Quality Variables", InputKind::NumericColumnList, true, "Two or more numeric columns.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LSLList", "LSL List (comma-separated)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Lower spec limit of each variable in order; leave an entry blank for none, for example: 3,,7.5"},
            {"USLList", "USL List (comma-separated)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Upper spec limit of each variable in order; leave an entry blank for none."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Multivariate Capability", OutputKind::Table, true, {}},
            {"var_table", "Fraction Beyond Specifications", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto mat_res = extract_numeric_matrix(db, req, "Variables", 2, 5);
        if (!mat_res) return mat_res.error();
        const auto& M = mat_res->matrix;
        const auto& names = mat_res->col_names;
        const Eigen::Index m = M.rows();
        const size_t p = names.size();

        OptionReader opt(req);
        const auto lsl = parse_limit_list("LSLList", option_text(req, "LSLList"), p, opt);
        const auto usl = parse_limit_list("USLList", option_text(req, "USLList"), p, opt);
        bool any = false;
        for (size_t j = 0; j < p; ++j) {
            any = any || lsl[j] || usl[j];
            if (lsl[j] && usl[j] && *usl[j] <= *lsl[j]) opt.fail("USL must be greater than LSL for variable " + names[j] + ".");
        }
        if (!any) opt.fail("Enter specification limits (LSLList and/or USLList).");
        if (opt.failed()) return opt.error();

        const Eigen::RowVectorXd mean = M.colwise().mean();
        const Eigen::MatrixXd S = st::math::covariance_matrix(M);
        if (const auto inv = invert_covariance(S, names); !inv) return inv.error();
        const Eigen::VectorXd scale = S.diagonal().cwiseSqrt().cwiseInverse();
        const Eigen::MatrixXd corr = scale.asDiagonal() * S * scale.asDiagonal();

        constexpr double kInf = std::numeric_limits<double>::infinity();
        std::vector<double> lo(p, -kInf), hi(p, kInf);
        TableOutput vt;
        vt.key = "var_table";
        vt.title = "Fraction Beyond Specifications";
        vt.headers = {"Variable", "Mean", "Std Dev", "LSL", "USL", "Observed Beyond (%)", "Estimated Beyond (%)", "Estimated DPM"};
        const auto cell = [](const std::optional<double>& v) { return v ? CellValue{*v} : CellValue{std::monostate{}}; };
        std::vector<bool> beyond(static_cast<size_t>(m), false);
        for (size_t j = 0; j < p; ++j) {
            const auto ej = static_cast<Eigen::Index>(j);
            if (lsl[j]) lo[j] = (*lsl[j] - mean(ej)) * scale(ej);
            if (usl[j]) hi[j] = (*usl[j] - mean(ej)) * scale(ej);
            int count = 0;
            for (Eigen::Index i = 0; i < m; ++i) {
                if ((lsl[j] && M(i, ej) < *lsl[j]) || (usl[j] && M(i, ej) > *usl[j])) {
                    ++count;
                    beyond[static_cast<size_t>(i)] = true;
                }
            }
            const double q = st::math::normal_cdf(lo[j]) + st::math::normal_cdf(-hi[j]);
            vt.rows.push_back({names[j], mean(ej), 1.0 / scale(ej), cell(lsl[j]), cell(usl[j]),
                               100.0 * count / static_cast<double>(m), 100.0 * q, 1e6 * q});
        }
        auto joint = mvn_outside_box(corr, lo, hi, job);
        if (!joint) return joint.error();
        const double q = joint->outside;
        const double pct_out = 100.0 * static_cast<double>(std::count(beyond.begin(), beyond.end(), true)) /
                               static_cast<double>(m);
        vt.rows.push_back({std::string("Joint"), std::monostate{}, std::monostate{}, std::monostate{}, std::monostate{},
                           pct_out, 100.0 * q, 1e6 * q});

        ProcedureOutput out;
        out.procedure_id = "CAPABILITYMVNEW";
        out.title = "Multivariate Capability Analysis";
        out.scalars["dpm"] = 1e6 * q;
        out.scalars["pct_in_spec"] = 100.0 - pct_out;
        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Variables (p)", static_cast<int64_t>(p)},
            {"Observations (m)", static_cast<int64_t>(m)},
            {"Observed Beyond Spec (%)", pct_out},
            {"Estimated Beyond Spec (%)", 100.0 * q},
            {"Estimated DPM", 1e6 * q},
            {"Standard Error of DPM (integration)", 1e6 * joint->standard_error}
        };
        out.alert_status = "ok";
        std::string indices = "Z not computable";
        if (const auto z = z_from_tail(q)) {
            // Indices based on 6-sigma limits: MCpk = Z / (k/2), MCr = 100 (k/2) / Z with k = 6.
            const double mcpk = *z / 3.0;
            out.scalars["z"] = *z;
            out.scalars["sql"] = *z + 1.5;
            out.scalars["mcpk"] = mcpk;
            kv.push_back({"Z", *z});
            kv.push_back({"Sigma Quality Level (Z + 1.5)", *z + 1.5});
            kv.push_back({"MCpk", mcpk});
            if (*z > 0.0) {
                out.scalars["mcr"] = 100.0 / mcpk;
                kv.push_back({"MCr", 100.0 / mcpk});
            }
            out.alert_status = (mcpk < 1.0) ? "alert" : (mcpk < 1.33 ? "warning" : "ok");
            indices = "Z=" + fmt_num(*z) + ", MCpk=" + fmt_num(mcpk);
        } else if (q >= 1.0) {
            out.alert_status = "alert";
        }
        out.analysis_summary = "Multivariate capability (" + std::to_string(p) + " variables): estimated DPM=" +
                               fmt_num(1e6 * q, 6) + ", " + indices + ".";
        out.tables.push_back(make_kv_table("summary", "Multivariate Capability Summary", kv, out.analysis_summary));
        out.tables.push_back(std::move(vt));
        return out;
    }
};

// =============================================================================
// 4. ATTCAPABILITY1 — Attribute Capability (Percent Defective)
// =============================================================================
class AttCapability1Proc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ATTCAPABILITY1", "Capability Analysis (% Defective)",
            "SPC/Capability Analysis/Attributes (Percent Defective)", "SPC",
            "Binomial attribute capability: % defective, yield, DPMO, and sigma level with exact confidence limits.",
            "Capability Analysis (Percent Defective).md",
            {"spc", "capability", "attribute", "dpmo", "yield", "binomial"},
            {"ATTCAP1"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Defective Count", InputKind::NumericColumn, true, "Number of defective units per sample.", ""},
            {"SampleSize", "Sample Size Column", InputKind::NumericColumn, false, "Optional sample size column.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SampleSize", "Fixed Sample Size", OptionKind::Double, 100.0, 1.0, 1e9, true, {}, "Fixed sample size."},
            {"Confidence", "Confidence Level", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Confidence level for CI."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "Attribute Capability", OutputKind::Table, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const double conf = opt.number("Confidence", 0.95, 0.5, 0.9999);
        if (opt.failed()) return opt.error();
        auto d = extract_count_and_size(db, req, CountKind::Defectives, 100.0);
        if (!d) return d.error();
        const double total_x = std::accumulate(d->count.begin(), d->count.end(), 0.0);
        const double total_n = std::accumulate(d->size.begin(), d->size.end(), 0.0);
        const double alpha = 1.0 - conf;

        const double p = total_x / total_n;
        const double dpmo = p * 1e6;
        const auto z_bench = z_from_tail(p);  // undefined when none or all items are defective
        // Clopper-Pearson exact binomial CI via Beta quantiles
        const double ci_lo = (total_x > 0.0) ? st::math::beta_quantile(alpha * 0.5, total_x, total_n - total_x + 1.0) : 0.0;
        const double ci_hi = (total_x < total_n) ? st::math::beta_quantile(1.0 - alpha * 0.5, total_x + 1.0, total_n - total_x) : 1.0;

        ProcedureOutput out;
        out.procedure_id = "ATTCAPABILITY1";
        out.title = "Capability Analysis (% Defective)";
        out.scalars["p_defective"] = p;
        out.scalars["pct_defective"] = p * 100.0;
        out.scalars["yield"] = (1.0 - p) * 100.0;
        out.scalars["dpmo"] = dpmo;
        out.scalars["ci_lower_pct"] = ci_lo * 100.0;
        out.scalars["ci_upper_pct"] = ci_hi * 100.0;
        if (z_bench) {
            out.scalars["z_bench"] = *z_bench;
            out.scalars["sigma_level"] = *z_bench + 1.5;
            out.alert_status = (*z_bench < 1.5) ? "alert" : (*z_bench < 3.0 ? "warning" : "ok");
        } else {
            out.alert_status = (p > 0.0) ? "alert" : "ok";
        }
        out.analysis_summary = "Percent defective = " + fmt_num(p * 100.0) + "%, DPMO = " +
                               fmt_num(dpmo, 6) + ", Z-bench " +
                               (z_bench ? "= " + fmt_num(*z_bench) : std::string("not computable")) + ".";

        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Total Defectives", total_x},
            {"Total Inspected", total_n},
            {"% Defective", p * 100.0},
            {"% Defective CI Lower", ci_lo * 100.0},
            {"% Defective CI Upper", ci_hi * 100.0},
            {"First-Pass Yield (%)", (1.0 - p) * 100.0},
            {"DPMO (PPM)", dpmo}
        };
        if (z_bench) {
            kv.push_back({"Z-Bench", *z_bench});
            kv.push_back({"Sigma Level (Z + 1.5)", *z_bench + 1.5});
        }
        out.tables.push_back(make_kv_table("summary", "Percent Defective Capability", kv, out.analysis_summary));
        return out;
    }
};

// =============================================================================
// 5. ATTCAPABILITY2 — Attribute Capability (Defects Per Unit)
// =============================================================================
class AttCapability2Proc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "ATTCAPABILITY2", "Capability Analysis (Defects Per Unit)",
            "SPC/Capability Analysis/Attributes (Defects Per Unit)", "SPC",
            "Poisson defect-rate capability: DPU, DPO, DPMO, rolled throughput yield, and sigma level.",
            "Capability Analysis (Defects Per Unit).md",
            {"spc", "capability", "attribute", "dpu", "dpmo", "poisson"},
            {"ATTCAP2"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Data", "Defect Counts", InputKind::NumericColumn, true, "Number of defects per sample.", ""},
            {"SampleSize", "Units Column", InputKind::NumericColumn, false, "Optional units per sample.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"SampleSize", "Fixed Units per Sample", OptionKind::Double, 1.0, 0.001, 1e9, true, {}, "Fixed units."},
            {"OpportunitiesPerUnit", "Opportunities per Unit", OptionKind::Double, 1.0, 1e-6, 1e12, true, {}, "Defect opportunities per unit."},
            {"Confidence", "Confidence Level", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Confidence level for the interval of the defect rate."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "DPU Capability", OutputKind::Table, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const double conf = opt.number("Confidence", 0.95, 0.5, 0.9999);
        const double opp = opt.number("OpportunitiesPerUnit", 1.0, 1e-6, 1e12);
        if (opt.failed()) return opt.error();
        auto d = extract_count_and_size(db, req, CountKind::Defects, 1.0);
        if (!d) return d.error();
        const double total_c = std::accumulate(d->count.begin(), d->count.end(), 0.0);
        const double total_u = std::accumulate(d->size.begin(), d->size.end(), 0.0);
        const double alpha = 1.0 - conf;

        const double dpu = total_c / total_u;
        const double dpo = dpu / opp;
        const double fty = std::exp(-dpu);  // Poisson P(0 defects)
        // Exact Poisson interval for the defect rate.
        const double ci_lo = (total_c > 0.0) ? 0.5 * st::math::chi2_quantile(alpha * 0.5, 2.0 * total_c) / total_u : 0.0;
        const double ci_hi = 0.5 * st::math::chi2_quantile(1.0 - alpha * 0.5, 2.0 * total_c + 2.0) / total_u;
        // More than one defect per opportunity contradicts the opportunity count, so DPMO is not a proportion.
        const bool dpo_valid = dpo <= 1.0;
        const auto z_bench = dpo_valid ? z_from_tail(dpo) : std::nullopt;

        ProcedureOutput out;
        out.procedure_id = "ATTCAPABILITY2";
        out.title = "Capability Analysis (Defects Per Unit)";
        out.scalars["dpu"] = dpu;
        out.scalars["dpo"] = dpo;
        out.scalars["dpu_ci_lower"] = ci_lo;
        out.scalars["dpu_ci_upper"] = ci_hi;
        out.scalars["fty_pct"] = fty * 100.0;
        if (dpo_valid) out.scalars["dpmo"] = dpo * 1e6;
        if (z_bench) {
            out.scalars["z_bench"] = *z_bench;
            out.alert_status = (*z_bench < 1.5) ? "alert" : (*z_bench < 3.0 ? "warning" : "ok");
        } else {
            out.alert_status = (dpu > 0.0) ? "alert" : "ok";
        }
        if (!dpo_valid) {
            out.warnings.push_back("There is more than one defect per opportunity, so DPMO and Z are not computed. "
                                   "Check OpportunitiesPerUnit.");
        }
        out.analysis_summary = "DPU=" + fmt_num(dpu) + ", DPMO " +
                               (dpo_valid ? "= " + fmt_num(dpo * 1e6, 6) : std::string("not computable")) +
                               ", First-Time Yield=" + fmt_num(fty * 100.0) + "%.";

        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Total Defects", total_c},
            {"Total Units", total_u},
            {"Opportunities / Unit", opp},
            {"DPU (Defects / Unit)", dpu},
            {"DPU CI Lower", ci_lo},
            {"DPU CI Upper", ci_hi},
            {"DPO (Defects / Opportunity)", dpo},
            {"Poisson First-Time Yield (%)", fty * 100.0}
        };
        if (dpo_valid) kv.push_back({"DPMO", dpo * 1e6});
        if (z_bench) {
            kv.push_back({"Z-Bench", *z_bench});
            kv.push_back({"Sigma Level (Z + 1.5)", *z_bench + 1.5});
        }
        out.tables.push_back(make_kv_table("summary", "DPU Capability Summary", kv, out.analysis_summary));
        return out;
    }
};

// =============================================================================
// 6. MVTOLERANCE — Multivariate Tolerance Limits / Ellipsoid
// =============================================================================
class MvToleranceProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MVTOLERANCE", "Multivariate Tolerance Limits",
            "SPC/Capability Analysis/Multivariate Tolerance Region", "SPC",
            "Multivariate normal tolerance ellipsoid (Krishnamoorthy-Mathew simulation) and simultaneous Bonferroni tolerance limits.",
            "Multivariate Tolerance Limits.md",
            {"spc", "tolerance", "multivariate", "ellipsoid"},
            {"MVTOL"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Process Variables", InputKind::NumericColumnList, true, "Two or more numeric columns.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Coverage", "Population Coverage (P)", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Proportion of population to enclose."},
            {"Confidence", "Confidence Level (1 - alpha)", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Confidence level."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Tolerance Region Summary", OutputKind::Table, true, {}},
            {"limits", "Simultaneous Tolerance Limits", OutputKind::Table, true, {}},
            {"axes", "Ellipsoid Principal Axes", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto mat_res = extract_numeric_matrix(db, req, "Variables", 2, 5);
        if (!mat_res) return mat_res.error();
        const auto& M = mat_res->matrix;
        const Eigen::Index n = M.rows();
        const Eigen::Index p = M.cols();
        if (n <= p + 1) return st::core::make_error(ErrorCode::InsufficientData, "Need more rows than variables + 1.");

        OptionReader opt(req);
        const double P = opt.number("Coverage", 0.95, 0.5, 0.9999);
        const double conf = opt.number("Confidence", 0.95, 0.5, 0.9999);
        if (opt.failed()) return opt.error();
        const double dn = static_cast<double>(n);
        const double dp = static_cast<double>(p);

        const Eigen::RowVectorXd mean = M.colwise().mean();
        const Eigen::MatrixXd S = st::math::covariance_matrix(M);
        const auto S_inv = invert_covariance(S, mat_res->col_names);
        if (!S_inv) return S_inv.error();
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(S);
        if (es.info() != Eigen::Success) return st::core::make_error(ErrorCode::SingularMatrix, "Eigendecomposition failed.");

        const auto c2_res = tolerance_factor(n, p, P, conf, job);
        if (!c2_res) return c2_res.error();
        const double c2 = *c2_res;
        const double c = std::sqrt(c2);
        // Two-sided normal tolerance factor (Howe) at the Bonferroni confidence level.
        const double z = -st::math::normal_quantile(0.5 * (1.0 - P));
        const double k_bonf = z * std::sqrt((dn - 1.0) * (1.0 + 1.0 / dn) /
                                            st::math::chi2_quantile((1.0 - conf) / dp, dn - 1.0));

        TableOutput limits;
        limits.key = "limits";
        limits.title = "Simultaneous Bonferroni Tolerance Limits";
        limits.headers = {"Variable", "Mean", "Std Dev", "Lower Limit", "Upper Limit"};
        for (Eigen::Index j = 0; j < p; ++j) {
            const double sd = std::sqrt(S(j, j));
            limits.rows.push_back({mat_res->col_names[static_cast<size_t>(j)], mean(j), sd,
                                   mean(j) - k_bonf * sd, mean(j) + k_bonf * sd});
        }
        int inside = 0, beyond_limits = 0;
        for (Eigen::Index i = 0; i < n; ++i) {
            const Eigen::VectorXd diff = (M.row(i) - mean).transpose();
            if (diff.dot(*S_inv * diff) <= c2) ++inside;
            if ((diff.array().abs() > k_bonf * S.diagonal().array().sqrt()).any()) ++beyond_limits;
        }

        TableOutput ax;
        ax.key = "axes";
        ax.title = "Ellipsoid Principal Axes";
        ax.headers = {"Axis", "Eigenvalue", "Semi-Axis Length"};
        for (const auto& name : mat_res->col_names) ax.headers.push_back("Direction: " + name);
        for (Eigen::Index j = p - 1; j >= 0; --j) {
            const double eig = std::max(0.0, es.eigenvalues()(j));
            std::vector<CellValue> row = {static_cast<int64_t>(p - j), eig, c * std::sqrt(eig)};
            for (Eigen::Index l = 0; l < p; ++l) row.push_back(es.eigenvectors()(l, j));
            ax.rows.push_back(std::move(row));
        }

        ProcedureOutput out;
        out.procedure_id = "MVTOLERANCE";
        out.title = "Multivariate Tolerance Limits";
        out.scalars["tolerance_c2"] = c2;
        out.scalars["tolerance_c"] = c;
        out.scalars["bonferroni_k"] = k_bonf;
        out.scalars["beyond_bonferroni"] = static_cast<double>(beyond_limits);
        out.scalars["coverage"] = P;
        out.scalars["confidence"] = conf;
        out.scalars["pct_inside"] = 100.0 * static_cast<double>(inside) / dn;
        out.alert_status = "ok";
        out.analysis_summary = "Multivariate tolerance ellipsoid (" + fmt_num(P * 100.0, 4) + "% coverage, " +
                               fmt_num(conf * 100.0, 4) + "% conf): c^2 = " + fmt_num(c2) +
                               ", " + fmt_num(out.scalars["pct_inside"]) + "% of observations enclosed.";

        out.tables.push_back(make_kv_table("summary", "Multivariate Tolerance Summary", {
            {"Variables (p)", static_cast<int64_t>(p)},
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Target Coverage (P)", P},
            {"Confidence Level", conf},
            {"Tolerance Factor (c^2)", c2},
            {"Semi-Axis Multiplier (c)", c},
            {"Observed % Inside Ellipsoid", out.scalars["pct_inside"]},
            {"Bonferroni Factor (K)", k_bonf},
            {"Observations Beyond Bonferroni Limits", static_cast<int64_t>(beyond_limits)}
        }, out.analysis_summary));
        out.tables.push_back(std::move(limits));
        out.tables.push_back(std::move(ax));
        return out;
    }

private:
    // Krishnamoorthy and Mathew (2009), Algorithm 9.2: simulate the eigenvalues of the sample
    // covariance and the distance of the sample mean; approximate the content quantile of each
    // resulting ellipsoid from its first three cumulants; take the confidence quantile.
    static Result<double> tolerance_factor(Eigen::Index n, Eigen::Index p, double coverage, double confidence,
                                           const JobContext& job) {
        constexpr size_t kReps = 100000;
        const double df = static_cast<double>(n - 1);
        std::mt19937_64 rng(20240601);  // fixed seed: the same data always give the same factor
        std::normal_distribution<double> normal;
        std::vector<std::chi_squared_distribution<double>> chi;
        for (Eigen::Index i = 0; i < p; ++i) chi.emplace_back(df - static_cast<double>(i));
        std::vector<double> c(kReps);
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(p, p);
        Eigen::MatrixXd W(p, p);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(p);
        for (size_t r = 0; r < kReps; ++r) {
            if (r % 1000 == 0 && job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
            for (Eigen::Index i = 0; i < p; ++i) {
                A(i, i) = std::sqrt(chi[static_cast<size_t>(i)](rng));
                for (Eigen::Index j = 0; j < i; ++j) A(i, j) = normal(rng);
            }
            W.noalias() = A * A.transpose();
            es.compute(W, Eigen::EigenvaluesOnly);
            double c1 = 0.0, c2 = 0.0, c3 = 0.0;
            for (Eigen::Index i = 0; i < p; ++i) {
                const double l = es.eigenvalues()(i) / df;
                const double g = normal(rng);
                const double q = g * g / static_cast<double>(n);
                c1 += (1.0 + q) / l;
                c2 += (1.0 + 2.0 * q) / (l * l);
                c3 += (1.0 + 3.0 * q) / (l * l * l);
            }
            const double a = c2 * c2 * c2 / (c3 * c3);
            c[r] = c1 + std::sqrt(c2 / a) * (st::math::chi2_quantile(coverage, a) - a);
        }
        const auto pos = c.begin() + static_cast<std::ptrdiff_t>(
            std::min(kReps - 1, static_cast<size_t>(confidence * static_cast<double>(kReps))));
        std::nth_element(c.begin(), pos, c.end());
        return *pos;
    }
};

}  // namespace

void register_capability_procs(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<Capability1Proc>());
    registry.register_procedure(std::make_shared<Capability2Proc>());
    registry.register_procedure(std::make_shared<CapabilityMvProc>());
    registry.register_procedure(std::make_shared<AttCapability1Proc>());
    registry.register_procedure(std::make_shared<AttCapability2Proc>());
    registry.register_procedure(std::make_shared<MvToleranceProc>());
}

}  // namespace st::proc::spc
