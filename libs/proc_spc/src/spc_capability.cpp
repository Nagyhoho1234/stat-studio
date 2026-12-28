#include "spc_common.hpp"

#include "st/math/goodness_of_fit.hpp"
#include "st/math/linalg.hpp"

#include <cmath>

namespace st::proc::spc {

namespace {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::JobContext;
using st::core::Result;
using st::model::DataBook;

ProcedureOutput build_capability_output(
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
    const double sw = std::max(1e-12, sigma_within);
    const double so = std::max(1e-12, sigma_overall);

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
        cpu = (*usl - mu) / (3.0 * sw);
        ppu = (*usl - mu) / (3.0 * so);
    }
    if (has_lsl) {
        cpl = (mu - *lsl) / (3.0 * sw);
        ppl = (mu - *lsl) / (3.0 * so);
    }
    if (has_lsl && has_usl) {
        cp = (*usl - *lsl) / (6.0 * sw);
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

    double exp_p_below = has_lsl ? st::math::normal_cdf(*lsl, mu, so) : 0.0;
    double exp_p_above = has_usl ? (1.0 - st::math::normal_cdf(*usl, mu, so)) : 0.0;
    double exp_p_total = std::clamp(exp_p_below + exp_p_above, 0.0, 1.0);
    double dpmo = exp_p_total * 1e6;
    double z_bench = (exp_p_total > 1e-12 && exp_p_total < 1.0 - 1e-12)
                         ? st::math::normal_quantile(1.0 - exp_p_total)
                         : (exp_p_total <= 1e-12 ? 6.0 : -6.0);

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
    kv.push_back({"Z-Bench (overall)", z_bench});
    kv.push_back({"Sigma Level (Z + 1.5)", z_bench + 1.5});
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
        norm_within.x.push_back(xv);
        norm_within.y.push_back(st::math::normal_pdf(xv, mu, sw));
    }
    plot.series.push_back(std::move(norm_overall));
    plot.series.push_back(std::move(norm_within));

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
    out.scalars["z_bench"] = z_bench;
    out.scalars["dpmo"] = dpmo;
    out.scalars["pct_oos_obs"] = obs_pct;
    out.scalars["sigma_within"] = sw;
    out.scalars["sigma_overall"] = so;
    out.alert_status = (std::isfinite(cpk) && cpk < 1.0) ? "alert"
                     : ((std::isfinite(cpk) && cpk < 1.33) ? "warning" : "ok");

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
        const auto x = extract_numeric_column(**col_res, req);
        if (x.size() < 3) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 3 observations.");
        auto lsl = opt_double_if_present(req, "LSL");
        auto usl = opt_double_if_present(req, "USL");
        auto tgt = opt_double_if_present(req, "Target");
        if (!lsl && !usl) {
            return st::core::make_error(ErrorCode::InvalidArgument, "Specify at least one of LSL or USL.");
        }
        if (lsl && usl && *usl <= *lsl) {
            return st::core::make_error(ErrorCode::InvalidArgument, "USL must be greater than LSL.");
        }

        const auto ss = st::math::compute_summary_stats(x);
        double mr_sum = 0.0;
        for (size_t i = 1; i < x.size(); ++i) mr_sum += std::abs(x[i] - x[i - 1]);
        const double sigma_w = (mr_sum / static_cast<double>(x.size() - 1)) / const_d2(2);
        return build_capability_output("CAPABILITY1", "Capability Analysis (Individuals)",
                                       x, sigma_w > 0.0 ? sigma_w : ss.stddev, ss.stddev,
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
        auto sg_res = extract_subgroups(db, req, "Data", "Subgroup", 5, false);
        if (!sg_res) return sg_res.error();
        const auto sgs = std::move(*sg_res);
        auto lsl = opt_double_if_present(req, "LSL");
        auto usl = opt_double_if_present(req, "USL");
        auto tgt = opt_double_if_present(req, "Target");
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
        const std::string meth = req.option_str("WithinMethod", "Rbar");
        double sigma_w = sum_sig_r / k;
        if (meth == "Sbar") sigma_w = sum_sig_s / k;
        else if (meth == "PooledSD" && den_p > 0.0) sigma_w = std::sqrt(num_p / den_p) / const_c4(static_cast<int>(den_p + 1.0));

        const double sigma_o = st::math::compute_summary_stats(all_x).stddev;
        return build_capability_output("CAPABILITY2", "Capability Analysis (Subgrouped)",
                                       all_x, sigma_w > 0.0 ? sigma_w : sigma_o, sigma_o,
                                       lsl, usl, tgt, static_cast<int>(sgs.size()), true);
    }
};

// =============================================================================
// 3. CAPABILITYMVNEW — Multivariate Capability Analysis (MCp / MCpk)
// =============================================================================
class CapabilityMvProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CAPABILITYMVNEW", "Multivariate Capability Analysis",
            "SPC/Capability Analysis/Multivariate Capability", "SPC",
            "Computes Shahriari/Taam multivariate capability indices MCp and MCpk via hyper-ellipsoid volume ratio.",
            "Multivariate Capability Analysis.md",
            {"spc", "capability", "multivariate", "mcp", "mcpk"},
            {"CAPABILITYMV"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Variables", "Quality Variables", InputKind::NumericColumnList, true, "Two or more numeric columns.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LSLList", "LSL List (comma-separated)", OptionKind::String, "", 0.0, 0.0, false, {}, "Lower spec limits for each variable."},
            {"USLList", "USL List (comma-separated)", OptionKind::String, "", 0.0, 0.0, false, {}, "Upper spec limits for each variable."},
            {"Alpha", "Tail Probability (alpha)", OptionKind::Double, 0.0027, 0.0001, 0.1, true, {}, "Coverage level 1 - alpha (default 99.73%)."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Multivariate Capability", OutputKind::Table, true, {}},
            {"var_table", "Univariate Summary", OutputKind::Table, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto mat_res = extract_numeric_matrix(db, req, "Variables", 2, 5);
        if (!mat_res) return mat_res.error();
        const auto& M = mat_res->matrix;
        const Eigen::Index m = M.rows();
        const Eigen::Index p = M.cols();
        const double dp = static_cast<double>(p);

        const auto lsl_strs = split_column_list(req.option_str("LSLList"));
        const auto usl_strs = split_column_list(req.option_str("USLList"));
        std::vector<double> lsl(static_cast<size_t>(p)), usl(static_cast<size_t>(p)), tgt(static_cast<size_t>(p));
        const Eigen::RowVectorXd mean = M.colwise().mean();
        const Eigen::MatrixXd S = st::math::covariance_matrix(M);
        const double det_s = S.determinant();
        if (det_s <= 0.0) return st::core::make_error(ErrorCode::SingularMatrix, "Covariance matrix is singular/degenerate.");

        for (Eigen::Index j = 0; j < p; ++j) {
            const size_t sj = static_cast<size_t>(j);
            const double sd_j = std::sqrt(S(j, j));
            lsl[sj] = (sj < lsl_strs.size()) ? std::stod(lsl_strs[sj]) : (mean(j) - 4.0 * sd_j);
            usl[sj] = (sj < usl_strs.size()) ? std::stod(usl_strs[sj]) : (mean(j) + 4.0 * sd_j);
            tgt[sj] = 0.5 * (lsl[sj] + usl[sj]);
        }

        const double alpha = std::clamp(req.option_double("Alpha", 0.0027), 1e-6, 0.2);
        const double chi2_crit = st::math::chi2_quantile(1.0 - alpha, dp);
        const Eigen::MatrixXd S_inv = S.inverse();

        // Mahalanobis bias D = sqrt((mu - T)^T S^-1 (mu - T))
        Eigen::VectorXd diff(p);
        for (Eigen::Index j = 0; j < p; ++j) diff(j) = mean(j) - tgt[static_cast<size_t>(j)];
        const double D = std::sqrt(std::max(0.0, diff.dot(S_inv * diff)));

        // Taam et al. (1993) MCpm = Vol(R1) / Vol(R2) adjusted by sqrt(1 + D^2)
        // Vol(spec box) = prod(USL - LSL); Vol(99.73% ellipsoid) = pi^(p/2)/Gamma(p/2+1) * chi2^(p/2) * sqrt(det(S))
        double box_vol = 1.0;
        for (size_t j = 0; j < static_cast<size_t>(p); ++j) box_vol *= std::max(1e-12, usl[j] - lsl[j]);
        constexpr double kPi = 3.14159265358979323846;
        const double unit_ball = std::pow(kPi, dp * 0.5) / std::exp(std::lgamma(dp * 0.5 + 1.0));
        const double ellip_vol = unit_ball * std::pow(chi2_crit, dp * 0.5) * std::sqrt(det_s);
        // Taam MCp compares inscribed ellipsoid inside spec box; use geometric mean root for familiar scale
        const double mcp_vol = box_vol / ellip_vol;
        const double mcp = std::pow(mcp_vol, 1.0 / dp);
        const double mcpm = mcp / std::sqrt(1.0 + (D * D) / static_cast<double>(m));

        // Fraction of observations inside the specification box
        int in_spec = 0;
        for (Eigen::Index i = 0; i < m; ++i) {
            bool ok = true;
            for (Eigen::Index j = 0; j < p; ++j) {
                const double v = M(i, j);
                if (v < lsl[static_cast<size_t>(j)] || v > usl[static_cast<size_t>(j)]) { ok = false; break; }
            }
            if (ok) ++in_spec;
        }
        const double pct_in_spec = 100.0 * static_cast<double>(in_spec) / static_cast<double>(m);

        TableOutput vt;
        vt.key = "var_table";
        vt.title = "Univariate Variable Summary";
        vt.headers = {"Variable", "Mean", "Std Dev", "LSL", "USL", "Cp", "Cpk"};
        for (Eigen::Index j = 0; j < p; ++j) {
            const size_t sj = static_cast<size_t>(j);
            const double sd_j = std::sqrt(S(j, j));
            const double cp_j = (usl[sj] - lsl[sj]) / (6.0 * sd_j);
            const double cpk_j = std::min((usl[sj] - mean(j)) / (3.0 * sd_j), (mean(j) - lsl[sj]) / (3.0 * sd_j));
            vt.rows.push_back({mat_res->col_names[sj], mean(j), sd_j, lsl[sj], usl[sj], cp_j, cpk_j});
        }

        ProcedureOutput out;
        out.procedure_id = "CAPABILITYMVNEW";
        out.title = "Multivariate Capability Analysis";
        out.scalars["mcp"] = mcp;
        out.scalars["mcpm"] = mcpm;
        out.scalars["pct_in_spec"] = pct_in_spec;
        out.scalars["mahalanobis_bias"] = D;
        out.alert_status = (mcpm < 1.0) ? "alert" : (mcpm < 1.33 ? "warning" : "ok");
        out.analysis_summary = "Multivariate capability (" + std::to_string(p) + " vars): MCp=" +
                               fmt_num(mcp) + ", MCpm=" + fmt_num(mcpm) +
                               ", % in spec=" + fmt_num(pct_in_spec) + "%.";

        out.tables.push_back(make_kv_table("summary", "Multivariate Capability Summary", {
            {"Variables (p)", static_cast<int64_t>(p)},
            {"Observations (m)", static_cast<int64_t>(m)},
            {"MCp (scaled root ratio)", mcp},
            {"MCpm (bias-adjusted)", mcpm},
            {"Volume Ratio (Box / Ellipsoid)", mcp_vol},
            {"Mahalanobis Mean Offset (D)", D},
            {"Observed % In-Spec", pct_in_spec}
        }, out.analysis_summary));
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
            {"Confidence", "Confidence Level", OptionKind::Double, 0.95, 0.5, 0.999, true, {}, "Confidence level for CI."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "Attribute Capability", OutputKind::Table, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto c_res = require_column(db, req, "Data");
        if (!c_res) return c_res.error();
        const auto sz_name = req.input_str("SampleSize");
        const auto* s_col = sz_name.empty() ? nullptr : db.resolve_column(sz_name);
        const double fixed_n = req.option_double("SampleSize", 100.0);

        double total_x = 0.0, total_n = 0.0;
        const size_t rows = s_col ? std::min((*c_res)->size(), s_col->size()) : (*c_res)->size();
        for (size_t r = 0; r < rows; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double xv = (*c_res)->as_double(r);
            const double nv = s_col ? s_col->as_double(r) : fixed_n;
            if (st::core::is_finite_data(xv) && st::core::is_finite_data(nv) && nv > 0.0) {
                total_x += xv;
                total_n += nv;
            }
        }
        if (total_n <= 0.0) return st::core::make_error(ErrorCode::InsufficientData, "No valid samples.");

        const double p = total_x / total_n;
        const double dpmo = p * 1e6;
        const double p_cl = std::clamp(p, 1e-12, 1.0 - 1e-12);
        const double z_bench = st::math::normal_quantile(1.0 - p_cl);
        const double conf = std::clamp(req.option_double("Confidence", 0.95), 0.5, 0.999);
        const double alpha = 1.0 - conf;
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
        out.scalars["z_bench"] = z_bench;
        out.scalars["sigma_level"] = z_bench + 1.5;
        out.alert_status = (z_bench < 1.5) ? "alert" : (z_bench < 3.0 ? "warning" : "ok");
        out.analysis_summary = "Percent defective = " + fmt_num(p * 100.0) + "%, DPMO = " +
                               fmt_num(dpmo, 6) + ", Z-bench = " + fmt_num(z_bench) + ".";

        out.tables.push_back(make_kv_table("summary", "Percent Defective Capability", {
            {"Total Defectives", total_x},
            {"Total Inspected", total_n},
            {"% Defective", p * 100.0},
            {"% Defective CI Lower", ci_lo * 100.0},
            {"% Defective CI Upper", ci_hi * 100.0},
            {"First-Pass Yield (%)", (1.0 - p) * 100.0},
            {"DPMO (PPM)", dpmo},
            {"Z-Bench", z_bench},
            {"Sigma Level (Z + 1.5)", z_bench + 1.5}
        }, out.analysis_summary));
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
            {"OpportunitiesPerUnit", "Opportunities per Unit", OptionKind::Double, 1.0, 1.0, 1e6, true, {}, "Defect opportunities per unit."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "DPU Capability", OutputKind::Table, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto c_res = require_column(db, req, "Data");
        if (!c_res) return c_res.error();
        const auto sz_name = req.input_str("SampleSize");
        const auto* s_col = sz_name.empty() ? nullptr : db.resolve_column(sz_name);
        const double fixed_n = req.option_double("SampleSize", 1.0);
        const double opp = std::max(1.0, req.option_double("OpportunitiesPerUnit", 1.0));

        double total_c = 0.0, total_u = 0.0;
        const size_t rows = s_col ? std::min((*c_res)->size(), s_col->size()) : (*c_res)->size();
        for (size_t r = 0; r < rows; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double cv = (*c_res)->as_double(r);
            const double uv = s_col ? s_col->as_double(r) : fixed_n;
            if (st::core::is_finite_data(cv) && st::core::is_finite_data(uv) && uv > 0.0) {
                total_c += cv;
                total_u += uv;
            }
        }
        if (total_u <= 0.0) return st::core::make_error(ErrorCode::InsufficientData, "No valid samples.");

        const double dpu = total_c / total_u;
        const double dpo = dpu / opp;
        const double dpmo = dpo * 1e6;
        const double fty = std::exp(-dpu);  // Poisson P(0 defects)
        const double p_cl = std::clamp(dpo, 1e-12, 1.0 - 1e-12);
        const double z_bench = st::math::normal_quantile(1.0 - p_cl);

        ProcedureOutput out;
        out.procedure_id = "ATTCAPABILITY2";
        out.title = "Capability Analysis (Defects Per Unit)";
        out.scalars["dpu"] = dpu;
        out.scalars["dpo"] = dpo;
        out.scalars["dpmo"] = dpmo;
        out.scalars["fty_pct"] = fty * 100.0;
        out.scalars["z_bench"] = z_bench;
        out.alert_status = (z_bench < 1.5) ? "alert" : (z_bench < 3.0 ? "warning" : "ok");
        out.analysis_summary = "DPU=" + fmt_num(dpu) + ", DPMO=" + fmt_num(dpmo, 6) +
                               ", First-Time Yield=" + fmt_num(fty * 100.0) + "%.";

        out.tables.push_back(make_kv_table("summary", "DPU Capability Summary", {
            {"Total Defects", total_c},
            {"Total Units", total_u},
            {"Opportunities / Unit", opp},
            {"DPU (Defects / Unit)", dpu},
            {"DPO (Defects / Opportunity)", dpo},
            {"DPMO", dpmo},
            {"Poisson First-Time Yield (%)", fty * 100.0},
            {"Z-Bench", z_bench},
            {"Sigma Level (Z + 1.5)", z_bench + 1.5}
        }, out.analysis_summary));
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
            "Computes Hotelling/Krishnamoorthy-Mathew multivariate normal tolerance ellipsoid covering P% of the population at confidence 1-alpha.",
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
            {"Coverage", "Population Coverage (P)", OptionKind::Double, 0.95, 0.5, 0.999, true, {}, "Proportion of population to enclose."},
            {"Confidence", "Confidence Level (1 - alpha)", OptionKind::Double, 0.95, 0.5, 0.999, true, {}, "Confidence level."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Tolerance Region Summary", OutputKind::Table, true, {}},
            {"axes", "Principal Semi-Axes & Bounds", OutputKind::Table, true, {}}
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

        const double P = std::clamp(req.option_double("Coverage", 0.95), 0.5, 0.9999);
        const double conf = std::clamp(req.option_double("Confidence", 0.95), 0.5, 0.9999);
        const double dn = static_cast<double>(n);
        const double dp = static_cast<double>(p);

        const Eigen::RowVectorXd mean = M.colwise().mean();
        const Eigen::MatrixXd S = st::math::covariance_matrix(M);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(S);
        if (es.info() != Eigen::Success) return st::core::make_error(ErrorCode::SingularMatrix, "Eigendecomposition failed.");

        // Krishnamoorthy & Mathew (1999) / Chew approximation for tolerance factor c^2
        const double chi2_p = st::math::chi2_quantile(P, dp);
        const double chi2_conf = st::math::chi2_quantile(1.0 - conf, dn - dp);
        const double c2 = ((dn - 1.0) * dp * (1.0 + 1.0 / dn) * chi2_p) / std::max(1e-9, chi2_conf * dp);
        const double c = std::sqrt(c2);

        // Count observations inside ellipsoid
        Eigen::FullPivLU<Eigen::MatrixXd> lu(S);
        int inside = 0;
        if (lu.isInvertible()) {
            const Eigen::MatrixXd S_inv = lu.inverse();
            for (Eigen::Index i = 0; i < n; ++i) {
                const Eigen::VectorXd diff = (M.row(i) - mean).transpose();
                if (diff.dot(S_inv * diff) <= c2) ++inside;
            }
        }

        TableOutput ax;
        ax.key = "axes";
        ax.title = "Ellipsoid Principal Semi-Axes & Marginal Bounds";
        ax.headers = {"Variable / Axis", "Mean", "Std Dev", "Lower Bound", "Upper Bound", "Eigenvalue", "Semi-Axis Length"};
        for (Eigen::Index j = 0; j < p; ++j) {
            const double sd_j = std::sqrt(std::max(0.0, S(j, j)));
            const double eig = std::max(0.0, es.eigenvalues()(p - 1 - j));
            ax.rows.push_back({
                mat_res->col_names[static_cast<size_t>(j)],
                mean(j), sd_j,
                mean(j) - c * sd_j,
                mean(j) + c * sd_j,
                eig,
                c * std::sqrt(eig)
            });
        }

        ProcedureOutput out;
        out.procedure_id = "MVTOLERANCE";
        out.title = "Multivariate Tolerance Limits";
        out.scalars["tolerance_c2"] = c2;
        out.scalars["tolerance_c"] = c;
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
            {"Observed % Inside Ellipsoid", out.scalars["pct_inside"]}
        }, out.analysis_summary));
        out.tables.push_back(std::move(ax));
        return out;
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
