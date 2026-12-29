// =============================================================================
//  forecast_life_rel.cpp — REPAIRABLE_INT, REPAIRABLE_TIME, RELDEMO,
//                          STABILITY, POINTPROC
// =============================================================================

#include "forecast_life_common.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::fl_detail {
namespace {

using namespace st::engine;

// -----------------------------------------------------------------------------
// 11. REPAIRABLE_INT — Repairable Systems (Intervals)
// -----------------------------------------------------------------------------
class RepairableIntProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "REPAIRABLE_INT",
            "Repairable Systems (Intervals)",
            "Describe/Reliability/Repairable Systems (Intervals)",
            "Describe",
            "Analyzes repairable systems from interval-grouped failure counts using "
            "Mean Cumulative Function (MCF) and Crow-AMSAA (NHPP power-law) MLE.",
            "Repairable Systems (Intervals).md",
            {"repairable", "mcf", "crow-amsaa", "nhpp", "power-law", "reliability"},
            {"MCF_INT"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Upper", "Interval Upper Limit", InputKind::NumericColumn, true, "Upper endpoint of each interval"},
            {"Failures", "Failure Count", InputKind::NumericColumn, true, "Failures observed in each interval"},
            {"Units", "Systems at Risk (optional)", InputKind::NumericColumn, false, "Number of systems in each interval (default 1)"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for MCF intervals"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"parameters", "NHPP Power-Law (Crow-AMSAA) Estimates", OutputKind::Table, true, {}},
            {"mcf_table", "Mean Cumulative Function (MCF)", OutputKind::Table, true, {}},
            {"mcf_plot", "Mean Cumulative Function Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto u_res = required_column(databook, req, "Upper");
        if (!u_res) return u_res.error();
        const auto f_res = required_column(databook, req, "Failures");
        if (!f_res) return f_res.error();
        const auto n_res = optional_column(databook, req, "Units");
        if (!n_res) return n_res.error();
        const auto *u_col = *u_res, *f_col = *f_res, *n_col = *n_res;

        struct IntervalRow { double lo; double hi; double failures; double units; };
        std::vector<IntervalRow> rows;
        const size_t nrows = std::max(u_col->size(), f_col->size());
        for (size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            const auto cell = [r](const st::model::Column* c) {
                const double v = r < c->size() ? c->as_double(r) : kNaN;
                return st::core::is_finite_data(v) ? v : kNaN;
            };
            const double hi = cell(u_col);
            const double d = cell(f_col);
            const double u = n_col ? cell(n_col) : 1.0;
            const std::string where = " in row " + std::to_string(r + 1);
            if (std::isnan(hi)) {
                if (std::isnan(d)) continue;
                return invalid_arg("Missing upper limit" + where);
            }
            if (hi <= 0.0) return invalid_arg("The upper limit" + where + " must be positive");
            if (d < 0.0) return invalid_arg("Negative failure count" + where);
            if (!std::isnan(d) && !(u > 0.0)) return invalid_arg("The number of units" + where + " must be positive");
            rows.push_back({0.0, hi, d, u});
        }
        // Each interval starts where the previous one ends, whatever the order of the rows.
        std::stable_sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.hi < b.hi; });
        for (size_t i = 1; i < rows.size(); ++i) {
            rows[i].lo = rows[i - 1].hi;
            if (rows[i].lo == rows[i].hi) return invalid_arg("Upper limit " + fmt_num(rows[i].hi, 6) + " appears twice");
        }
        ProcedureOutput out;
        const auto blank = std::erase_if(rows, [](const auto& ir) { return std::isnan(ir.failures); });
        if (blank > 0) {
            out.warnings.push_back(std::to_string(blank) + " interval(s) without a failure count were left out; "
                                   "the cumulative function does not include them.");
        }
        if (rows.empty()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid intervals");
        }

        double total_f = 0.0;
        for (const auto& ir : rows) total_f += ir.failures;
        if (total_f <= 0.0) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Total failures must be > 0");
        }

        const double conf_pct = get_confidence_pct(req);
        const double z_crit = st::math::normal_quantile(0.5 + 0.5 * conf_pct / 100.0);

        // Empirical MCF
        double mcf = 0.0;
        double var_mcf = 0.0;
        std::vector<double> px = {0.0}, py = {0.0}, plo = {0.0}, phi = {0.0};
        TableOutput mcf_tbl;
        mcf_tbl.key = "mcf_table";
        mcf_tbl.title = "Mean Cumulative Function (Interval Data)";
        mcf_tbl.headers = {"Lower", "Upper", "Units", "Failures", "Rate", "MCF", "SE(MCF)", "Lower CI", "Upper CI"};

        for (const auto& ir : rows) {
            const double dt = ir.hi - ir.lo;
            const double inc = ir.failures / ir.units;
            mcf += inc;
            var_mcf += ir.failures / (ir.units * ir.units);
            const double se = std::sqrt(var_mcf);
            const double lo_ci = std::max(0.0, mcf - z_crit * se);
            const double hi_ci = mcf + z_crit * se;
            const double rate = inc / dt;
            mcf_tbl.rows.push_back({
                cell_num(ir.lo), cell_num(ir.hi), cell_num(ir.units), cell_num(ir.failures),
                cell_num(rate), cell_num(mcf), cell_num(se), cell_num(lo_ci), cell_num(hi_ci)
            });
            px.push_back(ir.hi); py.push_back(mcf); plo.push_back(lo_ci); phi.push_back(hi_ci);
        }

        // Crow-AMSAA NHPP power-law: Lambda(t) = lambda * t^beta
        // Grouped Poisson log-likelihood: sum [ d_i * ln(E_i) - E_i ] (up to const)
        // Profile out lambda analytically: lambda_hat(beta) = total_f / sum(u_i * (hi^beta - lo^beta))
        // Times are divided by the last limit, which keeps the powers in range.
        const double t_last = rows.back().hi;
        const auto exposure = [&](double b, size_t i) {
            return std::pow(rows[i].hi / t_last, b) - std::pow(rows[i].lo / t_last, b);
        };
        auto nll_beta = [&](double log_b) -> double {
            const double b = std::exp(log_b);
            double denom = 0.0;
            for (size_t i = 0; i < rows.size(); ++i) denom += rows[i].units * exposure(b, i);
            double ll = -total_f;
            for (size_t i = 0; i < rows.size(); ++i) {
                if (rows[i].failures <= 0.0) continue;
                ll += rows[i].failures * std::log(total_f * rows[i].units * exposure(b, i) / denom);
            }
            return std::isfinite(ll) ? (-ll) : 1e30;
        };
        // Without failures both in the first and in a later interval the estimate runs to 0 or infinity.
        const bool beta_exists = rows.front().failures < total_f && rows.back().failures < total_f;
        double beta_hat = kNaN, lam_hat = kNaN, ll_hat = kNaN, lr_chi2 = kNaN, lr_p = kNaN;
        if (beta_exists) {
            const auto opt = st::math::minimize_1d(nll_beta, -9.0, 9.0, 1e-10, 500);
            beta_hat = std::exp(opt.x[0]);
            double denom = 0.0;
            for (size_t i = 0; i < rows.size(); ++i) denom += rows[i].units * exposure(beta_hat, i);
            lam_hat = total_f / denom * std::pow(t_last, -beta_hat);
            ll_hat = -opt.fval;
            lr_chi2 = std::max(0.0, 2.0 * (ll_hat + nll_beta(0.0)));
            lr_p = st::math::chi2_sf(lr_chi2, 1.0);
        } else {
            out.warnings.push_back("The power-law model cannot be fitted: all failures are in the " +
                                   std::string(rows.size() == 1 ? "only" : (rows.front().failures > 0.0 ? "first" : "last")) +
                                   " interval, so beta has no finite estimate.");
        }

        out.procedure_id = "REPAIRABLE_INT";
        out.title = "Repairable Systems Analysis (Intervals)";
        out.scalars["beta"] = beta_hat;
        out.scalars["lambda"] = lam_hat;
        out.scalars["final_mcf"] = mcf;
        out.scalars["total_failures"] = total_f;
        out.scalars["lr_chi2"] = lr_chi2;
        out.scalars["lr_pvalue"] = lr_p;
        out.analysis_summary = "Crow-AMSAA grouped MLE: beta = " + fmt_num(beta_hat) +
            ", lambda = " + fmt_num(lam_hat) + ", final MCF = " + fmt_num(mcf) +
            ", H0(beta=1) LR p = " + fmt_num(lr_p) + ".";

        if (req.output_enabled("parameters")) {
            TableOutput pt;
            pt.key = "parameters";
            pt.title = "Crow-AMSAA NHPP Power-Law Estimates";
            pt.headers = {"Parameter", "Estimate"};
            pt.rows = {
                {cell_str("Total Failures"), cell_num(total_f)},
                {cell_str("Shape (beta)"), cell_num(beta_hat)},
                {cell_str("Scale Rate (lambda)"), cell_num(lam_hat)},
                {cell_str("Log-Likelihood"), cell_num(ll_hat)},
                {cell_str("LR Chi2 (H0: beta=1)"), cell_num(lr_chi2)},
                {cell_str("p-value (H0: beta=1)"), cell_num(lr_p)}
            };
            out.tables.push_back(std::move(pt));
        }
        if (req.output_enabled("mcf_table")) out.tables.push_back(std::move(mcf_tbl));
        if (req.output_enabled("mcf_plot")) {
            PlotSpec p;
            p.key = "mcf_plot";
            p.title = "Mean Cumulative Function (MCF) & Power-Law Fit";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = "Cumulative Failures per System";
            PlotSeries s1{"Empirical MCF", PlotKind::Line, px, py};
            s1.lower = plo; s1.upper = phi;
            s1.show_line = true; s1.show_markers = true; s1.color = "#2563EB";
            std::vector<double> fx, fy;
            const double t_end = rows.back().hi;
            for (int i = 0; i <= 50; ++i) {
                const double tv = t_end * static_cast<double>(i) / 50.0;
                fx.push_back(tv);
                fy.push_back(lam_hat * std::pow(tv, beta_hat));
            }
            PlotSeries s2{"Crow-AMSAA Fit", PlotKind::Line, fx, fy};
            s2.show_line = true; s2.show_markers = false; s2.line_style = "dash"; s2.color = "#DC2626";
            p.series.push_back(std::move(s1));
            if (!std::isnan(beta_hat)) p.series.push_back(std::move(s2));
            out.plots.push_back(std::move(p));
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// 12. REPAIRABLE_TIME — Repairable Systems (Exact Times)
// -----------------------------------------------------------------------------
class RepairableTimeProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "REPAIRABLE_TIME",
            "Repairable Systems (Times)",
            "Describe/Reliability/Repairable Systems (Times)",
            "Describe",
            "Computes the exact Nelson-Aalen Mean Cumulative Function (MCF), Crow-AMSAA "
            "NHPP power-law MLE, and Laplace trend test for repairable systems.",
            "Repairable Systems (Times).md",
            {"repairable", "mcf", "crow-amsaa", "nhpp", "laplace-trend"},
            {"MCF", "CROW_AMSAA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Time", "Failure / End Time", InputKind::NumericColumn, true, "Cumulative failure times"},
            {"SystemID", "System ID (optional)", InputKind::AnyColumn, false, "Optional system identifier for multi-system MCF"},
            {"Censoring", "Censored / End of Test", InputKind::AnyColumn, false, "0 = failure, 1 = end of observation (see the Censoring codes option)"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            censor_coding_option(),
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for MCF bounds"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"parameters", "NHPP Power-Law & Laplace Trend Test", OutputKind::Table, true, {}},
            {"mcf_table", "Mean Cumulative Function (MCF)", OutputKind::Table, true, {}},
            {"mcf_plot", "Mean Cumulative Function Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto t_res = required_column(databook, req, "Time");
        if (!t_res) return t_res.error();
        const auto s_res = optional_column(databook, req, "SystemID");
        if (!s_res) return s_res.error();
        const auto c_res = optional_column(databook, req, "Censoring");
        if (!c_res) return c_res.error();
        const auto *t_col = *t_res, *sys_col = *s_res, *c_col = *c_res;
        const bool one_is_event = event_is_one(req);

        struct Rec { double t; int ev; std::string sys; };
        ProcedureOutput out;
        std::vector<Rec> recs;
        std::map<std::string, double> sys_end;
        size_t n_skipped = 0;
        for (size_t r = 0; r < t_col->size(); ++r) {
            if (req.is_row_excluded(r)) continue;
            const double tv = t_col->as_double(r);
            if (!st::core::is_finite_data(tv)) continue;
            int ev = 1;
            if (c_col) {
                const auto flag = parse_event_flag(*c_col, r, one_is_event);
                if (!flag) return flag.error();
                ev = *flag;
            }
            const bool no_id = sys_col && (r >= sys_col->size() || sys_col->is_missing(r));
            if (tv <= 0.0 || ev < 0 || no_id) {
                ++n_skipped;
                continue;
            }
            const std::string sys = sys_col ? sys_col->as_string(r) : "SYS1";
            recs.push_back({tv, ev, sys});
            sys_end[sys] = std::max(sys_end[sys], tv);
        }
        if (n_skipped > 0) {
            out.warnings.push_back(std::to_string(n_skipped) +
                                   " row(s) with a non-positive time, no system ID or no censoring code were left out.");
        }
        if (recs.empty()) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No positive failure times");
        }

        std::vector<double> fail_times;
        for (const auto& rec : recs) {
            if (rec.ev) fail_times.push_back(rec.t);
        }
        if (fail_times.size() < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "REPAIRABLE_TIME requires at least 2 failure events");
        }
        std::sort(fail_times.begin(), fail_times.end());

        // Exact multi-system MCF (Nelson-Aalen)
        const double conf_pct = get_confidence_pct(req);
        const double z_crit = st::math::normal_quantile(0.5 + 0.5 * conf_pct / 100.0);
        TableOutput mcf_tbl;
        mcf_tbl.key = "mcf_table";
        mcf_tbl.title = "Nelson-Aalen Mean Cumulative Function";
        mcf_tbl.headers = {"Time", "At Risk", "Events", "MCF", "SE(MCF)", "Lower CI", "Upper CI"};

        double mcf = 0.0;
        double var_mcf = 0.0;
        std::vector<double> px = {0.0}, py = {0.0}, plo = {0.0}, phi = {0.0};
        size_t i = 0;
        while (i < fail_times.size()) {
            const double t_cur = fail_times[i];
            size_t d_k = 0;
            while (i < fail_times.size() && fail_times[i] == t_cur) {
                ++d_k;
                ++i;
            }
            size_t n_risk = 0;
            for (const auto& [sid, end_t] : sys_end) {
                (void)sid;
                if (end_t >= t_cur) ++n_risk;
            }
            if (n_risk == 0) continue;
            const double nr = static_cast<double>(n_risk);
            const double dk = static_cast<double>(d_k);
            mcf += dk / nr;
            var_mcf += dk / (nr * nr);
            const double se = std::sqrt(var_mcf);
            const double lo_ci = std::max(0.0, mcf - z_crit * se);
            const double hi_ci = mcf + z_crit * se;
            mcf_tbl.rows.push_back({
                cell_num(t_cur), cell_int(static_cast<int64_t>(n_risk)),
                cell_int(static_cast<int64_t>(d_k)), cell_num(mcf),
                cell_num(se), cell_num(lo_ci), cell_num(hi_ci)
            });
            px.push_back(t_cur); py.push_back(mcf); plo.push_back(lo_ci); phi.push_back(hi_ci);
        }

        // Crow-AMSAA MLE. With one common end time T: beta = N / sum(ln(T / t)); otherwise the
        // likelihood is maximized over beta. Times are divided by the largest end time.
        const double total_f = static_cast<double>(fail_times.size());
        double t_max_all = 0.0, t_min_end = std::numeric_limits<double>::infinity();
        for (const auto& [sid, end_t] : sys_end) {
            (void)sid;
            t_max_all = std::max(t_max_all, end_t);
            t_min_end = std::min(t_min_end, end_t);
        }
        double sum_log = 0.0;
        for (double tf : fail_times) sum_log += std::log(tf / t_max_all);
        const auto sum_pow = [&](double b) {
            double s = 0.0;
            for (const auto& [sid, end_t] : sys_end) {
                (void)sid;
                s += std::pow(end_t / t_max_all, b);
            }
            return s;
        };
        double beta_hat = kNaN;
        if (t_min_end == t_max_all) {
            if (sum_log < 0.0) beta_hat = -total_f / sum_log;
        } else {
            const auto nll = [&](double log_b) {
                const double b = std::exp(log_b);
                return -(total_f * log_b - total_f * std::log(sum_pow(b)) + b * sum_log);
            };
            const auto opt = st::math::minimize_1d(nll, -12.0, 12.0, 1e-10, 500);
            if (opt.x[0] < 11.9) beta_hat = std::exp(opt.x[0]);
        }
        if (std::isnan(beta_hat)) {
            out.warnings.push_back("The power-law model cannot be fitted: every failure is at the end of observation, "
                                   "so beta has no finite estimate.");
        }
        const double lam_hat = total_f / sum_pow(beta_hat) * std::pow(t_max_all, -beta_hat);

        // Laplace trend test. A system observed up to its last failure (no later end-of-test record)
        // is failure-truncated: that failure defines the end and does not count as an event.
        double lap_num = 0.0;
        double lap_den_sum = 0.0;
        std::map<std::string, bool> has_end_record;
        for (const auto& rec : recs) {
            if (!rec.ev && rec.t == sys_end[rec.sys]) has_end_record[rec.sys] = true;
        }
        std::map<std::string, bool> last_dropped;
        for (const auto& rec : recs) {
            if (!rec.ev) continue;
            const double T_s = sys_end[rec.sys];
            if (rec.t == T_s && !has_end_record.contains(rec.sys) && !last_dropped[rec.sys]) {
                last_dropped[rec.sys] = true;
                continue;
            }
            lap_num += rec.t - 0.5 * T_s;
            lap_den_sum += (T_s * T_s) / 12.0;
        }
        const double laplace_u = (lap_den_sum > 0.0) ? (lap_num / std::sqrt(lap_den_sum)) : kNaN;
        const double laplace_p = std::isnan(laplace_u) ? kNaN : 2.0 * st::math::normal_sf(std::abs(laplace_u));

        out.procedure_id = "REPAIRABLE_TIME";
        out.title = "Repairable Systems Analysis (Exact Times)";
        out.scalars["beta"] = beta_hat;
        out.scalars["lambda"] = lam_hat;
        out.scalars["final_mcf"] = mcf;
        out.scalars["laplace_u"] = laplace_u;
        out.scalars["laplace_p"] = laplace_p;
        out.scalars["n_systems"] = static_cast<double>(sys_end.size());
        out.scalars["total_failures"] = total_f;
        out.analysis_summary = "Crow-AMSAA MLE (" + std::to_string(sys_end.size()) +
            " system(s), " + std::to_string(fail_times.size()) + " failures): beta = " +
            fmt_num(beta_hat) + ", lambda = " + fmt_num(lam_hat) +
            ", Laplace U = " + fmt_num(laplace_u) + " (p = " + fmt_num(laplace_p) + ")." +
            (c_col ? " " + censor_coding_note(req) : "");

        if (req.output_enabled("parameters")) {
            TableOutput pt;
            pt.key = "parameters";
            pt.title = "Crow-AMSAA Power-Law & Laplace Trend Test";
            pt.headers = {"Parameter", "Estimate"};
            pt.rows = {
                {cell_str("Systems"), cell_int(static_cast<int64_t>(sys_end.size()))},
                {cell_str("Total Failures"), cell_int(static_cast<int64_t>(fail_times.size()))},
                {cell_str("Crow-AMSAA Shape (beta)"), cell_num(beta_hat)},
                {cell_str("Crow-AMSAA Scale (lambda)"), cell_num(lam_hat)},
                {cell_str("Final MCF"), cell_num(mcf)},
                {cell_str("Laplace Trend Statistic U"), cell_num(laplace_u)},
                {cell_str("Laplace p-value (two-sided)"), cell_num(laplace_p)}
            };
            out.tables.push_back(std::move(pt));
        }
        if (req.output_enabled("mcf_table")) out.tables.push_back(std::move(mcf_tbl));
        if (req.output_enabled("mcf_plot")) {
            PlotSpec p;
            p.key = "mcf_plot";
            p.title = "Mean Cumulative Function (MCF)";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = "Cumulative Failures per System";
            PlotSeries s1{"MCF", PlotKind::Line, px, py};
            s1.lower = plo; s1.upper = phi;
            s1.show_line = true; s1.show_markers = true; s1.color = "#2563EB";
            std::vector<double> fx, fy;
            for (int k = 0; k <= 50; ++k) {
                const double tv = t_max_all * static_cast<double>(k) / 50.0;
                fx.push_back(tv);
                fy.push_back(lam_hat * std::pow(tv, beta_hat));
            }
            PlotSeries s2{"Crow-AMSAA Fit", PlotKind::Line, fx, fy};
            s2.show_line = true; s2.show_markers = false; s2.line_style = "dash"; s2.color = "#DC2626";
            p.series.push_back(std::move(s1));
            if (!std::isnan(beta_hat)) p.series.push_back(std::move(s2));
            out.plots.push_back(std::move(p));
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// 13. RELDEMO — Reliability Demonstration Test Plan
// -----------------------------------------------------------------------------
class RelDemoProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "RELDEMO",
            "Reliability Demonstration Test Plan",
            "Describe/Reliability/Reliability Demonstration Test Plan",
            "Describe",
            "Designs binomial and Weibull reliability demonstration test plans computing "
            "required sample size or test duration for target reliability and confidence.",
            "Reliability DemonstrationTest Plan.md",
            {"reliability", "demonstration", "test-plan", "binomial", "weibull", "sample-size"},
            {"DEMO_PLAN"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {};
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Distribution", "Test Plan Type", OptionKind::Enum, "Binomial", 0.0, 0.0, false,
             {"Binomial", "Weibull"}, "Underlying reliability model"},
            {"Reliability", "Target Reliability R (0-1)", OptionKind::Double, 0.90, 0.01, 0.9999, true, {},
             "Minimum reliability to demonstrate at MissionTime"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "One-sided demonstration confidence level"},
            {"AllowedFailures", "Max Allowed Failures (c)", OptionKind::Int, 0, 0.0, 20.0, true, {},
             "Acceptance number of failures"},
            {"WeibullShape", "Weibull Shape (beta)", OptionKind::Double, 1.5, 0.1, 20.0, true, {},
             "Assumed Weibull shape parameter"},
            {"MissionTime", "Mission Time (t0)", OptionKind::Double, 1000.0, 1e-6, 1e12, true, {},
             "Target mission duration"},
            {"TestTime", "Test Duration (t_test)", OptionKind::Double, 1000.0, 0.0, 1e12, true, {},
             "Planned test duration per unit (Weibull plans; computed when a sample size is given)"},
            {"SampleSize", "Given Sample Size (0 = solve)", OptionKind::Int, 0, 0.0, 100000.0, true, {},
             "If > 0: Weibull plans solve for the test duration, binomial plans show the confidence reached"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"plan", "Reliability Demonstration Plan", OutputKind::Table, true, {}},
            {"alternatives", "Alternative Plans (c = 0..4)", OutputKind::Table, true, {}},
            {"oc_plot", "Operating Characteristic (OC) Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        (void)databook;
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const std::string dist = to_lower_copy(req.option_str("Distribution", "Binomial"));
        const bool is_weibull = (dist == "weibull");
        const double R = req.option_double("Reliability", 0.90);
        const double conf_pct = get_confidence_pct(req);
        const double conf = conf_pct / 100.0;
        const double alpha = 1.0 - conf;
        const int c = req.option_int("AllowedFailures", 0);
        const double beta = req.option_double("WeibullShape", 1.5);
        const double t0 = req.option_double("MissionTime", 1000.0);
        double t_test = req.option_double("TestTime", 1000.0);
        const int given_n = req.option_int("SampleSize", 0);
        if (!(R > 0.0 && R < 1.0)) return invalid_arg("Target reliability must lie between 0 and 1");
        if (c < 0) return invalid_arg("The number of allowed failures cannot be negative");
        if (is_weibull && !(beta > 0.0 && t0 > 0.0)) return invalid_arg("Weibull shape and mission time must be positive");
        if (given_n > 0 && given_n <= c) {
            return invalid_arg("With " + std::to_string(given_n) + " unit(s) and " + std::to_string(c) +
                               " allowed failures the test is always passed. The sample size must exceed the allowed failures.");
        }
        if (is_weibull && given_n <= 0 && !(t_test > 0.0)) {
            return invalid_arg("Enter a test duration, or a sample size from which the duration can be computed");
        }

        // P(at most c_val failures among n units)
        const auto pass_prob = [](int c_val, double n, double p_fail) {
            if (p_fail <= 0.0) return 1.0;
            if (p_fail >= 1.0) return 0.0;
            return st::math::beta_sf(p_fail, static_cast<double>(c_val) + 1.0, n - static_cast<double>(c_val));
        };
        // Smallest n with P(at most c_val failures) <= alpha; 0 when that needs more than kMaxUnits.
        // log_surv is ln(1 - p), kept as a logarithm so that very short tests do not lose precision.
        constexpr double kMaxUnits = 1e7;
        const auto solve_n = [&](int c_val, double log_surv) -> int {
            const double p_fail = -std::expm1(log_surv);
            const auto enough = [&](double n) {
                const double lhs = c_val == 0 ? std::exp(n * log_surv) : pass_prob(c_val, n, p_fail);
                return lhs <= alpha * (1.0 + 1e-10);
            };
            double lo = static_cast<double>(c_val), hi = lo + 1.0;  // lo is never enough
            while (!enough(hi)) {
                lo = hi;
                hi *= 2.0;
                if (lo > kMaxUnits) return 0;
            }
            while (hi - lo > 1.0) {
                const double mid = std::floor(0.5 * (lo + hi));
                (enough(mid) ? hi : lo) = mid;
            }
            return hi > kMaxUnits ? 0 : static_cast<int>(hi);
        };

        ProcedureOutput out;
        int n_req = given_n;
        if (is_weibull && given_n > 0) {
            // Failure probability per unit at which exactly alpha of the tests pass, then its duration
            const double nd = static_cast<double>(given_n), cd = static_cast<double>(c);
            const double p_need = st::math::beta_quantile(conf, cd + 1.0, nd - cd);
            t_test = t0 * std::pow(std::log1p(-p_need) / std::log(R), 1.0 / beta);
        }
        const double accel = is_weibull ? std::pow(t_test / t0, beta) : 1.0;
        const double log_surv = accel * std::log(R);
        if (given_n <= 0) {
            n_req = solve_n(c, log_surv);
            if (n_req == 0) {
                return invalid_arg("This plan needs more than 10 million units. Use a longer test or a lower reliability target.");
            }
        }

        const double p_test = -std::expm1(log_surv);
        const double achieved_conf = 1.0 - pass_prob(c, static_cast<double>(n_req), p_test);
        if (achieved_conf < conf - 1e-9) {
            out.warnings.push_back("With " + std::to_string(n_req) + " units the plan reaches only " +
                                   fmt_num(achieved_conf * 100.0) + "% confidence, below the requested " + fmt_num(conf_pct) +
                                   "%. " + std::to_string(solve_n(c, log_surv)) + " units are needed.");
        }

        out.procedure_id = "RELDEMO";
        out.title = "Reliability Demonstration Test Plan (" + std::string(is_weibull ? "Weibull" : "Binomial") + ")";
        out.scalars["sample_size"] = static_cast<double>(n_req);
        if (is_weibull) out.scalars["test_time"] = t_test;
        out.scalars["allowed_failures"] = static_cast<double>(c);
        out.scalars["achieved_confidence"] = achieved_conf * 100.0;
        out.scalars["target_reliability"] = R;
        out.analysis_summary = std::string(is_weibull ? "Weibull" : "Binomial") +
            " demonstration plan (R=" + fmt_num(R) + ", C=" + fmt_num(conf_pct) +
            "%, c=" + std::to_string(c) + "): n = " + std::to_string(n_req) +
            (is_weibull ? (", test time = " + fmt_num(t_test)) : "") +
            ", achieved confidence = " + fmt_num(achieved_conf * 100.0) + "%.";

        if (req.output_enabled("plan")) {
            TableOutput pt;
            pt.key = "plan";
            pt.title = "Recommended Test Plan";
            pt.headers = {"Parameter", "Value"};
            pt.rows = {
                {cell_str("Model"), cell_str(is_weibull ? "Weibull" : "Binomial")},
                {cell_str("Target Reliability R"), cell_num(R)},
                {cell_str("Requested Confidence (%)"), cell_num(conf_pct)},
                {cell_str("Allowed Failures (c)"), cell_int(c)},
                {cell_str(given_n > 0 ? "Given Sample Size (n)" : "Required Sample Size (n)"), cell_int(n_req)},
                {cell_str("Achieved Confidence (%)"), cell_num(achieved_conf * 100.0)}
            };
            if (is_weibull) {
                pt.rows.push_back({cell_str("Weibull Shape (beta)"), cell_num(beta)});
                pt.rows.push_back({cell_str("Mission Time (t0)"), cell_num(t0)});
                pt.rows.push_back({cell_str("Test Duration (t_test)"), cell_num(t_test)});
                pt.rows.push_back({cell_str("Time Acceleration Factor"), cell_num(accel)});
                pt.rows.push_back({cell_str("Total Unit-Time"), cell_num(t_test * static_cast<double>(n_req))});
            }
            out.tables.push_back(std::move(pt));
        }

        if (req.output_enabled("alternatives")) {
            TableOutput at;
            at.key = "alternatives";
            at.title = "Alternative Test Plans by Allowed Failures (c)";
            at.headers = {"Allowed Failures (c)", "Sample Size (n)", "Test Time", "Achieved Conf (%)"};
            for (int ca = 0; ca <= 4; ++ca) {
                const int na = solve_n(ca, log_surv);
                const double ac = na > 0 ? 1.0 - pass_prob(ca, static_cast<double>(na), p_test) : kNaN;
                at.rows.push_back({cell_int(ca), na > 0 ? cell_int(na) : cell_num(kNaN),
                                   is_weibull ? cell_num(t_test) : cell_num(kNaN), cell_num(ac * 100.0)});
            }
            out.tables.push_back(std::move(at));
        }

        if (req.output_enabled("oc_plot")) {
            std::vector<double> rx, py;
            for (int k = 0; k <= 50; ++k) {
                const double r_true = 0.50 + 0.499 * static_cast<double>(k) / 50.0;
                const double pf = -std::expm1(accel * std::log(r_true));
                rx.push_back(r_true);
                py.push_back(pass_prob(c, static_cast<double>(n_req), pf));
            }
            PlotSpec p;
            p.key = "oc_plot";
            p.title = "Operating Characteristic (OC) Curve";
            p.kind = PlotKind::Line;
            p.x_label = "True Reliability R";
            p.y_label = "Probability of Passing Test";
            p.has_y_bounds = true; p.y_min = 0.0; p.y_max = 1.0;
            PlotSeries s{"P(Pass | R)", PlotKind::Line, rx, py};
            s.show_line = true; s.show_markers = false; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            p.ref_lines.push_back({false, R, "Target R", "#DC2626", "dash"});
            p.ref_lines.push_back({true, alpha, "Consumer Risk", "#64748B", "dot"});
            out.plots.push_back(std::move(p));
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// 14. STABILITY — ICH Q1A / Q1E Shelf-Life Stability Study
// -----------------------------------------------------------------------------
class StabilityProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "STABILITY",
            "Stability Study",
            "Describe/Reliability/Stability Study",
            "Describe",
            "Computes ICH Q1A/Q1E shelf-life stability regression with batch poolability "
            "F-tests and 95% one-sided confidence bound intersection with spec limits.",
            "Stability Study.md",
            {"stability", "shelf-life", "ich-q1a", "pharma", "poolability"},
            {"SHELF_LIFE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Response", "Assay / Response (Y)", InputKind::NumericColumn, true, "Measured quality attribute"},
            {"Time", "Storage Time (X)", InputKind::NumericColumn, true, "Storage time (e.g. months)"},
            {"Batch", "Batch ID (optional)", InputKind::AnyColumn, false, "Optional batch grouping column"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"LowerSpec", "Lower Specification Limit (LSL)", OptionKind::Double, 90.0, 0.0, 0.0, false, {},
             "Lower spec limit"},
            {"UpperSpec", "Upper Specification Limit (USL)", OptionKind::Double, 110.0, 0.0, 0.0, false, {},
             "Upper spec limit"},
            {"UseLower", "Check Lower Spec", OptionKind::Bool, true, 0.0, 0.0, false, {},
             "Determine shelf life against LSL"},
            {"UseUpper", "Check Upper Spec", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Determine shelf life against USL"},
            {"Confidence", "One-Sided Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for one-sided bound (ICH standard = 95%)"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Shelf-Life & Poolability Summary", OutputKind::Table, true, {}},
            {"batches", "Batch Regression Parameters", OutputKind::Table, true, {}},
            {"stability_plot", "Stability Regression & Confidence Bounds", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto y_res = required_column(databook, req, "Response");
        if (!y_res) return y_res.error();
        const auto t_res = required_column(databook, req, "Time");
        if (!t_res) return t_res.error();
        const auto b_res = optional_column(databook, req, "Batch");
        if (!b_res) return b_res.error();
        const auto *y_col = *y_res, *t_col = *t_res, *b_col = *b_res;

        struct Obs { double t; double y; };
        // One regression line with what its confidence limits need: s, df, 1/n + (t - tbar)^2 / sxx
        struct Line {
            std::string name;
            double a{0.0}, b{0.0};
            double s{0.0}, df{0.0}, n{0.0}, t_bar{0.0}, sxx{0.0};
            double shelf{kNaN};
        };
        const auto fit_line = [](const std::string& name, const std::vector<Obs>& v) {
            Line ln;
            ln.name = name;
            ln.n = static_cast<double>(v.size());
            double y_bar = 0.0, sxy = 0.0;
            for (const auto& o : v) { ln.t_bar += o.t / ln.n; y_bar += o.y / ln.n; }
            for (const auto& o : v) {
                ln.sxx += (o.t - ln.t_bar) * (o.t - ln.t_bar);
                sxy += (o.t - ln.t_bar) * (o.y - y_bar);
            }
            if (ln.sxx <= 1e-20 * ln.n * ln.t_bar * ln.t_bar) ln.sxx = 0.0;
            ln.b = (ln.sxx > 0.0) ? sxy / ln.sxx : kNaN;
            ln.a = (ln.sxx > 0.0) ? y_bar - ln.b * ln.t_bar : y_bar;
            return ln;
        };
        const auto sse_of = [](const Line& ln, const std::vector<Obs>& v) {
            double sse = 0.0;
            for (const auto& o : v) sse += std::pow(o.y - (ln.a + (ln.sxx > 0.0 ? ln.b * o.t : 0.0)), 2);
            return sse;
        };

        ProcedureOutput out;
        std::vector<Obs> obs;
        std::map<std::string, std::vector<Obs>> batch_map;
        size_t n_no_batch = 0;
        const size_t nrows = std::min(y_col->size(), t_col->size());
        for (size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double y = y_col->as_double(r);
            const double t = t_col->as_double(r);
            if (!st::core::is_finite_data(y) || !st::core::is_finite_data(t)) continue;
            if (b_col && (r >= b_col->size() || b_col->is_missing(r))) {
                ++n_no_batch;
                continue;
            }
            batch_map[b_col ? b_col->as_string(r) : "Batch 1"].push_back({t, y});
            obs.push_back({t, y});
        }
        if (n_no_batch > 0) out.warnings.push_back(std::to_string(n_no_batch) + " row(s) without a batch ID were left out.");
        const size_t n = obs.size();
        const size_t n_batches = batch_map.size();
        if (n < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "STABILITY requires at least 3 observations");
        }

        const bool use_lsl = req.option_bool("UseLower", true);
        const bool use_usl = req.option_bool("UseUpper", false);
        const double lsl = req.option_double("LowerSpec", 90.0);
        const double usl = req.option_double("UpperSpec", 110.0);
        if (!use_lsl && !use_usl) return invalid_arg("Select the lower limit, the upper limit or both");
        if (use_lsl && use_usl && !(lsl < usl)) return invalid_arg("The lower limit must be below the upper limit");
        const double conf_pct = get_confidence_pct(req);
        const double conf_one = conf_pct / 100.0;

        const auto margin = [&](const Line& ln, double tv) {
            return st::math::t_quantile(conf_one, ln.df) * ln.s *
                   std::sqrt(1.0 / ln.n + (tv - ln.t_bar) * (tv - ln.t_bar) / ln.sxx);
        };
        // First time t >= 0 at which the one-sided confidence limit reaches the spec limit (NaN = never)
        const auto find_crossing = [&](const Line& ln, double spec, bool lower_bound) -> double {
            const auto slack = [&](double tv) {
                const double yhat = ln.a + ln.b * tv;
                return lower_bound ? (yhat - margin(ln, tv) - spec) : (spec - (yhat + margin(ln, tv)));
            };
            if (slack(0.0) <= 0.0) return 0.0;
            double hi = std::max(std::abs(ln.t_bar), std::sqrt(ln.sxx / ln.n));
            for (int k = 0; k < 40 && slack(hi) > 0.0; ++k) hi *= 2.0;
            if (slack(hi) > 0.0) return kNaN;
            double lo = 0.0;
            for (int iter = 0; iter < 200 && hi - lo > 1e-13 * hi; ++iter) {
                const double mid = 0.5 * (lo + hi);
                (slack(mid) > 0.0 ? lo : hi) = mid;
            }
            return 0.5 * (lo + hi);
        };
        const auto shelf_of = [&](const Line& ln) {
            const double lo = use_lsl ? find_crossing(ln, lsl, true) : kNaN;
            const double up = use_usl ? find_crossing(ln, usl, false) : kNaN;
            return std::fmin(lo, up);  // ignores NaN
        };

        // Pooled model (common intercept & slope)
        Line pooled = fit_line("All batches", obs);
        if (pooled.sxx == 0.0) return invalid_arg("All readings are at the same storage time, so no slope can be estimated");
        double sum_y2 = 0.0;
        for (const auto& o : obs) sum_y2 += o.y * o.y;
        const double floor = 1e-26 * sum_y2;
        const double sse_pool = sse_of(pooled, obs);
        pooled.df = static_cast<double>(n - 2);
        pooled.s = std::sqrt(sse_pool / pooled.df);

        // Separate lines (full model) and lines with a common slope (parallel model)
        std::vector<Line> own;
        double sse_full = 0.0, sxx_w = 0.0, sxy_w = 0.0, n_slopes = 0.0;
        for (const auto& [bname, v] : batch_map) {
            Line ln = fit_line(bname, v);
            const double sse_b = sse_of(ln, v);
            ln.df = ln.n - (ln.sxx > 0.0 ? 2.0 : 1.0);
            ln.s = ln.df > 0.0 ? std::sqrt(sse_b / ln.df) : kNaN;
            sse_full += sse_b;
            if (ln.sxx > 0.0) {
                n_slopes += 1.0;
                sxx_w += ln.sxx;
                sxy_w += ln.b * ln.sxx;
            }
            own.push_back(std::move(ln));
        }
        const double nb = static_cast<double>(n_batches);
        const double df_full = static_cast<double>(n) - nb - n_slopes;
        const double df_par = static_cast<double>(n) - nb - 1.0;
        std::vector<Line> parallel = own;
        double sse_par = 0.0;
        for (auto& ln : parallel) {
            const double y_bar = ln.a + (ln.sxx > 0.0 ? ln.b * ln.t_bar : 0.0);
            ln.b = sxy_w / sxx_w;  // sxx_w = 0 (no batch with two times) leaves NaN and is not selected
            ln.a = y_bar - ln.b * ln.t_bar;
            ln.sxx = sxx_w;
            sse_par += sse_of(ln, batch_map[ln.name]);
        }

        // ICH Q1E: slopes, then intercepts, are pooled when their tests are not significant at 0.25
        double p_slopes = kNaN, p_int = kNaN;
        std::vector<Line> lines = {pooled};
        std::string chosen_model = "Pooled (Common Intercept & Slope)";
        if (n_batches > 1) {
            p_slopes = f_test_p(sse_par - sse_full, n_slopes - 1.0, sse_full, df_full, floor);
            p_int = f_test_p(sse_pool - sse_par, nb - 1.0, sse_par, df_par, floor);
            const bool can_parallel = sxx_w > 0.0 && df_par > 0.0;
            if (p_slopes < 0.25) {
                chosen_model = "Separate Slopes & Intercepts (Worst-Case Batch)";
                lines = own;
                for (auto& ln : lines) {
                    ln.df = df_full;
                    ln.s = std::sqrt(sse_full / df_full);
                }
                const auto dropped = std::erase_if(lines, [](const Line& ln) { return ln.sxx == 0.0; });
                if (dropped > 0) {
                    out.warnings.push_back(std::to_string(dropped) + " batch(es) with readings at a single time have no line "
                                           "of their own and are not covered by the shelf life.");
                }
            } else if (can_parallel && p_int < 0.25) {
                chosen_model = "Common Slope, Separate Intercepts";
                lines = parallel;
                for (auto& ln : lines) {
                    ln.df = df_par;
                    ln.s = std::sqrt(sse_par / df_par);
                }
            }
            if (df_full <= 0.0 || n_slopes < 2.0) {
                out.warnings.push_back("There are too few readings per batch to test whether the slopes are equal; equal slopes were assumed.");
            }
            if (!can_parallel) {
                out.warnings.push_back("There are too few readings to test whether the batches differ; all batches were pooled.");
            }
        }

        const Line* worst = &lines.front();
        for (auto& ln : lines) {
            ln.shelf = shelf_of(ln);
            if (ln.shelf < worst->shelf || (std::isnan(worst->shelf) && !std::isnan(ln.shelf))) worst = &ln;
        }
        const double shelf_life = worst->shelf;
        if (std::isnan(shelf_life)) {
            out.warnings.push_back("The confidence limit never reaches the specification limit, so no shelf life can be stated.");
        } else if (shelf_life == 0.0) {
            out.warnings.push_back("The confidence limit is already outside the specification at time 0.");
        }
        double t_obs_max = obs.front().t;
        for (const auto& o : obs) t_obs_max = std::max(t_obs_max, o.t);
        if (shelf_life > t_obs_max) {
            out.warnings.push_back("The shelf life lies beyond the last storage time (" + fmt_num(t_obs_max) + "); it is an extrapolation.");
        }

        TableOutput batch_tbl;
        batch_tbl.key = "batches";
        batch_tbl.title = "Per-Batch Regression & Shelf Life under the Selected Model";
        batch_tbl.headers = {"Batch", "n", "Intercept", "Slope", "RMSE", "Shelf Life"};
        for (const auto& ln : own) {
            double sl = lines.size() == 1 && lines.front().name == pooled.name ? pooled.shelf : kNaN;
            for (const auto& m : lines) {
                if (m.name == ln.name || m.name == pooled.name) sl = m.shelf;
            }
            batch_tbl.rows.push_back({cell_str(ln.name), cell_int(static_cast<int64_t>(ln.n)),
                                      cell_num(ln.sxx > 0.0 ? ln.a : kNaN), cell_num(ln.b), cell_num(ln.s), cell_num(sl)});
        }

        const double a_pool = pooled.a, b_pool = pooled.b, rmse_pool = pooled.s;
        out.procedure_id = "STABILITY";
        out.title = "ICH Q1A/Q1E Stability Study";
        out.scalars["shelf_life"] = shelf_life;
        out.scalars["intercept"] = a_pool;
        out.scalars["slope"] = b_pool;
        out.scalars["rmse"] = rmse_pool;
        out.scalars["p_equal_slopes"] = p_slopes;
        out.scalars["p_equal_intercepts"] = p_int;
        out.analysis_summary = chosen_model + ": pooled slope = " + fmt_num(b_pool) +
            ", intercept = " + fmt_num(a_pool) +
            (std::isnan(shelf_life) ? std::string(", shelf life not available (the limit is not reached).")
                                    : ", estimated shelf life = " + fmt_num(shelf_life) +
                                          (lines.size() > 1 ? " (batch " + worst->name + ")." : "."));

        if (req.output_enabled("summary")) {
            TableOutput stbl;
            stbl.key = "summary";
            stbl.title = "Shelf-Life & Poolability Summary";
            stbl.headers = {"Metric", "Value"};
            stbl.rows = {
                {cell_str("Selected Model (ICH Q1E alpha=0.25)"), cell_str(chosen_model)},
                {cell_str("Observations"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Batches"), cell_int(static_cast<int64_t>(n_batches))},
                {cell_str("Pooled Intercept"), cell_num(a_pool)},
                {cell_str("Pooled Slope"), cell_num(b_pool)},
                {cell_str("Pooled RMSE"), cell_num(rmse_pool)},
                {cell_str("p-value (Equal Slopes)"), cell_num(p_slopes)},
                {cell_str("p-value (Equal Intercepts)"), cell_num(p_int)},
                {cell_str("Estimated Shelf Life"), cell_num(shelf_life)}
            };
            out.tables.push_back(std::move(stbl));
        }
        if (req.output_enabled("batches")) out.tables.push_back(std::move(batch_tbl));
        if (req.output_enabled("stability_plot")) {
            PlotSpec p;
            p.key = "stability_plot";
            p.title = "Stability Regression & " + fmt_num(conf_pct, 4) + "% One-Sided Bound";
            p.kind = PlotKind::Scatter;
            p.x_label = t_col->name;
            p.y_label = y_col->name;
            std::vector<double> ox(n), oy(n);
            double t_max = 0.0;
            for (size_t i = 0; i < n; ++i) { ox[i] = obs[i].t; oy[i] = obs[i].y; t_max = std::max(t_max, obs[i].t); }
            PlotSeries pts{"Data", PlotKind::Scatter, ox, oy};
            pts.show_markers = true; pts.show_line = false; pts.color = "#2563EB";
            p.series.push_back(std::move(pts));

            const double g_end = std::isfinite(shelf_life) ? std::max(t_max * 1.15, shelf_life * 1.1) : t_max * 1.25;
            static const std::vector<std::string> kColors = {"#DC2626", "#16A34A", "#F59E0B", "#7C3AED", "#0891B2", "#64748B"};
            size_t color = 0;
            for (const auto& ln : lines) {
                std::vector<double> gx, gy, glo, ghi;
                for (int k = 0; k <= 60; ++k) {
                    const double tv = g_end * static_cast<double>(k) / 60.0;
                    const double yh = ln.a + ln.b * tv;
                    gx.push_back(tv); gy.push_back(yh);
                    glo.push_back(yh - margin(ln, tv)); ghi.push_back(yh + margin(ln, tv));
                }
                PlotSeries fit{lines.size() == 1 ? std::string("Fitted Line") : ln.name, PlotKind::Line, gx, gy};
                if (&ln == worst) { fit.lower = glo; fit.upper = ghi; }  // the line that sets the shelf life
                fit.show_line = true; fit.show_markers = false; fit.color = kColors[color++ % kColors.size()];
                p.series.push_back(std::move(fit));
            }
            if (use_lsl) p.ref_lines.push_back({true, lsl, "LSL", "#B91C1C", "dash"});
            if (use_usl) p.ref_lines.push_back({true, usl, "USL", "#B91C1C", "dash"});
            if (std::isfinite(shelf_life)) p.ref_lines.push_back({false, shelf_life, "Shelf Life", "#16A34A", "dot"});
            out.plots.push_back(std::move(p));
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// 15. POINTPROC — 1D Poisson Point Process Analysis
// -----------------------------------------------------------------------------
class PointProcProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "POINTPROC",
            "Point Processes (One Dimensional)",
            "Describe/Reliability/Point Processes (One Dimensional)",
            "Describe",
            "Analyzes a 1D point process: homogeneous intensity, inter-arrival statistics, "
            "Laplace trend test (HPP vs NHPP), and cumulative event count plot.",
            "Point Processes (One Dimensional).md",
            {"point-process", "poisson", "inter-arrival", "laplace-trend", "intensity"},
            {"POISSON_PROCESS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Time", "Event Times", InputKind::NumericColumn, true, "Ordered or unordered event occurrence times"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"EndTime", "Observation End Time (0 = max event)", OptionKind::Double, 0.0, 0.0, 0.0, false, {},
             "End of observation window [0, T]"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Point Process Summary", OutputKind::Table, true, {}},
            {"cumulative_plot", "Cumulative Events N(t)", OutputKind::Plot, true, {}},
            {"interarrival_plot", "Inter-Arrival Times", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto t_res = required_column(databook, req, "Time");
        if (!t_res) return t_res.error();
        const std::string col_name = (*t_res)->name;
        std::vector<double> t = extract_numeric_col(**t_res, req);
        if (t.size() < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "POINTPROC requires at least 3 event times");
        }
        std::sort(t.begin(), t.end());
        const size_t n = t.size();
        const double t_start = std::min(0.0, t.front());
        double t_end = req.option_double("EndTime", 0.0);
        const bool time_trunc = t_end != 0.0;
        if (time_trunc && t_end < t.back()) {
            return invalid_arg("The observation end time " + fmt_num(t_end, 6) + " is before the last event (" +
                               fmt_num(t.back(), 6) + ")");
        }
        if (!time_trunc) t_end = t.back();
        const double span = t_end - t_start;
        if (!(span > 0.0)) return invalid_arg("All events are at the same time");
        const double rate = static_cast<double>(n) / span;

        std::vector<double> gaps;
        gaps.reserve(n - 1);
        for (size_t i = 1; i < n; ++i) {
            gaps.push_back(t[i] - t[i - 1]);
        }
        const auto gap_stats = st::math::compute_summary_stats(gaps);

        // Laplace trend test: U = (mean(t_i) - T/2) / (T / sqrt(12*n))
        // Without an end time the last event ends the observation and is omitted (n-1).
        const size_t m_lap = time_trunc ? n : (n - 1);
        double sum_t = 0.0;
        for (size_t i = 0; i < m_lap; ++i) sum_t += (t[i] - t_start);
        const double lap_u = (m_lap > 0)
            ? ((sum_t / static_cast<double>(m_lap) - 0.5 * span) / (span / std::sqrt(12.0 * static_cast<double>(m_lap))))
            : 0.0;
        const double lap_p = 2.0 * st::math::normal_sf(std::abs(lap_u));

        // Exponential gaps with a mean estimated from the same gaps (Lilliefors situation): the
        // Kolmogorov-Smirnov distribution does not depend on the mean, so it is simulated.
        const auto ks_exponential = [](std::vector<double>& v) {
            std::sort(v.begin(), v.end());
            const double m = static_cast<double>(v.size());
            const double mean = std::accumulate(v.begin(), v.end(), 0.0) / m;
            double d = 0.0;
            for (size_t i = 0; i < v.size(); ++i) {
                const double f0 = -std::expm1(-v[i] / mean);
                d = std::max({d, static_cast<double>(i + 1) / m - f0, f0 - static_cast<double>(i) / m});
            }
            return d;
        };
        double ks_exp = kNaN, ks_p = kNaN;
        size_t n_sim = 0;
        if (gap_stats.mean > 0.0) {
            std::vector<double> work = gaps;
            ks_exp = ks_exponential(work);
            n_sim = std::clamp<size_t>(5000000 / gaps.size(), 500, 10000);
            st::math::StatRng rng(20240229ULL);
            size_t n_ge = 0;
            for (size_t s = 0; s < n_sim; ++s) {
                if (s % 64 == 0) job.throw_if_cancelled();
                for (double& g : work) g = rng.exponential(1.0);
                if (ks_exponential(work) >= ks_exp) ++n_ge;
            }
            ks_p = (static_cast<double>(n_ge) + 1.0) / (static_cast<double>(n_sim) + 1.0);
        }

        ProcedureOutput out;
        out.procedure_id = "POINTPROC";
        out.title = "1D Poisson Point Process Analysis: " + col_name;
        out.scalars["n_events"] = static_cast<double>(n);
        out.scalars["rate"] = rate;
        out.scalars["mean_interarrival"] = gap_stats.mean;
        out.scalars["laplace_u"] = lap_u;
        out.scalars["laplace_p"] = lap_p;
        out.scalars["ks_exp_stat"] = ks_exp;
        out.scalars["ks_exp_p"] = ks_p;
        out.analysis_summary = "1D point process (n=" + std::to_string(n) + ", T=" + fmt_num(span) +
            "): rate = " + fmt_num(rate) + ", mean gap = " + fmt_num(gap_stats.mean) +
            ", Laplace U = " + fmt_num(lap_u) + " (p = " + fmt_num(lap_p) + ").";

        if (req.output_enabled("summary")) {
            TableOutput stbl;
            stbl.key = "summary";
            stbl.title = "Homogeneous vs. Inhomogeneous Poisson Process Summary";
            stbl.headers = {"Metric", "Value"};
            stbl.rows = {
                {cell_str("Events (n)"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Observation Window"), cell_num(span)},
                {cell_str("Estimated Intensity (lambda)"), cell_num(rate)},
                {cell_str("Mean Inter-Arrival Time"), cell_num(gap_stats.mean)},
                {cell_str("Std. Dev. Inter-Arrival"), cell_num(gap_stats.stddev)},
                {cell_str("Min Inter-Arrival"), cell_num(gap_stats.minimum)},
                {cell_str("Max Inter-Arrival"), cell_num(gap_stats.maximum)},
                {cell_str("Laplace Trend Statistic U"), cell_num(lap_u)},
                {cell_str("Laplace Trend p-value"), cell_num(lap_p)},
                {cell_str("Exponential KS Stat (gaps)"), cell_num(ks_exp)},
                {cell_str("Exponential KS p-value"), cell_num(ks_p)}
            };
            if (n_sim > 0) {
                stbl.footnotes.push_back("The KS p-value allows for the estimated mean (Lilliefors test); it is simulated from " +
                                         std::to_string(n_sim) + " samples with a fixed seed.");
            }
            out.tables.push_back(std::move(stbl));
        }

        if (req.output_enabled("cumulative_plot")) {
            std::vector<double> cx = {t_start}, cy = {0.0};
            for (size_t i = 0; i < n; ++i) {
                cx.push_back(t[i]); cy.push_back(static_cast<double>(i + 1));
            }
            PlotSpec p;
            p.key = "cumulative_plot";
            p.title = "Cumulative Event Count N(t) vs. Homogeneous Expectation";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = "Cumulative Events N(t)";
            PlotSeries s1{"Observed N(t)", PlotKind::Line, cx, cy};
            s1.show_line = true; s1.show_markers = true; s1.color = "#2563EB";
            PlotSeries s2{"Expected (HPP)", PlotKind::Line, {t_start, t_end}, {0.0, rate * span}};
            s2.show_line = true; s2.show_markers = false; s2.line_style = "dash"; s2.color = "#DC2626";
            p.series.push_back(std::move(s1));
            p.series.push_back(std::move(s2));
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("interarrival_plot")) {
            PlotSpec p;
            p.key = "interarrival_plot";
            p.title = "Inter-Arrival Times";
            p.kind = PlotKind::Line;
            p.x_label = "Interval Index";
            p.y_label = "Inter-Arrival Time";
            PlotSeries s{"Gap", PlotKind::Line, index_seq(gaps.size()), gaps};
            s.show_line = true; s.show_markers = true; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            p.ref_lines.push_back({true, gap_stats.mean, "Mean Gap", "#DC2626", "dash"});
            out.plots.push_back(std::move(p));
        }
        return out;
    }
};

}  // namespace

void register_forecast_life_rel(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<RepairableIntProcedure>());
    registry.register_procedure(std::make_shared<RepairableTimeProcedure>());
    registry.register_procedure(std::make_shared<RelDemoProcedure>());
    registry.register_procedure(std::make_shared<StabilityProcedure>());
    registry.register_procedure(std::make_shared<PointProcProcedure>());
}

}  // namespace st::proc::fl_detail
