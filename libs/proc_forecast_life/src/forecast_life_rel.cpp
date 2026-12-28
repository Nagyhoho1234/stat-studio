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
        const auto* u_col = databook.resolve_column(req.input_str("Upper"));
        const auto* f_col = databook.resolve_column(req.input_str("Failures"));
        if (!u_col || !f_col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Upper and Failures columns are required");
        }
        const std::string n_name = req.input_str("Units");
        const st::model::Column* n_col = n_name.empty() ? nullptr : databook.resolve_column(n_name);

        struct IntervalRow { double lo; double hi; double failures; double units; };
        std::vector<IntervalRow> rows;
        const size_t nrows = std::min(u_col->size(), f_col->size());
        double prev = 0.0;
        for (size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double hi = u_col->as_double(r);
            const double d = f_col->as_double(r);
            if (!st::core::is_finite_data(hi) || !st::core::is_finite_data(d) || hi <= prev) continue;
            const double u = (n_col && r < n_col->size() && std::isfinite(n_col->as_double(r)) && n_col->as_double(r) > 0.0)
                ? n_col->as_double(r)
                : 1.0;
            rows.push_back({prev, hi, std::max(0.0, d), u});
            prev = hi;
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
            const double dt = std::max(ir.hi - ir.lo, 1e-12);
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
        auto nll_beta = [&](double log_b) -> double {
            const double b = std::exp(std::clamp(log_b, -4.0, 4.0));
            double denom = 0.0;
            double ll = 0.0;
            std::vector<double> delta(rows.size());
            for (size_t i = 0; i < rows.size(); ++i) {
                const double g_hi = std::pow(rows[i].hi, b);
                const double g_lo = (rows[i].lo > 0.0) ? std::pow(rows[i].lo, b) : 0.0;
                delta[i] = std::max(g_hi - g_lo, 1e-18);
                denom += rows[i].units * delta[i];
            }
            const double lam = total_f / std::max(denom, 1e-18);
            for (size_t i = 0; i < rows.size(); ++i) {
                const double ei = lam * rows[i].units * delta[i];
                if (rows[i].failures > 0.0) {
                    ll += rows[i].failures * std::log(std::max(ei, 1e-300));
                }
                ll -= ei;
            }
            return std::isfinite(ll) ? (-ll) : 1e30;
        };

        const auto opt = st::math::minimize_1d(nll_beta, -2.5, 2.5, 1e-8, 200);
        const double beta_hat = std::exp(opt.x[0]);
        double denom = 0.0;
        for (const auto& ir : rows) {
            const double g_hi = std::pow(ir.hi, beta_hat);
            const double g_lo = (ir.lo > 0.0) ? std::pow(ir.lo, beta_hat) : 0.0;
            denom += ir.units * (g_hi - g_lo);
        }
        const double lam_hat = total_f / std::max(denom, 1e-18);
        const double ll_hat = -opt.fval;
        const double ll_hpp = -nll_beta(0.0);
        const double lr_chi2 = std::max(0.0, 2.0 * (ll_hat - ll_hpp));
        const double lr_p = 1.0 - st::math::chi2_cdf(lr_chi2, 1.0);

        ProcedureOutput out;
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
            p.series.push_back(std::move(s2));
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
            {"Censoring", "Event Indicator (1=Fail, 0=End)", InputKind::AnyColumn, false, "Optional censoring/end-of-test indicator"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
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
        const auto* t_col = databook.resolve_column(req.input_str("Time"));
        if (!t_col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Time column not found");
        }
        const std::string sys_name = req.input_str("SystemID");
        const st::model::Column* sys_col = sys_name.empty() ? nullptr : databook.resolve_column(sys_name);
        const std::string c_name = req.input_str("Censoring");
        const st::model::Column* c_col = c_name.empty() ? nullptr : databook.resolve_column(c_name);

        struct Rec { double t; int ev; std::string sys; };
        std::vector<Rec> recs;
        std::map<std::string, double> sys_end;
        for (size_t r = 0; r < t_col->size(); ++r) {
            if (req.is_row_excluded(r)) continue;
            const double tv = t_col->as_double(r);
            if (!st::core::is_finite_data(tv) || tv <= 0.0) continue;
            const int ev = c_col ? parse_event_flag(*c_col, r) : 1;
            const std::string sys = (sys_col && r < sys_col->size()) ? sys_col->as_string(r) : "SYS1";
            recs.push_back({tv, ev, sys});
            sys_end[sys] = std::max(sys_end[sys], tv);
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

        // Crow-AMSAA MLE (closed-form for time-truncated superposition)
        const double total_f = static_cast<double>(fail_times.size());
        double sum_log_t = 0.0;
        for (double tf : fail_times) sum_log_t += std::log(tf);

        auto solve_beta = [&](double log_b) -> double {
            const double b = std::exp(std::clamp(log_b, -4.0, 4.0));
            double sum_tb = 0.0;
            double sum_tb_logt = 0.0;
            for (const auto& [sid, end_t] : sys_end) {
                (void)sid;
                const double tb = std::pow(end_t, b);
                sum_tb += tb;
                sum_tb_logt += tb * std::log(end_t);
            }
            const double ll = total_f * std::log(b) + total_f * std::log(total_f / std::max(sum_tb, 1e-300)) +
                              (b - 1.0) * sum_log_t - total_f;
            (void)sum_tb_logt;
            return std::isfinite(ll) ? (-ll) : 1e30;
        };
        const auto opt = st::math::minimize_1d(solve_beta, -2.5, 2.5, 1e-9, 200);
        const double beta_hat = std::exp(opt.x[0]);
        double sum_tb = 0.0;
        double t_max_all = 0.0;
        for (const auto& [sid, end_t] : sys_end) {
            (void)sid;
            sum_tb += std::pow(end_t, beta_hat);
            t_max_all = std::max(t_max_all, end_t);
        }
        const double lam_hat = total_f / std::max(sum_tb, 1e-300);

        // Laplace trend test statistic (time-truncated)
        double lap_num = 0.0;
        double lap_den_sum = 0.0;
        for (const auto& rec : recs) {
            if (!rec.ev) continue;
            const double T_s = sys_end[rec.sys];
            lap_num += rec.t - 0.5 * T_s;
            lap_den_sum += (T_s * T_s) / 12.0;
        }
        const double laplace_u = (lap_den_sum > 0.0) ? (lap_num / std::sqrt(lap_den_sum)) : 0.0;
        const double laplace_p = 2.0 * (1.0 - st::math::normal_cdf(std::abs(laplace_u)));

        ProcedureOutput out;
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
            ", Laplace U = " + fmt_num(laplace_u) + " (p = " + fmt_num(laplace_p) + ").";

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
            p.series.push_back(std::move(s2));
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
            {"TestTime", "Test Duration (t_test)", OptionKind::Double, 1000.0, 1e-6, 1e12, true, {},
             "Planned test duration per unit (0 = compute from SampleSize)"},
            {"SampleSize", "Given Sample Size (0 = solve)", OptionKind::Int, 0, 0.0, 100000.0, true, {},
             "If > 0 in Weibull mode, solves for required test duration"}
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
        const double R = std::clamp(req.option_double("Reliability", 0.90), 0.01, 0.9999);
        const double conf_pct = get_confidence_pct(req);
        const double conf = conf_pct / 100.0;
        const double alpha = 1.0 - conf;
        const int c = std::clamp(req.option_int("AllowedFailures", 0), 0, 20);
        const double beta = std::max(0.1, req.option_double("WeibullShape", 1.5));
        const double t0 = std::max(1e-6, req.option_double("MissionTime", 1000.0));
        double t_test = std::max(1e-6, req.option_double("TestTime", t0));
        const int given_n = std::max(0, req.option_int("SampleSize", 0));

        // Solve smallest n such that P(Bin(n, 1-R) <= c) <= alpha
        auto solve_binomial_n = [&](int c_val, double p_fail) -> int {
            if (c_val == 0) {
                return std::max(1, static_cast<int>(std::ceil(std::log(alpha) / std::log(1.0 - p_fail))));
            }
            int lo = c_val + 1;
            int hi = std::max(lo * 2, static_cast<int>(std::ceil(2.0 * (c_val + 1) / p_fail)) + 50);
            while (st::math::binomial_cdf(static_cast<double>(c_val), static_cast<double>(hi), p_fail) > alpha && hi < 500000) {
                hi *= 2;
            }
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (st::math::binomial_cdf(static_cast<double>(c_val), static_cast<double>(mid), p_fail) <= alpha) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            return lo;
        };

        int n_req = 0;
        double accel = 1.0;
        const bool is_weibull = (dist == "weibull");
        if (is_weibull) {
            const double chi2_val = st::math::chi2_quantile(conf, 2.0 * static_cast<double>(c + 1));
            const double target_eta_pow = std::pow(t0, beta) / (-std::log(R));
            if (given_n > 0) {
                n_req = given_n;
                // chi2/(2*n) = (t_test/eta)^beta => t_test = (target_eta_pow * chi2 / (2*n))^(1/beta)
                t_test = std::pow(target_eta_pow * chi2_val / (2.0 * static_cast<double>(n_req)), 1.0 / beta);
            } else {
                const double p_fail_test = 1.0 - std::pow(R, std::pow(t_test / t0, beta));
                n_req = solve_binomial_n(c, std::clamp(p_fail_test, 1e-12, 1.0 - 1e-12));
            }
            accel = std::pow(t_test / t0, beta);
        } else {
            n_req = solve_binomial_n(c, 1.0 - R);
        }

        const double p_test = is_weibull
            ? (1.0 - std::pow(R, std::pow(t_test / t0, beta)))
            : (1.0 - R);
        const double achieved_conf = 1.0 - st::math::binomial_cdf(static_cast<double>(c), static_cast<double>(n_req), p_test);

        ProcedureOutput out;
        out.procedure_id = "RELDEMO";
        out.title = "Reliability Demonstration Test Plan (" + std::string(is_weibull ? "Weibull" : "Binomial") + ")";
        out.scalars["sample_size"] = static_cast<double>(n_req);
        out.scalars["test_time"] = t_test;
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
                {cell_str("Required Sample Size (n)"), cell_int(n_req)},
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
                const int na = solve_binomial_n(ca, std::clamp(p_test, 1e-12, 1.0 - 1e-12));
                const double ac = 1.0 - st::math::binomial_cdf(static_cast<double>(ca), static_cast<double>(na), p_test);
                at.rows.push_back({cell_int(ca), cell_int(na), cell_num(t_test), cell_num(ac * 100.0)});
            }
            out.tables.push_back(std::move(at));
        }

        if (req.output_enabled("oc_plot")) {
            std::vector<double> rx, py;
            for (int k = 0; k <= 50; ++k) {
                const double r_true = 0.50 + 0.499 * static_cast<double>(k) / 50.0;
                const double pf = is_weibull
                    ? (1.0 - std::pow(r_true, std::pow(t_test / t0, beta)))
                    : (1.0 - r_true);
                rx.push_back(r_true);
                py.push_back(st::math::binomial_cdf(static_cast<double>(c), static_cast<double>(n_req), std::clamp(pf, 1e-12, 1.0 - 1e-12)));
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
        const auto* y_col = databook.resolve_column(req.input_str("Response"));
        const auto* t_col = databook.resolve_column(req.input_str("Time"));
        if (!y_col || !t_col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Response and Time columns are required");
        }
        const std::string b_name = req.input_str("Batch");
        const st::model::Column* b_col = b_name.empty() ? nullptr : databook.resolve_column(b_name);

        struct Obs { double t; double y; std::string batch; };
        std::vector<Obs> obs;
        std::map<std::string, std::vector<size_t>> batch_map;
        const size_t nrows = std::min(y_col->size(), t_col->size());
        for (size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double y = y_col->as_double(r);
            const double t = t_col->as_double(r);
            if (!st::core::is_finite_data(y) || !st::core::is_finite_data(t)) continue;
            const std::string b = (b_col && r < b_col->size()) ? b_col->as_string(r) : "Batch 1";
            batch_map[b].push_back(obs.size());
            obs.push_back({t, y, b});
        }
        const size_t n = obs.size();
        const size_t n_batches = batch_map.size();
        if (n < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "STABILITY requires at least 3 observations");
        }

        const bool use_lsl = req.option_bool("UseLower", true);
        const bool use_usl = req.option_bool("UseUpper", false);
        const double lsl = req.option_double("LowerSpec", 90.0);
        const double usl = req.option_double("UpperSpec", 110.0);
        const double conf_pct = get_confidence_pct(req);
        const double conf_one = conf_pct / 100.0;

        // Solve earliest t >= 0 where linear mean +/- t_crit * s * sqrt(1/n + (t - tbar)^2 / Sxx) crosses spec
        auto find_crossing = [&](double a, double b, double s_err, double df,
                                 double n_eff, double t_bar, double s_xx,
                                 double spec, bool lower_bound) -> double {
            const double t_crit = st::math::t_quantile(conf_one, df);
            auto margin = [&](double tv) {
                return t_crit * s_err * std::sqrt(1.0 / n_eff + (tv - t_bar) * (tv - t_bar) / std::max(s_xx, 1e-12));
            };
            auto bound = [&](double tv) {
                const double yhat = a + b * tv;
                return lower_bound ? (yhat - margin(tv) - spec) : (spec - (yhat + margin(tv)));
            };
            if (bound(0.0) <= 0.0) return 0.0;
            // Search outward up to t = 10000
            double t_hi = std::max(10.0, t_bar * 4.0);
            for (int k = 0; k < 20 && bound(t_hi) > 0.0 && t_hi < 1e6; ++k) t_hi *= 2.0;
            if (bound(t_hi) > 0.0) return kNaN;
            double lo = 0.0;
            double hi = t_hi;
            for (int iter = 0; iter < 80; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (bound(mid) > 0.0) lo = mid; else hi = mid;
            }
            return 0.5 * (lo + hi);
        };

        // Pooled model (common intercept & slope)
        double t_bar_all = 0.0, y_bar_all = 0.0;
        for (const auto& o : obs) { t_bar_all += o.t; y_bar_all += o.y; }
        t_bar_all /= static_cast<double>(n);
        y_bar_all /= static_cast<double>(n);
        double sxx_all = 0.0, sxy_all = 0.0;
        for (const auto& o : obs) {
            sxx_all += (o.t - t_bar_all) * (o.t - t_bar_all);
            sxy_all += (o.t - t_bar_all) * (o.y - y_bar_all);
        }
        const double b_pool = (sxx_all > 1e-12) ? (sxy_all / sxx_all) : 0.0;
        const double a_pool = y_bar_all - b_pool * t_bar_all;
        double sse_pool = 0.0;
        for (const auto& o : obs) {
            const double e = o.y - (a_pool + b_pool * o.t);
            sse_pool += e * e;
        }
        const double df_pool = static_cast<double>(n - 2);
        const double mse_pool = sse_pool / std::max(df_pool, 1.0);

        // Separate slopes & intercepts model (full), and common-slope model (parallel)
        double p_slopes = 1.0, p_int = 1.0;
        std::string chosen_model = "Pooled (Common Intercept & Slope)";
        double shelf_life = kNaN;

        TableOutput batch_tbl;
        batch_tbl.key = "batches";
        batch_tbl.title = "Per-Batch Regression & Individual Shelf Life";
        batch_tbl.headers = {"Batch", "n", "Intercept", "Slope", "RMSE", "Shelf Life"};

        std::vector<double> b_shelf_lives;
        double sse_full = 0.0;
        double df_full = 0.0;
        for (const auto& [bname, idxs] : batch_map) {
            const size_t nb = idxs.size();
            double tb = 0.0, yb = 0.0;
            for (size_t id : idxs) { tb += obs[id].t; yb += obs[id].y; }
            tb /= static_cast<double>(nb); yb /= static_cast<double>(nb);
            double sxx = 0.0, sxy = 0.0;
            for (size_t id : idxs) {
                sxx += (obs[id].t - tb) * (obs[id].t - tb);
                sxy += (obs[id].t - tb) * (obs[id].y - yb);
            }
            const double slope = (sxx > 1e-12) ? (sxy / sxx) : 0.0;
            const double icpt = yb - slope * tb;
            double sse_b = 0.0;
            for (size_t id : idxs) {
                const double e = obs[id].y - (icpt + slope * obs[id].t);
                sse_b += e * e;
            }
            sse_full += sse_b;
            const double df_b = static_cast<double>(std::max<size_t>(1, nb > 2 ? nb - 2 : 1));
            if (nb > 2) df_full += static_cast<double>(nb - 2);
            const double rmse_b = std::sqrt(sse_b / df_b);
            double sl_b = kNaN;
            if (nb > 2 && sxx > 1e-12) {
                if (use_lsl) sl_b = find_crossing(icpt, slope, rmse_b, df_b, static_cast<double>(nb), tb, sxx, lsl, true);
                if (use_usl) {
                    const double sl_u = find_crossing(icpt, slope, rmse_b, df_b, static_cast<double>(nb), tb, sxx, usl, false);
                    if (std::isfinite(sl_u)) sl_b = std::isfinite(sl_b) ? std::min(sl_b, sl_u) : sl_u;
                }
                if (std::isfinite(sl_b)) b_shelf_lives.push_back(sl_b);
            }
            batch_tbl.rows.push_back({cell_str(bname), cell_int(static_cast<int64_t>(nb)),
                                      cell_num(icpt), cell_num(slope), cell_num(rmse_b), cell_num(sl_b)});
        }

        if (n_batches > 1 && df_full >= 1.0) {
            // Common-slope model (parallel lines)
            double sxx_w = 0.0, sxy_w = 0.0;
            for (const auto& [bname, idxs] : batch_map) {
                (void)bname;
                double tb = 0.0, yb = 0.0;
                for (size_t id : idxs) { tb += obs[id].t; yb += obs[id].y; }
                tb /= static_cast<double>(idxs.size()); yb /= static_cast<double>(idxs.size());
                for (size_t id : idxs) {
                    sxx_w += (obs[id].t - tb) * (obs[id].t - tb);
                    sxy_w += (obs[id].t - tb) * (obs[id].y - yb);
                }
            }
            const double b_par = (sxx_w > 1e-12) ? (sxy_w / sxx_w) : 0.0;
            double sse_par = 0.0;
            for (const auto& [bname, idxs] : batch_map) {
                (void)bname;
                double tb = 0.0, yb = 0.0;
                for (size_t id : idxs) { tb += obs[id].t; yb += obs[id].y; }
                tb /= static_cast<double>(idxs.size()); yb /= static_cast<double>(idxs.size());
                const double a_b = yb - b_par * tb;
                for (size_t id : idxs) {
                    const double e = obs[id].y - (a_b + b_par * obs[id].t);
                    sse_par += e * e;
                }
            }
            const double df_par = static_cast<double>(n - n_batches - 1);
            const double mse_full = sse_full / df_full;
            const double df_s = static_cast<double>(n_batches - 1);
            const double f_slopes = ((sse_par - sse_full) / df_s) / std::max(mse_full, 1e-18);
            p_slopes = 1.0 - st::math::f_cdf(std::max(0.0, f_slopes), df_s, df_full);

            const double mse_par = sse_par / std::max(df_par, 1.0);
            const double f_int = ((sse_pool - sse_par) / df_s) / std::max(mse_par, 1e-18);
            p_int = 1.0 - st::math::f_cdf(std::max(0.0, f_int), df_s, std::max(df_par, 1.0));

            // ICH Q1E uses alpha = 0.25 for poolability tests
            if (p_slopes >= 0.25 && p_int >= 0.25) {
                chosen_model = "Pooled (Common Intercept & Slope)";
            } else if (p_slopes >= 0.25) {
                chosen_model = "Common Slope, Separate Intercepts";
            } else {
                chosen_model = "Separate Slopes & Intercepts (Worst-Case Batch)";
            }
        }

        const double rmse_pool = std::sqrt(std::max(mse_pool, 0.0));
        double pool_sl = kNaN;
        if (use_lsl) pool_sl = find_crossing(a_pool, b_pool, rmse_pool, df_pool, static_cast<double>(n), t_bar_all, sxx_all, lsl, true);
        if (use_usl) {
            const double sl_u = find_crossing(a_pool, b_pool, rmse_pool, df_pool, static_cast<double>(n), t_bar_all, sxx_all, usl, false);
            if (std::isfinite(sl_u)) pool_sl = std::isfinite(pool_sl) ? std::min(pool_sl, sl_u) : sl_u;
        }
        shelf_life = (n_batches > 1 && p_slopes < 0.25 && !b_shelf_lives.empty())
            ? *std::min_element(b_shelf_lives.begin(), b_shelf_lives.end())
            : pool_sl;

        ProcedureOutput out;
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
            ", estimated shelf life = " + fmt_num(shelf_life) + ".";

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
            const double t_crit = st::math::t_quantile(conf_one, df_pool);
            std::vector<double> gx, gy, glo, ghi;
            for (int k = 0; k <= 60; ++k) {
                const double tv = g_end * static_cast<double>(k) / 60.0;
                const double yh = a_pool + b_pool * tv;
                const double m = t_crit * rmse_pool * std::sqrt(1.0 / static_cast<double>(n) +
                    (tv - t_bar_all) * (tv - t_bar_all) / std::max(sxx_all, 1e-12));
                gx.push_back(tv); gy.push_back(yh); glo.push_back(yh - m); ghi.push_back(yh + m);
            }
            PlotSeries fit{"Fitted Line", PlotKind::Line, gx, gy};
            fit.lower = glo; fit.upper = ghi;
            fit.show_line = true; fit.show_markers = false; fit.color = "#DC2626";
            p.series.push_back(std::move(fit));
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
        std::string col_name = "Time";
        std::vector<double> t = extract_series(databook, req, "Time", &col_name);
        if (t.size() < 3) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "POINTPROC requires at least 3 event times");
        }
        std::sort(t.begin(), t.end());
        const size_t n = t.size();
        const double t_start = std::min(0.0, t.front());
        double t_end = req.option_double("EndTime", 0.0);
        if (t_end <= t.back()) t_end = t.back();
        const double span = std::max(t_end - t_start, 1e-12);
        const double rate = static_cast<double>(n) / span;

        std::vector<double> gaps;
        gaps.reserve(n - 1);
        for (size_t i = 1; i < n; ++i) {
            gaps.push_back(t[i] - t[i - 1]);
        }
        const auto gap_stats = st::math::compute_summary_stats(gaps);

        // Laplace trend test: U = (mean(t_i) - T/2) / (T / sqrt(12*n))
        // For failure-truncated (t_end == t.back()), omit last event (n-1).
        const bool time_trunc = (req.option_double("EndTime", 0.0) > t.back());
        const size_t m_lap = time_trunc ? n : (n - 1);
        double sum_t = 0.0;
        for (size_t i = 0; i < m_lap; ++i) sum_t += (t[i] - t_start);
        const double lap_u = (m_lap > 0)
            ? ((sum_t / static_cast<double>(m_lap) - 0.5 * span) / (span / std::sqrt(12.0 * static_cast<double>(m_lap))))
            : 0.0;
        const double lap_p = 2.0 * (1.0 - st::math::normal_cdf(std::abs(lap_u)));

        // Empirical KS test of inter-arrivals vs Exp(rate)
        double ks_exp = 0.0;
        std::vector<double> sorted_gaps = gaps;
        std::sort(sorted_gaps.begin(), sorted_gaps.end());
        for (size_t i = 0; i < sorted_gaps.size(); ++i) {
            const double f0 = 1.0 - std::exp(-rate * std::max(0.0, sorted_gaps[i]));
            const double fn_hi = static_cast<double>(i + 1) / static_cast<double>(sorted_gaps.size());
            const double fn_lo = static_cast<double>(i) / static_cast<double>(sorted_gaps.size());
            ks_exp = std::max({ks_exp, std::abs(fn_hi - f0), std::abs(f0 - fn_lo)});
        }
        const double ks_p = st::math::ks_asymptotic_pvalue(ks_exp, sorted_gaps.size());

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

}  // namespace st::proc::detail
