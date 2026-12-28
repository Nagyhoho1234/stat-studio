#include "spc_common.hpp"

#include "st/math/linalg.hpp"

#include <cmath>
#include <map>
#include <random>
#include <set>
#include <unordered_map>

namespace st::proc::spc {

namespace {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::JobContext;
using st::core::Result;
using st::model::DataBook;

struct GageData {
    std::vector<std::string> parts;
    std::vector<std::string> operators;
    std::vector<double> values;
    std::vector<std::string> unique_parts;
    std::vector<std::string> unique_ops;
    std::map<std::pair<std::string, std::string>, std::vector<double>> cells;
    size_t a{0};  // # parts
    size_t b{0};  // # operators
    size_t r_min{0};
    size_t r_max{0};
    bool balanced{true};
};

Result<GageData> extract_gage_data(const DataBook& db, const ProcedureRequest& req, bool require_operator = true) {
    auto m_res = require_column(db, req, "Measurement");
    if (!m_res) m_res = require_column(db, req, "Data");
    if (!m_res) return m_res.error();
    auto p_res = require_column(db, req, "Part");
    if (!p_res) return p_res.error();

    const std::string op_name = req.input_str("Operator");
    const st::model::Column* op_col = op_name.empty() ? nullptr : db.resolve_column(op_name);
    if (require_operator && !op_col) {
        return st::core::make_error(ErrorCode::InvalidArgument, "Missing required Operator column.");
    }

    GageData gd;
    const size_t nrows = op_col
        ? std::min({(*m_res)->size(), (*p_res)->size(), op_col->size()})
        : std::min((*m_res)->size(), (*p_res)->size());
    std::set<std::string> pset, oset;
    for (size_t i = 0; i < nrows; ++i) {
        if (req.is_row_excluded(i)) continue;
        const double y = (*m_res)->as_double(i);
        if (!st::core::is_finite_data(y) || (*p_res)->is_missing(i)) continue;
        if (op_col && op_col->is_missing(i)) continue;
        const std::string p = (*p_res)->as_string(i);
        const std::string o = op_col ? op_col->as_string(i) : "Op1";
        gd.parts.push_back(p);
        gd.operators.push_back(o);
        gd.values.push_back(y);
        gd.cells[{p, o}].push_back(y);
        pset.insert(p);
        oset.insert(o);
    }
    gd.unique_parts.assign(pset.begin(), pset.end());
    gd.unique_ops.assign(oset.begin(), oset.end());
    gd.a = gd.unique_parts.size();
    gd.b = gd.unique_ops.size();
    if (gd.a < 2 || gd.values.size() < 4) {
        return st::core::make_error(ErrorCode::InsufficientData, "Need at least 2 parts and 4 measurements.");
    }
    gd.r_min = std::numeric_limits<size_t>::max();
    gd.r_max = 0;
    for (const auto& p : gd.unique_parts) {
        for (const auto& o : gd.unique_ops) {
            auto it = gd.cells.find({p, o});
            const size_t sz = (it == gd.cells.end()) ? 0 : it->second.size();
            gd.r_min = std::min(gd.r_min, sz);
            gd.r_max = std::max(gd.r_max, sz);
        }
    }
    gd.balanced = (gd.r_min == gd.r_max && gd.r_min > 0);
    return gd;
}

ProcedureOutput make_grr_output(
    const std::string& id,
    const std::string& title,
    double var_ev, double var_av, double var_int, double var_pv,
    double k_mult,
    std::optional<double> tol,
    std::vector<TableOutput> extra_tables = {}) {
    var_ev = std::max(0.0, var_ev);
    var_av = std::max(0.0, var_av);
    var_int = std::max(0.0, var_int);
    var_pv = std::max(0.0, var_pv);
    const double var_op_total = var_av + var_int;
    const double var_grr = var_ev + var_op_total;
    const double var_tv = var_grr + var_pv;

    const double sd_ev = std::sqrt(var_ev);
    const double sd_av = std::sqrt(var_av);
    const double sd_int = std::sqrt(var_int);
    const double sd_grr = std::sqrt(var_grr);
    const double sd_pv = std::sqrt(var_pv);
    const double sd_tv = std::sqrt(std::max(1e-18, var_tv));

    const int ndc = (sd_grr > 0.0) ? std::max(1, static_cast<int>(std::floor(1.41 * sd_pv / sd_grr))) : 999;

    TableOutput vt;
    vt.key = "components";
    vt.title = "Gage R&R Variance Components";
    vt.headers = {"Source", "Variance", "%Contrib", "StdDev", "StudyVar (" + fmt_num(k_mult, 2) + "*SD)", "%StudyVar", "%Tolerance"};
    auto add_row = [&](const std::string& name, double var_c, double sd_c) {
        const double pct_c = (var_tv > 0.0) ? 100.0 * var_c / var_tv : 0.0;
        const double sv = k_mult * sd_c;
        const double pct_sv = (sd_tv > 0.0) ? 100.0 * sd_c / sd_tv : 0.0;
        CellValue pct_tol = std::monostate{};
        if (tol && *tol > 0.0) pct_tol = 100.0 * sv / *tol;
        vt.rows.push_back({name, var_c, pct_c, sd_c, sv, pct_sv, pct_tol});
    };
    add_row("Total Gage R&R", var_grr, sd_grr);
    add_row("  Repeatability (EV)", var_ev, sd_ev);
    add_row("  Reproducibility (AV+Int)", var_op_total, std::sqrt(var_op_total));
    if (var_av > 0.0 || var_int > 0.0) {
        add_row("    Operator (AV)", var_av, sd_av);
        if (var_int > 0.0) add_row("    Part x Operator", var_int, sd_int);
    }
    add_row("Part-to-Part (PV)", var_pv, sd_pv);
    add_row("Total Variation (TV)", var_tv, sd_tv);

    const double pct_grr_sv = (sd_tv > 0.0) ? 100.0 * sd_grr / sd_tv : 0.0;
    const double pct_grr_tol = (tol && *tol > 0.0) ? 100.0 * (k_mult * sd_grr) / *tol : std::numeric_limits<double>::quiet_NaN();

    ProcedureOutput out;
    out.procedure_id = id;
    out.title = title;
    out.scalars["ev"] = sd_ev;
    out.scalars["av"] = std::sqrt(var_op_total);
    out.scalars["grr"] = sd_grr;
    out.scalars["pv"] = sd_pv;
    out.scalars["tv"] = sd_tv;
    out.scalars["pct_study_var_grr"] = pct_grr_sv;
    if (std::isfinite(pct_grr_tol)) out.scalars["pct_tol_grr"] = pct_grr_tol;
    out.scalars["pct_contrib_grr"] = (var_tv > 0.0) ? 100.0 * var_grr / var_tv : 0.0;
    out.scalars["ndc"] = static_cast<double>(ndc);
    out.alert_status = (pct_grr_sv > 30.0) ? "alert" : (pct_grr_sv > 10.0 ? "warning" : "ok");
    out.analysis_summary = title + ": %StudyVar(GRR) = " + fmt_num(pct_grr_sv) + "%, ndc = " +
                           std::to_string(ndc) + " (" +
                           std::string(pct_grr_sv <= 10.0 ? "Acceptable" : (pct_grr_sv <= 30.0 ? "Marginal" : "Unacceptable")) + ").";
    vt.summary_text = out.analysis_summary;
    for (auto& t : extra_tables) out.tables.push_back(std::move(t));
    out.tables.push_back(std::move(vt));

    // Bar chart of %StudyVar
    PlotSpec plot;
    plot.key = "plot";
    plot.title = title + " — % Study Variation";
    plot.kind = PlotKind::Bar;
    plot.x_label = "Component";
    plot.y_label = "% Study Var";
    PlotSeries bs;
    bs.name = "%StudyVar";
    bs.kind = PlotKind::Bar;
    bs.color = "#2563EB";
    bs.labels = {"GRR", "EV", "AV", "PV"};
    bs.x = {1, 2, 3, 4};
    bs.y = {pct_grr_sv, 100.0 * sd_ev / sd_tv, 100.0 * std::sqrt(var_op_total) / sd_tv, 100.0 * sd_pv / sd_tv};
    plot.series.push_back(std::move(bs));
    plot.ref_lines.push_back({true, 10.0, "10% Acceptable", "#16A34A", "dash"});
    plot.ref_lines.push_back({true, 30.0, "30% Marginal", "#DC2626", "dash"});
    out.plots.push_back(std::move(plot));
    return out;
}

// =============================================================================
// 1. GAGESETUP — Gage Study Design Worksheet Generator
// =============================================================================
class GageSetupProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGESETUP", "Gage Study Setup",
            "SPC/Gage Studies/Gage Study Setup", "SPC",
            "Generates a randomized crossed Gage R&R data-collection worksheet for Parts x Operators x Replicates.",
            "Gage Study Setup.md",
            {"spc", "gage", "msa", "setup", "worksheet"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"Parts", "Number of Parts", OptionKind::Int, 10, 2.0, 50.0, true, {}, "Number of parts."},
            {"Operators", "Number of Operators", OptionKind::Int, 3, 1.0, 10.0, true, {}, "Number of appraisers/operators."},
            {"Replicates", "Replicates per Cell", OptionKind::Int, 2, 1.0, 10.0, true, {}, "Repeated trials per Part x Operator."},
            {"Randomize", "Randomize Run Order", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Randomize within each replicate."},
            {"Seed", "Random Seed", OptionKind::Int, 42, 0.0, 1000000.0, true, {}, "Seed for randomization."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"worksheet", "Gage R&R Worksheet", OutputKind::Table, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook&, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        const int parts = std::clamp(req.option_int("Parts", 10), 2, 50);
        const int ops = std::clamp(req.option_int("Operators", 3), 1, 10);
        const int reps = std::clamp(req.option_int("Replicates", 2), 1, 10);
        const bool randomize = req.option_bool("Randomize", true);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, req.option_int("Seed", 42)));

        std::mt19937 rng(seed);
        struct Trial { int rep; int op; int part; };
        std::vector<Trial> trials;
        trials.reserve(static_cast<size_t>(parts * ops * reps));
        for (int r = 1; r <= reps; ++r) {
            std::vector<Trial> block;
            for (int o = 1; o <= ops; ++o) {
                for (int p = 1; p <= parts; ++p) block.push_back({r, o, p});
            }
            if (randomize) std::shuffle(block.begin(), block.end(), rng);
            trials.insert(trials.end(), block.begin(), block.end());
        }

        TableOutput tbl;
        tbl.key = "worksheet";
        tbl.title = "Gage R&R Study Worksheet";
        tbl.headers = {"RunOrder", "Replicate", "Operator", "Part", "Measurement"};
        for (size_t i = 0; i < trials.size(); ++i) {
            tbl.rows.push_back({
                static_cast<int64_t>(i + 1),
                static_cast<int64_t>(trials[i].rep),
                "Op" + std::to_string(trials[i].op),
                "Part" + std::to_string(trials[i].part),
                std::monostate{}
            });
        }

        ProcedureOutput out;
        out.procedure_id = "GAGESETUP";
        out.title = "Gage Study Setup";
        out.scalars["total_runs"] = static_cast<double>(trials.size());
        out.scalars["parts"] = static_cast<double>(parts);
        out.scalars["operators"] = static_cast<double>(ops);
        out.scalars["replicates"] = static_cast<double>(reps);
        out.alert_status = "ok";
        out.analysis_summary = "Generated Gage R&R worksheet: " + std::to_string(parts) + " parts x " +
                               std::to_string(ops) + " operators x " + std::to_string(reps) +
                               " replicates = " + std::to_string(trials.size()) + " runs.";
        tbl.summary_text = out.analysis_summary;
        out.tables.push_back(std::move(tbl));
        return out;
    }
};

// =============================================================================
// 2. GAGE_ANOVA — Crossed Gage R&R (Two-Way ANOVA with Interaction)
// =============================================================================
class GageAnovaProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGE_ANOVA", "Gage R&R (ANOVA Method)",
            "SPC/Gage Studies/Gage R&R (ANOVA)", "SPC",
            "Crossed Gage R&R study using two-way ANOVA with Part x Operator interaction.",
            "Gage Studies - ANOVA Method.md",
            {"spc", "gage", "grr", "anova", "msa"},
            {"GRR_ANOVA"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Measurement", "Measurement Column", InputKind::NumericColumn, true, "Measured values.", ""},
            {"Part", "Part Column", InputKind::AnyColumn, true, "Part identifiers.", ""},
            {"Operator", "Operator Column", InputKind::AnyColumn, true, "Operator/appraiser identifiers.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"StudyVarMult", "Study Variation Multiplier", OptionKind::Double, 6.0, 1.0, 10.0, true, {}, "Typically 5.15 or 6.0."},
            {"Tolerance", "Tolerance (USL - LSL, optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional tolerance width."},
            {"AlphaInteraction", "Interaction Alpha to Pool", OptionKind::Double, 0.05, 0.001, 0.5, true, {}, "Pools interaction into error if p > alpha."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"anova", "Two-Way ANOVA Table", OutputKind::Table, true, {}},
            {"components", "Variance Components", OutputKind::Table, true, {}},
            {"plot", "Study Variation Chart", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto gd_res = extract_gage_data(db, req, true);
        if (!gd_res) return gd_res.error();
        const auto& gd = *gd_res;
        if (gd.b < 2 || gd.r_min < 1) {
            return st::core::make_error(ErrorCode::InsufficientData, "Need at least 2 parts, 2 operators, and 1 observation per cell.");
        }

        const double k_mult = req.option_double("StudyVarMult", 6.0);
        const auto tol = opt_double_if_present(req, "Tolerance");
        const double alpha_int = req.option_double("AlphaInteraction", 0.05);

        const double N = static_cast<double>(gd.values.size());
        const double da = static_cast<double>(gd.a);
        const double db_op = static_cast<double>(gd.b);
        const double dr = N / (da * db_op);

        double grand_sum = 0.0;
        std::map<std::string, double> p_sum, o_sum;
        std::map<std::string, size_t> p_cnt, o_cnt;
        for (size_t i = 0; i < gd.values.size(); ++i) {
            grand_sum += gd.values[i];
            p_sum[gd.parts[i]] += gd.values[i];
            o_sum[gd.operators[i]] += gd.values[i];
            ++p_cnt[gd.parts[i]];
            ++o_cnt[gd.operators[i]];
        }
        const double g_mean = grand_sum / N;

        double ss_part = 0.0, ss_op = 0.0, ss_err = 0.0, ss_tot = 0.0, ss_cell = 0.0;
        for (const auto& p : gd.unique_parts) {
            const double diff = p_sum[p] / static_cast<double>(p_cnt[p]) - g_mean;
            ss_part += static_cast<double>(p_cnt[p]) * diff * diff;
        }
        for (const auto& o : gd.unique_ops) {
            const double diff = o_sum[o] / static_cast<double>(o_cnt[o]) - g_mean;
            ss_op += static_cast<double>(o_cnt[o]) * diff * diff;
        }
        for (const auto& cell_entry : gd.cells) {
            const auto& vals = cell_entry.second;
            double csum = 0.0;
            for (double v : vals) csum += v;
            const double cmean = csum / static_cast<double>(vals.size());
            ss_cell += static_cast<double>(vals.size()) * (cmean - g_mean) * (cmean - g_mean);
            for (double v : vals) {
                ss_err += (v - cmean) * (v - cmean);
                ss_tot += (v - g_mean) * (v - g_mean);
            }
        }
        const double ss_int = std::max(0.0, ss_cell - ss_part - ss_op);
        const double df_part = da - 1.0;
        const double df_op = db_op - 1.0;
        const double df_int = (da - 1.0) * (db_op - 1.0);
        const double df_err = std::max(0.0, N - da * db_op);

        const double ms_part = ss_part / df_part;
        const double ms_op = ss_op / df_op;
        const double ms_int = (df_int > 0.0) ? ss_int / df_int : 0.0;
        const double ms_err = (df_err > 0.0) ? ss_err / df_err : ms_int;

        double f_int = (ms_err > 0.0 && df_err > 0.0) ? ms_int / ms_err : 0.0;
        double p_int = (df_err > 0.0 && df_int > 0.0 && f_int > 0.0) ? (1.0 - st::math::f_cdf(f_int, df_int, df_err)) : 1.0;
        const bool pool_int = (df_err > 0.0 && p_int > alpha_int);

        double var_ev = 0.0, var_int = 0.0, var_av = 0.0, var_pv = 0.0;
        double f_part = 0.0, f_op = 0.0, p_part = 1.0, p_op = 1.0;
        if (pool_int || df_err <= 0.0) {
            const double ms_rep_pool = (ss_err + ss_int) / std::max(1.0, df_err + df_int);
            var_ev = ms_rep_pool;
            var_int = 0.0;
            var_av = std::max(0.0, (ms_op - ms_rep_pool) / (da * dr));
            var_pv = std::max(0.0, (ms_part - ms_rep_pool) / (db_op * dr));
            f_part = ms_part / std::max(1e-18, ms_rep_pool);
            f_op = ms_op / std::max(1e-18, ms_rep_pool);
            p_part = 1.0 - st::math::f_cdf(f_part, df_part, df_err + df_int);
            p_op = 1.0 - st::math::f_cdf(f_op, df_op, df_err + df_int);
        } else {
            var_ev = ms_err;
            var_int = std::max(0.0, (ms_int - ms_err) / dr);
            var_av = std::max(0.0, (ms_op - ms_int) / (da * dr));
            var_pv = std::max(0.0, (ms_part - ms_int) / (db_op * dr));
            f_part = ms_part / std::max(1e-18, ms_int);
            f_op = ms_op / std::max(1e-18, ms_int);
            p_part = 1.0 - st::math::f_cdf(f_part, df_part, df_int);
            p_op = 1.0 - st::math::f_cdf(f_op, df_op, df_int);
        }

        TableOutput anova;
        anova.key = "anova";
        anova.title = "Two-Way ANOVA Table";
        anova.headers = {"Source", "DF", "SS", "MS", "F", "p-value"};
        anova.rows.push_back({"Part", static_cast<int64_t>(df_part), ss_part, ms_part, f_part, p_part});
        anova.rows.push_back({"Operator", static_cast<int64_t>(df_op), ss_op, ms_op, f_op, p_op});
        anova.rows.push_back({"Part x Operator", static_cast<int64_t>(df_int), ss_int, ms_int, f_int, p_int});
        anova.rows.push_back({"Repeatability (Error)", static_cast<int64_t>(df_err), ss_err, ms_err, std::monostate{}, std::monostate{}});
        anova.rows.push_back({"Total", static_cast<int64_t>(N - 1.0), ss_tot, std::monostate{}, std::monostate{}, std::monostate{}});
        if (pool_int) anova.footnotes.push_back("Part x Operator interaction pooled into error term (p > " + fmt_num(alpha_int, 3) + ").");

        return make_grr_output("GAGE_ANOVA", "Gage R&R (ANOVA Method)", var_ev, var_av, var_int, var_pv,
                               k_mult, tol, {std::move(anova)});
    }
};

// =============================================================================
// 3. GAGE_AVGRANGE — Gage R&R (Average and Range / AIAG X-bar & R Method)
// =============================================================================
class GageAvgRangeProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGE_AVGRANGE", "Gage R&R (Average and Range)",
            "SPC/Gage Studies/Gage R&R (Average and Range)", "SPC",
            "AIAG MSA Average and Range (X-bar & R) Gage R&R study.",
            "Gage Studies - Average and Range Method.md",
            {"spc", "gage", "grr", "xbar", "range", "aiag"},
            {"GRR_XR"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Measurement", "Measurement Column", InputKind::NumericColumn, true, "Measured values.", ""},
            {"Part", "Part Column", InputKind::AnyColumn, true, "Part IDs.", ""},
            {"Operator", "Operator Column", InputKind::AnyColumn, true, "Operator IDs.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"StudyVarMult", "Study Variation Multiplier", OptionKind::Double, 6.0, 1.0, 10.0, true, {}, "Typically 5.15 or 6.0."},
            {"Tolerance", "Tolerance (USL - LSL, optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional tolerance width."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"components", "Variance Components", OutputKind::Table, true, {}},
            {"plot", "Study Variation Chart", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto gd_res = extract_gage_data(db, req, true);
        if (!gd_res) return gd_res.error();
        const auto& gd = *gd_res;
        const double k_mult = req.option_double("StudyVarMult", 6.0);
        const auto tol = opt_double_if_present(req, "Tolerance");

        // R-bar bar (average range across all Part x Operator cells)
        double r_sum = 0.0;
        int cell_cnt = 0;
        double trials_sum = 0.0;
        for (const auto& cell_entry : gd.cells) {
            const auto& vals = cell_entry.second;
            if (vals.size() >= 2) {
                auto ss = st::math::compute_summary_stats(vals);
                r_sum += ss.range;
                trials_sum += static_cast<double>(vals.size());
                ++cell_cnt;
            }
        }
        const double r_bar_bar = (cell_cnt > 0) ? r_sum / static_cast<double>(cell_cnt) : 0.0;
        const int avg_r = std::max(2, static_cast<int>(std::llround(cell_cnt > 0 ? trials_sum / cell_cnt : 2.0)));
        const double ev = r_bar_bar / const_d2(avg_r);

        // X_diff (range of operator means)
        std::vector<double> op_means;
        for (const auto& o : gd.unique_ops) {
            double s = 0.0;
            size_t c = 0;
            for (size_t i = 0; i < gd.values.size(); ++i) {
                if (gd.operators[i] == o) { s += gd.values[i]; ++c; }
            }
            if (c > 0) op_means.push_back(s / static_cast<double>(c));
        }
        const double x_diff = (op_means.size() >= 2) ? st::math::compute_summary_stats(op_means).range : 0.0;
        const double k2 = 1.0 / const_d2(std::max(2, static_cast<int>(gd.b)));
        const double av2 = (x_diff * k2) * (x_diff * k2) - (ev * ev) / (static_cast<double>(gd.a) * static_cast<double>(avg_r));

        // Rp (range of part means)
        std::vector<double> part_means;
        for (const auto& p : gd.unique_parts) {
            double s = 0.0;
            size_t c = 0;
            for (size_t i = 0; i < gd.values.size(); ++i) {
                if (gd.parts[i] == p) { s += gd.values[i]; ++c; }
            }
            if (c > 0) part_means.push_back(s / static_cast<double>(c));
        }
        const double rp = st::math::compute_summary_stats(part_means).range;
        const double k3 = 1.0 / const_d2(std::max(2, static_cast<int>(gd.a)));
        const double pv = rp * k3;

        return make_grr_output("GAGE_AVGRANGE", "Gage R&R (Average and Range)",
                               ev * ev, std::max(0.0, av2), 0.0, pv * pv, k_mult, tol);
    }
};

// =============================================================================
// 4. GAGE_RANGE — Short-Form Gage R&R (Range Method)
// =============================================================================
class GageRangeProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGE_RANGE", "Gage R&R (Range Method)",
            "SPC/Gage Studies/Gage R&R (Range Method)", "SPC",
            "Quick short-form Range method (2 appraisers measuring each part once) for Gage R&R screening.",
            "Gage Studies - Range Method.md",
            {"spc", "gage", "grr", "range"},
            {"GRR_RANGE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Measurement", "Measurement Column", InputKind::NumericColumn, true, "Measured values.", ""},
            {"Part", "Part Column", InputKind::AnyColumn, true, "Part IDs.", ""},
            {"Operator", "Operator Column", InputKind::AnyColumn, true, "Operator IDs.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"StudyVarMult", "Study Variation Multiplier", OptionKind::Double, 6.0, 1.0, 10.0, true, {}, "Typically 5.15 or 6.0."},
            {"Tolerance", "Tolerance (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional tolerance width."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"components", "Variance Components", OutputKind::Table, true, {}},
                {"plot", "Study Variation Chart", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto gd_res = extract_gage_data(db, req, true);
        if (!gd_res) return gd_res.error();
        const auto& gd = *gd_res;
        const double k_mult = req.option_double("StudyVarMult", 6.0);
        const auto tol = opt_double_if_present(req, "Tolerance");

        double r_sum = 0.0;
        int cnt = 0;
        std::vector<double> part_means;
        for (const auto& p : gd.unique_parts) {
            std::vector<double> vals;
            for (size_t i = 0; i < gd.values.size(); ++i) {
                if (gd.parts[i] == p) vals.push_back(gd.values[i]);
            }
            if (vals.size() >= 2) {
                const auto ss = st::math::compute_summary_stats(vals);
                r_sum += ss.range;
                part_means.push_back(ss.mean);
                ++cnt;
            }
        }
        if (cnt == 0) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 2 readings per part.");
        const double r_bar = r_sum / static_cast<double>(cnt);
        const double sd_grr = r_bar / const_d2(std::max(2, static_cast<int>(gd.b)));
        const double sd_tv = st::math::compute_summary_stats(gd.values).stddev;
        const double var_pv = std::max(0.0, sd_tv * sd_tv - sd_grr * sd_grr);

        return make_grr_output("GAGE_RANGE", "Gage R&R (Range Method)",
                               sd_grr * sd_grr, 0.0, 0.0, var_pv, k_mult, tol);
    }
};

// =============================================================================
// 5. GAGE_GLM — Gage R&R for Unbalanced Designs (OLS/GLM Type III)
// =============================================================================
class GageGlmProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGE_GLM", "Gage R&R (GLM Method)",
            "SPC/Gage Studies/Gage R&R (GLM)", "SPC",
            "Gage R&R variance components via General Linear Model (REML/Method-of-Moments) handling unbalanced designs.",
            "Gage Studies - GLM Method.md",
            {"spc", "gage", "grr", "glm", "unbalanced"},
            {"GRR_GLM"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Measurement", "Measurement Column", InputKind::NumericColumn, true, "Measured values.", ""},
            {"Part", "Part Column", InputKind::AnyColumn, true, "Part IDs.", ""},
            {"Operator", "Operator Column", InputKind::AnyColumn, true, "Operator IDs.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"StudyVarMult", "Study Variation Multiplier", OptionKind::Double, 6.0, 1.0, 10.0, true, {}, "Typically 5.15 or 6.0."},
            {"Tolerance", "Tolerance (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional tolerance width."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"components", "Variance Components", OutputKind::Table, true, {}},
                {"plot", "Study Variation Chart", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto gd_res = extract_gage_data(db, req, true);
        if (!gd_res) return gd_res.error();
        const auto& gd = *gd_res;
        const double k_mult = req.option_double("StudyVarMult", 6.0);
        const auto tol = opt_double_if_present(req, "Tolerance");

        // Fit additive fixed-effect GLM y = mu + alpha_i + beta_j + eps using dummy coding
        const size_t n = gd.values.size();
        const size_t p_cols = 1 + (gd.a > 1 ? gd.a - 1 : 0) + (gd.b > 1 ? gd.b - 1 : 0);
        if (n <= p_cols) return st::core::make_error(ErrorCode::InsufficientData, "Insufficient observations for GLM.");

        std::unordered_map<std::string, size_t> p_idx, o_idx;
        for (size_t i = 0; i < gd.unique_parts.size(); ++i) p_idx[gd.unique_parts[i]] = i;
        for (size_t i = 0; i < gd.unique_ops.size(); ++i) o_idx[gd.unique_ops[i]] = i;

        Eigen::MatrixXd X = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(p_cols));
        Eigen::VectorXd y(static_cast<Eigen::Index>(n));
        for (size_t i = 0; i < n; ++i) {
            const Eigen::Index r = static_cast<Eigen::Index>(i);
            X(r, 0) = 1.0;
            const size_t pi = p_idx[gd.parts[i]];
            if (pi > 0) X(r, static_cast<Eigen::Index>(pi)) = 1.0;
            const size_t oi = o_idx[gd.operators[i]];
            if (oi > 0) X(r, static_cast<Eigen::Index>(gd.a + oi - 1)) = 1.0;
            y(r) = gd.values[i];
        }
        auto ols = st::math::fit_ols(X, y, true);
        if (!ols) return ols.error();

        // Residual variance estimates EV
        const double var_ev = ols->mse;

        // Compute Type I/III sequential SS for Part (given Op) and Op (given Part)
        Eigen::MatrixXd X_op = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(1 + (gd.b > 1 ? gd.b - 1 : 0)));
        Eigen::MatrixXd X_pt = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(1 + (gd.a > 1 ? gd.a - 1 : 0)));
        for (size_t i = 0; i < n; ++i) {
            const Eigen::Index r = static_cast<Eigen::Index>(i);
            X_op(r, 0) = 1.0; X_pt(r, 0) = 1.0;
            const size_t pi = p_idx[gd.parts[i]];
            if (pi > 0) X_pt(r, static_cast<Eigen::Index>(pi)) = 1.0;
            const size_t oi = o_idx[gd.operators[i]];
            if (oi > 0) X_op(r, static_cast<Eigen::Index>(oi)) = 1.0;
        }
        auto ols_op = st::math::fit_ols(X_op, y, true);
        auto ols_pt = st::math::fit_ols(X_pt, y, true);
        const double ss_part_adj = ols_op ? std::max(0.0, ols_op->sse - ols->sse) : 0.0;
        const double ss_op_adj = ols_pt ? std::max(0.0, ols_pt->sse - ols->sse) : 0.0;
        const double ms_part = (gd.a > 1) ? ss_part_adj / static_cast<double>(gd.a - 1) : 0.0;
        const double ms_op = (gd.b > 1) ? ss_op_adj / static_cast<double>(gd.b - 1) : 0.0;
        const double eff_n_per_part = static_cast<double>(n) / static_cast<double>(gd.a);
        const double eff_n_per_op = static_cast<double>(n) / static_cast<double>(gd.b);

        const double var_pv = std::max(0.0, (ms_part - var_ev) / eff_n_per_part);
        const double var_av = std::max(0.0, (ms_op - var_ev) / eff_n_per_op);

        return make_grr_output("GAGE_GLM", "Gage R&R (GLM Method)", var_ev, var_av, 0.0, var_pv, k_mult, tol);
    }
};

// =============================================================================
// 6. GAGE_ANALYTIC — Attribute / Analytic Gage Method (Bias & Repeatability)
// =============================================================================
class GageAnalyticProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGE_ANALYTIC", "Gage Analytic Method",
            "SPC/Gage Studies/Gage Analytic Method", "SPC",
            "Estimates attribute gage bias and repeatability using probit/logistic regression of pass/fail probability vs reference value.",
            "Gage Studies - Analytic Method.md",
            {"spc", "gage", "analytic", "attribute", "bias"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Reference", "Reference Value Column", InputKind::NumericColumn, true, "Known reference value of parts.", ""},
            {"AcceptCount", "Accept Count (or 0/1)", InputKind::NumericColumn, true, "Number accepted out of Trials.", ""},
            {"Trials", "Trials Column", InputKind::NumericColumn, false, "Total trials per part (default option).", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Trials", "Fixed Trials per Part", OptionKind::Double, 20.0, 1.0, 10000.0, true, {}, "Trials per part if column omitted."},
            {"Tolerance", "Specification Limit / Reference", OptionKind::Double, 0.0, -1e9, 1e9, true, {}, "Target transition limit."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "Analytic Gage Summary", OutputKind::Table, true, {}},
                {"plot", "Acceptance Probability Curve", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto r_res = require_column(db, req, "Reference");
        if (!r_res) return r_res.error();
        auto a_res = require_column(db, req, "AcceptCount");
        if (!a_res) return a_res.error();
        const std::string t_name = req.input_str("Trials");
        const auto* t_col = t_name.empty() ? nullptr : db.resolve_column(t_name);
        const double fixed_t = std::max(1.0, req.option_double("Trials", 20.0));

        std::vector<double> xref, prob, zprob;
        const size_t nrows = std::min((*r_res)->size(), (*a_res)->size());
        for (size_t i = 0; i < nrows; ++i) {
            if (req.is_row_excluded(i)) continue;
            const double xv = (*r_res)->as_double(i);
            const double av = (*a_res)->as_double(i);
            const double tv = t_col ? t_col->as_double(i) : fixed_t;
            if (!st::core::is_finite_data(xv) || !st::core::is_finite_data(av) || !st::core::is_finite_data(tv) || tv <= 0.0) continue;
            const double p = av / tv;
            xref.push_back(xv);
            prob.push_back(p);
            const double pc = std::clamp(p, 0.5 / (tv + 1.0), 1.0 - 0.5 / (tv + 1.0));
            zprob.push_back(st::math::normal_quantile(pc));
        }
        if (xref.size() < 3) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 3 reference levels.");

        Eigen::MatrixXd X(static_cast<Eigen::Index>(xref.size()), 2);
        Eigen::VectorXd y(static_cast<Eigen::Index>(xref.size()));
        for (size_t i = 0; i < xref.size(); ++i) {
            X(static_cast<Eigen::Index>(i), 0) = 1.0;
            X(static_cast<Eigen::Index>(i), 1) = xref[i];
            y(static_cast<Eigen::Index>(i)) = zprob[i];
        }
        auto ols = st::math::fit_ols(X, y, true);
        if (!ols) return ols.error();

        const double slope = ols->beta(1);
        const double intercept = ols->beta(0);
        const double mu_50 = (std::abs(slope) > 1e-12) ? (-intercept / slope) : 0.0;
        const double sigma_gage = (std::abs(slope) > 1e-12) ? (1.0 / std::abs(slope)) : 0.0;
        const double target = req.option_double("Tolerance", mu_50);
        const double bias = mu_50 - target;

        ProcedureOutput out;
        out.procedure_id = "GAGE_ANALYTIC";
        out.title = "Gage Analytic Method";
        out.scalars["mu_50"] = mu_50;
        out.scalars["bias"] = bias;
        out.scalars["sigma_gage"] = sigma_gage;
        out.scalars["r_squared"] = ols->r_squared;
        out.alert_status = "ok";
        out.analysis_summary = "Probit analytic gage study: 50% threshold=" + fmt_num(mu_50) +
                               ", bias=" + fmt_num(bias) + ", repeatability sigma=" + fmt_num(sigma_gage) + ".";

        out.tables.push_back(make_kv_table("summary", "Analytic Gage Summary", {
            {"Reference Levels", static_cast<int64_t>(xref.size())},
            {"50% Acceptance Threshold", mu_50},
            {"Target Limit", target},
            {"Estimated Bias", bias},
            {"Gage Repeatability (sigma)", sigma_gage},
            {"Probit R-Squared", ols->r_squared}
        }, out.analysis_summary));

        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Analytic Gage Acceptance Curve";
        plot.kind = PlotKind::Scatter;
        plot.x_label = "Reference Value";
        plot.y_label = "P(Accept)";
        plot.series.push_back({"Observed P(Accept)", PlotKind::Scatter, xref, prob, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 1.0, 6.0, true, false});
        out.plots.push_back(std::move(plot));
        return out;
    }
};

// =============================================================================
// 7. GAGE_RISK — Gage Misclassification Risk Analysis
// =============================================================================
class GageRiskProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGE_RISK", "Gage Risk Analysis",
            "SPC/Gage Studies/Gage Risk Analysis", "SPC",
            "Computes false-reject (producer risk) and false-accept (consumer risk) misclassification probabilities given process and gage sigma.",
            "Gage Studies - Risk Analysis Method.md",
            {"spc", "gage", "risk", "producer", "consumer"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"ProcessMean", "Process Mean", OptionKind::Double, 0.0, -1e9, 1e9, true, {}, "True product mean."},
            {"ProcessSigma", "Process Std Dev", OptionKind::Double, 1.0, 1e-6, 1e9, true, {}, "True product sigma."},
            {"GageSigma", "Gage Std Dev (GRR)", OptionKind::Double, 0.25, 1e-6, 1e9, true, {}, "Measurement error sigma."},
            {"LSL", "Lower Spec Limit (LSL)", OptionKind::Double, -3.0, -1e9, 1e9, true, {}, "Lower spec limit."},
            {"USL", "Upper Spec Limit (USL)", OptionKind::Double, 3.0, -1e9, 1e9, true, {}, "Upper spec limit."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "Risk Analysis Summary", OutputKind::Table, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook&, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        const double mu = req.option_double("ProcessMean", 0.0);
        const double sp = std::max(1e-9, req.option_double("ProcessSigma", 1.0));
        const double sg = std::max(1e-9, req.option_double("GageSigma", 0.25));
        const double lsl = req.option_double("LSL", -3.0);
        const double usl = req.option_double("USL", 3.0);
        if (usl <= lsl) return st::core::make_error(ErrorCode::InvalidArgument, "USL must exceed LSL.");

        // Numerical quadrature over true value X ~ N(mu, sp^2)
        constexpr int kSteps = 400;
        const double lo = mu - 5.5 * sp;
        const double hi = mu + 5.5 * sp;
        const double dx = (hi - lo) / kSteps;
        double p_good_accept = 0.0, p_good_reject = 0.0, p_bad_accept = 0.0, p_bad_reject = 0.0;
        for (int i = 0; i < kSteps; ++i) {
            const double x = lo + (i + 0.5) * dx;
            const double fx = st::math::normal_pdf(x, mu, sp) * dx;
            const double p_acc = st::math::normal_cdf(usl, x, sg) - st::math::normal_cdf(lsl, x, sg);
            const bool is_good = (x >= lsl && x <= usl);
            if (is_good) {
                p_good_accept += fx * p_acc;
                p_good_reject += fx * (1.0 - p_acc);
            } else {
                p_bad_accept += fx * p_acc;
                p_bad_reject += fx * (1.0 - p_acc);
            }
        }
        const double alpha_cond = (p_good_accept + p_good_reject > 0.0) ? p_good_reject / (p_good_accept + p_good_reject) : 0.0;
        const double beta_cond = (p_bad_accept + p_bad_reject > 0.0) ? p_bad_accept / (p_bad_accept + p_bad_reject) : 0.0;

        ProcedureOutput out;
        out.procedure_id = "GAGE_RISK";
        out.title = "Gage Risk Analysis";
        out.scalars["false_reject_pct"] = p_good_reject * 100.0;
        out.scalars["false_accept_pct"] = p_bad_accept * 100.0;
        out.scalars["producer_risk"] = alpha_cond;
        out.scalars["consumer_risk"] = beta_cond;
        out.scalars["pt_ratio"] = sg / sp;
        out.alert_status = (p_bad_accept > 0.01) ? "alert" : (p_good_reject > 0.02 ? "warning" : "ok");
        out.analysis_summary = "Gage risk: P(False Reject)=" + fmt_num(p_good_reject * 100.0) +
                               "%, P(False Accept)=" + fmt_num(p_bad_accept * 100.0) + "%.";

        out.tables.push_back(make_kv_table("summary", "Misclassification Risk Summary", {
            {"Process Mean", mu},
            {"Process Sigma", sp},
            {"Gage Sigma (GRR)", sg},
            {"Sigma Ratio (GRR/PV)", sg / sp},
            {"P(Good & Accept) %", p_good_accept * 100.0},
            {"P(Good & Reject) — False Alarm %", p_good_reject * 100.0},
            {"P(Bad & Accept) — Escape %", p_bad_accept * 100.0},
            {"P(Bad & Reject) %", p_bad_reject * 100.0},
            {"Conditional Producer Risk (P(Rej|Good))", alpha_cond},
            {"Conditional Consumer Risk (P(Acc|Bad))", beta_cond}
        }, out.analysis_summary));
        return out;
    }
};

// =============================================================================
// 8. GAGE_SIGNAL — Gage Signal Theory (SNR, Discrimination Ratio, ICC)
// =============================================================================
class GageSignalProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGE_SIGNAL", "Gage Signal Theory Method",
            "SPC/Gage Studies/Gage Signal Theory", "SPC",
            "Computes signal-to-noise ratio (SNR), intraclass correlation (ICC), and discrimination ratio (DR) for a measurement system.",
            "Gage Studies - Signal Theory Method.md",
            {"spc", "gage", "signal", "snr", "discrimination ratio"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Measurement", "Measurement Column", InputKind::NumericColumn, true, "Measured values.", ""},
            {"Part", "Part Column", InputKind::AnyColumn, true, "Part IDs.", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "Signal Theory Summary", OutputKind::Table, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto gd_res = extract_gage_data(db, req, false);
        if (!gd_res) return gd_res.error();
        const auto& gd = *gd_res;

        // One-way ANOVA between parts vs within parts
        std::map<std::string, std::vector<double>> by_part;
        for (size_t i = 0; i < gd.values.size(); ++i) by_part[gd.parts[i]].push_back(gd.values[i]);
        const double gmean = st::math::compute_summary_stats(gd.values).mean;
        double ss_b = 0.0, ss_w = 0.0;
        const double N = static_cast<double>(gd.values.size());
        const double k = static_cast<double>(by_part.size());
        for (const auto& entry : by_part) {
            const auto& vals = entry.second;
            const auto ss = st::math::compute_summary_stats(vals);
            ss_b += static_cast<double>(vals.size()) * (ss.mean - gmean) * (ss.mean - gmean);
            for (double v : vals) ss_w += (v - ss.mean) * (v - ss.mean);
        }
        const double df_b = std::max(1.0, k - 1.0);
        const double df_w = std::max(1.0, N - k);
        const double ms_b = ss_b / df_b;
        const double ms_w = ss_w / df_w;
        const double n_avg = N / k;
        const double var_e = ms_w;
        const double var_p = std::max(0.0, (ms_b - ms_w) / n_avg);
        const double var_t = var_p + var_e;
        const double icc = (var_t > 0.0) ? var_p / var_t : 0.0;
        const double snr = (var_e > 0.0) ? std::sqrt(var_p / var_e) : 999.0;
        const double dr = (var_e > 0.0) ? std::sqrt(2.0 * var_p / var_e + 1.0) : 999.0;

        ProcedureOutput out;
        out.procedure_id = "GAGE_SIGNAL";
        out.title = "Gage Signal Theory Method";
        out.scalars["icc"] = icc;
        out.scalars["snr"] = snr;
        out.scalars["discrimination_ratio"] = dr;
        out.scalars["var_part"] = var_p;
        out.scalars["var_error"] = var_e;
        out.alert_status = (dr < 2.0) ? "alert" : (dr < 4.0 ? "warning" : "ok");
        out.analysis_summary = "Signal theory: ICC=" + fmt_num(icc) + ", SNR=" + fmt_num(snr) +
                               ", Discrimination Ratio=" + fmt_num(dr) + ".";

        out.tables.push_back(make_kv_table("summary", "Signal Theory Metrics", {
            {"Parts (k)", static_cast<int64_t>(k)},
            {"Total Measurements (N)", static_cast<int64_t>(N)},
            {"Part Variance (Signal)", var_p},
            {"Gage Variance (Noise)", var_e},
            {"Intraclass Correlation (ICC)", icc},
            {"Signal-to-Noise Ratio (SNR)", snr},
            {"Discrimination Ratio (DR)", dr}
        }, out.analysis_summary));
        return out;
    }
};

// =============================================================================
// 9. GAGELINEARITY — Gage Linearity and Bias Regression
// =============================================================================
class GageLinearityProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGELINEARITY", "Gage Linearity and Accuracy",
            "SPC/Gage Studies/Gage Linearity and Bias", "SPC",
            "OLS regression of measurement bias (Measured - Reference) versus Reference value.",
            "Gage Linearity and Accuracy.md",
            {"spc", "gage", "linearity", "bias", "accuracy"},
            {"LINEARITY"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Reference", "Reference Value Column", InputKind::NumericColumn, true, "Master/reference values.", ""},
            {"Measurement", "Measured Value Column", InputKind::NumericColumn, true, "Observed gage measurements.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Tolerance", "Tolerance / Process Variation (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Used for %Linearity and %Bias."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "Linearity & Bias Summary", OutputKind::Table, true, {}},
                {"plot", "Linearity Plot", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto ref_res = require_column(db, req, "Reference");
        if (!ref_res) return ref_res.error();
        auto m_res = require_column(db, req, "Measurement");
        if (!m_res) return m_res.error();
        const auto paired = extract_paired_numeric(**ref_res, **m_res, req);
        const size_t n = paired.x.size();
        if (n < 3) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 3 paired observations.");

        std::vector<double> bias(n);
        Eigen::MatrixXd X(static_cast<Eigen::Index>(n), 2);
        Eigen::VectorXd y(static_cast<Eigen::Index>(n));
        for (size_t i = 0; i < n; ++i) {
            bias[i] = paired.y[i] - paired.x[i];
            X(static_cast<Eigen::Index>(i), 0) = 1.0;
            X(static_cast<Eigen::Index>(i), 1) = paired.x[i];
            y(static_cast<Eigen::Index>(i)) = bias[i];
        }
        auto ols = st::math::fit_ols(X, y, true);
        if (!ols) return ols.error();

        const auto tol = opt_double_if_present(req, "Tolerance");
        const double avg_bias = st::math::compute_summary_stats(bias).mean;
        const double slope = ols->beta(1);
        const double intercept = ols->beta(0);
        const double linearity = (tol && *tol > 0.0) ? std::abs(slope) * (*tol) : std::numeric_limits<double>::quiet_NaN();
        const double pct_lin = (tol && *tol > 0.0) ? std::abs(slope) * 100.0 : std::numeric_limits<double>::quiet_NaN();
        const double pct_bias = (tol && *tol > 0.0) ? std::abs(avg_bias) / (*tol) * 100.0 : std::numeric_limits<double>::quiet_NaN();

        ProcedureOutput out;
        out.procedure_id = "GAGELINEARITY";
        out.title = "Gage Linearity and Accuracy";
        out.scalars["slope"] = slope;
        out.scalars["intercept"] = intercept;
        out.scalars["avg_bias"] = avg_bias;
        out.scalars["slope_pvalue"] = ols->p_value(1);
        out.scalars["r_squared"] = ols->r_squared;
        if (std::isfinite(linearity)) out.scalars["linearity"] = linearity;
        if (std::isfinite(pct_lin)) out.scalars["pct_linearity"] = pct_lin;
        out.alert_status = (ols->p_value(1) < 0.05) ? "warning" : "ok";
        out.analysis_summary = "Bias = " + fmt_num(intercept) + " + " + fmt_num(slope) +
                               "*Ref (R^2=" + fmt_num(ols->r_squared) +
                               ", p_slope=" + fmt_num(ols->p_value(1)) + ").";

        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Average Bias", avg_bias},
            {"Intercept", intercept},
            {"Slope (Linearity Error)", slope},
            {"Slope SE", ols->std_error(1)},
            {"Slope t-stat", ols->t_stat(1)},
            {"Slope p-value", ols->p_value(1)},
            {"R-Squared", ols->r_squared}
        };
        if (std::isfinite(linearity)) {
            kv.push_back({"Linearity (|slope|*Tol)", linearity});
            kv.push_back({"% Linearity", pct_lin});
            kv.push_back({"% Bias", pct_bias});
        }
        out.tables.push_back(make_kv_table("summary", "Linearity & Bias Summary", kv, out.analysis_summary));

        std::vector<double> fit_y(n);
        for (size_t i = 0; i < n; ++i) fit_y[i] = ols->fitted(static_cast<Eigen::Index>(i));
        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Gage Linearity Plot (Bias vs Reference)";
        plot.kind = PlotKind::Scatter;
        plot.x_label = "Reference";
        plot.y_label = "Bias (Measured - Reference)";
        plot.series.push_back({"Observed Bias", PlotKind::Scatter, paired.x, bias, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 1.0, 6.0, true, false});
        plot.series.push_back({"Regression Fit", PlotKind::Line, paired.x, fit_y, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "solid", 2.0, 0.0, false, true});
        plot.ref_lines.push_back({true, 0.0, "Zero Bias", "#16A34A", "dash"});
        out.plots.push_back(std::move(plot));
        return out;
    }
};

}  // namespace

void register_gage_procs(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<GageSetupProc>());
    registry.register_procedure(std::make_shared<GageAnovaProc>());
    registry.register_procedure(std::make_shared<GageAvgRangeProc>());
    registry.register_procedure(std::make_shared<GageRangeProc>());
    registry.register_procedure(std::make_shared<GageGlmProc>());
    registry.register_procedure(std::make_shared<GageAnalyticProc>());
    registry.register_procedure(std::make_shared<GageRiskProc>());
    registry.register_procedure(std::make_shared<GageSignalProc>());
    registry.register_procedure(std::make_shared<GageLinearityProc>());
}

}  // namespace st::proc::spc
