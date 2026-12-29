#include "spc_common.hpp"

#include <array>
#include <cctype>
#include <cmath>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <tuple>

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

// One measurement with its part and operator.
struct GageReading {
    size_t row;
    std::string part;
    std::string op;
    double value;
};

// Appraiser name from the columns that hold their trials: "A_1", "A_2" give "A".
std::string appraiser_name(const std::vector<std::string>& columns) {
    std::string name = columns.front();
    if (columns.size() == 1) return name;
    for (const auto& c : columns) {
        size_t same = 0;
        while (same < std::min(name.size(), c.size()) && name[same] == c[same]) ++same;
        name.resize(same);
    }
    while (!name.empty() && std::string(" _-.:#").find(name.back()) != std::string::npos) name.pop_back();
    return name;
}

// Reads either layout: one Measurement column with Part and Operator code columns, or one row
// per part with several Measurement columns, equal consecutive groups of which belong to the
// same appraiser (option Operators).
Result<std::vector<GageReading>> read_gage_study(const DataBook& db, const ProcedureRequest& req) {
    OptionReader opt(req);
    const int n_ops = opt.integer("Operators", 0, 0, 100);
    if (opt.failed()) return opt.error();
    const std::string key = req.input_str("Measurement").empty() ? "Data" : "Measurement";
    const auto names = req.input_list(key);
    std::vector<GageReading> out;

    if (names.size() <= 1) {
        if (n_ops > 0) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "The number of operators applies to data with one row per part and several measurement columns.");
        }
        auto m_res = require_column(db, req, key);
        if (!m_res) return m_res.error();
        auto p_res = require_column(db, req, "Part");
        if (!p_res) return p_res.error();
        auto o_res = require_column(db, req, "Operator");
        if (!o_res) return o_res.error();
        const size_t nrows = std::min({(*m_res)->size(), (*p_res)->size(), (*o_res)->size()});
        for (size_t i = 0; i < nrows; ++i) {
            if (req.is_row_excluded(i) || (*p_res)->is_missing(i) || (*o_res)->is_missing(i)) continue;
            const double y = (*m_res)->as_double(i);
            if (st::core::is_finite_data(y)) out.push_back({i, (*p_res)->as_string(i), (*o_res)->as_string(i), y});
        }
        return out;
    }

    if (!req.input_str("Operator").empty()) {
        return st::core::make_error(ErrorCode::InvalidArgument,
            "With one row per part the operators follow from the measurement columns; leave the Operator column blank.");
    }
    if (n_ops < 1 || names.size() % static_cast<size_t>(n_ops) != 0) {
        return st::core::make_error(ErrorCode::InvalidArgument,
            "With one row per part, set Operators to the number of appraisers; it must divide the number of measurement columns (" +
            std::to_string(names.size()) + ").");
    }
    auto p_res = optional_column(db, req, "Part");
    if (!p_res) return p_res.error();
    const auto* part_col = *p_res;
    const size_t trials = names.size() / static_cast<size_t>(n_ops);
    std::vector<const st::model::Column*> cols;
    size_t nrows = 0;
    for (const auto& name : names) {
        const auto* c = db.resolve_column(name);
        if (!c) return st::core::make_error(ErrorCode::InvalidArgument, "Column not found: " + name);
        cols.push_back(c);
        nrows = std::max(nrows, c->size());
    }
    std::vector<std::string> ops;
    for (size_t j = 0; j < names.size(); j += trials) {
        const auto first = names.begin() + static_cast<std::ptrdiff_t>(j);
        ops.push_back(appraiser_name({first, first + static_cast<std::ptrdiff_t>(trials)}));
    }
    std::set<std::string> distinct(ops.begin(), ops.end());
    if (distinct.size() != ops.size() || distinct.count("") > 0) {
        for (size_t o = 0; o < ops.size(); ++o) ops[o] = std::to_string(o + 1);
    }
    for (size_t i = 0; i < nrows; ++i) {
        if (req.is_row_excluded(i)) continue;
        if (part_col && (i >= part_col->size() || part_col->is_missing(i))) continue;
        const std::string part = part_col ? part_col->as_string(i) : std::to_string(i + 1);
        for (size_t j = 0; j < cols.size(); ++j) {
            const double y = i < cols[j]->size() ? cols[j]->as_double(i) : std::numeric_limits<double>::quiet_NaN();
            if (st::core::is_finite_data(y)) out.push_back({i, part, ops[j / trials], y});
        }
    }
    return out;
}

OptionSpec operators_option() {
    return {"Operators", "Number of Operators (one row per part)", OptionKind::Int, 0, 0.0, 100.0, true, {},
            "Only for data with one row per part: the number of appraisers. Consecutive measurement columns in equal groups "
            "belong to the same appraiser. 0 when the data have Part and Operator columns."};
}

Result<GageData> extract_gage_data(const DataBook& db, const ProcedureRequest& req) {
    auto readings = read_gage_study(db, req);
    if (!readings) return readings.error();

    GageData gd;
    std::set<std::string> pset, oset;
    for (const auto& r : *readings) {
        gd.parts.push_back(r.part);
        gd.operators.push_back(r.op);
        gd.values.push_back(r.value);
        gd.cells[{r.part, r.op}].push_back(r.value);
        pset.insert(r.part);
        oset.insert(r.op);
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

// The ANOVA and range methods need the same number of trials in every part x operator cell.
std::optional<st::core::Error> require_balanced(const GageData& gd, const std::string& advice) {
    if (gd.b < 2) {
        return st::core::make_error(ErrorCode::InsufficientData,
                                    "Need at least 2 operators to estimate reproducibility.");
    }
    if (gd.balanced) return std::nullopt;
    std::string cells;
    int listed = 0;
    for (const auto& p : gd.unique_parts) {
        for (const auto& o : gd.unique_ops) {
            const auto it = gd.cells.find({p, o});
            const size_t n = it == gd.cells.end() ? 0 : it->second.size();
            if (n == gd.r_max) continue;
            if (++listed <= 5) {
                cells += (cells.empty() ? "" : ", ");
                cells += "part " + p + " / operator " + o + " has " + std::to_string(n);
            }
        }
    }
    if (listed > 5) cells += ", and " + std::to_string(listed - 5) + " more cells";
    return st::core::make_error(ErrorCode::InvalidArgument,
        "This method needs the same number of trials in every part x operator cell. Expected " +
        std::to_string(gd.r_max) + ", but " + cells + "." + advice);
}

// Sums of squares below this are rounding noise of the measured values.
double noise_floor(const std::vector<double>& values) {
    double magnitude = 0.0;
    for (double v : values) magnitude = std::max(magnitude, std::abs(v));
    return 1e-28 * static_cast<double>(values.size()) * magnitude * magnitude;
}

// d2* of Duncan (1986) for the average of t ranges of s values each, by the approximation
// the specification gives: d2* = d2 (1 + 1/(4v)), v = 1 / (-2 + 2 sqrt(1 + 2 (d3/d2)^2 / t)).
double d2_star(size_t s, size_t t) {
    const int size = static_cast<int>(s);
    const double cv = const_d3(size) / const_d2(size);
    const double inv_v = -2.0 + 2.0 * std::sqrt(1.0 + 2.0 * cv * cv / static_cast<double>(t));
    return const_d2(size) * (1.0 + 0.25 * inv_v);
}

struct FTest {
    double ms{0.0};
    CellValue f{std::monostate{}};
    CellValue p{std::monostate{}};
    std::optional<double> p_value;
};

// F ratio with its upper tail. A zero denominator gives F = infinity and p = 0; 0/0 is not computable.
FTest f_test(double ms, double df, double ms_den, double df_den) {
    FTest t;
    t.ms = ms;
    if (!(df > 0.0) || !(df_den > 0.0) || (ms == 0.0 && ms_den == 0.0)) return t;
    if (ms_den == 0.0) {
        t.f = std::numeric_limits<double>::infinity();
        t.p_value = 0.0;
    } else {
        t.f = ms / ms_den;
        t.p_value = ms == 0.0 ? 1.0 : st::math::f_sf(ms / ms_den, df, df_den);
    }
    t.p = *t.p_value;
    return t;
}

using NamedVariance = std::pair<std::string, double>;

// Estimated variance components of a gage study. Negative estimates count as zero.
struct GrrComponents {
    double repeatability{0.0};
    std::vector<NamedVariance> reproducibility;    // operators and other factors
    std::vector<NamedVariance> part_interactions;  // of those factors with parts
    std::vector<NamedVariance> parts;
    bool interactions_in_reproducibility{true};    // otherwise a line of their own; part of R&R either way
    std::optional<double> process_sigma;           // known total variation
    double ndc_factor{1.41};
    bool percent_of_rr{false};                     // add the %R&R column
};

Result<ProcedureOutput> make_grr_output(
    const std::string& id,
    const std::string& title,
    GrrComponents parts,
    double k_mult,
    std::optional<double> tol,
    std::vector<TableOutput> extra_tables = {}) {
    const auto total = [](std::vector<NamedVariance>& list) {
        double sum = 0.0;
        for (auto& c : list) {
            c.second = std::max(0.0, c.second);
            sum += c.second;
        }
        return sum;
    };
    const double var_ev = std::max(0.0, parts.repeatability);
    const double var_av = total(parts.reproducibility);
    const double var_int = total(parts.part_interactions);
    double var_pv = total(parts.parts);
    const double var_op_total = parts.interactions_in_reproducibility ? var_av + var_int : var_av;
    const double var_grr = var_ev + var_av + var_int;
    if (parts.process_sigma) {
        var_pv = *parts.process_sigma * *parts.process_sigma - var_grr;
        if (!(var_pv >= 0.0)) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "The process sigma is smaller than the estimated measurement error (" + fmt_num(std::sqrt(var_grr), 6) + ").");
        }
        parts.parts.clear();
    }
    const double var_tv = var_grr + var_pv;
    if (!(var_tv > 0.0)) {
        return st::core::make_error(ErrorCode::InsufficientData,
            "The measurements show no variation, so the measurement system cannot be assessed.");
    }

    const double sd_ev = std::sqrt(var_ev);
    const double sd_grr = std::sqrt(var_grr);
    const double sd_pv = std::sqrt(var_pv);
    const double sd_tv = std::sqrt(var_tv);

    // Not computable without measurement variation.
    const std::optional<double> ndc =
        (sd_grr > 0.0) ? std::optional<double>(std::max(1.0, std::floor(parts.ndc_factor * sd_pv / sd_grr))) : std::nullopt;

    TableOutput vt;
    vt.key = "components";
    vt.title = "Gage R&R Variance Components";
    vt.headers = {"Source", "Variance", "%Contrib", "StdDev", "StudyVar (" + fmt_num(k_mult, 2) + "*SD)", "%StudyVar", "%Tolerance"};
    if (parts.percent_of_rr) vt.headers.push_back("%R&R");
    auto add_row = [&](const std::string& name, double var_c, double sd_c) {
        const double pct_c = (var_tv > 0.0) ? 100.0 * var_c / var_tv : 0.0;
        const double sv = k_mult * sd_c;
        const double pct_sv = (sd_tv > 0.0) ? 100.0 * sd_c / sd_tv : 0.0;
        CellValue pct_tol = std::monostate{};
        if (tol && *tol > 0.0) pct_tol = 100.0 * sv / *tol;
        vt.rows.push_back({name, var_c, pct_c, sd_c, sv, pct_sv, pct_tol});
        if (parts.percent_of_rr) {
            const bool within = name[0] == ' ' && !name.starts_with("    Parts:") && var_grr > 0.0;
            vt.rows.back().push_back(within ? CellValue{100.0 * var_c / var_grr} : CellValue{std::monostate{}});
        }
    };
    add_row("Total Gage R&R", var_grr, sd_grr);
    add_row("  Repeatability (EV)", var_ev, sd_ev);
    add_row(parts.interactions_in_reproducibility ? "  Reproducibility (AV+Int)" : "  Reproducibility", var_op_total,
            std::sqrt(var_op_total));
    const auto add_rows = [&](const std::vector<NamedVariance>& list, const std::string& indent) {
        for (const auto& [name, v] : list) add_row(indent + name, v, std::sqrt(v));
    };
    add_rows(parts.reproducibility, "    ");
    if (parts.interactions_in_reproducibility) {
        add_rows(parts.part_interactions, "    ");
    } else if (!parts.part_interactions.empty()) {
        add_row("  Interactions with Parts", var_int, std::sqrt(var_int));
        add_rows(parts.part_interactions, "    ");
    }
    add_row("Part-to-Part (PV)", var_pv, sd_pv);
    if (parts.parts.size() > 1) add_rows(parts.parts, "    Parts: ");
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
    if (ndc) {
        out.scalars["ndc"] = *ndc;
        vt.footnotes.push_back("Number of distinct categories (ndc): " + fmt_num(*ndc, 6));
        const double spread = k_mult * sd_grr;
        if (parts.percent_of_rr && tol) {
            // Observed part variation replaced by the tolerance less the measurement error.
            if (*tol > spread) {
                const double alt = std::max(1.0, std::floor(std::sqrt(2.0) * std::sqrt(*tol * *tol - spread * spread) / spread));
                out.scalars["ndc_tolerance"] = alt;
                vt.footnotes.push_back("Number of distinct categories based on the tolerance: " + fmt_num(alt, 6));
            } else {
                vt.footnotes.push_back("The measurement error is wider than the tolerance, so ndc cannot be based on it.");
            }
        }
    } else {
        out.warnings.push_back("Repeated measurements are identical. The gage resolution may be too coarse to show "
                               "measurement error, and the number of distinct categories is not computable.");
    }
    out.alert_status = (pct_grr_sv > 30.0) ? "alert" : (pct_grr_sv > 10.0 ? "warning" : "ok");
    out.analysis_summary = title + ": %StudyVar(GRR) = " + fmt_num(pct_grr_sv) + "%, ndc = " +
                           (ndc ? fmt_num(*ndc, 6) : std::string("not computable")) + " (" +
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

// Study of operators and parts only.
GrrComponents crossed_components(double var_ev, double var_av, double var_int, double var_pv) {
    GrrComponents c;
    c.repeatability = var_ev;
    if (var_av > 0.0 || var_int > 0.0) c.reproducibility.push_back({"Operator (AV)", var_av});
    if (var_int > 0.0) c.part_interactions.push_back({"Part x Operator", var_int});
    c.parts.push_back({"Part", var_pv});
    return c;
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
        OptionReader opt(req);
        const int parts = opt.integer("Parts", 10, 2, 50);
        const int ops = opt.integer("Operators", 3, 1, 10);
        const int reps = opt.integer("Replicates", 2, 1, 10);
        const bool randomize = opt.flag("Randomize", true);
        const uint32_t seed = static_cast<uint32_t>(opt.integer("Seed", 42, 0, 1000000));
        if (opt.failed()) return opt.error();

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
            {"Measurement", "Measurement Column(s)", InputKind::NumericColumnList, true, "Measured values. One column, or several columns with one row per part.", ""},
            {"Part", "Part Column", InputKind::AnyColumn, false, "Part identifiers. Optional only with one row per part.", ""},
            {"Operator", "Operator Column", InputKind::AnyColumn, false, "Operator/appraiser identifiers. Leave blank with one row per part.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            operators_option(),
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
        auto gd_res = extract_gage_data(db, req);
        if (!gd_res) return gd_res.error();
        const auto& gd = *gd_res;
        if (const auto err = require_balanced(gd, " Use the GLM method for unbalanced data.")) return *err;

        OptionReader opt(req);
        const double k_mult = opt.number("StudyVarMult", 6.0, 1.0, 10.0);
        const auto tol = opt.optional_positive("Tolerance");
        const double alpha_int = opt.number("AlphaInteraction", 0.05, 0.001, 0.5);
        if (opt.failed()) return opt.error();

        const double N = static_cast<double>(gd.values.size());
        const double da = static_cast<double>(gd.a);
        const double db_op = static_cast<double>(gd.b);
        const double dr = static_cast<double>(gd.r_min);

        const double g_mean = st::math::compute_summary_stats(gd.values).mean;
        std::map<std::string, double> p_mean, o_mean;
        for (size_t i = 0; i < gd.values.size(); ++i) {
            p_mean[gd.parts[i]] += (gd.values[i] - g_mean) / (db_op * dr);
            o_mean[gd.operators[i]] += (gd.values[i] - g_mean) / (da * dr);
        }
        const double noise = noise_floor(gd.values);
        const auto clean = [&](double ss) { return ss <= noise ? 0.0 : ss; };

        // Effects are deviations from the grand mean.
        double ss_part = 0.0, ss_op = 0.0, ss_int = 0.0, ss_err = 0.0;
        for (const auto& [p, m] : p_mean) ss_part += db_op * dr * m * m;
        for (const auto& [o, m] : o_mean) ss_op += da * dr * m * m;
        for (const auto& [key, vals] : gd.cells) {
            const double cmean = st::math::compute_summary_stats(vals).mean;
            const double effect = (cmean - g_mean) - p_mean[key.first] - o_mean[key.second];
            ss_int += dr * effect * effect;
            for (double v : vals) ss_err += (v - cmean) * (v - cmean);
        }
        ss_part = clean(ss_part);
        ss_op = clean(ss_op);
        ss_int = clean(ss_int);
        ss_err = clean(ss_err);
        const double df_part = da - 1.0;
        const double df_op = db_op - 1.0;
        const double df_int = df_part * df_op;
        const double df_err = N - da * db_op;
        const double ms_err = (df_err > 0.0) ? ss_err / df_err : 0.0;

        const FTest t_int = f_test(ss_int / df_int, df_int, ms_err, df_err);
        // Without replicates the interaction is the only estimate of repeatability.
        const bool pool_int = !t_int.p_value || *t_int.p_value > alpha_int;
        const double ms_den = pool_int ? (ss_err + ss_int) / (df_err + df_int) : t_int.ms;
        const double df_den = pool_int ? df_err + df_int : df_int;
        const FTest t_part = f_test(ss_part / df_part, df_part, ms_den, df_den);
        const FTest t_op = f_test(ss_op / df_op, df_op, ms_den, df_den);

        const double var_ev = pool_int ? ms_den : ms_err;
        const double var_int = pool_int ? 0.0 : (t_int.ms - ms_err) / dr;
        const double var_av = (t_op.ms - ms_den) / (da * dr);
        const double var_pv = (t_part.ms - ms_den) / (db_op * dr);

        TableOutput anova;
        anova.key = "anova";
        anova.title = "Two-Way ANOVA Table";
        anova.headers = {"Source", "DF", "SS", "MS", "F", "p-value"};
        anova.rows.push_back({"Part", static_cast<int64_t>(df_part), ss_part, t_part.ms, t_part.f, t_part.p});
        anova.rows.push_back({"Operator", static_cast<int64_t>(df_op), ss_op, t_op.ms, t_op.f, t_op.p});
        anova.rows.push_back({"Part x Operator", static_cast<int64_t>(df_int), ss_int, t_int.ms, t_int.f, t_int.p});
        anova.rows.push_back({"Repeatability (Error)", static_cast<int64_t>(df_err), ss_err,
                              df_err > 0.0 ? CellValue{ms_err} : CellValue{std::monostate{}}, std::monostate{}, std::monostate{}});
        anova.rows.push_back({"Total", static_cast<int64_t>(N - 1.0), ss_part + ss_op + ss_int + ss_err,
                              std::monostate{}, std::monostate{}, std::monostate{}});
        if (df_err <= 0.0) {
            anova.footnotes.push_back("There is one trial per cell, so repeatability is estimated from the "
                                      "Part x Operator interaction and the two cannot be separated.");
        } else if (pool_int) {
            anova.footnotes.push_back("Part x Operator interaction pooled into error term (p > " + fmt_num(alpha_int, 3) + ").");
        }

        return make_grr_output("GAGE_ANOVA", "Gage R&R (ANOVA Method)", crossed_components(var_ev, var_av, var_int, var_pv),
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
            {"Measurement", "Measurement Column(s)", InputKind::NumericColumnList, true, "Measured values. One column, or several columns with one row per part.", ""},
            {"Part", "Part Column", InputKind::AnyColumn, false, "Part IDs. Optional only with one row per part.", ""},
            {"Operator", "Operator Column", InputKind::AnyColumn, false, "Operator IDs. Leave blank with one row per part.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            operators_option(),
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
        auto gd_res = extract_gage_data(db, req);
        if (!gd_res) return gd_res.error();
        const auto& gd = *gd_res;
        OptionReader opt(req);
        const double k_mult = opt.number("StudyVarMult", 6.0, 1.0, 10.0);
        const auto tol = opt.optional_positive("Tolerance");
        if (opt.failed()) return opt.error();

        if (const auto err = require_balanced(gd, " Use the GLM method for unbalanced data.")) return *err;
        const size_t r = gd.r_min;
        if (r < 2) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "Need at least 2 trials per part and operator to estimate repeatability.");
        }

        // Repeatability from the average range of the part x operator cells.
        double r_sum = 0.0;
        for (const auto& entry : gd.cells) r_sum += st::math::compute_summary_stats(entry.second).range;
        const double cells = static_cast<double>(gd.a * gd.b);
        const double ev = r_sum / cells / d2_star(r, gd.a * gd.b);

        // Range of the averages taken over one factor.
        const auto range_of_means = [&](const std::vector<std::string>& levels, const std::vector<std::string>& codes) {
            std::map<std::string, double> sums;
            for (size_t i = 0; i < codes.size(); ++i) sums[codes[i]] += gd.values[i];
            const double n = static_cast<double>(gd.values.size() / levels.size());
            double lo = std::numeric_limits<double>::infinity(), hi = -lo;
            for (const auto& entry : sums) {
                lo = std::min(lo, entry.second / n);
                hi = std::max(hi, entry.second / n);
            }
            return hi - lo;
        };
        const double av = range_of_means(gd.unique_ops, gd.operators) / d2_star(gd.b, 1);
        const double av2 = av * av - ev * ev / static_cast<double>(gd.a * r);
        const double pv = range_of_means(gd.unique_parts, gd.parts) / d2_star(gd.a, 1);

        return make_grr_output("GAGE_AVGRANGE", "Gage R&R (Average and Range)",
                               crossed_components(ev * ev, av2, 0.0, pv * pv), k_mult, tol);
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
            {"Measurement", "Measurement Column(s)", InputKind::NumericColumnList, true, "Measured values. One column, or several columns with one row per part.", ""},
            {"Part", "Part Column", InputKind::AnyColumn, false, "Part IDs. Optional only with one row per part.", ""},
            {"Operator", "Operator Column", InputKind::AnyColumn, false, "Operator IDs. Leave blank with one row per part.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            operators_option(),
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
        auto gd_res = extract_gage_data(db, req);
        if (!gd_res) return gd_res.error();
        const auto& gd = *gd_res;
        OptionReader opt(req);
        const double k_mult = opt.number("StudyVarMult", 6.0, 1.0, 10.0);
        const auto tol = opt.optional_positive("Tolerance");
        if (opt.failed()) return opt.error();

        if (const auto err = require_balanced(gd, "")) return *err;
        if (gd.r_min != 1) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "The range method needs exactly one measurement of each part by each operator. "
                "Use the average and range or the ANOVA method for repeated trials.");
        }
        double r_sum = 0.0;
        for (const auto& p : gd.unique_parts) {
            double lo = std::numeric_limits<double>::infinity(), hi = -lo;
            for (const auto& o : gd.unique_ops) {
                const double v = gd.cells.at({p, o}).front();
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            r_sum += hi - lo;
        }
        const double sd_grr = r_sum / static_cast<double>(gd.a) / d2_star(gd.b, gd.a);
        const double sd_tv = st::math::compute_summary_stats(gd.values).stddev;
        const double var_pv = std::max(0.0, sd_tv * sd_tv - sd_grr * sd_grr);

        return make_grr_output("GAGE_RANGE", "Gage R&R (Range Method)",
                               crossed_components(sd_grr * sd_grr, 0.0, 0.0, var_pv), k_mult, tol);
    }
};

// =============================================================================
// 5. GAGE_GLM — Gage R&R from a general linear model, for unbalanced and nested studies
// =============================================================================
struct GlmFactor {
    std::string name;
    std::vector<int> level;  // of each reading
    int levels{0};
    bool fixed{false};
};

// "A*B" crosses factors, "C(B A)" nests C within the combinations of B and A. Both have one
// column per combination of all factors involved; they differ in the terms fitted besides them.
struct GlmEffect {
    std::vector<size_t> own;     // sorted factor numbers
    std::vector<size_t> within;
    std::vector<size_t> all;     // own and within
    bool fixed{false};           // no random factor is involved
    std::string name;
};

constexpr size_t kOperator = 0;
constexpr size_t kPart = 1;

std::string factor_letter(size_t f) { return std::string(1, static_cast<char>('A' + f)); }

std::optional<size_t> factor_of_letter(char c, size_t count) {
    const char up = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (up < 'A' || static_cast<size_t>(up - 'A') >= count) return std::nullopt;
    return static_cast<size_t>(up - 'A');
}

// Reads the effects of the model: terms separated by commas, semicolons, line breaks or blanks.
Result<std::vector<GlmEffect>> parse_effects(const std::string& text, const std::vector<GlmFactor>& factors) {
    const auto bad = [&](const std::string& term, const std::string& why) {
        std::string legend;
        for (size_t f = 0; f < factors.size(); ++f) legend += (f ? ", " : "") + factor_letter(f) + " = " + factors[f].name;
        return st::core::make_error(ErrorCode::InvalidArgument,
            "Effects: '" + term + "' " + why + ". Write terms such as A, A*C or C(B A), with " + legend + ".");
    };
    std::vector<std::string> terms(1);
    int depth = 0;
    for (char c : text) {
        if (c == '(') ++depth;
        if (c == ')') --depth;
        const bool blank = std::isspace(static_cast<unsigned char>(c)) != 0;
        if (depth <= 0 && (c == ',' || c == ';' || blank)) terms.emplace_back();
        else terms.back() += c;
    }
    std::erase(terms, std::string());

    std::vector<GlmEffect> out;
    std::set<std::vector<size_t>> seen;
    for (const auto& term : terms) {
        GlmEffect e;
        const size_t open = term.find('(');
        const std::string head = term.substr(0, open);
        std::string nest;
        if (open != std::string::npos) {
            if (term.back() != ')' || term.find('(', open + 1) != std::string::npos) return bad(term, "has unmatched parentheses");
            nest = term.substr(open + 1, term.size() - open - 2);
        } else if (term.find(')') != std::string::npos) {
            return bad(term, "has unmatched parentheses");
        }
        for (size_t i = 0; i < head.size(); ++i) {
            const bool letter_expected = i % 2 == 0;
            const auto f = factor_of_letter(head[i], factors.size());
            if (letter_expected ? !f.has_value() : head[i] != '*') return bad(term, "is not a valid term");
            if (letter_expected) e.own.push_back(*f);
        }
        if (head.size() % 2 == 0) return bad(term, "is not a valid term");
        for (char c : nest) {
            if (c == ' ' || c == ',' || c == '*' || c == '\t') continue;
            const auto f = factor_of_letter(c, factors.size());
            if (!f) return bad(term, "is not a valid term");
            e.within.push_back(*f);
        }
        if (open != std::string::npos && e.within.empty()) return bad(term, "names no factor in parentheses");
        std::sort(e.own.begin(), e.own.end());
        std::sort(e.within.begin(), e.within.end());
        std::merge(e.own.begin(), e.own.end(), e.within.begin(), e.within.end(), std::back_inserter(e.all));
        if (std::adjacent_find(e.all.begin(), e.all.end()) != e.all.end()) return bad(term, "uses a factor twice");
        if (!seen.insert(e.all).second) return bad(term, "describes the same groups of data as another term");
        e.fixed = std::all_of(e.all.begin(), e.all.end(), [&](size_t f) { return factors[f].fixed; });
        for (size_t f : e.own) e.name += (e.name.empty() ? "" : " x ") + factors[f].name;
        std::string inside;
        for (size_t f : e.within) inside += (inside.empty() ? "" : " ") + factors[f].name;
        if (!inside.empty()) e.name += "(" + inside + ")";
        out.push_back(std::move(e));
    }
    if (out.empty()) return st::core::make_error(ErrorCode::InvalidArgument, "Effects: enter at least one term.");
    return out;
}

struct GlmComponents {
    struct Row { double ss{0.0}; int df{0}; FTest test; double variance{0.0}; };  // variance: random effects only
    std::vector<Row> effects;
    double ss_error{0.0}, ss_total{0.0}, ms_error{0.0};
    int df_error{0};
    bool exact_tests{true};
    bool negative{false};
};

// Orthonormal basis of the columns of `x` that is orthogonal to the orthonormal columns `base`.
Eigen::MatrixXd added_basis(const Eigen::MatrixXd& base, const Eigen::MatrixXd& x) {
    Eigen::MatrixXd r = x;
    for (int pass = 0; pass < 2 && base.cols() > 0; ++pass) r -= base * (base.transpose() * r);
    for (Eigen::Index j = 0; j < r.cols(); ++j) {  // what is left of a redundant column is rounding noise
        if (r.col(j).norm() < 1e-9 * x.col(j).norm()) r.col(j).setZero();
    }
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(r);
    qr.setThreshold(1e-9);
    const Eigen::Index rank = r.squaredNorm() > 0.0 ? qr.rank() : 0;
    return qr.householderQ() * Eigen::MatrixXd::Identity(x.rows(), rank);
}

// Variance components by equating sums of squares to their expectations (Henderson's method 3).
// Each effect is adjusted for every other effect that does not contain all of its factors, which
// also removes the fixed effects, so the estimates are unbiased for unbalanced data as well.
Result<GlmComponents> fit_components(const std::vector<GlmFactor>& factors, const std::vector<GlmEffect>& effects,
                                     const std::vector<double>& values, const JobContext& job) {
    const size_t ne = effects.size();
    std::vector<size_t> used;
    for (const auto& e : effects) used.insert(used.end(), e.all.begin(), e.all.end());
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());

    // The design is constant within a combination of all factors, so cell means suffice.
    struct Cell { std::vector<int> key; double n{0.0}; double sum{0.0}; };
    std::map<std::vector<int>, size_t> index;
    std::vector<Cell> cells;
    std::vector<size_t> cell_of(values.size());
    const double g_mean = st::math::compute_summary_stats(values).mean;
    for (size_t i = 0; i < values.size(); ++i) {
        std::vector<int> key(factors.size(), 0);
        for (size_t f : used) key[f] = factors[f].level[i];
        const auto [it, added] = index.emplace(key, cells.size());
        if (added) cells.push_back({key});
        cell_of[i] = it->second;
        cells[it->second].n += 1.0;
        cells[it->second].sum += values[i] - g_mean;
    }
    GlmComponents out;
    double ss_pure = 0.0;
    for (size_t i = 0; i < values.size(); ++i) {
        const Cell& c = cells[cell_of[i]];
        const double dev = values[i] - g_mean;
        out.ss_total += dev * dev;
        ss_pure += (dev - c.sum / c.n) * (dev - c.sum / c.n);
    }

    const auto m = static_cast<Eigen::Index>(cells.size());
    std::vector<Eigen::MatrixXd> Z(ne);
    Eigen::Index columns = 1;
    std::vector<std::vector<Eigen::Index>> group(ne, std::vector<Eigen::Index>(cells.size()));
    std::vector<Eigen::Index> groups(ne);
    for (size_t e = 0; e < ne; ++e) {
        std::map<std::vector<int>, Eigen::Index> level;
        for (size_t c = 0; c < cells.size(); ++c) {
            std::vector<int> key;
            for (size_t f : effects[e].all) key.push_back(cells[c].key[f]);
            group[e][c] = level.emplace(key, static_cast<Eigen::Index>(level.size())).first->second;
        }
        groups[e] = static_cast<Eigen::Index>(level.size());
        if (groups[e] < 2) {
            return st::core::make_error(ErrorCode::InsufficientData, "The effect of " + effects[e].name + " needs at least 2 levels.");
        }
        columns += groups[e];
    }
    if (columns > 1500 || m * columns > 5'000'000) {
        return st::core::make_error(ErrorCode::InvalidArgument,
            "The model has " + std::to_string(columns) + " columns for " + std::to_string(m) +
            " combinations of factor levels, which is too large for this procedure.");
    }
    Eigen::VectorXd y(m);
    Eigen::MatrixXd one(m, 1);
    for (Eigen::Index i = 0; i < m; ++i) {
        const Cell& c = cells[static_cast<size_t>(i)];
        y(i) = c.sum / std::sqrt(c.n);
        one(i, 0) = std::sqrt(c.n);
    }
    for (size_t e = 0; e < ne; ++e) {
        Z[e] = Eigen::MatrixXd::Zero(m, groups[e]);
        for (Eigen::Index i = 0; i < m; ++i) Z[e](i, group[e][static_cast<size_t>(i)]) = one(i, 0);
    }
    const auto basis = [&](const auto& include) {
        std::vector<const Eigen::MatrixXd*> blocks = {&one};
        for (size_t e = 0; e < ne; ++e) if (include(e)) blocks.push_back(&Z[e]);
        Eigen::Index cols = 0, at = 0;
        for (const auto* b : blocks) cols += b->cols();
        Eigen::MatrixXd x(m, cols);
        for (const auto* b : blocks) {
            x.middleCols(at, b->cols()) = *b;
            at += b->cols();
        }
        return added_basis(Eigen::MatrixXd(m, 0), x);
    };

    const double noise = noise_floor(values);
    const auto clean = [&](double ss) { return ss <= noise ? 0.0 : ss; };
    const Eigen::MatrixXd full = basis([](size_t) { return true; });
    const Eigen::VectorXd fitted = full * (full.transpose() * y);
    out.ss_total = clean(out.ss_total);
    out.ss_error = clean(ss_pure + (y - fitted).squaredNorm());
    out.df_error = static_cast<int>(static_cast<Eigen::Index>(values.size()) - full.cols());
    if (out.df_error <= 0) {
        return st::core::make_error(ErrorCode::InsufficientData,
            "The model uses up all observations, so repeatability cannot be estimated. Repeat measurements or leave out effects.");
    }
    out.ms_error = out.ss_error / out.df_error;

    std::vector<size_t> random;
    for (size_t e = 0; e < ne; ++e) if (!effects[e].fixed) random.push_back(e);
    const auto nr = static_cast<Eigen::Index>(random.size());
    out.effects.resize(ne);
    Eigen::MatrixXd coef = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(ne), nr);  // E[SS] = df s^2 + coef * components
    for (size_t e = 0; e < ne; ++e) {
        job.throw_if_cancelled();
        const auto& mine = effects[e].all;
        const Eigen::MatrixXd base = basis([&](size_t f) {
            return f != e && !std::includes(effects[f].all.begin(), effects[f].all.end(), mine.begin(), mine.end());
        });
        const Eigen::MatrixXd q = added_basis(base, Z[e]);
        if (q.cols() == 0) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "The effect of " + effects[e].name + " cannot be separated from the other effects with these data.");
        }
        out.effects[e].df = static_cast<int>(q.cols());
        out.effects[e].ss = clean((q.transpose() * y).squaredNorm());
        for (Eigen::Index r = 0; r < nr; ++r) {
            const double c = (q.transpose() * Z[random[static_cast<size_t>(r)]]).squaredNorm();
            coef(static_cast<Eigen::Index>(e), r) = c > 1e-9 * static_cast<double>(values.size()) ? c : 0.0;
        }
    }

    // Mean squares of the random effects and of error: E[MS] = expect * (components, s^2).
    Eigen::MatrixXd expect = Eigen::MatrixXd::Zero(nr + 1, nr + 1);
    Eigen::VectorXd ms(nr + 1), ms_df(nr + 1);
    for (Eigen::Index r = 0; r < nr; ++r) {
        const size_t e = random[static_cast<size_t>(r)];
        const double df = out.effects[e].df;
        expect.block(r, 0, 1, nr) = coef.row(static_cast<Eigen::Index>(e)) / df;
        expect(r, nr) = 1.0;
        ms(r) = out.effects[e].ss / df;
        ms_df(r) = df;
    }
    expect(nr, nr) = 1.0;
    ms(nr) = out.ms_error;
    ms_df(nr) = out.df_error;
    const Eigen::FullPivLU<Eigen::MatrixXd> lu(expect);
    if (!lu.isInvertible()) {
        return st::core::make_error(ErrorCode::InvalidArgument,
            "The variance components cannot be separated with these data. Leave out an effect.");
    }
    const Eigen::VectorXd component = lu.solve(ms);
    for (Eigen::Index r = 0; r < nr; ++r) {
        out.effects[random[static_cast<size_t>(r)]].variance = component(r);
        out.negative = out.negative || component(r) < 0.0;
    }

    // F tests: the denominator is the combination of mean squares that has the same expectation
    // when the effect is absent; its degrees of freedom follow Satterthwaite.
    const Eigen::FullPivLU<Eigen::MatrixXd> lu_t(expect.transpose());
    for (size_t e = 0; e < ne; ++e) {
        auto& row = out.effects[e];
        Eigen::VectorXd goal(nr + 1);
        goal.head(nr) = coef.row(static_cast<Eigen::Index>(e)).transpose() / row.df;
        goal(nr) = 1.0;
        for (Eigen::Index r = 0; r < nr; ++r) if (random[static_cast<size_t>(r)] == e) goal(r) = 0.0;
        const Eigen::VectorXd w = lu_t.solve(goal);
        double den = 0.0, spread = 0.0;
        int terms = 0;
        for (Eigen::Index r = 0; r <= nr; ++r) {
            if (std::abs(w(r)) < 1e-9) continue;
            ++terms;
            den += w(r) * ms(r);
            spread += w(r) * ms(r) * w(r) * ms(r) / ms_df(r);
        }
        if (terms > 1) out.exact_tests = false;
        double den_df = spread > 0.0 ? den * den / spread : 0.0;
        if (den == 0.0) den_df = out.df_error;
        row.test = den >= 0.0 ? f_test(row.ss / row.df, row.df, den, den_df) : FTest{};
        row.test.ms = row.ss / row.df;
    }
    return out;
}

PlotSeries point_series(const std::string& name, const std::string& color, bool line, bool markers) {
    PlotSeries s;
    s.name = name;
    s.kind = line ? PlotKind::Line : PlotKind::Scatter;
    s.color = color;
    s.show_line = line;
    s.show_markers = markers;
    return s;
}

// Run chart, operator and part plot, R&R plot and box plot of the readings.
void add_study_plots(ProcedureOutput& out, const std::vector<GageReading>& readings) {
    static const std::array<const char*, 6> kColors = {"#2563EB", "#DC2626", "#16A34A", "#D97706", "#7C3AED", "#0891B2"};
    std::map<std::string, std::map<std::string, std::vector<double>>> by_op;  // operator -> part -> values
    std::map<std::string, double> part_x;
    double mean = 0.0;
    for (const auto& r : readings) {
        by_op[r.op][r.part].push_back(r.value);
        part_x.emplace(r.part, 0.0);
        mean += r.value / static_cast<double>(readings.size());
    }
    double next = 0.0;
    for (auto& [part, x] : part_x) x = ++next;

    PlotSpec run, ops, rr, box;
    run.key = "run_chart";
    run.title = "Run Chart";
    run.x_label = "Measurement (grouped by operator and part)";
    run.y_label = "Measurement";
    run.ref_lines.push_back({true, mean, "Mean = " + fmt_num(mean, 6), "#16A34A", "solid"});
    ops.key = "operator_part";
    ops.title = "Gage Measurements by Operator";
    ops.x_label = "Part";
    ops.y_label = "Average Measurement";
    rr.key = "rr_plot";
    rr.title = "R&R Plot";
    rr.x_label = "Part (grouped by operator)";
    rr.y_label = "Deviation from Overall Mean";
    rr.ref_lines.push_back({true, 0.0, "", "#64748B", "solid"});
    box.key = "box_plot";
    box.title = "Box-and-Whisker Plot by Operator";
    box.kind = PlotKind::BoxWhisker;
    box.x_label = "Operator";
    box.y_label = "Measurement";
    PlotSeries boxes, outside = point_series("Outside points", "#DC2626", false, true);
    boxes.name = "Operator";
    boxes.kind = PlotKind::BoxWhisker;

    double run_x = 0.0, rr_x = 0.0, op_number = 0.0;
    size_t colour = 0;
    for (const auto& [op, parts] : by_op) {
        const std::string color = kColors[colour++ % kColors.size()];
        auto run_s = point_series(op, color, false, true), op_s = point_series(op, color, true, true);
        auto rr_s = point_series(op, color, false, true), bar = point_series(op + " average", color, true, false);
        std::vector<double> all;
        const double rr_start = rr_x + 1.0;
        for (const auto& [part, values] : parts) {
            const auto s = st::math::compute_summary_stats(values);
            op_s.x.push_back(part_x[part]);
            op_s.y.push_back(s.mean);
            op_s.labels.push_back(part);
            rr_x += 1.0;
            for (double v : values) {
                run_s.x.push_back(run_x += 1.0);
                run_s.y.push_back(v);
                run_s.labels.push_back(part);
                rr_s.x.push_back(rr_x);
                rr_s.y.push_back(v - mean);
                rr_s.labels.push_back(part);
                all.push_back(v);
            }
        }
        const auto s = st::math::compute_summary_stats(all);
        bar.x = {rr_start - 0.4, rr_x + 0.4};
        bar.y = {s.mean - mean, s.mean - mean};
        rr_x += 1.0;
        double lo = s.q3, hi = s.q1;  // whiskers: extreme values inside the 1.5 IQR fences
        const double fence = 1.5 * (s.q3 - s.q1);
        op_number += 1.0;
        for (double v : all) {
            if (v < s.q1 - fence || v > s.q3 + fence) {
                outside.x.push_back(op_number);
                outside.y.push_back(v);
            } else {
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
        boxes.x.push_back(op_number);
        boxes.y.push_back(s.mean);
        boxes.lower.push_back(s.q1);
        boxes.upper.push_back(s.q3);
        boxes.extra.push_back(s.median);
        boxes.size.push_back(std::min(lo, s.q1));
        boxes.z.push_back(std::max(hi, s.q3));
        boxes.labels.push_back(op);
        run.series.push_back(std::move(run_s));
        ops.series.push_back(std::move(op_s));
        rr.series.push_back(std::move(rr_s));
        rr.series.push_back(std::move(bar));
    }
    box.series.push_back(std::move(boxes));
    if (!outside.x.empty()) box.series.push_back(std::move(outside));
    for (auto* p : {&run, &ops, &rr, &box}) out.plots.push_back(std::move(*p));
}

class GageGlmProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGE_GLM", "Gage R&R (GLM Method)",
            "SPC/Gage Studies/Gage R&R (GLM)", "SPC",
            "Gage R&R variance components from a general linear model (Henderson method 3), for balanced and unbalanced studies, with additional crossed or nested factors.",
            "Gage Studies - GLM Method.md",
            {"spc", "gage", "grr", "glm", "unbalanced", "nested"},
            {"GRR_GLM"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Measurement", "Measurement Column(s)", InputKind::NumericColumnList, true, "Measured values. One column, or several columns with one row per part.", ""},
            {"Part", "Part Column", InputKind::AnyColumn, false, "Part IDs. Optional only with one row per part.", ""},
            {"Operator", "Operator Column", InputKind::AnyColumn, false, "Operator IDs. Leave blank with one row per part.", ""},
            {"Factors", "Additional Factors", InputKind::AnyColumnList, false,
             "Other factors varied in the study. They get the letters C, D, ... in this order; A is the operator and B the part.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            operators_option(),
            {"StudyVarMult", "Study Variation Multiplier", OptionKind::Double, 6.0, 1.0, 10.0, true, {}, "Typically 5.15 or 6.0."},
            {"Tolerance", "Tolerance (optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional tolerance width."},
            {"IncludeInteraction", "Include Part x Operator Interaction", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Estimates the interaction separately; needs repeated trials. Not used when Effects are entered."},
            {"Effects", "Effects", OptionKind::String, "", 0.0, 0.0, false, {},
             "Terms of the model by factor letter, separated by commas: A (operator), B (part), C, D, ... (additional factors); "
             "A*B for an interaction; C(B) for C nested within B; C(B A) within combinations. Blank: main effects of all factors."},
            {"FixedFactors", "Fixed Factors", OptionKind::String, "", 0.0, 0.0, false, {},
             "Letters of the factors whose levels are not a random sample. Their effects are removed but are no source of variation."},
            {"ProcessSigma", "Process Sigma (optional)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Known process standard deviation: replaces the estimated total variation, and part variation follows from it."},
            {"InteractionsInReproducibility", "Include Interactions with Parts in Reproducibility", OptionKind::Bool, true, 0.0, 0.0,
             false, {}, "Off: shown as a separate line. Total R&R contains them either way."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"anova", "ANOVA Table", OutputKind::Table, true, {}},
                {"components", "Variance Components", OutputKind::Table, true, {}},
                {"plot", "Study Variation Chart", OutputKind::Plot, true, {}},
                {"run_chart", "Run Chart", OutputKind::Plot, true, {}},
                {"operator_part", "Operator and Part Plot", OutputKind::Plot, true, {}},
                {"rr_plot", "R&R Plot", OutputKind::Plot, true, {}},
                {"box_plot", "Box-and-Whisker Plot", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const double k_mult = opt.number("StudyVarMult", 6.0, 1.0, 10.0);
        const auto tol = opt.optional_positive("Tolerance");
        const auto process_sigma = opt.optional_positive("ProcessSigma");
        const bool interaction = opt.flag("IncludeInteraction", false);
        const bool pooled = opt.flag("InteractionsInReproducibility", true);
        const std::string effects_text = option_text(req, "Effects");
        const std::string fixed_text = option_text(req, "FixedFactors");
        const auto given = [](const std::string& s) { return s.find_first_not_of(" \t\r\n,;") != std::string::npos; };
        const auto factor_names = req.input_list("Factors");

        auto readings = read_gage_study(db, req);
        if (!readings) return readings.error();
        std::vector<TableOutput> tables;
        std::vector<std::string> warnings;
        Result<GrrComponents> parts = GrrComponents{};
        if (factor_names.empty() && !given(effects_text) && !given(fixed_text)) {
            if (opt.failed()) return opt.error();
            auto gd = extract_gage_data(db, req);
            if (!gd) return gd.error();
            parts = crossed_study(*gd, interaction, tables);
        } else {
            parts = general_study(db, req, *readings, factor_names, given(effects_text) ? effects_text : std::string(),
                                  fixed_text, interaction, opt, tables, warnings, job);
        }
        if (!parts) return parts.error();
        parts->interactions_in_reproducibility = pooled;
        parts->process_sigma = process_sigma;
        parts->ndc_factor = std::sqrt(2.0);
        parts->percent_of_rr = true;
        auto out = make_grr_output("GAGE_GLM", "Gage R&R (GLM Method)", std::move(*parts), k_mult, tol, std::move(tables));
        if (!out) return out.error();
        out->warnings.insert(out->warnings.end(), warnings.begin(), warnings.end());
        add_study_plots(*out, *readings);
        return out;
    }

private:
    static Result<GrrComponents> general_study(const DataBook& db, const ProcedureRequest& req,
                                               std::vector<GageReading>& readings, const std::vector<std::string>& factor_names,
                                               std::string effects_text, const std::string& fixed_text, bool interaction,
                                               OptionReader& opt, std::vector<TableOutput>& tables,
                                               std::vector<std::string>& warnings, const JobContext& job) {
        if (req.input_list("Measurement").size() > 1 || (req.input_str("Measurement").empty() && req.input_list("Data").size() > 1)) {
            if (!factor_names.empty()) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "Additional factors need one row per measurement, with a single Measurement column.");
            }
        }
        if (factor_names.size() > 24) {
            return st::core::make_error(ErrorCode::InvalidArgument, "At most 24 additional factors are possible.");
        }
        std::vector<const st::model::Column*> cols;
        for (const auto& name : factor_names) {
            const auto* c = db.resolve_column(name);
            if (!c) return st::core::make_error(ErrorCode::InvalidArgument, "Column not found: " + name);
            cols.push_back(c);
        }
        const size_t before = readings.size();
        std::erase_if(readings, [&](const GageReading& r) {
            return std::any_of(cols.begin(), cols.end(), [&](const auto* c) { return r.row >= c->size() || c->is_missing(r.row); });
        });
        if (readings.size() < before) {
            warnings.push_back(std::to_string(before - readings.size()) + " measurement(s) with a missing factor level were left out.");
        }
        if (readings.size() < 4) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 4 measurements.");

        std::vector<GlmFactor> factors(2 + cols.size());
        std::vector<double> values;
        std::vector<std::map<std::string, int>> codes(factors.size());
        for (const auto& r : readings) {
            values.push_back(r.value);
            for (size_t f = 0; f < factors.size(); ++f) {
                const std::string code = f == kOperator ? r.op : f == kPart ? r.part : cols[f - 2]->as_string(r.row);
                factors[f].level.push_back(codes[f].emplace(code, static_cast<int>(codes[f].size())).first->second);
            }
        }
        for (size_t f = 0; f < factors.size(); ++f) {
            factors[f].name = f == kOperator ? "Operator" : f == kPart ? "Part" : cols[f - 2]->name;
            factors[f].levels = static_cast<int>(codes[f].size());
        }
        for (char c : fixed_text) {
            if (c == ' ' || c == ',' || c == ';' || c == '\t') continue;
            const auto f = factor_of_letter(c, factors.size());
            if (!f) opt.fail(std::string("FixedFactors: '") + c + "' is not the letter of a factor in this study.");
            else if (*f == kPart) opt.fail("Parts must be a random factor: part-to-part variation is what the gage is compared with.");
            else factors[*f].fixed = true;
        }
        if (opt.failed()) return opt.error();
        if (effects_text.empty()) {
            effects_text = interaction ? "A,B,A*B" : "A,B";
            for (size_t f = 2; f < factors.size(); ++f) effects_text += "," + factor_letter(f);
        }
        auto effects = parse_effects(effects_text, factors);
        if (!effects) return effects.error();
        const auto is_part = [](const GlmEffect& e) { return e.own.size() == 1 && e.own[0] == kPart; };
        if (std::none_of(effects->begin(), effects->end(), is_part)) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "Effects: include the parts, as B or nested, for example B(A).");
        }
        for (size_t f = 0; f < factors.size(); ++f) {
            const bool used = std::any_of(effects->begin(), effects->end(), [&](const GlmEffect& e) {
                return std::find(e.all.begin(), e.all.end(), f) != e.all.end();
            });
            if (!used) warnings.push_back("Factor " + factor_letter(f) + " (" + factors[f].name + ") is in no effect, so its variation counts as repeatability.");
        }

        auto fit = fit_components(factors, *effects, values, job);
        if (!fit) return fit.error();

        TableOutput anova;
        anova.key = "anova";
        anova.title = "ANOVA Table (each effect adjusted for the effects that do not contain it)";
        anova.headers = {"Source", "DF", "SS", "MS", "F", "p-value"};
        GrrComponents parts;
        parts.repeatability = fit->ms_error;
        std::string fixed_names, legend;
        for (size_t f = 0; f < factors.size(); ++f) {
            legend += (f ? ", " : "Factors: ") + factor_letter(f) + " = " + factors[f].name + " (" +
                      std::to_string(factors[f].levels) + " levels, " + (factors[f].fixed ? "fixed" : "random") + ")";
        }
        for (size_t e = 0; e < effects->size(); ++e) {
            const auto& effect = (*effects)[e];
            const auto& row = fit->effects[e];
            anova.rows.push_back({effect.name, static_cast<int64_t>(row.df), row.ss, row.test.ms, row.test.f, row.test.p});
            if (effect.all.size() == 1 && row.df < factors[effect.all[0]].levels - 1) {
                warnings.push_back("The design is not connected: the levels of " + effect.name +
                                   " can only be compared within groups of data, which leaves " + std::to_string(row.df) + " degrees of freedom.");
            }
            if (effect.fixed) fixed_names += (fixed_names.empty() ? "" : ", ") + effect.name;
            else if (is_part(effect)) parts.parts.push_back({effect.name, row.variance});
            else if (std::find(effect.own.begin(), effect.own.end(), kPart) != effect.own.end()) parts.part_interactions.push_back({effect.name, row.variance});
            else parts.reproducibility.push_back({effect.name, row.variance});
        }
        anova.rows.push_back({"Repeatability (Error)", static_cast<int64_t>(fit->df_error), fit->ss_error, fit->ms_error,
                              std::monostate{}, std::monostate{}});
        anova.rows.push_back({"Total (Corr.)", static_cast<int64_t>(values.size() - 1), fit->ss_total, std::monostate{},
                              std::monostate{}, std::monostate{}});
        anova.footnotes.push_back(legend + ".");
        if (!fit->exact_tests) {
            anova.footnotes.push_back("Some F-ratios use a combination of mean squares as denominator (Satterthwaite) and are approximate.");
        }
        if (fit->negative) anova.footnotes.push_back("Negative estimates of variance components were set to zero.");
        tables.push_back(std::move(anova));
        if (!fixed_names.empty()) {
            warnings.push_back("Fixed effects (" + fixed_names + ") are removed from the data and are not counted in R&R or in the total variation.");
        }
        return parts;
    }

    // Operators and parts only, crossed.
    static Result<GrrComponents> crossed_study(const GageData& gd, bool interaction, std::vector<TableOutput>& tables) {
        if (gd.b < 2) {
            return st::core::make_error(ErrorCode::InsufficientData, "Need at least 2 operators to estimate reproducibility.");
        }

        // Work with cell means: the design is constant within a cell.
        struct Cell { size_t part; size_t op; double n; double dev; };  // dev = mean - grand mean
        std::map<std::string, size_t> p_idx, o_idx;
        for (const auto& p : gd.unique_parts) p_idx.emplace(p, p_idx.size());
        for (const auto& o : gd.unique_ops) o_idx.emplace(o, o_idx.size());
        const double g_mean = st::math::compute_summary_stats(gd.values).mean;
        std::vector<Cell> cells;
        std::vector<double> np(gd.a, 0.0), no(gd.b, 0.0), sp(gd.a, 0.0), so(gd.b, 0.0);
        Eigen::MatrixXd counts = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(gd.a), static_cast<Eigen::Index>(gd.b));
        double ss_pure = 0.0;
        for (const auto& [key, vals] : gd.cells) {
            const double mean = st::math::compute_summary_stats(vals).mean;
            for (double v : vals) ss_pure += (v - mean) * (v - mean);
            const Cell c{p_idx[key.first], o_idx[key.second], static_cast<double>(vals.size()), mean - g_mean};
            np[c.part] += c.n;
            no[c.op] += c.n;
            sp[c.part] += c.n * c.dev;
            so[c.op] += c.n * c.dev;
            counts(static_cast<Eigen::Index>(c.part), static_cast<Eigen::Index>(c.op)) = c.n;
            cells.push_back(c);
        }

        // Operator columns with the part effects removed; U is an orthonormal basis of their span.
        const auto m = static_cast<Eigen::Index>(cells.size());
        const auto b = static_cast<Eigen::Index>(gd.b);
        Eigen::MatrixXd Z(m, b);
        Eigen::VectorXd y(m), y_within(m);
        for (Eigen::Index i = 0; i < m; ++i) {
            const Cell& c = cells[static_cast<size_t>(i)];
            const double w = std::sqrt(c.n);
            for (Eigen::Index o = 0; o < b; ++o) {
                Z(i, o) = w * ((o == static_cast<Eigen::Index>(c.op) ? 1.0 : 0.0) -
                               counts(static_cast<Eigen::Index>(c.part), o) / np[c.part]);
            }
            y(i) = w * c.dev;
            y_within(i) = w * (c.dev - sp[c.part] / np[c.part]);
        }
        Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(Z);
        qr.setThreshold(1e-9);
        if (m < b || qr.rank() < b - 1) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "The design is not connected: some operators share no parts with the others, so operator and part "
                "effects cannot be separated.");
        }
        const Eigen::MatrixXd U = qr.householderQ() * Eigen::MatrixXd::Identity(m, b - 1);
        const Eigen::VectorXd proj = U.transpose() * y_within;

        const double noise = noise_floor(gd.values);
        const auto clean = [&](double ss) { return ss <= noise ? 0.0 : ss; };
        double ss_p_raw = 0.0, ss_o_raw = 0.0;
        for (size_t i = 0; i < gd.a; ++i) ss_p_raw += sp[i] * sp[i] / np[i];
        for (size_t i = 0; i < gd.b; ++i) ss_o_raw += so[i] * so[i] / no[i];
        const double ss_op = clean(proj.squaredNorm());                        // operators given parts
        const double ss_part = clean(ss_p_raw + proj.squaredNorm() - ss_o_raw);  // parts given operators
        const double ss_int = clean((y_within - U * proj).squaredNorm());
        ss_pure = clean(ss_pure);

        const double N = static_cast<double>(gd.values.size());
        const double df_part = static_cast<double>(gd.a - 1);
        const double df_op = static_cast<double>(gd.b - 1);
        const double df_int = static_cast<double>(m) - df_part - df_op - 1.0;
        const double df_pure = N - static_cast<double>(m);
        if (interaction && (df_int <= 0.0 || df_pure <= 0.0)) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "The Part x Operator interaction cannot be estimated: repeated trials and at least one spare "
                "part x operator cell are needed.");
        }
        const double df_err = interaction ? df_pure : df_pure + df_int;
        if (df_err <= 0.0) {
            return st::core::make_error(ErrorCode::InsufficientData, "Too few observations to estimate repeatability.");
        }
        const double ss_err = interaction ? ss_pure : ss_pure + ss_int;
        const double var_ev = ss_err / df_err;

        // Expected sums of squares: E[SS] = df * var_ev + (coefficients below) * component.
        double part_part = N, op_op = N, int_int = 0.0, int_part = 0.0, int_op = 0.0;
        for (Eigen::Index i = 0; i < m; ++i) {
            const Cell& c = cells[static_cast<size_t>(i)];
            const double h_part = c.n / np[c.part], h_op = c.n / no[c.op], h_u = U.row(i).squaredNorm();
            part_part -= c.n * h_op;
            op_op -= c.n * h_part;
            int_int += c.n * (1.0 - h_part - h_u);
            int_part += c.n * (h_part + h_u - h_op);
            int_op += c.n * h_u;
        }
        const double var_int = interaction ? (ss_int - df_int * var_ev) / int_int : 0.0;
        const double var_pv = (ss_part - df_part * var_ev - int_part * var_int) / part_part;
        const double var_av = (ss_op - df_op * var_ev - int_op * var_int) / op_op;

        const FTest t_int = interaction ? f_test(ss_int / df_int, df_int, var_ev, df_err) : FTest{};
        const double ms_den = interaction ? t_int.ms : var_ev;
        const double df_den = interaction ? df_int : df_err;
        const FTest t_part = f_test(ss_part / df_part, df_part, ms_den, df_den);
        const FTest t_op = f_test(ss_op / df_op, df_op, ms_den, df_den);
        TableOutput anova;
        anova.key = "anova";
        anova.title = "ANOVA Table (each effect adjusted for the other)";
        anova.headers = {"Source", "DF", "SS", "MS", "F", "p-value"};
        anova.rows.push_back({"Part", static_cast<int64_t>(df_part), ss_part, t_part.ms, t_part.f, t_part.p});
        anova.rows.push_back({"Operator", static_cast<int64_t>(df_op), ss_op, t_op.ms, t_op.f, t_op.p});
        if (interaction) {
            anova.rows.push_back({"Part x Operator", static_cast<int64_t>(df_int), ss_int, t_int.ms, t_int.f, t_int.p});
            anova.footnotes.push_back("Parts and operators are tested against the interaction mean square"
                                      + std::string(gd.balanced ? "." : "; with unbalanced data these tests are approximate."));
        }
        anova.rows.push_back({"Repeatability (Error)", static_cast<int64_t>(df_err), ss_err, var_ev, std::monostate{}, std::monostate{}});

        tables.push_back(std::move(anova));
        return crossed_components(var_ev, var_av, var_int, var_pv);
    }
};

// =============================================================================
// 6. GAGE_ANALYTIC — Attribute Gage Study, Analytic Method (Bias & Repeatability)
// =============================================================================
class GageAnalyticProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGE_ANALYTIC", "Gage Analytic Method",
            "SPC/Gage Studies/Gage Analytic Method", "SPC",
            "Bias and repeatability of an attribute gage from a normal probability plot of acceptance rate versus reference value.",
            "Gage Studies - Analytic Method.md",
            {"spc", "gage", "analytic", "attribute", "bias"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Reference", "Reference Value Column", InputKind::NumericColumn, true, "Known reference value of parts.", ""},
            {"AcceptCount", "Accept Count", InputKind::NumericColumn, true, "Number accepted out of Trials.", ""},
            {"Trials", "Trials Column", InputKind::NumericColumn, false, "Trials per part; the fixed number below is used when blank.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Trials", "Fixed Trials per Part", OptionKind::Int, 20, 1.0, 10000.0, true, {}, "Trials per part if column omitted."},
            {"LSL", "Lower Spec Limit (optional)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Compared with the 50% point when acceptance rises with the reference value."},
            {"USL", "Upper Spec Limit (optional)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Compared with the 50% point when acceptance falls with the reference value."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "Analytic Gage Summary", OutputKind::Table, true, {}},
                {"plot", "Acceptance Probability Curve", OutputKind::Plot, true, {}},
                {"performance_plot", "Gage Performance Plot", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto r_res = require_column(db, req, "Reference");
        if (!r_res) return r_res.error();
        auto a_res = require_column(db, req, "AcceptCount");
        if (!a_res) return a_res.error();
        auto t_res = optional_column(db, req, "Trials");
        if (!t_res) return t_res.error();
        OptionReader opt(req);
        const int fixed_t = opt.integer("Trials", 20, 1, 10000);
        const auto lsl = opt.optional("LSL");
        const auto usl = opt.optional("USL");
        if (lsl && usl && *usl <= *lsl) opt.fail("USL must be greater than LSL.");
        if (opt.failed()) return opt.error();

        struct Item { double x; double a; double m; };
        std::vector<Item> items;
        size_t nrows = std::min((*r_res)->size(), (*a_res)->size());
        if (*t_res) nrows = std::min(nrows, (*t_res)->size());
        for (size_t i = 0; i < nrows; ++i) {
            if (req.is_row_excluded(i)) continue;
            const Item it{(*r_res)->as_double(i), (*a_res)->as_double(i), *t_res ? (*t_res)->as_double(i) : fixed_t};
            if (!st::core::is_finite_data(it.x) || !st::core::is_finite_data(it.a) || !st::core::is_finite_data(it.m)) continue;
            if (!(it.m >= 1.0) || it.a < 0.0 || it.a > it.m || it.a != std::floor(it.a) || it.m != std::floor(it.m)) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "Row " + std::to_string(i + 1) + ": the accept count (" + fmt_num(it.a) +
                    ") must be a whole number between 0 and the number of trials (" + fmt_num(it.m) + ").");
            }
            items.push_back(it);
        }
        std::sort(items.begin(), items.end(), [](const Item& l, const Item& r) { return l.x < r.x; });

        // Does acceptance rise or fall with the reference value?
        double sum_x = 0.0, sum_p = 0.0, trend = 0.0;
        for (const Item& it : items) {
            sum_x += it.x;
            sum_p += it.a / it.m;
        }
        const double n_items = static_cast<double>(items.size());
        for (const Item& it : items) trend += (it.x - sum_x / n_items) * (it.a / it.m - sum_p / n_items);
        const bool rising = trend > 0.0;

        // Innermost items that were always rejected or always accepted.
        std::optional<size_t> reject_end, accept_end;
        size_t partial = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            if (items[i].a == 0.0) {
                if (rising || !reject_end) reject_end = i;
            } else if (items[i].a == items[i].m) {
                if (!rising || !accept_end) accept_end = i;
            } else {
                ++partial;
            }
        }
        if (!reject_end || !accept_end || partial == 0) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "The analytic method needs at least one part rejected on every trial, one accepted on every trial, "
                "and parts in between with some acceptances and some rejections.");
        }

        // Acceptance probabilities of the AIAG manual; items outside the two end points are not used.
        std::vector<double> xs, zs, xref, prob;
        for (size_t i = 0; i < items.size(); ++i) {
            const Item& it = items[i];
            const double rate = it.a / it.m;
            xref.push_back(it.x);
            prob.push_back(rate);
            double p = 0.5;
            if (it.a == 0.0) {
                if (i != *reject_end) continue;
                p = 0.5 / it.m;
            } else if (it.a == it.m) {
                if (i != *accept_end) continue;
                p = 1.0 - 0.5 / it.m;
            } else if (rate < 0.5) {
                p = (it.a + 0.5) / it.m;
            } else if (rate > 0.5) {
                p = (it.a - 0.5) / it.m;
            }
            xs.push_back(it.x);
            zs.push_back(st::math::normal_quantile(p));
        }
        const auto sx = st::math::compute_summary_stats(xs);
        const auto sz = st::math::compute_summary_stats(zs);
        double sxz = 0.0;
        for (size_t i = 0; i < xs.size(); ++i) sxz += (xs[i] - sx.mean) * (zs[i] - sz.mean);
        const double df = static_cast<double>(xs.size() - 1);
        const double slope = sx.variance > 0.0 ? sxz / (df * sx.variance) : 0.0;
        if (!(rising ? slope > 0.0 : slope < 0.0)) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "The probability of acceptance does not change steadily with the reference value, so no line can be fitted.");
        }
        const double intercept = sz.mean - slope * sx.mean;
        const double r_squared = slope * slope * sx.variance / sz.variance;
        const double p50 = -intercept / slope;
        const double z995 = st::math::normal_quantile(0.995);
        const double repeatability = 2.0 * z995 / std::abs(slope);

        ProcedureOutput out;
        out.procedure_id = "GAGE_ANALYTIC";
        out.title = "Gage Analytic Method";
        out.scalars["mu_50"] = p50;
        out.scalars["slope"] = slope;
        out.scalars["intercept"] = intercept;
        out.scalars["sigma_gage"] = 1.0 / std::abs(slope);
        out.scalars["repeatability"] = repeatability;
        out.scalars["r_squared"] = r_squared;
        out.alert_status = "ok";
        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Reference Levels", static_cast<int64_t>(items.size())},
            {"Innermost Reference With No Rejections", items[*accept_end].x},
            {"Innermost Reference With No Acceptances", items[*reject_end].x},
            {"Z-Score Intercept", intercept},
            {"Z-Score Slope", slope},
            {"R-Squared (%)", 100.0 * r_squared},
            {"Reference at P(Accept) = 0.5", p50},
            {"Reference at P(Accept) = 0.005", (-z995 - intercept) / slope},
            {"Reference at P(Accept) = 0.995", (z995 - intercept) / slope},
            {"Repeatability (unadjusted)", repeatability}
        };
        std::string bias_text;
        const auto limit = rising ? lsl : usl;
        const bool aiag = std::all_of(items.begin(), items.end(), [](const Item& it) { return it.m == 20.0; });
        // The AIAG adjustment factor 1.08 and the t statistic apply to 20 trials per part only.
        const double adjusted = repeatability / 1.08;
        if (aiag) {
            out.scalars["repeatability_adjusted"] = adjusted;
            kv.push_back({"Repeatability (adjusted)", adjusted});
        }
        if (limit) {
            const double bias = *limit - p50;
            out.scalars["bias"] = bias;
            kv.push_back({"Comparison Spec Limit", *limit});
            kv.push_back({"Estimated Bias", bias});
            bias_text = ", bias=" + fmt_num(bias);
            if (aiag) {
                const double t = 31.3 * std::abs(bias) / adjusted;
                const double p = 2.0 * st::math::t_cdf(-t, 19.0);
                out.scalars["t_stat"] = t;
                out.scalars["p_value"] = p;
                kv.push_back({"AIAG t-Statistic", t});
                kv.push_back({"Bias p-Value", p});
                if (p < 0.05) out.alert_status = "warning";
            }
        } else {
            out.warnings.push_back(std::string("Bias is not computed: enter the ") + (rising ? "lower" : "upper") +
                                   " specification limit, the one these reference values span.");
        }
        if (partial < 6) {
            out.warnings.push_back("Only " + std::to_string(partial) +
                                   " parts have both acceptances and rejections; at least 6 are recommended.");
        }
        out.analysis_summary = "Analytic gage study: 50% acceptance at " + fmt_num(p50) + bias_text +
                               ", repeatability=" + fmt_num(repeatability) + ".";
        out.tables.push_back(make_kv_table("summary", "Analytic Gage Summary", kv, out.analysis_summary));

        std::vector<double> gx, gy;
        for (int i = 0; i <= 100; ++i) {
            const double x = items.front().x + (items.back().x - items.front().x) * i / 100.0;
            gx.push_back(x);
            gy.push_back(st::math::normal_cdf(intercept + slope * x));
        }
        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Analytic Gage Acceptance Curve";
        plot.kind = PlotKind::Scatter;
        plot.x_label = "Reference Value";
        plot.y_label = "P(Accept)";
        plot.series.push_back({"Observed P(Accept)", PlotKind::Scatter, xref, prob, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 1.0, 6.0, true, false});
        plot.series.push_back({"Fitted P(Accept)", PlotKind::Line, gx, gy, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "solid", 2.0, 0.0, false, true});
        if (limit) plot.ref_lines.push_back({false, *limit, "Spec limit = " + fmt_num(*limit), "#F59E0B", "dash"});
        out.plots.push_back(std::move(plot));

        if (lsl && usl) {
            // The errors are taken to have the same spread and bias around both limits, so parts are
            // accepted between LSL - bias and USL - bias.
            const double shift = out.scalars["bias"], s = std::abs(slope);
            const double from = *lsl - shift - 3.5 / s, to = *usl - shift + 3.5 / s;
            std::vector<double> px, py;
            for (int i = 0; i <= 200; ++i) {
                const double x = from + (to - from) * i / 200.0;
                px.push_back(x);
                py.push_back(std::max(0.0, st::math::normal_cdf(s * (x - *lsl + shift)) - st::math::normal_cdf(s * (x - *usl + shift))));
            }
            PlotSpec perf;
            perf.key = "performance_plot";
            perf.title = "Gage Performance Plot";
            perf.subtitle = "Bias = " + fmt_num(shift, 6) + (aiag ? ", Adj. Repeatability = " + fmt_num(adjusted, 6)
                                                                   : ", Repeatability = " + fmt_num(repeatability, 6));
            perf.kind = PlotKind::Line;
            perf.x_label = "Reference Value";
            perf.y_label = "P(Accept)";
            perf.series.push_back({"P(Accept)", PlotKind::Line, px, py, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 2.0, 0.0, false, true});
            perf.ref_lines.push_back({false, *lsl, "LSL = " + fmt_num(*lsl), "#DC2626", "solid"});
            perf.ref_lines.push_back({false, *usl, "USL = " + fmt_num(*usl), "#DC2626", "solid"});
            out.plots.push_back(std::move(perf));
        }
        return out;
    }
};

// =============================================================================
// Attribute studies: 0/1 appraisals of each part by each operator
// =============================================================================
struct AppraisalStudy {
    std::vector<std::string> parts;
    std::vector<std::string> operators;
    std::vector<std::vector<std::vector<int>>> rating;  // [part][operator][trial]
    std::vector<double> reference;                      // per part; empty when no column was given
    size_t trials{0};
};

Result<AppraisalStudy> extract_appraisals(const DataBook& db, const ProcedureRequest& req, bool binary_reference) {
    auto readings = read_gage_study(db, req);
    if (!readings) return readings.error();
    auto r_res = optional_column(db, req, "Reference");
    if (!r_res) return r_res.error();
    const auto* ref = *r_res;

    AppraisalStudy st;
    std::map<std::string, size_t> p_idx, o_idx;
    const auto row_error = [](size_t row, const std::string& what) {
        return st::core::make_error(ErrorCode::InvalidArgument, "Row " + std::to_string(row + 1) + ": " + what);
    };
    for (const auto& [i, part, op, v] : *readings) {
        if (v != 0.0 && v != 1.0) return row_error(i, "appraisals must be 1 (acceptable) or 0 (unacceptable).");
        const auto [p, new_part] = p_idx.emplace(part, st.parts.size());
        const auto [o, new_op] = o_idx.emplace(op, st.operators.size());
        if (new_op) st.operators.push_back(o->first);
        if (new_part) {
            st.parts.push_back(part);
            st.rating.emplace_back();
        }
        if (ref) {
            const double rv = i < ref->size() ? ref->as_double(i) : std::numeric_limits<double>::quiet_NaN();
            if (!st::core::is_finite_data(rv)) return row_error(i, "the reference value of part " + part + " is missing.");
            if (binary_reference && rv != 0.0 && rv != 1.0) return row_error(i, "reference values must be 1 or 0.");
            if (new_part) {
                st.reference.push_back(rv);
            } else if (st.reference[p->second] != rv) {
                return row_error(i, "part " + part + " has more than one reference value.");
            }
        }
        auto& by_op = st.rating[p->second];
        if (by_op.size() <= o->second) by_op.resize(o->second + 1);
        by_op[o->second].push_back(static_cast<int>(v));
    }
    if (st.parts.size() < 2) return st::core::make_error(ErrorCode::InsufficientData, "Need appraisals of at least 2 parts.");
    st.trials = st.rating.front().front().size();
    if (st.trials == 0) st.trials = 1;
    for (size_t p = 0; p < st.parts.size(); ++p) {
        st.rating[p].resize(st.operators.size());
        for (size_t o = 0; o < st.operators.size(); ++o) {
            if (st.rating[p][o].size() == st.trials) continue;
            return st::core::make_error(ErrorCode::InvalidArgument,
                "The study must be balanced: part " + st.parts[p] + " / operator " + st.operators[o] + " has " +
                std::to_string(st.rating[p][o].size()) + " trials instead of " + std::to_string(st.trials) + ".");
        }
    }
    return st;
}

// =============================================================================
// 7. GAGE_RISK — Attribute Gage Study, Risk Analysis Method
// =============================================================================
class GageRiskProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGE_RISK", "Gage Risk Analysis",
            "SPC/Gage Studies/Gage Risk Analysis", "SPC",
            "Attribute agreement study: repeatability, reproducibility and agreement with a reference, miss and false alarm rates, and Cohen's kappa.",
            "Gage Studies - Risk Analysis Method.md",
            {"spc", "gage", "risk", "attribute agreement", "kappa"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Measurement", "Appraisal Column(s) (1/0)", InputKind::NumericColumnList, true, "1 = judged acceptable, 0 = judged unacceptable. One column, or several columns with one row per part.", ""},
            {"Part", "Part Column", InputKind::AnyColumn, false, "Part IDs. Optional only with one row per part.", ""},
            {"Operator", "Operator Column", InputKind::AnyColumn, false, "Operator/appraiser IDs. Leave blank with one row per part.", ""},
            {"Reference", "Reference Column (1/0)", InputKind::NumericColumn, false, "True condition of the part; without it only operators are compared.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {operators_option(), {"Confidence", "Confidence Level", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Level of the confidence intervals."}};
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"effectiveness", "Measurement System Effectiveness", OutputKind::Table, true, {}},
                {"repeatability", "Repeatability by Operator", OutputKind::Table, true, {}},
                {"reference", "Operators versus Reference", OutputKind::Table, true, {}},
                {"operators", "Operators Summary", OutputKind::Table, true, {}},
                {"kappa", "Interrater Comparison", OutputKind::Table, true, {}},
                {"plot", "Agreement Plot", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const double conf = opt.number("Confidence", 0.95, 0.5, 0.9999);
        if (opt.failed()) return opt.error();
        auto st_res = extract_appraisals(db, req, true);
        if (!st_res) return st_res.error();
        const auto& st = *st_res;
        const size_t np = st.parts.size(), no = st.operators.size();
        const bool has_ref = !st.reference.empty();

        const std::string cl = fmt_num(100.0 * conf, 4) + "% C.L.";
        // Matched, score and exact binomial limits, in percent.
        struct Score { double pct; double lo; double hi; };
        const auto score = [&](size_t matched, size_t inspected) {
            const double x = static_cast<double>(matched), n = static_cast<double>(inspected), a = 0.5 * (1.0 - conf);
            return Score{100.0 * x / n,
                         x > 0.0 ? 100.0 * st::math::beta_quantile(a, x, n - x + 1.0) : 0.0,
                         x < n ? 100.0 * st::math::beta_quantile(1.0 - a, x + 1.0, n - x) : 100.0};
        };
        const auto score_row = [&](const std::string& name, size_t matched, size_t inspected) {
            const Score s = score(matched, inspected);
            return std::vector<CellValue>{name, static_cast<int64_t>(inspected), static_cast<int64_t>(matched), s.pct, s.lo, s.hi};
        };

        std::vector<size_t> repeat(no, 0), match_ref(no, 0), false_pos(no, 0), false_neg(no, 0), correct(no, 0),
            misses(no, 0), alarms(no, 0);
        size_t reproduced = 0, all_match = 0, bad_parts = 0;
        for (size_t p = 0; p < np; ++p) {
            const int first = st.rating[p][0][0];
            const int truth = has_ref ? static_cast<int>(st.reference[p]) : 0;
            if (has_ref && truth == 0) ++bad_parts;
            bool all_same = true;
            for (size_t o = 0; o < no; ++o) {
                const auto& r = st.rating[p][o];
                const bool same = std::all_of(r.begin(), r.end(), [&](int v) { return v == r[0]; });
                all_same = all_same && same && r[0] == first;
                if (same) ++repeat[o];
                if (!has_ref) continue;
                if (same) ++(r[0] == truth ? match_ref : (r[0] == 1 ? false_pos : false_neg))[o];
                for (int v : r) ++(v == truth ? correct : (truth == 0 ? misses : alarms))[o];
            }
            if (all_same) {
                ++reproduced;
                if (has_ref && first == truth) ++all_match;
            }
        }
        const size_t good_parts = np - bad_parts;

        ProcedureOutput out;
        out.procedure_id = "GAGE_RISK";
        out.title = "Gage Risk Analysis";
        TableOutput eff;
        eff.key = "effectiveness";
        eff.title = "Measurement System Effectiveness";
        eff.headers = {"Statistic", "Inspected", "Matched", "Score (%)", "Lower " + cl, "Upper " + cl};
        size_t repeat_total = 0;
        for (size_t v : repeat) repeat_total += v;
        if (st.trials > 1) {
            eff.rows.push_back(score_row("Repeatability", repeat_total, np * no));
            out.scalars["repeatability_pct"] = score(repeat_total, np * no).pct;
        } else {
            eff.footnotes.push_back("Repeatability needs at least 2 trials.");
        }
        eff.rows.push_back(score_row("Reproducibility", reproduced, np));
        out.scalars["reproducibility_pct"] = score(reproduced, np).pct;
        if (has_ref) {
            eff.rows.push_back(score_row("Versus Reference", all_match, np));
            out.scalars["reference_pct"] = score(all_match, np).pct;
        }

        std::vector<TableOutput> by_operator;
        PlotSeries points;
        points.name = "Score";
        points.kind = PlotKind::Scatter;
        points.show_markers = true;
        if (st.trials > 1) {
            TableOutput rep;
            rep.key = "repeatability";
            rep.title = "Repeatability by Operator";
            rep.headers = {"Operator", "Inspected", "Matched", "Score (%)", "Lower " + cl, "Upper " + cl};
            for (size_t o = 0; o < no; ++o) rep.rows.push_back(score_row(st.operators[o], repeat[o], np));
            by_operator.push_back(std::move(rep));
        }
        bool acceptable = true;
        if (has_ref) {
            TableOutput vs, sum;
            vs.key = "reference";
            vs.title = "Operators versus Reference";
            vs.headers = {"Operator", "Inspected", "Matched", "False Positives", "False Negatives", "Score (%)", "Lower " + cl, "Upper " + cl};
            sum.key = "operators";
            sum.title = "Operators Summary";
            sum.headers = {"Operator", "Score (%)", "Correct Appraisal (%)", "Miss Rate (%)", "False Alarm Rate (%)"};
            sum.footnotes = {"AIAG guideline: score at least 90%, miss rate at most 2%, false alarm rate at most 5%."};
            for (size_t o = 0; o < no; ++o) {
                const Score s = score(match_ref[o], np);
                vs.rows.push_back({st.operators[o], static_cast<int64_t>(np), static_cast<int64_t>(match_ref[o]),
                                   static_cast<int64_t>(false_pos[o]), static_cast<int64_t>(false_neg[o]), s.pct, s.lo, s.hi});
                const auto rate = [&](size_t count, size_t parts) {
                    return parts == 0 ? CellValue{std::monostate{}}
                                      : CellValue{100.0 * static_cast<double>(count) / static_cast<double>(parts * st.trials)};
                };
                sum.rows.push_back({st.operators[o], s.pct, rate(correct[o], np), rate(misses[o], bad_parts), rate(alarms[o], good_parts)});
                // Compared as counts, so that exactly 90% or 2% or 5% passes.
                acceptable = acceptable && match_ref[o] * 10 >= np * 9 && misses[o] * 50 <= bad_parts * st.trials &&
                             alarms[o] * 20 <= good_parts * st.trials;
            }
            if (bad_parts == 0) out.warnings.push_back("No part has reference 0, so the miss rate is not computable.");
            if (good_parts == 0) out.warnings.push_back("No part has reference 1, so the false alarm rate is not computable.");
            by_operator.push_back(std::move(vs));
            by_operator.push_back(std::move(sum));
        } else {
            out.warnings.push_back("No reference column was given, so only agreement among operators is reported.");
        }
        for (size_t o = 0; o < no && (has_ref || st.trials > 1); ++o) {
            const Score s = score(has_ref ? match_ref[o] : repeat[o], np);
            points.x.push_back(static_cast<double>(o + 1));
            points.y.push_back(s.pct);
            points.lower.push_back(s.lo);
            points.upper.push_back(s.hi);
            points.labels.push_back(st.operators[o]);
        }

        // Cohen's kappa for every pair of operators and for each operator against the reference.
        TableOutput kap;
        kap.key = "kappa";
        kap.title = "Interrater Comparison (Cohen's Kappa)";
        kap.headers = {"Rater 1", "Rater 2", "Both 0", "0 / 1", "1 / 0", "Both 1", "Kappa", "Lower " + cl, "Upper " + cl};
        kap.footnotes = {"Kappa above 0.75 indicates good to excellent agreement; below 0.40, poor agreement."};
        const double z = st::math::normal_quantile(0.5 + 0.5 * conf);
        for (size_t i = 0; i < no; ++i) {
            for (size_t j = i + 1; j < no + (has_ref ? 1 : 0); ++j) {
                double t[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
                for (size_t p = 0; p < np; ++p) {
                    for (size_t k = 0; k < st.trials; ++k) {
                        const int other = j < no ? st.rating[p][j][k] : static_cast<int>(st.reference[p]);
                        t[st.rating[p][i][k]][other] += 1.0;
                    }
                }
                std::vector<CellValue> row = {st.operators[i], j < no ? st.operators[j] : std::string("Reference"),
                                              t[0][0], t[0][1], t[1][0], t[1][1]};
                if (const auto k = cohen_kappa(t)) {
                    row.insert(row.end(), {k->first, k->first - z * k->second, std::min(1.0, k->first + z * k->second)});
                    out.scalars["kappa_" + st.operators[i] + "_" + (j < no ? st.operators[j] : std::string("Reference"))] = k->first;
                } else {
                    row.insert(row.end(), {std::string("not computable"), std::monostate{}, std::monostate{}});
                }
                kap.rows.push_back(std::move(row));
            }
        }

        out.alert_status = has_ref ? (acceptable ? "ok" : "warning") : "ok";
        out.analysis_summary = "Attribute agreement (" + std::to_string(no) + " operators, " + std::to_string(np) + " parts, " +
                               std::to_string(st.trials) + " trials): all appraisals agree on " + std::to_string(reproduced) +
                               " parts" + (has_ref ? " and match the reference on " + std::to_string(all_match) : std::string()) + ".";
        eff.summary_text = out.analysis_summary;
        out.tables.push_back(std::move(eff));
        for (auto& t : by_operator) out.tables.push_back(std::move(t));
        if (!kap.rows.empty()) out.tables.push_back(std::move(kap));
        if (!points.x.empty()) {
            PlotSpec plot;
            plot.key = "plot";
            plot.title = "Agreement Plot";
            plot.kind = PlotKind::Scatter;
            plot.x_label = "Operator";
            plot.y_label = has_ref ? "Score versus Reference (%)" : "Repeatability Score (%)";
            for (size_t o = 0; o < points.x.size(); ++o) {
                PlotSeries bar;
                bar.name = o == 0 ? cl : std::string();
                bar.kind = PlotKind::Line;
                bar.x = {points.x[o], points.x[o]};
                bar.y = {points.lower[o], points.upper[o]};
                bar.color = "#64748B";
                bar.show_line = true;
                bar.show_markers = false;
                plot.series.push_back(std::move(bar));
            }
            plot.series.push_back(std::move(points));
            out.plots.push_back(std::move(plot));
        }
        return out;
    }

private:
    // Kappa and its large-sample standard error (Agresti 2002, p. 434).
    static std::optional<std::pair<double, double>> cohen_kappa(const double (&t)[2][2]) {
        const double n = t[0][0] + t[0][1] + t[1][0] + t[1][1];
        const double row[2] = {(t[0][0] + t[0][1]) / n, (t[1][0] + t[1][1]) / n};
        const double col[2] = {(t[0][0] + t[1][0]) / n, (t[0][1] + t[1][1]) / n};
        const double po = (t[0][0] + t[1][1]) / n;
        const double pe = row[0] * col[0] + row[1] * col[1];
        if (!(pe < 1.0)) return std::nullopt;  // both raters gave one and the same answer throughout
        double diag = 0.0, all = 0.0;
        for (int i = 0; i < 2; ++i) {
            diag += t[i][i] / n * (row[i] + col[i]);
            for (int j = 0; j < 2; ++j) all += t[i][j] / n * (col[i] + row[j]) * (col[i] + row[j]);
        }
        const double q = 1.0 - pe;
        const double var = (po * (1.0 - po) / (q * q) + 2.0 * (1.0 - po) * (2.0 * po * pe - diag) / (q * q * q) +
                            (1.0 - po) * (1.0 - po) * (all - 4.0 * pe * pe) / (q * q * q * q)) / n;
        return std::make_pair((po - pe) / q, std::sqrt(std::max(0.0, var)));
    }
};

// =============================================================================
// 8. GAGE_SIGNAL — Attribute Gage Study, Signal Theory Method
// =============================================================================
class GageSignalProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "GAGE_SIGNAL", "Gage Signal Theory Method",
            "SPC/Gage Studies/Gage Signal Theory", "SPC",
            "Estimates %GRR of an attribute gage from the widths of the uncertain (Region II) areas around the specification limits.",
            "Gage Studies - Signal Theory Method.md",
            {"spc", "gage", "signal", "attribute", "region ii"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Measurement", "Appraisal Column(s) (1/0)", InputKind::NumericColumnList, true, "1 = judged acceptable, 0 = judged unacceptable. One column, or several columns with one row per part.", ""},
            {"Part", "Part Column", InputKind::AnyColumn, false, "Part IDs. Optional only with one row per part.", ""},
            {"Operator", "Operator Column", InputKind::AnyColumn, false, "Operator/appraiser IDs. Leave blank with one row per part.", ""},
            {"Reference", "Reference Value Column", InputKind::NumericColumn, true, "Measured value of the critical variable for each part.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            operators_option(),
            {"Tolerance", "Tolerance (USL - LSL, optional)", OptionKind::String, "", 0.0, 0.0, false, {}, "Needed for %GRR."},
            {"StudyVarMult", "Sigma Intervals (K)", OptionKind::Double, 6.0, 1.0, 10.0, true, {}, "Typically 5.15 or 6.0."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "Region II Areas", OutputKind::Table, true, {}},
                {"plot", "Signal Theory Plot", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const auto tol = opt.optional_positive("Tolerance");
        const double k = opt.number("StudyVarMult", 6.0, 1.0, 10.0);
        if (opt.failed()) return opt.error();
        if (auto ref = require_column(db, req, "Reference"); !ref) return ref.error();
        auto st_res = extract_appraisals(db, req, false);
        if (!st_res) return st_res.error();
        const auto& st = *st_res;

        std::vector<double> rejects(st.parts.size(), 0.0);
        const double total = static_cast<double>(st.operators.size() * st.trials);
        constexpr double kInf = std::numeric_limits<double>::infinity();
        double accept_lo = kInf, accept_hi = -kInf;
        for (size_t p = 0; p < st.parts.size(); ++p) {
            for (const auto& r : st.rating[p]) rejects[p] += static_cast<double>(std::count(r.begin(), r.end(), 0));
            if (rejects[p] == 0.0) {
                accept_lo = std::min(accept_lo, st.reference[p]);
                accept_hi = std::max(accept_hi, st.reference[p]);
            }
        }
        double reject_lo = -kInf, reject_hi = kInf;
        for (size_t p = 0; p < st.parts.size(); ++p) {
            if (rejects[p] < total) continue;
            if (st.reference[p] < accept_lo) reject_lo = std::max(reject_lo, st.reference[p]);
            if (st.reference[p] > accept_hi) reject_hi = std::min(reject_hi, st.reference[p]);
        }
        const bool upper = std::isfinite(reject_hi), lower = std::isfinite(reject_lo);
        if (!std::isfinite(accept_lo) || (!upper && !lower)) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "Need at least one part accepted on every trial and, below or above it, one rejected on every trial.");
        }

        TableOutput tbl;
        tbl.key = "summary";
        tbl.title = "Region II Areas";
        tbl.headers = {"Specification Limit", "Last Accepted by All", "First Rejected by All", "Region II Width"};
        double width = 0.0;
        ProcedureOutput out;
        if (upper) {
            tbl.rows.push_back({"Upper", accept_hi, reject_hi, reject_hi - accept_hi});
            width += reject_hi - accept_hi;
            out.scalars["width_upper"] = reject_hi - accept_hi;
        }
        if (lower) {
            tbl.rows.push_back({"Lower", accept_lo, reject_lo, accept_lo - reject_lo});
            width += accept_lo - reject_lo;
            out.scalars["width_lower"] = accept_lo - reject_lo;
        }
        if (upper && lower) {
            width *= 0.5;
        } else {
            out.warnings.push_back("The parts cover only one specification limit; the result rests on that side alone.");
        }
        tbl.rows.push_back({"Average", std::monostate{}, std::monostate{}, width});

        out.procedure_id = "GAGE_SIGNAL";
        out.title = "Gage Signal Theory Method";
        out.scalars["region2_width"] = width;
        out.alert_status = "ok";
        out.analysis_summary = "Signal theory: average Region II width=" + fmt_num(width, 6);
        if (tol) {
            // The Region II width covers 99% of the measurement error, 5.15 sigma.
            const double pct = 100.0 * k * (width / 5.15) / *tol;
            out.scalars["pct_grr"] = pct;
            out.alert_status = pct > 30.0 ? "alert" : (pct > 10.0 ? "warning" : "ok");
            out.analysis_summary += ", %GRR=" + fmt_num(pct) + "% of tolerance";
            tbl.footnotes.push_back("Tolerance = " + fmt_num(*tol) + "; %GRR = " + fmt_num(pct, 6) + "% based on a " +
                                    fmt_num(k) + " sigma spread.");
        } else {
            out.warnings.push_back("Enter the tolerance to compute %GRR.");
        }
        out.analysis_summary += ".";
        tbl.summary_text = out.analysis_summary;
        out.tables.push_back(std::move(tbl));

        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Signal Theory Plot";
        plot.kind = PlotKind::Scatter;
        plot.x_label = "Reference Value";
        plot.y_label = "Rejections (of " + fmt_num(total, 6) + ")";
        plot.series.push_back({"Parts", PlotKind::Scatter, st.reference, rejects, {}, {}, {}, {}, {}, st.parts, {}, "#2563EB", "solid", 1.0, 6.0, true, false});
        for (const auto& [on, a, b] : {std::tuple{lower, reject_lo, accept_lo}, std::tuple{upper, accept_hi, reject_hi}}) {
            if (!on) continue;
            plot.ref_lines.push_back({false, a, "Region II", "#94A3B8", "dash"});
            plot.ref_lines.push_back({false, b, "", "#94A3B8", "dash"});
        }
        out.plots.push_back(std::move(plot));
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
            {"Measurement", "Measured Value Column(s)", InputKind::NumericColumnList, true,
             "Observed gage measurements: one column, or several columns with one row per part.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Tolerance", "Process Variation (optional)", OptionKind::String, "", 0.0, 0.0, false, {},
             "Range of normal process variation, used for %Linearity and %Bias. Blank uses the range of the reference values."},
            {"Confidence", "Confidence Level", OptionKind::Double, 0.95, 0.5, 0.9999, true, {}, "Level of the confidence band and of the prediction limits in the accuracy plot."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "Linearity & Bias Summary", OutputKind::Table, true, {}},
                {"lackfit", "Lack-of-Fit Test", OutputKind::Table, true, {}},
                {"plot", "Linearity Plot", OutputKind::Plot, true, {}},
                {"accuracy_plot", "Accuracy Plot", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto ref_res = require_column(db, req, "Reference");
        if (!ref_res) return ref_res.error();
        const auto names = req.input_list("Measurement");
        if (names.empty()) return st::core::make_error(ErrorCode::InvalidArgument, "Missing required input column: Measurement");
        OptionReader opt(req);
        const auto given = opt.optional_positive("Tolerance");
        const double conf = opt.number("Confidence", 0.95, 0.5, 0.9999);
        if (opt.failed()) return opt.error();
        PairedXY paired;
        for (const auto& name : names) {
            const auto* column = db.resolve_column(name);
            if (!column) return st::core::make_error(ErrorCode::InvalidArgument, "Column not found: " + name);
            const auto one = extract_paired_numeric(**ref_res, *column, req);
            paired.x.insert(paired.x.end(), one.x.begin(), one.x.end());
            paired.y.insert(paired.y.end(), one.y.begin(), one.y.end());
        }
        const size_t n = paired.x.size();
        if (n < 3) return st::core::make_error(ErrorCode::InsufficientData, "Need at least 3 paired observations.");

        const auto sx = st::math::compute_summary_stats(paired.x);
        if (!(sx.range > 0.0)) {
            return st::core::make_error(ErrorCode::InsufficientData,
                "All reference values are equal, so linearity cannot be estimated.");
        }
        const double process_variation = given.value_or(sx.range);
        std::vector<double> bias(n);
        std::map<double, std::vector<double>> by_ref;
        for (size_t i = 0; i < n; ++i) {
            bias[i] = paired.y[i] - paired.x[i];
            by_ref[paired.x[i]].push_back(bias[i]);
        }
        const double noise = std::max(noise_floor(paired.x), noise_floor(paired.y));
        const auto clean = [&](double ss) { return ss <= noise ? 0.0 : ss; };
        const double avg_bias = st::math::compute_summary_stats(bias).mean;
        double sxx = 0.0, sxy = 0.0;
        for (size_t i = 0; i < n; ++i) {
            sxx += (paired.x[i] - sx.mean) * (paired.x[i] - sx.mean);
            sxy += (paired.x[i] - sx.mean) * (bias[i] - avg_bias);
        }
        const double ss_model = clean(sxy * sxy / sxx);
        const double slope = ss_model > 0.0 ? sxy / sxx : 0.0;
        const double intercept = avg_bias - slope * sx.mean;
        double sse = 0.0, ss_pure = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double e = (bias[i] - avg_bias) - slope * (paired.x[i] - sx.mean);
            sse += e * e;
        }
        for (const auto& entry : by_ref) {
            const double mean = st::math::compute_summary_stats(entry.second).mean;
            for (double v : entry.second) ss_pure += (v - mean) * (v - mean);
        }
        sse = clean(sse);
        ss_pure = clean(ss_pure);
        const double df = static_cast<double>(n) - 2.0;
        const double mse = sse / df;
        const FTest model = f_test(ss_model, 1.0, mse, df);
        const double df_pure = static_cast<double>(n - by_ref.size());
        const double df_lack = static_cast<double>(by_ref.size()) - 2.0;

        const double linearity = std::abs(slope) * process_variation;
        const double pct_lin = std::abs(slope) * 100.0;
        const double pct_bias = 100.0 * std::abs(avg_bias) / process_variation;

        ProcedureOutput out;
        out.procedure_id = "GAGELINEARITY";
        out.title = "Gage Linearity and Accuracy";
        out.scalars["slope"] = slope;
        out.scalars["intercept"] = intercept;
        out.scalars["avg_bias"] = avg_bias;
        out.scalars["linearity"] = linearity;
        out.scalars["pct_linearity"] = pct_lin;
        out.scalars["pct_bias"] = pct_bias;
        out.scalars["process_variation"] = process_variation;
        const bool varies = ss_model + sse > 0.0;
        const double r_squared = varies ? ss_model / (ss_model + sse) : 0.0;
        if (varies) out.scalars["r_squared"] = r_squared;
        if (model.p_value) out.scalars["slope_pvalue"] = *model.p_value;
        out.alert_status = (model.p_value && *model.p_value < 0.05) ? "warning" : "ok";
        const std::string p_text = model.p_value ? fmt_num(*model.p_value) : std::string("not computable");
        out.analysis_summary = "Bias = " + fmt_num(intercept) + " + " + fmt_num(slope) + "*Ref (" +
                               (varies ? "R^2=" + fmt_num(r_squared) + ", " : std::string()) + "p_slope=" + p_text +
                               "); %Linearity=" + fmt_num(pct_lin) + ", %Bias=" + fmt_num(pct_bias) + ".";

        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Observations (n)", static_cast<int64_t>(n)},
            {"Average Bias", avg_bias},
            {"Intercept", intercept},
            {"Slope (Linearity Error)", slope}
        };
        if (mse > 0.0) {
            kv.push_back({"Slope SE", std::sqrt(mse / sxx)});
            kv.push_back({"Slope t-stat", slope / std::sqrt(mse / sxx)});
        }
        kv.push_back({"Slope p-value", model.p_value ? CellValue{*model.p_value} : CellValue{p_text}});
        if (varies) kv.push_back({"R-Squared", r_squared});
        kv.push_back({given ? "Process Variation" : "Process Variation (range of references)", process_variation});
        kv.push_back({"Linearity (|slope| * process variation)", linearity});
        kv.push_back({"% Linearity", pct_lin});
        kv.push_back({"% Bias", pct_bias});
        out.tables.push_back(make_kv_table("summary", "Linearity & Bias Summary", kv, out.analysis_summary));

        TableOutput lof;
        lof.key = "lackfit";
        lof.title = "Analysis of Variance with Lack-of-Fit";
        lof.headers = {"Source", "SS", "DF", "MS", "F", "p-value"};
        lof.rows.push_back({"Model", ss_model, static_cast<int64_t>(1), ss_model, model.f, model.p});
        lof.rows.push_back({"Residual", sse, static_cast<int64_t>(df), mse, std::monostate{}, std::monostate{}});
        if (df_pure > 0.0 && df_lack > 0.0) {
            const double ss_lack = clean(std::max(0.0, sse - ss_pure));
            const FTest lack = f_test(ss_lack / df_lack, df_lack, ss_pure / df_pure, df_pure);
            lof.rows.push_back({"Lack-of-Fit", ss_lack, static_cast<int64_t>(df_lack), lack.ms, lack.f, lack.p});
            lof.rows.push_back({"Pure Error", ss_pure, static_cast<int64_t>(df_pure), ss_pure / df_pure, std::monostate{}, std::monostate{}});
            if (lack.p_value) out.scalars["lack_of_fit_pvalue"] = *lack.p_value;
        } else {
            lof.footnotes.push_back("The lack-of-fit test needs repeated measurements and at least 3 reference values.");
        }
        lof.rows.push_back({"Total (Corr.)", ss_model + sse, static_cast<int64_t>(n - 1), std::monostate{}, std::monostate{}, std::monostate{}});
        out.tables.push_back(std::move(lof));

        // Fitted line with its confidence band, and the average bias at each reference value.
        std::vector<double> gx, fit, lo, hi, rx, rmean;
        const double t = st::math::t_quantile(0.5 + 0.5 * conf, df);
        for (int i = 0; i <= 50; ++i) {
            const double x = sx.minimum + sx.range * i / 50.0;
            const double half = t * std::sqrt(mse * (1.0 / static_cast<double>(n) + (x - sx.mean) * (x - sx.mean) / sxx));
            gx.push_back(x);
            fit.push_back(intercept + slope * x);
            lo.push_back(fit.back() - half);
            hi.push_back(fit.back() + half);
        }
        for (const auto& entry : by_ref) {
            rx.push_back(entry.first);
            rmean.push_back(st::math::compute_summary_stats(entry.second).mean);
        }
        const std::string band = fmt_num(100.0 * conf, 4) + "% confidence limit";
        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Gage Linearity Plot (Bias vs Reference)";
        plot.kind = PlotKind::Scatter;
        plot.x_label = "Reference";
        plot.y_label = "Bias (Measured - Reference)";
        plot.series.push_back({"Observed Bias", PlotKind::Scatter, paired.x, bias, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 1.0, 6.0, true, false});
        plot.series.push_back({"Average Bias", PlotKind::Scatter, rx, rmean, {}, {}, {}, {}, {}, {}, {}, "#16A34A", "solid", 1.0, 8.0, true, false});
        plot.series.push_back({"Regression Fit", PlotKind::Line, gx, fit, {}, {}, {}, {}, {}, {}, {}, "#1D4ED8", "solid", 2.0, 0.0, false, true});
        plot.series.push_back({"Lower " + band, PlotKind::Line, gx, lo, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.0, 0.0, false, true});
        plot.series.push_back({"Upper " + band, PlotKind::Line, gx, hi, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.0, 0.0, false, true});
        plot.ref_lines.push_back({true, 0.0, "Zero Bias", "#16A34A", "dash"});
        out.plots.push_back(std::move(plot));

        // Accuracy = reference - measured, with prediction limits for single measurements.
        std::vector<double> accuracy, acc_mean, acc_fit, acc_lo, acc_hi;
        for (double v : bias) accuracy.push_back(-v);
        for (double v : rmean) acc_mean.push_back(-v);
        for (size_t i = 0; i < gx.size(); ++i) {
            const double half = t * std::sqrt(mse * (1.0 + 1.0 / static_cast<double>(n) + (gx[i] - sx.mean) * (gx[i] - sx.mean) / sxx));
            acc_fit.push_back(-fit[i]);
            acc_lo.push_back(-fit[i] - half);
            acc_hi.push_back(-fit[i] + half);
        }
        const std::string pred = fmt_num(100.0 * conf, 4) + "% prediction limit";
        PlotSpec acc;
        acc.key = "accuracy_plot";
        acc.title = "Accuracy Plot";
        acc.subtitle = "Y = " + fmt_num(-intercept, 6) + " + " + fmt_num(-slope, 6) + "*X";
        acc.kind = PlotKind::Scatter;
        acc.x_label = "Reference";
        acc.y_label = "Accuracy (Reference - Measured)";
        acc.series.push_back({"Accuracy", PlotKind::Scatter, paired.x, accuracy, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 1.0, 6.0, true, false});
        acc.series.push_back({"Average Accuracy", PlotKind::Scatter, rx, acc_mean, {}, {}, {}, {}, {}, {}, {}, "#16A34A", "solid", 1.0, 8.0, true, false});
        acc.series.push_back({"Regression Fit", PlotKind::Line, gx, acc_fit, {}, {}, {}, {}, {}, {}, {}, "#1D4ED8", "solid", 2.0, 0.0, false, true});
        acc.series.push_back({"Lower " + pred, PlotKind::Line, gx, acc_lo, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.0, 0.0, false, true});
        acc.series.push_back({"Upper " + pred, PlotKind::Line, gx, acc_hi, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "dash", 1.0, 0.0, false, true});
        acc.ref_lines.push_back({true, 0.0, "Zero", "#16A34A", "dash"});
        out.plots.push_back(std::move(acc));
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
