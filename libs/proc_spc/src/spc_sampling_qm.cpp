#include "spc_common.hpp"
#include "spc_milstd_tables.hpp"

#include <cmath>
#include <map>
#include <numeric>
#include <random>

namespace st::proc::spc {

namespace {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::JobContext;
using st::core::Result;
using st::model::DataBook;

PlotSpec make_oc_plot(const std::string& title, const std::string& x_label,
                      const std::vector<double>& p_vals, const std::vector<double>& pa_vals,
                      double aql, double ltpd) {
    PlotSpec plot;
    plot.key = "oc_plot";
    plot.title = title;
    plot.kind = PlotKind::Line;
    plot.x_label = x_label;
    plot.y_label = "Probability of Acceptance";
    plot.series.push_back({"OC Curve", PlotKind::Line, p_vals, pa_vals, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 2.0, 3.0, false, true});
    if (aql > 0.0) plot.ref_lines.push_back({false, aql, "AQL = " + fmt_num(aql), "#16A34A", "dash"});
    if (ltpd > 0.0) plot.ref_lines.push_back({false, ltpd, "LTPD = " + fmt_num(ltpd), "#DC2626", "dash"});
    return plot;
}

// Smallest single-sampling attribute plan with Pa(p1) >= 1 - alpha and Pa(p2) <= beta.
std::optional<std::pair<int, int>> solve_attr_sampling_plan(double p1, double p2, double alpha, double beta) {
    constexpr int kMaxN = 1000000;
    const auto pa = [](int n, int c, double p) { return st::math::binomial_cdf(c, n, p); };
    int lo = 0;
    for (int c = 0; c <= 2000; ++c) {
        // Pa falls with n, so the smallest n that protects against p2 is found by bisection.
        if (pa(kMaxN, c, p2) > beta) return std::nullopt;
        int hi = kMaxN;
        while (hi - lo > 1) {
            const int mid = lo + (hi - lo) / 2;
            (pa(mid, c, p2) <= beta ? hi : lo) = mid;
        }
        if (pa(hi, c, p1) >= 1.0 - alpha) return std::make_pair(hi, c);
        lo = hi;  // the next c needs a larger n
    }
    return std::nullopt;
}

// Argument in [lo, hi] at which the decreasing function f crosses `target`.
template <class F>
double solve_decreasing(F f, double lo, double hi, double target) {
    for (int i = 0; i < 100; ++i) {
        const double mid = 0.5 * (lo + hi);
        (f(mid) > target ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

OptionSpec inspection_option() {
    return {"InspectionType", "Type of Inspection", OptionKind::Enum, "Normal", 0.0, 0.0, false,
            {"Normal", "Tightened", "Reduced"}, "Tightened after poor results, reduced after very good ones."};
}

milstd::Inspection read_inspection(OptionReader& opt, std::string& name) {
    name = opt.choice("InspectionType", "Normal", {"Normal", "Tightened", "Reduced"});
    if (name == "Tightened") return milstd::Inspection::Tightened;
    return name == "Reduced" ? milstd::Inspection::Reduced : milstd::Inspection::Normal;
}

st::core::Error inspect_all(const std::string& letter, int n, double lot) {
    return st::core::make_error(ErrorCode::InvalidArgument,
        "The plan (code letter " + letter + ") calls for a sample of " + std::to_string(n) + " but the lot has only " +
        fmt_num(lot, 10) + " units. The standard then requires 100% inspection.");
}

// =============================================================================
// Sample results for the variables plans
// =============================================================================
struct SampleResult {
    bool given{false};
    double mean{0.0};
    double sigma{0.0};
    std::vector<double> data;
    std::optional<double> lsl, usl;
};

std::vector<OptionSpec> sample_options() {
    return {
        {"LSL", "Lower Spec Limit (LSL)", OptionKind::String, "", 0.0, 0.0, false, {}, "Needed only to judge a sample."},
        {"USL", "Upper Spec Limit (USL)", OptionKind::String, "", 0.0, 0.0, false, {}, "Needed only to judge a sample."},
        {"Mean", "Sample Mean", OptionKind::String, "", 0.0, 0.0, false, {}, "Enter with Sigma to judge a lot without the data column."},
        {"Sigma", "Standard Deviation", OptionKind::String, "", 0.0, 0.0, false, {},
         "Sample standard deviation, or the known sigma when variability is known."}
    };
}

// Reads the measurements, or their mean and sigma, or neither (plan only).
Result<SampleResult> read_sample(const DataBook& db, const ProcedureRequest& req, OptionReader& opt, bool sigma_known, int plan_n) {
    SampleResult s;
    s.lsl = opt.optional("LSL");
    s.usl = opt.optional("USL");
    const auto mean = opt.optional("Mean");
    const auto sigma = opt.optional_positive("Sigma");
    if (opt.failed()) return opt.error();
    auto col = optional_column(db, req, "Data");
    if (!col) return col.error();
    const auto fail = [](const std::string& text) { return st::core::make_error(ErrorCode::InvalidArgument, text); };
    if (*col) {
        if (mean) return fail("Give either the data column or the sample mean, not both.");
        s.data = extract_numeric_column(**col, req);
        if (s.data.size() != static_cast<size_t>(plan_n)) {
            return fail("The plan needs a sample of " + std::to_string(plan_n) + ", but the data column has " +
                        std::to_string(s.data.size()) + " values.");
        }
        const auto ss = st::math::compute_summary_stats(s.data);
        if (sigma_known && !sigma) return fail("Enter the known standard deviation (option Sigma).");
        if (!sigma_known && sigma) return fail("Sigma is calculated from the data; leave it blank unless variability is known.");
        s.mean = ss.mean;
        s.sigma = sigma.value_or(ss.stddev);
    } else if (mean && sigma) {
        s.mean = *mean;
        s.sigma = *sigma;
    } else if (mean || sigma) {
        return fail("Enter both the sample mean and the standard deviation to judge a lot.");
    } else {
        return s;
    }
    s.given = true;
    if (!s.lsl && !s.usl) return fail("Enter at least one specification limit (LSL or USL) to judge the lot.");
    if (s.lsl && s.usl && *s.usl <= *s.lsl) return fail("USL must exceed LSL.");
    if (!(s.sigma > 0.0)) {
        return st::core::make_error(ErrorCode::InsufficientData,
            "The sample values are all equal, so the quality index is not computable.");
    }
    return s;
}

// =============================================================================
// 1. MILSTD105E — MIL-STD-105E (ANSI Z1.4 / ISO 2859) Attribute Acceptance Sampling
// =============================================================================
class MilStd105EProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MILSTD105E", "MIL-STD-105E (Attributes Sampling)",
            "SPC/Acceptance Sampling/MIL-STD-105E (Attributes)", "SPC",
            "MIL-STD-105E single, double and multiple sampling plans from the tables of the standard, with OC and ASN curves.",
            "MIL-STD-105E (Acceptance Sampling for Attributes).md",
            {"spc", "sampling", "mil-std-105e", "z1.4", "oc curve", "aql"},
            {"Z14", "ANSIZ14"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"Attribute", "Attribute", OptionKind::Enum, "Percent nonconforming", 0.0, 0.0, false,
             {"Percent nonconforming", "Nonconformities per unit"}, "What the acceptance number counts."},
            {"LotSize", "Lot Size (N)", OptionKind::Int, 1000, 2.0, 1e9, true, {}, "Total units in lot."},
            {"InspectionLevel", "Inspection Level", OptionKind::Enum, "II", 0.0, 0.0, false,
             {"S-1", "S-2", "S-3", "S-4", "I", "II", "III"}, "Level II unless specified otherwise."},
            {"AQL", "AQL (% or per 100 units)", OptionKind::Double, 1.0, 0.01, 1000.0, true, {},
             "One of the values of the standard: 0.01, 0.015, 0.025, 0.04, 0.065, 0.1, 0.15, 0.25, 0.4, 0.65, 1, 1.5, 2.5, 4, "
             "6.5, 10 and, for nonconformities, 15 to 1000."},
            inspection_option(),
            {"Plan", "Sampling Plan", OptionKind::Enum, "Single", 0.0, 0.0, false, {"Single", "Double", "Multiple"},
             "Number of stages: 1, 2 or 7."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Sampling Plan Summary", OutputKind::Table, true, {}},
            {"stages", "Sampling Plan", OutputKind::Table, true, {}},
            {"oc_plot", "Operating Characteristic Curve", OutputKind::Plot, true, {}},
            {"asn_plot", "Average Sample Number Curve", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook&, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const bool percent = opt.choice("Attribute", "Percent nonconforming",
                                        {"Percent nonconforming", "Nonconformities per unit"}) == "Percent nonconforming";
        const double lot = opt.integer("LotSize", 1000, 2, 1000000000);
        const std::string level = opt.choice("InspectionLevel", "II", {"S-1", "S-2", "S-3", "S-4", "I", "II", "III"});
        const double aql_pct = opt.number("AQL", 1.0, 0.01, 1000.0);
        std::string inspection_name;
        const auto inspection = read_inspection(opt, inspection_name);
        const std::string kind_name = opt.choice("Plan", "Single", {"Single", "Double", "Multiple"});
        if (percent && aql_pct > 10.0) {
            opt.fail("AQL values above 10 apply to nonconformities per 100 units only.");
        }
        if (opt.failed()) return opt.error();
        const auto kind = kind_name == "Single" ? milstd::PlanKind::Single
                        : (kind_name == "Double" ? milstd::PlanKind::Double : milstd::PlanKind::Multiple);
        auto plan_res = milstd::plan_105e(lot, level, aql_pct, inspection, kind);
        if (!plan_res) return plan_res.error();
        const auto& plan = *plan_res;
        const auto& stages = plan.stages;
        const int n1 = stages.front().n;
        if (n1 >= lot) return inspect_all(plan.letter, n1, lot);

        const Performance at_aql = performance(plan, percent, aql_pct / 100.0, lot);
        const auto pa_at = [&](double q) { return performance(plan, percent, q, lot).accept; };
        double upper = percent ? 1.0 : 0.01;
        while (!percent && pa_at(upper) > 1e-4) upper *= 2.0;
        const double ltpd = solve_decreasing(pa_at, 0.0, upper, 0.10);

        std::vector<double> xs, pas, asns;
        const double x_max = solve_decreasing(pa_at, 0.0, upper, 0.005);
        double aoql = 0.0;
        for (int i = 0; i <= 200; ++i) {
            const double q = x_max * i / 200.0;
            const Performance r = performance(plan, percent, q, lot);
            xs.push_back(100.0 * q);
            pas.push_back(r.accept);
            asns.push_back(r.average_n);
            aoql = std::max(aoql, r.outgoing);
        }

        ProcedureOutput out;
        out.procedure_id = "MILSTD105E";
        out.title = "MIL-STD-105E (Attributes Sampling)";
        out.scalars["sample_size"] = n1;
        out.scalars["accept_number"] = stages.back().accept;
        out.scalars["reject_number"] = stages.back().reject;
        out.scalars["stages"] = static_cast<double>(stages.size());
        out.scalars["pa_at_aql"] = at_aql.accept;
        out.scalars["asn_at_aql"] = at_aql.average_n;
        out.scalars["aoql"] = aoql;
        out.scalars["ltpd_10pct"] = ltpd;
        out.alert_status = "ok";
        const std::string used = plan.kind == milstd::PlanKind::Single ? "single"
                               : (plan.kind == milstd::PlanKind::Double ? "double" : "multiple");
        if (plan.kind != kind) {
            out.warnings.push_back("The standard has no " + std::string(kind == milstd::PlanKind::Double ? "double" : "multiple") +
                                   " plan here and refers to the " + used + " plan, which is shown.");
        }
        int cumulative = 0;
        TableOutput st_tbl;
        st_tbl.key = "stages";
        st_tbl.title = "Sampling Plan (code " + plan.letter + ")";
        st_tbl.headers = {"Stage", "Sample Size", "Cumulative Size", "Acceptance Number", "Rejection Number"};
        for (size_t i = 0; i < stages.size(); ++i) {
            cumulative += stages[i].n;
            st_tbl.rows.push_back({static_cast<int64_t>(i + 1), static_cast<int64_t>(stages[i].n), static_cast<int64_t>(cumulative),
                                   stages[i].accept < 0 ? CellValue{std::string("not permitted")}
                                                        : CellValue{static_cast<int64_t>(stages[i].accept)},
                                   static_cast<int64_t>(stages[i].reject)});
        }
        if (inspection == milstd::Inspection::Reduced) {
            st_tbl.footnotes.push_back("If the last acceptance number is exceeded but the rejection number is not reached, accept the "
                                       "lot and return to normal inspection.");
        }
        if (cumulative > lot) {
            out.warnings.push_back("All stages together need " + std::to_string(cumulative) + " units, more than the lot contains.");
        }
        out.analysis_summary = "MIL-STD-105E " + used + " plan, code " + plan.letter + " (N=" + fmt_num(lot, 10) + ", level " + level +
                               ", AQL=" + fmt_num(aql_pct) + ", " + inspection_name + "): n=" + std::to_string(n1) +
                               (stages.size() > 1 ? " per stage, final" : ",") + " Ac=" + std::to_string(stages.back().accept) +
                               ", Re=" + std::to_string(stages.back().reject) + ", Pa(AQL)=" + fmt_num(at_aql.accept) + ".";

        const std::string unit = percent ? "% nonconforming" : "nonconformities per 100 units";
        out.tables.push_back(make_kv_table("summary", "Sampling Plan Summary", {
            {"Attribute", std::string(percent ? "Percent nonconforming" : "Nonconformities per unit")},
            {"Lot Size (N)", static_cast<int64_t>(lot)},
            {"Inspection Level", level},
            {"AQL (" + unit + ")", aql_pct},
            {"Type of Inspection", inspection_name},
            {"Code Letter (Table I)", plan.letter_table1},
            {"Code Letter of the Plan Used", plan.letter},
            {"Pa at AQL", at_aql.accept},
            {"Average Sample Number at AQL", at_aql.average_n},
            {"Quality at Pa = 0.10 (" + unit + ")", 100.0 * ltpd},
            {"AOQL (" + unit + ")", 100.0 * aoql}
        }, out.analysis_summary));
        out.tables.push_back(std::move(st_tbl));
        const std::string x_label = percent ? "Percent Nonconforming" : "Nonconformities per 100 Units";
        out.plots.push_back(make_oc_plot("MIL-STD-105E OC Curve", x_label, xs, pas, aql_pct, 100.0 * ltpd));
        PlotSpec asn;
        asn.key = "asn_plot";
        asn.title = "MIL-STD-105E Average Sample Number Curve";
        asn.kind = PlotKind::Line;
        asn.x_label = x_label;
        asn.y_label = "Average Sample Number";
        asn.series.push_back({"ASN", PlotKind::Line, xs, asns, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 2.0, 3.0, false, true});
        out.plots.push_back(std::move(asn));
        return out;
    }

private:
    struct Performance {
        double accept{0.0};     // probability of acceptance
        double average_n{0.0};  // average sample number
        double outgoing{0.0};   // average outgoing quality with rejected lots rectified
    };

    // q: fraction nonconforming, or nonconformities per unit.
    static Performance performance(const milstd::AttributePlan& plan, bool percent, double q, double lot) {
        Performance r;
        std::vector<double> state = {1.0};  // state[d]: probability of continuing with d counted so far
        int total_n = 0;
        for (size_t s = 0; s < plan.stages.size(); ++s) {
            const auto& stage = plan.stages[s];
            const bool last = s + 1 == plan.stages.size();
            const auto cdf = [&](int c) {
                if (c < 0) return 0.0;
                if (percent) return c >= stage.n ? 1.0 : st::math::binomial_cdf(c, stage.n, q);
                return q > 0.0 ? st::math::poisson_cdf(c, stage.n * q) : 1.0;
            };
            total_n += stage.n;
            std::vector<double> next(static_cast<size_t>(stage.reject), 0.0);
            double accepted = 0.0;
            for (size_t d = 0; d < state.size(); ++d) {
                r.average_n += state[d] * stage.n;
                for (int k = static_cast<int>(d); k < stage.reject; ++k) {
                    const int found = k - static_cast<int>(d);
                    const double prob = state[d] * (cdf(found) - cdf(found - 1));
                    // At the last stage a lot that is not rejected is accepted (reduced inspection has a gap).
                    if (k <= stage.accept || last) accepted += prob;
                    else next[static_cast<size_t>(k)] += prob;
                }
            }
            r.accept += accepted;
            r.outgoing += accepted * q * std::max(0.0, lot - total_n) / lot;
            state = std::move(next);
        }
        return r;
    }
};

// =============================================================================
// 2. MILSTD414 — MIL-STD-414 (1957) Variables Acceptance Sampling
// =============================================================================
class MilStd414Proc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MILSTD414", "MIL-STD-414 (Variables Sampling)",
            "SPC/Acceptance Sampling/MIL-STD-414 (Variables)", "SPC",
            "MIL-STD-414 plans for percent nonconforming, variability known or unknown, and the decision for a sample.",
            "MIL-STD-414 (Acceptance Sampling for Variables).md",
            {"spc", "sampling", "mil-std-414", "z1.9", "variables"},
            {"Z19", "ANSIZ19"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Sample Measurements", InputKind::NumericColumn, false, "Optional: measurements to judge the lot by.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        std::vector<OptionSpec> o = {
            {"Variability", "Variability", OptionKind::Enum, "Unknown", 0.0, 0.0, false, {"Unknown", "Known"},
             "Whether the process standard deviation is known."},
            {"CodeLetters", "Code Letters", OptionKind::Enum, "Original", 0.0, 0.0, false, {"Original", "Revised"},
             "Original: MIL-STD-414 of 1957. Revised: ANSI/ASQC Z1.9 of 1980 and later, whose tables are not included; see Revised Plans."},
            {"RevisedPlans", "Revised Plans", OptionKind::Enum, "Tabled", 0.0, 0.0, false, {"Tabled", "Derived"},
             "For the revised code letters. Tabled: only the published plan that is known. Derived: normal inspection, with k and M "
             "taken from the MIL-STD-414 (1957) plan of the same sample size; not the published values."},
            {"LotSize", "Lot Size (N)", OptionKind::Int, 1000, 3.0, 1e9, true, {}, "Total units in lot."},
            {"InspectionLevel", "Inspection Level", OptionKind::Enum, "Automatic", 0.0, 0.0, false,
             {"Automatic", "I", "II", "III", "IV", "V", "S3", "S4"},
             "Original code letters: I to V, IV unless specified otherwise. Revised: S3, S4, I, II and III, II unless specified otherwise. "
             "Automatic: the usual one, IV or II."},
            {"AQL", "AQL (% nonconforming)", OptionKind::Double, 1.0, 0.01, 16.4, true, {},
             "In percent. Converted to the nearest AQL column by Table A-1 of the standard."},
            inspection_option()
        };
        for (auto& s : sample_options()) o.push_back(std::move(s));
        return o;
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Variables Plan Summary", OutputKind::Table, true, {}},
            {"sample", "Sample Results", OutputKind::Table, true, {}},
            {"oc_plot", "Operating Characteristic Curve", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const bool known = opt.choice("Variability", "Unknown", {"Unknown", "Known"}) == "Known";
        const bool revised = opt.choice("CodeLetters", "Original", {"Original", "Revised"}) == "Revised";
        const double lot = opt.integer("LotSize", 1000, 3, 1000000000);
        std::string level = opt.choice("InspectionLevel", "Automatic", {"Automatic", "I", "II", "III", "IV", "V", "S3", "S4"});
        if (level == "Automatic") level = revised ? "II" : "IV";
        const bool derive = opt.choice("RevisedPlans", "Tabled", {"Tabled", "Derived"}) == "Derived";
        const double aql = opt.number("AQL", 1.0, 0.01, 16.4);
        std::string inspection_name;
        const auto inspection = read_inspection(opt, inspection_name);
        if (opt.failed()) return opt.error();

        milstd::VariablesPlan plan;
        bool derived = false;
        if (!revised) {
            if (level == "S3" || level == "S4") {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "Inspection level " + level + " belongs to the revised code letters. MIL-STD-414 (1957) has levels I to V.");
            }
            auto res = milstd::plan_414(lot, level, aql, inspection, known);
            if (!res) return res.error();
            plan = *res;
        } else if (!known && lot >= 26 && lot <= 50 && level == "II" && aql == 1.0 && inspection == milstd::Inspection::Normal) {
            // The one plan of the revised standard that the product specification documents.
            plan = {"D", "D", 1.0, 5, 0.0, 3.33};
            plan.k = solve_decreasing([&](double q) { return percent_beyond(q, 5, false); }, 0.0, 10.0, plan.m);
        } else if (inspection != milstd::Inspection::Normal) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "Not available: the tables of the revised standard (ANSI/ASQC Z1.9) are not included, and its tightened and reduced "
                "plans cannot be derived. Use normal inspection or the original code letters.");
        } else if (!derive) {
            return st::core::make_error(ErrorCode::InvalidArgument,
                "Not available: the tables of the revised standard (ANSI/ASQC Z1.9) are not included. Only the plan for lots of 26 "
                "to 50, level II, AQL 1%, normal inspection and unknown variability is known. Use the original code letters, or set "
                "Revised Plans to Derived for plans derived from MIL-STD-414 (1957).");
        } else {
            auto res = milstd::plan_414_revised(lot, level, aql, known);
            if (!res) return res.error();
            plan = *res;
            derived = true;
        }
        if (plan.n >= lot) return inspect_all(plan.letter, plan.n, lot);
        auto sample = read_sample(db, req, opt, known, plan.n);
        if (!sample) return sample.error();

        // OC curve for one specification limit.
        const double sqn = std::sqrt(static_cast<double>(plan.n));
        const auto pa_at = [&](double p) {
            const double z = -st::math::normal_quantile(p);
            if (known) return st::math::normal_cdf((z - plan.k) * sqn);
            return 1.0 - noncentral_t_cdf(plan.k * sqn, plan.n - 1.0, z * sqn);
        };
        const double ltpd = solve_decreasing(pa_at, 1e-9, 1.0 - 1e-9, 0.10);
        const double p_max = solve_decreasing(pa_at, 1e-9, 1.0 - 1e-9, 0.01);
        std::vector<double> xs = {0.0}, pas = {1.0};
        for (int i = 1; i <= 100; ++i) {
            job.throw_if_cancelled();
            xs.push_back(p_max * i);
            pas.push_back(pa_at(p_max * i / 100.0));
        }

        ProcedureOutput out;
        out.procedure_id = "MILSTD414";
        out.title = "MIL-STD-414 (Variables Sampling)";
        out.scalars["sample_size"] = plan.n;
        out.scalars["k_factor"] = plan.k;
        out.scalars["max_pct_nonconforming"] = plan.m;
        out.scalars["pa_at_aql"] = pa_at(plan.aql / 100.0);
        out.scalars["ltpd_10pct"] = ltpd;
        out.alert_status = "ok";
        out.analysis_summary = "MIL-STD-414 plan, code " + plan.letter + " (variability " + (known ? "known" : "unknown") + ", " +
                               inspection_name + "): n=" + std::to_string(plan.n) + ", maximum allowable percent nonconforming M=" +
                               fmt_num(plan.m) + "%.";
        if (derived) {
            const std::string note = "Derived plan, not the published ANSI/ASQC Z1.9 table: code letter and sample size follow the revised "
                                     "scheme; k and M come from the MIL-STD-414 (1957) plan with the same sample size and AQL. The published "
                                     "M may differ in the last digits. Check it before a contractual decision.";
            out.warnings.push_back(note);
            out.analysis_summary += " " + note;
        }
        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Variability", std::string(known ? "Known" : "Unknown")},
            {"Code Letters", std::string(derived ? "Revised (k and M derived, not tabled)" : revised ? "Revised" : "Original (1957)")},
            {"Lot Size (N)", static_cast<int64_t>(lot)},
            {"Inspection Level", level},
            {"AQL (%)", aql},
            {"AQL of the Plan (%)", plan.aql},
            {"Type of Inspection", inspection_name},
            {revised ? "Code Letter" : "Code Letter (Table A-2)", plan.letter_table},
            {"Code Letter of the Plan Used", plan.letter},
            {"Sample Size (n)", static_cast<int64_t>(plan.n)},
            {"Maximum Allowable % Nonconforming (M)", plan.m},
            {revised && !derived ? "Acceptability Constant (k, derived from M)" : "Acceptability Constant (k)", plan.k},
            {"Pa at AQL", out.scalars["pa_at_aql"]},
            {"% Nonconforming at Pa = 0.10", 100.0 * ltpd}
        };

        TableOutput res;
        if (sample->given) {
            res.key = "sample";
            res.title = "Sample Results";
            res.headers = {"Item", "Value", "Quality Index", "Est. Lot % Nonconforming"};
            res.rows.push_back({std::string("Sample mean"), sample->mean, std::monostate{}, std::monostate{}});
            res.rows.push_back({std::string(known ? "Known std. deviation" : "Sample std. deviation"), sample->sigma, std::monostate{}, std::monostate{}});
            double total = 0.0;
            const auto side = [&](const char* name, const std::optional<double>& limit, double sign) {
                if (!limit) return;
                const double q = sign * (*limit - sample->mean) / sample->sigma;
                const double p = percent_beyond(q, plan.n, known);
                total += p;
                res.rows.push_back({std::string(name), *limit, q, p});
            };
            side("LSL", sample->lsl, -1.0);
            side("USL", sample->usl, 1.0);
            const bool accepted = total <= plan.m;
            res.rows.push_back({std::string("Total"), std::monostate{}, std::monostate{}, total});
            res.footnotes.push_back("The estimated lot percent nonconforming, " + fmt_num(total) + "%, is " +
                                    (accepted ? "not larger" : "larger") + " than " + fmt_num(plan.m) + "%: the lot is " +
                                    (accepted ? "accepted." : "rejected."));
            out.scalars["est_pct_nonconforming"] = total;
            out.scalars["accepted"] = accepted ? 1.0 : 0.0;
            out.alert_status = accepted ? "ok" : "alert";
            out.analysis_summary += " Estimated " + fmt_num(total) + "% nonconforming: lot " + (accepted ? "accepted." : "rejected.");
        }
        out.tables.push_back(make_kv_table("summary", "Variables Sampling Plan", kv, out.analysis_summary));
        if (sample->given) out.tables.push_back(std::move(res));
        out.plots.push_back(make_oc_plot("MIL-STD-414 OC Curve (one specification limit)", "Percent Nonconforming", xs, pas, plan.aql, 100.0 * ltpd));
        return out;
    }

private:
    // Minimum variance unbiased estimate of the percent beyond a limit at quality index q.
    static double percent_beyond(double q, int n, bool sigma_known) {
        const double dn = n;
        if (sigma_known) return 100.0 * st::math::normal_sf(q * std::sqrt(dn / (dn - 1.0)));
        const double x = 0.5 - 0.5 * q * std::sqrt(dn) / (dn - 1.0);
        return 100.0 * st::math::beta_cdf(std::clamp(x, 0.0, 1.0), 0.5 * dn - 1.0, 0.5 * dn - 1.0);
    }
};

const std::vector<std::string>& roman_levels() {
    static const std::vector<std::string> names = {"I", "II", "III", "IV", "V", "VI", "VII"};
    return names;
}

// =============================================================================
// 3. MILSTD1916_ATTR — MIL-STD-1916 Attributes Sampling (accept on zero)
// =============================================================================
class MilStd1916AttrProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MILSTD1916_ATTR", "MIL-STD-1916 (Attributes)",
            "SPC/Acceptance Sampling/MIL-STD-1916 (Attributes)", "SPC",
            "MIL-STD-1916 accept-on-zero attributes plan and continuous sampling plan, with OC curve.",
            "MIL-STD-1916 (Acceptance Sampling for Attributes).md",
            {"spc", "sampling", "mil-std-1916", "zero-defect", "c=0"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"LotSize", "Lot Size (N)", OptionKind::Int, 1000, 2.0, 1e9, true, {}, "Lot size."},
            {"VL", "Verification Level (1..7)", OptionKind::Int, 4, 1.0, 7.0, true, {}, "MIL-STD-1916 Verification Level I..VII."},
            inspection_option(),
            {"TargetClearance", "Target Clearance Number", OptionKind::Int, nullptr, 1.0, 1e6, true, {},
             "Optional: a smaller clearance number for the continuous sampling plan. The sampling fraction it needs is calculated "
             "by Appendix 30.5 of the standard."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "MIL-STD-1916 Plan", OutputKind::Table, true, {}},
                {"continuous", "Continuous Sampling Plan", OutputKind::Table, true, {}},
                {"alternative", "Alternative Continuous Sampling Plan", OutputKind::Table, true, {}},
                {"oc_plot", "OC Curve (c=0)", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook&, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const double lot = opt.integer("LotSize", 1000, 2, 1000000000);
        const int vl = opt.integer("VL", 4, 1, 7);
        std::string inspection_name;
        const auto inspection = read_inspection(opt, inspection_name);
        std::optional<int> target;
        if (opt.optional("TargetClearance")) target = opt.integer("TargetClearance", 1, 1, 1000000);
        if (opt.failed()) return opt.error();
        const auto plan = milstd::plan_1916(lot, vl, inspection);
        const std::string letter(1, plan.letter);
        const int n = plan.n_attributes;
        if (n >= lot) return inspect_all(letter, n, lot);
        std::optional<AlternativeFraction> alternative;
        if (target) {
            if (inspection == milstd::Inspection::Reduced) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "MIL-STD-1916 has no reduced plan for the screening phase, so an alternative clearance number needs normal or "
                    "tightened inspection.");
            }
            if (*target >= plan.clearance) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "The target clearance number must be less than the " + std::to_string(plan.clearance) + " of the standard plan.");
            }
            alternative = alternative_fraction(n, *target);
            if (!alternative) {
                return st::core::make_error(ErrorCode::InvalidArgument,
                    "A clearance number of " + std::to_string(*target) + " is too small for this plan: no sampling fraction below 1 "
                    "gives the protection that MIL-STD-1916 requires.");
            }
        }

        const double dn = n;
        const auto quality_at = [&](double pa) { return -std::expm1(std::log(pa) / dn); };  // (1 - p)^n = pa
        const double p10 = quality_at(0.10);
        std::vector<double> xs, pas;
        const double p_max = quality_at(0.005);
        for (int i = 0; i <= 100; ++i) {
            xs.push_back(p_max * i);
            pas.push_back(std::exp(dn * std::log1p(-p_max * i / 100.0)));
        }

        ProcedureOutput out;
        out.procedure_id = "MILSTD1916_ATTR";
        out.title = "MIL-STD-1916 (Attributes)";
        out.scalars["sample_size"] = dn;
        out.scalars["accept_number"] = 0.0;
        out.scalars["p_at_pa10"] = p10;
        out.alert_status = "ok";
        const std::string& level = roman_levels()[static_cast<size_t>(vl - 1)];
        out.analysis_summary = "MIL-STD-1916 attributes plan (VL " + level + ", code " + letter + ", " + inspection_name + "): n=" +
                               std::to_string(n) + ", Ac=0, Re=1.";
        out.tables.push_back(make_kv_table("summary", "MIL-STD-1916 Attribute Plan", {
            {"Lot Size (N)", static_cast<int64_t>(lot)},
            {"Verification Level", level},
            {"Type of Inspection", inspection_name},
            {"Code Letter (Table I)", letter},
            {"Sample Size (n)", static_cast<int64_t>(n)},
            {"Accept Number (Ac)", static_cast<int64_t>(0)},
            {"Reject Number (Re)", static_cast<int64_t>(1)},
            {"Lot % Nonconforming at Pa = 0.10", p10 * 100.0},
            {"Lot % Nonconforming at Pa = 0.05", quality_at(0.05) * 100.0}
        }, out.analysis_summary));
        out.scalars["clearance_number"] = plan.clearance;
        TableOutput c = make_kv_table("continuous", "Continuous Sampling Plan", {
            {"Screening Phase Clearance Number", static_cast<int64_t>(plan.clearance)},
            {"Sampling Phase Sampling Fraction", plan.sampling_fraction}
        });
        c.footnotes = {"Inspect every unit until the clearance number of consecutive units is acceptable, then inspect the "
                       "stated fraction; return to screening when a unit is found unacceptable."};
        if (inspection == milstd::Inspection::Reduced) {
            c.footnotes.push_back("Reduced inspection applies to the sampling phase only; the clearance number is that of normal inspection.");
        }
        out.tables.push_back(std::move(c));
        if (target) {
            out.scalars["alt_clearance_number"] = *target;
            out.scalars["alt_min_sampling_fraction"] = alternative->minimum;
            out.scalars["alt_sampling_fraction"] = alternative->value;
            TableOutput a = make_kv_table("alternative", "Alternative Continuous Sampling Plan", {
                {"Screening Phase Clearance Number", static_cast<int64_t>(*target)},
                {"Sampling Phase Sampling Fraction", alternative->text},
                {"Minimum Sampling Fraction (f0)", alternative->minimum},
                {"1/f0", 1.0 / alternative->minimum}
            });
            a.footnotes = {"Calculated by MIL-STD-1916, Appendix 30.5. Any sampling fraction greater than f0 is valid; the change of plan "
                           "is not allowed during a screening sequence."};
            out.tables.push_back(std::move(a));
        }
        out.plots.push_back(make_oc_plot("MIL-STD-1916 Attribute OC Curve (c=0)", "Percent Nonconforming", xs, pas, 0.0, 100.0 * p10));
        return out;
    }

private:
    struct AlternativeFraction {
        double minimum{0.0};
        double value{0.0};
        std::string text;
    };

    // Smallest fraction 1/d or 2/d above the minimum f0, or (d-1)/d where f0 is 2/3 or more.
    static std::optional<AlternativeFraction> alternative_fraction(int n, int clearance) {
        AlternativeFraction a;
        a.minimum = milstd::min_sampling_fraction_1916(n, clearance);
        if (!(a.minimum < 1.0)) return std::nullopt;
        double top = 2.0;
        double bottom = std::ceil(2.0 / a.minimum) - 1.0;
        if (bottom < 3.0) {
            top = std::floor(a.minimum / (1.0 - a.minimum)) + 1.0;
            bottom = top + 1.0;
        } else if (std::fmod(bottom, 2.0) == 0.0) {
            top = 1.0;
            bottom /= 2.0;
        }
        a.value = top / bottom;
        a.text = std::to_string(static_cast<int64_t>(top)) + "/" + std::to_string(static_cast<int64_t>(bottom));
        return a;
    }
};

// =============================================================================
// 4. MILSTD1916_VAR — MIL-STD-1916 Variables Sampling Plan
// =============================================================================
class MilStd1916VarProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MILSTD1916_VAR", "MIL-STD-1916 (Variables)",
            "SPC/Acceptance Sampling/MIL-STD-1916 (Variables)", "SPC",
            "MIL-STD-1916 variables plan (n, k, F) by lot size and verification level, and the decision for a sample.",
            "MIL-STD-1916 (Acceptance Sampling for Variables).md",
            {"spc", "sampling", "mil-std-1916", "variables"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {{"Data", "Sample Measurements", InputKind::NumericColumn, false, "Optional: measurements to judge the lot by.", ""}};
    }

    std::vector<OptionSpec> options() const override {
        std::vector<OptionSpec> o = {
            {"LotSize", "Lot Size (N)", OptionKind::Int, 1000, 2.0, 1e9, true, {}, "Lot size."},
            {"VL", "Verification Level (1..7)", OptionKind::Int, 4, 1.0, 7.0, true, {}, "Verification Level I..VII."},
            inspection_option()
        };
        for (auto& s : sample_options()) o.push_back(std::move(s));
        return o;
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "MIL-STD-1916 Variables Plan", OutputKind::Table, true, {}},
                {"sample", "Sample Results", OutputKind::Table, true, {}},
                {"oc_plot", "OC Curve", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const double lot = opt.integer("LotSize", 1000, 2, 1000000000);
        const int vl = opt.integer("VL", 4, 1, 7);
        std::string inspection_name;
        const auto inspection = read_inspection(opt, inspection_name);
        if (opt.failed()) return opt.error();
        const auto plan = milstd::plan_1916(lot, vl, inspection);
        const std::string letter(1, plan.letter);
        const int n = plan.n_variables;
        if (n >= lot) return inspect_all(letter, n, lot);
        auto sample = read_sample(db, req, opt, false, n);
        if (!sample) return sample.error();

        // A lot passes an upper limit U when U is at least xbar + k s and at least the largest
        // unit of the sample. Simulating the larger of the two for a standard normal process
        // gives the whole OC curve (standard error below 0.002).
        constexpr size_t kReps = 100000;
        std::mt19937_64 rng(20240601);
        std::normal_distribution<double> normal;
        std::vector<double> needed(kReps);
        for (size_t r = 0; r < kReps; ++r) {
            if (r % 1000 == 0) job.throw_if_cancelled();
            double mean = 0.0, ss = 0.0, largest = -std::numeric_limits<double>::infinity();
            for (int i = 1; i <= n; ++i) {
                const double z = normal(rng);
                const double d = z - mean;
                mean += d / i;
                ss += d * (z - mean);
                largest = std::max(largest, z);
            }
            needed[r] = std::max(largest, mean + plan.k * std::sqrt(ss / (n - 1)));
        }
        std::sort(needed.begin(), needed.end());
        const auto pa_at = [&](double p) {
            const double u = -st::math::normal_quantile(p);
            return static_cast<double>(std::upper_bound(needed.begin(), needed.end(), u) - needed.begin()) / static_cast<double>(kReps);
        };
        const double p10 = st::math::normal_sf(needed[kReps / 10]);
        const double p_max = st::math::normal_sf(needed[kReps / 100]);
        std::vector<double> xs = {0.0}, pas = {1.0};
        for (int i = 1; i <= 100; ++i) {
            xs.push_back(p_max * i);
            pas.push_back(pa_at(p_max * i / 100.0));
        }

        ProcedureOutput out;
        out.procedure_id = "MILSTD1916_VAR";
        out.title = "MIL-STD-1916 (Variables)";
        out.scalars["sample_size"] = n;
        out.scalars["k_factor"] = plan.k;
        out.scalars["f_factor"] = plan.f;
        out.scalars["p_at_pa10"] = p10;
        out.scalars["pa_at_5pct"] = pa_at(0.05);
        out.alert_status = "ok";
        const std::string& level = roman_levels()[static_cast<size_t>(vl - 1)];
        out.analysis_summary = "MIL-STD-1916 variables plan (VL " + level + ", code " + letter + ", " + inspection_name + "): n=" +
                               std::to_string(n) + ", k=" + fmt_num(plan.k) + ", F=" + fmt_num(plan.f) + ".";
        const std::vector<std::pair<std::string, CellValue>> kv = {
            {"Lot Size (N)", static_cast<int64_t>(lot)},
            {"Verification Level", level},
            {"Type of Inspection", inspection_name},
            {"Code Letter (Table I)", letter},
            {"Sample Size (n)", static_cast<int64_t>(n)},
            {"Minimum Allowable k", plan.k},
            {"Maximum Allowable F (two limits)", plan.f},
            {"Lot % Nonconforming at Pa = 0.10", 100.0 * p10}
        };

        TableOutput res;
        if (sample->given) {
            const auto& s = *sample;
            res.key = "sample";
            res.title = "Sample Results";
            res.headers = {"Criterion", "Value", "Allowable", "Met"};
            res.rows.push_back({std::string("Sample mean"), s.mean, std::monostate{}, std::monostate{}});
            res.rows.push_back({std::string("Sample std. deviation"), s.sigma, std::monostate{}, std::monostate{}});
            bool accepted = true;
            const auto judge = [&](const std::string& name, double value, const std::string& allowable, bool met) {
                res.rows.push_back({name, value, allowable, std::string(met ? "yes" : "no")});
                accepted = accepted && met;
            };
            if (s.data.empty()) {
                out.warnings.push_back("The individual measurements were not given. The lot is acceptable only if all of them are "
                                       "within the specification limits.");
            } else {
                const auto beyond = std::count_if(s.data.begin(), s.data.end(), [&](double v) {
                    return (s.lsl && v < *s.lsl) || (s.usl && v > *s.usl);
                });
                judge("Units outside the limits", static_cast<double>(beyond), "0", beyond == 0);
            }
            const std::string k_text = ">= " + fmt_num(plan.k);
            if (s.lsl) judge("k (lower limit)", (s.mean - *s.lsl) / s.sigma, k_text, (s.mean - *s.lsl) / s.sigma >= plan.k);
            if (s.usl) judge("k (upper limit)", (*s.usl - s.mean) / s.sigma, k_text, (*s.usl - s.mean) / s.sigma >= plan.k);
            if (s.lsl && s.usl) {
                const double f = s.sigma / (*s.usl - *s.lsl);
                judge("F", f, "<= " + fmt_num(plan.f), f <= plan.f);
            }
            res.footnotes.push_back(std::string("The lot is ") + (accepted ? "accepted." : "rejected."));
            out.scalars["accepted"] = accepted ? 1.0 : 0.0;
            out.alert_status = accepted ? "ok" : "alert";
            out.analysis_summary += std::string(" Lot ") + (accepted ? "accepted." : "rejected.");
        }
        out.tables.push_back(make_kv_table("summary", "MIL-STD-1916 Variables Plan", kv, out.analysis_summary));
        if (sample->given) out.tables.push_back(std::move(res));
        out.plots.push_back(make_oc_plot("MIL-STD-1916 Variables OC Curve (one specification limit)", "Percent Nonconforming", xs, pas, 0.0, 100.0 * p10));
        return out;
    }
};

// =============================================================================
// 5. SEQSAMPLING — Wald SPRT Sequential Acceptance Sampling Plan
// =============================================================================
class SeqSamplingProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "SEQSAMPLING", "Sequential Sampling (SPRT)",
            "SPC/Acceptance Sampling/Sequential Sampling", "SPC",
            "Wald Sequential Probability Ratio Test (SPRT) acceptance/rejection lines and Average Sample Number (ASN).",
            "Sequential Sampling.md",
            {"spc", "sampling", "sequential", "sprt", "wald", "asn"},
            {"SPRT"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"AQL", "AQL (p1)", OptionKind::Double, 0.01, 1e-4, 0.4, true, {}, "Good quality fraction defective."},
            {"LTPD", "LTPD (p2)", OptionKind::Double, 0.05, 1e-3, 0.6, true, {}, "Bad quality fraction defective."},
            {"Alpha", "Producer Risk (alpha)", OptionKind::Double, 0.05, 0.001, 0.4, true, {}, "Type I error."},
            {"Beta", "Consumer Risk (beta)", OptionKind::Double, 0.10, 0.001, 0.4, true, {}, "Type II error."},
            {"MaxSamples", "Max n for Chart", OptionKind::Int, 150, 20.0, 1000.0, true, {}, "Horizontal span of decision lines."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "SPRT Parameters & ASN", OutputKind::Table, true, {}},
            {"plot", "Sequential Decision Boundaries", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook&, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        OptionReader opt(req);
        const double p1 = opt.number("AQL", 0.01, 1e-4, 0.4);
        const double p2 = opt.number("LTPD", 0.05, 1e-3, 0.6);
        const double alpha = opt.number("Alpha", 0.05, 0.001, 0.4);
        const double beta = opt.number("Beta", 0.10, 0.001, 0.4);
        const int max_n = opt.integer("MaxSamples", 150, 20, 1000);
        if (p2 <= p1) opt.fail("LTPD must be greater than AQL.");
        if (opt.failed()) return opt.error();

        const double k_val = std::log((p2 * (1.0 - p1)) / (p1 * (1.0 - p2)));
        const double denom = std::log((1.0 - p1) / (1.0 - p2));
        const double s = denom / (k_val);  // slope
        const double h1 = std::log((1.0 - alpha) / beta) / k_val;  // accept intercept: d <= s*n - h1
        const double h2 = std::log((1.0 - beta) / alpha) / k_val;  // reject intercept: d >= s*n + h2

        // Wald's approximations to the average sample number. The test ends near the acceptance
        // boundary ln(beta/(1-alpha)) or the rejection boundary ln((1-beta)/alpha).
        const double to_accept = std::log(beta / (1.0 - alpha));
        const double to_reject = std::log((1.0 - beta) / alpha);
        const auto drift = [&](double p) {
            return p * std::log(p2 / p1) + (1.0 - p) * std::log((1.0 - p2) / (1.0 - p1));
        };
        const double asn_p1 = ((1.0 - alpha) * to_accept + alpha * to_reject) / drift(p1);
        const double asn_p2 = (beta * to_accept + (1.0 - beta) * to_reject) / drift(p2);
        const double asn_s = (h1 * h2) / (s * (1.0 - s));

        std::vector<double> ns, rej_line, acc_n, acc_line;
        // Acceptance is impossible before the line reaches zero defectives.
        const double first_accept = h1 / s;
        if (first_accept < max_n) {
            acc_n = {first_accept};
            acc_line = {0.0};
        }
        for (int i = 0; i <= max_n; ++i) {
            const double dn = static_cast<double>(i);
            ns.push_back(dn);
            rej_line.push_back(s * dn + h2);
            if (dn > first_accept) {
                acc_n.push_back(dn);
                acc_line.push_back(s * dn - h1);
            }
        }

        // Equivalent single-sampling plan for comparison.
        const auto single = solve_attr_sampling_plan(p1, p2, alpha, beta);

        ProcedureOutput out;
        out.procedure_id = "SEQSAMPLING";
        out.title = "Sequential Sampling (SPRT)";
        out.scalars["slope_s"] = s;
        out.scalars["h1_accept"] = h1;
        out.scalars["h2_reject"] = h2;
        out.scalars["asn_p1"] = asn_p1;
        out.scalars["asn_p2"] = asn_p2;
        out.scalars["asn_peak"] = asn_s;
        if (single) {
            out.scalars["equiv_single_n"] = single->first;
            out.scalars["equiv_single_c"] = single->second;
        } else {
            out.warnings.push_back("No single-sampling plan with these risks was found with up to 1000000 units and 2000 defectives.");
        }
        out.alert_status = "ok";
        out.analysis_summary = "Wald SPRT: Accept if d <= " + fmt_num(s) + "*n - " + fmt_num(h1) +
                               ", Reject if d >= " + fmt_num(s) + "*n + " + fmt_num(h2) +
                               ". ASN(AQL)=" + fmt_num(asn_p1, 4) +
                               ", ASN(LTPD)=" + fmt_num(asn_p2, 4) + ".";

        out.tables.push_back(make_kv_table("summary", "SPRT Plan Parameters", {
            {"AQL (p1)", p1}, {"LTPD (p2)", p2},
            {"Producer Risk (alpha)", alpha}, {"Consumer Risk (beta)", beta},
            {"Line Slope (s)", s},
            {"Accept Intercept (h1)", h1},
            {"Reject Intercept (h2)", h2},
            {"ASN at p1 (AQL)", asn_p1},
            {"ASN at p2 (LTPD)", asn_p2},
            {"ASN Peak (at p=s)", asn_s},
            {"Equivalent Single Plan n", single ? CellValue{static_cast<int64_t>(single->first)} : CellValue{std::string("none found")}},
            {"Equivalent Single Plan Ac", single ? CellValue{static_cast<int64_t>(single->second)} : CellValue{std::string("none found")}}
        }, out.analysis_summary));

        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Sequential Sampling Decision Lines";
        plot.kind = PlotKind::Line;
        plot.x_label = "Cumulative Sample Size (n)";
        plot.y_label = "Cumulative Defectives (d)";
        plot.series.push_back({"Reject Line (d >= s*n + h2)", PlotKind::Line, ns, rej_line, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "solid", 2.0, 0.0, false, true});
        plot.series.push_back({"Accept Line (d <= s*n - h1)", PlotKind::Line, acc_n, acc_line, {}, {}, {}, {}, {}, {}, {}, "#16A34A", "solid", 2.0, 0.0, false, true});
        out.plots.push_back(std::move(plot));
        return out;
    }
};

// =============================================================================
// 6. COQ — Cost-of-Quality Trend Analysis
// =============================================================================
class CoqProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "COQ", "Cost-of-Quality Trend Analysis",
            "SPC/Quality Management/Cost of Quality (COQ)", "SPC",
            "Tracks Prevention, Appraisal, Internal Failure, and External Failure costs, % of total, and Cost of Poor Quality (COPQ).",
            "Cost-of-Quality Trend Analysis.md",
            {"spc", "coq", "copq", "cost of quality"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Prevention", "Prevention Cost", InputKind::NumericColumn, true, "Prevention cost per period.", ""},
            {"Appraisal", "Appraisal Cost", InputKind::NumericColumn, true, "Appraisal cost per period.", ""},
            {"InternalFailure", "Internal Failure Cost", InputKind::NumericColumn, true, "Scrap/rework cost per period.", ""},
            {"ExternalFailure", "External Failure Cost", InputKind::NumericColumn, true, "Warranty/returns cost per period.", ""},
            {"Revenue", "Sales/Revenue Base (optional)", InputKind::NumericColumn, false, "Optional denominator for % of revenue.", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "COQ Totals", OutputKind::Table, true, {}},
            {"periods", "Period Breakdown", OutputKind::Table, true, {}},
            {"plot", "COQ Trend Chart", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto pr_c = require_column(db, req, "Prevention");
        auto ap_c = require_column(db, req, "Appraisal");
        auto in_c = require_column(db, req, "InternalFailure");
        auto ex_c = require_column(db, req, "ExternalFailure");
        if (!pr_c) return pr_c.error();
        if (!ap_c) return ap_c.error();
        if (!in_c) return in_c.error();
        if (!ex_c) return ex_c.error();
        auto rev_res = optional_column(db, req, "Revenue");
        if (!rev_res) return rev_res.error();
        const auto* rev_c = *rev_res;

        const size_t nrows = std::min({(*pr_c)->size(), (*ap_c)->size(), (*in_c)->size(), (*ex_c)->size()});
        std::vector<double> idx, tot_v, copq_v, prev_v, app_v;
        double sum_p = 0, sum_a = 0, sum_i = 0, sum_e = 0, sum_rev = 0, coq_with_rev = 0;

        TableOutput tbl;
        tbl.key = "periods";
        tbl.title = "Cost-of-Quality Period Breakdown";
        tbl.headers = {"Period", "Prevention", "Appraisal", "InternalFail", "ExternalFail", "COPQ", "TotalCOQ", "COPQ%"};

        for (size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double pv = (*pr_c)->as_double(r);
            const double av = (*ap_c)->as_double(r);
            const double iv = (*in_c)->as_double(r);
            const double ev = (*ex_c)->as_double(r);
            if (!st::core::is_finite_data(pv) || !st::core::is_finite_data(av) ||
                !st::core::is_finite_data(iv) || !st::core::is_finite_data(ev)) continue;
            const double copq = iv + ev;
            const double total = pv + av + copq;
            const double pct_copq = (total > 0.0) ? 100.0 * copq / total : 0.0;
            sum_p += pv; sum_a += av; sum_i += iv; sum_e += ev;
            if (rev_c && r < rev_c->size() && st::core::is_finite_data(rev_c->as_double(r))) {
                sum_rev += rev_c->as_double(r);
                coq_with_rev += total;  // the ratio uses only periods with known revenue
            }
            idx.push_back(static_cast<double>(idx.size() + 1));
            prev_v.push_back(pv); app_v.push_back(av); copq_v.push_back(copq); tot_v.push_back(total);
            tbl.rows.push_back({static_cast<int64_t>(idx.size()), pv, av, iv, ev, copq, total, pct_copq});
        }
        if (idx.empty()) return st::core::make_error(ErrorCode::InsufficientData, "No valid COQ periods.");

        const double total_coq = sum_p + sum_a + sum_i + sum_e;
        const double total_copq = sum_i + sum_e;
        std::vector<std::pair<std::string, CellValue>> kv = {
            {"Periods", static_cast<int64_t>(idx.size())},
            {"Prevention Total", sum_p},
            {"Appraisal Total", sum_a},
            {"Internal Failure Total", sum_i},
            {"External Failure Total", sum_e},
            {"Total COPQ (Failure Costs)", total_copq},
            {"Total COQ", total_coq},
            {"% Prevention", total_coq > 0 ? 100.0 * sum_p / total_coq : 0.0},
            {"% Appraisal", total_coq > 0 ? 100.0 * sum_a / total_coq : 0.0},
            {"% COPQ (Failure)", total_coq > 0 ? 100.0 * total_copq / total_coq : 0.0}
        };
        if (sum_rev > 0.0) kv.push_back({"Total COQ % of Revenue", 100.0 * coq_with_rev / sum_rev});

        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Cost-of-Quality Trend";
        plot.kind = PlotKind::Line;
        plot.x_label = "Period";
        plot.y_label = "Cost";
        plot.series.push_back({"Total COQ", PlotKind::Line, idx, tot_v, {}, {}, {}, {}, {}, {}, {}, "#1D4ED8", "solid", 2.0, 4.0, true, true});
        plot.series.push_back({"COPQ (Failures)", PlotKind::Line, idx, copq_v, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "solid", 2.0, 4.0, true, true});
        plot.series.push_back({"Prevention", PlotKind::Line, idx, prev_v, {}, {}, {}, {}, {}, {}, {}, "#16A34A", "dash", 1.5, 3.0, true, true});
        plot.series.push_back({"Appraisal", PlotKind::Line, idx, app_v, {}, {}, {}, {}, {}, {}, {}, "#F59E0B", "dash", 1.5, 3.0, true, true});

        ProcedureOutput out;
        out.procedure_id = "COQ";
        out.title = "Cost-of-Quality Trend Analysis";
        out.scalars["total_coq"] = total_coq;
        out.scalars["total_copq"] = total_copq;
        out.scalars["pct_copq"] = total_coq > 0 ? 100.0 * total_copq / total_coq : 0.0;
        out.alert_status = (out.scalars["pct_copq"] > 60.0) ? "warning" : "ok";
        out.analysis_summary = "Total COQ = " + fmt_num(total_coq, 6) + ", COPQ = " + fmt_num(total_copq, 6) +
                               " (" + fmt_num(out.scalars["pct_copq"]) + "% of COQ).";
        out.tables.push_back(make_kv_table("summary", "COQ Summary", kv, out.analysis_summary));
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(plot));
        return out;
    }
};

// =============================================================================
// 7. QFD — Quality Function Deployment (House of Quality Weighted Matrix)
// =============================================================================
class QfdProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "QFD", "QFD Matrix (House of Quality)",
            "SPC/Quality Management/QFD Matrix", "SPC",
            "Computes weighted importance scores and relative priorities for engineering HOWs from customer WHATs.",
            "QFD Matrix.md",
            {"spc", "qfd", "house of quality", "matrix"},
            {"HOQ"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Importance", "Customer Importance Weights", InputKind::NumericColumn, true, "Importance ratings for each customer need (WHAT).", ""},
            {"Requirements", "Engineering Requirement Columns (HOWs)", InputKind::NumericColumnList, true, "Relationship scores (typically 0/1/3/9).", ""},
            {"Labels", "Customer Need Labels (optional)", InputKind::AnyColumn, false, "Optional names for WHATs.", ""}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"priorities", "Engineering Priority Ranking", OutputKind::Table, true, {}},
            {"matrix", "Relationship Matrix", OutputKind::Table, true, {}},
            {"plot", "Relative Priority Chart", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto w_res = require_column(db, req, "Importance");
        if (!w_res) return w_res.error();
        const auto how_names = request_list_fallback(req, "Requirements");
        if (how_names.empty()) return st::core::make_error(ErrorCode::InvalidArgument, "Specify at least one engineering requirement column.");

        std::vector<const st::model::Column*> how_cols;
        size_t nrows = (*w_res)->size();
        for (const auto& name : how_names) {
            const auto* c = db.resolve_column(name);
            if (!c) return st::core::make_error(ErrorCode::InvalidArgument, "Column not found: " + name);
            how_cols.push_back(c);
            nrows = std::min(nrows, c->size());
        }

        auto label_res = optional_column(db, req, "Labels");
        if (!label_res) return label_res.error();
        const auto* labels = *label_res;

        const size_t nhow = how_cols.size();
        TableOutput matrix;
        matrix.key = "matrix";
        matrix.title = "Relationship Matrix";
        matrix.headers = {"Customer Need (WHAT)", "Importance"};
        for (const auto& name : how_names) matrix.headers.push_back(name);
        std::vector<double> scores(nhow, 0.0);
        for (size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double w = (*w_res)->as_double(r);
            if (!st::core::is_finite_data(w)) continue;
            const bool named = labels && r < labels->size() && !labels->is_missing(r);
            std::vector<CellValue> row = {named ? labels->as_string(r) : "Row " + std::to_string(r + 1), w};
            for (size_t j = 0; j < nhow; ++j) {
                const double rel = how_cols[j]->as_double(r);
                const bool given = st::core::is_finite_data(rel);
                if (given) scores[j] += w * rel;
                row.push_back(given ? CellValue{rel} : CellValue{std::monostate{}});
            }
            matrix.rows.push_back(std::move(row));
        }
        if (matrix.rows.empty()) return st::core::make_error(ErrorCode::InsufficientData, "No customer need has an importance rating.");
        const double total_score = std::accumulate(scores.begin(), scores.end(), 0.0);
        if (!std::isfinite(total_score)) {
            return st::core::make_error(ErrorCode::InvalidArgument, "The weighted scores cannot be computed: the ratings are too large.");
        }

        TableOutput tbl;
        tbl.key = "priorities";
        tbl.title = "QFD Engineering Requirement Priorities";
        tbl.headers = {"Requirement (HOW)", "Weighted Score", "Relative %"};
        std::vector<double> xs, ys;
        std::vector<std::string> lbls;
        for (size_t j = 0; j < nhow; ++j) {
            const double pct = (total_score > 0.0) ? 100.0 * scores[j] / total_score : 0.0;
            tbl.rows.push_back({how_names[j], scores[j], pct});
            xs.push_back(static_cast<double>(j + 1));
            ys.push_back(pct);
            lbls.push_back(how_names[j]);
        }

        PlotSpec plot;
        plot.key = "plot";
        plot.title = "QFD Relative Priorities";
        plot.kind = PlotKind::Bar;
        plot.x_label = "Engineering Requirement";
        plot.y_label = "Relative Importance (%)";
        PlotSeries bs;
        bs.name = "Priority %";
        bs.kind = PlotKind::Bar;
        bs.color = "#2563EB";
        bs.x = xs;
        bs.y = ys;
        bs.labels = lbls;
        plot.series.push_back(std::move(bs));

        ProcedureOutput out;
        out.procedure_id = "QFD";
        out.title = "QFD Matrix (House of Quality)";
        out.scalars["total_score"] = total_score;
        out.scalars["num_hows"] = static_cast<double>(nhow);
        out.alert_status = "ok";
        out.analysis_summary = "QFD House of Quality computed across " + std::to_string(matrix.rows.size()) +
                               " customer needs and " + std::to_string(nhow) + " engineering requirements.";
        out.tables.push_back(std::move(tbl));
        out.tables.push_back(std::move(matrix));
        out.plots.push_back(std::move(plot));
        return out;
    }

private:
    static std::vector<std::string> request_list_fallback(const ProcedureRequest& req, const std::string& key) {
        auto v = req.input_list(key);
        if (!v.empty()) return v;
        return req.input_list("Data");
    }
};

// =============================================================================
// 8. CAUSEEFFECT — Cause-and-Effect (Ishikawa / Fishbone) Diagram
// =============================================================================
class CauseEffectProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "CAUSEEFFECT", "Cause-and-Effect (Fishbone) Diagram",
            "SPC/Quality Management/Cause-and-Effect Diagram", "SPC",
            "Structures 6M/categorical root causes into an Ishikawa fishbone diagram and summary table.",
            "Cause-and-Effect Diagram.md",
            {"spc", "ishikawa", "fishbone", "root cause"},
            {"ISHIKAWA", "FISHBONE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Category", "Category Column", InputKind::AnyColumn, true, "Major branch (e.g., Man, Machine, Method, Material).", ""},
            {"Cause", "Cause Column", InputKind::AnyColumn, true, "Specific sub-cause description.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Effect", "Problem / Effect Statement", OptionKind::String, "Quality Defect", 0.0, 0.0, false, {}, "Title displayed at fishbone head."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"table", "Cause Breakdown", OutputKind::Table, true, {}},
            {"plot", "Fishbone Diagram", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto cat_res = require_column(db, req, "Category");
        if (!cat_res) return cat_res.error();
        auto cause_res = require_column(db, req, "Cause");
        if (!cause_res) return cause_res.error();

        const std::string effect = req.option_str("Effect", "Quality Defect");
        const size_t nrows = std::min((*cat_res)->size(), (*cause_res)->size());
        std::map<std::string, std::vector<std::string>> branches;
        for (size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            if ((*cat_res)->is_missing(r) || (*cause_res)->is_missing(r)) continue;
            branches[(*cat_res)->as_string(r)].push_back((*cause_res)->as_string(r));
        }
        if (branches.empty()) return st::core::make_error(ErrorCode::InsufficientData, "No valid causes found.");

        TableOutput tbl;
        tbl.key = "table";
        tbl.title = "Cause-and-Effect Breakdown (" + effect + ")";
        tbl.headers = {"Category", "Count", "Causes"};
        int total_causes = 0;
        for (const auto& [cat, causes] : branches) {
            std::string joined;
            for (size_t i = 0; i < causes.size(); ++i) {
                if (i > 0) joined += "; ";
                joined += causes[i];
            }
            tbl.rows.push_back({cat, static_cast<int64_t>(causes.size()), joined});
            total_causes += static_cast<int>(causes.size());
        }

        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Ishikawa Diagram: " + effect;
        plot.kind = PlotKind::Diagram;
        plot.x_label = "";
        plot.y_label = "";
        plot.show_legend = false;
        // Ribs alternate above and below the spine; each cause sits beside its rib.
        constexpr double kSpacing = 3.0, kHeight = 4.0, kLean = 1.2;
        const double spine_end = 2.0 + kSpacing * static_cast<double>((branches.size() - 1) / 2) + 2.0;
        plot.series.push_back({"Spine", PlotKind::Line, {0.0, spine_end}, {0.0, 0.0}, {}, {}, {}, {}, {}, {"", effect}, {}, "#1E293B", "solid", 3.0, 0.0, false, true});
        PlotSeries cause_points;
        cause_points.name = "Causes";
        cause_points.kind = PlotKind::Scatter;
        cause_points.color = "#64748B";
        cause_points.marker_size = 4.0;
        cause_points.show_markers = true;
        size_t bidx = 0;
        for (const auto& [cat, causes] : branches) {
            const double side = (bidx % 2 == 0) ? 1.0 : -1.0;
            const double x_anchor = 2.0 + kSpacing * static_cast<double>(bidx / 2);
            plot.series.push_back({cat, PlotKind::Line, {x_anchor - kLean, x_anchor}, {side * kHeight, 0.0}, {}, {}, {}, {}, {}, {cat, ""}, {}, "#2563EB", "solid", 2.0, 5.0, true, true});
            for (size_t i = 0; i < causes.size(); ++i) {
                const double t = static_cast<double>(i + 1) / static_cast<double>(causes.size() + 1);
                cause_points.x.push_back(x_anchor - kLean * t);
                cause_points.y.push_back(side * kHeight * t);
                cause_points.labels.push_back(causes[i]);
                plot.annotations.push_back(cat + ": " + causes[i]);
            }
            ++bidx;
        }
        plot.series.push_back(std::move(cause_points));

        ProcedureOutput out;
        out.procedure_id = "CAUSEEFFECT";
        out.title = "Cause-and-Effect Diagram";
        out.scalars["categories"] = static_cast<double>(branches.size());
        out.scalars["total_causes"] = static_cast<double>(total_causes);
        out.alert_status = "ok";
        out.analysis_summary = "Fishbone diagram for '" + effect + "': " +
                               std::to_string(branches.size()) + " categories, " +
                               std::to_string(total_causes) + " causes.";
        out.tables.push_back(std::move(tbl));
        out.plots.push_back(std::move(plot));
        return out;
    }
};

// =============================================================================
// 9. PROCESSMAP — Process Mapping Summary & Cycle-Time / Rolled Yield Rollup
// =============================================================================
class ProcessMapProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "PROCESSMAP", "Process Mapping",
            "SPC/Quality Management/Process Mapping", "SPC",
            "Summarizes multi-step process flows with total cycle time and Rolled Throughput Yield (RTY).",
            "Process Mapping.md",
            {"spc", "process map", "value stream", "rty", "cycle time"},
            {"VSM"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Step", "Step Name Column", InputKind::AnyColumn, true, "Name of each process step.", ""},
            {"CycleTime", "Cycle Time Column (optional)", InputKind::NumericColumn, false, "Duration per step.", ""},
            {"Yield", "Step Yield Column (optional)", InputKind::NumericColumn, false, "First-pass yield per step.", ""}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {{"YieldScale", "Yield Scale", OptionKind::Enum, "Auto", 0.0, 0.0, false, {"Auto", "Fraction", "Percent"},
                 "Auto reads the whole column as percent when any yield exceeds 1, otherwise as fractions."}};
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Process Rollup Metrics", OutputKind::Table, true, {}},
            {"steps", "Process Step Table", OutputKind::Table, true, {}},
            {"plot", "Process Flow / Cycle Time", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook& db, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        auto s_res = require_column(db, req, "Step");
        if (!s_res) return s_res.error();
        auto ct_res = optional_column(db, req, "CycleTime");
        if (!ct_res) return ct_res.error();
        auto y_res = optional_column(db, req, "Yield");
        if (!y_res) return y_res.error();
        const auto* ct_col = *ct_res;
        const auto* y_col = *y_res;
        OptionReader opt(req);
        const std::string scale = opt.choice("YieldScale", "Auto", {"Auto", "Fraction", "Percent"});
        if (opt.failed()) return opt.error();
        const auto value_at = [&](const st::model::Column* col, size_t r) -> std::optional<double> {
            if (!col || r >= col->size() || !st::core::is_finite_data(col->as_double(r))) return std::nullopt;
            return col->as_double(r);
        };

        // One scale for the whole column.
        bool percent = scale == "Percent";
        for (size_t r = 0; scale == "Auto" && r < (*s_res)->size(); ++r) {
            if (req.is_row_excluded(r) || (*s_res)->is_missing(r)) continue;
            percent = percent || value_at(y_col, r).value_or(0.0) > 1.0;
        }

        TableOutput tbl;
        tbl.key = "steps";
        tbl.title = "Process Steps";
        tbl.headers = {"Order", "Step", "CycleTime", "Yield%", "CumulativeRTY%"};

        double total_ct = 0.0, rty = 1.0;
        size_t yields = 0, times = 0;
        std::vector<double> xs, ys;
        std::vector<std::string> lbls;
        for (size_t r = 0; r < (*s_res)->size(); ++r) {
            if (req.is_row_excluded(r) || (*s_res)->is_missing(r)) continue;
            const std::string step_name = (*s_res)->as_string(r);
            const auto ct = value_at(ct_col, r);
            auto yld = value_at(y_col, r);
            if (yld) {
                if (percent) *yld /= 100.0;
                if (*yld < 0.0 || *yld > 1.0) {
                    return st::core::make_error(ErrorCode::InvalidArgument, "Row " + std::to_string(r + 1) + ": the yield of step " +
                        step_name + " is outside " + (percent ? "0 to 100 percent." : "0 to 1."));
                }
                rty *= *yld;
                ++yields;
            }
            total_ct += ct.value_or(0.0);
            times += ct ? 1U : 0U;
            xs.push_back(static_cast<double>(xs.size() + 1));
            ys.push_back(ct.value_or(std::numeric_limits<double>::quiet_NaN()));
            lbls.push_back(step_name);
            tbl.rows.push_back({static_cast<int64_t>(xs.size()), step_name, ct ? CellValue{*ct} : CellValue{std::monostate{}},
                                yld ? CellValue{*yld * 100.0} : CellValue{std::monostate{}},
                                yields > 0 ? CellValue{rty * 100.0} : CellValue{std::monostate{}}});
        }
        if (xs.empty()) return st::core::make_error(ErrorCode::InsufficientData, "No valid process steps.");

        ProcedureOutput out;
        out.procedure_id = "PROCESSMAP";
        out.title = "Process Mapping";
        out.scalars["steps"] = static_cast<double>(xs.size());
        std::vector<std::pair<std::string, CellValue>> kv = {{"Number of Steps", static_cast<int64_t>(xs.size())}};
        out.alert_status = "ok";
        out.analysis_summary = "Process map (" + std::to_string(xs.size()) + " steps)";
        if (times > 0) {
            out.scalars["total_cycle_time"] = total_ct;
            kv.push_back({"Total Cycle Time", total_ct});
            out.analysis_summary += ": total cycle time=" + fmt_num(total_ct);
        }
        if (yields > 0) {
            out.scalars["rty_pct"] = rty * 100.0;
            if (rty < 0.80) out.alert_status = "warning";
            kv.push_back({"Rolled Throughput Yield (%)", rty * 100.0});
            out.analysis_summary += (times > 0 ? ", rolled throughput yield=" : ": rolled throughput yield=") + fmt_num(rty * 100.0) + "%";
        }
        out.analysis_summary += ".";
        const auto note_missing = [&](const st::model::Column* col, size_t found, const std::string& what) {
            if (col && found < xs.size()) {
                out.warnings.push_back(std::to_string(xs.size() - found) + " step(s) have no " + what + " and are left out of its total.");
            }
        };
        note_missing(ct_col, times, "cycle time");
        note_missing(y_col, yields, "yield");

        out.tables.push_back(make_kv_table("summary", "Process Rollup Summary", kv, out.analysis_summary));
        out.tables.push_back(std::move(tbl));

        if (times > 0) {
            PlotSpec plot;
            plot.key = "plot";
            plot.title = "Process Step Cycle Times";
            plot.kind = PlotKind::Bar;
            plot.x_label = "Process Step";
            plot.y_label = "Cycle Time";
            PlotSeries bs;
            bs.name = "Cycle Time";
            bs.kind = PlotKind::Bar;
            bs.color = "#2563EB";
            bs.x = xs;
            bs.y = ys;
            bs.labels = lbls;
            plot.series.push_back(std::move(bs));
            out.plots.push_back(std::move(plot));
        }
        return out;
    }
};

}  // namespace

void register_sampling_qm_procs(ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<MilStd105EProc>());
    registry.register_procedure(std::make_shared<MilStd414Proc>());
    registry.register_procedure(std::make_shared<MilStd1916AttrProc>());
    registry.register_procedure(std::make_shared<MilStd1916VarProc>());
    registry.register_procedure(std::make_shared<SeqSamplingProc>());
    registry.register_procedure(std::make_shared<CoqProc>());
    registry.register_procedure(std::make_shared<QfdProc>());
    registry.register_procedure(std::make_shared<CauseEffectProc>());
    registry.register_procedure(std::make_shared<ProcessMapProc>());
}

}  // namespace st::proc::spc
