#include "spc_common.hpp"

#include <cmath>
#include <numeric>

namespace st::proc::spc {

namespace {

using namespace st::engine;
using st::core::ErrorCode;
using st::core::JobContext;
using st::core::Result;
using st::model::DataBook;

PlotSpec make_oc_plot(const std::string& key, const std::string& title,
                      const std::vector<double>& p_vals, const std::vector<double>& pa_vals,
                      double aql, double ltpd) {
    PlotSpec plot;
    plot.key = key;
    plot.title = title;
    plot.kind = PlotKind::Line;
    plot.x_label = "Lot Fraction Defective (p)";
    plot.y_label = "Probability of Acceptance Pa(p)";
    plot.series.push_back({"OC Curve", PlotKind::Line, p_vals, pa_vals, {}, {}, {}, {}, {}, {}, {}, "#2563EB", "solid", 2.0, 3.0, false, true});
    if (aql > 0.0) plot.ref_lines.push_back({false, aql, "AQL = " + fmt_num(aql), "#16A34A", "dash"});
    if (ltpd > 0.0) plot.ref_lines.push_back({false, ltpd, "LTPD = " + fmt_num(ltpd), "#DC2626", "dash"});
    return plot;
}

// Find optimal single-sampling attribute plan (n, c) satisfying Pa(AQL) >= 1-alpha and Pa(LTPD) <= beta
std::pair<int, int> solve_attr_sampling_plan(double aql, double ltpd, double alpha, double beta) {
    for (int c = 0; c <= 40; ++c) {
        for (int n = c + 1; n <= 5000; ++n) {
            const double pa_aql = st::math::binomial_cdf(static_cast<double>(c), static_cast<double>(n), aql);
            const double pa_ltpd = st::math::binomial_cdf(static_cast<double>(c), static_cast<double>(n), ltpd);
            if (pa_aql >= 1.0 - alpha && pa_ltpd <= beta) return {n, c};
        }
    }
    return {500, 10};
}

// ANSI/ASQ Z1.4 / MIL-STD-105E sample size lookup for General Level II
int z14_sample_size(int lot_size, int level) {
    // Rows: lot size upper bounds; Cols: Level I, II, III
    static constexpr int kRows = 15;
    static constexpr int kUpper[kRows] = {8, 15, 25, 50, 90, 150, 280, 500, 1200, 3200, 10000, 35000, 150000, 500000, 2000000000};
    static constexpr int kN[kRows][3] = {
        {2, 2, 3}, {2, 3, 5}, {3, 5, 8}, {5, 8, 13}, {8, 13, 20},
        {13, 20, 32}, {20, 32, 50}, {32, 50, 80}, {50, 80, 125},
        {80, 125, 200}, {125, 200, 315}, {200, 315, 500},
        {315, 500, 800}, {500, 800, 1250}, {800, 1250, 2000}
    };
    const int col = std::clamp(level - 1, 0, 2);
    for (int i = 0; i < kRows; ++i) {
        if (lot_size <= kUpper[i]) return kN[i][col];
    }
    return kN[kRows - 1][col];
}

// =============================================================================
// 1. MILSTD105E — ANSI/ASQ Z1.4 / MIL-STD-105E Attribute Acceptance Sampling
// =============================================================================
class MilStd105EProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MILSTD105E", "MIL-STD-105E (Attributes Sampling)",
            "SPC/Acceptance Sampling/MIL-STD-105E (Attributes)", "SPC",
            "ANSI/ASQ Z1.4 / MIL-STD-105E single-sampling plan (n, Ac, Re), OC curve, AOQ, and AOQL.",
            "MIL-STD-105E (Acceptance Sampling for Attributes).md",
            {"spc", "sampling", "mil-std-105e", "z1.4", "oc curve", "aql"},
            {"Z14", "ANSIZ14"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"LotSize", "Lot Size (N)", OptionKind::Int, 1000, 2.0, 1e8, true, {}, "Total units in lot."},
            {"AQL", "AQL (% defective)", OptionKind::Double, 1.0, 0.01, 25.0, true, {}, "Acceptable Quality Level in percent."},
            {"InspectionLevel", "Inspection Level (1=I, 2=II, 3=III)", OptionKind::Int, 2, 1.0, 3.0, true, {}, "General inspection level."},
            {"Alpha", "Producer Risk (alpha)", OptionKind::Double, 0.05, 0.001, 0.3, true, {}, "Used to compute acceptance number c."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Sampling Plan Summary", OutputKind::Table, true, {}},
            {"oc_plot", "Operating Characteristic Curve", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook&, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        const int lot_n = std::max(2, req.option_int("LotSize", 1000));
        const double aql_pct = std::clamp(req.option_double("AQL", 1.0), 0.01, 25.0);
        const double aql = aql_pct / 100.0;
        const int level = std::clamp(req.option_int("InspectionLevel", 2), 1, 3);
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 0.001, 0.3);

        const int n = std::min(lot_n, z14_sample_size(lot_n, level));
        // Smallest c such that P(X <= c | n, AQL) >= 1 - alpha
        int ac = 0;
        while (ac < n && st::math::binomial_cdf(static_cast<double>(ac), static_cast<double>(n), aql) < 1.0 - alpha) {
            ++ac;
        }
        const int re = ac + 1;
        const double pa_aql = st::math::binomial_cdf(static_cast<double>(ac), static_cast<double>(n), aql);

        // Build OC curve & find AOQL and LTPD (Pa = 0.10)
        std::vector<double> ps, pas;
        double aoql = 0.0, ltpd = 1.0;
        const double p_max = std::min(0.5, std::max(0.10, aql * 10.0));
        constexpr int kPts = 80;
        for (int i = 0; i <= kPts; ++i) {
            const double p = p_max * static_cast<double>(i) / static_cast<double>(kPts);
            const double pa = st::math::binomial_cdf(static_cast<double>(ac), static_cast<double>(n), p);
            const double aoq = p * pa * (static_cast<double>(lot_n - n) / static_cast<double>(lot_n));
            ps.push_back(p);
            pas.push_back(pa);
            if (aoq > aoql) aoql = aoq;
            if (ltpd == 1.0 && pa <= 0.10) ltpd = p;
        }

        ProcedureOutput out;
        out.procedure_id = "MILSTD105E";
        out.title = "MIL-STD-105E (Attributes Sampling)";
        out.scalars["sample_size"] = static_cast<double>(n);
        out.scalars["accept_number"] = static_cast<double>(ac);
        out.scalars["reject_number"] = static_cast<double>(re);
        out.scalars["pa_at_aql"] = pa_aql;
        out.scalars["aoql"] = aoql;
        out.scalars["ltpd_10pct"] = ltpd;
        out.alert_status = "ok";
        out.analysis_summary = "MIL-STD-105E plan (N=" + std::to_string(lot_n) + ", AQL=" + fmt_num(aql_pct) +
                               "%): n=" + std::to_string(n) + ", Ac=" + std::to_string(ac) +
                               ", Re=" + std::to_string(re) + ", Pa(AQL)=" + fmt_num(pa_aql) + ".";

        out.tables.push_back(make_kv_table("summary", "Single Sampling Plan", {
            {"Lot Size (N)", static_cast<int64_t>(lot_n)},
            {"AQL (%)", aql_pct},
            {"Inspection Level", static_cast<int64_t>(level)},
            {"Sample Size (n)", static_cast<int64_t>(n)},
            {"Accept Number (Ac)", static_cast<int64_t>(ac)},
            {"Reject Number (Re)", static_cast<int64_t>(re)},
            {"Pa at AQL", pa_aql},
            {"LTPD (Pa = 0.10)", ltpd},
            {"AOQL", aoql}
        }, out.analysis_summary));
        out.plots.push_back(make_oc_plot("oc_plot", "MIL-STD-105E OC Curve", ps, pas, aql, ltpd < 1.0 ? ltpd : 0.0));
        return out;
    }
};

// =============================================================================
// 2. MILSTD414 — ANSI/ASQ Z1.9 / MIL-STD-414 Variables Acceptance Sampling
// =============================================================================
class MilStd414Proc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MILSTD414", "MIL-STD-414 (Variables Sampling)",
            "SPC/Acceptance Sampling/MIL-STD-414 (Variables)", "SPC",
            "Two-point normal variables acceptance sampling plan (n, k) matching producer/consumer risks (AQL, alpha, LTPD, beta).",
            "MIL-STD-414 (Acceptance Sampling for Variables).md",
            {"spc", "sampling", "mil-std-414", "z1.9", "variables"},
            {"Z19", "ANSIZ19"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"AQL", "AQL (fraction defective)", OptionKind::Double, 0.01, 1e-4, 0.25, true, {}, "Acceptable quality level."},
            {"LTPD", "LTPD (fraction defective)", OptionKind::Double, 0.05, 1e-3, 0.5, true, {}, "Lot tolerance percent defective."},
            {"Alpha", "Producer Risk (alpha)", OptionKind::Double, 0.05, 0.001, 0.3, true, {}, "Risk of rejecting good lot."},
            {"Beta", "Consumer Risk (beta)", OptionKind::Double, 0.10, 0.001, 0.3, true, {}, "Risk of accepting bad lot."},
            {"SigmaKnown", "Known Sigma", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Adjusts n for unknown sigma if false."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Variables Plan Summary", OutputKind::Table, true, {}},
            {"oc_plot", "Operating Characteristic Curve", OutputKind::Plot, true, {}}
        };
    }

    Result<ProcedureOutput> run(const DataBook&, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        const double aql = std::clamp(req.option_double("AQL", 0.01), 1e-4, 0.25);
        const double ltpd = std::clamp(req.option_double("LTPD", 0.05), aql + 1e-4, 0.5);
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 0.001, 0.3);
        const double beta = std::clamp(req.option_double("Beta", 0.10), 0.001, 0.3);
        const bool sigma_known = req.option_bool("SigmaKnown", true);

        const double z_aql = st::math::normal_quantile(1.0 - aql);
        const double z_ltpd = st::math::normal_quantile(1.0 - ltpd);
        const double z_alpha = st::math::normal_quantile(1.0 - alpha);
        const double z_beta = st::math::normal_quantile(1.0 - beta);

        // Exact known-sigma plan (Wallis / Montgomery Eq. 15.11)
        const double k_val = (z_aql * z_beta + z_ltpd * z_alpha) / (z_alpha + z_beta);
        const double n_known = std::pow((z_alpha + z_beta) / (z_aql - z_ltpd), 2.0);
        const double n_eff = sigma_known ? n_known : n_known * (1.0 + 0.5 * k_val * k_val);
        const int n = std::max(2, static_cast<int>(std::ceil(n_eff)));

        std::vector<double> ps, pas;
        const double p_max = std::min(0.5, std::max(ltpd * 2.0, 0.15));
        const double sqn = std::sqrt(static_cast<double>(n));
        for (int i = 0; i <= 80; ++i) {
            const double p = std::max(1e-5, p_max * static_cast<double>(i) / 80.0);
            const double zp = st::math::normal_quantile(1.0 - p);
            const double z_score = (zp - k_val) * sqn / (sigma_known ? 1.0 : std::sqrt(1.0 + 0.5 * k_val * k_val));
            ps.push_back(p);
            pas.push_back(st::math::normal_cdf(z_score));
        }

        ProcedureOutput out;
        out.procedure_id = "MILSTD414";
        out.title = "MIL-STD-414 (Variables Sampling)";
        out.scalars["sample_size"] = static_cast<double>(n);
        out.scalars["k_factor"] = k_val;
        out.alert_status = "ok";
        out.analysis_summary = "Variables sampling plan (" + std::string(sigma_known ? "sigma known" : "sigma unknown") +
                               "): n=" + std::to_string(n) + ", k=" + fmt_num(k_val) +
                               ". Accept lot if (USL - xbar)/s >= k.";

        out.tables.push_back(make_kv_table("summary", "Variables Sampling Plan", {
            {"Sigma Assumption", sigma_known ? std::string("Known") : std::string("Unknown")},
            {"AQL", aql}, {"Producer Risk (alpha)", alpha},
            {"LTPD", ltpd}, {"Consumer Risk (beta)", beta},
            {"Sample Size (n)", static_cast<int64_t>(n)},
            {"Acceptability Constant (k)", k_val}
        }, out.analysis_summary));
        out.plots.push_back(make_oc_plot("oc_plot", "MIL-STD-414 OC Curve", ps, pas, aql, ltpd));
        return out;
    }
};

// =============================================================================
// 3. MILSTD1916_ATTR — MIL-STD-1916 Zero-Defect Attribute Sampling Plan
// =============================================================================
class MilStd1916AttrProc final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "MILSTD1916_ATTR", "MIL-STD-1916 (Attributes)",
            "SPC/Acceptance Sampling/MIL-STD-1916 (Attributes)", "SPC",
            "MIL-STD-1916 c=0 zero-acceptance-number attribute sampling plan and OC curve.",
            "MIL-STD-1916 (Acceptance Sampling for Attributes).md",
            {"spc", "sampling", "mil-std-1916", "zero-defect", "c=0"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"LotSize", "Lot Size (N)", OptionKind::Int, 1000, 2.0, 1e8, true, {}, "Lot size."},
            {"VL", "Verification Level (1..7)", OptionKind::Int, 4, 1.0, 7.0, true, {}, "MIL-STD-1916 Verification Level I..VII."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "MIL-STD-1916 Plan", OutputKind::Table, true, {}},
                {"oc_plot", "OC Curve (c=0)", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook&, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        const int lot_n = std::max(2, req.option_int("LotSize", 1000));
        const int vl = std::clamp(req.option_int("VL", 4), 1, 7);
        // Approximate MIL-STD-1916 sample size progression by lot size & VL
        static constexpr int kBase[7] = {5, 12, 20, 40, 80, 125, 192};
        const double scale = std::clamp(std::log10(static_cast<double>(lot_n)) / 3.0, 0.5, 2.0);
        const int n = std::min(lot_n, std::max(2, static_cast<int>(std::llround(kBase[vl - 1] * scale))));
        const double p95 = 1.0 - std::pow(0.05, 1.0 / static_cast<double>(n));  // LTPD at Pa=5%
        const double p10 = 1.0 - std::pow(0.10, 1.0 / static_cast<double>(n));

        std::vector<double> ps, pas;
        const double p_max = std::min(0.5, p95 * 1.5);
        for (int i = 0; i <= 80; ++i) {
            const double p = p_max * static_cast<double>(i) / 80.0;
            ps.push_back(p);
            pas.push_back(std::pow(1.0 - p, static_cast<double>(n)));
        }

        ProcedureOutput out;
        out.procedure_id = "MILSTD1916_ATTR";
        out.title = "MIL-STD-1916 (Attributes)";
        out.scalars["sample_size"] = static_cast<double>(n);
        out.scalars["accept_number"] = 0.0;
        out.scalars["p_at_pa10"] = p10;
        out.alert_status = "ok";
        out.analysis_summary = "MIL-STD-1916 Attribute Plan (VL " + std::to_string(vl) + "): n=" +
                               std::to_string(n) + ", Ac=0, Re=1.";

        out.tables.push_back(make_kv_table("summary", "MIL-STD-1916 Attribute Plan", {
            {"Lot Size (N)", static_cast<int64_t>(lot_n)},
            {"Verification Level (VL)", static_cast<int64_t>(vl)},
            {"Sample Size (n)", static_cast<int64_t>(n)},
            {"Accept Number (Ac)", static_cast<int64_t>(0)},
            {"Reject Number (Re)", static_cast<int64_t>(1)},
            {"Lot % Defective at Pa=10%", p10 * 100.0},
            {"Lot % Defective at Pa=5%", p95 * 100.0}
        }, out.analysis_summary));
        out.plots.push_back(make_oc_plot("oc_plot", "MIL-STD-1916 Attribute OC Curve (c=0)", ps, pas, 0.0, p10));
        return out;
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
            "MIL-STD-1916 variables acceptance sampling plan (n, k) by Verification Level.",
            "MIL-STD-1916 (Acceptance Sampling for Variables).md",
            {"spc", "sampling", "mil-std-1916", "variables"},
            {}
        };
    }

    std::vector<InputFieldSpec> inputs() const override { return {}; }

    std::vector<OptionSpec> options() const override {
        return {
            {"LotSize", "Lot Size (N)", OptionKind::Int, 1000, 2.0, 1e8, true, {}, "Lot size."},
            {"VL", "Verification Level (1..7)", OptionKind::Int, 4, 1.0, 7.0, true, {}, "Verification Level I..VII."}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {{"summary", "MIL-STD-1916 Variables Plan", OutputKind::Table, true, {}},
                {"oc_plot", "OC Curve", OutputKind::Plot, true, {}}};
    }

    Result<ProcedureOutput> run(const DataBook&, const ProcedureRequest& req, JobContext& job) const override {
        if (job.is_cancelled()) return st::core::make_error(ErrorCode::Cancelled, "Cancelled");
        const int lot_n = std::max(2, req.option_int("LotSize", 1000));
        const int vl = std::clamp(req.option_int("VL", 4), 1, 7);
        static constexpr int kVarN[7] = {3, 4, 5, 10, 15, 25, 35};
        static constexpr double kVarK[7] = {1.12, 1.25, 1.41, 1.71, 1.92, 2.18, 2.40};
        const int n = kVarN[vl - 1];
        const double k = kVarK[vl - 1];

        std::vector<double> ps, pas;
        const double sqn = std::sqrt(static_cast<double>(n));
        for (int i = 0; i <= 80; ++i) {
            const double p = std::max(1e-5, 0.25 * static_cast<double>(i) / 80.0);
            const double zp = st::math::normal_quantile(1.0 - p);
            ps.push_back(p);
            pas.push_back(st::math::normal_cdf((zp - k) * sqn));
        }

        ProcedureOutput out;
        out.procedure_id = "MILSTD1916_VAR";
        out.title = "MIL-STD-1916 (Variables)";
        out.scalars["sample_size"] = static_cast<double>(n);
        out.scalars["k_factor"] = k;
        out.alert_status = "ok";
        out.analysis_summary = "MIL-STD-1916 Variables Plan (VL " + std::to_string(vl) + "): n=" +
                               std::to_string(n) + ", k=" + fmt_num(k) + ".";
        out.tables.push_back(make_kv_table("summary", "MIL-STD-1916 Variables Plan", {
            {"Lot Size (N)", static_cast<int64_t>(lot_n)},
            {"Verification Level (VL)", static_cast<int64_t>(vl)},
            {"Sample Size (n)", static_cast<int64_t>(n)},
            {"Acceptability Constant (k)", k}
        }, out.analysis_summary));
        out.plots.push_back(make_oc_plot("oc_plot", "MIL-STD-1916 Variables OC Curve", ps, pas, 0.0, 0.0));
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
        const double p1 = std::clamp(req.option_double("AQL", 0.01), 1e-4, 0.4);
        const double p2 = std::clamp(req.option_double("LTPD", 0.05), p1 + 1e-4, 0.6);
        const double alpha = std::clamp(req.option_double("Alpha", 0.05), 0.001, 0.4);
        const double beta = std::clamp(req.option_double("Beta", 0.10), 0.001, 0.4);
        const int max_n = std::clamp(req.option_int("MaxSamples", 150), 20, 1000);

        const double k_val = std::log((p2 * (1.0 - p1)) / (p1 * (1.0 - p2)));
        const double denom = std::log((1.0 - p1) / (1.0 - p2));
        const double s = denom / (k_val);  // slope
        const double h1 = std::log((1.0 - alpha) / beta) / k_val;  // accept intercept: d <= s*n - h1
        const double h2 = std::log((1.0 - beta) / alpha) / k_val;  // reject intercept: d >= s*n + h2

        // Wald ASN approximations at p1, s, p2
        const double asn_p1 = (alpha * std::log(beta / (1.0 - alpha)) + (1.0 - alpha) * std::log((1.0 - beta) / alpha)) /
                              (p1 * std::log(p2 / p1) + (1.0 - p1) * std::log((1.0 - p2) / (1.0 - p1)));
        const double asn_p2 = ((1.0 - beta) * std::log(beta / (1.0 - alpha)) + beta * std::log((1.0 - beta) / alpha)) /
                              (p2 * std::log(p2 / p1) + (1.0 - p2) * std::log((1.0 - p2) / (1.0 - p1)));
        const double asn_s = (h1 * h2) / (s * (1.0 - s));

        std::vector<double> ns, acc_line, rej_line;
        for (int i = 0; i <= max_n; ++i) {
            const double dn = static_cast<double>(i);
            ns.push_back(dn);
            acc_line.push_back(std::max(0.0, s * dn - h1));
            rej_line.push_back(s * dn + h2);
        }

        // Also report equivalent single-sampling plan for comparison
        const auto [ss_n, ss_c] = solve_attr_sampling_plan(p1, p2, alpha, beta);

        ProcedureOutput out;
        out.procedure_id = "SEQSAMPLING";
        out.title = "Sequential Sampling (SPRT)";
        out.scalars["slope_s"] = s;
        out.scalars["h1_accept"] = h1;
        out.scalars["h2_reject"] = h2;
        out.scalars["asn_p1"] = std::abs(asn_p1);
        out.scalars["asn_p2"] = std::abs(asn_p2);
        out.scalars["asn_peak"] = asn_s;
        out.scalars["equiv_single_n"] = static_cast<double>(ss_n);
        out.scalars["equiv_single_c"] = static_cast<double>(ss_c);
        out.alert_status = "ok";
        out.analysis_summary = "Wald SPRT: Accept if d <= " + fmt_num(s) + "*n - " + fmt_num(h1) +
                               ", Reject if d >= " + fmt_num(s) + "*n + " + fmt_num(h2) +
                               ". ASN(AQL)=" + fmt_num(std::abs(asn_p1), 4) +
                               ", ASN(LTPD)=" + fmt_num(std::abs(asn_p2), 4) + ".";

        out.tables.push_back(make_kv_table("summary", "SPRT Plan Parameters", {
            {"AQL (p1)", p1}, {"LTPD (p2)", p2},
            {"Producer Risk (alpha)", alpha}, {"Consumer Risk (beta)", beta},
            {"Line Slope (s)", s},
            {"Accept Intercept (h1)", h1},
            {"Reject Intercept (h2)", h2},
            {"ASN at p1 (AQL)", std::abs(asn_p1)},
            {"ASN at p2 (LTPD)", std::abs(asn_p2)},
            {"ASN Peak (at p=s)", asn_s},
            {"Equivalent Single Plan n", static_cast<int64_t>(ss_n)},
            {"Equivalent Single Plan Ac", static_cast<int64_t>(ss_c)}
        }, out.analysis_summary));

        PlotSpec plot;
        plot.key = "plot";
        plot.title = "Sequential Sampling Decision Lines";
        plot.kind = PlotKind::Line;
        plot.x_label = "Cumulative Sample Size (n)";
        plot.y_label = "Cumulative Defectives (d)";
        plot.series.push_back({"Reject Line (d >= s*n + h2)", PlotKind::Line, ns, rej_line, {}, {}, {}, {}, {}, {}, {}, "#DC2626", "solid", 2.0, 0.0, false, true});
        plot.series.push_back({"Accept Line (d <= s*n - h1)", PlotKind::Line, ns, acc_line, {}, {}, {}, {}, {}, {}, {}, "#16A34A", "solid", 2.0, 0.0, false, true});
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
        const std::string rev_name = req.input_str("Revenue");
        const auto* rev_c = rev_name.empty() ? nullptr : db.resolve_column(rev_name);

        const size_t nrows = std::min({(*pr_c)->size(), (*ap_c)->size(), (*in_c)->size(), (*ex_c)->size()});
        std::vector<double> idx, tot_v, copq_v, prev_v, app_v;
        double sum_p = 0, sum_a = 0, sum_i = 0, sum_e = 0, sum_rev = 0;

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
            if (rev_c && r < rev_c->size() && st::core::is_finite_data(rev_c->as_double(r))) sum_rev += rev_c->as_double(r);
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
        if (sum_rev > 0.0) kv.push_back({"Total COQ % of Revenue", 100.0 * total_coq / sum_rev});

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

        const size_t nhow = how_cols.size();
        std::vector<double> scores(nhow, 0.0);
        for (size_t r = 0; r < nrows; ++r) {
            if (req.is_row_excluded(r)) continue;
            const double w = (*w_res)->as_double(r);
            if (!st::core::is_finite_data(w)) continue;
            for (size_t j = 0; j < nhow; ++j) {
                const double rel = how_cols[j]->as_double(r);
                if (st::core::is_finite_data(rel)) scores[j] += w * rel;
            }
        }
        const double total_score = std::accumulate(scores.begin(), scores.end(), 0.0);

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
        out.analysis_summary = "QFD House of Quality computed across " + std::to_string(nrows) +
                               " customer needs and " + std::to_string(nhow) + " engineering requirements.";
        out.tables.push_back(std::move(tbl));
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
        // Spine
        plot.series.push_back({"Spine", PlotKind::Line, {0.0, 10.0}, {0.0, 0.0}, {}, {}, {}, {}, {}, {}, {}, "#1E293B", "solid", 3.0, 0.0, false, true});
        size_t bidx = 0;
        for (const auto& [cat, causes] : branches) {
            const bool upper = (bidx % 2 == 0);
            const double x_anchor = 2.0 + static_cast<double>(bidx / 2) * 3.0;
            const double y_tip = upper ? 4.0 : -4.0;
            plot.series.push_back({cat, PlotKind::Line, {x_anchor - 1.2, x_anchor}, {y_tip, 0.0}, {}, {}, {}, {}, {}, {cat}, {}, "#2563EB", "solid", 2.0, 5.0, true, true});
            plot.annotations.push_back(cat + ": " + std::to_string(causes.size()) + " cause(s)");
            ++bidx;
        }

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
            "Summarizes multi-step process flows with total cycle time, value-added ratio, and Rolled Throughput Yield (RTY).",
            "Process Mapping.md",
            {"spc", "process map", "value stream", "rty", "cycle time"},
            {"VSM"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Step", "Step Name Column", InputKind::AnyColumn, true, "Name of each process step.", ""},
            {"CycleTime", "Cycle Time Column (optional)", InputKind::NumericColumn, false, "Duration per step.", ""},
            {"Yield", "Step Yield Column (0..1 or 0..100, optional)", InputKind::NumericColumn, false, "First-pass yield per step.", ""}
        };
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
        const std::string ct_name = req.input_str("CycleTime");
        const std::string y_name = req.input_str("Yield");
        const auto* ct_col = ct_name.empty() ? nullptr : db.resolve_column(ct_name);
        const auto* y_col = y_name.empty() ? nullptr : db.resolve_column(y_name);

        TableOutput tbl;
        tbl.key = "steps";
        tbl.title = "Process Steps";
        tbl.headers = {"Order", "Step", "CycleTime", "Yield%", "CumulativeRTY%"};

        double total_ct = 0.0, rty = 1.0;
        std::vector<double> xs, ys;
        std::vector<std::string> lbls;
        for (size_t r = 0; r < (*s_res)->size(); ++r) {
            if (req.is_row_excluded(r) || (*s_res)->is_missing(r)) continue;
            const std::string step_name = (*s_res)->as_string(r);
            const double ct = (ct_col && r < ct_col->size() && st::core::is_finite_data(ct_col->as_double(r)))
                                  ? ct_col->as_double(r) : 0.0;
            double yld = 1.0;
            if (y_col && r < y_col->size() && st::core::is_finite_data(y_col->as_double(r))) {
                yld = y_col->as_double(r);
                if (yld > 1.0) yld /= 100.0;
                yld = std::clamp(yld, 0.0, 1.0);
            }
            total_ct += ct;
            rty *= yld;
            xs.push_back(static_cast<double>(xs.size() + 1));
            ys.push_back(ct);
            lbls.push_back(step_name);
            tbl.rows.push_back({static_cast<int64_t>(xs.size()), step_name, ct, yld * 100.0, rty * 100.0});
        }
        if (xs.empty()) return st::core::make_error(ErrorCode::InsufficientData, "No valid process steps.");

        ProcedureOutput out;
        out.procedure_id = "PROCESSMAP";
        out.title = "Process Mapping";
        out.scalars["steps"] = static_cast<double>(xs.size());
        out.scalars["total_cycle_time"] = total_ct;
        out.scalars["rty_pct"] = rty * 100.0;
        out.alert_status = (rty < 0.80) ? "warning" : "ok";
        out.analysis_summary = "Process map (" + std::to_string(xs.size()) + " steps): Total cycle time=" +
                               fmt_num(total_ct) + ", Rolled Throughput Yield=" + fmt_num(rty * 100.0) + "%.";

        out.tables.push_back(make_kv_table("summary", "Process Rollup Summary", {
            {"Number of Steps", static_cast<int64_t>(xs.size())},
            {"Total Cycle Time", total_ct},
            {"Rolled Throughput Yield (%)", rty * 100.0}
        }, out.analysis_summary));
        out.tables.push_back(std::move(tbl));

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
