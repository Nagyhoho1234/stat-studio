#include "doe_analysis.hpp"
#include "doe_common.hpp"
#include "doe_designs.hpp"

#include "st/engine/procedure.hpp"
#include "st/engine/registry.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::doe {

namespace {

using st::core::JobContext;
using st::core::Result;
using st::engine::InputFieldSpec;
using st::engine::InputKind;
using st::engine::IProcedure;
using st::engine::OptionKind;
using st::engine::OptionSpec;
using st::engine::OutputKind;
using st::engine::OutputPaneSpec;
using st::engine::ProcedureMetadata;
using st::engine::ProcedureOutput;
using st::engine::ProcedureRequest;
using st::engine::SaveItemSpec;
using st::model::DataBook;

void apply_bounds(const ProcedureRequest& req, int k, std::vector<double>& lo, std::vector<double>& hi) {
    const auto lows = parse_double_list(req.option_str("low_vals", ""));
    const auto highs = parse_double_list(req.option_str("high_vals", ""));
    lo.resize(static_cast<size_t>(k), -1.0);
    hi.resize(static_cast<size_t>(k), 1.0);
    for (int j = 0; j < k; ++j) {
        if (static_cast<size_t>(j) < lows.size()) lo[static_cast<size_t>(j)] = lows[static_cast<size_t>(j)];
        if (static_cast<size_t>(j) < highs.size()) hi[static_cast<size_t>(j)] = highs[static_cast<size_t>(j)];
    }
}

ProcedureMetadata make_meta(std::string id,
                            std::string display_name,
                            std::string menu_path,
                            std::string summary,
                            std::string spec_file,
                            std::vector<std::string> tags = {}) {
    ProcedureMetadata m;
    m.id = std::move(id);
    m.display_name = std::move(display_name);
    m.menu_path = std::move(menu_path);
    m.category = "DOE";
    m.summary = std::move(summary);
    m.spec_file = std::move(spec_file);
    m.tags = std::move(tags);
    return m;
}

std::vector<SaveItemSpec> design_save_items() {
    return {
        {"RunOrder", "Run Order", "RunOrder", "Randomized run order column."},
        {"StdOrder", "Standard Order", "StdOrder", "Standard design order column."},
        {"Block", "Block", "Block", "Block assignment column."}
    };
}

// Generic helper procedure wrapper for design generators
class DesignProcBase : public IProcedure {
public:
    explicit DesignProcBase(ProcedureMetadata meta) : meta_(std::move(meta)) {}
    [[nodiscard]] ProcedureMetadata metadata() const override { return meta_; }
    [[nodiscard]] std::vector<InputFieldSpec> inputs() const override { return {}; }
    [[nodiscard]] std::vector<OptionSpec> options() const override { return common_design_options(); }
    [[nodiscard]] std::vector<OutputPaneSpec> outputs() const override { return common_design_outputs(); }
    [[nodiscard]] std::vector<SaveItemSpec> save_items() const override { return design_save_items(); }

protected:
    ProcedureMetadata meta_;
};

// ---- 1. Screening / 2-Level Factorial (DOECREATE, DOE_SCREENING, DOEWIZ_SCREENING_DESIGNS) ----
class ScreeningDesignProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        auto opts = common_design_options(4, true);
        opts.push_back({"design_type", "Screening Design Type", OptionKind::Enum, "factorial", 0.0, 0.0, false,
                        {"factorial", "full_factorial", "fractional", "plackett_burman", "dsd"},
                        "Type of screening design."});
        opts.push_back({"fraction_p", "Fraction Power (p in 2^(k-p))", OptionKind::Int, 0, 0.0, 7.0, true, {},
                        "Number of generators p for fractional 2^(k-p) factorial."});
        opts.push_back({"low_vals", "Low Factor Bounds", OptionKind::String, "", 0.0, 0.0, false, {},
                        "Comma-separated low values for each factor."});
        opts.push_back({"high_vals", "High Factor Bounds", OptionKind::String, "", 0.0, 0.0, false, {},
                        "Comma-separated high values for each factor."});
        return opts;
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        job.report_progress(0.2, "Generating screening design");
        const int k = std::clamp(req.option_int("n_factors", 4), 2, 23);
        const std::string dt = lower_copy(req.option_str("design_type", "factorial"));
        const int cp = std::clamp(req.option_int("center_points", 0), 0, 50);
        const int reps = std::clamp(req.option_int("replicates", 1), 1, 20);
        const int blocks = std::clamp(req.option_int("blocks", 1), 1, 16);
        const bool rnd = req.option_bool("randomize", false);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        const auto names = parse_factor_names(req, k);

        DesignMatrix dm;
        if (dt == "plackett_burman" || dt == "pb" || dt == "plackett-burman") {
            dm = generate_plackett_burman(k, cp, rnd, seed, names);
        } else if (dt == "dsd" || dt == "definitive") {
            dm = generate_dsd(k, cp, rnd, seed, names);
        } else {
            FactorialOptions fo;
            fo.k = k;
            fo.p = req.option_int("fraction_p", (dt == "fractional" || dt == "fractional_factorial") ? 1 : 0);
            if (dt == "full_factorial" || dt == "full") fo.p = 0;
            fo.center_points = cp;
            fo.replicates = reps;
            fo.blocks = blocks;
            fo.randomize = rnd;
            fo.seed = seed;
            fo.factor_names = names;
            apply_bounds(req, k, fo.low_vals, fo.high_vals);
            dm = generate_factorial_2level(fo);
        }

        const int eval_order = parse_model_order(req, dm.default_model_order, "model_order");
        const DesignEvaluation ev = evaluate_design(dm, eval_order);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 2. Definitive Screening Design (DOEWIZ_DEFINITIVE_SCREENING_DESIGNS) ----
class DsdProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return common_design_options(6, true);
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        job.report_progress(0.2, "Generating Definitive Screening Design");
        const int k = std::clamp(req.option_int("n_factors", 6), 4, 24);
        const int cp = std::clamp(req.option_int("center_points", 0), 0, 20);
        const bool rnd = req.option_bool("randomize", false);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        const auto names = parse_factor_names(req, k);
        DesignMatrix dm = generate_dsd(k, cp, rnd, seed, names);
        apply_bounds(req, k, dm.low_vals, dm.high_vals);
        sync_natural_from_coded(dm);
        const int eval_order = parse_model_order(req, 1, "model_order");
        const DesignEvaluation ev = evaluate_design(dm, eval_order);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 3. Response Surface Designs (DOE_RSM, DOEWIZ_RESPONSE_SURFACE_DESIGNS) ----
class RsmProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        auto opts = common_design_options(3, true);
        opts.push_back({"design_type", "RSM Design Type", OptionKind::Enum, "ccd", 0.0, 0.0, false,
                        {"ccd", "bbd"}, "Central Composite (CCD) or Box-Behnken (BBD)."});
        opts.push_back({"alpha_type", "Axial Distance Type", OptionKind::Enum, "rotatable", 0.0, 0.0, false,
                        {"rotatable", "face", "spherical", "custom"}, "CCD axial star distance."});
        opts.push_back({"custom_alpha", "Custom Alpha", OptionKind::Double, 1.5, 0.1, 5.0, true, {},
                        "Axial distance when alpha_type is custom."});
        opts.push_back({"low_vals", "Low Factor Bounds", OptionKind::String, "", 0.0, 0.0, false, {}, ""});
        opts.push_back({"high_vals", "High Factor Bounds", OptionKind::String, "", 0.0, 0.0, false, {}, ""});
        return opts;
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        job.report_progress(0.2, "Generating Response Surface Design");
        RsmOptions ro;
        ro.kind = lower_copy(req.option_str("design_type", req.option_str("rsm_type", "ccd")));
        ro.k = std::clamp(req.option_int("n_factors", 3), (ro.kind == "bbd" || ro.kind == "box_behnken") ? 3 : 2, 10);
        ro.alpha_type = req.option_str("alpha_type", "rotatable");
        ro.custom_alpha = req.option_double("custom_alpha", 1.5);
        ro.center_points = std::clamp(req.option_int("center_points", 4), 1, 30);
        ro.blocks = std::clamp(req.option_int("blocks", 1), 1, 8);
        ro.randomize = req.option_bool("randomize", false);
        ro.seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        ro.factor_names = parse_factor_names(req, ro.k);
        apply_bounds(req, ro.k, ro.low_vals, ro.high_vals);

        DesignMatrix dm = (ro.kind == "bbd" || ro.kind == "box_behnken")
            ? generate_bbd(ro) : generate_ccd(ro);
        const int eval_order = parse_model_order(req, 3, "model_order");
        const DesignEvaluation ev = evaluate_design(dm, eval_order);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 4. Mixture Designs (DOE_MIXTURE, DOEWIZ_MIXTURE_DESIGNS) ----
class MixtureProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        auto opts = common_design_options(3, true);
        opts.push_back({"design_type", "Mixture Design Type", OptionKind::Enum, "simplex_lattice", 0.0, 0.0, false,
                        {"simplex_lattice", "simplex_centroid"}, "Simplex-Lattice or Simplex-Centroid."});
        opts.push_back({"degree", "Lattice Degree (m)", OptionKind::Int, 2, 1.0, 4.0, true, {}, "Degree for Simplex-Lattice {q, m}."});
        opts.push_back({"augment_axial", "Augment Axial Blends", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Add interior axial check blends."});
        opts.push_back({"include_centroid", "Include Centroid", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Include overall centroid."});
        opts.push_back({"lower_bounds", "Lower Bounds", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional comma-separated lower bounds."});
        return opts;
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        job.report_progress(0.2, "Generating Mixture Design");
        MixtureOptions mo;
        mo.kind = req.option_str("design_type", req.option_str("mixture_type", "simplex_lattice"));
        mo.q = std::clamp(req.option_int("n_factors", req.option_int("n_components", 3)), 2, 10);
        mo.degree = std::clamp(req.option_int("degree", 2), 1, 4);
        mo.augment_axial = req.option_bool("augment_axial", false);
        mo.include_centroid = req.option_bool("include_centroid", true);
        mo.replicates = std::clamp(req.option_int("replicates", 1), 1, 10);
        mo.randomize = req.option_bool("randomize", false);
        mo.seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        mo.factor_names = parse_factor_names(req, mo.q, "factor_names", "C");
        mo.lower_bounds = parse_double_list(req.option_str("lower_bounds", ""));

        DesignMatrix dm = generate_mixture(mo);
        const int eval_order = parse_model_order(req, dm.default_model_order, "model_order");
        const DesignEvaluation ev = evaluate_design(dm, eval_order);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 5. Multilevel Factorial (DOE_MULTILEVEL, DOEWIZ_MULTILEVEL_FACTORIAL_DESIGNS) ----
class MultilevelProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        auto opts = common_design_options(3, true);
        opts.push_back({"levels", "Levels per Factor", OptionKind::String, "2,3,3", 0.0, 0.0, false, {},
                        "Comma-separated integer level counts per factor."});
        opts.push_back({"n_levels", "Uniform Levels", OptionKind::Int, 3, 2.0, 6.0, true, {},
                        "Used if 'levels' string is empty."});
        return opts;
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        job.report_progress(0.2, "Generating Multilevel Factorial");
        std::vector<int> levels = parse_int_list(req.option_str("levels", ""));
        if (levels.empty()) {
            const int k = std::clamp(req.option_int("n_factors", 3), 2, 6);
            const int nl = std::clamp(req.option_int("n_levels", 3), 2, 6);
            levels.assign(static_cast<size_t>(k), nl);
        }
        const int reps = std::clamp(req.option_int("replicates", 1), 1, 10);
        const int blocks = std::clamp(req.option_int("blocks", 1), 1, 8);
        const bool rnd = req.option_bool("randomize", false);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        const auto names = parse_factor_names(req, static_cast<int>(levels.size()));
        DesignMatrix dm = generate_multilevel_factorial(levels, reps, blocks, rnd, seed, names);
        const int eval_order = parse_model_order(req, 2, "model_order");
        const DesignEvaluation ev = evaluate_design(dm, eval_order);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 6. Single-Factor Categorical (DOE_SINGLECAT, DOEWIZ_SINGLE_FACTOR_CATEGORICAL_DESIGNS) ----
class SingleCatProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        auto opts = common_design_options(1, false);
        opts.push_back({"n_levels", "Number of Levels", OptionKind::Int, 3, 2.0, 20.0, true, {}, ""});
        opts.push_back({"level_names", "Level Names", OptionKind::String, "", 0.0, 0.0, false, {}, "Comma-separated level labels."});
        return opts;
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        const auto names = parse_factor_names(req, 1, "factor_names", "Treatment");
        std::vector<std::string> lvls = parse_str_list(req.option_str("level_names", ""));
        if (lvls.empty()) {
            const int nl = std::clamp(req.option_int("n_levels", 3), 2, 20);
            for (int i = 0; i < nl; ++i) lvls.push_back("Level_" + std::to_string(i + 1));
        }
        const int reps = std::clamp(req.option_int("replicates", 3), 1, 50);
        const int blocks = std::clamp(req.option_int("blocks", 1), 1, 20);
        const bool rnd = req.option_bool("randomize", false);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        DesignMatrix dm = generate_single_categorical(names[0], lvls, reps, blocks, rnd, seed);
        const DesignEvaluation ev = evaluate_design(dm, 1);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 7. Multi-Factor Categorical (DOE_MULTICAT, DOEWIZ_MULTI_FACTOR_CATEGORICAL_DESIGNS) ----
class MultiCatProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        auto opts = common_design_options(2, true);
        opts.push_back({"levels", "Levels per Factor", OptionKind::String, "2,3", 0.0, 0.0, false, {}, ""});
        return opts;
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        std::vector<int> counts = parse_int_list(req.option_str("levels", ""));
        if (counts.empty()) {
            const int k = std::clamp(req.option_int("n_factors", 2), 2, 5);
            counts.assign(static_cast<size_t>(k), 2);
        }
        const int k = static_cast<int>(counts.size());
        const auto names = parse_factor_names(req, k);
        std::vector<std::vector<std::string>> lvls(static_cast<size_t>(k));
        for (int j = 0; j < k; ++j) {
            const int nl = std::clamp(counts[static_cast<size_t>(j)], 2, 8);
            for (int l = 0; l < nl; ++l) {
                lvls[static_cast<size_t>(j)].push_back(names[static_cast<size_t>(j)] + "_" + std::to_string(l + 1));
            }
        }
        const int reps = std::clamp(req.option_int("replicates", 1), 1, 20);
        const int blocks = std::clamp(req.option_int("blocks", 1), 1, 8);
        const bool rnd = req.option_bool("randomize", false);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        DesignMatrix dm = generate_multi_categorical(names, lvls, reps, blocks, rnd, seed);
        const DesignEvaluation ev = evaluate_design(dm, parse_model_order(req, 2, "model_order"));
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 8. Inner-Outer / Robust Parameter Taguchi Arrays ----
class InnerOuterProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"inner_array", "Inner Array (Taguchi)", OptionKind::Enum, "L8", 0.0, 0.0, false, {"L4", "L8", "L9", "L12", "L18"}, ""},
            {"outer_array", "Outer Array (Taguchi)", OptionKind::Enum, "L4", 0.0, 0.0, false, {"L4", "L8", "L9", "L12", "L18"}, ""},
            {"n_control", "Control Factors", OptionKind::Int, 4, 1.0, 11.0, true, {}, ""},
            {"n_noise", "Noise Factors", OptionKind::Int, 2, 1.0, 11.0, true, {}, ""},
            {"control_names", "Control Factor Names", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"noise_names", "Noise Factor Names", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"randomize", "Randomize Run Order", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
        };
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        const std::string inner = req.option_str("inner_array", "L8");
        const std::string outer = req.option_str("outer_array", "L4");
        const int kc = std::clamp(req.option_int("n_control", 4), 1, 11);
        const int kn = std::clamp(req.option_int("n_noise", 2), 1, 11);
        const auto cnames = parse_str_list(req.option_str("control_names", ""));
        const auto nnames = parse_str_list(req.option_str("noise_names", ""));
        const bool rnd = req.option_bool("randomize", false);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        DesignMatrix dm = generate_inner_outer(inner, outer, kc, kn, rnd, seed, cnames, nnames);
        const DesignEvaluation ev = evaluate_design(dm, 1);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 9. Variance Component Designs ----
class VarCompProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"structure", "Design Structure", OptionKind::Enum, "nested", 0.0, 0.0, false, {"nested", "staggered", "crossed"}, ""},
            {"levels", "Levels per Stage", OptionKind::String, "4,3,2", 0.0, 0.0, false, {}, ""},
            {"replicates", "Replicates per Cell", OptionKind::Int, 2, 1.0, 20.0, true, {}, ""},
            {"factor_names", "Stage/Factor Names", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"randomize", "Randomize Run Order", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
        };
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        const std::string st = req.option_str("structure", "nested");
        std::vector<int> levels = parse_int_list(req.option_str("levels", "4,3,2"));
        if (levels.empty()) levels = {4, 3, 2};
        const int reps = std::clamp(req.option_int("replicates", 2), 1, 20);
        const bool rnd = req.option_bool("randomize", false);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        const auto names = parse_factor_names(req, static_cast<int>(levels.size()), "factor_names", "Stage");
        DesignMatrix dm = generate_variance_component(st, levels, reps, rnd, seed, names);
        const DesignEvaluation ev = evaluate_design(dm, 1);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 10. Process + Mixture Factors ----
class ProcessMixtureProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"n_components", "Mixture Components", OptionKind::Int, 3, 2.0, 6.0, true, {}, ""},
            {"degree", "Mixture Lattice Degree", OptionKind::Int, 2, 1.0, 3.0, true, {}, ""},
            {"n_process", "Process Factors", OptionKind::Int, 2, 1.0, 4.0, true, {}, ""},
            {"randomize", "Randomize Run Order", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
        };
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        const int q = std::clamp(req.option_int("n_components", 3), 2, 6);
        const int deg = std::clamp(req.option_int("degree", 2), 1, 3);
        const int kp = std::clamp(req.option_int("n_process", 2), 1, 4);
        const bool rnd = req.option_bool("randomize", false);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        DesignMatrix dm = generate_process_mixture(q, deg, kp, rnd, seed);
        const DesignEvaluation ev = evaluate_design(dm, 1);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 11. Quantitative + Categorical Factors ----
class QuantCatProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"n_quant", "Quantitative Factors", OptionKind::Int, 2, 1.0, 5.0, true, {}, ""},
            {"quant_levels", "Levels per Quantitative Factor", OptionKind::Int, 2, 2.0, 3.0, true, {}, ""},
            {"cat_levels", "Categorical Level Names", OptionKind::String, "TypeA,TypeB", 0.0, 0.0, false, {}, ""},
            {"replicates", "Replicates", OptionKind::Int, 1, 1.0, 10.0, true, {}, ""},
            {"randomize", "Randomize Run Order", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
        };
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        const int kq = std::clamp(req.option_int("n_quant", 2), 1, 5);
        const int ql = std::clamp(req.option_int("quant_levels", 2), 2, 3);
        std::vector<std::string> clvls = parse_str_list(req.option_str("cat_levels", "TypeA,TypeB"));
        if (clvls.size() < 2) clvls = {"TypeA", "TypeB"};
        const int reps = std::clamp(req.option_int("replicates", 1), 1, 10);
        const bool rnd = req.option_bool("randomize", false);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        DesignMatrix dm = generate_quant_cat(kq, ql, {"Category"}, {clvls}, reps, rnd, seed);
        const DesignEvaluation ev = evaluate_design(dm, 2);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 12. Computer-Generated / Alias-Optimal / Optimize Design ----
class OptimalDesignProc : public DesignProcBase {
public:
    OptimalDesignProc(ProcedureMetadata meta, std::string default_criterion, int default_model_order = 2)
        : DesignProcBase(std::move(meta)),
          default_criterion_(std::move(default_criterion)),
          default_model_order_(default_model_order) {}

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"criterion", "Optimality Criterion", OptionKind::Enum, default_criterion_, 0.0, 0.0, false,
             {"D", "alias", "A", "I", "G"}, "Optimality criterion for Fedorov exchange."},
            {"n_factors", "Number of Factors", OptionKind::Int, 4, 2.0, 12.0, true, {}, ""},
            {"n_runs", "Target Run Count (N)", OptionKind::Int, 14, 3.0, 120.0, true, {}, ""},
            {"model_order", "Model Order", OptionKind::Enum, default_model_order_ == 1 ? "main" : (default_model_order_ == 3 ? "quadratic" : "2fi"),
             0.0, 0.0, false, {"main", "2fi", "quadratic"}, ""},
            {"levels_per_factor", "Candidate Levels", OptionKind::Int, 3, 2.0, 3.0, true, {}, ""},
            {"is_mixture", "Mixture Space", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"n_tries", "Random Restarts", OptionKind::Int, 8, 1.0, 30.0, true, {}, ""},
            {"alias_weight", "Alias Tradeoff Weight", OptionKind::Double, 0.5, 0.0, 1.0, true, {}, ""},
            {"factor_names", "Factor Names", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
        };
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        // For DOEOPTIMIZE: if user supplied Y & Factors columns, run response optimization
        if (meta_.id == "DOEOPTIMIZE" && !req.input_str("Y").empty() && !req.input_str("Factors").empty()) {
            return run_doe_multiresponse(databook, req, job);
        }
        job.report_progress(0.15, "Running optimal design exchange search");
        OptimalOptions oo;
        oo.criterion = req.option_str("criterion", default_criterion_);
        oo.k = std::clamp(req.option_int("n_factors", 4), 2, 12);
        oo.model_order = parse_model_order(req, default_model_order_, "model_order");
        oo.n_runs = std::clamp(req.option_int("n_runs", 14), 3, 120);
        oo.levels_per_factor = std::clamp(req.option_int("levels_per_factor", 3), 2, 3);
        oo.is_mixture = req.option_bool("is_mixture", false);
        oo.n_tries = std::clamp(req.option_int("n_tries", 8), 1, 30);
        oo.alias_weight = std::clamp(req.option_double("alias_weight", 0.5), 0.0, 1.0);
        oo.seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        oo.factor_names = parse_factor_names(req, oo.k);
        apply_bounds(req, oo.k, oo.low_vals, oo.high_vals);

        DesignMatrix dm = generate_optimal_design(oo);
        const DesignEvaluation ev = evaluate_design(dm, oo.model_order);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }

private:
    std::string default_criterion_;
    int default_model_order_;
};

// ---- 13. DOEWIZARD Dispatcher ----
class DoeWizardProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        auto opts = common_design_options(4, true);
        opts.push_back({"design_type", "Wizard Design Class", OptionKind::Enum, "screening", 0.0, 0.0, false,
                        {"screening", "dsd", "plackett_burman", "rsm_ccd", "rsm_bbd", "mixture_lattice",
                         "mixture_centroid", "multilevel", "single_cat", "multi_cat", "inner_outer",
                         "varcomp", "process_mixture", "quant_cat", "d_optimal", "alias_optimal"}, ""});
        return opts;
    }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        (void)databook;
        const std::string dt = lower_copy(req.option_str("design_type", "screening"));
        const int k = std::clamp(req.option_int("n_factors", 4), 2, 23);
        const bool rnd = req.option_bool("randomize", false);
        const uint32_t seed = static_cast<uint32_t>(std::max(0, req.option_int("seed", 42)));
        const int cp = std::clamp(req.option_int("center_points", 0), 0, 30);
        const auto names = parse_factor_names(req, k);

        DesignMatrix dm;
        if (dt == "dsd") {
            dm = generate_dsd(std::max(4, k), cp, rnd, seed, names);
        } else if (dt == "plackett_burman") {
            dm = generate_plackett_burman(k, cp, rnd, seed, names);
        } else if (dt == "rsm_ccd" || dt == "ccd") {
            RsmOptions ro; ro.k = k; ro.center_points = std::max(3, cp); ro.randomize = rnd; ro.seed = seed; ro.factor_names = names;
            dm = generate_ccd(ro);
        } else if (dt == "rsm_bbd" || dt == "bbd") {
            RsmOptions ro; ro.kind = "bbd"; ro.k = std::max(3, k); ro.center_points = std::max(3, cp); ro.randomize = rnd; ro.seed = seed; ro.factor_names = names;
            dm = generate_bbd(ro);
        } else if (dt == "mixture_lattice" || dt == "mixture") {
            MixtureOptions mo; mo.q = k; mo.randomize = rnd; mo.seed = seed; mo.factor_names = names;
            dm = generate_mixture(mo);
        } else if (dt == "mixture_centroid") {
            MixtureOptions mo; mo.kind = "simplex_centroid"; mo.q = k; mo.randomize = rnd; mo.seed = seed; mo.factor_names = names;
            dm = generate_mixture(mo);
        } else if (dt == "multilevel") {
            std::vector<int> lvls(static_cast<size_t>(std::min(k, 4)), 3);
            dm = generate_multilevel_factorial(lvls, 1, 1, rnd, seed, names);
        } else if (dt == "single_cat") {
            dm = generate_single_categorical(names[0], {"L1", "L2", "L3"}, 3, 1, rnd, seed);
        } else if (dt == "multi_cat") {
            dm = generate_multi_categorical({"A", "B"}, {{"A1", "A2"}, {"B1", "B2", "B3"}}, 1, 1, rnd, seed);
        } else if (dt == "inner_outer") {
            dm = generate_inner_outer("L8", "L4", std::min(k, 4), 2, rnd, seed);
        } else if (dt == "varcomp") {
            dm = generate_variance_component("nested", {4, 3, 2}, 2, rnd, seed);
        } else if (dt == "process_mixture") {
            dm = generate_process_mixture(3, 2, 2, rnd, seed);
        } else if (dt == "quant_cat") {
            dm = generate_quant_cat(2, 2, {"Category"}, {{"TypeA", "TypeB"}}, 1, rnd, seed);
        } else if (dt == "d_optimal") {
            OptimalOptions oo; oo.criterion = "D"; oo.k = k; oo.n_runs = k * 3 + 2; oo.seed = seed; oo.factor_names = names;
            dm = generate_optimal_design(oo);
        } else if (dt == "alias_optimal") {
            OptimalOptions oo; oo.criterion = "alias"; oo.k = k; oo.model_order = 1; oo.n_runs = k * 2 + 4; oo.seed = seed; oo.factor_names = names;
            dm = generate_optimal_design(oo);
        } else {
            FactorialOptions fo; fo.k = k; fo.p = (k >= 5 ? 1 : 0); fo.center_points = cp; fo.randomize = rnd; fo.seed = seed; fo.factor_names = names;
            dm = generate_factorial_2level(fo);
        }
        const DesignEvaluation ev = evaluate_design(dm, parse_model_order(req, dm.default_model_order, "model_order"));
        job.report_progress(1.0, "Completed DOEWIZARD");
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
};

// ---- 14. Analysis Procedures: DOEFIT, DOEMULTRESPONSE, DOEAUGMENT, SCREENINGSELECT ----
class DoeFitProc : public IProcedure {
public:
    [[nodiscard]] ProcedureMetadata metadata() const override {
        return make_meta("DOEFIT", "Analyze Design (DOEFIT)", "DOE/Analyze Design",
                         "Fits linear, 2FI, or quadratic DOE models with ANOVA, Lack-of-Fit, Pareto effects, and residual diagnostics.",
                         "Design of Experiments.md", {"doe", "anova", "pareto", "regression"});
    }
    [[nodiscard]] std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Response Column", InputKind::NumericColumn, true, "Response variable column.", ""},
            {"Factors", "Factor Columns", InputKind::AnyColumnList, true, "Numeric or categorical factor columns.", ""}
        };
    }
    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"model_order", "Model Order", OptionKind::Enum, "2fi", 0.0, 0.0, false, {"main", "2fi", "quadratic"}, ""},
            {"code_factors", "Code Numeric Factors [-1, +1]", OptionKind::Bool, true, 0.0, 0.0, false, {}, ""},
            {"is_mixture", "Mixture Model (Scheffe)", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, ""}
        };
    }
    [[nodiscard]] std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"model_summary", "Model Summary", OutputKind::Table, true, {}},
            {"anova", "ANOVA Table", OutputKind::Table, true, {}},
            {"coefficients", "Estimated Effects & Coefficients", OutputKind::Table, true, {}},
            {"residuals_table", "Residuals Diagnostics", OutputKind::Table, true, {}},
            {"pareto_effects", "Standardized Pareto Chart", OutputKind::Plot, true, {}},
            {"normal_prob_effects", "Normal Probability Plot of Effects", OutputKind::Plot, true, {}},
            {"residuals_vs_fitted", "Residuals vs Fitted", OutputKind::Plot, true, {}},
            {"observed_vs_predicted", "Observed vs Predicted", OutputKind::Plot, true, {}},
            {"normal_prob_residuals", "Normal Probability Plot of Residuals", OutputKind::Plot, true, {}},
            {"main_effects", "Main Effects Plot", OutputKind::Plot, true, {}}
        };
    }
    [[nodiscard]] std::vector<SaveItemSpec> save_items() const override {
        return {
            {"Fitted", "Fitted Values", "Fitted", ""},
            {"Residuals", "Residuals", "Residuals", ""},
            {"StudentizedResiduals", "Studentized Residuals", "StudentizedResiduals", ""},
            {"Leverage", "Leverage", "Leverage", ""},
            {"CooksD", "Cook's Distance", "CooksD", ""}
        };
    }
    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        return run_doe_fit(databook, req, job);
    }
};

class DoeMultiResponseProc : public IProcedure {
public:
    [[nodiscard]] ProcedureMetadata metadata() const override {
        return make_meta("DOEMULTRESPONSE", "Multiple Response Optimization", "DOE/Optimize Multiple Responses",
                         "Derringer-Suich composite desirability optimization across multiple DOE responses.",
                         "DOE - Multiple Response Optimization.md", {"doe", "desirability", "optimization"});
    }
    [[nodiscard]] std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Y", "Response Columns", InputKind::NumericColumnList, true, "One or more numeric response columns.", ""},
            {"Factors", "Factor Columns", InputKind::NumericColumnList, true, "Numeric design factor columns.", ""}
        };
    }
    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"model_order", "Model Order", OptionKind::Enum, "2fi", 0.0, 0.0, false, {"main", "2fi", "quadratic"}, ""},
            {"goal", "Goal(s)", OptionKind::String, "maximize", 0.0, 0.0, false, {}, "Comma-separated: maximize, minimize, target, range."},
            {"low", "Low Bound(s)", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"target", "Target(s)", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"high", "High Bound(s)", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"weight", "Shape Weight(s)", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"importance", "Importance(s)", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"is_mixture", "Mixture Space", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"search_samples", "Search Samples", OptionKind::Int, 600, 100.0, 5000.0, true, {}, ""},
            {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
        };
    }
    [[nodiscard]] std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"desirability_goals", "Response Goals", OutputKind::Table, true, {}},
            {"optimal_solution", "Optimal Solution", OutputKind::Table, true, {}},
            {"top_solutions", "Top Solutions", OutputKind::Table, true, {}},
            {"desirability_bars", "Desirability Bar Chart", OutputKind::Plot, true, {}},
            {"desirability_contour", "Desirability Surface", OutputKind::Plot, true, {}}
        };
    }
    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        return run_doe_multiresponse(databook, req, job);
    }
};

class DoeAugmentProc : public IProcedure {
public:
    [[nodiscard]] ProcedureMetadata metadata() const override {
        return make_meta("DOEAUGMENT", "Augment Design", "DOE/Augment Design",
                         "Augments an existing design with fold-over, axial/star, center points, replicates, or D-optimal runs.",
                         "DOE - Augment Design.md", {"doe", "augment", "foldover", "axial"});
    }
    [[nodiscard]] std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Factors", "Existing Factor Columns", InputKind::AnyColumnList, false, "Optional existing design columns.", ""}
        };
    }
    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"augment_type", "Augmentation Type", OptionKind::Enum, "foldover", 0.0, 0.0, false,
             {"foldover", "single_factor_foldover", "axial", "center", "replicate", "optimal"}, ""},
            {"alpha_type", "Axial Distance Type", OptionKind::Enum, "rotatable", 0.0, 0.0, false,
             {"rotatable", "face", "spherical", "custom"}, ""},
            {"alpha", "Custom Alpha", OptionKind::Double, 1.5, 0.1, 5.0, true, {}, ""},
            {"center_points", "Center Points to Add", OptionKind::Int, 4, 1.0, 50.0, true, {}, ""},
            {"foldover_factor", "Factor Index to Preserve (Single Fold-Over)", OptionKind::Int, 0, 0.0, 20.0, true, {}, ""},
            {"n_add", "Optimal Runs to Add", OptionKind::Int, 4, 1.0, 50.0, true, {}, ""},
            {"n_factors", "Fallback Factors (if no columns)", OptionKind::Int, 4, 2.0, 10.0, true, {}, ""},
            {"model_order", "Evaluation Model Order", OptionKind::Enum, "2fi", 0.0, 0.0, false, {"main", "2fi", "quadratic"}, ""},
            {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
        };
    }
    [[nodiscard]] std::vector<OutputPaneSpec> outputs() const override {
        auto outs = common_design_outputs();
        outs.push_back({"augment_comparison", "Before vs After Comparison", OutputKind::Table, true, {}});
        return outs;
    }
    [[nodiscard]] std::vector<SaveItemSpec> save_items() const override { return design_save_items(); }
    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        return run_doe_augment(databook, req, job);
    }
};

class ScreeningSelectProc : public IProcedure {
public:
    [[nodiscard]] ProcedureMetadata metadata() const override {
        return make_meta("SCREENINGSELECT", "Screening Design Selection", "DOE/Screening Design Selection",
                         "Catalog of recommended screening designs ranked by factor count, run budget, and resolution.",
                         "Screening Design Selection.md", {"doe", "screening", "catalog"});
    }
    [[nodiscard]] std::vector<InputFieldSpec> inputs() const override { return {}; }
    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"n_factors", "Number of Factors (k)", OptionKind::Int, 5, 2.0, 23.0, true, {}, ""},
            {"max_runs", "Maximum Run Budget", OptionKind::Int, 32, 4.0, 256.0, true, {}, ""}
        };
    }
    [[nodiscard]] std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"screening_catalog", "Recommended Screening Designs", OutputKind::Table, true, {}},
            {"screening_runs_chart", "Run Count Comparison", OutputKind::Plot, true, {}}
        };
    }
    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        return run_screening_select(databook, req, job);
    }
};

}  // namespace

void register_all_doe_procedures(st::engine::ProcedureRegistry& registry) {
    // Analysis, Augmentation, Optimization & Catalog
    registry.register_procedure(std::make_shared<DoeFitProc>());
    registry.register_procedure(std::make_shared<DoeMultiResponseProc>());
    registry.register_procedure(std::make_shared<DoeAugmentProc>());
    registry.register_procedure(std::make_shared<ScreeningSelectProc>());

    // Core Design Generators & Legacy/Wizard Procedures
    registry.register_procedure(std::make_shared<ScreeningDesignProc>(make_meta(
        "DOECREATE", "Create Design of Experiments", "DOE/Create Design",
        "Creates full 2^k, fractional 2^(k-p), Plackett-Burman, or definitive screening designs.",
        "Design of Experiments.md", {"doe", "create", "factorial"})));

    registry.register_procedure(std::make_shared<DoeWizardProc>(make_meta(
        "DOEWIZARD", "Design of Experiments Wizard", "DOE/DOE Wizard",
        "Guided DOE wizard supporting screening, RSM, mixture, categorical, Taguchi, and optimal designs.",
        "Design of Experiments Wizard.md", {"doe", "wizard"})));

    registry.register_procedure(std::make_shared<OptimalDesignProc>(make_meta(
        "DOEOPTIMIZE", "Optimize Design", "DOE/Optimize Design",
        "Generates D/A/I/G/Alias-optimal experimental designs via Fedorov exchange (or optimizes responses when Y is provided).",
        "DOE - Optimize Design.md", {"doe", "optimize", "d-optimal"}), "D", 2));

    // Legacy DOE_* family
    registry.register_procedure(std::make_shared<ScreeningDesignProc>(make_meta(
        "DOE_SCREENING", "Screening Designs", "DOE/Experimental Design Procedures/Screening Designs",
        "Full 2^k, fractional 2^(k-p), Plackett-Burman, and definitive screening designs.",
        "DOE - Screening Designs.md", {"doe", "screening", "plackett-burman"})));

    registry.register_procedure(std::make_shared<RsmProc>(make_meta(
        "DOE_RSM", "Response Surface Designs", "DOE/Experimental Design Procedures/Response Surface Designs",
        "Central Composite (CCD) and Box-Behnken (BBD) quadratic response surface designs.",
        "DOE - Response Surface Designs.md", {"doe", "rsm", "ccd", "box-behnken"})));

    registry.register_procedure(std::make_shared<MixtureProc>(make_meta(
        "DOE_MIXTURE", "Mixture Designs", "DOE/Experimental Design Procedures/Mixture Designs",
        "Simplex-Lattice and Simplex-Centroid mixture designs with optional constraints.",
        "DOE - Mixture Designs.md", {"doe", "mixture", "simplex"})));

    registry.register_procedure(std::make_shared<MultilevelProc>(make_meta(
        "DOE_MULTILEVEL", "Multilevel Factorial Designs", "DOE/Experimental Design Procedures/Multilevel Factorial Designs",
        "Mixed-level full factorial designs L1 x L2 x ... x Lk.",
        "DOE - Multilevel Factorial Designs.md", {"doe", "multilevel", "factorial"})));

    registry.register_procedure(std::make_shared<SingleCatProc>(make_meta(
        "DOE_SINGLECAT", "Single Factor Categorical Designs", "DOE/Experimental Design Procedures/Single Factor Categorical",
        "Completely randomized (CRD) and randomized complete block (RCBD) single-factor designs.",
        "DOE - Single Factor Categorical Designs.md", {"doe", "categorical", "crd", "rcbd"})));

    registry.register_procedure(std::make_shared<MultiCatProc>(make_meta(
        "DOE_MULTICAT", "Multi-Factor Categorical Designs", "DOE/Experimental Design Procedures/Multi-Factor Categorical",
        "Crossed factorial designs for multiple categorical factors.",
        "DOE - Multi-Factor Categorical Designs.md", {"doe", "categorical", "factorial"})));

    registry.register_procedure(std::make_shared<InnerOuterProc>(make_meta(
        "DOE_INNEROUTER", "Inner-Outer Arrays", "DOE/Experimental Design Procedures/Inner-Outer Arrays",
        "Taguchi crossed inner (control) x outer (noise) orthogonal arrays (L4, L8, L9, L12, L18).",
        "DOE - Inner-Outer Arrays.md", {"doe", "taguchi", "inner-outer", "robust"})));

    registry.register_procedure(std::make_shared<VarCompProc>(make_meta(
        "DOE_VARCOMP", "Variance Component Designs", "DOE/Experimental Design Procedures/Variance Component Designs",
        "Balanced nested, staggered nested, and crossed variance component sampling designs.",
        "DOE - Variance Component Designs.md", {"doe", "variance-component", "nested"})));

    // DOEWIZ_* family (14 exact IDs)
    registry.register_procedure(std::make_shared<OptimalDesignProc>(make_meta(
        "DOEWIZ_ALIAS_OPTIMAL_DESIGNS", "DOE Wizard — Alias-Optimal Designs", "DOE/Wizard/Alias-Optimal Designs",
        "Jones-Nachtsheim alias-optimal designs balancing D-efficiency and minimal aliasing to 2FI.",
        "DOE Wizard - Alias-Optimal Designs.md", {"doe", "wizard", "alias-optimal"}), "alias", 1));

    registry.register_procedure(std::make_shared<OptimalDesignProc>(make_meta(
        "DOEWIZ_COMPUTER_GENERATED_DESIGNS", "DOE Wizard — Computer Generated Designs", "DOE/Wizard/Computer Generated Designs",
        "Computer-generated D-, A-, I-, or G-optimal designs via Fedorov coordinate exchange.",
        "DOE Wizard - Computer Generated Designs.md", {"doe", "wizard", "d-optimal"}), "D", 2));

    registry.register_procedure(std::make_shared<DsdProc>(make_meta(
        "DOEWIZ_DEFINITIVE_SCREENING_DESIGNS", "DOE Wizard — Definitive Screening Designs", "DOE/Wizard/Definitive Screening Designs",
        "Conference-matrix Definitive Screening Designs (DSD) with main effects orthogonal to 2FI and quadratics.",
        "DOE Wizard - Definitive Screening Designs.md", {"doe", "wizard", "dsd"})));

    registry.register_procedure(std::make_shared<InnerOuterProc>(make_meta(
        "DOEWIZ_INNER_OUTER_ARRAYS", "DOE Wizard — Inner-Outer Arrays", "DOE/Wizard/Inner-Outer Arrays",
        "Taguchi inner-outer orthogonal arrays for robust parameter experimentation.",
        "DOE Wizard - Inner-Outer Arrays.md", {"doe", "wizard", "inner-outer", "taguchi"})));

    registry.register_procedure(std::make_shared<MixtureProc>(make_meta(
        "DOEWIZ_MIXTURE_DESIGNS", "DOE Wizard — Mixture Designs", "DOE/Wizard/Mixture Designs",
        "Simplex-Lattice and Simplex-Centroid mixture designs.",
        "DOE Wizard - Mixture Designs.md", {"doe", "wizard", "mixture"})));

    registry.register_procedure(std::make_shared<MultilevelProc>(make_meta(
        "DOEWIZ_MULTILEVEL_FACTORIAL_DESIGNS", "DOE Wizard — Multilevel Factorial Designs", "DOE/Wizard/Multilevel Factorial Designs",
        "Mixed-level full factorial experimental designs.",
        "DOE Wizard - Multilevel Factorial Designs.md", {"doe", "wizard", "multilevel"})));

    registry.register_procedure(std::make_shared<MultiCatProc>(make_meta(
        "DOEWIZ_MULTI_FACTOR_CATEGORICAL_DESIGNS", "DOE Wizard — Multi-Factor Categorical Designs", "DOE/Wizard/Multi-Factor Categorical Designs",
        "Multi-factor categorical crossed designs.",
        "DOE Wizard - Multi-Factor Categorical Designs.md", {"doe", "wizard", "categorical"})));

    registry.register_procedure(std::make_shared<ProcessMixtureProc>(make_meta(
        "DOEWIZ_PROCESS_AND_MIXTURE_FACTORS", "DOE Wizard — Process and Mixture Factors", "DOE/Wizard/Process and Mixture Factors",
        "Combined designs crossing mixture simplex components with factorial process variables.",
        "DOE Wizard - Process and Mixture Factors.md", {"doe", "wizard", "mixture", "process"})));

    registry.register_procedure(std::make_shared<QuantCatProc>(make_meta(
        "DOEWIZ_QUANTITATIVE_AND_CATEGORICAL_FACTORS", "DOE Wizard — Quantitative and Categorical Factors", "DOE/Wizard/Quantitative and Categorical Factors",
        "Combined experimental designs with both quantitative and categorical factors.",
        "DOE Wizard - Quantitative and Categorical Factors.md", {"doe", "wizard", "quantitative", "categorical"})));

    registry.register_procedure(std::make_shared<RsmProc>(make_meta(
        "DOEWIZ_RESPONSE_SURFACE_DESIGNS", "DOE Wizard — Response Surface Designs", "DOE/Wizard/Response Surface Designs",
        "Central Composite (CCD) and Box-Behnken (BBD) response surface designs.",
        "DOE Wizard - Response Surface Designs.md", {"doe", "wizard", "rsm"})));

    registry.register_procedure(std::make_shared<InnerOuterProc>(make_meta(
        "DOEWIZ_ROBUST_PARAMETER_DESIGNS", "DOE Wizard — Robust Parameter Designs", "DOE/Wizard/Robust Parameter Designs",
        "Taguchi robust parameter designs minimizing sensitivity to noise factors.",
        "DOE Wizard - Robust Parameter Designs.md", {"doe", "wizard", "robust", "taguchi"})));

    registry.register_procedure(std::make_shared<ScreeningDesignProc>(make_meta(
        "DOEWIZ_SCREENING_DESIGNS", "DOE Wizard — Screening Designs", "DOE/Wizard/Screening Designs",
        "Full, fractional factorial, Plackett-Burman, and definitive screening designs.",
        "DOE Wizard - Screening Designs.md", {"doe", "wizard", "screening"})));

    registry.register_procedure(std::make_shared<SingleCatProc>(make_meta(
        "DOEWIZ_SINGLE_FACTOR_CATEGORICAL_DESIGNS", "DOE Wizard — Single Factor Categorical Designs", "DOE/Wizard/Single Factor Categorical Designs",
        "Single-factor CRD and RCBD categorical designs.",
        "DOE Wizard - Single Factor Categorical Designs.md", {"doe", "wizard", "categorical"})));

    registry.register_procedure(std::make_shared<VarCompProc>(make_meta(
        "DOEWIZ_VARIANCE_COMPONENT_DESIGNS", "DOE Wizard — Variance Component Designs", "DOE/Wizard/Variance Component Designs",
        "Nested, staggered nested, and crossed variance component designs.",
        "DOE Wizard - Variance Component Designs.md", {"doe", "wizard", "variance-component"})));
}

}  // namespace st::proc::doe
