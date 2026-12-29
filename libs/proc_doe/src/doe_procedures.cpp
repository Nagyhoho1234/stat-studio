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

// Factor limits by position; blank entries keep the coded default of -1 / +1.
void apply_bounds(const OptionReader& o, int k, std::vector<double>& lo, std::vector<double>& hi) {
    lo.assign(static_cast<size_t>(k), -1.0);
    hi.assign(static_cast<size_t>(k), 1.0);
    const auto read = [&](const std::string& key, const std::string& what, std::vector<double>& dst) {
        const auto vals = parse_positional_list(o.get_str(key), what);
        if (static_cast<int>(vals.size()) > k) {
            fail(what + ": " + std::to_string(vals.size()) + " values for " + std::to_string(k) + " factor(s).");
        }
        for (size_t j = 0; j < vals.size(); ++j) dst[j] = vals[j].value_or(dst[j]);
    };
    read("low_vals", "Low factor bounds", lo);
    read("high_vals", "High factor bounds", hi);
    for (size_t j = 0; j < lo.size(); ++j) {
        if (!(lo[j] < hi[j])) {
            fail("Factor " + std::to_string(j + 1) + ": the low bound (" + fmt_double(lo[j], 6) +
                 ") must be below the high bound (" + fmt_double(hi[j], 6) + ").");
        }
    }
}

OptionSpec& find_option(std::vector<OptionSpec>& opts, const std::string& key) {
    return *std::find_if(opts.begin(), opts.end(), [&](const OptionSpec& o) { return o.key == key; });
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
    [[nodiscard]] std::vector<OutputPaneSpec> outputs() const override { return common_design_outputs(); }
    [[nodiscard]] std::vector<SaveItemSpec> save_items() const override { return design_save_items(); }

    Result<ProcedureOutput> run(const DataBook& databook, const ProcedureRequest& req, JobContext& job) const override {
        return guard_run([&]() -> Result<ProcedureOutput> {
            job.report_progress(0.1, "Generating design");
            return generate(databook, OptionReader(options(), req), job);
        });
    }

protected:
    virtual Result<ProcedureOutput> generate(const DataBook& databook, const OptionReader& o, JobContext& job) const = 0;

    // Evaluate with the requested model order ("auto" = the order the design was built for)
    [[nodiscard]] ProcedureOutput finish(const DesignMatrix& dm, int order, JobContext& job) const {
        check_cancel(&job);
        const DesignEvaluation ev = evaluate_design(dm, order > 0 ? order : dm.default_model_order);
        job.report_progress(1.0, "Completed " + meta_.id);
        return build_design_output(meta_.id, meta_.display_name, dm, ev);
    }
    [[nodiscard]] ProcedureOutput finish(const DesignMatrix& dm, const OptionReader& o, JobContext& job) const {
        return finish(dm, model_order_from(o.get_enum("model_order")), job);
    }

    ProcedureMetadata meta_;
};

FactorialOptions read_two_level(const OptionReader& o) {
    FactorialOptions fo;
    fo.k = o.get_int("n_factors");
    fo.center_points = o.get_int("center_points");
    fo.replicates = o.get_int("replicates");
    fo.blocks = o.get_int("blocks");
    fo.randomize = o.get_bool("randomize");
    fo.seed = o.seed();
    fo.factor_names = parse_factor_names(o.request(), fo.k);
    apply_bounds(o, fo.k, fo.low_vals, fo.high_vals);
    return fo;
}

// ---- 1. Screening / 2-Level Factorial (DOECREATE, DOE_SCREENING, DOEWIZ_SCREENING_DESIGNS) ----
class ScreeningDesignProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        CommonOptionSet set;
        set.default_factors = 4;
        set.bounds = true;
        auto opts = common_design_options(set);
        opts.push_back({"design_type", "Screening Design Type", OptionKind::Enum, "factorial", 0.0, 0.0, false,
                        {"factorial", "full_factorial", "fractional", "plackett_burman", "dsd"},
                        "Type of screening design."});
        opts.push_back({"fraction_p", "Fraction Power (p in 2^(k-p))", OptionKind::Int, 0, 0.0, 18.0, true, {},
                        "Number of generators p of a 2^(k-p) fraction. With type 'fractional', 0 picks the smallest fraction of resolution IV or higher."});
        return opts;
    }

protected:
    Result<ProcedureOutput> generate(const DataBook&, const OptionReader& o, JobContext& job) const override {
        const std::string dt = o.get_enum("design_type");
        const int p = o.get_int("fraction_p");
        FactorialOptions fo = read_two_level(o);
        if (p > 0 && dt != "factorial" && dt != "fractional") {
            fail("fraction_p does not apply to design type '" + dt + "'.");
        }
        if (dt == "plackett_burman") return finish(generate_plackett_burman(fo), o, job);
        if (dt == "dsd") return finish(generate_dsd(fo), o, job);
        fo.p = p;
        if (dt == "fractional" && p == 0) {
            fo.p = recommended_fraction_power(fo.k);
            if (fo.p == 0) fail("A fractional factorial needs at least 3 factors.");
        }
        return finish(generate_factorial_2level(fo), o, job);
    }
};

// ---- 2. Definitive Screening Design (DOEWIZ_DEFINITIVE_SCREENING_DESIGNS) ----
class DsdProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        CommonOptionSet set;
        set.default_factors = 6;
        set.min_factors = 3.0;
        set.max_factors = 24.0;
        set.bounds = true;
        return common_design_options(set);
    }

protected:
    Result<ProcedureOutput> generate(const DataBook&, const OptionReader& o, JobContext& job) const override {
        return finish(generate_dsd(read_two_level(o)), o, job);
    }
};

// ---- 3. Response Surface Designs (DOE_RSM, DOEWIZ_RESPONSE_SURFACE_DESIGNS) ----
class RsmProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        CommonOptionSet set;
        set.max_factors = 10.0;
        set.center_points = 4;
        set.bounds = true;
        auto opts = common_design_options(set);
        opts.push_back({"design_type", "RSM Design Type", OptionKind::Enum, "ccd", 0.0, 0.0, false,
                        {"ccd", "bbd"}, "Central Composite (CCD, 2-10 factors) or Box-Behnken (BBD, 3-7 factors)."});
        opts.push_back({"alpha_type", "Axial Distance Type", OptionKind::Enum, "rotatable", 0.0, 0.0, false,
                        {"rotatable", "face", "spherical", "custom"}, "CCD axial star distance."});
        opts.push_back({"custom_alpha", "Custom Alpha", OptionKind::Double, 1.5, 0.1, 5.0, true, {},
                        "Axial distance when alpha_type is custom."});
        return opts;
    }

protected:
    Result<ProcedureOutput> generate(const DataBook&, const OptionReader& o, JobContext& job) const override {
        RsmOptions ro;
        ro.kind = o.get_enum("design_type");
        ro.k = o.get_int("n_factors");
        ro.alpha_type = o.get_enum("alpha_type");
        ro.custom_alpha = o.get_double("custom_alpha");
        ro.center_points = o.get_int("center_points");
        ro.replicates = o.get_int("replicates");
        ro.blocks = o.get_int("blocks");
        ro.randomize = o.get_bool("randomize");
        ro.seed = o.seed();
        ro.factor_names = parse_factor_names(o.request(), ro.k);
        apply_bounds(o, ro.k, ro.low_vals, ro.high_vals);
        return finish(ro.kind == "bbd" ? generate_bbd(ro) : generate_ccd(ro), o, job);
    }
};

// ---- 4. Mixture Designs (DOE_MIXTURE, DOEWIZ_MIXTURE_DESIGNS) ----
class MixtureProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        CommonOptionSet set;
        set.max_factors = 10.0;
        set.blocks = false;
        set.model_orders = {"auto", "main", "2fi", "special_cubic"};
        auto opts = common_design_options(set);
        find_option(opts, "center_points").description = "Extra centroid blends to add.";
        opts.push_back({"design_type", "Mixture Design Type", OptionKind::Enum, "simplex_lattice", 0.0, 0.0, false,
                        {"simplex_lattice", "simplex_centroid"}, "Simplex-Lattice or Simplex-Centroid."});
        opts.push_back({"degree", "Lattice Degree (m)", OptionKind::Int, 2, 1.0, 4.0, true, {}, "Degree for Simplex-Lattice {q, m}."});
        opts.push_back({"augment_axial", "Augment Axial Blends", OptionKind::Bool, false, 0.0, 0.0, false, {}, "Add interior axial check blends."});
        opts.push_back({"include_centroid", "Include Centroid", OptionKind::Bool, true, 0.0, 0.0, false, {}, "Include overall centroid."});
        opts.push_back({"lower_bounds", "Lower Bounds", OptionKind::String, "", 0.0, 0.0, false, {}, "Optional comma-separated lower bounds; they must add up to less than 1."});
        return opts;
    }

protected:
    Result<ProcedureOutput> generate(const DataBook&, const OptionReader& o, JobContext& job) const override {
        MixtureOptions mo;
        mo.kind = o.get_enum("design_type");
        mo.q = o.get_int("n_factors");
        mo.degree = o.get_int("degree");
        mo.augment_axial = o.get_bool("augment_axial");
        mo.include_centroid = o.get_bool("include_centroid");
        mo.center_points = o.get_int("center_points");
        mo.replicates = o.get_int("replicates");
        mo.randomize = o.get_bool("randomize");
        mo.seed = o.seed();
        mo.factor_names = parse_factor_names(o.request(), mo.q, "factor_names", "C");
        for (const auto& b : parse_positional_list(o.get_str("lower_bounds"), "Lower bounds")) {
            mo.lower_bounds.push_back(b.value_or(0.0));
        }
        return finish(generate_mixture(mo), o, job);
    }
};

// Level counts from the "levels" list, or n_factors factors with n_levels levels each
std::vector<int> read_levels(const OptionReader& o) {
    std::vector<int> levels = parse_int_list(o.get_str("levels"), "Levels per factor");
    if (levels.empty()) levels.assign(static_cast<size_t>(o.get_int("n_factors")), o.get_int("n_levels"));
    for (int l : levels) {
        if (l < 2 || l > 100) fail("Levels per factor must be between 2 and 100, got " + std::to_string(l) + ".");
    }
    return levels;
}

// ---- 5. Multilevel Factorial (DOE_MULTILEVEL, DOEWIZ_MULTILEVEL_FACTORIAL_DESIGNS) ----
class MultilevelProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        CommonOptionSet set;
        set.min_factors = 1.0;
        set.max_factors = 12.0;
        auto opts = common_design_options(set);
        opts.push_back({"levels", "Levels per Factor", OptionKind::String, "", 0.0, 0.0, false, {},
                        "Comma-separated level counts, one per factor (e.g. 2,3,3). Overrides the number of factors and uniform levels."});
        opts.push_back({"n_levels", "Uniform Levels", OptionKind::Int, 3, 2.0, 100.0, true, {},
                        "Levels of every factor when the list is empty."});
        return opts;
    }

protected:
    Result<ProcedureOutput> generate(const DataBook&, const OptionReader& o, JobContext& job) const override {
        const std::vector<int> levels = read_levels(o);
        const auto names = parse_factor_names(o.request(), static_cast<int>(levels.size()));
        return finish(generate_multilevel_factorial(levels, o.get_int("replicates"), o.get_int("blocks"),
                                                    o.get_int("center_points"), o.get_bool("randomize"), o.seed(), names),
                      o, job);
    }
};

// ---- 6. Single-Factor Categorical (DOE_SINGLECAT, DOEWIZ_SINGLE_FACTOR_CATEGORICAL_DESIGNS) ----
class SingleCatProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        CommonOptionSet set;
        set.factors = false;
        set.centers = false;
        set.model_order = "";
        auto opts = common_design_options(set);
        auto& reps = find_option(opts, "replicates");
        reps.default_value = 0;
        reps.min_val = 0.0;
        reps.description = "Runs per treatment, or per treatment in every block when blocked. 0 = 3 without blocks, 1 with blocks.";
        find_option(opts, "blocks").description = "Number of complete blocks (1 = completely randomized design).";
        opts.push_back({"n_levels", "Number of Levels", OptionKind::Int, 3, 2.0, 100.0, true, {}, "Used when no level names are given."});
        opts.push_back({"level_names", "Level Names", OptionKind::String, "", 0.0, 0.0, false, {}, "Comma-separated level labels."});
        return opts;
    }

protected:
    Result<ProcedureOutput> generate(const DataBook&, const OptionReader& o, JobContext& job) const override {
        const auto names = parse_factor_names(o.request(), 1, "factor_names", "Treatment");
        std::vector<std::string> lvls = parse_str_list(o.get_str("level_names"));
        if (lvls.empty()) {
            for (int i = 0; i < o.get_int("n_levels"); ++i) lvls.push_back("Level_" + std::to_string(i + 1));
        }
        const int blocks = o.get_int("blocks");
        int reps = o.get_int("replicates");
        if (reps == 0) reps = (blocks > 1) ? 1 : 3;
        return finish(generate_single_categorical(names[0], lvls, reps, blocks, o.get_bool("randomize"), o.seed()), 1, job);
    }
};

// ---- 7. Multi-Factor Categorical (DOE_MULTICAT, DOEWIZ_MULTI_FACTOR_CATEGORICAL_DESIGNS) ----
class MultiCatProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        CommonOptionSet set;
        set.default_factors = 2;
        set.min_factors = 1.0;
        set.max_factors = 12.0;
        set.centers = false;
        set.model_orders = {"auto", "main", "2fi"};
        auto opts = common_design_options(set);
        opts.push_back({"levels", "Levels per Factor", OptionKind::String, "", 0.0, 0.0, false, {},
                        "Comma-separated level counts, one per factor (e.g. 2,3). Overrides the number of factors and uniform levels."});
        opts.push_back({"n_levels", "Uniform Levels", OptionKind::Int, 2, 2.0, 100.0, true, {},
                        "Levels of every factor when the list is empty."});
        return opts;
    }

protected:
    Result<ProcedureOutput> generate(const DataBook&, const OptionReader& o, JobContext& job) const override {
        const std::vector<int> counts = read_levels(o);
        const auto names = parse_factor_names(o.request(), static_cast<int>(counts.size()));
        std::vector<std::vector<std::string>> lvls(counts.size());
        for (size_t j = 0; j < counts.size(); ++j) {
            for (int l = 0; l < counts[j]; ++l) lvls[j].push_back(names[j] + "_" + std::to_string(l + 1));
        }
        return finish(generate_multi_categorical(names, lvls, o.get_int("replicates"), o.get_int("blocks"),
                                                 o.get_bool("randomize"), o.seed()),
                      o, job);
    }
};

// ---- 8. Inner-Outer / Robust Parameter Taguchi Arrays ----
class InnerOuterProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"inner_array", "Inner Array (Taguchi)", OptionKind::Enum, "L8", 0.0, 0.0, false, {"L4", "L8", "L9", "L12", "L18"}, "Holds at most 3, 7, 4, 11 and 8 factors."},
            {"outer_array", "Outer Array (Taguchi)", OptionKind::Enum, "L4", 0.0, 0.0, false, {"L4", "L8", "L9", "L12", "L18"}, "Holds at most 3, 7, 4, 11 and 8 factors."},
            {"n_control", "Control Factors", OptionKind::Int, 4, 1.0, 11.0, true, {}, ""},
            {"n_noise", "Noise Factors", OptionKind::Int, 2, 1.0, 11.0, true, {}, ""},
            {"control_names", "Control Factor Names", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"noise_names", "Noise Factor Names", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"randomize", "Randomize Run Order", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
        };
    }

protected:
    Result<ProcedureOutput> generate(const DataBook&, const OptionReader& o, JobContext& job) const override {
        return finish(generate_inner_outer(o.get_enum("inner_array"), o.get_enum("outer_array"), o.get_int("n_control"),
                                           o.get_int("n_noise"), o.get_bool("randomize"), o.seed(),
                                           parse_str_list(o.get_str("control_names")), parse_str_list(o.get_str("noise_names"))),
                      1, job);
    }
};

// ---- 9. Variance Component Designs ----
class VarCompProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"structure", "Design Structure", OptionKind::Enum, "nested", 0.0, 0.0, false, {"nested", "staggered", "crossed"}, ""},
            {"levels", "Levels per Stage", OptionKind::String, "4,3,2", 0.0, 0.0, false, {}, "Comma-separated level counts, top stage first."},
            {"replicates", "Replicates per Cell", OptionKind::Int, 2, 1.0, 50.0, true, {}, "Runs at each combination (1 = unreplicated)."},
            {"factor_names", "Stage/Factor Names", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"randomize", "Randomize Run Order", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
        };
    }

protected:
    Result<ProcedureOutput> generate(const DataBook&, const OptionReader& o, JobContext& job) const override {
        const std::vector<int> levels = parse_int_list(o.get_str("levels"), "Levels per stage");
        if (levels.empty()) fail("Levels per stage are required, for example 4,3,2.");
        const auto names = parse_factor_names(o.request(), static_cast<int>(levels.size()), "factor_names", "Stage");
        const DesignMatrix dm = generate_variance_component(o.get_enum("structure"), levels, o.get_int("replicates"),
                                                            o.get_bool("randomize"), o.seed(), names);
        ProcedureOutput out = finish(dm, 1, job);
        if (dm.nested) {
            // Degrees of freedom: distinct groups at each stage minus those of the stage above
            st::engine::TableOutput t;
            t.key = "stage_df";
            t.title = "Degrees of Freedom by Stage";
            t.headers = {"Stage", "Groups", "DF"};
            int above = 1;
            for (int j = 0; j < dm.n_factors(); ++j) {
                const int groups = static_cast<int>(dm.cat_levels[static_cast<size_t>(j)].size());
                t.rows.push_back({dm.factor_names[static_cast<size_t>(j)], static_cast<int64_t>(groups), static_cast<int64_t>(groups - above)});
                out.scalars["df_stage_" + std::to_string(j + 1)] = groups - above;
                above = groups;
            }
            t.rows.push_back({std::string("Residual"), static_cast<int64_t>(dm.n_runs()), static_cast<int64_t>(dm.n_runs() - above)});
            out.tables.push_back(std::move(t));
        }
        return out;
    }

public:
    [[nodiscard]] std::vector<OutputPaneSpec> outputs() const override {
        auto outs = common_design_outputs();
        outs.push_back({"stage_df", "Degrees of Freedom by Stage", OutputKind::Table, true, {}});
        return outs;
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

protected:
    Result<ProcedureOutput> generate(const DataBook&, const OptionReader& o, JobContext& job) const override {
        return finish(generate_process_mixture(o.get_int("n_components"), o.get_int("degree"), o.get_int("n_process"),
                                               o.get_bool("randomize"), o.seed()),
                      0, job);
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
            {"cat_levels", "Categorical Level Names", OptionKind::String, "TypeA,TypeB", 0.0, 0.0, false, {}, "At least two names."},
            {"replicates", "Replicates", OptionKind::Int, 1, 1.0, 50.0, true, {}, ""},
            {"randomize", "Randomize Run Order", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
        };
    }

protected:
    Result<ProcedureOutput> generate(const DataBook&, const OptionReader& o, JobContext& job) const override {
        return finish(generate_quant_cat(o.get_int("n_quant"), o.get_int("quant_levels"), {"Category"},
                                         {parse_str_list(o.get_str("cat_levels"))}, o.get_int("replicates"),
                                         o.get_bool("randomize"), o.seed()),
                      2, job);
    }
};

std::vector<OptionSpec> multiresponse_options() {
    return {
        {"model_order", "Model Order", OptionKind::Enum, "2fi", 0.0, 0.0, false, {"main", "2fi", "quadratic"}, ""},
        {"goal", "Goal(s)", OptionKind::String, "maximize", 0.0, 0.0, false, {}, "Comma-separated, one per response or one for all: maximize, minimize, target, range."},
        {"low", "Low Bound(s)", OptionKind::String, "", 0.0, 0.0, false, {}, "One value per response; leave an entry blank for the default (e.g. ,15)."},
        {"target", "Target(s)", OptionKind::String, "", 0.0, 0.0, false, {}, "One value per response; leave an entry blank for the default."},
        {"high", "High Bound(s)", OptionKind::String, "", 0.0, 0.0, false, {}, "One value per response; leave an entry blank for the default."},
        {"weight", "Shape Weight(s)", OptionKind::String, "", 0.0, 0.0, false, {}, "Positive exponent per response (default 1)."},
        {"importance", "Importance(s)", OptionKind::String, "", 0.0, 0.0, false, {}, "Positive importance per response (default 1)."},
        {"goals", "Goals (JSON, scripts only)", OptionKind::String, nullptr, 0.0, 0.0, false, {}, "Array with one object per response: goal, low, target, high, weight, importance. Overrides the lists above."},
        {"is_mixture", "Mixture Space", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
        {"search_samples", "Search Samples", OptionKind::Int, 600, 100.0, 5000.0, true, {}, ""},
        {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
    };
}

// ---- 12. Computer-Generated / Alias-Optimal / Optimize Design ----
class OptimalDesignProc : public DesignProcBase {
public:
    OptimalDesignProc(ProcedureMetadata meta, std::string default_criterion, int default_model_order = 2)
        : DesignProcBase(std::move(meta)),
          default_criterion_(std::move(default_criterion)),
          default_model_order_(default_model_order) {}

    [[nodiscard]] std::vector<InputFieldSpec> inputs() const override {
        if (meta_.id != "DOEOPTIMIZE") return {};
        return {
            {"Y", "Response Columns (to optimize responses)", InputKind::NumericColumnList, false, "With factors: optimizes the responses instead of building a design.", ""},
            {"Factors", "Factor Columns (to optimize responses)", InputKind::AnyColumnList, false, "Factor columns of the experiment behind the responses.", ""}
        };
    }

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        std::vector<OptionSpec> opts = {
            {"criterion", "Optimality Criterion", OptionKind::Enum, default_criterion_, 0.0, 0.0, false,
             {"D", "alias", "A", "I", "G"}, "D: determinant; A: average coefficient variance; I / G: average / largest prediction variance over the region."},
            {"n_factors", "Number of Factors", OptionKind::Int, 4, 2.0, 12.0, true, {}, ""},
            {"n_runs", "Target Run Count (N)", OptionKind::Int, 14, 3.0, 500.0, true, {}, "Raised (with a warning) when the model has more terms."},
            {"model_order", "Model Order", OptionKind::Enum, default_model_order_ == 1 ? "main" : "2fi",
             0.0, 0.0, false, {"main", "2fi", "quadratic"}, ""},
            {"levels_per_factor", "Candidate Levels", OptionKind::Int, 3, 2.0, 3.0, true, {}, ""},
            {"is_mixture", "Mixture Space", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"n_tries", "Random Restarts", OptionKind::Int, 40, 1.0, 100.0, true, {}, "More restarts find better designs"},
            {"alias_weight", "Alias Tradeoff Weight", OptionKind::Double, 0.5, 0.0, 1.0, true, {}, ""},
            {"factor_names", "Factor Names", OptionKind::String, "", 0.0, 0.0, false, {}, ""},
            {"low_vals", "Low Factor Bounds", OptionKind::String, "", 0.0, 0.0, false, {}, "Comma-separated low value per factor; blank entries mean -1."},
            {"high_vals", "High Factor Bounds", OptionKind::String, "", 0.0, 0.0, false, {}, "Comma-separated high value per factor; blank entries mean +1."},
            {"seed", "Random Seed", OptionKind::Int, 42, 0.0, 1e9, true, {}, ""}
        };
        if (meta_.id == "DOEOPTIMIZE") {
            for (auto& extra : multiresponse_options()) {
                const bool known = std::any_of(opts.begin(), opts.end(), [&](const OptionSpec& s) { return s.key == extra.key; });
                if (!known) opts.push_back(std::move(extra));
            }
        }
        return opts;
    }

protected:
    Result<ProcedureOutput> generate(const DataBook& databook, const OptionReader& o, JobContext& job) const override {
        // For DOEOPTIMIZE: if user supplied Y & Factors columns, run response optimization
        if (meta_.id == "DOEOPTIMIZE") {
            const bool has_y = !o.request().input_str("Y").empty();
            const bool has_x = !o.request().input_str("Factors").empty();
            if (has_y && has_x) return run_doe_multiresponse(databook, o, job);
            if (has_y) fail("Optimizing responses also needs the factor columns.");
        }
        OptimalOptions oo;
        oo.criterion = o.get_enum("criterion");
        oo.k = o.get_int("n_factors");
        oo.model_order = model_order_from(o.get_enum("model_order"));
        oo.n_runs = o.get_int("n_runs");
        oo.levels_per_factor = o.get_int("levels_per_factor");
        oo.is_mixture = o.get_bool("is_mixture");
        oo.n_tries = o.get_int("n_tries");
        oo.alias_weight = o.get_double("alias_weight");
        oo.seed = o.seed();
        oo.factor_names = parse_factor_names(o.request(), oo.k);
        apply_bounds(o, oo.k, oo.low_vals, oo.high_vals);
        return finish(generate_optimal_design(oo, &job), oo.model_order, job);
    }

private:
    std::string default_criterion_;
    int default_model_order_;
};

// ---- 13. DOEWIZARD Dispatcher ----
// Runs the dedicated procedure of the chosen class, so every option means the same thing in both.
class DoeWizardProc : public DesignProcBase {
public:
    using DesignProcBase::DesignProcBase;

    [[nodiscard]] std::vector<OptionSpec> options() const override {
        CommonOptionSet set;
        set.default_factors = 4;
        set.max_factors = 24.0;
        set.bounds = true;
        set.model_orders = {"auto", "main", "2fi", "quadratic", "special_cubic"};
        auto opts = common_design_options(set);
        find_option(opts, "n_factors").description =
            "Factors; mixture components, control factors, nested stages or quantitative factors for those classes. Not used by single_cat.";
        for (const char* key : {"center_points", "replicates"}) {
            auto& sp = find_option(opts, key);
            sp.default_value = 0;
            sp.min_val = 0.0;
            sp.description = "0 = the default of the chosen design class.";
        }
        opts.push_back({"design_type", "Wizard Design Class", OptionKind::Enum, "screening", 0.0, 0.0, false,
                        {"screening", "dsd", "plackett_burman", "rsm_ccd", "rsm_bbd", "mixture_lattice",
                         "mixture_centroid", "multilevel", "single_cat", "multi_cat", "inner_outer",
                         "varcomp", "process_mixture", "quant_cat", "d_optimal", "alias_optimal"},
                        "Screening gives a full factorial up to 4 factors and the smallest resolution IV+ fraction above."});
        opts.push_back({"fraction_p", "Fraction Power (screening)", OptionKind::Int, 0, 0.0, 18.0, true, {}, "0 = automatic."});
        opts.push_back({"alpha_type", "Axial Distance Type (CCD)", OptionKind::Enum, "rotatable", 0.0, 0.0, false,
                        {"rotatable", "face", "spherical", "custom"}, ""});
        opts.push_back({"custom_alpha", "Custom Alpha (CCD)", OptionKind::Double, 1.5, 0.1, 5.0, true, {}, ""});
        opts.push_back({"degree", "Lattice Degree (mixture)", OptionKind::Int, 2, 1.0, 4.0, true, {}, ""});
        opts.push_back({"lower_bounds", "Lower Bounds (mixture)", OptionKind::String, "", 0.0, 0.0, false, {}, ""});
        opts.push_back({"levels", "Levels per Factor (multilevel, multi_cat, varcomp)", OptionKind::String, "", 0.0, 0.0, false, {}, ""});
        opts.push_back({"n_levels", "Uniform Levels", OptionKind::Int, 0, 0.0, 100.0, true, {}, "0 = the default of the chosen design class."});
        opts.push_back({"level_names", "Level Names (single_cat)", OptionKind::String, "", 0.0, 0.0, false, {}, ""});
        opts.push_back({"cat_levels", "Categorical Level Names (quant_cat)", OptionKind::String, "", 0.0, 0.0, false, {}, ""});
        opts.push_back({"inner_array", "Inner Array", OptionKind::Enum, "L8", 0.0, 0.0, false, {"L4", "L8", "L9", "L12", "L18"}, ""});
        opts.push_back({"outer_array", "Outer Array", OptionKind::Enum, "L4", 0.0, 0.0, false, {"L4", "L8", "L9", "L12", "L18"}, ""});
        opts.push_back({"n_noise", "Noise Factors (inner_outer)", OptionKind::Int, 2, 1.0, 11.0, true, {}, ""});
        opts.push_back({"structure", "Structure (varcomp)", OptionKind::Enum, "nested", 0.0, 0.0, false, {"nested", "staggered", "crossed"}, ""});
        opts.push_back({"n_process", "Process Factors (process_mixture)", OptionKind::Int, 2, 1.0, 4.0, true, {}, ""});
        opts.push_back({"n_runs", "Runs (optimal designs)", OptionKind::Int, 0, 0.0, 500.0, true, {}, "0 = automatic."});
        return opts;
    }

protected:
    Result<ProcedureOutput> generate(const DataBook& databook, const OptionReader& o, JobContext& job) const override {
        const std::string dt = o.get_enum("design_type");
        const int k = o.get_int("n_factors");

        std::unique_ptr<IProcedure> target;
        nlohmann::json fixed = nlohmann::json::object();  // options this class sets itself
        std::string factor_key = "n_factors";
        if (dt == "screening" || dt == "dsd" || dt == "plackett_burman") {
            target = std::make_unique<ScreeningDesignProc>(meta_);
            fixed["design_type"] = (dt != "screening") ? dt : (k <= 4 && o.get_int("fraction_p") == 0 ? "full_factorial" : "fractional");
            if (dt == "dsd") target = std::make_unique<DsdProc>(meta_);
        } else if (dt == "rsm_ccd" || dt == "rsm_bbd") {
            target = std::make_unique<RsmProc>(meta_);
            fixed["design_type"] = (dt == "rsm_ccd") ? "ccd" : "bbd";
        } else if (dt == "mixture_lattice" || dt == "mixture_centroid") {
            target = std::make_unique<MixtureProc>(meta_);
            fixed["design_type"] = (dt == "mixture_lattice") ? "simplex_lattice" : "simplex_centroid";
        } else if (dt == "multilevel") {
            target = std::make_unique<MultilevelProc>(meta_);
        } else if (dt == "single_cat") {
            target = std::make_unique<SingleCatProc>(meta_);
            factor_key.clear();
        } else if (dt == "multi_cat") {
            target = std::make_unique<MultiCatProc>(meta_);
        } else if (dt == "inner_outer") {
            target = std::make_unique<InnerOuterProc>(meta_);
            factor_key = "n_control";
        } else if (dt == "varcomp") {
            target = std::make_unique<VarCompProc>(meta_);
            factor_key.clear();
            if (o.get_str("levels").empty()) {
                std::string lv = "4";
                for (int j = 1; j < k; ++j) lv += (j == 1) ? ",3" : ",2";
                fixed["levels"] = lv;
            }
        } else if (dt == "process_mixture") {
            target = std::make_unique<ProcessMixtureProc>(meta_);
            factor_key = "n_components";
        } else if (dt == "quant_cat") {
            target = std::make_unique<QuantCatProc>(meta_);
            factor_key = "n_quant";
        } else {
            const bool alias = dt == "alias_optimal";
            target = std::make_unique<OptimalDesignProc>(meta_, alias ? "alias" : "D", alias ? 1 : 2);
            if (o.get_int("n_runs") == 0) {
                // Model terms plus a few runs for error; main effects only for alias-optimal designs
                const std::string mo = o.get_enum("model_order");
                const int order = (mo == "auto") ? (alias ? 1 : 2) : model_order_from(mo);
                const int terms = 1 + k + (order >= 2 ? k * (k - 1) / 2 : 0) + (order >= 3 ? k : 0);
                fixed["n_runs"] = terms + (alias ? std::max(3, k) : 5);
            }
        }
        if (!factor_key.empty()) fixed[factor_key] = k;

        // Forward what differs from the wizard's own defaults; report what the class cannot use.
        ProcedureRequest sub = o.request();
        sub.options = nlohmann::json::object();
        std::vector<std::string> unused;
        const auto accepted = target->options();
        for (const auto& sp : options()) {
            const auto it = o.request().options.find(sp.key);
            if (it == o.request().options.end() || it->is_null() || sp.key == "design_type" || sp.key == "n_factors") continue;
            if (*it == sp.default_value) continue;
            const bool ok = std::any_of(accepted.begin(), accepted.end(), [&](const OptionSpec& a) { return a.key == sp.key; });
            if (ok) sub.options[sp.key] = *it;
            else unused.push_back(sp.label);
        }
        sub.options.update(fixed);

        auto res = target->run(databook, sub, job);
        if (res && !unused.empty()) {
            std::string msg = "Not used by design class '" + dt + "': ";
            for (size_t i = 0; i < unused.size(); ++i) msg += (i > 0 ? ", " : "") + unused[i];
            res->warnings.push_back(msg + ".");
            res->alert_status = "warning";
        }
        return res;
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
            {"Factors", "Factor Columns", InputKind::AnyColumnList, true, "Numeric or categorical factor columns.", ""},
            {"Block", "Block Column", InputKind::AnyColumn, false, "Optional blocks; their effects are removed before testing the factors.", ""}
        };
    }
    [[nodiscard]] std::vector<OptionSpec> options() const override {
        return {
            {"model_order", "Model Order", OptionKind::Enum, "2fi", 0.0, 0.0, false, {"main", "2fi", "quadratic", "full"}, "Terms that are aliased in the design are dropped and listed."},
            {"code_factors", "Code Numeric Factors [-1, +1]", OptionKind::Bool, true, 0.0, 0.0, false, {}, ""},
            {"is_mixture", "Mixture Model (Scheffe)", OptionKind::Bool, false, 0.0, 0.0, false, {}, ""},
            {"alpha", "Significance Level (alpha)", OptionKind::Double, 0.05, 0.001, 0.25, true, {}, ""}
        };
    }
    [[nodiscard]] std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"model_summary", "Model Summary", OutputKind::Table, true, {}},
            {"anova", "ANOVA Table", OutputKind::Table, true, {}},
            {"alias_structure", "Aliased Terms", OutputKind::Table, true, {}},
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
        return guard_run([&] { return run_doe_fit(databook, OptionReader(options(), req), job); });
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
            {"Factors", "Factor Columns", InputKind::AnyColumnList, true, "Numeric or categorical design factor columns.", ""}
        };
    }
    [[nodiscard]] std::vector<OptionSpec> options() const override { return multiresponse_options(); }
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
        return guard_run([&] { return run_doe_multiresponse(databook, OptionReader(options(), req), job); });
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
            {"foldover_factor", "Factor to Clear (Single Fold-Over)", OptionKind::Int, 0, 0.0, 22.0, true, {}, "Zero-based position of the one factor whose signs are switched in the added runs."},
            {"n_add", "Optimal Runs to Add", OptionKind::Int, 4, 1.0, 50.0, true, {}, ""},
            {"n_factors", "Fallback Factors (if no columns)", OptionKind::Int, 4, 2.0, 10.0, true, {}, ""},
            {"factor_names", "Fallback Factor Names", OptionKind::String, "", 0.0, 0.0, false, {}, "Used only when no factor columns are given."},
            {"model_order", "Evaluation Model Order", OptionKind::Enum, "auto", 0.0, 0.0, false, {"auto", "main", "2fi", "quadratic"}, "auto: quadratic for axial points, otherwise main effects + interactions."},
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
        return guard_run([&] { return run_doe_augment(databook, OptionReader(options(), req), job); });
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
        return guard_run([&] { return run_screening_select(databook, OptionReader(options(), req), job); });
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
