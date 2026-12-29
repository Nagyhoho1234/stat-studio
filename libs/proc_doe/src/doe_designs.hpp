#pragma once
// =============================================================================
//  doe_designs.hpp — mathematical DOE design generators & optimal search
// =============================================================================

#include "doe_common.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace st::proc::doe {

struct FactorialOptions {
    int k{3};
    int p{0};  // fraction power: 2^(k-p)
    int center_points{0};
    int replicates{1};
    int blocks{1};
    int min_block_word{2};  // shortest effect that may be confounded with blocks
    bool randomize{false};
    uint32_t seed{42};
    std::vector<std::string> factor_names;
    std::vector<double> low_vals;
    std::vector<double> high_vals;
};

struct RsmOptions {
    std::string kind{"ccd"};   // "ccd" or "bbd"
    int k{3};
    std::string alpha_type{"rotatable"};  // "rotatable", "face", "spherical", "custom"
    double custom_alpha{1.0};
    int center_points{4};
    int replicates{1};
    int blocks{1};
    bool randomize{false};
    uint32_t seed{42};
    std::vector<std::string> factor_names;
    std::vector<double> low_vals;
    std::vector<double> high_vals;
};

struct MixtureOptions {
    std::string kind{"simplex_lattice"};  // "simplex_lattice" or "simplex_centroid"
    int q{3};
    int degree{2};
    bool augment_axial{false};
    bool include_centroid{true};
    int center_points{0};
    int replicates{1};
    bool randomize{false};
    uint32_t seed{42};
    std::vector<std::string> factor_names;
    std::vector<double> lower_bounds;
};

struct OptimalOptions {
    std::string criterion{"D"};  // "D", "alias", "A", "I", "G"
    int k{3};
    int n_runs{12};
    int model_order{2};        // 1=main, 2=2FI, 3=quadratic
    int levels_per_factor{3};  // 2 or 3 for candidate set
    bool is_mixture{false};
    int n_tries{40};
    uint32_t seed{42};
    double alias_weight{0.5};  // used for alias-optimal tradeoff
    std::vector<std::string> factor_names;
    std::vector<double> low_vals;
    std::vector<double> high_vals;
};

// All generators throw DoeError when a request cannot be honoured exactly.

// 1. Full 2^k and Fractional 2^(k-p) factorials
[[nodiscard]] DesignMatrix generate_factorial_2level(const FactorialOptions& opt);

// 2. Plackett-Burman screening designs (N = 8, 12, 16, 20, 24)
[[nodiscard]] DesignMatrix generate_plackett_burman(const FactorialOptions& opt);

// 3. Definitive Screening Design (Jones-Nachtsheim conference matrix)
[[nodiscard]] DesignMatrix generate_dsd(const FactorialOptions& opt);

// 4. Response Surface Designs (CCD / Box-Behnken)
[[nodiscard]] DesignMatrix generate_ccd(const RsmOptions& opt);
[[nodiscard]] DesignMatrix generate_bbd(const RsmOptions& opt);

// 5. Mixture Designs (Simplex-Lattice / Simplex-Centroid)
[[nodiscard]] DesignMatrix generate_mixture(const MixtureOptions& opt);

// 6. Multilevel Factorial (L_1 x L_2 x ... x L_k)
[[nodiscard]] DesignMatrix generate_multilevel_factorial(
    const std::vector<int>& levels,
    int replicates = 1,
    int blocks = 1,
    int center_points = 0,
    bool randomize = false,
    uint32_t seed = 42,
    const std::vector<std::string>& names = {});

// 7. Single-Factor Categorical (CRD / RCBD); with blocks, `replicates` runs per treatment and block
[[nodiscard]] DesignMatrix generate_single_categorical(
    const std::string& factor_name,
    const std::vector<std::string>& level_names,
    int replicates = 3,
    int blocks = 1,
    bool randomize = false,
    uint32_t seed = 42);

// 8. Multi-Factor Categorical (full crossed factorial)
[[nodiscard]] DesignMatrix generate_multi_categorical(
    const std::vector<std::string>& factor_names,
    const std::vector<std::vector<std::string>>& levels_per_factor,
    int replicates = 1,
    int blocks = 1,
    bool randomize = false,
    uint32_t seed = 42);

// 9. Taguchi Orthogonal Arrays & Inner-Outer Robust Parameter Designs
[[nodiscard]] Eigen::MatrixXd taguchi_array(const std::string& array_name);
[[nodiscard]] DesignMatrix generate_inner_outer(
    const std::string& inner_array,
    const std::string& outer_array,
    int n_control,
    int n_noise,
    bool randomize = false,
    uint32_t seed = 42,
    const std::vector<std::string>& control_names = {},
    const std::vector<std::string>& noise_names = {});

// 10. Variance Component Designs (nested, staggered nested, crossed)
[[nodiscard]] DesignMatrix generate_variance_component(
    const std::string& structure,  // "nested", "staggered", "crossed"
    const std::vector<int>& levels,
    int replicates = 2,
    bool randomize = false,
    uint32_t seed = 42,
    const std::vector<std::string>& names = {});

// 11. Process + Mixture Factors Combined Design
[[nodiscard]] DesignMatrix generate_process_mixture(
    int q_mixture,
    int mix_degree,
    int k_process,
    bool randomize = false,
    uint32_t seed = 42,
    const std::vector<std::string>& mix_names = {},
    const std::vector<std::string>& proc_names = {});

// 12. Quantitative + Categorical Factors Combined Design
[[nodiscard]] DesignMatrix generate_quant_cat(
    int k_quant,
    int quant_levels,
    const std::vector<std::string>& cat_names,
    const std::vector<std::vector<std::string>>& cat_levels,
    int replicates = 1,
    bool randomize = false,
    uint32_t seed = 42,
    const std::vector<std::string>& quant_names = {});

// 13. Computer-Generated Optimal Design via Coordinate Exchange
[[nodiscard]] DesignMatrix generate_optimal_design(const OptimalOptions& opt,
                                                   const st::core::JobContext* job = nullptr);

// Augment an existing coded matrix with D-optimal runs selected from candidate grid
[[nodiscard]] Eigen::MatrixXd select_optimal_augmentation(
    const Eigen::MatrixXd& existing_coded,
    const std::vector<std::string>& factor_names,
    int n_add,
    int model_order,
    int levels_per_factor,
    uint32_t seed,
    const st::core::JobContext* job = nullptr);

// Helper: conference matrix of order m (even) for DSD
[[nodiscard]] Eigen::MatrixXd build_conference_matrix(int min_k);

// Helper: 2^(k-p) generators as bitmasks over the k-p base factors, with the resolution computed
// from them (k+1 for p = 0). Throws when the fraction does not exist.
[[nodiscard]] std::vector<uint32_t> classic_fractional_generators(int k, int p, int& out_resolution);

// Largest p for which 2^(k-p) runs still separate k main effects.
[[nodiscard]] int max_fraction_power(int k);

// Smallest fraction of resolution IV or higher (the half fraction for 3 and 4 factors).
[[nodiscard]] int recommended_fraction_power(int k);

}  // namespace st::proc::doe
