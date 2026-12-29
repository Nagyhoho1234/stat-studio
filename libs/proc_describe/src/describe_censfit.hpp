#pragma once
// =============================================================================
//  describe_censfit.hpp — maximum likelihood fitting of many distributions to
//  exact, left-, right- and interval-censored observations
// =============================================================================

#include "describe_helpers.hpp"
#include "describe_probdist.hpp"

#include <optional>
#include <string>
#include <vector>

namespace st::proc::detail {

struct CensFitSettings {
    // Lower threshold. Unset: 0 for distributions without a threshold parameter; estimated otherwise,
    // except for Half Normal, Maxwell and Rayleigh when estimate_optional_threshold is false.
    std::optional<double> threshold;
    std::optional<double> upper_threshold;  // Beta4 (required) and JohnsonSB (blank = estimated)
    bool estimate_optional_threshold{true};
    std::optional<double> trials;           // Binomial and Hypergeometric (required), NegativeBinomial (fixed k; blank = estimated)
    std::optional<double> population;       // Hypergeometric; blank = estimated
};

struct DistributionFit {
    const DistInfo* info{nullptr};
    std::string label;
    std::vector<double> params;
    std::vector<std::string> param_names;
    int estimated{0};           // number of parameters estimated from the data
    double threshold{0.0};      // fixed shift of a distribution that has no threshold parameter
    double log_likelihood{0.0};
    DistFunctions f;
};

// Keys accepted by fit_censored_distribution, in display order.
[[nodiscard]] std::vector<std::string> censored_distribution_keys(bool include_discrete);

[[nodiscard]] st::core::Result<DistributionFit> fit_censored_distribution(const std::string& key,
                                                                          const std::vector<CensoredObs>& obs,
                                                                          const CensFitSettings& settings,
                                                                          const st::core::JobContext& job);

struct SpecialFit {
    std::vector<double> params;
    double log_likelihood{0.0};
    int estimated{0};
};
// Distributions with limits or counts among their parameters (describe_censfit_special.cpp). Empty: not one of them.
[[nodiscard]] std::optional<st::core::Result<SpecialFit>> fit_special(const DistInfo& info, const std::vector<CensoredObs>& obs,
                                                                      const CensFitSettings& settings, const st::core::JobContext& job);

// Log-likelihood of the observations; exact values contribute the density, the others a probability.
[[nodiscard]] double censored_log_likelihood(const DistFunctions& f, const std::vector<CensoredObs>& obs);

struct DistMoments {
    double mean{0.0};  // NaN when infinite or undefined
    double sd{0.0};
};
[[nodiscard]] DistMoments distribution_moments(const DistributionFit& fit);

[[nodiscard]] std::string scalar_key(const std::string& name);  // "std. dev." -> "std_dev"

}  // namespace st::proc::detail
