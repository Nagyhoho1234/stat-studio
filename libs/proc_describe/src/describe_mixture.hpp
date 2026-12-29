#pragma once
// =============================================================================
//  describe_mixture.hpp — finite mixtures of univariate and bivariate
//  distributions fitted by the EM algorithm from several starting points
// =============================================================================

#include "describe_helpers.hpp"
#include "describe_probdist.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace st::proc::detail {

inline constexpr int kMaxMixtureComponents = 10;

enum class MixFamily { Normal, Lognormal, Weibull, Gamma };

[[nodiscard]] const char* family_label(MixFamily f);
[[nodiscard]] const char* family_param(MixFamily f, int which);  // 0 or 1

enum class MixInit { Auto, RndEM, EmEM, KMeans };

struct MixOptions {
    int components{2};
    int max_iter{200};
    double tol{1e-8};  // converged when |change of log-likelihood| < tol (1 + |log-likelihood|)
    MixInit init{MixInit::Auto};
    std::uint64_t seed{12345};
};

// How far a solution can be trusted. A collapsing component raises the likelihood without bound, so
// such solutions are used only when no start gives anything better.
enum class MixQuality { Good, TinyComponent, Collapsed };

struct MixQualityReport {
    double log_likelihood{0.0};
    double entropy{0.0};  // -sum t_ij ln t_ij over the membership probabilities
    int iterations{0};
    bool converged{false};
    MixQuality quality{MixQuality::Good};
    int starts{0};
    int starts_collapsed{0};
};

struct UniMixture : MixQualityReport {
    MixFamily family{MixFamily::Normal};
    std::vector<double> weight;
    std::vector<std::array<double, 2>> param;  // Normal and Lognormal: mean, sd (of the logs); else shape, scale
    std::vector<double> mean;
    std::vector<double> sd;

    [[nodiscard]] std::size_t size() const { return weight.size(); }
    [[nodiscard]] double component_log_pdf(std::size_t j, double x) const;
    [[nodiscard]] double component_pdf(std::size_t j, double x) const;
    [[nodiscard]] std::size_t classify(double x) const;  // component with the largest weighted density
    [[nodiscard]] DistFunctions functions() const;
    [[nodiscard]] double mixture_mean() const;
    [[nodiscard]] double mixture_sd() const;
};

struct BivComponent {
    double weight{0.0};
    Eigen::Vector2d mean{0.0, 0.0};
    Eigen::Matrix2d cov = Eigen::Matrix2d::Identity();
    [[nodiscard]] double log_pdf(double x, double y) const;
};

struct BivMixture : MixQualityReport {
    std::vector<BivComponent> comp;
    [[nodiscard]] std::size_t classify(double x, double y) const;
    [[nodiscard]] double pdf(double x, double y) const;
};

// x must not be constant; it must be positive unless the family is Normal. Components ascend by mean.
[[nodiscard]] st::core::Result<UniMixture> fit_uni_mixture(const std::vector<double>& x, MixFamily family,
                                                           const MixOptions& options, const st::core::JobContext& job);
[[nodiscard]] st::core::Result<BivMixture> fit_biv_mixture(const std::vector<double>& x, const std::vector<double>& y,
                                                           const MixOptions& options, const st::core::JobContext& job);

[[nodiscard]] std::string mixture_warning(const MixQualityReport& fit, int max_iter);  // empty when there is none

}  // namespace st::proc::detail
