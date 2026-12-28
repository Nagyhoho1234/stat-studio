#pragma once
// =============================================================================
//  st/math/rng.hpp — deterministic / thread-local statistical RNG utilities
// =============================================================================

#include <Eigen/Dense>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace st::math {

class StatRng {
public:
    explicit StatRng(uint64_t seed = 42ULL);

    void seed(uint64_t s);
    [[nodiscard]] std::mt19937_64& engine() noexcept { return engine_; }

    // Deterministic thread-local shared generator.
    [[nodiscard]] static StatRng& thread_local_instance();

    // Continuous distributions
    [[nodiscard]] double uniform(double a = 0.0, double b = 1.0);
    [[nodiscard]] double standard_normal();
    [[nodiscard]] double normal(double mu = 0.0, double sigma = 1.0);
    [[nodiscard]] double lognormal(double mu = 0.0, double sigma = 1.0);
    [[nodiscard]] double exponential(double rate = 1.0);
    [[nodiscard]] double gamma(double shape, double scale = 1.0);
    [[nodiscard]] double beta(double alpha, double beta_param);
    [[nodiscard]] double weibull(double shape, double scale = 1.0);
    [[nodiscard]] double chi2(double df);
    [[nodiscard]] double student_t(double df);
    [[nodiscard]] double fisher_f(double df1, double df2);
    [[nodiscard]] double cauchy(double loc = 0.0, double scale = 1.0);
    [[nodiscard]] double laplace(double loc = 0.0, double scale = 1.0);
    [[nodiscard]] double logistic(double loc = 0.0, double scale = 1.0);

    // Discrete distributions
    [[nodiscard]] int64_t poisson(double lambda);
    [[nodiscard]] int64_t binomial(int64_t n, double p);
    [[nodiscard]] bool bernoulli(double p);
    [[nodiscard]] int64_t geometric(double p);
    [[nodiscard]] int64_t negative_binomial(int64_t r, double p);
    [[nodiscard]] int64_t uniform_int(int64_t lo, int64_t hi);

    // Vector helpers
    [[nodiscard]] std::vector<double> uniform_vec(size_t n, double a = 0.0, double b = 1.0);
    [[nodiscard]] std::vector<double> normal_vec(size_t n, double mu = 0.0, double sigma = 1.0);
    [[nodiscard]] std::vector<double> exponential_vec(size_t n, double rate = 1.0);

    // Sample k indices from [0, n).
    [[nodiscard]] std::vector<size_t> sample_indices(size_t n, size_t k, bool with_replacement = false);

    template <typename T>
    void shuffle(std::vector<T>& vec) {
        std::shuffle(vec.begin(), vec.end(), engine_);
    }

    // Draw n samples from multivariate normal N(mean, cov).
    // Returns an (n x d) matrix where each row is one observation.
    // Uses Eigen LLT with automatic LDLT fallback for positive semi-definite covariance.
    [[nodiscard]] Eigen::MatrixXd multivariate_normal(const Eigen::VectorXd& mean,
                                                      const Eigen::MatrixXd& cov,
                                                      int n);

private:
    std::mt19937_64 engine_;
};

}  // namespace st::math
