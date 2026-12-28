#include "st/math/rng.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace st::math {

StatRng::StatRng(uint64_t seed) : engine_(seed) {}

void StatRng::seed(uint64_t s) {
    engine_.seed(s);
}

StatRng& StatRng::thread_local_instance() {
    thread_local StatRng instance(1337ULL);
    return instance;
}

double StatRng::uniform(double a, double b) {
    if (b < a) std::swap(a, b);
    if (a == b) return a;
    std::uniform_real_distribution<double> dist(a, b);
    return dist(engine_);
}

double StatRng::standard_normal() {
    std::normal_distribution<double> dist(0.0, 1.0);
    return dist(engine_);
}

double StatRng::normal(double mu, double sigma) {
    std::normal_distribution<double> dist(mu, std::max(sigma, 0.0));
    return dist(engine_);
}

double StatRng::lognormal(double mu, double sigma) {
    std::lognormal_distribution<double> dist(mu, std::max(sigma, 0.0));
    return dist(engine_);
}

double StatRng::exponential(double rate) {
    std::exponential_distribution<double> dist(std::max(rate, 1e-15));
    return dist(engine_);
}

double StatRng::gamma(double shape, double scale) {
    std::gamma_distribution<double> dist(std::max(shape, 1e-15), std::max(scale, 1e-15));
    return dist(engine_);
}

double StatRng::beta(double alpha, double beta_param) {
    const double g1 = gamma(alpha, 1.0);
    const double g2 = gamma(beta_param, 1.0);
    const double sum = g1 + g2;
    return (sum > 0.0) ? (g1 / sum) : 0.5;
}

double StatRng::weibull(double shape, double scale) {
    std::weibull_distribution<double> dist(std::max(shape, 1e-15), std::max(scale, 1e-15));
    return dist(engine_);
}

double StatRng::chi2(double df) {
    std::chi_squared_distribution<double> dist(std::max(df, 1e-15));
    return dist(engine_);
}

double StatRng::student_t(double df) {
    std::student_t_distribution<double> dist(std::max(df, 1e-15));
    return dist(engine_);
}

double StatRng::fisher_f(double df1, double df2) {
    std::fisher_f_distribution<double> dist(std::max(df1, 1e-15), std::max(df2, 1e-15));
    return dist(engine_);
}

double StatRng::cauchy(double loc, double scale) {
    std::cauchy_distribution<double> dist(loc, std::max(scale, 1e-15));
    return dist(engine_);
}

double StatRng::laplace(double loc, double scale) {
    const double s = std::max(scale, 0.0);
    const double u = std::clamp(uniform(0.0, 1.0) - 0.5, -0.499999999999, 0.499999999999);
    const double sign = (u < 0.0) ? -1.0 : 1.0;
    return loc - s * sign * std::log(1.0 - 2.0 * std::abs(u));
}

double StatRng::logistic(double loc, double scale) {
    const double s = std::max(scale, 0.0);
    const double u = std::clamp(uniform(0.0, 1.0), 1e-15, 1.0 - 1e-15);
    return loc + s * std::log(u / (1.0 - u));
}

int64_t StatRng::poisson(double lambda) {
    if (lambda <= 0.0) return 0;
    std::poisson_distribution<int64_t> dist(lambda);
    return dist(engine_);
}

int64_t StatRng::binomial(int64_t n, double p) {
    if (n <= 0) return 0;
    std::binomial_distribution<int64_t> dist(n, std::clamp(p, 0.0, 1.0));
    return dist(engine_);
}

bool StatRng::bernoulli(double p) {
    std::bernoulli_distribution dist(std::clamp(p, 0.0, 1.0));
    return dist(engine_);
}

int64_t StatRng::geometric(double p) {
    std::geometric_distribution<int64_t> dist(std::clamp(p, 1e-15, 1.0));
    return dist(engine_);
}

int64_t StatRng::negative_binomial(int64_t r, double p) {
    if (r <= 0) return 0;
    std::negative_binomial_distribution<int64_t> dist(r, std::clamp(p, 1e-15, 1.0));
    return dist(engine_);
}

int64_t StatRng::uniform_int(int64_t lo, int64_t hi) {
    if (hi < lo) std::swap(lo, hi);
    std::uniform_int_distribution<int64_t> dist(lo, hi);
    return dist(engine_);
}

std::vector<double> StatRng::uniform_vec(size_t n, double a, double b) {
    std::vector<double> out(n);
    for (double& v : out) v = uniform(a, b);
    return out;
}

std::vector<double> StatRng::normal_vec(size_t n, double mu, double sigma) {
    std::vector<double> out(n);
    for (double& v : out) v = normal(mu, sigma);
    return out;
}

std::vector<double> StatRng::exponential_vec(size_t n, double rate) {
    std::vector<double> out(n);
    for (double& v : out) v = exponential(rate);
    return out;
}

std::vector<size_t> StatRng::sample_indices(size_t n, size_t k, bool with_replacement) {
    std::vector<size_t> out;
    if (n == 0 || k == 0) return out;

    if (with_replacement) {
        out.resize(k);
        std::uniform_int_distribution<size_t> dist(0, n - 1);
        for (size_t& idx : out) idx = dist(engine_);
        return out;
    }

    const size_t draw_count = std::min(k, n);
    std::vector<size_t> pool(n);
    std::iota(pool.begin(), pool.end(), size_t{0});
    for (size_t i = 0; i < draw_count; ++i) {
        std::uniform_int_distribution<size_t> dist(i, n - 1);
        std::swap(pool[i], pool[dist(engine_)]);
    }
    pool.resize(draw_count);
    return pool;
}

Eigen::MatrixXd StatRng::multivariate_normal(const Eigen::VectorXd& mean,
                                             const Eigen::MatrixXd& cov,
                                             int n) {
    const Eigen::Index d = mean.size();
    if (n <= 0 || d <= 0 || cov.rows() != d || cov.cols() != d) {
        return Eigen::MatrixXd::Zero(std::max(0, n), std::max<Eigen::Index>(0, d));
    }

    const Eigen::MatrixXd sym_cov = 0.5 * (cov + cov.transpose());
    Eigen::MatrixXd factor(d, d);

    Eigen::LLT<Eigen::MatrixXd> llt(sym_cov);
    if (llt.info() == Eigen::Success) {
        factor = llt.matrixL();
    } else {
        // Fallback to LDLT for positive semi-definite / rank-deficient covariance.
        Eigen::LDLT<Eigen::MatrixXd> ldlt(sym_cov);
        const Eigen::VectorXd sqrt_d = ldlt.vectorD().cwiseMax(0.0).cwiseSqrt();
        const Eigen::MatrixXd L = ldlt.matrixL();
        factor = ldlt.transpositionsP().transpose() * L * sqrt_d.asDiagonal();
    }

    Eigen::MatrixXd z(n, d);
    std::normal_distribution<double> ndist(0.0, 1.0);
    for (int i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < d; ++j) {
            z(i, j) = ndist(engine_);
        }
    }

    Eigen::MatrixXd samples = z * factor.transpose();
    samples.rowwise() += mean.transpose();
    return samples;
}

}  // namespace st::math
