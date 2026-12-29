// =============================================================================
//  compare_tolerance.cpp — tolerance limits inside specification limits
// =============================================================================

#include "compare_tolerance.hpp"

#include "st/math/optimize.hpp"
#include "st/math/rng.hpp"

#include <boost/math/special_functions/digamma.hpp>
#include <boost/math/special_functions/trigamma.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace st::proc::cmp_detail {

using st::core::ErrorCode;
using st::core::make_error;

double howe_factor(double coverage, double conf, double n) {
    const double z = st::math::normal_quantile(0.5 + 0.5 * coverage);
    if (std::isinf(n)) return z;
    return z * std::sqrt((n - 1.0) * (1.0 + 1.0 / n) / st::math::chi2_quantile(1.0 - conf, n - 1.0));
}

// P = E[ Phi(sqrt(n) (k S - z)) ],  S = sqrt(chi-squared(n-1) / (n-1)): the noncentral t condition by quadrature, so it
// stays fast for any n. sqrt(n) k is the conf quantile of noncentral t with n - 1 d.f. and noncentrality sqrt(n) z.
double one_sided_factor(double z, double conf, double n) {
    if (std::isinf(n)) return z;
    std::vector<double> s, w;
    sd_ratio_nodes(n - 1.0, s, w);
    const double root = std::sqrt(n);
    const auto reached = [&](double k) {
        double total = 0.0;
        for (std::size_t i = 0; i < s.size(); ++i) total += w[i] * st::math::normal_cdf(root * (k * s[i] - z));
        return total >= conf;
    };
    double hi = std::max(1.0, 2.0 * std::abs(z)), lo = -hi;
    while (!reached(hi) && hi < 1e12) hi *= 2.0;
    while (reached(lo) && lo > -1e12) lo *= 2.0;
    for (int i = 0; i < 100 && hi - lo > 1e-12 * std::max(std::abs(hi), std::abs(lo)); ++i) {
        const double mid = 0.5 * (lo + hi);
        (reached(mid) ? hi : lo) = mid;
    }
    return 0.5 * (lo + hi);
}

namespace {

constexpr double kEulerGamma = 0.57721566490153286061;

// Confidence and coverage of each limit: two-sided limits use alpha/2 and (P+1)/2 on both sides.
struct Side {
    double alpha, p;
};
Side one_side(const ToleranceProblem& t) {
    return t.two_sided ? Side{0.5 * (1.0 - t.conf), 0.5 * (1.0 + t.coverage)} : Side{1.0 - t.conf, t.coverage};
}

// ---- Normal after a transformation y = g(x), g increasing or decreasing --------

class TransformedNormal final : public ToleranceModel {
public:
    explicit TransformedNormal(const ToleranceProblem& t) : t_(t), log_(t.distribution == "lognormal") {
        falling_ = !log_ && t.power < 0.0;
        a_ = forward(falling_ ? t.usl : t.lsl);  // specification limits for y
        b_ = forward(falling_ ? t.lsl : t.usl);
    }
    Inclusion inclusion(int n, double, st::core::JobContext& job, ProgressSpan) const override {
        job.throw_if_cancelled();
        const double k = factor(n), root = std::sqrt(static_cast<double>(n));
        const double room_lo = wants_low() ? (t_.mean - a_) / t_.sd : kInf;
        const double room_hi = wants_high() ? (b_ - t_.mean) / t_.sd : kInf;
        std::vector<double> s, w;
        sd_ratio_nodes(n - 1.0, s, w, k > 0.0 ? (room_lo + room_hi) / (2.0 * k) : kInf);
        double total = 0.0;
        for (std::size_t i = 0; i < s.size(); ++i) {
            const double top = std::isinf(room_hi) ? 1.0 : st::math::normal_cdf(root * (room_hi - k * s[i]));
            const double bottom = std::isinf(room_lo) ? 0.0 : st::math::normal_cdf(-root * (room_lo - k * s[i]));
            total += w[i] * std::max(0.0, top - bottom);
        }
        return {std::min(1.0, total), 0.0};
    }
    [[nodiscard]] std::pair<double, double> limits(double n) const override {
        const double k = factor(n);
        double lo = wants_low() ? backward(t_.mean - k * t_.sd) : kNaN;
        double hi = wants_high() ? backward(t_.mean + k * t_.sd) : kNaN;
        if (falling_) std::swap(lo, hi);
        return {lo, hi};
    }
    [[nodiscard]] double pdf(double x) const override {
        const double u = shifted(x);
        if (!(u > 0.0)) return 0.0;
        const double slope = log_ ? 1.0 / u : std::abs(t_.power) * std::pow(u, t_.power - 1.0);
        return slope * st::math::normal_pdf(log_ ? std::log(u) : std::pow(u, t_.power), t_.mean, t_.sd);
    }
    [[nodiscard]] double quantile(double p) const override { return backward(st::math::normal_quantile(falling_ ? 1.0 - p : p, t_.mean, t_.sd)); }

private:
    // The threshold is the smallest value of a lognormal variable, but is added before a power transformation.
    [[nodiscard]] double shifted(double x) const { return log_ ? x - t_.threshold : x + t_.threshold; }
    [[nodiscard]] double forward(double x) const {
        if (std::isinf(x) && x > 0.0) return falling_ ? 0.0 : kInf;
        const double u = shifted(x);
        if (log_) return u > 0.0 ? std::log(u) : -kInf;
        if (u > 0.0) return std::pow(u, t_.power);
        return falling_ ? kInf : -kInf;
    }
    [[nodiscard]] double backward(double y) const {
        if (log_) return std::exp(y) + t_.threshold;
        if (!(y > 0.0)) return falling_ ? kInf : -t_.threshold;
        return std::pow(y, 1.0 / t_.power) - t_.threshold;
    }
    [[nodiscard]] double factor(double n) const {
        return t_.two_sided ? howe_factor(t_.coverage, t_.conf, n) : one_sided_factor(st::math::normal_quantile(t_.coverage), t_.conf, n);
    }
    [[nodiscard]] bool wants_low() const { return falling_ ? t_.upper : t_.lower; }
    [[nodiscard]] bool wants_high() const { return falling_ ? t_.lower : t_.upper; }

    ToleranceProblem t_;
    bool log_, falling_{false};
    double a_{-kInf}, b_{kInf};
};

// ---- Exponential and Pareto -----------------------------------------------------
//
// 2n (estimated mean) / (true mean) is chi-squared with 2n d.f. The limits are exact:
//   L = threshold - mean 2n ln(P) / chi2(1-alpha; 2n),   U = threshold - mean 2n ln(1-P) / chi2(alpha; 2n).
// Formulas (11) and (12) of the specification have P and 1-P exchanged and lack the minus sign; as printed both limits
// would be negative. This form follows from the chi-squared distribution and agrees with exptol.int of the R package
// tolerance.

class ExponentialModel final : public ToleranceModel {
public:
    explicit ExponentialModel(const ToleranceProblem& t) : t_(t), log_(t.distribution == "pareto"), mean_(log_ ? 1.0 / t.shape : t.scale) {}
    Inclusion inclusion(int n, double, st::core::JobContext& job, ProgressSpan) const override {
        job.throw_if_cancelled();
        const auto [lo, hi] = multipliers(n);  // of (estimated mean / true mean)
        const double df = 2.0 * n;
        const double from = t_.lower ? df * room(t_.lsl) / lo : 0.0;
        const double to = t_.upper ? df * room(t_.usl) / hi : kInf;
        if (!(to > from)) return {};
        const double below = from > 0.0 ? st::math::chi2_cdf(from, df) : 0.0;
        const double above = std::isinf(to) ? 0.0 : chi2_upper(to, df);
        return {std::max(0.0, 1.0 - below - above), 0.0};
    }
    [[nodiscard]] std::pair<double, double> limits(double n) const override {
        const auto [lo, hi] = multipliers(n);
        return {t_.lower ? value(lo) : kNaN, t_.upper ? value(hi) : kNaN};
    }
    [[nodiscard]] double pdf(double x) const override {
        const double r = room(x);
        if (!(r >= 0.0)) return 0.0;
        return std::exp(-r) / mean_ / (log_ ? x : 1.0);
    }
    [[nodiscard]] double quantile(double p) const override { return value(-std::log1p(-p)); }

private:
    // Distance from the threshold in units of the mean
    [[nodiscard]] double room(double x) const {
        if (log_) return x > 0.0 ? std::log(x / t_.threshold) / mean_ : -kInf;
        return (x - t_.threshold) / mean_;
    }
    [[nodiscard]] double value(double r) const { return log_ ? t_.threshold * std::exp(r * mean_) : t_.threshold + r * mean_; }
    [[nodiscard]] std::pair<double, double> multipliers(double n) const {
        const Side s = one_side(t_);
        const double lo = -std::log(s.p), hi = -std::log1p(-s.p);
        if (std::isinf(n)) return {lo, hi};
        return {2.0 * n * lo / st::math::chi2_quantile(1.0 - s.alpha, 2.0 * n), 2.0 * n * hi / st::math::chi2_quantile(s.alpha, 2.0 * n)};
    }
    ToleranceProblem t_;
    bool log_;
    double mean_;
};

// Two-parameter exponential: formulas (13) to (17). With the smallest value and the mean distance from it as estimates,
// n (min - threshold) / scale is exponential and independent of 2n (mean - min) / scale ~ chi-squared(2n - 2).
class ShiftedExponentialModel final : public ToleranceModel {
public:
    explicit ShiftedExponentialModel(const ToleranceProblem& t) : t_(t) {}
    Inclusion inclusion(int n, double, st::core::JobContext& job, ProgressSpan) const override {
        job.throw_if_cancelled();
        const auto [k1, k2] = factors(n);
        const double df = 2.0 * n - 2.0;
        const double low = t_.lower ? n * (t_.lsl - t_.threshold) / t_.scale : -kInf;
        const double high = t_.upper ? n * (t_.usl - t_.threshold) / t_.scale : kInf;
        const double a = st::math::chi2_quantile(1e-13, df), b = st::math::chi2_quantile(1.0 - 1e-13, df);
        // The range is cut where a bound of the exponential variable passes 0
        std::vector<double> cuts = {a, b};
        for (double c : {2.0 * low / k1, 2.0 * high / k2}) {
            if (c > a && c < b) cuts.push_back(c);
        }
        std::sort(cuts.begin(), cuts.end());
        const double log_c = -0.5 * df * std::log(2.0) - std::lgamma(0.5 * df);
        double total = 0.0;
        for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
            if (!(cuts[i + 1] > cuts[i])) continue;
            std::vector<double> g, w;
            gauss_nodes(cuts[i], cuts[i + 1], 24, g, w);
            for (std::size_t j = 0; j < g.size(); ++j) {
                const double from = t_.lower ? std::max(0.0, low - 0.5 * k1 * g[j]) : 0.0;
                const double to = t_.upper ? std::max(0.0, high - 0.5 * k2 * g[j]) : kInf;
                if (to > from) total += w[j] * std::exp(log_c + (0.5 * df - 1.0) * std::log(g[j]) - 0.5 * g[j]) * (std::exp(-from) - std::exp(-to));
            }
        }
        return {std::clamp(total, 0.0, 1.0), 0.0};
    }
    [[nodiscard]] std::pair<double, double> limits(double n) const override {
        const auto [k1, k2] = factors(n);
        return {t_.lower ? t_.threshold + k1 * t_.scale : kNaN, t_.upper ? t_.threshold + k2 * t_.scale : kNaN};
    }
    [[nodiscard]] double pdf(double x) const override { return x >= t_.threshold ? std::exp(-(x - t_.threshold) / t_.scale) / t_.scale : 0.0; }
    [[nodiscard]] double quantile(double p) const override { return t_.threshold - t_.scale * std::log1p(-p); }

private:
    [[nodiscard]] std::pair<double, double> factors(double n) const {
        const Side s = one_side(t_);
        // The printed formula of k1 tends to 1 - P, below the quantile -ln P: the lower limit is conservative for large n.
        if (std::isinf(n)) return {1.0 - s.p, -std::log1p(-s.p)};
        const double k1 = -std::expm1((n * std::log(s.p) - std::log(s.alpha)) / (n - 1.0));
        const double g = 1.71 + 1.57 * std::log(std::log(1.0 / s.alpha));
        const double k2 = n * st::math::chi2_quantile(s.p, 2.0) / st::math::chi2_quantile(s.alpha, 2.0 * n - 2.0) - n * std::pow(g / n, 1.63 + 0.39 * g);
        return {k1, k2};
    }
    ToleranceProblem t_;
};

// ---- Simulated distributions ------------------------------------------------------

class SimulatedModel : public ToleranceModel {
public:
    SimulatedModel(const ToleranceProblem& t, int trials, std::uint64_t seed) : t_(t), side_(one_side(t)), trials_(trials), seed_(seed) {}
    [[nodiscard]] bool simulated() const override { return true; }
    Inclusion inclusion(int n, double target, st::core::JobContext& job, ProgressSpan span) const override {
        return simulate(n, prepare(n), target, job, span, "Simulating samples of n = " + std::to_string(n));
    }

protected:
    using Trial = std::function<bool(std::mt19937_64&, Eigen::ArrayXd&)>;
    Inclusion simulate(int n, const Trial& check, double target, st::core::JobContext& job, ProgressSpan span, const std::string& stage) const {
        // The same stream for a given seed and n, so that a run can be repeated
        std::seed_seq seq{static_cast<std::uint32_t>(seed_), static_cast<std::uint32_t>(seed_ >> 32), static_cast<std::uint32_t>(n)};
        std::mt19937_64 rng(seq);
        Eigen::ArrayXd x(n);
        double inside = 0.0;
        int done = 0;
        const int report = std::max(1, 200000 / n);
        for (; done < trials_;) {
            job.throw_if_cancelled();
            if (span.to > span.from && done % report == 0) job.report_progress(span.from + (span.to - span.from) * done / trials_, stage);
            if (check && check(rng, x)) inside += 1.0;
            ++done;
            if (target >= 0.0 && done >= 400 && done % 200 == 0) {
                const double p = inside / done;
                const double se = std::sqrt(std::max(target * (1.0 - target), 1e-4) / done);
                if (std::abs(p - target) > 4.0 * se) break;
            }
        }
        const double p = inside / done;
        return {p, std::sqrt(p * (1.0 - p) / done)};
    }

    // Draws one sample of size n and tells whether its limits are inside. Empty: there are no limits for this n.
    [[nodiscard]] virtual Trial prepare(int n) const = 0;
    // Fills x with standard exponential values
    static void fill_exponential(std::mt19937_64& rng, Eigen::ArrayXd& x) {
        for (auto& v : x) v = (static_cast<double>(rng() >> 11) + 0.5) * 0x1.0p-53;
        x = -x.log();
    }
    static void fill_uniform(std::mt19937_64& rng, Eigen::ArrayXd& x) {
        for (auto& v : x) v = (static_cast<double>(rng() >> 11) + 0.5) * 0x1.0p-53;
    }
    static double median(Eigen::ArrayXd x) {
        const Eigen::Index m = x.size() / 2;
        std::nth_element(x.data(), x.data() + m, x.data() + x.size());
        if (x.size() % 2 == 1) return x(m);
        return 0.5 * (x(m) + *std::max_element(x.data(), x.data() + m));
    }
    [[nodiscard]] bool inside(double lower, double upper) const { return (!t_.lower || lower >= t_.lsl) && (!t_.upper || upper <= t_.usl); }

    ToleranceProblem t_;
    Side side_;

private:
    int trials_;
    std::uint64_t seed_;
};

// Cauchy: L, U = mode -/+ k scale, formulas (8) to (10)
class CauchyModel final : public SimulatedModel {
public:
    using SimulatedModel::SimulatedModel;
    [[nodiscard]] std::pair<double, double> limits(double n) const override {
        const double k = factor(n);
        return {t_.lower ? t_.location - k * t_.scale : kNaN, t_.upper ? t_.location + k * t_.scale : kNaN};
    }
    // Formulas (8) to (10) use the large-sample variance of the estimates, which is too small for small samples.
    Inclusion simulated_confidence(int n, st::core::JobContext& job, ProgressSpan span) const override {
        const double k = factor(n);
        const Trial check = [this, k](std::mt19937_64& rng, Eigen::ArrayXd& x) {
            const auto [loc, scale] = fit(rng, x);
            const auto cdf = [](double u) { return 0.5 + std::atan(u) / kPi; };
            return (t_.upper ? cdf(loc + k * scale) : 1.0) - (t_.lower ? cdf(loc - k * scale) : 0.0) >= t_.coverage;
        };
        return simulate(n, check, -1.0, job, span, "Simulating the confidence level for n = " + std::to_string(n));
    }
    [[nodiscard]] double pdf(double x) const override {
        const double u = (x - t_.location) / t_.scale;
        return 1.0 / (kPi * t_.scale * (1.0 + u * u));
    }
    [[nodiscard]] double quantile(double p) const override { return t_.location + t_.scale * std::tan(kPi * (p - 0.5)); }

private:
    [[nodiscard]] double factor(double n) const {
        const double c = std::tan(kPi * (side_.p - 0.5));
        return std::isinf(n) ? c : st::math::normal_quantile(1.0 - side_.alpha) * std::sqrt((2.0 + 2.0 * c * c) / n) + c;
    }
    // Mode and scale of a sample of standard values
    static std::pair<double, double> fit(std::mt19937_64& rng, Eigen::ArrayXd& x) {
        fill_uniform(rng, x);
        x = (kPi * (x - 0.5)).tan();
        double loc = median(x), scale = median((x - loc).abs());
        // Each step maximizes the expected likelihood of the equivalent weighted normal model (parameter-expanded
        // EM), so the likelihood never falls; it has one maximum.
        for (int i = 0; i < 500; ++i) {
            const Eigen::ArrayXd w = 1.0 / (1.0 + ((x - loc) / scale).square());
            const double sum = w.sum();
            const double next = (w * x).sum() / sum;
            const double s = std::sqrt((w * (x - next).square()).sum() / sum);
            const double change = std::max(std::abs(next - loc), std::abs(s - scale));
            loc = next;
            scale = s;
            if (change < 1e-7 * scale) break;
        }
        return {loc, scale};
    }
    [[nodiscard]] Trial prepare(int n) const override {
        const double k = factor(n);
        return [this, k](std::mt19937_64& rng, Eigen::ArrayXd& x) {
            const auto [loc, scale] = fit(rng, x);
            const double m = t_.location + t_.scale * loc, h = k * t_.scale * scale;
            return inside(m - h, m + h);
        };
    }
};

// Laplace: L, U = location -/+ k scale with the median and the mean distance from it as estimates. Formula (22) of the
// specification, as printed, takes the root of a negative number for the usual P; the k used here solves
// n (k - c)^2 = z^2 (1 + k^2), c = -ln(2(1 - P)), which is the condition it approximates (Bain and Engelhardt, 1973) and
// the formula of laptol.int in the R package tolerance.
class LaplaceModel final : public SimulatedModel {
public:
    using SimulatedModel::SimulatedModel;
    [[nodiscard]] std::pair<double, double> limits(double n) const override {
        const double k = factor(n);
        return {t_.lower ? t_.location - k * t_.scale : kNaN, t_.upper ? t_.location + k * t_.scale : kNaN};
    }
    [[nodiscard]] double pdf(double x) const override { return 0.5 / t_.scale * std::exp(-std::abs(x - t_.location) / t_.scale); }
    [[nodiscard]] double quantile(double p) const override { return t_.location + t_.scale * (p < 0.5 ? std::log(2.0 * p) : -std::log(2.0 * (1.0 - p))); }

private:
    [[nodiscard]] double factor(double n) const {
        const double c = -std::log(2.0 * (1.0 - side_.p));
        if (std::isinf(n)) return c;
        const double z = st::math::normal_quantile(1.0 - side_.alpha);
        const double root = n * (1.0 + c * c) - z * z;
        return n > z * z && root >= 0.0 ? (n * c + z * std::sqrt(root)) / (n - z * z) : kNaN;
    }
    [[nodiscard]] Trial prepare(int n) const override {
        const double k = factor(n);
        if (std::isnan(k)) return {};
        return [this, k](std::mt19937_64& rng, Eigen::ArrayXd& x) {
            fill_uniform(rng, x);
            x = (x < 0.5).select((2.0 * x).log(), -(2.0 * (1.0 - x)).log());
            const double loc = median(x), scale = (x - loc).abs().mean();
            const double m = t_.location + t_.scale * loc, h = k * t_.scale * scale;
            return inside(m - h, m + h);
        };
    }
};

// Maximum likelihood for the smallest extreme value distribution, F(z) = 1 - exp(-exp((z - mode) / scale)).
struct SevFit {
    double mode{0.0};
    double rate{1.0};  // 1 / scale
    double loglik{0.0};
};
SevFit fit_sev(const Eigen::ArrayXd& z) {
    const double n = static_cast<double>(z.size());
    const double mean = z.mean();
    const Eigen::ArrayXd d = z - z.maxCoeff();
    const double shift = mean - z.maxCoeff();
    double t = kPi / std::sqrt(6.0 * (z - mean).square().mean());
    double s0 = n;
    for (int i = 0; i < 100; ++i) {
        const Eigen::ArrayXd e = (t * d).exp();
        s0 = e.sum();
        const double m1 = (e * d).sum() / s0, m2 = (e * d.square()).sum() / s0;
        const double g = 1.0 / t + shift - m1;                 // falls as t rises
        const double step = g / (1.0 / (t * t) + m2 - m1 * m1);
        const double next = std::clamp(t + step, 0.2 * t, 5.0 * t);
        const bool last = std::abs(next - t) < 1e-9 * t;
        t = next;
        if (last) break;
    }
    s0 = (t * d).exp().sum();
    SevFit f;
    f.rate = t;
    f.mode = z.maxCoeff() + std::log(s0 / n) / t;
    f.loglik = n * (std::log(t) + t * (mean - f.mode) - 1.0);
    return f;
}

// Largest and smallest extreme value: formulas (23) to (26). The smallest is the mirror image of the largest.
class ExtremeValueModel final : public SimulatedModel {
public:
    ExtremeValueModel(const ToleranceProblem& t, int trials, std::uint64_t seed)
        : SimulatedModel(t, trials, seed), largest_(t.distribution == "largest extreme value") {}
    [[nodiscard]] std::pair<double, double> limits(double n) const override {
        const auto [a, b] = factors(n);
        return {t_.lower ? t_.location + a * t_.scale : kNaN, t_.upper ? t_.location + b * t_.scale : kNaN};
    }
    [[nodiscard]] double pdf(double x) const override {
        const double u = (largest_ ? -1.0 : 1.0) * (x - t_.location) / t_.scale;
        const double e = std::exp(u);
        return std::isfinite(e) ? e * std::exp(-e) / t_.scale : 0.0;
    }
    [[nodiscard]] double quantile(double p) const override { return t_.location + t_.scale * standard_quantile(p); }

private:
    [[nodiscard]] double standard_quantile(double p) const { return largest_ ? -std::log(-std::log(p)) : std::log(-std::log1p(-p)); }
    // Limits are mode + factor * scale. t*(q; ncp) / sqrt(n - 1) with ncp = sqrt(n) z is the one-sided normal factor.
    [[nodiscard]] std::pair<double, double> factors(double n) const {
        const double below = standard_quantile(1.0 - side_.p), above = standard_quantile(side_.p);
        if (std::isinf(n)) return {below, above};
        const double c = std::sqrt(n / (n - 1.0));
        return {t_.lower ? c * one_sided_factor(below, side_.alpha, n) : kNaN, t_.upper ? c * one_sided_factor(above, 1.0 - side_.alpha, n) : kNaN};
    }
    [[nodiscard]] Trial prepare(int n) const override {
        const auto f = factors(n);
        return [this, f](std::mt19937_64& rng, Eigen::ArrayXd& x) {
            fill_exponential(rng, x);
            x = x.log();
            const SevFit e = fit_sev(x);
            const double loc = t_.location + t_.scale * (largest_ ? -e.mode : e.mode), scale = t_.scale / e.rate;
            return inside(loc + f.first * scale, loc + f.second * scale);
        };
    }
    bool largest_;
};

// Weibull: likelihood ratio limits for the percentiles, as in the Weibull Analysis document. The logarithms follow a
// smallest extreme value distribution, here in the standard form (mode 0, scale 1).
class WeibullModel final : public SimulatedModel {
public:
    WeibullModel(const ToleranceProblem& t, int trials, std::uint64_t seed)
        : SimulatedModel(t, trials, seed), cutoff_(st::math::chi2_quantile(1.0 - 2.0 * side_.alpha, 1.0)),
          w_low_(std::log(-std::log(side_.p))), w_high_(std::log(-std::log1p(-side_.p))) {}
    // The ratio is that of the expected log-likelihoods, since there is no sample to take it from.
    [[nodiscard]] std::pair<double, double> limits(double n) const override {
        const auto solve = [&](double w, double direction) {
            if (std::isinf(n) || cutoff_ <= 0.0) return value(w);
            const auto ratio = [&](double c) {
                const auto minus = [&](double log_t) {
                    const double t = std::exp(log_t);
                    return -(log_t - t * (kEulerGamma + c) + w - std::exp(w - t * c + std::lgamma(1.0 + t)));
                };
                const auto best = st::math::minimize_1d(minus, -6.0, 3.0, 1e-10, 300);
                return 2.0 * n * (best.fval - kEulerGamma - 1.0);
            };
            double near = w, far = w + direction;
            for (int i = 0; i < 60 && ratio(far) < cutoff_; ++i) far = w + 2.0 * (far - w);
            for (int i = 0; i < 100 && std::abs(far - near) > 1e-10; ++i) {
                const double mid = 0.5 * (near + far);
                (ratio(mid) < cutoff_ ? near : far) = mid;
            }
            return value(0.5 * (near + far));
        };
        return {t_.lower ? solve(w_low_, -1.0) : kNaN, t_.upper ? solve(w_high_, 1.0) : kNaN};
    }
    [[nodiscard]] double pdf(double x) const override { return x > t_.threshold ? st::math::weibull_pdf(x - t_.threshold, t_.shape, t_.scale) : 0.0; }
    [[nodiscard]] double quantile(double p) const override { return t_.threshold + st::math::weibull_quantile(p, t_.shape, t_.scale); }

private:
    [[nodiscard]] double standard(double x) const { return x > t_.threshold ? t_.shape * std::log((x - t_.threshold) / t_.scale) : -kInf; }
    [[nodiscard]] double value(double z) const { return t_.threshold + t_.scale * std::exp(z / t_.shape); }
    // Whether the percentile with standard value w can be c: likelihood ratio at most the cutoff
    [[nodiscard]] bool plausible(const Eigen::ArrayXd& z, const SevFit& f, double w, double c) const {
        const double n = static_cast<double>(z.size());
        const double top = z.maxCoeff() - c;
        const Eigen::ArrayXd d = z - c;
        const double sum = d.sum();
        double t = f.rate;
        // log-likelihood in t = 1 / scale is concave: n ln t + t sum(d) + n w - e^w sum(e^(t d))
        for (int i = 0; i < 100; ++i) {
            if (w + t * top > 600.0) {
                t *= 0.5;
                continue;
            }
            const Eigen::ArrayXd e = (w + t * d).exp();
            const double g = n / t + sum - (e * d).sum();
            const double step = g / (n / (t * t) + (e * d.square()).sum());
            const double next = std::clamp(t + step, 0.2 * t, 5.0 * t);
            const bool last = std::abs(next - t) < 1e-9 * t;
            t = next;
            if (last) break;
        }
        const double loglik = n * std::log(t) + t * sum + n * w - (w + t * d).exp().sum();
        return 2.0 * (f.loglik - loglik) < cutoff_;
    }
    [[nodiscard]] Trial prepare(int) const override {
        const double low = t_.lower ? standard(t_.lsl) : -kInf, high = t_.upper ? standard(t_.usl) : kInf;
        return [this, low, high](std::mt19937_64& rng, Eigen::ArrayXd& x) {
            fill_exponential(rng, x);
            x = x.log();
            const SevFit f = fit_sev(x);
            // Inside when the specification limit is beyond the estimated percentile and not a plausible value for it
            if (std::isfinite(low) && (low > f.mode + w_low_ / f.rate || plausible(x, f, w_low_, low))) return false;
            if (std::isfinite(high) && (high < f.mode + w_high_ / f.rate || plausible(x, f, w_high_, high))) return false;
            return true;
        };
    }
    double cutoff_, w_low_, w_high_;
};

// Gamma: the cube root is taken as normal with the mean and variance of formulas (18) and (19)
class GammaModel final : public SimulatedModel {
public:
    using SimulatedModel::SimulatedModel;
    [[nodiscard]] std::pair<double, double> limits(double n) const override { return from_estimates(t_.shape, t_.scale, factor(n)); }
    [[nodiscard]] double pdf(double x) const override {
        const double u = (x - t_.threshold) / t_.scale;
        return u > 0.0 ? std::exp((t_.shape - 1.0) * std::log(u) - u - std::lgamma(t_.shape)) / t_.scale : 0.0;
    }
    [[nodiscard]] double quantile(double p) const override { return t_.threshold + st::math::gamma_quantile(p, t_.shape, t_.scale); }

private:
    [[nodiscard]] double factor(double n) const {
        return t_.two_sided ? howe_factor(t_.coverage, t_.conf, n) : one_sided_factor(st::math::normal_quantile(t_.coverage), t_.conf, n);
    }
    [[nodiscard]] std::pair<double, double> from_estimates(double shape, double scale, double k) const {
        const double g = std::lgamma(shape);
        const double m = std::exp(std::lgamma(shape + 1.0 / 3.0) - g);
        const double s = std::sqrt(std::max(0.0, std::exp(std::lgamma(shape + 2.0 / 3.0) - g) - m * m));
        const auto value = [&](double y) { return t_.threshold + scale * std::pow(std::max(0.0, y), 3.0); };
        return {t_.lower ? value(m - k * s) : kNaN, t_.upper ? value(m + k * s) : kNaN};
    }
    [[nodiscard]] Trial prepare(int n) const override {
        const double k = factor(n);
        return [this, k](std::mt19937_64& rng, Eigen::ArrayXd& x) {
            std::gamma_distribution<double> draw(t_.shape, 1.0);
            for (auto& v : x) v = std::max(draw(rng), 1e-300);
            const double mean = x.mean();
            const double s = std::log(mean) - x.log().mean();
            if (!(s > 0.0)) return false;
            // ln(a) - digamma(a) = s
            double a = (3.0 - s + std::sqrt((s - 3.0) * (s - 3.0) + 24.0 * s)) / (12.0 * s);
            for (int i = 0; i < 50; ++i) {
                const double f = std::log(a) - boost::math::digamma(a) - s;
                const double next = std::clamp(a - f / (1.0 / a - boost::math::trigamma(a)), 0.2 * a, 5.0 * a);
                const bool last = std::abs(next - a) < 1e-10 * a;
                a = next;
                if (last) break;
            }
            const auto [lo, hi] = from_estimates(a, t_.scale * mean / a, k);
            return inside(lo, hi);
        };
    }
};

}  // namespace

const std::vector<std::string>& tolerance_distributions() {
    static const std::vector<std::string> d = {"cauchy", "exponential", "exponential (2-parameter)", "gamma", "laplace", "largest extreme value",
                                               "lognormal", "normal after transformation", "pareto", "smallest extreme value", "weibull"};
    return d;
}

st::core::Result<std::unique_ptr<ToleranceModel>> make_tolerance_model(const ToleranceProblem& p, int trials, std::uint64_t seed) {
    using Pointer = std::unique_ptr<ToleranceModel>;
    const std::string& d = p.distribution;
    const auto positive = [](double v, const char* name) { return make_error(ErrorCode::InvalidArgument, std::string(name) + " must be more than 0 (now " + fmt_num(v) + ")"); };
    const bool logs = d == "lognormal", power = d == "normal after transformation";
    if (logs || power) {
        if (!(p.sd > 0.0)) return positive(p.sd, "StdDev");
        if (power && p.power == 0.0) return make_error(ErrorCode::InvalidArgument, "Power must not be 0; use Distribution = lognormal for a logarithm");
        if (power && !(p.mean > 0.0)) {
            return make_error(ErrorCode::InvalidArgument, "Mean and StdDev describe the transformed values, so Mean must be more than 0");
        }
        return Pointer(std::make_unique<TransformedNormal>(p));
    }
    const bool shaped = d == "gamma" || d == "weibull" || d == "pareto";
    if (shaped && !(p.shape > 0.0)) return positive(p.shape, "Shape");
    if (d != "pareto" && !(p.scale > 0.0)) return positive(p.scale, "Scale");
    if (d == "pareto" && !(p.threshold > 0.0)) return positive(p.threshold, "Threshold");
    if (d == "exponential" || d == "pareto") return Pointer(std::make_unique<ExponentialModel>(p));
    if (d == "exponential (2-parameter)") return Pointer(std::make_unique<ShiftedExponentialModel>(p));
    if (d == "cauchy") return Pointer(std::make_unique<CauchyModel>(p, trials, seed));
    if (d == "laplace") return Pointer(std::make_unique<LaplaceModel>(p, trials, seed));
    if (d == "weibull") return Pointer(std::make_unique<WeibullModel>(p, trials, seed));
    if (d == "gamma") return Pointer(std::make_unique<GammaModel>(p, trials, seed));
    return Pointer(std::make_unique<ExtremeValueModel>(p, trials, seed));
}

}  // namespace st::proc::cmp_detail
