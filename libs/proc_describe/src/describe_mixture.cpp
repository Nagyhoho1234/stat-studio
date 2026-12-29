#include "describe_mixture.hpp"

#include <boost/math/special_functions/digamma.hpp>
#include <boost/math/special_functions/trigamma.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <random>

namespace st::proc::detail {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kMinVariance = 1e-8;    // of standardized data; keeps a collapsing component computable
constexpr double kCollapsedSd = 1e-3;    // component SD / SD of all data
constexpr double kRidge = 1e-6;          // bivariate: keeps a collapsing covariance matrix invertible
constexpr double kLogSqrt2Pi = 0.91893853320467274178;

struct Sample {
    MixFamily family{MixFamily::Normal};  // Normal, Weibull or Gamma
    std::vector<double> x;
    std::vector<double> lx;  // logarithms; empty for Normal
    double sd{1.0};
};

using Param = std::array<double, 2>;

struct Component {
    double w{0.5};
    Param p{0.0, 1.0};
    double c0{0.0};  // cached terms of the log density
    double c1{0.0};
};

void prepare(MixFamily f, Component& c) {
    if (f == MixFamily::Normal) {
        c.c0 = -kLogSqrt2Pi - std::log(c.p[1]);
        c.c1 = 1.0 / c.p[1];
    } else if (f == MixFamily::Weibull) {
        c.c1 = std::log(c.p[1]);
        c.c0 = std::log(c.p[0]) - c.c1;
    } else {
        c.c1 = std::log(c.p[1]);
        c.c0 = -std::lgamma(c.p[0]) - c.p[0] * c.c1;
    }
}

double log_density(MixFamily f, const Component& c, double x, double lx) {
    if (f == MixFamily::Normal) {
        const double z = (x - c.p[0]) * c.c1;
        return c.c0 - 0.5 * z * z;
    }
    if (f == MixFamily::Weibull) {
        const double u = lx - c.c1;
        return c.c0 + (c.p[0] - 1.0) * u - std::exp(c.p[0] * u);
    }
    return c.c0 + (c.p[0] - 1.0) * lx - x / c.p[1];
}

// Root of an increasing function of log(shape), by Newton steps kept inside a bracket.
double solve_shape(double start, const std::function<std::pair<double, double>(double)>& f) {
    double lo = std::log(1e-3), hi = std::log(1e7);
    double t = std::clamp(std::log(start), lo, hi);
    for (int i = 0; i < 100; ++i) {
        const double k = std::exp(t);
        const auto [v, d] = f(k);
        if (v > 0.0) hi = t; else lo = t;
        double next = t - v / (d * k);
        if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
        if (std::abs(next - t) < 1e-11) return std::exp(next);
        t = next;
    }
    return std::exp(t);
}

// Weighted maximum likelihood estimates of one component. r: membership probabilities, sum sr.
Param estimate(const Sample& s, const double* r, double sr, const Param& old) {
    const std::size_t n = s.x.size();
    double m = 0.0;
    for (std::size_t i = 0; i < n; ++i) m += r[i] * s.x[i];
    m /= sr;
    if (s.family == MixFamily::Normal) {
        double v = 0.0;
        for (std::size_t i = 0; i < n; ++i) v += r[i] * (s.x[i] - m) * (s.x[i] - m);
        return {m, std::sqrt(std::max(v / sr, kMinVariance))};
    }
    double ml = 0.0;
    double top = -kInf;
    for (std::size_t i = 0; i < n; ++i) {
        ml += r[i] * s.lx[i];
        if (r[i] > 1e-300) top = std::max(top, s.lx[i]);
    }
    ml /= sr;
    if (s.family == MixFamily::Gamma) {
        const double d = std::log(m) - ml;  // = ln a - digamma(a), decreasing in a
        const double a = solve_shape(std::clamp(old[0], 1e-3, 1e7), [&](double k) {
            return std::pair{d - (std::log(k) - boost::math::digamma(k)), boost::math::trigamma(k) - 1.0 / k};
        });
        return {a, m / a};
    }
    double s0 = 0.0;
    const double k = solve_shape(std::clamp(old[0], 1e-3, 1e7), [&](double shape) {
        double s1 = 0.0, s2 = 0.0;
        s0 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (!(r[i] > 1e-300)) continue;  // may lie far beyond top, where the power overflows
            const double u = s.lx[i] - top;
            const double e = r[i] * std::exp(shape * u);
            s0 += e;
            s1 += e * u;
            s2 += e * u * u;
        }
        const double a = s1 / s0;
        return std::pair{a - 1.0 / shape - (ml - top), s2 / s0 - a * a + 1.0 / (shape * shape)};
    });
    s0 = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (r[i] > 1e-300) s0 += r[i] * std::exp(k * (s.lx[i] - top));
    }
    return {k, std::exp(top + std::log(s0 / sr) / k)};
}

std::pair<double, double> mean_sd(MixFamily f, const Param& p) {
    if (f == MixFamily::Normal) return {p[0], p[1]};
    if (f == MixFamily::Gamma) return {p[0] * p[1], std::sqrt(p[0]) * p[1]};
    if (f == MixFamily::Lognormal) {
        const double m = std::exp(p[0] + 0.5 * p[1] * p[1]);
        return {m, m * std::sqrt(std::expm1(p[1] * p[1]))};
    }
    const double g1 = std::lgamma(1.0 + 1.0 / p[0]);
    const double g2 = std::lgamma(1.0 + 2.0 / p[0]);
    const double m = p[1] * std::exp(g1);
    return {m, m * std::sqrt(std::max(0.0, std::expm1(g2 - 2.0 * g1)))};
}

// ---- Models seen by the EM engine ---------------------------------------------

struct UniModel {
    const Sample& s;
    using Comp = Component;
    [[nodiscard]] std::size_t n() const { return s.x.size(); }
    [[nodiscard]] double log_pdf(const Comp& c, std::size_t i) const {
        return log_density(s.family, c, s.x[i], s.lx.empty() ? 0.0 : s.lx[i]);
    }
    void update(Comp& c, const double* r, double sr) const {
        c.p = estimate(s, r, sr, c.p);
        prepare(s.family, c);
    }
    [[nodiscard]] MixQuality quality(const Comp& c) const {
        if (mean_sd(s.family, c.p).second < kCollapsedSd * s.sd) return MixQuality::Collapsed;
        return c.w * static_cast<double>(n()) < 2.5 ? MixQuality::TinyComponent : MixQuality::Good;
    }
    [[nodiscard]] Comp blank() const {
        Comp c;
        c.p = {s.family == MixFamily::Normal ? 0.0 : 2.0, 1.0};
        return c;
    }
    [[nodiscard]] double distance2(std::size_t i, std::size_t j) const {
        const double d = s.x[i] - s.x[j];
        return d * d;
    }
    [[nodiscard]] double distance2(std::size_t i, const std::array<double, 2>& c) const {
        const double d = s.x[i] - c[0];
        return d * d;
    }
    [[nodiscard]] std::array<double, 2> point(std::size_t i) const { return {s.x[i], 0.0}; }
};

struct BivFitComp {
    double w{0.5};
    Eigen::Vector2d mu{0.0, 0.0};
    Eigen::Matrix2d cov = Eigen::Matrix2d::Identity();
    double a{1.0}, b{0.0}, d{1.0};  // inverse covariance
    double c0{0.0};
};

void prepare(BivFitComp& c) {
    const double det = std::max(c.cov.determinant(), 1e-24);
    c.a = c.cov(1, 1) / det;
    c.d = c.cov(0, 0) / det;
    c.b = -c.cov(0, 1) / det;
    c.c0 = -2.0 * kLogSqrt2Pi - 0.5 * std::log(det);
}

struct BivModel {
    const std::vector<double>& x;
    const std::vector<double>& y;
    using Comp = BivFitComp;
    [[nodiscard]] std::size_t n() const { return x.size(); }
    [[nodiscard]] double log_pdf(const Comp& c, std::size_t i) const {
        const double dx = x[i] - c.mu(0), dy = y[i] - c.mu(1);
        return c.c0 - 0.5 * (c.a * dx * dx + 2.0 * c.b * dx * dy + c.d * dy * dy);
    }
    void update(Comp& c, const double* r, double sr) const {
        double mx = 0.0, my = 0.0;
        for (std::size_t i = 0; i < n(); ++i) {
            mx += r[i] * x[i];
            my += r[i] * y[i];
        }
        c.mu = {mx / sr, my / sr};
        double sxx = 0.0, sxy = 0.0, syy = 0.0;
        for (std::size_t i = 0; i < n(); ++i) {
            const double dx = x[i] - c.mu(0), dy = y[i] - c.mu(1);
            sxx += r[i] * dx * dx;
            sxy += r[i] * dx * dy;
            syy += r[i] * dy * dy;
        }
        c.cov << sxx / sr + kRidge, sxy / sr, sxy / sr, syy / sr + kRidge;
        prepare(c);
    }
    [[nodiscard]] MixQuality quality(const Comp& c) const {
        const double v = std::min(c.cov(0, 0), c.cov(1, 1));
        if (v < 3.0 * kRidge || c.cov.determinant() / (c.cov(0, 0) * c.cov(1, 1)) < 3.0 * kRidge) return MixQuality::Collapsed;
        return c.w * static_cast<double>(n()) < 3.5 ? MixQuality::TinyComponent : MixQuality::Good;
    }
    [[nodiscard]] Comp blank() const { return {}; }
    [[nodiscard]] double distance2(std::size_t i, std::size_t j) const { return distance2(i, point(j)); }
    [[nodiscard]] double distance2(std::size_t i, const std::array<double, 2>& c) const {
        return (x[i] - c[0]) * (x[i] - c[0]) + (y[i] - c[1]) * (y[i] - c[1]);
    }
    [[nodiscard]] std::array<double, 2> point(std::size_t i) const { return {x[i], y[i]}; }
};

// ---- EM engine -------------------------------------------------------------------

template <typename Model>
struct Solution {
    std::vector<typename Model::Comp> comp;
    MixQualityReport rep;
};

template <typename Model>
class Engine {
public:
    Engine(const Model& model, const MixOptions& o, const st::core::JobContext& job)
        : m_(model), o_(o), job_(job), n_(model.n()), k_(static_cast<std::size_t>(o.components)), r_(k_, std::vector<double>(n_)) {}

    // first: the start tried before the others; ties are resolved in its favour.
    Solution<Model> fit(std::vector<typename Model::Comp> first) {
        std::vector<Solution<Model>> starts;
        if (o_.init == MixInit::Auto || k_ == 1) starts.push_back({std::move(first), {}});
        if (k_ > 1) {
            std::mt19937_64 rng(o_.seed);
            if (o_.init == MixInit::Auto || o_.init == MixInit::KMeans) {
                for (int i = 0; i < (o_.init == MixInit::Auto ? 1 : 5); ++i) starts.push_back(from_centers(kmeans(spread_centers(rng))));
            }
            if (o_.init != MixInit::KMeans) append_random(starts, rng);
        }
        Solution<Model> best;
        bool have = false;
        int collapsed = 0;
        for (auto& s : starts) {
            iterate(s, o_.max_iter);
            if (s.rep.quality == MixQuality::Collapsed) ++collapsed;
            if (!std::isfinite(s.rep.log_likelihood)) continue;
            const double margin = 1e-6 * (1.0 + std::abs(s.rep.log_likelihood));
            if (!have || s.rep.quality < best.rep.quality ||
                (s.rep.quality == best.rep.quality && s.rep.log_likelihood > best.rep.log_likelihood + margin)) {
                best = std::move(s);
                have = true;
            }
        }
        best.rep.starts = static_cast<int>(starts.size());
        best.rep.starts_collapsed = collapsed;
        if (!have) best.rep.log_likelihood = -kInf;
        return best;
    }

    // Continues from the best solution found on a part of the data.
    Solution<Model> refine(Solution<Model> s) {
        const MixQualityReport part = s.rep;
        s.rep = {};
        iterate(s, o_.max_iter);
        s.rep.starts = part.starts;
        s.rep.starts_collapsed = part.starts_collapsed;
        return s;
    }

private:
    using Centers = std::vector<std::array<double, 2>>;

    double e_step(const std::vector<typename Model::Comp>& c, double* entropy = nullptr) {
        std::vector<double> lw(k_), lp(k_);
        for (std::size_t j = 0; j < k_; ++j) lw[j] = std::log(std::max(c[j].w, 1e-12));
        double ll = 0.0, h = 0.0;
        for (std::size_t i = 0; i < n_; ++i) {
            double top = -kInf;
            for (std::size_t j = 0; j < k_; ++j) {
                lp[j] = lw[j] + m_.log_pdf(c[j], i);
                top = std::max(top, lp[j]);
            }
            if (!std::isfinite(top)) return -kInf;
            double sum = 0.0;
            for (std::size_t j = 0; j < k_; ++j) sum += (r_[j][i] = std::exp(lp[j] - top));
            for (std::size_t j = 0; j < k_; ++j) {
                const double t = (r_[j][i] /= sum);
                if (entropy && t > 0.0) h -= t * std::log(t);
            }
            ll += top + std::log(sum);
        }
        if (entropy) *entropy = h;
        return ll;
    }

    void m_step(std::vector<typename Model::Comp>& c) {
        for (std::size_t j = 0; j < k_; ++j) {
            const double sr = std::accumulate(r_[j].begin(), r_[j].end(), 0.0);
            c[j].w = std::max(sr, 1e-9) / static_cast<double>(n_);
            if (sr > 1e-300) m_.update(c[j], r_[j].data(), sr);  // a component without members keeps its parameters
        }
    }

    void iterate(Solution<Model>& s, int max_iter) {
        double prev = -kInf;
        for (int it = 0; it < max_iter; ++it) {
            job_.throw_if_cancelled();
            ++s.rep.iterations;
            const double ll = e_step(s.comp);
            s.rep.log_likelihood = ll;
            if (!std::isfinite(ll)) return;
            m_step(s.comp);
            if (std::abs(ll - prev) < o_.tol * (1.0 + std::abs(ll))) {
                s.rep.converged = true;
                break;
            }
            prev = ll;
        }
        s.rep.log_likelihood = e_step(s.comp, &s.rep.entropy);
        s.rep.quality = MixQuality::Good;
        if (k_ > 1) {
            for (const auto& c : s.comp) s.rep.quality = std::max(s.rep.quality, m_.quality(c));
        }
    }

    // Starting centers that are far apart (k-means++ seeding).
    Centers spread_centers(std::mt19937_64& rng) {
        Centers c{m_.point(index(rng))};
        std::vector<double> d(n_, kInf);
        while (c.size() < k_) {
            double total = 0.0;
            for (std::size_t i = 0; i < n_; ++i) total += (d[i] = std::min(d[i], m_.distance2(i, c.back())));
            double u = uniform(rng) * total;
            std::size_t pick = 0;
            while (pick + 1 < n_ && (u -= d[pick]) > 0.0) ++pick;
            c.push_back(m_.point(pick));
        }
        return c;
    }

    std::size_t nearest(std::size_t i, const Centers& c) const {
        std::size_t best = 0;
        double d = kInf;
        for (std::size_t j = 0; j < c.size(); ++j) {
            const double v = m_.distance2(i, c[j]);
            if (v < d) {
                d = v;
                best = j;
            }
        }
        return best;
    }

    Centers kmeans(Centers c) {
        for (int it = 0; it < 50; ++it) {
            job_.throw_if_cancelled();
            Centers sum(k_, {0.0, 0.0});
            std::vector<double> count(k_, 0.0);
            for (std::size_t i = 0; i < n_; ++i) {
                const std::size_t j = nearest(i, c);
                const auto p = m_.point(i);
                sum[j][0] += p[0];
                sum[j][1] += p[1];
                count[j] += 1.0;
            }
            double moved = 0.0;
            for (std::size_t j = 0; j < k_; ++j) {
                if (count[j] == 0.0) continue;
                const std::array<double, 2> next{sum[j][0] / count[j], sum[j][1] / count[j]};
                moved = std::max({moved, std::abs(next[0] - c[j][0]), std::abs(next[1] - c[j][1])});
                c[j] = next;
            }
            if (moved < 1e-9) break;
        }
        return c;
    }

    // Estimates from the partition by nearest center, softened so that no component starts collapsed.
    Solution<Model> from_centers(const Centers& c) {
        const double soft = 0.1 / static_cast<double>(k_);
        for (std::size_t i = 0; i < n_; ++i) {
            const std::size_t best = nearest(i, c);
            for (std::size_t j = 0; j < k_; ++j) r_[j][i] = (j == best ? 0.9 : 0.0) + soft;
        }
        Solution<Model> s;
        s.comp.assign(k_, m_.blank());
        m_step(s.comp);
        return s;
    }

    void append_random(std::vector<Solution<Model>>& starts, std::mt19937_64& rng) {
        const double work = static_cast<double>(n_ * k_);
        const int tries = static_cast<int>(std::clamp(4e5 / work, 5.0, 50.0));
        const std::size_t keep = static_cast<std::size_t>(std::clamp(4e5 / work, 2.0, o_.init == MixInit::Auto ? 6.0 : 8.0));
        std::vector<Solution<Model>> pool;
        for (int t = 0; t < tries; ++t) {
            job_.throw_if_cancelled();
            auto s = from_centers(spread_centers(rng));
            const int shorts = o_.init == MixInit::EmEM ? 10 : 0;
            for (int it = 0; it < shorts && std::isfinite(e_step(s.comp)); ++it) m_step(s.comp);
            s.rep.log_likelihood = e_step(s.comp);
            if (std::isfinite(s.rep.log_likelihood)) pool.push_back(std::move(s));
        }
        std::stable_sort(pool.begin(), pool.end(),
                         [](const auto& a, const auto& b) { return a.rep.log_likelihood > b.rep.log_likelihood; });
        for (std::size_t i = 0; i < std::min(keep, pool.size()); ++i) starts.push_back(std::move(pool[i]));
    }

    static double uniform(std::mt19937_64& rng) { return static_cast<double>(rng() >> 11) * 0x1.0p-53; }
    std::size_t index(std::mt19937_64& rng) const { return std::min(n_ - 1, static_cast<std::size_t>(uniform(rng) * static_cast<double>(n_))); }

    const Model& m_;
    const MixOptions& o_;
    const st::core::JobContext& job_;
    std::size_t n_;
    std::size_t k_;
    std::vector<std::vector<double>> r_;
};

// Large samples: the starts are compared on a random part of the data, and only the best is fitted to all of it.
constexpr std::size_t kStartSample = 3000;

std::vector<std::size_t> start_rows(std::size_t n, std::uint64_t seed) {
    std::vector<std::size_t> rows(n);
    std::iota(rows.begin(), rows.end(), std::size_t{0});
    std::mt19937_64 rng(seed);
    for (std::size_t i = 0; i < kStartSample; ++i) std::swap(rows[i], rows[i + rng() % (n - i)]);
    rows.resize(kStartSample);
    std::sort(rows.begin(), rows.end());
    return rows;
}

st::core::Error could_not_fit() {
    return st::core::make_error(st::core::ErrorCode::ConvergenceFailed, "The mixture model could not be fitted");
}

std::optional<st::core::Error> check_options(const MixOptions& o, std::size_t n) {
    if (o.max_iter < 1) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "max_iter must be at least 1");
    if (o.components < 1 || o.components > kMaxMixtureComponents) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "The number of components must be between 1 and " + std::to_string(kMaxMixtureComponents));
    }
    if (!(o.tol > 0.0)) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "The tolerance must be positive");
    if (static_cast<std::size_t>(o.components) >= n) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData, "More observations than components are required");
    }
    return std::nullopt;
}

// Quantiles used to start K components; for K = 2 these are the quartiles.
std::vector<double> start_quantiles(const std::vector<double>& x, std::size_t k) {
    const auto stats = st::math::compute_summary_stats(x);
    if (k == 2) return {stats.q1, stats.q3};
    const auto sorted = st::math::clean_and_sort(x);
    std::vector<double> q;
    for (std::size_t j = 0; j < k; ++j) {
        q.push_back(st::math::percentile_sorted(sorted, 100.0 * (static_cast<double>(j) + 0.5) / static_cast<double>(k)));
    }
    return q;
}

}  // namespace

const char* family_label(MixFamily f) {
    switch (f) {
        case MixFamily::Lognormal: return "Lognormal";
        case MixFamily::Weibull: return "Weibull";
        case MixFamily::Gamma: return "Gamma";
        case MixFamily::Normal: break;
    }
    return "Normal";
}

const char* family_param(MixFamily f, int which) {
    if (f == MixFamily::Normal) return which == 0 ? "mean" : "std_dev";
    if (f == MixFamily::Lognormal) return which == 0 ? "mu_log" : "sigma_log";
    return which == 0 ? "shape" : "scale";
}

st::core::Result<UniMixture> fit_uni_mixture(const std::vector<double>& x, MixFamily family, const MixOptions& o,
                                             const st::core::JobContext& job) {
    if (auto err = check_options(o, x.size())) return *err;
    const std::size_t n = x.size();
    const std::size_t k = static_cast<std::size_t>(o.components);
    const bool log_scale = family == MixFamily::Lognormal;  // a Gaussian mixture of the logarithms
    std::vector<double> v = x;
    double sum_log = 0.0;
    if (log_scale) {
        for (double& e : v) sum_log += (e = std::log(e));
    }

    // Work in standardized units so that results do not depend on the scale of the data.
    const auto stats = st::math::compute_summary_stats(v);
    Sample s;
    s.family = log_scale ? MixFamily::Normal : family;
    const bool normal = s.family == MixFamily::Normal;
    const double center = normal ? stats.mean : 0.0;
    const double unit = normal ? stats.stddev : stats.mean;
    if (!(unit > 0.0) || !std::isfinite(unit)) return could_not_fit();
    s.sd = stats.stddev / unit;
    s.x.resize(n);
    for (std::size_t i = 0; i < n; ++i) s.x[i] = (v[i] - center) / unit;
    if (!normal) {
        for (double e : s.x) s.lx.push_back(std::log(e));
    }

    std::vector<Component> first(k);
    auto q = start_quantiles(v, k);
    for (double& e : q) e = (e - center) / unit;
    if (k > 1 && q.back() - q.front() < (normal ? 1e-9 : 0.01 * q.front())) {
        // Identical starting components would never separate.
        const double mid = q.front();
        for (std::size_t j = 0; j < k; ++j) {
            const double t = 2.0 * static_cast<double>(j) / static_cast<double>(k - 1) - 1.0;
            q[j] = normal ? 0.5 * t : mid * std::pow(1.25, t);
        }
    }
    for (std::size_t j = 0; j < k; ++j) {
        first[j].w = 1.0 / static_cast<double>(k);
        if (normal) first[j].p = {q[j], 0.5};
        else first[j].p = {2.0, std::max(q[j], 1e-3) / (family == MixFamily::Gamma ? 2.0 : 1.0)};
        prepare(s.family, first[j]);
    }

    const UniModel model{s};
    Solution<UniModel> best;
    if (k > 1 && n > 2 * kStartSample) {
        Sample part;
        part.family = s.family;
        part.sd = s.sd;
        for (std::size_t i : start_rows(n, o.seed)) {
            part.x.push_back(s.x[i]);
            if (!normal) part.lx.push_back(s.lx[i]);
        }
        const UniModel part_model{part};
        best = Engine<UniModel>(part_model, o, job).fit(first);
        if (std::isfinite(best.rep.log_likelihood)) best = Engine<UniModel>(model, o, job).refine(std::move(best));
    }
    if (!std::isfinite(best.rep.log_likelihood) || best.comp.empty() || best.rep.quality == MixQuality::Collapsed) {
        best = Engine<UniModel>(model, o, job).fit(std::move(first));
    }
    if (!std::isfinite(best.rep.log_likelihood)) return could_not_fit();

    UniMixture out;
    static_cast<MixQualityReport&>(out) = best.rep;
    out.family = family;
    out.log_likelihood -= static_cast<double>(n) * std::log(unit) + sum_log;
    for (auto& c : best.comp) {
        if (normal) c.p = {center + unit * c.p[0], unit * c.p[1]};
        else c.p[1] *= unit;
    }
    std::stable_sort(best.comp.begin(), best.comp.end(),
                     [&](const auto& a, const auto& b) { return mean_sd(family, a.p).first < mean_sd(family, b.p).first; });
    for (const auto& c : best.comp) {
        out.weight.push_back(c.w);
        out.param.push_back(c.p);
        const auto [m, sd] = mean_sd(family, c.p);
        out.mean.push_back(m);
        out.sd.push_back(sd);
    }
    return out;
}

double UniMixture::component_log_pdf(std::size_t j, double x) const {
    if (family != MixFamily::Normal && !(x > 0.0)) return -kInf;
    const bool logs = family == MixFamily::Lognormal;
    Component c;
    c.p = param[j];
    const MixFamily f = logs ? MixFamily::Normal : family;
    prepare(f, c);
    const double lx = family == MixFamily::Normal ? 0.0 : std::log(x);
    return log_density(f, c, logs ? lx : x, lx) - (logs ? lx : 0.0);
}

double UniMixture::component_pdf(std::size_t j, double x) const { return std::exp(component_log_pdf(j, x)); }

std::size_t UniMixture::classify(double x) const {
    std::size_t best = 0;
    double top = -kInf;
    for (std::size_t j = 0; j < size(); ++j) {
        const double v = std::log(std::max(weight[j], 1e-300)) + component_log_pdf(j, x);
        if (v > top) {
            top = v;
            best = j;
        }
    }
    return best;
}

double UniMixture::mixture_mean() const {
    double m = 0.0;
    for (std::size_t j = 0; j < size(); ++j) m += weight[j] * mean[j];
    return m;
}

double UniMixture::mixture_sd() const {
    const double m = mixture_mean();
    double v = 0.0;
    for (std::size_t j = 0; j < size(); ++j) v += weight[j] * (sd[j] * sd[j] + (mean[j] - m) * (mean[j] - m));
    return std::sqrt(v);
}

DistFunctions UniMixture::functions() const {
    using st::math::DistKind;
    const DistKind kind = family == MixFamily::Normal      ? DistKind::Normal
                          : family == MixFamily::Lognormal ? DistKind::Lognormal
                          : family == MixFamily::Weibull   ? DistKind::Weibull
                                                           : DistKind::Gamma;
    std::vector<std::vector<double>> par;
    for (const auto& p : param) par.push_back({p[0], p[1]});
    const auto cdf = [w = weight, par, kind](double x) {
        double s = 0.0;
        for (std::size_t j = 0; j < w.size(); ++j) s += w[j] * st::math::dist_cdf(kind, x, par[j]);
        return s;
    };
    DistFunctions f;
    f.cdf = cdf;
    f.pdf = [self = *this](double x) {
        double s = 0.0;
        for (std::size_t j = 0; j < self.size(); ++j) s += self.weight[j] * self.component_pdf(j, x);
        return s;
    };
    f.sf = [w = weight, par, kind](double x) {
        double s = 0.0;
        for (std::size_t j = 0; j < w.size(); ++j) s += w[j] * dist_sf(kind, x, par[j]);
        return s;
    };
    f.quantile = [cdf, par, kind](double p) {
        // The mixture quantile lies between the smallest and the largest component quantile.
        double lo = kInf, hi = -kInf;
        for (const auto& q : par) {
            const double v = st::math::dist_quantile(kind, p, q);
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        for (int i = 0; i < 200 && hi - lo > 1e-14 * std::max(std::abs(lo), std::abs(hi)); ++i) {
            const double mid = 0.5 * (lo + hi);
            if (cdf(mid) < p) lo = mid;
            else hi = mid;
        }
        return 0.5 * (lo + hi);
    };
    return f;
}

st::core::Result<BivMixture> fit_biv_mixture(const std::vector<double>& x, const std::vector<double>& y,
                                             const MixOptions& o, const st::core::JobContext& job) {
    const std::size_t n = x.size();
    if (auto err = check_options(o, n)) return *err;
    const std::size_t k = static_cast<std::size_t>(o.components);
    const auto sx = st::math::compute_summary_stats(x);
    const auto sy = st::math::compute_summary_stats(y);
    std::vector<double> zx(n), zy(n);
    for (std::size_t i = 0; i < n; ++i) {
        zx[i] = (x[i] - sx.mean) / sx.stddev;
        zy[i] = (y[i] - sy.mean) / sy.stddev;
    }
    const auto qx = start_quantiles(zx, k), qy = start_quantiles(zy, k);
    std::vector<BivFitComp> first(k);
    for (std::size_t j = 0; j < k; ++j) {
        first[j].w = 1.0 / static_cast<double>(k);
        first[j].mu = {qx[j], qy[j]};
        first[j].cov = 0.5 * Eigen::Matrix2d::Identity();
        prepare(first[j]);
    }
    const BivModel model{zx, zy};
    Solution<BivModel> best;
    if (k > 1 && n > 2 * kStartSample) {
        std::vector<double> px, py;
        for (std::size_t i : start_rows(n, o.seed)) {
            px.push_back(zx[i]);
            py.push_back(zy[i]);
        }
        const BivModel part_model{px, py};
        best = Engine<BivModel>(part_model, o, job).fit(first);
        if (std::isfinite(best.rep.log_likelihood)) best = Engine<BivModel>(model, o, job).refine(std::move(best));
    }
    if (!std::isfinite(best.rep.log_likelihood) || best.comp.empty() || best.rep.quality == MixQuality::Collapsed) {
        best = Engine<BivModel>(model, o, job).fit(std::move(first));
    }
    if (!std::isfinite(best.rep.log_likelihood)) return could_not_fit();

    BivMixture out;
    static_cast<MixQualityReport&>(out) = best.rep;
    out.log_likelihood -= static_cast<double>(n) * (std::log(sx.stddev) + std::log(sy.stddev));
    const Eigen::Vector2d scale(sx.stddev, sy.stddev);
    for (const auto& c : best.comp) {
        BivComponent b;
        b.weight = c.w;
        b.mean = {sx.mean + scale(0) * c.mu(0), sy.mean + scale(1) * c.mu(1)};
        b.cov = scale.asDiagonal() * c.cov * scale.asDiagonal();
        out.comp.push_back(b);
    }
    std::stable_sort(out.comp.begin(), out.comp.end(), [](const auto& a, const auto& b) { return a.mean(0) < b.mean(0); });
    return out;
}

double BivComponent::log_pdf(double x, double y) const {
    const double s1 = std::sqrt(cov(0, 0)), s2 = std::sqrt(cov(1, 1));
    const double rho = cov(0, 1) / (s1 * s2);
    const double u = (x - mean(0)) / s1, v = (y - mean(1)) / s2;
    const double q = std::max(1.0 - rho * rho, 1e-24);
    return -2.0 * kLogSqrt2Pi - std::log(s1) - std::log(s2) - 0.5 * std::log(q) - 0.5 * (u * u - 2.0 * rho * u * v + v * v) / q;
}

std::size_t BivMixture::classify(double x, double y) const {
    std::size_t best = 0;
    double top = -kInf;
    for (std::size_t j = 0; j < comp.size(); ++j) {
        const double v = std::log(std::max(comp[j].weight, 1e-300)) + comp[j].log_pdf(x, y);
        if (v > top) {
            top = v;
            best = j;
        }
    }
    return best;
}

double BivMixture::pdf(double x, double y) const {
    double s = 0.0;
    for (const auto& c : comp) s += c.weight * std::exp(c.log_pdf(x, y));
    return s;
}

std::string mixture_warning(const MixQualityReport& fit, int max_iter) {
    if (!fit.converged) {
        return "The EM algorithm did not converge in " + std::to_string(max_iter) + " iterations; increase max_iter.";
    }
    if (fit.quality == MixQuality::Collapsed) {
        return "One component has collapsed onto a few nearly identical values; the fit is degenerate and its "
               "likelihood is not meaningful.";
    }
    if (fit.quality == MixQuality::TinyComponent) {
        return "One component rests on only 2 or 3 observations; its parameters and the likelihood are not reliable.";
    }
    return {};
}

}  // namespace st::proc::detail
