#include "describe_censfit.hpp"

#include "st/math/optimize.hpp"

#include <boost/math/quadrature/exp_sinh.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

namespace st::proc::detail {

namespace {

using st::core::ErrorCode;
using st::core::make_error;
using Obs = std::vector<CensoredObs>;

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kTiny = 1e-300;

enum class Support { Real, Positive, NonNegative, Unit, AboveOne, Count };

// How a parameter behaves when the data are shifted (Real) or rescaled, and how the optimizer sees it.
enum class Role {
    Location,   // unrestricted; moves and scales with the data
    Scale,      // > 0; scales with the data
    Shape,      // > 0; free of units
    ShapeM1,    // > -1; free of units
    LogScale,   // unrestricted; logarithm of a scale
    Prob,       // 0 < p < 1
    Fixed,      // supplied by the user
    Threshold   // lower threshold, profiled out
};

struct Sums {
    double sd_log{1.0};  // of the representative values
    double mean{0.0};
};

struct Family {
    const char* key;
    Support support;
    std::vector<Role> roles;
    // Starting values in standardized units: mean 0 and SD 1 (Real), or geometric mean 1 (Positive).
    std::function<std::vector<std::vector<double>>(const Sums&)> starts;
    bool raw{false};                  // no unit: fitted to the data as they are
    bool optional_threshold{false};   // estimated only on request
    bool threshold_may_touch{false};  // the density is finite at the threshold, which may equal the minimum
};

using Starts = std::vector<std::vector<double>>;

const std::vector<Family>& families() {
    using enum Role;
    using enum Support;
    static const std::vector<Family> table = [] {
        const auto sq = [](double v) { return v * v; };
        std::vector<Family> t = {
            {"BirnbaumSaunders", Positive, {Shape, Scale}, [](const Sums& s) { return Starts{{s.sd_log, 1.0}}; }},
            {"Cauchy", Real, {Location, Scale}, [](const Sums&) { return Starts{{0.0, 0.5}, {0.0, 0.1}}; }},
            {"ChiSquared", Positive, {Shape}, [](const Sums& s) { return Starts{{std::max(0.5, s.mean)}}; }, true},
            {"Exponential2", NonNegative, {Threshold, Shape}, [](const Sums&) { return Starts{{0.0, 0.7}}; }, false, false, true},
            {"ExponentialPower", Real, {Location, ShapeM1, Scale},
             [](const Sums&) { return Starts{{0.0, 0.0, 1.0}, {0.0, 1.0, 0.5}, {0.0, -0.6, 1.5}}; }},
            {"FisherF", Positive, {Shape, Shape}, [](const Sums&) { return Starts{{5.0, 10.0}, {2.0, 4.0}, {20.0, 20.0}}; }, true},
            {"FoldedNormal", NonNegative, {Scale, Scale}, [](const Sums& s) { return Starts{{1.0, s.sd_log}, {0.3, 1.2}}; }},
            {"Gamma", Positive, {Shape, Scale},
             [=](const Sums& s) { return Starts{{1.0 / sq(s.sd_log) + 0.5, 1.0 / (1.0 / sq(s.sd_log) + 0.5)}}; }},
            {"Gamma3", Positive, {Shape, Shape, Threshold},
             [=](const Sums& s) { return Starts{{1.0 / sq(s.sd_log) + 0.5, 1.0 / sq(s.sd_log) + 0.5, 0.0}}; }},
            {"GeneralizedGamma", Positive, {LogScale, Shape, Shape},
             [](const Sums& s) { return Starts{{0.0, s.sd_log, 0.3}, {0.3, s.sd_log, 1.0}, {0.5, 0.5 * s.sd_log, 2.5}}; }},
            {"GeneralizedLogistic", Real, {Location, Scale, Shape},
             [](const Sums&) { return Starts{{0.0, 0.55, 1.0}, {-1.5, 0.7, 6.0}, {0.6, 0.3, 0.4}}; }},
            {"HalfNormal", NonNegative, {Scale, Threshold}, [](const Sums&) { return Starts{{1.5, 0.0}}; }, false, true, true},
            {"InverseGaussian", Positive, {Scale, Scale},
             [=](const Sums& s) { return Starts{{std::exp(0.5 * sq(s.sd_log)), 1.0 / sq(s.sd_log)}}; }},
            {"Laplace", Real, {Location, Scale}, [](const Sums&) { return Starts{{0.0, 0.7}, {0.4, 0.7}}; }},
            {"ExtremeValue", Real, {Location, Scale}, [](const Sums&) { return Starts{{-0.45, 0.78}}; }},
            {"Logistic", Real, {Location, Scale}, [](const Sums&) { return Starts{{0.0, 0.55}}; }},
            {"Loglogistic", Positive, {LogScale, Shape}, [](const Sums& s) { return Starts{{0.0, 0.55 * s.sd_log}}; }},
            {"Loglogistic3", Positive, {LogScale, Shape, Threshold}, [](const Sums& s) { return Starts{{0.0, 0.55 * s.sd_log, 0.0}}; }},
            {"Lognormal3", Positive, {LogScale, Shape, Threshold}, [](const Sums& s) { return Starts{{0.0, s.sd_log, 0.0}}; }},
            {"Maxwell", Positive, {Scale, Threshold}, [](const Sums&) { return Starts{{0.8, 0.0}}; }, false, true},
            {"Pareto", AboveOne, {Shape, Fixed}, [](const Sums&) { return Starts{{0.5, 1.0}, {3.0, 1.0}}; }, true},
            {"Rayleigh", Positive, {Scale, Threshold}, [](const Sums&) { return Starts{{1.3, 0.0}}; }, false, true},
            {"SmallestExtremeValue", Real, {Location, Scale}, [](const Sums&) { return Starts{{0.45, 0.78}}; }},
            {"StudentT", Real, {Shape}, [](const Sums&) { return Starts{{5.0}, {1.0}}; }, true},
            {"Beta", Unit, {Shape, Shape}, [](const Sums&) { return Starts{{1.0, 1.0}, {5.0, 5.0}, {2.0, 8.0}}; }, true},
            {"Weibull3", Positive, {Shape, Scale, Threshold}, [](const Sums& s) { return Starts{{1.2 / s.sd_log, 1.2, 0.0}}; }},
            {"Binomial", Count, {Fixed, Prob}, [](const Sums&) { return Starts{{0.0, 0.5}, {0.0, 0.05}}; }, true},
            {"Geometric", Count, {Prob}, [](const Sums& s) { return Starts{{1.0 / (1.0 + std::max(0.01, s.mean))}}; }, true},
            {"NegativeBinomial", Count, {Shape, Prob},
             [](const Sums& s) {
                 const double m = std::max(0.01, s.mean);
                 return Starts{{1.0, 1.0 / (1.0 + m)}, {5.0, 5.0 / (5.0 + m)}};
             }, true},
            {"Poisson", Count, {Shape}, [](const Sums& s) { return Starts{{std::max(0.01, s.mean)}}; }, true},
            {"Bernoulli", Count, {Prob}, [](const Sums&) { return Starts{{0.5}}; }, true},
            {"ZeroInflatedPoisson", Count, {Shape, Prob},
             [](const Sums& s) {
                 const double m = std::max(0.01, s.mean);
                 return Starts{{1.4 * m, 0.3}, {1.1 * m, 0.05}, {4.0 * m, 0.7}};
             }, true},
            {"ZeroInflatedNegativeBinomial", Count, {Shape, Prob, Prob},
             [](const Sums& s) {
                 const double m = std::max(0.01, s.mean);
                 return Starts{{1.0, 1.0 / (1.0 + 1.4 * m), 0.3}, {5.0, 5.0 / (5.0 + 1.4 * m), 0.3}, {3.0, 3.0 / (3.0 + 1.1 * m), 0.05},
                               {5.0, 5.0 / (5.0 + 4.0 * m), 0.7}};
             }, true},
            {"NoncentralChiSquared", Positive, {Shape, Shape},
             [](const Sums& s) {
                 const double m = std::max(0.5, s.mean);
                 return Starts{{0.5 * m, 0.5 * m}, {0.9 * m, 0.1 * m}, {0.1 * m, 0.9 * m}};
             }, true},
            {"NoncentralF", Positive, {Shape, Shape, Shape},
             [](const Sums& s) {
                 const double m = std::max(0.5, s.mean);
                 return Starts{{3.0, 10.0, 3.0 * std::max(0.3, m - 1.0)}, {8.0, 20.0, 8.0 * std::max(0.1, m - 1.0)}, {1.0, 6.0, 1.0}};
             }, true},
            {"NoncentralT", Real, {Shape, Location},
             [](const Sums& s) { return Starts{{5.0, s.mean}, {2.0, 0.6 * s.mean}, {30.0, s.mean}}; }, true},
        };
        return t;
    }();
    return table;
}

const Family* find_family(const std::string& key) {
    for (const auto& f : families()) {
        if (key == f.key) return &f;
    }
    return nullptr;
}

double representative(const CensoredObs& o) { return o.left() ? o.hi : o.right() ? o.lo : 0.5 * (o.lo + o.hi); }

Obs shift_scale(const Obs& obs, double shift, double unit) {
    Obs z;
    z.reserve(obs.size());
    for (const auto& o : obs) {
        const double lo = (o.lo - shift) / unit;
        z.push_back({lo, o.exact() ? lo : (o.hi - shift) / unit});
    }
    return z;
}

struct Point {
    std::vector<double> params;
    double ll{-kInf};
    bool ok{false};       // a finite maximum was found
};

double to_theta(Role r, double v) {
    switch (r) {
        case Role::Scale:
        case Role::Shape: return std::log(v);
        case Role::ShapeM1: return std::log1p(v);
        case Role::Prob: return std::log(v / (1.0 - v));
        default: return v;
    }
}

double from_theta(Role r, double t) {
    switch (r) {
        case Role::Scale:
        case Role::Shape: return std::exp(t);
        case Role::ShapeM1: return std::expm1(t);
        case Role::Prob: return 1.0 / (1.0 + std::exp(-t));
        default: return t;
    }
}

// Maximizes over all parameters except the fixed ones and the threshold, which is 0 here. fixed: value of the Fixed role.
// warm: standardized parameters to start from instead of the family's own starts.
Point fit_free(const DistInfo& info, const Family& fam, const Obs& z, const Sums& sums, double fixed,
               const std::vector<double>* warm) {
    std::vector<std::size_t> free;
    for (std::size_t i = 0; i < fam.roles.size(); ++i) {
        if (fam.roles[i] != Role::Fixed && fam.roles[i] != Role::Threshold) free.push_back(i);
    }
    std::vector<double> par;
    const std::string key = info.key;
    const double max_noncentrality = key == "NoncentralT" ? 200.0 : key.starts_with("Noncentral") ? 1e5 : kInf;
    const auto nll = [&](const std::vector<double>& th) {
        for (std::size_t j = 0; j < free.size(); ++j) {
            const Role r = fam.roles[free[j]];
            if (r != Role::Location && r != Role::LogScale && std::abs(th[j]) > 25.0) return 1e300;
            par[free[j]] = from_theta(r, th[j]);
        }
        if (std::abs(par.back()) > max_noncentrality) return 1e300;
        const double ll = censored_log_likelihood(make_dist_functions(info, par), z);
        return std::isfinite(ll) ? -ll : 1e300;
    };
    Point best;
    std::vector<double> best_theta;
    for (const auto& start : warm ? Starts{*warm} : fam.starts(sums)) {
        par = start;
        for (std::size_t i = 0; i < fam.roles.size(); ++i) {
            if (fam.roles[i] == Role::Fixed) par[i] = fixed;
            if (fam.roles[i] == Role::Threshold) par[i] = 0.0;
        }
        std::vector<double> th;
        for (std::size_t i : free) th.push_back(to_theta(fam.roles[i], par[i]));
        st::math::OptimizeResult opt;
        double last = kInf;
        for (int restart = 0; restart < 6; ++restart) {
            opt = st::math::nelder_mead(nll, th, restart == 0 && !warm ? 0.3 : 0.05, 1e-13, 2000);
            th = opt.x;
            if (restart > 0 && last - opt.fval < 1e-11 * (1.0 + std::abs(opt.fval))) break;
            last = opt.fval;
        }
        if (opt.fval < 1e299 && -opt.fval > best.ll) {
            nll(th);  // leaves the parameters in par
            best.ll = -opt.fval;
            best.params = par;
            best_theta = th;
        }
    }
    if (best.params.empty()) return best;
    best.ok = true;
    for (std::size_t j = 0; j < free.size(); ++j) {
        const Role r = fam.roles[free[j]];
        const double limit = r == Role::Location ? 1e4 : r == Role::LogScale ? 50.0 : 12.0;
        if (!(std::abs(best_theta[j]) < limit)) best.ok = false;
        if (r == Role::ShapeM1 && best_theta[j] < -4.0) best.ok = false;  // the limit is a uniform distribution
    }
    return best;
}

Sums summarize(const Obs& z) {
    Sums s;
    double n = 0.0, m = 0.0, q = 0.0;
    for (const auto& o : z) {
        const double r = representative(o);
        s.mean += r / static_cast<double>(z.size());
        if (!(r > 0.0)) continue;
        const double l = std::log(r), d = l - m;
        n += 1.0;
        m += d / n;
        q += d * (l - m);
    }
    s.sd_log = n > 1.0 ? std::clamp(std::sqrt(q / n), 0.05, 3.0) : 1.0;
    return s;
}

// Maximum likelihood with the threshold fixed at `threshold`. Parameters are returned in the units of the data.
Point fit_at_threshold(const DistInfo& info, const Family& fam, const Obs& obs, double threshold, double fixed,
                       std::vector<double>* warm) {
    double center = threshold, unit = 1.0;
    if (!fam.raw) {
        std::vector<double> reps;
        double sum = 0.0, logs = 0.0, n_pos = 0.0;
        for (const auto& o : obs) {
            const double r = representative(o) - threshold;
            reps.push_back(r);
            sum += r;
            if (r > 0.0) {
                logs += std::log(r);
                n_pos += 1.0;
            }
        }
        if (fam.support == Support::Real) {
            const auto [mn, mx] = std::minmax_element(reps.begin(), reps.end());
            center = threshold + sum / static_cast<double>(reps.size());
            unit = 0.25 * (*mx - *mn);
        } else {
            unit = n_pos > 0.0 ? std::exp(logs / n_pos) : 0.0;
        }
        if (!(unit > 0.0) || !std::isfinite(unit)) return {};
    }
    const Obs z = shift_scale(obs, center, unit);
    Point p = fit_free(info, fam, z, summarize(z), fixed, warm && !warm->empty() ? warm : nullptr);
    if (p.params.empty()) return p;
    if (warm) *warm = p.params;
    for (std::size_t i = 0; i < fam.roles.size(); ++i) {
        double& v = p.params[i];
        if (fam.roles[i] == Role::Location) v = center + unit * v;
        else if (fam.roles[i] == Role::Scale) v *= unit;
        else if (fam.roles[i] == Role::LogScale) v += std::log(unit);
        else if (fam.roles[i] == Role::Threshold) v = threshold;
    }
    // Gamma3 and Exponential2 are parameterized by a rate, which was fitted as a unit-free shape.
    const std::string key = info.key;
    if (key == "Gamma3" || key == "Exponential2") p.params[1] /= unit;
    std::size_t exact = 0;
    for (const auto& o : obs) exact += o.exact() ? 1U : 0U;
    p.ll -= static_cast<double>(exact) * std::log(unit);
    return p;
}

// Largest value the threshold can take, and the spread of the data.
std::pair<double, double> threshold_bound(const Obs& obs) {
    double bound = kInf, top = -kInf;
    for (const auto& o : obs) {
        if (!o.right()) bound = std::min(bound, o.exact() ? o.lo : o.hi);
        for (double e : {o.lo, o.hi}) {
            if (std::isfinite(e)) top = std::max(top, e);
        }
    }
    return {bound, top - bound};
}

st::core::Error no_maximum(const DistInfo& info) {
    return make_error(ErrorCode::ConvergenceFailed,
                      std::string(info.label) + ": the likelihood has no maximum for these data (a parameter runs to its limit)");
}

st::core::Result<Point> fit_threshold(const DistInfo& info, const Family& fam, const Obs& obs, const st::core::JobContext& job) {
    const auto [bound, range] = threshold_bound(obs);
    if (!std::isfinite(bound) || !(range > 0.0)) return no_maximum(info);
    constexpr int kGrid = 31;
    const double lo = std::log(1e-4), hi = std::log(1e3);
    std::vector<double> warm;
    const auto at = [&, b = bound, r = range](double u) { return fit_at_threshold(info, fam, obs, b - r * std::exp(u), 0.0, &warm); };
    std::vector<double> ll(kGrid);
    for (int i = kGrid - 1; i >= 0; --i) {  // from the far side, where the fits are easy
        job.throw_if_cancelled();
        ll[static_cast<std::size_t>(i)] = at(lo + (hi - lo) * i / (kGrid - 1.0)).ll;
    }
    int best = -1;
    for (int i = 1; i + 1 < kGrid; ++i) {
        const auto k = static_cast<std::size_t>(i);
        if (ll[k] >= ll[k - 1] && ll[k] > ll[k + 1] && (best < 0 || ll[k] > ll[static_cast<std::size_t>(best)])) best = i;
    }
    Point result;
    if (best >= 0) {
        warm.clear();
        const double step = (hi - lo) / (kGrid - 1.0), mid = lo + step * best;
        const auto opt = st::math::minimize_1d([&](double u) { return -at(u).ll; }, mid - step, mid + step, 1e-8, 60);
        result = at(opt.x[0]);
    }
    if (fam.threshold_may_touch) {
        const Point edge = fit_at_threshold(info, fam, obs, bound, 0.0, nullptr);
        if (edge.ok && (!result.ok || edge.ll > result.ll)) result = edge;
    }
    if (!result.ok) return no_maximum(info);
    return result;
}

// Location of the maximum of g over (0, infinity) times range, or 0 when the maximum is at the bound itself.
double best_gap(const std::function<double(double)>& g, double range) {
    const double lo = std::log(1e-6), hi = std::log(1e4);
    double top = -kInf, at = lo;
    for (int i = 0; i <= 60; ++i) {
        const double u = lo + (hi - lo) * i / 60.0;
        const double v = g(range * std::exp(u));
        if (v > top) {
            top = v;
            at = u;
        }
    }
    const double w = (hi - lo) / 60.0;
    const auto opt = st::math::minimize_1d([&](double u) { return -g(range * std::exp(u)); }, at - w, at + w, 1e-10, 100);
    const double gap = range * std::exp(opt.x[0]);
    return g(0.0) >= g(gap) ? 0.0 : gap;
}

st::core::Result<Point> fit_uniform(const DistInfo& info, const Obs& obs) {
    // An exact value bounds the limits; a censored one only needs a positive probability.
    double a0 = kInf, b0 = -kInf;
    bool open_low = false, open_high = false;
    for (const auto& o : obs) {
        if (!o.right()) a0 = std::min(a0, o.hi);
        if (!o.left()) b0 = std::max(b0, o.lo);
        open_low |= !o.exact() && !o.right();
        open_high |= !o.exact() && !o.left();
    }
    if (!(b0 > a0)) return no_maximum(info);
    const double range = b0 - a0;
    const auto ll = [&](double a, double b) {
        double s = 0.0;
        for (const auto& o : obs) {
            const double p = o.exact() ? 1.0 / (b - a) : (std::clamp(o.hi, a, b) - std::clamp(o.lo, a, b)) / (b - a);
            if (!(p > 0.0)) return -kInf;
            s += std::log(p);
        }
        return s;
    };
    const auto upper = [&](double a) { return open_high ? b0 + best_gap([&](double d) { return ll(a, b0 + d); }, range) : b0; };
    const double a = open_low ? a0 - best_gap([&](double d) { return ll(a0 - d, upper(a0 - d)); }, range) : a0;
    Point p;
    p.params = {a, upper(a)};
    p.ll = ll(p.params[0], p.params[1]);
    p.ok = std::isfinite(p.ll) && p.params[1] - p.params[0] < 5e3 * range;
    if (!p.ok) return no_maximum(info);
    return p;
}

std::optional<st::core::Error> check_support(const DistInfo& info, Support support, const Obs& obs, double shift) {
    for (const auto& o : obs) {
        const double lo = o.lo - shift, hi = o.hi - shift;
        const char* need = nullptr;
        switch (support) {
            case Support::Real: break;
            case Support::Positive:
                if (o.exact() ? !(lo > 0.0) : !(hi > 0.0)) need = "values above the lower threshold";
                break;
            case Support::NonNegative:
                if (o.exact() ? !(lo >= 0.0) : !(hi > 0.0)) need = "values at or above the lower threshold";
                break;
            case Support::Unit:
                if (o.exact() ? !(lo > 0.0 && lo < 1.0) : !(hi > 0.0 && lo < 1.0)) need = "values between the lower and upper limits (0 and 1)";
                break;
            case Support::AboveOne:
                if (o.exact() ? !(lo >= 1.0) : !(hi > 1.0)) need = "values of at least 1 (or at least the lower threshold)";
                break;
            case Support::Count:
                if ((o.exact() && lo != std::floor(lo)) || hi < 0.0 || (o.exact() && lo < 0.0)) need = "whole numbers of 0 or more";
                break;
        }
        if (need) return make_error(ErrorCode::InvalidArgument, std::string(info.label) + " requires " + need);
    }
    return std::nullopt;
}

DistFunctions shift_functions(DistFunctions f, double t) {
    if (t == 0.0) return f;
    return {[=, g = std::move(f.pdf)](double x) { return g(x - t); }, [=, g = std::move(f.cdf)](double x) { return g(x - t); },
            [=, g = std::move(f.sf)](double x) { return g(x - t); }, [=, g = std::move(f.quantile)](double p) { return t + g(p); }};
}

}  // namespace

double censored_log_likelihood(const DistFunctions& f, const std::vector<CensoredObs>& obs) {
    double ll = 0.0;
    for (const auto& o : obs) {
        double p;
        if (o.exact()) {
            p = f.pdf(o.lo);
        } else if (o.right()) {
            p = f.sf(o.lo);
        } else if (o.left()) {
            p = f.cdf(o.hi);
        } else {
            const double a = f.cdf(o.lo);
            p = a > 0.5 ? f.sf(o.lo) - f.sf(o.hi) : f.cdf(o.hi) - a;
        }
        if (std::isnan(p)) return kNaN;
        // The floor keeps the function finite for the optimizer; a fitted model never needs it.
        ll += std::log(std::max(p, kTiny));
    }
    return ll;
}

std::vector<std::string> censored_distribution_keys(bool include_discrete) {
    std::vector<std::string> k = {
        "Normal", "Weibull", "Lognormal", "Exponential", "Gamma", "Logistic", "Loglogistic", "Laplace", "ExtremeValue",
        "SmallestExtremeValue", "Uniform", "Pareto", "BirnbaumSaunders", "Cauchy", "ExponentialPower", "FoldedNormal",
        "GeneralizedGamma", "GeneralizedLogistic", "HalfNormal", "InverseGaussian", "Maxwell", "Rayleigh", "Exponential2", "Gamma3",
        "Loglogistic3", "Lognormal3", "Pareto2", "Weibull3", "Beta", "Beta4", "ChiSquared", "Erlang", "FisherF", "StudentT",
        "JohnsonSB", "JohnsonSL", "JohnsonSU", "NoncentralChiSquared", "NoncentralF", "NoncentralT", "Triangular"};
    if (include_discrete) {
        for (const char* d : {"Binomial", "Geometric", "NegativeBinomial", "Poisson", "Bernoulli", "DiscreteUniform", "Hypergeometric",
                              "ZeroInflatedNegativeBinomial", "ZeroInflatedPoisson"}) {
            k.push_back(d);
        }
    }
    return k;
}

std::string scalar_key(const std::string& name) {
    std::string out;
    for (char c : name) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) out += c;
        else if (c >= 'A' && c <= 'Z') out += static_cast<char>(c - 'A' + 'a');
        else if ((c == ' ' || c == '-' || c == '_') && !out.empty() && out.back() != '_') out += '_';
    }
    return out;
}

st::core::Result<DistributionFit> fit_censored_distribution(const std::string& name, const std::vector<CensoredObs>& obs,
                                                            const CensFitSettings& settings, const st::core::JobContext& job) {
    using st::math::DistKind;
    const bool pareto2 = to_lower_ascii(name) == "pareto2";
    const DistInfo* info = find_dist_info(pareto2 ? "Pareto" : name);
    if (!info) return make_error(ErrorCode::InvalidArgument, "Unknown distribution: " + name);
    const std::string key = pareto2 ? "Pareto2" : info->key;
    DistributionFit out;
    out.info = info;
    out.label = pareto2 ? "Pareto (2-parameter)" : info->label;
    if (std::all_of(obs.begin(), obs.end(), [](const CensoredObs& o) { return o.right() || o.left(); })) {
        return make_error(ErrorCode::InsufficientData, out.label + " fit needs at least 1 uncensored or interval-censored observation");
    }
    const double t0 = settings.threshold.value_or(0.0);
    const auto finish = [&](std::vector<double> params, double ll, int estimated, double shift = 0.0) {
        out.params = std::move(params);
        if (out.param_names.empty()) {
            for (std::size_t i = 0; i < out.params.size(); ++i) out.param_names.push_back(info->params[i].name);
        }
        out.log_likelihood = ll;
        out.estimated = estimated;
        out.threshold = shift;
        out.f = shift_functions(make_dist_functions(*info, out.params), shift);
        return out;
    };

    if (key == "Normal" || key == "Lognormal" || key == "Weibull" || key == "Exponential") {
        const double shift = key == "Normal" ? 0.0 : t0;
        const auto r = fit_censored(*info->kind, shift == 0.0 ? obs : shift_scale(obs, shift, 1.0));
        if (!r) return r.error();
        out.param_names = r->param_names;
        return finish(r->params, r->log_likelihood, static_cast<int>(r->params.size()), shift);
    }
    if (key == "Uniform") {
        const auto p = fit_uniform(*info, obs);
        if (!p) return p.error();
        return finish(p->params, p->ll, 2);
    }
    if (key == "Beta4") {
        if (!settings.threshold || !settings.upper_threshold || !(*settings.threshold < *settings.upper_threshold)) {
            return make_error(ErrorCode::InvalidArgument, "Beta (4-parameter) needs a lower and a larger upper threshold; they are not estimated");
        }
        const double a = *settings.threshold, w = *settings.upper_threshold - a;
        CensFitSettings plain;
        const auto r = fit_censored_distribution("Beta", shift_scale(obs, a, w), plain, job);
        if (!r) return r.error();
        double exact = 0.0;
        for (const auto& o : obs) exact += o.exact() ? 1.0 : 0.0;
        return finish({r->params[0], r->params[1], a, a + w}, r->log_likelihood - exact * std::log(w), 2);
    }
    if (key == "Erlang") {
        const auto g = fit_censored_distribution("Gamma", obs, settings, job);
        if (!g) return g.error();
        const Family rate{"Erlang", Support::Positive, {Role::Fixed, Role::Shape},
                          [&](const Sums&) { return Starts{{1.0, 1.0}}; }};
        const Obs moved = shift_scale(obs, t0, 1.0);
        double unit = g->params[0] * g->params[1];
        Point best;
        for (double k : {std::max(1.0, std::floor(g->params[0])), std::ceil(g->params[0])}) {
            Family fam = rate;
            fam.raw = true;
            fam.starts = [k](const Sums&) { return Starts{{k, k}}; };
            const Point p = fit_free(*info, fam, shift_scale(moved, 0.0, unit), {}, k, nullptr);
            if (p.ok && p.ll > best.ll) best = p;
        }
        if (!best.ok) return no_maximum(*info);
        double exact = 0.0;
        for (const auto& o : obs) exact += o.exact() ? 1.0 : 0.0;
        return finish({best.params[0], best.params[1] / unit}, best.ll - exact * std::log(unit), 2, t0);
    }
    if (pareto2) {
        // The logarithms follow a 2-parameter exponential distribution.
        if (settings.threshold && !(*settings.threshold > 0.0)) {
            return make_error(ErrorCode::InvalidArgument, out.label + " requires a positive lower threshold");
        }
        Obs logs;
        double sum_log = 0.0;
        for (const auto& o : obs) {
            if (!((o.exact() ? o.lo : o.hi) > 0.0)) return make_error(ErrorCode::InvalidArgument, out.label + " requires positive values");
            const double lo = o.lo > 0.0 ? std::log(o.lo) : -kInf;
            if (o.exact()) sum_log += lo;
            else if (o.right() && lo == -kInf) continue;  // "greater than 0": no information
            logs.push_back({lo, o.exact() ? lo : std::log(o.hi)});
        }
        CensFitSettings ls;
        if (settings.threshold) ls.threshold = std::log(*settings.threshold);
        const auto r = fit_censored_distribution("Exponential2", logs, ls, job);
        if (!r) return r.error();
        return finish({r->params[1], std::exp(r->params[0])}, r->log_likelihood - sum_log, r->estimated);
    }

    if (const auto special = fit_special(*info, obs, settings, job)) {
        if (!*special) return special->error();
        return finish((*special)->params, (*special)->log_likelihood, (*special)->estimated);
    }

    const Family* base = find_family(key);
    if (!base) return make_error(ErrorCode::InvalidArgument, out.label + " is not available for censored data");
    Family fam = *base;
    double fixed = 0.0;
    int estimated = static_cast<int>(std::count_if(fam.roles.begin(), fam.roles.end(), [](Role r) { return r != Role::Fixed; }));
    if (key == "Binomial") {
        if (!settings.trials || !(*settings.trials >= 1.0) || *settings.trials != std::floor(*settings.trials)) {
            return make_error(ErrorCode::InvalidArgument, "Binomial needs the number of trials (a positive whole number)");
        }
        fixed = *settings.trials;
        for (const auto& o : obs) {
            if (o.lo > fixed || (!o.exact() && o.lo >= fixed)) return make_error(ErrorCode::InvalidArgument, "Binomial: a value exceeds the number of trials");
        }
    } else if ((key == "NegativeBinomial" || key == "ZeroInflatedNegativeBinomial") && settings.trials) {
        if (!(*settings.trials > 0.0)) return make_error(ErrorCode::InvalidArgument, out.label + ": k must be positive");
        fixed = *settings.trials;
        fam.roles[0] = Role::Fixed;
        --estimated;
    } else if (key == "Bernoulli") {
        for (const auto& o : obs) {
            if (o.lo > 1.0 || (o.right() && o.lo >= 1.0)) return make_error(ErrorCode::InvalidArgument, "Bernoulli requires the values 0 and 1");
        }
    } else if (key.starts_with("Noncentral")) {
        // The series of the noncentral distributions need a number of terms that grows with the noncentrality.
        const double limit = key == "NoncentralT" ? 100.0 : 1000.0;
        for (const auto& o : obs) {
            if ((std::isfinite(o.lo) && std::abs(o.lo) > limit) || (std::isfinite(o.hi) && std::abs(o.hi) > limit)) {
                return make_error(ErrorCode::InvalidArgument, out.label + " requires values of at most " + fmt_num(limit) + " in size");
            }
        }
    } else if (key == "Pareto") {
        fixed = settings.threshold.value_or(1.0);
        if (!(fixed > 0.0)) return make_error(ErrorCode::InvalidArgument, "Pareto requires a positive lower threshold");
    }

    const bool has_threshold = std::find(fam.roles.begin(), fam.roles.end(), Role::Threshold) != fam.roles.end();
    if (has_threshold && !settings.threshold && !(fam.optional_threshold && !settings.estimate_optional_threshold)) {
        const auto p = fit_threshold(*info, fam, obs, job);
        if (!p) return p.error();
        return finish(p->params, p->ll, estimated);
    }
    const bool shiftable = fam.support == Support::Positive || fam.support == Support::NonNegative;
    const double shift = shiftable && !fam.raw ? t0 : 0.0;
    const Obs scaled = key == "Pareto" ? shift_scale(obs, 0.0, fixed) : obs;
    if (auto err = check_support(*info, fam.support, scaled, shift)) return *err;
    if (has_threshold) {
        const Point p = fit_at_threshold(*info, fam, obs, shift, fixed, nullptr);
        if (!p.ok) return no_maximum(*info);
        return finish(p.params, p.ll, estimated - 1);
    }
    const Point p = fit_at_threshold(*info, fam, shift == 0.0 ? obs : shift_scale(obs, shift, 1.0), 0.0, fixed, nullptr);
    // An extra zero probability or a noncentrality of 0 is allowed; the maximum is then that of the simpler distribution.
    const char* simpler = key == "ZeroInflatedPoisson" ? "Poisson" : key == "ZeroInflatedNegativeBinomial" ? "NegativeBinomial"
                          : key == "NoncentralChiSquared" ? "ChiSquared" : key == "NoncentralF" ? "FisherF" : nullptr;
    if (simpler) {
        const auto r = fit_censored_distribution(simpler, obs, settings, job);
        if (r && (!p.ok || r->log_likelihood > p.ll - 1e-7 * (1.0 + std::abs(p.ll)))) {
            auto params = r->params;
            params.push_back(0.0);
            return finish(std::move(params), r->log_likelihood, estimated);
        }
    }
    if (!p.ok) return no_maximum(*info);
    return finish(p.params, p.ll, estimated, shift);
}

DistMoments distribution_moments(const DistributionFit& fit) {
    DistMoments m{kNaN, kNaN};
    const std::string key = fit.info->key;
    const auto& p = fit.params;
    int finite = 2;  // how many moments exist
    if (key == "Cauchy") finite = 0;
    else if (key == "Pareto") finite = p[0] > 2.0 ? 2 : p[0] > 1.0 ? 1 : 0;
    else if (key == "Loglogistic" || key == "Loglogistic3") finite = p[1] < 0.5 ? 2 : p[1] < 1.0 ? 1 : 0;
    else if (key == "StudentT") finite = p[0] > 2.0 ? 2 : p[0] > 1.0 ? 1 : 0;
    else if (key == "FisherF" || key == "NoncentralF") finite = p[1] > 4.0 ? 2 : p[1] > 2.0 ? 1 : 0;
    else if (key == "NoncentralT") finite = p[0] > 2.0 ? 2 : p[0] > 1.0 ? 1 : 0;
    if (finite == 0) return m;
    if (key == "Lognormal" || key == "Lognormal3") {
        const double base = std::exp(p[0] + 0.5 * p[1] * p[1]);
        const double shift = key == "Lognormal3" ? p[2] : fit.threshold;
        return {shift + base, base * std::sqrt(std::expm1(p[1] * p[1]))};
    }
    if (key == "DiscreteUniform") {
        const double n = p[1] - p[0] + 1.0;
        return {0.5 * (p[0] + p[1]), std::sqrt((n * n - 1.0) / 12.0)};
    }
    if (fit.info->discrete) {
        double mean = 0.0, sq = 0.0;
        const double last = fit.f.quantile(1.0 - 1e-13);
        if (!(last < 1e6)) return m;
        for (double k = 0.0; k <= last; k += 1.0) {
            const double f = fit.f.pdf(k);
            mean += k * f;
            sq += k * k * f;
        }
        return {mean, std::sqrt(std::max(0.0, sq - mean * mean))};
    }
    // Integrals of the two tails about the median, in units of the interquartile range.
    const double c = fit.f.quantile(0.5);
    const double unit = fit.f.quantile(0.75) - fit.f.quantile(0.25);
    if (!std::isfinite(c) || !(unit > 0.0)) return m;
    boost::math::quadrature::exp_sinh<double> rule;
    const auto up = [&](double t) { const double v = fit.f.sf(c + unit * t); return std::isfinite(v) ? v : 0.0; };
    const auto down = [&](double t) { const double v = fit.f.cdf(c - unit * t); return std::isfinite(v) ? v : 0.0; };
    try {
        const double m1 = rule.integrate(up, 1e-9) - rule.integrate(down, 1e-9);
        m.mean = c + unit * m1;
        if (finite == 2) {
            const double m2 = 2.0 * (rule.integrate([&](double t) { return t * up(t); }, 1e-9) +
                                     rule.integrate([&](double t) { return t * down(t); }, 1e-9));
            m.sd = unit * std::sqrt(std::max(0.0, m2 - m1 * m1));
        }
    } catch (const std::exception&) {
        return {kNaN, kNaN};
    }
    return m;
}

}  // namespace st::proc::detail
