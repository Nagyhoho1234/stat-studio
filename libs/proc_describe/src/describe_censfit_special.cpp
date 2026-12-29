// =============================================================================
//  describe_censfit_special.cpp — maximum likelihood for distributions whose
//  limits or counts are parameters: Johnson, triangular, discrete uniform and
//  hypergeometric
// =============================================================================

#include "describe_censfit.hpp"

#include "st/math/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <utility>

namespace st::proc::detail {

namespace {

using st::core::ErrorCode;
using st::core::make_error;
using Obs = std::vector<CensoredObs>;
using FitResult = st::core::Result<SpecialFit>;

constexpr double kInf = std::numeric_limits<double>::infinity();

// Finite ends that the support has to reach: some probability below `low` and above `high`.
struct Reach {
    double low{kInf};
    double high{-kInf};
    [[nodiscard]] double range() const { return high - low; }
};

Reach support_reach(const Obs& obs) {
    Reach r;
    for (const auto& o : obs) {
        if (!o.right()) r.low = std::min(r.low, o.hi);
        if (!o.left()) r.high = std::max(r.high, o.lo);
    }
    return r;
}

st::core::Error no_maximum(const std::string& label, const std::string& why) {
    return make_error(ErrorCode::ConvergenceFailed, label + ": the likelihood has no maximum for these data (" + why + ")");
}

// Repeated simplex searches from th until the value stops improving.
double maximize(const std::function<double(const std::vector<double>&)>& f, std::vector<double>& th, double step) {
    const auto g = [&](const std::vector<double>& t) {
        const double v = f(t);
        return std::isfinite(v) ? -v : 1e300;
    };
    double last = kInf;
    for (int i = 0; i < 6; ++i) {
        const auto opt = st::math::nelder_mead(g, th, i == 0 ? step : 0.1 * step, 1e-13, 1000);
        th = opt.x;
        if (i > 0 && last - opt.fval < 1e-11 * (1.0 + std::abs(opt.fval))) return -opt.fval;
        last = opt.fval;
    }
    return -last;
}

// --- Johnson -----------------------------------------------------------------
// A monotone function of the data is normal, so mean and standard deviation of the transformed values give both shape
// parameters. log_dz: logarithm of the derivative of the transformation.
struct ShapeFit {
    double gamma{0.0}, delta{0.0}, ll{-kInf};
};

template <typename Z, typename LogDz>
ShapeFit fit_shapes(const Obs& obs, const Z& z, const LogDz& log_dz) {
    Obs t;
    t.reserve(obs.size());
    double jacobian = 0.0;
    for (const auto& o : obs) {
        const double lo = o.left() ? -kInf : z(o.lo);
        t.push_back({lo, o.exact() ? lo : o.right() ? kInf : z(o.hi)});
        if (o.exact()) jacobian += log_dz(o.lo);
        if (std::isnan(lo) || std::isnan(t.back().hi) || (o.exact() && !std::isfinite(lo))) return {};
    }
    const auto r = fit_censored(st::math::DistKind::Normal, t);
    if (!r || !(r->params[1] > 0.0)) return {};
    return {-r->params[0] / r->params[1], 1.0 / r->params[1], r->log_likelihood + jacobian};
}

FitResult fit_johnson_su(const std::string& label, const Obs& obs, const st::core::JobContext& job) {
    const Reach reach = support_reach(obs);
    if (!(reach.range() > 0.0)) return no_maximum(label, "all values are equal");
    const double unit = 0.25 * reach.range(), mid = 0.5 * (reach.low + reach.high);
    const auto shapes = [&](const std::vector<double>& th) {
        const double loc = mid + unit * th[0], scale = unit * std::exp(th[1]);
        return fit_shapes(obs, [=](double x) { return std::asinh((x - loc) / scale); },
                          [=](double x) { return -std::log(std::hypot(scale, x - loc)); });
    };
    double ll = -kInf;
    std::vector<double> best;
    for (double loc : {0.0, -1.5, 1.5}) {
        for (double log_scale : {-1.0, 0.7}) {
            job.throw_if_cancelled();
            std::vector<double> th = {loc, log_scale};
            const double v = maximize([&](const std::vector<double>& t) { return shapes(t).ll; }, th, 0.3);
            // Scale 0 at a data value gives an infinite likelihood; a normal or lognormal shape is the limit of an infinite scale.
            const bool inside = std::abs(th[0]) < 100.0 && th[1] > -7.0 && th[1] < 4.5;
            if (inside && v > ll) {
                ll = v;
                best = th;
            }
        }
    }
    if (best.empty()) return no_maximum(label, "the tails are not longer than those of a normal or lognormal distribution; try Johnson SB");
    const auto s = shapes(best);
    return SpecialFit{{mid + unit * best[0], unit * std::exp(best[1]), s.gamma, s.delta}, ll, 4};
}

FitResult fit_johnson_sb(const std::string& label, const Obs& obs, const CensFitSettings& settings, const st::core::JobContext& job) {
    const Reach reach = support_reach(obs);
    if (!(reach.range() > 0.0)) return no_maximum(label, "all values are equal");
    if ((settings.threshold && !(*settings.threshold < reach.low)) ||
        (settings.upper_threshold && !(*settings.upper_threshold > reach.high))) {
        return make_error(ErrorCode::InvalidArgument, label + " requires values strictly between the lower and upper thresholds");
    }
    // Distances of the limits from the extreme values, as logarithms of multiples of the range.
    constexpr int kGrid = 15;
    const double from = -6.0, step = 0.7;
    const bool fix_low = settings.threshold.has_value(), fix_high = settings.upper_threshold.has_value();
    const auto low = [&](double u) { return fix_low ? *settings.threshold : reach.low - reach.range() * std::exp(u); };
    const auto high = [&](double v) { return fix_high ? *settings.upper_threshold : reach.high + reach.range() * std::exp(v); };
    const auto shapes = [&](double u, double v) {
        const double a = low(u), b = high(v);
        return fit_shapes(obs, [=](double x) { return x <= a ? -kInf : x >= b ? kInf : std::log((x - a) / (b - x)); },
                          [=](double x) { return std::log((b - a) / ((x - a) * (b - x))); });
    };
    const int nu = fix_low ? 1 : kGrid, nv = fix_high ? 1 : kGrid;
    std::vector<double> grid(static_cast<std::size_t>(nu * nv));
    const auto cell = [&](int i, int j) -> double& { return grid[static_cast<std::size_t>(i * nv + j)]; };
    for (int i = 0; i < nu; ++i) {
        job.throw_if_cancelled();
        for (int j = 0; j < nv; ++j) cell(i, j) = shapes(from + step * i, from + step * j).ll;
    }
    // The likelihood is infinite when a limit reaches the extreme value; only an interior maximum is an estimate.
    double ll = -kInf, u = 0.0, v = 0.0;
    for (int i = 0; i < nu; ++i) {
        for (int j = 0; j < nv; ++j) {
            if ((!fix_low && (i == 0 || i == nu - 1)) || (!fix_high && (j == 0 || j == nv - 1)) || !(cell(i, j) > ll)) continue;
            bool top = true;
            for (int a = std::max(0, i - 1); a <= std::min(nu - 1, i + 1); ++a) {
                for (int b = std::max(0, j - 1); b <= std::min(nv - 1, j + 1); ++b) top = top && cell(i, j) >= cell(a, b);
            }
            if (!top) continue;
            ll = cell(i, j);
            u = from + step * i;
            v = from + step * j;
        }
    }
    if (ll == -kInf) return no_maximum(label, "a limit runs to an extreme value or to infinity");
    std::vector<double> th;
    if (!fix_low) th.push_back(u);
    if (!fix_high) th.push_back(v);
    if (!th.empty()) {
        const double ends = step * (kGrid - 1);
        const auto at = [&](const std::vector<double>& t) {
            for (double w : t) {
                if (w < from || w > from + ends) return -kInf;
            }
            return shapes(fix_low ? 0.0 : t.front(), fix_high ? 0.0 : t.back()).ll;
        };
        ll = maximize(at, th, 0.3);
        for (double w : th) {
            if (w < from + 0.01 || w > from + ends - 0.01) return no_maximum(label, "a limit runs to an extreme value or to infinity");
        }
        if (!fix_low) u = th.front();
        if (!fix_high) v = th.back();
    }
    const auto s = shapes(u, v);
    return SpecialFit{{low(u), high(v) - low(u), s.gamma, s.delta}, ll, 2 + static_cast<int>(th.size())};
}

// --- Triangular --------------------------------------------------------------
class TriangularFit {
public:
    explicit TriangularFit(const Obs& obs) {
        for (const auto& o : obs) {
            if (o.exact()) exact_.push_back(o.lo);
            else ++censored_[{o.lo, o.hi}];
            for (double e : {o.lo, o.hi}) {
                if (std::isfinite(e)) ends_.push_back(e);
            }
        }
        std::sort(exact_.begin(), exact_.end());
        std::sort(ends_.begin(), ends_.end());
        ends_.erase(std::unique(ends_.begin(), ends_.end()), ends_.end());
    }

    [[nodiscard]] double ll(double a, double c, double b) const {
        double s = censored_ll(a, c, b);
        for (double x : exact_) {
            s += std::log(2.0 / (b - a));
            if (x < c) s += std::log((x - a) / (c - a));
            else if (x > c) s += std::log((b - x) / (b - c));
        }
        return s;
    }

    // Largest log-likelihood over the mode, for limits outside the data.
    std::pair<double, double> best_mode(double a, double b) const {
        const std::size_t n = exact_.size();
        std::vector<double> below(n + 1, 0.0), above(n + 1, 0.0);  // sums of log(x - a) and log(b - x) of the first values
        for (std::size_t i = 0; i < n; ++i) {
            below[i + 1] = below[i] + std::log(exact_[i] - a);
            above[i + 1] = above[i] + std::log(b - exact_[i]);
        }
        const double height = static_cast<double>(n) * std::log(2.0 / (b - a));
        const auto at = [&](double c) {
            const auto r = static_cast<std::size_t>(std::lower_bound(exact_.begin(), exact_.end(), c) - exact_.begin());
            const double k = static_cast<double>(r), m = static_cast<double>(n - r);
            return height + below[r] - (r > 0 ? k * std::log(c - a) : 0.0) + above[n] - above[r] - (r < n ? m * std::log(b - c) : 0.0) +
                   censored_ll(a, c, b);
        };
        double top = -kInf, mode = a;
        const auto keep = [&](double c) {
            const double v = at(c);
            if (v > top) {
                top = v;
                mode = c;
            }
        };
        if (censored_.empty()) {
            // Between two values the log-likelihood is a convex function of the mode, so the maximum is at a value.
            for (double x : exact_) keep(x);
            return {top, mode};
        }
        const std::size_t m = ends_.size(), stride = std::max<std::size_t>(1, m / 60);
        for (std::size_t i = 0; i < m; i += stride) keep(ends_[i]);
        const auto i = static_cast<std::size_t>(std::lower_bound(ends_.begin(), ends_.end(), mode) - ends_.begin());
        const auto opt = st::math::minimize_1d([&](double c) { return -std::max(at(c), -1e300); }, i >= stride ? ends_[i - stride] : a,
                                               i + stride < m ? ends_[i + stride] : b, 1e-9, 60);
        keep(opt.x[0]);
        return {top, mode};
    }

private:
    [[nodiscard]] double censored_ll(double a, double c, double b) const {
        const auto below = [&](double x) { return x <= a ? 0.0 : x <= c ? (x - a) * (x - a) / ((b - a) * (c - a)) : 1.0 - (b - x) * (b - x) / ((b - a) * (b - c)); };
        const auto above = [&](double x) { return x >= b ? 0.0 : x >= c ? (b - x) * (b - x) / ((b - a) * (b - c)) : 1.0 - (x - a) * (x - a) / ((b - a) * (c - a)); };
        double s = 0.0;
        for (const auto& [o, m] : censored_) {
            const auto [lo, hi] = o;
            const double p = hi == kInf ? (lo <= a ? 1.0 : above(lo)) : hi >= b ? (lo <= a ? 1.0 : above(lo)) : below(hi) - (lo <= a ? 0.0 : below(lo));
            if (!(p > 0.0)) return -kInf;
            s += m * std::log(p);
        }
        return s;
    }

    std::vector<double> exact_, ends_;
    std::map<std::pair<double, double>, double> censored_;
};

FitResult fit_triangular(const DistInfo& info, const Obs& obs, const st::core::JobContext& job) {
    const Reach reach = support_reach(obs);
    const double w = reach.range();
    if (!(w > 0.0)) return no_maximum(info.label, "all values are equal");
    const TriangularFit fit(obs);
    SpecialFit best{{}, -kInf, 3};
    const auto low = [&](double u) { return reach.low - w * std::exp(u); };
    const auto high = [&](double v) { return reach.high + w * std::exp(v); };
    const auto keep = [&](double ll, double a, double c, double b) {
        if (ll > best.log_likelihood) {
            best.log_likelihood = ll;
            best.params = {a, c, b};
        }
    };
    const auto inside = [](const std::vector<double>& t) {
        return std::all_of(t.begin(), t.end(), [](double v) { return v > -30.0 && v < 12.0; });
    };
    for (double u : {-3.0, -1.0, 0.7}) {
        for (double v : {-3.0, -1.0, 0.7}) {
            job.throw_if_cancelled();
            std::vector<double> th = {u, v};
            maximize([&](const std::vector<double>& t) { return inside(t) ? fit.best_mode(low(t[0]), high(t[1])).first : -kInf; }, th, 0.4);
            const auto [ll, c] = fit.best_mode(low(th[0]), high(th[1]));
            keep(ll, low(th[0]), c, high(th[1]));
        }
    }
    // A density that falls (or rises) over its whole range has its mode at a limit, which may equal the extreme value.
    for (double v : {-2.0, 0.0}) {
        std::vector<double> th = {v};
        const auto fall = [&](const std::vector<double>& t) { return inside(t) ? fit.ll(reach.low, reach.low, high(t[0])) : -kInf; };
        maximize(fall, th, 0.4);
        keep(fall(th), reach.low, reach.low, high(th[0]));
        th = {v};
        const auto rise = [&](const std::vector<double>& t) { return inside(t) ? fit.ll(low(t[0]), reach.high, reach.high) : -kInf; };
        maximize(rise, th, 0.4);
        keep(rise(th), low(th[0]), reach.high, reach.high);
    }
    if (!std::isfinite(best.log_likelihood) || !(best.params[2] - best.params[0] < 1e4 * w)) {
        return no_maximum(info.label, "a limit runs to infinity");
    }
    return best;
}

// --- Counts ------------------------------------------------------------------
// Largest integer k in [lo, hi] up to which the unimodal function f rises.
double unimodal_max(const std::function<double(double)>& f, double lo, double hi) {
    while (lo < hi) {
        const double mid = std::floor(0.5 * (lo + hi));
        if (f(mid + 1.0) > f(mid)) lo = mid + 1.0;
        else hi = mid;
    }
    return lo;
}

std::optional<st::core::Error> need_whole(const std::string& label, const Obs& obs) {
    for (const auto& o : obs) {
        if (o.exact() && o.lo != std::floor(o.lo)) return make_error(ErrorCode::InvalidArgument, label + " requires whole numbers");
        if ((std::isfinite(o.lo) && std::abs(o.lo) > 1e9) || (std::isfinite(o.hi) && std::abs(o.hi) > 1e9)) {
            return make_error(ErrorCode::InvalidArgument, label + " requires values of at most 1e9 in size");
        }
    }
    return std::nullopt;
}

FitResult fit_discrete_uniform(const DistInfo& info, const Obs& obs) {
    if (auto err = need_whole(info.label, obs)) return *err;
    // Largest lower limit and smallest upper limit that leave every observation possible.
    double a0 = kInf, b0 = -kInf;
    std::map<double, double> left, right;           // P(X <= c) and P(X > c), with their numbers
    std::map<std::pair<double, double>, double> between;
    for (const auto& o : obs) {
        if (!o.right()) a0 = std::min(a0, std::floor(o.hi));
        if (!o.left()) b0 = std::max(b0, o.exact() ? o.lo : std::floor(o.lo) + 1.0);
        if (o.exact()) continue;
        if (o.left()) left[std::floor(o.hi)] += 1.0;
        else if (o.right()) right[std::floor(o.lo)] += 1.0;
        else between[{std::floor(o.lo), std::floor(o.hi)}] += 1.0;
    }
    if (b0 < a0) std::swap(a0, b0);  // only the censoring limits are known on both sides
    const auto ll = [&](double a, double b) {
        double s = 0.0;
        for (const auto& [c, m] : left) s += m * std::log(std::clamp(c, a - 1.0, b) - a + 1.0);
        for (const auto& [c, m] : right) s += m * std::log(b - std::clamp(c, a - 1.0, b));
        for (const auto& [c, m] : between) s += m * std::log(std::clamp(c.second, a - 1.0, b) - std::clamp(c.first, a - 1.0, b));
        return std::isnan(s) ? -kInf : s - static_cast<double>(obs.size()) * std::log(b - a + 1.0);
    };
    // Without an uncensored value the limits of the intervals need not be the extremes of the support.
    const bool open_low = !left.empty() || !between.empty(), open_high = !right.empty() || !between.empty();
    const double far = 1e6 * (b0 - a0 + 1.0);
    const auto upper = [&](double a) { return open_high ? unimodal_max([&](double b) { return ll(a, b); }, b0, b0 + far) : b0; };
    const double a = open_low ? -unimodal_max([&](double m) { return ll(-m, upper(-m)); }, -a0, -a0 + far) : a0;
    const double b = upper(a);
    const double top = ll(a, b);
    if (!std::isfinite(top) || b - b0 > 0.5 * far || a0 - a > 0.5 * far) return no_maximum(info.label, "a limit runs to infinity");
    return SpecialFit{{a, b}, top, 2};
}

FitResult fit_hypergeometric(const DistInfo& info, const Obs& obs, const CensFitSettings& settings, const st::core::JobContext& job) {
    const std::string label = info.label;
    if (auto err = need_whole(label, obs)) return *err;
    const auto whole = [](const std::optional<double>& v, double least) { return v && *v >= least && *v <= 1e9 && *v == std::floor(*v); };
    if (!whole(settings.trials, 1.0)) {
        return make_error(ErrorCode::InvalidArgument, label + " needs the sample size (option trials, a positive whole number)");
    }
    const double n = *settings.trials;
    std::map<std::pair<double, double>, double> counts;
    double need = 0.0, low = kInf;  // items needed for the largest value; smallest value that must be possible
    for (const auto& o : obs) {
        if (o.exact() ? !(o.lo >= 0.0 && o.lo <= n) : (o.hi < 0.0 || o.lo >= n)) {
            return make_error(ErrorCode::InvalidArgument, label + " requires values from 0 to the sample size");
        }
        ++counts[{o.lo, o.hi}];
        if (!o.left()) need = std::max(need, o.exact() ? o.lo : std::max(0.0, std::floor(o.lo) + 1.0));
        low = std::min(low, o.right() ? n : std::min(n, std::floor(o.hi)));
    }
    const double smallest = std::max(n, need + n - low);
    const auto ll = [&](double population, double items) {
        const auto f = make_dist_functions(info, {population, items, n});
        double s = 0.0;
        for (const auto& [o, m] : counts) {
            const double p = o.first == o.second ? f.pdf(o.first) : o.second == kInf ? f.sf(o.first) : f.cdf(o.second) - (o.first == -kInf ? 0.0 : f.cdf(o.first));
            s += m * std::log(std::max(p, 1e-300));
        }
        return s;
    };
    const auto at = [&](double population) {
        const double items = unimodal_max([&](double m) { return ll(population, m); }, need, population - n + low);
        return std::pair{ll(population, items), items};
    };
    if (settings.population) {
        if (!whole(settings.population, smallest)) {
            return make_error(ErrorCode::InvalidArgument, label + ": the population size must be a whole number of at least " + fmt_num(smallest) + " for these data");
        }
        const auto [top, items] = at(*settings.population);
        return SpecialFit{{*settings.population, items, n}, top, 1};
    }
    std::vector<double> sizes;
    for (double v = smallest; v < std::min(1e9, 1e4 * smallest); v = std::max(v + 1.0, std::floor(1.1 * v))) sizes.push_back(v);
    std::size_t best = 0;
    std::vector<double> value;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        job.throw_if_cancelled();
        value.push_back(at(sizes[i]).first);
        if (value[i] > value[best]) best = i;
    }
    // In a large population the distribution becomes binomial and no longer depends on the population size.
    if (value[best] < value.back() + 1e-3) {
        return no_maximum(label, "the population size runs to infinity, where the distribution is binomial; specify the population size");
    }
    double top = value[best], population = sizes[best];
    const double from = best > 1 ? sizes[best - 2] : smallest, to = sizes[std::min(best + 2, sizes.size() - 1)];
    const double stride = std::max(1.0, std::floor((to - from) / 2000.0));
    for (double v = from; v <= to; v += stride) {
        job.throw_if_cancelled();
        const double t = at(v).first;
        if (t > top + 1e-12 * std::abs(top)) {
            top = t;
            population = v;
        }
    }
    return SpecialFit{{population, at(population).second, n}, top, 2};
}

}  // namespace

std::optional<st::core::Result<SpecialFit>> fit_special(const DistInfo& info, const Obs& obs, const CensFitSettings& settings,
                                                        const st::core::JobContext& job) {
    const std::string key = info.key;
    if (key == "JohnsonSU") return fit_johnson_su(info.label, obs, job);
    if (key == "JohnsonSB") return fit_johnson_sb(info.label, obs, settings, job);
    if (key == "JohnsonSL") {
        const auto r = fit_censored_distribution("Lognormal3", obs, settings, job);
        if (!r) return st::core::Result<SpecialFit>(no_maximum(info.label, "it is a 3-parameter lognormal distribution, which cannot be fitted"));
        return st::core::Result<SpecialFit>(SpecialFit{{r->params[2], -r->params[0] / r->params[1], 1.0 / r->params[1]}, r->log_likelihood, r->estimated});
    }
    if (key == "Triangular") return fit_triangular(info, obs, job);
    if (key == "DiscreteUniform") return fit_discrete_uniform(info, obs);
    if (key == "Hypergeometric") return fit_hypergeometric(info, obs, settings, job);
    if (key == "U") {
        return st::core::Result<SpecialFit>(no_maximum(info.label, "its density is infinite at both limits, so limits at the extreme values always win"));
    }
    return std::nullopt;
}

}  // namespace st::proc::detail
