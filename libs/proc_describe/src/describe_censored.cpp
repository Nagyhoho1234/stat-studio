// =============================================================================
//  describe_censored.cpp — censored-data extraction, MLE and Turnbull estimate
//  Shared by CENSORED and CENSOREDONEVAR.
// =============================================================================

#include "describe_helpers.hpp"

#include "st/math/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace st::proc::detail {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// Column for an optional input: null when the name is blank, an error when it cannot be used.
st::core::Result<const st::model::Column*> optional_numeric_column(const st::model::DataBook& databook,
                                                                   const std::string& name, const char* field) {
    const st::model::Column* none = nullptr;
    if (name.empty()) return none;
    const auto* col = databook.resolve_column(name);
    if (!col) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    std::string(field) + " column not found: " + name);
    }
    if (col->type == st::model::ColumnType::Text) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    std::string(field) + " column is not numeric: " + col->name);
    }
    return col;
}

// ---- Standard location-scale log densities, accurate far into both tails ----

double log_diff_exp(double la, double lb) {  // log(exp(la) - exp(lb)), la >= lb
    if (lb == -kInf) return la;
    return la + std::log(-std::expm1(lb - la));
}

struct StdNormal {
    static double log_pdf(double z) { return -0.5 * z * z - 0.5 * std::log(2.0 * kPi); }
    static double log_sf(double z) {
        if (z == kInf) return -kInf;
        if (z > 30.0) return log_pdf(z) - std::log(z) + std::log1p(-1.0 / (z * z));
        return std::log(0.5 * std::erfc(z / std::sqrt(2.0)));
    }
    static double log_cdf(double z) { return log_sf(-z); }
};

struct StdSev {  // smallest extreme value: log of a Weibull variable
    static double log_pdf(double z) { return z - std::exp(z); }
    static double log_sf(double z) { return -std::exp(z); }
    static double log_cdf(double z) { return z == -kInf ? -kInf : std::log(-std::expm1(-std::exp(z))); }
};

template <typename Dist>
double log_lik(const std::vector<CensoredObs>& obs, double mu, double sigma) {
    const double log_s = std::log(sigma);
    double sum = 0.0;
    for (const auto& o : obs) {
        const double a = (o.lo - mu) / sigma;
        const double b = (o.hi - mu) / sigma;
        if (o.exact()) sum += Dist::log_pdf(a) - log_s;
        else if (o.right()) sum += Dist::log_sf(a);
        else if (o.left()) sum += Dist::log_cdf(b);
        else if (a > 0.0) sum += log_diff_exp(Dist::log_sf(a), Dist::log_sf(b));
        else sum += log_diff_exp(Dist::log_cdf(b), Dist::log_cdf(a));
    }
    return sum;
}

struct LocationScaleFit {
    double mu{0.0};
    double sigma{1.0};
    double log_likelihood{0.0};
};

template <typename Dist>
st::core::Result<LocationScaleFit> fit_location_scale(const std::vector<CensoredObs>& obs) {
    // Work on standardized values so that the optimizer never sees the units of the data.
    std::vector<double> reps;
    for (const auto& o : obs) {
        reps.push_back(o.left() ? o.hi : o.right() ? o.lo : 0.5 * (o.lo + o.hi));
    }
    const auto [mn, mx] = std::minmax_element(reps.begin(), reps.end());
    const double center = 0.5 * (*mn + *mx);
    const double scale = 0.25 * (*mx - *mn);
    if (!(scale > 0.0)) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "All values are identical; nothing can be estimated");
    }
    std::vector<CensoredObs> z;
    z.reserve(obs.size());
    std::size_t n_exact = 0;
    for (const auto& o : obs) {
        const double lo = (o.lo - center) / scale;
        z.push_back({lo, o.exact() ? lo : (o.hi - center) / scale});
        if (o.exact()) ++n_exact;
    }
    auto nll = [&](const std::vector<double>& th) {
        if (std::abs(th[1]) > 20.0) return 1e300;
        const double v = -log_lik<Dist>(z, th[0], std::exp(th[1]));
        return std::isfinite(v) ? v : 1e300;
    };
    std::vector<double> x = {0.0, 0.0};
    st::math::OptimizeResult opt;
    for (int restart = 0; restart < 4; ++restart) {
        opt = st::math::nelder_mead(nll, x, restart == 0 ? 0.5 : 0.05, 1e-14, 3000);
        x = opt.x;
    }
    if (opt.fval >= 1e299 || std::abs(x[1]) > 12.0 || std::abs(x[0]) > 1e4) {
        return st::core::make_error(st::core::ErrorCode::ConvergenceFailed,
                                    "The likelihood has no maximum for this pattern of censoring "
                                    "(too few distinct uncensored or interval values)");
    }
    LocationScaleFit fit;
    fit.mu = center + scale * x[0];
    fit.sigma = scale * std::exp(x[1]);
    fit.log_likelihood = -opt.fval - static_cast<double>(n_exact) * std::log(scale);
    return fit;
}

}  // namespace

bool CensoredObs::right() const noexcept { return hi == kInf; }
bool CensoredObs::left() const noexcept { return lo == -kInf; }

st::engine::OptionSpec censor_coding_option() {
    return {"CensorCoding", "Censoring codes", st::engine::OptionKind::Enum, "Spec", 0.0, 0.0, false,
            {"Spec", "EventIs1"},
            "Spec: 0 = uncensored, 1 = right-censored, -1 = left-censored. EventIs1: 1 = event, 0 = right-censored"};
}

st::core::Result<CensoredSample> extract_censored(const st::model::DataBook& databook,
                                                  const st::engine::ProcedureRequest& request,
                                                  const std::string& data_name,
                                                  const std::string& censor_name,
                                                  const std::string& upper_name) {
    using st::core::ErrorCode;
    using st::core::make_error;
    if (data_name.empty()) return make_error(ErrorCode::InvalidArgument, "A numeric Data column is required");
    const auto dres = optional_numeric_column(databook, data_name, "Data");
    if (!dres) return dres.error();
    const auto cres = optional_numeric_column(databook, censor_name, "Censor");
    if (!cres) return cres.error();
    const auto ures = optional_numeric_column(databook, upper_name, "Upper");
    if (!ures) return ures.error();
    const auto* dcol = *dres;
    const auto* ccol = *cres;
    const auto* ucol = *ures;
    if (ucol && ccol) {
        return make_error(ErrorCode::InvalidArgument,
                          "Specify either Upper limits or a Censor column, not both");
    }
    const std::string coding = to_lower_ascii(request.option_str("CensorCoding", "Spec"));
    if (coding != "spec" && coding != "eventis1") {
        return make_error(ErrorCode::InvalidArgument, "CensorCoding must be Spec or EventIs1");
    }
    const bool event_is_1 = (coding == "eventis1");

    CensoredSample out;
    out.name = dcol->name;
    const std::size_t nrows = ucol ? std::max(dcol->size(), ucol->size()) : dcol->size();
    for (std::size_t r = 0; r < nrows; ++r) {
        if (request.is_row_excluded(r)) continue;
        const double v = dcol->as_double(r);
        const bool v_ok = st::core::is_finite_data(v);
        CensoredObs o;
        if (ucol) {
            const double u = ucol->as_double(r);
            const bool u_ok = st::core::is_finite_data(u);
            if (!v_ok && !u_ok) {
                ++out.missing_count;
                continue;
            }
            if (v_ok && u_ok && u < v) {
                return make_error(ErrorCode::InvalidArgument,
                                  "Upper limit is below the lower limit in row " + std::to_string(r + 1));
            }
            o = {v_ok ? v : -kInf, u_ok ? u : kInf};
        } else {
            double code = event_is_1 ? 1.0 : 0.0;
            if (ccol) code = ccol->as_double(r);
            if (!v_ok || !st::core::is_finite_data(code)) {
                ++out.missing_count;
                continue;
            }
            if (event_is_1) {
                if (code != 0.0 && code != 1.0) {
                    return make_error(ErrorCode::InvalidArgument,
                                      "Censor column must contain 1 (event) or 0 (right-censored); row " +
                                      std::to_string(r + 1) + " contains " + fmt_num(code));
                }
                code = 1.0 - code;
            } else if (code != 0.0 && code != 1.0 && code != -1.0) {
                return make_error(ErrorCode::InvalidArgument,
                                  "Censor column must contain 0 (uncensored), 1 (right-censored) or -1 "
                                  "(left-censored); row " + std::to_string(r + 1) + " contains " + fmt_num(code));
            }
            o = (code == 0.0) ? CensoredObs{v, v} : (code > 0.0) ? CensoredObs{v, kInf} : CensoredObs{-kInf, v};
        }
        for (double e : {o.lo, o.hi}) {
            if (std::isfinite(e) && std::abs(e) > 1e75) {
                return make_error(ErrorCode::InvalidArgument, "Values are too large to analyze (limit 1e75); rescale the data");
            }
        }
        if (o.exact()) ++out.n_exact;
        else if (o.right()) ++out.n_right;
        else if (o.left()) ++out.n_left;
        else ++out.n_interval;
        out.obs.push_back(o);
    }
    if (out.obs.size() < 2) return make_error(ErrorCode::InsufficientData, "At least 2 valid observations required");
    return out;
}

st::core::Result<CensoredFit> fit_censored(st::math::DistKind kind, const std::vector<CensoredObs>& obs) {
    using st::core::ErrorCode;
    using st::core::make_error;
    using st::math::DistKind;
    const std::string label = dist_kind_label(kind);

    if (std::all_of(obs.begin(), obs.end(), [](const CensoredObs& o) { return o.right() || o.left(); })) {
        return make_error(ErrorCode::InsufficientData,
                          label + " fit needs at least 1 uncensored or interval-censored observation");
    }
    CensoredFit fit;
    if (kind == DistKind::Normal) {
        const auto r = fit_location_scale<StdNormal>(obs);
        if (!r) return r.error();
        fit.params = {r->mu, r->sigma};
        fit.param_names = {"mean", "std_dev"};
        fit.log_likelihood = r->log_likelihood;
        return fit;
    }

    // Distributions on (0, inf): a lower limit at or below 0 carries no information.
    std::vector<CensoredObs> pos;
    pos.reserve(obs.size());
    double sum_log = 0.0;
    double sum_t = 0.0;
    std::size_t n_exact = 0;
    bool closed_form = true;
    for (auto o : obs) {
        if (o.exact() ? (o.lo < 0.0 || (o.lo == 0.0 && kind != DistKind::Exponential)) : (!o.right() && o.hi <= 0.0)) {
            return make_error(ErrorCode::InvalidArgument, label + " requires positive values");
        }
        if (!o.exact() && o.lo <= 0.0) {
            if (o.right()) continue;  // "greater than 0": no information
            o.lo = -kInf;
        }
        if (o.exact()) {
            ++n_exact;
            sum_t += o.lo;
            if (o.lo > 0.0) sum_log += std::log(o.lo);
        } else if (o.right()) {
            sum_t += o.lo;
        } else {
            closed_form = false;
        }
        pos.push_back(o);
    }

    if (kind == DistKind::Exponential) {
        double rate = 0.0;
        auto ll = [&](double lam) {
            double s = 0.0;
            for (const auto& o : pos) {
                if (o.exact()) s += std::log(lam) - lam * o.lo;
                else if (o.right()) s += -lam * o.lo;
                else if (o.left()) s += std::log(-std::expm1(-lam * o.hi));
                else s += -lam * o.lo + std::log(-std::expm1(-lam * (o.hi - o.lo)));
            }
            return s;
        };
        if (closed_form) {
            if (!(sum_t > 0.0)) return make_error(ErrorCode::InsufficientData, "Exponential fit needs a positive total time");
            rate = static_cast<double>(n_exact) / sum_t;
        } else {
            double t_max = 0.0;
            double t_min = kInf;
            for (const auto& o : pos) {
                for (double e : {o.lo, o.hi}) {
                    if (std::isfinite(e) && e > 0.0) {
                        t_max = std::max(t_max, e);
                        t_min = std::min(t_min, e);
                    }
                }
            }
            const double lo = std::log(1.0 / t_max) - 12.0;
            const double hi = std::log(1.0 / t_min) + 12.0;
            const auto opt = st::math::minimize_1d([&](double lr) { return -ll(std::exp(lr)); }, lo, hi, 1e-10, 300);
            if (opt.x[0] < lo + 1e-3 || opt.x[0] > hi - 1e-3) {
                return make_error(ErrorCode::ConvergenceFailed, "The Exponential likelihood has no maximum for these data");
            }
            rate = std::exp(opt.x[0]);
        }
        fit.params = {rate};
        fit.param_names = {"rate"};
        fit.log_likelihood = ll(rate);
        return fit;
    }

    for (auto& o : pos) {
        const bool exact = o.exact();
        o.lo = (o.lo == -kInf) ? -kInf : std::log(o.lo);
        o.hi = exact ? o.lo : (o.hi == kInf ? kInf : std::log(o.hi));
    }
    if (kind == DistKind::Lognormal) {
        const auto r = fit_location_scale<StdNormal>(pos);
        if (!r) return r.error();
        fit.params = {r->mu, r->sigma};
        fit.param_names = {"mu_log", "sigma_log"};
        fit.log_likelihood = r->log_likelihood - sum_log;
        return fit;
    }
    if (kind == DistKind::Weibull) {
        const auto r = fit_location_scale<StdSev>(pos);
        if (!r) return r.error();
        fit.params = {1.0 / r->sigma, std::exp(r->mu)};
        fit.param_names = {"shape", "scale"};
        fit.log_likelihood = r->log_likelihood - sum_log;
        return fit;
    }
    return make_error(ErrorCode::InvalidArgument, label + " is not available for censored data");
}

TurnbullResult turnbull_estimate(const std::vector<CensoredObs>& obs, const st::core::JobContext& job) {
    // Endpoint order at equal values: closed left end of an exact value, closed right end, open left end.
    using Key = std::pair<double, int>;
    auto left_key = [](const CensoredObs& o) { return Key{o.lo, o.exact() ? 0 : 2}; };
    auto right_key = [](const CensoredObs& o) { return Key{o.hi, 1}; };

    std::vector<std::pair<Key, bool>> ends;  // bool: is left end
    ends.reserve(2 * obs.size());
    for (const auto& o : obs) {
        ends.emplace_back(left_key(o), true);
        ends.emplace_back(right_key(o), false);
    }
    std::sort(ends.begin(), ends.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    TurnbullResult res;
    std::vector<Key> cl, cr;
    for (std::size_t i = 0; i + 1 < ends.size(); ++i) {
        if (ends[i].second && !ends[i + 1].second) {
            cl.push_back(ends[i].first);
            cr.push_back(ends[i + 1].first);
            res.lower.push_back(ends[i].first.first);
            res.upper.push_back(ends[i + 1].first.first);
        }
    }
    const std::size_t m = cl.size();
    // Each observation covers a contiguous run [first, last) of the innermost intervals.
    std::vector<std::pair<std::size_t, std::size_t>> run;
    run.reserve(obs.size());
    for (const auto& o : obs) {
        const auto first = std::lower_bound(cl.begin(), cl.end(), left_key(o)) - cl.begin();
        const auto last = std::upper_bound(cr.begin(), cr.end(), right_key(o)) - cr.begin();
        run.emplace_back(static_cast<std::size_t>(first), static_cast<std::size_t>(last));
    }

    // Self-consistency (EM) iterations; prefix sums make each one O(n + m).
    const double n = static_cast<double>(obs.size());
    res.mass.assign(m, 1.0 / static_cast<double>(m));
    std::vector<double> cum(m + 1), add(m + 1);
    constexpr int kMaxIter = 50000;
    for (int it = 0; it < kMaxIter; ++it) {
        if (it % 64 == 0 && job.is_cancelled()) return res;
        res.iterations = it + 1;
        cum[0] = 0.0;
        for (std::size_t j = 0; j < m; ++j) cum[j + 1] = cum[j] + res.mass[j];
        std::fill(add.begin(), add.end(), 0.0);
        for (const auto& [a, b] : run) {
            const double p = cum[b] - cum[a];
            if (p > 0.0) {
                add[a] += 1.0 / p;
                add[b] -= 1.0 / p;
            }
        }
        double w = 0.0;
        double change = 0.0;
        double total = 0.0;
        for (std::size_t j = 0; j < m; ++j) {
            w += add[j];
            const double nm = std::max(0.0, res.mass[j] * w / n);
            change = std::max(change, std::abs(nm - res.mass[j]));
            res.mass[j] = nm;
            total += nm;
        }
        for (double& v : res.mass) v /= total;
        if (change < 1e-10) {
            res.converged = true;
            break;
        }
    }
    return res;
}

}  // namespace st::proc::detail
