// =============================================================================
//  forecast_life_life.cpp — WEIBULL, LIFEREG, COXPH, LIFETABLE_INT,
//                           LIFETABLE_TIME
// =============================================================================

#include "forecast_life_common.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::fl_detail {
namespace {

using namespace st::engine;

struct SurvivalData {
    std::string time_name;
    std::vector<double> time;
    std::vector<int> event;  // 1 = failure/event, 0 = right-censored
    std::vector<size_t> rows;
    size_t n_events{0};
    size_t n_censored{0};
    bool has_censoring{false};
    std::vector<std::string> warnings;

    void recount() {
        n_events = static_cast<size_t>(std::count(event.begin(), event.end(), 1));
        n_censored = event.size() - n_events;
    }
};

enum class TimeRule { NonNegative, Positive, Any };

st::core::Result<SurvivalData> extract_survival_data(
    const st::model::DataBook& db,
    const ProcedureRequest& req,
    TimeRule rule) {
    const auto t_col = required_column(db, req, "Time");
    if (!t_col) return t_col.error();
    const auto c_col = optional_column(db, req, "Censoring");
    if (!c_col) return c_col.error();
    const bool one_is_event = event_is_one(req);

    SurvivalData sd;
    sd.time_name = (*t_col)->name;
    sd.has_censoring = (*c_col != nullptr);
    size_t n_bad_time = 0, n_no_code = 0;
    for (size_t r = 0; r < (*t_col)->size(); ++r) {
        if (req.is_row_excluded(r)) continue;
        const double t = (*t_col)->as_double(r);
        if (!st::core::is_finite_data(t)) continue;
        if ((rule == TimeRule::Positive && t <= 0.0) || (rule == TimeRule::NonNegative && t < 0.0)) {
            ++n_bad_time;
            continue;
        }
        int ev = 1;
        if (*c_col) {
            const auto flag = parse_event_flag(**c_col, r, one_is_event);
            if (!flag) return flag.error();
            ev = *flag;
            if (ev < 0) {
                ++n_no_code;
                continue;
            }
        }
        sd.time.push_back(t);
        sd.event.push_back(ev);
        sd.rows.push_back(r);
    }
    if (n_bad_time > 0) {
        sd.warnings.push_back(std::to_string(n_bad_time) + " row(s) with a " +
                              (rule == TimeRule::Positive ? "zero or negative" : "negative") + " time were left out.");
    }
    if (n_no_code > 0) {
        sd.warnings.push_back(std::to_string(n_no_code) + " row(s) without a censoring code were left out.");
    }
    if (sd.time.empty()) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData, "No usable observations");
    }
    sd.recount();
    return sd;
}

st::core::Error no_failures_error(const ProcedureRequest& req) {
    return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                "All observations are censored; at least one failure is required. " +
                                    censor_coding_note(req));
}

struct Predictors {
    Eigen::MatrixXd X;  // without intercept, columns linearly independent of it and of each other
    std::vector<std::string> names;
};

// Predictor columns for the rows in `sd` (rows with a missing predictor are removed from it).
// Text columns become 0/1 indicators of every level but the first.
st::core::Result<Predictors> extract_predictors(const st::model::DataBook& db, const ProcedureRequest& req,
                                                SurvivalData& sd) {
    const auto names = req.input_list("Predictors");
    if (names.empty()) return invalid_arg("At least one predictor is required");
    std::vector<const st::model::Column*> cols;
    for (const auto& nm : names) {
        const auto* c = db.resolve_column(nm);
        if (!c) return invalid_arg("Predictor not found: " + nm);
        cols.push_back(c);
    }
    const auto usable = [](const st::model::Column& c, size_t r) {
        if (r >= c.size() || c.is_missing(r)) return false;
        return c.type == st::model::ColumnType::Text ? !trim_copy(c.text[r]).empty()
                                                     : st::core::is_finite_data(c.as_double(r));
    };
    for (const auto* c : cols) {
        if (std::none_of(sd.rows.begin(), sd.rows.end(), [&](size_t r) { return usable(*c, r); })) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Predictor '" + c->name + "' has no usable values in the analysed rows");
        }
    }
    SurvivalData kept = sd;
    kept.time.clear();
    kept.event.clear();
    kept.rows.clear();
    for (size_t i = 0; i < sd.rows.size(); ++i) {
        if (!std::all_of(cols.begin(), cols.end(), [&](const auto* c) { return usable(*c, sd.rows[i]); })) continue;
        kept.time.push_back(sd.time[i]);
        kept.event.push_back(sd.event[i]);
        kept.rows.push_back(sd.rows[i]);
    }
    if (kept.rows.size() < sd.rows.size()) {
        kept.warnings.push_back(std::to_string(sd.rows.size() - kept.rows.size()) +
                                " row(s) with a missing predictor were left out.");
    }
    kept.recount();
    sd = std::move(kept);
    const auto n = static_cast<Eigen::Index>(sd.rows.size());
    if (n < 2) return st::core::make_error(st::core::ErrorCode::InsufficientData, "No complete observations");

    std::vector<Eigen::VectorXd> columns;
    std::vector<std::string> col_names;
    for (const auto* c : cols) {
        if (c->type != st::model::ColumnType::Text) {
            Eigen::VectorXd v(n);
            for (Eigen::Index i = 0; i < n; ++i) v(i) = c->as_double(sd.rows[static_cast<size_t>(i)]);
            columns.push_back(std::move(v));
            col_names.push_back(c->name);
            continue;
        }
        std::map<std::string, Eigen::VectorXd> levels;
        for (Eigen::Index i = 0; i < n; ++i) {
            auto [it, is_new] = levels.try_emplace(trim_copy(c->text[sd.rows[static_cast<size_t>(i)]]));
            if (is_new) it->second = Eigen::VectorXd::Zero(n);
            it->second(i) = 1.0;
            if (levels.size() > 50) return invalid_arg("Text predictor '" + c->name + "' has more than 50 levels");
        }
        if (levels.size() < 2) sd.warnings.push_back("Predictor '" + c->name + "' was left out: it has only one level.");
        for (auto it = std::next(levels.begin()); it != levels.end(); ++it) {
            columns.push_back(it->second);
            col_names.push_back(c->name + "=" + it->first);
        }
    }

    Predictors out;
    std::vector<Eigen::VectorXd> basis;
    std::vector<Eigen::VectorXd> kept_cols;
    for (size_t j = 0; j < columns.size(); ++j) {
        Eigen::VectorXd v = columns[j].array() - columns[j].mean();
        const double centred = v.norm();
        const bool constant = centred <= 1e-10 * columns[j].norm();
        if (!constant) {
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& b : basis) v -= b.dot(v) * b;
            }
        }
        if (constant || v.norm() <= 1e-8 * centred) {
            sd.warnings.push_back("Predictor '" + col_names[j] + "' was left out: it is " +
                                  (constant ? "constant." : "a linear combination of the other predictors."));
            continue;
        }
        basis.push_back(v.normalized());
        kept_cols.push_back(columns[j]);
        out.names.push_back(col_names[j]);
    }
    if (kept_cols.empty()) return invalid_arg("No predictor varies in the analysed rows");
    out.X.resize(n, static_cast<Eigen::Index>(kept_cols.size()));
    for (size_t j = 0; j < kept_cols.size(); ++j) out.X.col(static_cast<Eigen::Index>(j)) = kept_cols[j];
    return out;
}

double normal_two_sided(double z) {
    return std::isnan(z) ? kNaN : 2.0 * st::math::normal_sf(std::abs(z));
}

// -----------------------------------------------------------------------------
// 6. WEIBULL — Weibull analysis of right-censored life data, by group
// -----------------------------------------------------------------------------

struct WeibullSettings {
    bool rank_regression{false};
    double threshold{0.0};
    bool estimate_threshold{false};
    double fixed_shape{0.0};  // > 0: shape is known, only the scale is estimated (Weibayes)
    double conf{0.95};
};

struct WeibullFit {
    double shape{kNaN}, scale{kNaN}, threshold{0.0};
    double log_lik{kNaN};
    double r_squared{kNaN};                                      // rank regression only
    Eigen::Matrix3d cov = Eigen::Matrix3d::Constant(kNaN);       // of ln shape, ln scale, threshold
    bool shape_known{false};
    bool lower_bound{false};                                     // no failures: scale is a lower confidence bound
    size_t n{0}, n_events{0};

    [[nodiscard]] double cdf(double t) const {
        return t > threshold ? -std::expm1(-std::pow((t - threshold) / scale, shape)) : 0.0;
    }
    [[nodiscard]] double quantile(double p) const { return threshold + scale * std::pow(-std::log1p(-p), 1.0 / shape); }
};

// Root in b of sum over groups r_g [sum(u e^{bu}) / sum(e^{bu})]_g - r / b - sum(u over failures) = 0, the
// likelihood equation of a shape shared by all groups. The left side increases in b.
// `u` = ln(time / largest time of the group). Returns NaN when there is no finite solution.
double solve_weibull_shape(const std::vector<std::vector<double>>& u, const std::vector<std::vector<int>>& event) {
    double r = 0.0, sum_fail = 0.0;
    std::vector<double> r_group;
    for (size_t g = 0; g < u.size(); ++g) {
        double rg = 0.0;
        for (size_t i = 0; i < u[g].size(); ++i) {
            if (!event[g][i]) continue;
            rg += 1.0;
            sum_fail += u[g][i];
        }
        r_group.push_back(rg);
        r += rg;
    }
    if (!(r > 0.0) || sum_fail > -1e-12 * r) return kNaN;  // every failure at the longest time
    const auto score = [&](double b) {
        double s = -r / b - sum_fail;
        for (size_t g = 0; g < u.size(); ++g) {
            double s0 = 0.0, s1 = 0.0;
            for (double ui : u[g]) {
                const double w = std::exp(b * ui);
                s0 += w;
                s1 += w * ui;
            }
            s += r_group[g] * s1 / s0;
        }
        return s;
    };
    double lo = 1e-6, hi = 1.0;
    while (score(hi) < 0.0 && hi < 1e12) hi *= 2.0;
    for (int it = 0; it < 200 && hi - lo > 1e-14 * hi; ++it) {
        const double mid = (lo > 0.01 * hi) ? 0.5 * (lo + hi) : std::sqrt(lo * hi);
        (score(mid) < 0.0 ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

// ln(x / largest x) for times measured from the threshold
std::vector<double> log_scaled(const std::vector<double>& time, double threshold, double& log_max) {
    std::vector<double> u;
    for (double t : time) u.push_back(std::log(t - threshold));
    log_max = *std::max_element(u.begin(), u.end());
    for (double& v : u) v -= log_max;
    return u;
}

// ln of the maximum likelihood scale for a given shape
double weibull_log_scale(const std::vector<double>& u, double log_max, double shape, double r) {
    double s = 0.0;
    for (double ui : u) s += std::exp(shape * ui);
    return log_max + std::log(s / r) / shape;
}

double weibull_log_lik(const std::vector<double>& u, double log_max, const std::vector<int>& event, double shape, double log_scale) {
    double ll = 0.0;
    for (size_t i = 0; i < u.size(); ++i) {
        const double w = u[i] + log_max, z = shape * (w - log_scale);
        ll += (event[i] ? std::log(shape) + z - w : 0.0) - std::exp(z);
    }
    return ll;
}

// Failures with their median rank plotting positions: x = ln(time - threshold), y = ln(-ln(1 - F)).
// Censored items raise the rank increment of the failures after them.
void median_rank_points(const std::vector<double>& time, const std::vector<int>& event, double threshold,
                        std::vector<double>& x, std::vector<double>& y) {
    const size_t n = time.size();
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return time[a] != time[b] ? time[a] < time[b] : event[a] > event[b];
    });
    const double dn = static_cast<double>(n);
    double rank = 0.0, increment = 1.0;
    for (size_t i = 0; i < n; ++i) {
        if (!event[order[i]]) {
            // Items after this one: n - i - 1
            increment = (dn + 1.0 - rank) / (1.0 + static_cast<double>(n - i - 1));
            continue;
        }
        rank += increment;
        x.push_back(std::log(time[order[i]] - threshold));
        y.push_back(std::log(-std::log1p(-(rank - 0.3) / (dn + 0.4))));
    }
}

st::core::Result<WeibullFit> fit_weibull(const std::vector<double>& time, const std::vector<int>& event, const WeibullSettings& set) {
    WeibullFit f;
    f.n = time.size();
    f.n_events = static_cast<size_t>(std::count(event.begin(), event.end(), 1));
    f.threshold = set.threshold;
    f.shape_known = set.fixed_shape > 0.0;
    const double r = static_cast<double>(f.n_events);
    const auto insufficient = [](const std::string& msg) { return st::core::make_error(st::core::ErrorCode::InsufficientData, msg); };
    double log_max = 0.0;

    if (f.n_events == 0) {
        if (!f.shape_known) {
            return insufficient("All observations are censored; at least one failure is required unless the shape is known.");
        }
        const auto u = log_scaled(time, f.threshold, log_max);
        f.shape = set.fixed_shape;
        f.scale = std::exp(weibull_log_scale(u, log_max, f.shape, -std::log1p(-set.conf)));
        f.lower_bound = true;
        return f;
    }

    if (set.rank_regression) {
        std::vector<double> x, y;
        median_rank_points(time, event, f.threshold, x, y);
        const double m = static_cast<double>(x.size());
        const double mx = std::accumulate(x.begin(), x.end(), 0.0) / m, my = std::accumulate(y.begin(), y.end(), 0.0) / m;
        double sxx = 0.0, sxy = 0.0, syy = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
            sxx += (x[i] - mx) * (x[i] - mx);
            sxy += (x[i] - mx) * (y[i] - my);
            syy += (y[i] - my) * (y[i] - my);
        }
        if (x.size() < 2 || !(sxx > 1e-24 * m * (1.0 + mx * mx))) {
            return insufficient("Rank regression needs failures at two or more different times.");
        }
        // ln(time) is regressed on the plotting position
        const double slope = sxy / syy;
        f.shape = 1.0 / slope;
        f.scale = std::exp(mx - slope * my);
        f.r_squared = sxy * sxy / (sxx * syy);
        const auto u = log_scaled(time, f.threshold, log_max);
        f.log_lik = weibull_log_lik(u, log_max, event, f.shape, std::log(f.scale));
        return f;
    }

    // Maximum likelihood for a given threshold; NaN when there is none
    const auto fit_at = [&](double threshold) {
        const auto u = log_scaled(time, threshold, log_max);
        f.threshold = threshold;
        f.shape = f.shape_known ? set.fixed_shape : solve_weibull_shape({u}, {event});
        if (std::isnan(f.shape)) return kNaN;
        const double log_scale = weibull_log_scale(u, log_max, f.shape, r);
        f.scale = std::exp(log_scale);
        f.log_lik = weibull_log_lik(u, log_max, event, f.shape, log_scale);
        return f.log_lik;
    };
    if (set.estimate_threshold) {
        // The likelihood grows without limit as the threshold approaches the first failure when the
        // shape is below 1, so the estimate is the highest interior maximum with a shape above 1.
        const auto [mn, mx] = std::minmax_element(time.begin(), time.end());
        const double first = *mn, range = *mx - *mn;
        if (f.n_events < 3 || !(range > 0.0)) return insufficient("Estimating the threshold needs at least 3 failures at different times.");
        constexpr int kSteps = 140;
        const auto gap = [&](double k) { return range * std::pow(10.0, -4.0 + 7.0 * k / kSteps); };  // first time - threshold
        const auto profile = [&](double k) {
            const double ll = fit_at(first - gap(k));
            return std::isnan(ll) || f.shape <= 1.0 ? -std::numeric_limits<double>::infinity() : ll;
        };
        std::vector<double> ll;
        for (int k = 0; k <= kSteps; ++k) ll.push_back(profile(k));
        int best = -1;
        for (int k = 1; k < kSteps; ++k) {
            const auto i = static_cast<size_t>(k);
            if (std::isfinite(ll[i]) && std::isfinite(ll[i - 1]) && ll[i] >= ll[i - 1] && ll[i] > ll[i + 1] &&
                (best < 0 || ll[i] > ll[static_cast<size_t>(best)])) best = k;
        }
        if (best < 0) {
            return insufficient("The threshold cannot be estimated from these data: the likelihood has no maximum. Enter a threshold instead.");
        }
        const double k_opt = st::math::minimize_1d([&](double k) { return -profile(k); }, best - 1.0, best + 1.0, 1e-10, 300).x[0];
        (void)profile(k_opt);
    } else if (std::isnan(fit_at(set.threshold))) {
        return insufficient("The Weibull shape cannot be estimated: every failure is at the longest time. "
                            "Enter a fixed shape to estimate the scale only.");
    }

    // Observed information of (ln shape, ln scale, threshold)
    Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
    const double log_scale = std::log(f.scale);
    for (size_t i = 0; i < f.n; ++i) {
        const double x = time[i] - f.threshold, z = f.shape * (std::log(x) - log_scale), ez = std::exp(z);
        const Eigen::Vector3d g(z, -f.shape, -f.shape / x);
        Eigen::Matrix3d h = Eigen::Matrix3d::Zero();  // second derivatives of z
        h(0, 0) = z;
        h(0, 1) = h(1, 0) = -f.shape;
        h(0, 2) = h(2, 0) = -f.shape / x;
        h(2, 2) = -f.shape / (x * x);
        info += ez * (g * g.transpose() + h);
        if (event[i]) {
            info -= h;
            info(2, 2) -= 1.0 / (x * x);  // of -ln(x)
        }
    }
    std::vector<Eigen::Index> free;
    if (!f.shape_known) free.push_back(0);
    free.push_back(1);
    if (set.estimate_threshold) free.push_back(2);
    f.cov.setZero();
    if (set.estimate_threshold && f.shape <= 2.0) {
        f.cov.setConstant(kNaN);  // the usual large sample theory does not hold
    } else {
        const Eigen::MatrixXd part = Eigen::MatrixXd(info(free, free)).inverse();
        for (size_t a = 0; a < free.size(); ++a) {
            for (size_t b = 0; b < free.size(); ++b) {
                f.cov(free[a], free[b]) = part(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b));
            }
        }
    }
    return f;
}

enum class CensorType { Random, TypeI, TypeII };

struct WeibullGof {
    double d_plus{kNaN}, d_minus{kNaN}, d{kNaN}, kuiper{kNaN};
    double w2{kNaN}, a2{kNaN};  // complete samples and Type I / II censoring only
};

// Distances between the fitted distribution and the empirical one (Kaplan-Meier for random
// censoring; for Type I / II censoring the failures as a complete sample from F / B).
WeibullGof weibull_gof(const std::vector<double>& time, const std::vector<int>& event, const WeibullFit& f, CensorType type) {
    WeibullGof out;
    const size_t n = time.size();
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return time[a] != time[b] ? time[a] < time[b] : event[a] > event[b];
    });
    const size_t r = f.n_events;
    const bool complete = r == n;
    double plus = 0.0, minus = 0.0;
    if (complete || type != CensorType::Random) {
        double b = 1.0;
        if (!complete) b = type == CensorType::TypeI ? f.cdf(time[order.back()]) : static_cast<double>(r) / static_cast<double>(n);
        const double m = static_cast<double>(r);
        std::vector<double> z;
        for (size_t i : order) {
            if (event[i]) z.push_back(f.cdf(time[i]) / b);
        }
        double w2 = 1.0 / (12.0 * m), a = 0.0;
        for (size_t i = 0; i < r; ++i) {
            const double di = static_cast<double>(i);
            plus = std::max(plus, (di + 1.0) / m - z[i]);
            minus = std::max(minus, z[i] - di / m);
            w2 += std::pow(z[i] - (2.0 * di + 1.0) / (2.0 * m), 2);
            a += (2.0 * di + 1.0) * std::log(z[i]) + (2.0 * m - 1.0 - 2.0 * di) * std::log1p(-z[i]);
        }
        out.w2 = w2;
        out.a2 = std::isfinite(a) ? -m - a / m : std::numeric_limits<double>::infinity();  // a fitted value above 1
    } else {
        double s = 1.0;
        for (size_t i = 0; i < n;) {
            const double t = time[order[i]];
            const double at_risk = static_cast<double>(n - i);
            double failed = 0.0;
            for (; i < n && time[order[i]] == t; ++i) failed += event[order[i]];
            if (failed == 0.0) continue;
            const double ft = f.cdf(t);
            minus = std::max(minus, ft - (1.0 - s));
            s *= 1.0 - failed / at_risk;
            plus = std::max(plus, (1.0 - s) - ft);
        }
    }
    out.d_plus = plus;
    out.d_minus = minus;
    out.d = std::max(plus, minus);
    out.kuiper = plus + minus;
    return out;
}

struct WeibullGofP {
    double d{kNaN}, kuiper{kNaN}, w2{kNaN}, a2{kNaN};
    int n_sim{0};
};

// p-values from samples of the fitted distribution that are censored in the same way and fitted again
WeibullGofP simulate_weibull_gof(const std::vector<double>& time, const std::vector<int>& event, const WeibullFit& fit,
                                 const WeibullGof& observed, const WeibullSettings& set, CensorType type,
                                 const st::core::JobContext& job) {
    const size_t n = time.size(), r = fit.n_events;
    // Random censoring times come from the Kaplan-Meier estimate of their own distribution
    std::vector<std::pair<double, double>> censor_steps;  // time, probability of a later censoring time
    if (type == CensorType::Random && r < n) {
        std::vector<size_t> order(n);
        std::iota(order.begin(), order.end(), size_t{0});
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return time[a] != time[b] ? time[a] < time[b] : event[a] > event[b];
        });
        double g = 1.0;
        for (size_t i = 0; i < n; ++i) {
            if (event[order[i]]) continue;
            g *= 1.0 - 1.0 / static_cast<double>(n - i);
            censor_steps.emplace_back(time[order[i]], g);
        }
    }
    const double t_end = *std::max_element(time.begin(), time.end());
    const int wanted = static_cast<int>(std::clamp<size_t>(600000 / n, 200, 5000));
    st::math::StatRng rng(20240229ULL);
    std::vector<double> t(n);
    std::vector<int> ev(n);
    double d = 1.0, kuiper = 1.0, w2 = 1.0, a2 = 1.0;
    int done = 0;
    for (int tries = 0; done < wanted && tries < 2 * wanted; ++tries) {
        if (tries % 32 == 0) job.throw_if_cancelled();
        for (size_t i = 0; i < n; ++i) {
            t[i] = fit.threshold + rng.weibull(fit.shape, fit.scale);
            ev[i] = 1;
            double limit = std::numeric_limits<double>::infinity();
            if (type == CensorType::TypeI) limit = t_end;
            if (!censor_steps.empty()) {
                const double p = rng.uniform();
                const auto it = std::find_if(censor_steps.begin(), censor_steps.end(), [&](const auto& c) { return c.second <= p; });
                if (it != censor_steps.end()) limit = it->first;
            }
            if (t[i] > limit) {
                t[i] = limit;
                ev[i] = 0;
            }
        }
        if (type == CensorType::TypeII) {
            std::sort(t.begin(), t.end());
            for (size_t i = r; i < n; ++i) {
                t[i] = t[r - 1];
                ev[i] = 0;
            }
        }
        const auto again = fit_weibull(t, ev, set);
        if (!again || again->lower_bound) continue;
        const auto g = weibull_gof(t, ev, *again, std::count(ev.begin(), ev.end(), 0) > 0 ? type : CensorType::Random);
        d += g.d >= observed.d;
        kuiper += g.kuiper >= observed.kuiper;
        w2 += g.w2 >= observed.w2;
        a2 += g.a2 >= observed.a2;
        ++done;
    }
    WeibullGofP out;
    out.n_sim = done;
    if (done < 100) return out;
    const double total = done + 1.0;
    out.d = d / total;
    out.kuiper = kuiper / total;
    if (std::isfinite(observed.w2)) out.w2 = w2 / total;
    if (std::isfinite(observed.a2)) out.a2 = a2 / total;
    return out;
}

class WeibullProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "WEIBULL",
            "Weibull Analysis",
            "Describe/Reliability/Weibull Analysis",
            "Describe",
            "Fits a Weibull distribution with optional right-censoring by maximum likelihood or rank regression, for all "
            "data or by group. Computes shape, scale, threshold, MTTF, B-life quantiles, goodness of fit, a comparison of the "
            "groups, and reliability/hazard/probability plots.",
            "Weibull Analysis.md",
            {"weibull", "reliability", "mle", "censored", "b10", "mttf", "hazard"},
            {"WEIBULL_ANALYSIS"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Time", "Failure / Censoring Time", InputKind::NumericColumn, true, "Positive failure or censoring times"},
            {"Censoring", "Censored", InputKind::AnyColumn, false, "0 = failure, 1 = censored (see the Censoring codes option)"},
            {"Group", "Group", InputKind::AnyColumn, false, "A separate distribution is fitted to every group"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            censor_coding_option(),
            {"Method", "Estimation Method", OptionKind::Enum, "MaximumLikelihood", 0.0, 0.0, false,
             {"MaximumLikelihood", "RankRegression"}, "Rank regression fits a line to the Weibull plot (median ranks)"},
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for parameter and quantile intervals"},
            {"BQuantiles", "B-Life Percentiles (%)", OptionKind::String, "1,5,10,50,90,95", 0.0, 0.0, false, {},
             "Comma-separated unreliability percentiles for B-life table"},
            {"Threshold", "Threshold (lower limit of life)", OptionKind::Double, 0.0, 0.0, 0.0, false, {},
             "Known time before which no failure can occur (3-parameter Weibull with a given threshold)"},
            {"EstimateThreshold", "Estimate the Threshold", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Estimate the threshold from the data (maximum likelihood only)"},
            {"FixedShape", "Known Shape (0 = estimate)", OptionKind::Double, 0.0, 0.0, 1000.0, true, {},
             "Shape taken from experience (Weibayes); only the scale is then estimated"},
            {"CensorType", "Type of Censoring", OptionKind::Enum, "Random", 0.0, 0.0, false, {"Random", "TypeI", "TypeII"},
             "For the goodness-of-fit tests. TypeI: test stopped at a given time; TypeII: after a given number of failures"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"parameters", "Weibull Parameters", OutputKind::Table, true, {}},
            {"quantiles", "B-Life Quantiles", OutputKind::Table, true, {}},
            {"goodness_of_fit", "Goodness-of-Fit Tests", OutputKind::Table, true, {}},
            {"group_comparison", "Comparison of Groups", OutputKind::Table, true, {}},
            {"reliability_plot", "Reliability Function R(t)", OutputKind::Plot, true, {}},
            {"hazard_plot", "Hazard Function h(t)", OutputKind::Plot, true, {}},
            {"prob_plot", "Weibull Probability Plot", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        WeibullSettings set;
        set.rank_regression = to_lower_copy(req.option_str("Method", "MaximumLikelihood")) == "rankregression";
        set.threshold = req.option_double("Threshold", 0.0);
        set.estimate_threshold = req.option_bool("EstimateThreshold", false);
        set.fixed_shape = req.option_double("FixedShape", 0.0);
        const double conf_pct = get_confidence_pct(req);
        set.conf = conf_pct / 100.0;
        if (set.rank_regression && (set.fixed_shape > 0.0 || set.estimate_threshold)) {
            return invalid_arg("A known shape or an estimated threshold needs the maximum likelihood method");
        }
        if (set.fixed_shape > 0.0 && set.estimate_threshold) return invalid_arg("The threshold can only be estimated together with the shape");
        const std::string ct = to_lower_copy(req.option_str("CensorType", "Random"));
        const CensorType censor_type = ct == "typei" ? CensorType::TypeI : (ct == "typeii" ? CensorType::TypeII : CensorType::Random);
        const auto pcts = parse_numbers(req.option_str("BQuantiles", "1,5,10,50,90,95"), "B-Life Percentiles");
        if (!pcts) return pcts.error();
        for (double pct : *pcts) {
            if (pct <= 0.0 || pct >= 100.0) return invalid_arg("B-Life Percentiles must lie between 0 and 100");
        }

        auto sd_res = extract_survival_data(databook, req, TimeRule::Any);
        if (!sd_res) return sd_res.error();
        const SurvivalData& sd = *sd_res;
        const auto group_col = optional_column(databook, req, "Group");
        if (!group_col) return group_col.error();
        const bool grouped = *group_col != nullptr;

        ProcedureOutput out;
        out.warnings = sd.warnings;

        struct Group {
            std::string label;
            std::vector<double> time;
            std::vector<int> event;
            WeibullFit fit;
        };
        std::map<std::pair<double, std::string>, Group> by_key;  // numbers in numeric, text in alphabetic order
        size_t n_low = 0, n_no_group = 0;
        for (size_t i = 0; i < sd.time.size(); ++i) {
            std::pair<double, std::string> key{0.0, ""};
            if (grouped) {
                const auto& c = **group_col;
                const size_t row = sd.rows[i];
                const bool missing = row >= c.size() || c.is_missing(row);
                if (!missing && c.type == st::model::ColumnType::Text) key.second = trim_copy(c.text[row]);
                else if (!missing) key = {c.as_double(row), fmt_num(c.as_double(row), 10)};
                if (key.second.empty()) {
                    ++n_no_group;
                    continue;
                }
            }
            if (!set.estimate_threshold && sd.time[i] <= set.threshold) {
                ++n_low;
                continue;
            }
            Group& g = by_key[key];
            g.label = key.second;
            g.time.push_back(sd.time[i]);
            g.event.push_back(sd.event[i]);
            if (by_key.size() > 50) return invalid_arg("The group column has more than 50 different values");
        }
        if (n_low > 0) {
            out.warnings.push_back(std::to_string(n_low) + " row(s) with a time at or below " + fmt_num(set.threshold) + " were left out.");
        }
        if (n_no_group > 0) out.warnings.push_back(std::to_string(n_no_group) + " row(s) without a group were left out.");

        std::vector<Group> groups;
        std::string last_problem;
        for (auto& [key, g] : by_key) {
            if (g.time.size() < 2) {
                last_problem = "WEIBULL requires at least 2 observations above the threshold";
            } else if (auto fit = fit_weibull(g.time, g.event, set)) {
                g.fit = *fit;
                groups.push_back(std::move(g));
                continue;
            } else {
                last_problem = fit.error().message;
            }
            if (grouped) out.warnings.push_back("Group " + g.label + " was left out: " + last_problem);
        }
        if (groups.empty()) {
            if (last_problem.empty()) last_problem = "WEIBULL requires at least 2 observations above the threshold";
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        last_problem + (sd.has_censoring ? " " + censor_coding_note(req) : ""));
        }
        const auto censored_times_equal = [](const Group& g) {
            double t = kNaN;
            for (size_t i = 0; i < g.time.size(); ++i) {
                if (g.event[i]) continue;
                if (!std::isnan(t) && g.time[i] != t) return false;
                t = g.time[i];
            }
            return std::isnan(t) || *std::max_element(g.time.begin(), g.time.end()) == t;
        };
        if (censor_type != CensorType::Random && !std::all_of(groups.begin(), groups.end(), censored_times_equal)) {
            return invalid_arg("Type I and Type II censoring need the same time for all censored items, not before any failure");
        }

        const double z_crit = st::math::normal_quantile(0.5 + 0.5 * set.conf);
        const char* method = set.rank_regression ? "rank regression" : (set.fixed_shape > 0.0 ? "known shape (Weibayes)" : "MLE");
        out.procedure_id = "WEIBULL";
        out.title = "Weibull Reliability Analysis";
        const auto with_group = [&](std::vector<std::string> h) {
            if (grouped) h.insert(h.begin(), "Group");
            return h;
        };
        const auto add_row = [&](TableOutput& t, const Group& g, std::vector<CellValue> row) {
            if (grouped) row.insert(row.begin(), cell_str(g.label));
            row.resize(t.headers.size(), std::monostate{});
            t.rows.push_back(std::move(row));
        };

        TableOutput par, quant;
        par.key = "parameters";
        par.title = std::string("Weibull Parameter Estimates, ") + method + " (" + fmt_num(conf_pct, 4) + "% CI)";
        par.headers = with_group({"Parameter", "Estimate", "Std. Error", "Lower CI", "Upper CI"});
        quant.key = "quantiles";
        quant.title = "B-Life Quantiles (Failure Time Percentiles)";
        quant.headers = with_group({"Percent Failed", "Time Quantile", "Lower CI", "Upper CI"});
        for (const auto& g : groups) {
            const WeibullFit& f = g.fit;
            const double se_log_shape = f.shape_known ? kNaN : std::sqrt(f.cov(0, 0));
            const double se_log_scale = std::sqrt(f.cov(1, 1));
            const double se_threshold = std::sqrt(f.cov(2, 2));
            const double gamma1 = std::tgamma(1.0 + 1.0 / f.shape);
            const double mttf = f.threshold + f.scale * gamma1;
            const double sd_life = f.scale * std::sqrt(std::max(0.0, std::tgamma(1.0 + 2.0 / f.shape) - gamma1 * gamma1));
            const double n_par = (f.shape_known ? 1.0 : 2.0) + (set.estimate_threshold ? 1.0 : 0.0);
            // Rank regression does not maximise the likelihood, so it has no information criteria
            const double aic = set.rank_regression ? kNaN : -2.0 * f.log_lik + 2.0 * n_par;
            const double bic = set.rank_regression ? kNaN : -2.0 * f.log_lik + n_par * std::log(static_cast<double>(f.n));
            const auto times = [&](double v, double se) { return v * std::exp(z_crit * se); };
            add_row(par, g, {cell_str("Shape (beta)"), cell_num(f.shape), cell_num(f.shape * se_log_shape),
                             cell_num(times(f.shape, -se_log_shape)), cell_num(times(f.shape, se_log_shape))});
            add_row(par, g, {cell_str("Scale (eta)"), cell_num(f.scale), cell_num(f.scale * se_log_scale),
                             cell_num(times(f.scale, -se_log_scale)), cell_num(times(f.scale, se_log_scale))});
            if (set.estimate_threshold) {
                add_row(par, g, {cell_str("Threshold"), cell_num(f.threshold), cell_num(se_threshold),
                                 cell_num(f.threshold - z_crit * se_threshold), cell_num(f.threshold + z_crit * se_threshold)});
            }
            add_row(par, g, {cell_str("MTTF"), cell_num(mttf)});
            add_row(par, g, {cell_str("Std. Deviation of Life"), cell_num(sd_life)});
            if (set.rank_regression) {
                add_row(par, g, {cell_str("R-Squared (%)"), cell_num(100.0 * f.r_squared)});
            } else {
                add_row(par, g, {cell_str("Log-Likelihood"), cell_num(f.log_lik)});
                add_row(par, g, {cell_str("AIC"), cell_num(aic)});
                add_row(par, g, {cell_str("BIC"), cell_num(bic)});
            }
            if (f.lower_bound) {
                out.warnings.push_back((grouped ? "Group " + g.label + ": there" : std::string("There")) +
                                       " are no failures, so the scale is its lower " + fmt_num(conf_pct, 4) + "% confidence bound, not an estimate.");
            }
            if (set.estimate_threshold && std::isnan(se_threshold)) {
                out.warnings.push_back((grouped ? "Group " + g.label + ": standard" : std::string("Standard")) +
                                       " errors are not available because the shape is not above 2.");
            }

            for (double pct : *pcts) {
                const double c_p = std::log(-std::log1p(-pct / 100.0));
                const double above = f.scale * std::exp(c_p / f.shape);  // quantile minus threshold
                const Eigen::Vector3d grad(-c_p / f.shape, 1.0, set.estimate_threshold ? 1.0 / above : 0.0);
                const double se_log = std::sqrt(std::max(0.0, grad.dot(f.cov * grad)));
                const double se = std::isnan(f.cov(1, 1)) ? kNaN : se_log;
                const double lo = set.estimate_threshold ? above * (1.0 - z_crit * se) : above * std::exp(-z_crit * se);
                const double hi = set.estimate_threshold ? above * (1.0 + z_crit * se) : above * std::exp(z_crit * se);
                add_row(quant, g, {cell_num(pct), cell_num(f.threshold + above), cell_num(f.threshold + lo), cell_num(f.threshold + hi)});
            }

            const std::string tag = grouped ? "_" + g.label : "";
            out.scalars["shape" + tag] = f.shape;
            out.scalars["scale" + tag] = f.scale;
            out.scalars["se_shape" + tag] = f.shape * se_log_shape;
            out.scalars["se_scale" + tag] = f.scale * se_log_scale;
            out.scalars["mttf" + tag] = mttf;
            out.scalars["n_events" + tag] = static_cast<double>(f.n_events);
            out.scalars["n_censored" + tag] = static_cast<double>(f.n - f.n_events);
            out.scalars["log_likelihood" + tag] = f.log_lik;
            if (set.estimate_threshold) out.scalars["threshold" + tag] = f.threshold;
            if (!grouped) {
                out.scalars["sd_life"] = sd_life;
                out.scalars["b10"] = f.quantile(0.10);
                out.scalars["b50"] = f.quantile(0.50);
                out.scalars["b90"] = f.quantile(0.90);
                out.scalars["aic"] = aic;
                out.scalars["bic"] = bic;
                if (set.rank_regression) out.scalars["r_squared"] = f.r_squared;
            }
            out.analysis_summary += (out.analysis_summary.empty() ? "" : "\n") + std::string("Weibull ") + method +
                (grouped ? " for " + g.label : std::string()) + " (events=" + std::to_string(f.n_events) +
                ", censored=" + std::to_string(f.n - f.n_events) + "): shape = " + fmt_num(f.shape) +
                ", scale = " + fmt_num(f.scale) + (f.threshold != 0.0 ? ", threshold = " + fmt_num(f.threshold) : std::string()) +
                ", MTTF = " + fmt_num(mttf) + ", B10 = " + fmt_num(f.quantile(0.10)) + ", B50 = " + fmt_num(f.quantile(0.50)) + ".";
        }
        if (sd.has_censoring) out.analysis_summary += " " + censor_coding_note(req);
        if (set.fixed_shape > 0.0) par.footnotes.push_back("The shape was given, not estimated.");
        if (set.rank_regression) par.footnotes.push_back("ln(time) regressed on median ranks; this method gives no standard errors.");
        if (!set.estimate_threshold && set.threshold != 0.0) {
            par.footnotes.push_back("Threshold = " + fmt_num(set.threshold) + "; the scale is measured from it.");
        }
        if (req.output_enabled("parameters")) out.tables.push_back(std::move(par));
        if (req.output_enabled("quantiles")) out.tables.push_back(std::move(quant));

        if (req.output_enabled("goodness_of_fit")) {
            TableOutput t;
            t.key = "goodness_of_fit";
            t.title = "Goodness-of-Fit Tests";
            t.headers = with_group({"Test", "Statistic", "Modified Form", "p-value"});
            int n_sim = 0;
            bool any_random = false;
            for (const auto& g : groups) {
                const WeibullFit& f = g.fit;
                if (f.lower_bound || f.n_events < 2) continue;
                const auto s = weibull_gof(g.time, g.event, f, censor_type);
                WeibullGofP p;
                if (!set.estimate_threshold) {
                    p = simulate_weibull_gof(g.time, g.event, f, s, set, censor_type, job);
                    n_sim = std::max(n_sim, p.n_sim);
                }
                const bool complete = f.n_events == f.n;
                any_random |= !complete && censor_type == CensorType::Random;
                const double m = std::sqrt(static_cast<double>(complete || censor_type == CensorType::Random ? f.n : f.n_events));
                add_row(t, g, {cell_str("Kolmogorov-Smirnov D+"), cell_num(s.d_plus)});
                add_row(t, g, {cell_str("Kolmogorov-Smirnov D-"), cell_num(s.d_minus)});
                add_row(t, g, {cell_str("Kolmogorov-Smirnov D"), cell_num(s.d), cell_num(s.d * (m + 0.12 + 0.11 / m)), cell_num(p.d)});
                add_row(t, g, {cell_str("Kuiper V"), cell_num(s.kuiper), std::monostate{}, cell_num(p.kuiper)});
                if (complete || censor_type != CensorType::Random) {
                    add_row(t, g, {cell_str("Cramer-von Mises W^2"), cell_num(s.w2), std::monostate{}, cell_num(p.w2)});
                    add_row(t, g, {cell_str("Anderson-Darling A^2"), cell_num(s.a2), std::monostate{}, cell_num(p.a2)});
                }
                const std::string tag = grouped ? "_" + g.label : "";
                out.scalars["ks_d" + tag] = s.d;
                out.scalars["ks_p" + tag] = p.d;
                out.scalars["ad_a2" + tag] = s.a2;
                out.scalars["ad_p" + tag] = p.a2;
            }
            if (!t.rows.empty()) {
                if (set.estimate_threshold) t.footnotes.push_back("p-values are not available when the threshold is estimated.");
                else t.footnotes.push_back("p-values come from " + std::to_string(n_sim) + " samples of the fitted distribution, censored alike "
                                           "and fitted again (fixed seed). A small p-value speaks against the Weibull distribution.");
                if (any_random) t.footnotes.push_back("With randomly censored data the distances are to the Kaplan-Meier estimate, and W^2 and A^2 are not defined.");
                out.tables.push_back(std::move(t));
            }
        }

        if (grouped && groups.size() >= 2 && !set.rank_regression && !set.estimate_threshold &&
            std::none_of(groups.begin(), groups.end(), [](const Group& g) { return g.fit.lower_bound; })) {
            // Likelihood ratio tests against the separate fits
            double ll_separate = 0.0, ll_shape = 0.0;
            std::vector<std::vector<double>> u;
            std::vector<std::vector<int>> ev;
            std::vector<double> log_max(groups.size());
            std::vector<double> all_t;
            std::vector<int> all_e;
            for (size_t g = 0; g < groups.size(); ++g) {
                ll_separate += groups[g].fit.log_lik;
                u.push_back(log_scaled(groups[g].time, set.threshold, log_max[g]));
                ev.push_back(groups[g].event);
                all_t.insert(all_t.end(), groups[g].time.begin(), groups[g].time.end());
                all_e.insert(all_e.end(), groups[g].event.begin(), groups[g].event.end());
            }
            const double shape = set.fixed_shape > 0.0 ? set.fixed_shape : solve_weibull_shape(u, ev);
            for (size_t g = 0; g < groups.size(); ++g) {
                ll_shape += weibull_log_lik(u[g], log_max[g], ev[g], shape,
                                            weibull_log_scale(u[g], log_max[g], shape, static_cast<double>(groups[g].fit.n_events)));
            }
            const auto pooled = fit_weibull(all_t, all_e, set);
            const double df = static_cast<double>(groups.size()) - 1.0;
            TableOutput t;
            t.key = "group_comparison";
            t.title = "Comparison of Groups (likelihood ratio tests)";
            t.headers = {"Hypothesis", "Chi-Square", "DF", "p-value"};
            const auto add_test = [&](const std::string& name, const std::string& key, double chi2, double dof) {
                chi2 = std::max(0.0, chi2);
                const double p = st::math::chi2_sf(chi2, dof);
                t.rows.push_back({cell_str(name), cell_num(chi2), cell_int(static_cast<int64_t>(dof)), cell_num(p)});
                out.scalars[key + "_chi2"] = chi2;
                out.scalars[key + "_p"] = p;
            };
            const bool fixed = set.fixed_shape > 0.0;
            if (!fixed) {
                add_test("Same shape in all groups", "equal_shape", 2.0 * (ll_separate - ll_shape), df);
                out.scalars["common_shape"] = shape;
                t.footnotes.push_back("Common shape = " + fmt_num(shape, 6) + ".");
            }
            if (pooled) add_test("Same scale, given the same shape", "equal_scale", 2.0 * (ll_shape - pooled->log_lik), df);
            if (pooled && !fixed) add_test("Same distribution in all groups", "equal_distribution", 2.0 * (ll_separate - pooled->log_lik), 2.0 * df);
            if (req.output_enabled("group_comparison")) out.tables.push_back(std::move(t));
        }

        // ---- Plots: one series per group on a common time axis ----
        static const std::vector<std::string> kColors = {"#2563EB", "#DC2626", "#16A34A", "#F59E0B", "#7C3AED", "#0891B2", "#DB2777", "#64748B"};
        const auto color = [&](size_t g) { return kColors[g % kColors.size()]; };
        double x_end = 0.0, x_start = std::numeric_limits<double>::infinity();
        for (const auto& g : groups) {
            const double t_max = *std::max_element(g.time.begin(), g.time.end());
            x_start = std::min(x_start, g.fit.threshold);
            x_end = std::max({x_end, g.fit.threshold + (t_max - g.fit.threshold) * 1.1, g.fit.quantile(0.98)});
        }
        const auto curve_plot = [&](const char* key, const char* title, const char* y_label, const char* name, size_t first_color, auto&& fn) {
            PlotSpec p;
            p.key = key;
            p.title = title;
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = y_label;
            for (size_t g = 0; g < groups.size(); ++g) {
                PlotSeries s;
                s.name = grouped ? groups[g].label : name;
                s.kind = PlotKind::Line;
                for (int i = 1; i <= 100; ++i) {
                    const double tv = x_start + (x_end - x_start) * i / 100.0;
                    if (tv <= groups[g].fit.threshold) continue;
                    s.x.push_back(tv);
                    s.y.push_back(fn(groups[g].fit, (tv - groups[g].fit.threshold) / groups[g].fit.scale));
                }
                s.show_line = true; s.show_markers = false; s.color = color(first_color + g);
                p.series.push_back(std::move(s));
            }
            return p;
        };
        if (req.output_enabled("reliability_plot")) {
            auto p = curve_plot("reliability_plot", "Weibull Reliability Function R(t)", "Reliability R(t)", "R(t)", 0,
                                [](const WeibullFit& f, double x) { return std::exp(-std::pow(x, f.shape)); });
            p.has_y_bounds = true; p.y_min = 0.0; p.y_max = 1.0;
            out.plots.push_back(std::move(p));
        }
        if (req.output_enabled("hazard_plot")) {
            out.plots.push_back(curve_plot("hazard_plot", "Weibull Hazard Function h(t)", "Hazard Rate h(t)", "h(t)", grouped ? 0 : 1,
                                           [](const WeibullFit& f, double x) { return f.shape / f.scale * std::pow(x, f.shape - 1.0); }));
        }
        if (req.output_enabled("prob_plot")) {
            PlotSpec p;
            p.key = "prob_plot";
            p.title = "Weibull Probability Plot (median ranks)";
            p.kind = PlotKind::ProbabilityPlot;
            p.x_label = x_start != 0.0 || groups.front().fit.threshold != 0.0 ? "ln(Time - Threshold)" : "ln(Time)";
            p.y_label = "ln(-ln(1 - F(t)))";
            for (size_t g = 0; g < groups.size(); ++g) {
                const WeibullFit& f = groups[g].fit;
                PlotSeries pts, line;
                pts.name = grouped ? groups[g].label : "Failures";
                pts.kind = PlotKind::Scatter;
                median_rank_points(groups[g].time, groups[g].event, f.threshold, pts.x, pts.y);
                pts.show_markers = true; pts.show_line = false; pts.color = color(g);
                line.name = grouped ? groups[g].label + " fit" : "Weibull Fit";
                line.kind = PlotKind::Line;
                line.show_line = true; line.show_markers = false; line.color = grouped ? color(g) : color(1);
                const double x_lo = pts.x.empty() ? std::log(0.01 * f.scale) : pts.x.front();
                const double x_hi = pts.x.empty() ? std::log(f.scale) : pts.x.back();
                line.x = {x_lo, x_hi};
                line.y = {f.shape * (x_lo - std::log(f.scale)), f.shape * (x_hi - std::log(f.scale))};
                if (!pts.x.empty()) p.series.push_back(std::move(pts));
                p.series.push_back(std::move(line));
            }
            out.plots.push_back(std::move(p));
        }
        return out;
    }
};

// Censored location-scale regression y = X beta + sigma e, with e standard normal or smallest
// extreme value. In (delta, tau) = (beta / sigma, 1 / sigma) the log-likelihood is concave, so
// damped Newton steps reach the maximum whenever it exists.
struct AftFit {
    Eigen::VectorXd beta;
    double sigma{kNaN};
    double log_lik{kNaN};
    Eigen::MatrixXd cov;  // of (beta, sigma)
    bool converged{false};
};

AftFit fit_aft(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const std::vector<int>& event, bool gauss,
               const st::core::JobContext* job) {
    const Eigen::Index n = X.rows(), k = X.cols();
    Eigen::MatrixXd W(n, k + 1);  // residual r = W * (delta, tau)
    W.leftCols(k) = -X;
    W.col(k) = y;
    const double r_events = static_cast<double>(std::count(event.begin(), event.end(), 1));
    const double half_log_2pi = 0.5 * std::log(2.0 * std::numbers::pi);

    const auto eval = [&](const Eigen::VectorXd& th, Eigen::VectorXd* grad, Eigen::MatrixXd* info) {
        if (!(th(k) > 0.0)) return -std::numeric_limits<double>::infinity();
        const Eigen::VectorXd r = W * th;
        Eigen::VectorXd d1(n), d2(n);
        double ll = r_events * std::log(th(k));
        for (Eigen::Index i = 0; i < n; ++i) {
            const bool ev = event[static_cast<size_t>(i)] != 0;
            const double z = r(i);
            if (gauss) {
                if (ev) {
                    ll += -0.5 * z * z - half_log_2pi;
                    d1(i) = -z;
                    d2(i) = -1.0;
                } else {
                    const double sf = st::math::normal_sf(z);
                    // Asymptotic tail beyond the range of the double format
                    const double haz = sf > 0.0 ? st::math::normal_pdf(z) / sf : z + 1.0 / z;
                    ll += sf > 0.0 ? std::log(sf) : -0.5 * z * z - half_log_2pi - std::log(z);
                    d1(i) = -haz;
                    d2(i) = -haz * std::max(0.0, haz - z);
                }
            } else {
                const double ez = std::exp(z);
                ll += (ev ? z : 0.0) - ez;
                d1(i) = (ev ? 1.0 : 0.0) - ez;
                d2(i) = -ez;
            }
        }
        if (grad) {
            *grad = W.transpose() * d1;
            (*grad)(k) += r_events / th(k);
        }
        if (info) {
            *info = -(W.transpose() * d2.asDiagonal() * W);
            (*info)(k, k) += r_events / (th(k) * th(k));
        }
        return std::isfinite(ll) ? ll : -std::numeric_limits<double>::infinity();
    };

    Eigen::VectorXd th = Eigen::VectorXd::Zero(k + 1);
    th(k) = 1.0;
    Eigen::VectorXd grad(k + 1);
    Eigen::MatrixXd info(k + 1, k + 1);
    AftFit out;
    double ll = eval(th, &grad, &info);
    for (int iter = 0; iter < 200 && !out.converged; ++iter) {
        if (job) job->throw_if_cancelled();
        const Eigen::LDLT<Eigen::MatrixXd> ldlt(info);
        const Eigen::VectorXd step = ldlt.solve(grad);
        if (ldlt.info() != Eigen::Success || !step.allFinite()) return out;
        double a = 1.0;
        double cand = eval(th + step, nullptr, nullptr);
        while (cand < ll && a > 1e-10) {
            a *= 0.5;
            cand = eval(th + a * step, nullptr, nullptr);
        }
        out.converged = grad.dot(step) < 1e-16 * (1.0 + std::abs(ll)) || a <= 1e-10;
        if (cand >= ll) th += a * step;
        ll = eval(th, &grad, &info);
        if (th.cwiseAbs().maxCoeff() > 1e7) return AftFit{};
    }
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(info);
    if (!out.converged || !ldlt.isPositive() || ldlt.vectorD().minCoeff() <= 1e-12 * ldlt.vectorD().maxCoeff()) {
        out.converged = false;
        return out;
    }
    out.sigma = 1.0 / th(k);
    out.beta = th.head(k) * out.sigma;
    out.log_lik = ll;
    // d(beta, sigma) / d(delta, tau)
    Eigen::MatrixXd J = Eigen::MatrixXd::Zero(k + 1, k + 1);
    J.topLeftCorner(k, k).diagonal().setConstant(out.sigma);
    J.col(k).head(k) = -out.beta * out.sigma;
    J(k, k) = -out.sigma * out.sigma;
    out.cov = J * ldlt.solve(Eigen::MatrixXd::Identity(k + 1, k + 1)) * J.transpose();
    return out;
}

// -----------------------------------------------------------------------------
// 7. LIFEREG — Accelerated Failure Time (AFT) Life Data Regression
// -----------------------------------------------------------------------------
class LifeRegProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "LIFEREG",
            "Life Data Regression",
            "Describe/Reliability/Life Data Regression",
            "Describe",
            "Fits parametric Accelerated Failure Time (Weibull, Lognormal, Normal) "
            "regression models with right-censoring via maximum likelihood.",
            "Life Data Regression.md",
            {"aft", "lifereg", "survival-regression", "weibull", "lognormal", "censored"},
            {"AFT"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Time", "Failure / Censoring Time", InputKind::NumericColumn, true, "Response time column"},
            {"Censoring", "Censored", InputKind::AnyColumn, false, "0 = failure, 1 = censored (see the Censoring codes option)"},
            {"Predictors", "Covariates (X)", InputKind::AnyColumnList, true, "Predictor columns; text columns enter as indicators of their levels"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            {"Distribution", "Error Distribution", OptionKind::Enum, "Weibull", 0.0, 0.0, false,
             {"Weibull", "Lognormal", "Normal"}, "AFT parametric family"},
            censor_coding_option(),
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for coefficient intervals"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "AFT Parameter Estimates", OutputKind::Table, true, {}},
            {"fit_summary", "Model Fit Statistics", OutputKind::Table, true, {}},
            {"fitted_plot", "Observed vs. Predicted Median Time", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        auto sd_res = extract_survival_data(databook, req, TimeRule::Any);
        if (!sd_res) return sd_res.error();
        SurvivalData sd = std::move(*sd_res);

        const std::string dist_str = to_lower_copy(req.option_str("Distribution", "Weibull"));
        const bool is_normal = (dist_str == "normal");
        const bool is_lognormal = (dist_str == "lognormal");
        const bool is_gauss = is_normal || is_lognormal;
        const bool log_y = !is_normal;
        if (log_y) {
            size_t kept = 0;
            for (size_t i = 0; i < sd.time.size(); ++i) {
                if (sd.time[i] <= 0.0) continue;
                sd.time[kept] = sd.time[i];
                sd.event[kept] = sd.event[i];
                sd.rows[kept++] = sd.rows[i];
            }
            if (kept < sd.time.size()) {
                sd.warnings.push_back(std::to_string(sd.time.size() - kept) +
                                      " row(s) with a zero or negative time were left out.");
            }
            sd.time.resize(kept);
            sd.event.resize(kept);
            sd.rows.resize(kept);
            sd.recount();
        }
        if (sd.n_events < 1) return no_failures_error(req);
        const auto pred_res = extract_predictors(databook, req, sd);
        if (!pred_res) return pred_res.error();
        const Predictors& pr = *pred_res;

        const size_t n = sd.time.size();
        const size_t n_events = sd.n_events;
        const size_t p_cov = pr.names.size();
        const size_t k_beta = p_cov + 1;
        if (n <= k_beta + 1 || n_events < 2) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "Insufficient observations/events for LIFEREG");
        }
        const std::vector<double>& t_vals = sd.time;
        const auto rows = static_cast<Eigen::Index>(n);
        Eigen::MatrixXd X(rows, static_cast<Eigen::Index>(k_beta));
        X.col(0).setOnes();
        X.rightCols(static_cast<Eigen::Index>(p_cov)) = pr.X;
        Eigen::VectorXd yv(rows);
        double log_jacobian = 0.0;  // sum of ln t over failures: density of t instead of ln t
        for (Eigen::Index i = 0; i < rows; ++i) {
            const double t = t_vals[static_cast<size_t>(i)];
            yv(i) = log_y ? std::log(t) : t;
            if (log_y && sd.event[static_cast<size_t>(i)]) log_jacobian += yv(i);
        }

        // Work with standardized response and predictors, then transform back.
        std::vector<double> x_mean(p_cov, 0.0), x_sd(p_cov, 1.0);
        Eigen::MatrixXd Xs = X;
        for (size_t j = 0; j < p_cov; ++j) {
            const auto col_idx = static_cast<Eigen::Index>(j + 1);
            x_mean[j] = X.col(col_idx).mean();
            x_sd[j] = std::sqrt((X.col(col_idx).array() - x_mean[j]).square().sum() / static_cast<double>(n - 1));
            Xs.col(col_idx) = (X.col(col_idx).array() - x_mean[j]) / x_sd[j];
        }
        const double y_mean = yv.mean();
        const double y_sd = std::sqrt((yv.array() - y_mean).square().sum() / static_cast<double>(n - 1));
        if (!(y_sd > 1e-12 * std::abs(y_mean))) return invalid_arg("All times are equal, so no regression can be fitted");
        const Eigen::VectorXd ys = (yv.array() - y_mean) / y_sd;

        const AftFit fit = fit_aft(Xs, ys, sd.event, is_gauss, &job);
        const AftFit fit0 = fit_aft(Xs.leftCols(1), ys, sd.event, is_gauss, &job);
        if (!fit.converged || !fit0.converged) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "The maximum likelihood estimates do not exist or are not finite: the predictors fit "
                                        "the failure times exactly or separate failures from censored times. Use fewer predictors.");
        }
        const double ll_shift = -static_cast<double>(n_events) * std::log(y_sd) - log_jacobian;
        const double max_ll = fit.log_lik + ll_shift;
        const double null_ll = fit0.log_lik + ll_shift;
        const double lr_chi2 = std::max(0.0, 2.0 * (max_ll - null_ll));
        const double lr_p = st::math::chi2_sf(lr_chi2, static_cast<double>(p_cov));

        const int kp = static_cast<int>(k_beta + 1);
        Eigen::VectorXd beta_orig = Eigen::VectorXd::Zero(kp);
        Eigen::MatrixXd J = Eigen::MatrixXd::Zero(kp, kp);
        beta_orig(0) = y_mean + y_sd * fit.beta(0);
        J(0, 0) = y_sd;
        for (size_t j = 0; j < p_cov; ++j) {
            const auto jj = static_cast<Eigen::Index>(j + 1);
            const double bj = y_sd * fit.beta(jj) / x_sd[j];
            beta_orig(jj) = bj;
            beta_orig(0) -= bj * x_mean[j];
            J(jj, jj) = y_sd / x_sd[j];
            J(0, jj) = -y_sd * x_mean[j] / x_sd[j];
        }
        const double scale_est = y_sd * fit.sigma;
        beta_orig(kp - 1) = scale_est;
        J(kp - 1, kp - 1) = y_sd;
        const Eigen::MatrixXd cov_orig = J * fit.cov * J.transpose();

        const double conf_pct = get_confidence_pct(req);
        const double z_crit = st::math::normal_quantile(0.5 + 0.5 * conf_pct / 100.0);
        const double aic = -2.0 * max_ll + 2.0 * static_cast<double>(kp);
        const double bic = -2.0 * max_ll + static_cast<double>(kp) * std::log(static_cast<double>(n));

        const std::string dist_label = is_normal ? "Normal" : (is_lognormal ? "Lognormal" : "Weibull");
        ProcedureOutput out;
        out.warnings = sd.warnings;
        out.procedure_id = "LIFEREG";
        out.title = "Life Data Regression (" + dist_label + " AFT)";
        out.scalars["log_likelihood"] = max_ll;
        out.scalars["lr_chi2"] = lr_chi2;
        out.scalars["lr_pvalue"] = lr_p;
        out.scalars["scale"] = scale_est;
        out.scalars["intercept"] = beta_orig(0);
        out.scalars["slope_1"] = beta_orig(1);
        out.scalars["aic"] = aic;
        out.scalars["bic"] = bic;
        out.analysis_summary = dist_label + " AFT regression (n=" + std::to_string(n) +
            ", events=" + std::to_string(n_events) + "): scale = " + fmt_num(scale_est) +
            ", LR chi2(" + std::to_string(p_cov) + ") = " + fmt_num(lr_chi2) +
            " (p = " + fmt_num(lr_p) + "), AIC = " + fmt_num(aic) + "." +
            (sd.has_censoring ? " " + censor_coding_note(req) : "");

        if (req.output_enabled("coefficients")) {
            TableOutput t;
            t.key = "coefficients";
            t.title = "AFT Maximum Likelihood Estimates";
            t.headers = {"Parameter", "Estimate", "Std. Error", "z-Statistic", "p-value", "Lower CI", "Upper CI"};
            for (int j = 0; j < kp; ++j) {
                std::string pname = (j == 0) ? "Intercept"
                    : (j == kp - 1) ? "Scale (sigma)"
                    : pr.names[static_cast<size_t>(j - 1)];
                const double est = beta_orig(j);
                const double se = std::sqrt(std::max(0.0, cov_orig(j, j)));
                const double zval = (se > 0.0 && j < kp - 1) ? (est / se) : kNaN;  // sigma = 0 is not a hypothesis
                const double pval = normal_two_sided(zval);
                t.rows.push_back({
                    cell_str(std::move(pname)),
                    cell_num(est),
                    cell_num(se),
                    cell_num(zval),
                    cell_num(pval),
                    cell_num(est - z_crit * se),
                    cell_num(est + z_crit * se)
                });
            }
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("fit_summary")) {
            TableOutput t;
            t.key = "fit_summary";
            t.title = "Model Fit Summary";
            t.headers = {"Statistic", "Value"};
            t.rows = {
                {cell_str("Distribution"), cell_str(dist_label)},
                {cell_str("Observations"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Events"), cell_int(static_cast<int64_t>(n_events))},
                {cell_str("Right-Censored"), cell_int(static_cast<int64_t>(n - n_events))},
                {cell_str("Log-Likelihood"), cell_num(max_ll)},
                {cell_str("Null Log-Likelihood"), cell_num(null_ll)},
                {cell_str("LR Chi-Square"), cell_num(lr_chi2)},
                {cell_str("LR p-value"), cell_num(lr_p)},
                {cell_str("AIC"), cell_num(aic)},
                {cell_str("BIC"), cell_num(bic)}
            };
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("fitted_plot")) {
            std::vector<double> pred_med(n);
            const double med_shift = (is_normal || is_lognormal) ? 0.0 : std::log(std::log(2.0));
            for (size_t i = 0; i < n; ++i) {
                double eta = 0.0;
                for (size_t j = 0; j < k_beta; ++j) {
                    eta += X(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) * beta_orig(static_cast<Eigen::Index>(j));
                }
                const double med_y = eta + scale_est * med_shift;
                pred_med[i] = log_y ? std::exp(std::clamp(med_y, -30.0, 30.0)) : med_y;
            }
            PlotSpec p;
            p.key = "fitted_plot";
            p.title = "Observed Time vs. Predicted Median Time";
            p.kind = PlotKind::Scatter;
            p.x_label = "Predicted Median Time";
            p.y_label = "Observed Time";
            PlotSeries s{"Observations", PlotKind::Scatter, pred_med, t_vals};
            s.show_markers = true; s.show_line = false; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        return out;
    }
};

// -----------------------------------------------------------------------------
// 8. COXPH — Cox Proportional Hazards Regression (Newton-Raphson + Breslow)
// -----------------------------------------------------------------------------
class CoxPhProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "COXPH",
            "Cox Proportional Hazards",
            "Describe/Survival/Cox Proportional Hazards",
            "Describe",
            "Fits Cox proportional hazards semi-parametric survival regression via "
            "Newton-Raphson maximization of the partial likelihood (Breslow or Efron ties) with baseline survival curve.",
            "Cox Proportional Hazards.md",
            {"cox", "proportional-hazards", "survival", "hazard-ratio", "breslow"},
            {"COX"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Time", "Survival Time", InputKind::NumericColumn, true, "Time to event or censoring"},
            {"Censoring", "Censored", InputKind::AnyColumn, false, "0 = failure, 1 = censored (see the Censoring codes option)"},
            {"Predictors", "Covariates (X)", InputKind::AnyColumnList, true, "Predictor columns; text columns enter as indicators of their levels"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            censor_coding_option(),
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for hazard ratios"},
            {"Ties", "Tied Failure Times", OptionKind::Enum, "Breslow", 0.0, 0.0, false, {"Breslow", "Efron"},
             "Approximation of the partial likelihood when several failures share a time"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"coefficients", "Cox Regression Coefficients & Hazard Ratios", OutputKind::Table, true, {}},
            {"baseline", "Breslow Baseline Survival Curve", OutputKind::Table, true, {}},
            {"survival_plot", "Baseline Survival Function S0(t)", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        auto sd_res = extract_survival_data(databook, req, TimeRule::Any);
        if (!sd_res) return sd_res.error();
        SurvivalData sd = std::move(*sd_res);
        if (sd.n_events < 1) return no_failures_error(req);
        const auto pred_res = extract_predictors(databook, req, sd);
        if (!pred_res) return pred_res.error();
        const Predictors& pr = *pred_res;
        const size_t n = sd.time.size();
        const int p = static_cast<int>(pr.names.size());
        const size_t n_events = sd.n_events;
        if (n_events < 1) return no_failures_error(req);
        if (n < static_cast<size_t>(p + 2)) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Too few observations for COXPH");
        }
        const bool efron = to_lower_copy(req.option_str("Ties", "Breslow")) == "efron";

        // Sort observations ascending by time.
        std::vector<size_t> ord(n);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return sd.time[a] < sd.time[b]; });
        std::vector<double> t(n);
        std::vector<int> ev(n);
        Eigen::MatrixXd Xc(static_cast<Eigen::Index>(n), p);
        for (size_t i = 0; i < n; ++i) {
            t[i] = sd.time[ord[i]];
            ev[i] = sd.event[ord[i]];
            Xc.row(static_cast<Eigen::Index>(i)) = pr.X.row(static_cast<Eigen::Index>(ord[i]));
        }

        // Centre and scale covariates for stability (the centre cancels out of the partial likelihood)
        const Eigen::RowVectorXd x_mean = Xc.colwise().mean();
        Xc.rowwise() -= x_mean;
        const Eigen::RowVectorXd x_sd = (Xc.colwise().squaredNorm() / static_cast<double>(n - 1)).cwiseSqrt();
        Xc = Xc * x_sd.cwiseInverse().asDiagonal();

        // Partial log-likelihood, gradient, and negative Hessian (information matrix)
        auto eval_cox = [&](const Eigen::VectorXd& beta, Eigen::VectorXd* grad, Eigen::MatrixXd* info) -> double {
            const Eigen::VectorXd eta = Xc * beta;
            const double max_eta = eta.maxCoeff();
            const Eigen::VectorXd w = (eta.array() - max_eta).exp();

            double ll = 0.0;
            if (grad) grad->setZero(p);
            if (info) info->setZero(p, p);

            // Reverse cumulative sums for risk sets R(t_i) = {j: t_j >= t_i}
            double s0 = 0.0;
            Eigen::VectorXd s1 = Eigen::VectorXd::Zero(p);
            Eigen::MatrixXd s2 = Eigen::MatrixXd::Zero(p, p);

            // Process ties grouped by identical time descending.
            size_t i = n;
            while (i > 0) {
                const double t_cur = t[i - 1];
                size_t d_k = 0;
                Eigen::VectorXd x_sum = Eigen::VectorXd::Zero(p);
                double eta_sum = 0.0;
                double e0 = 0.0;  // the same sums over the failures at t_cur (Efron)
                Eigen::VectorXd e1 = Eigen::VectorXd::Zero(p);
                Eigen::MatrixXd e2 = Eigen::MatrixXd::Zero(p, p);
                for (; i > 0 && t[i - 1] == t_cur; --i) {
                    const auto r = static_cast<Eigen::Index>(i - 1);
                    const double wi = w(r);
                    const Eigen::VectorXd xi = Xc.row(r).transpose();
                    s0 += wi;
                    s1 += wi * xi;
                    if (info) s2 += wi * (xi * xi.transpose());
                    if (ev[i - 1]) {
                        ++d_k;
                        eta_sum += eta(r);
                        x_sum += xi;
                        e0 += wi;
                        e1 += wi * xi;
                        if (info) e2 += wi * (xi * xi.transpose());
                    }
                }
                if (d_k == 0) continue;
                ll += eta_sum;
                if (grad) *grad += x_sum;
                const double dd = static_cast<double>(d_k);
                const size_t terms = efron ? d_k : 1;
                const double mult = efron ? 1.0 : dd;
                for (size_t l = 0; l < terms; ++l) {
                    const double f = static_cast<double>(l) / dd;
                    const double a0 = s0 - f * e0;
                    const Eigen::VectorXd xbar = (s1 - f * e1) / a0;
                    ll -= mult * (std::log(a0) + max_eta);
                    if (grad) *grad -= mult * xbar;
                    if (info) *info += mult * ((s2 - f * e2) / a0 - xbar * xbar.transpose());
                }
            }
            return ll;
        };

        Eigen::VectorXd beta = Eigen::VectorXd::Zero(p);  // for the standardized covariates
        Eigen::VectorXd grad(p);
        Eigen::MatrixXd info(p, p);
        const double null_ll = eval_cox(beta, nullptr, nullptr);
        double cur_ll = null_ll;
        // A covariate that orders the failures perfectly has no finite estimate: its coefficient keeps
        // growing while the likelihood levels off. |beta| * SD above 15 is a hazard ratio beyond 3e6.
        constexpr double kInfinite = 15.0;
        bool converged = false;
        for (int iter = 0; iter < 100 && !converged; ++iter) {
            job.throw_if_cancelled();
            cur_ll = eval_cox(beta, &grad, &info);
            const Eigen::VectorXd step = info.ldlt().solve(grad);
            if (!step.allFinite() || beta.cwiseAbs().maxCoeff() > kInfinite) break;
            double a = 1.0;
            double cand = eval_cox(beta + step, nullptr, nullptr);
            while (!(cand >= cur_ll - 1e-12 * std::abs(cur_ll)) && a > 1e-8) {
                a *= 0.5;
                cand = eval_cox(beta + a * step, nullptr, nullptr);
            }
            beta += a * step;
            converged = (a * step).cwiseAbs().maxCoeff() < 1e-10;
        }
        cur_ll = eval_cox(beta, &grad, &info);
        const bool separated = !converged;
        std::vector<bool> infinite(static_cast<size_t>(p), false);
        if (separated) {
            std::string which;
            for (int j = 0; j < p; ++j) {
                infinite[static_cast<size_t>(j)] = std::abs(beta(j)) > 5.0;
                if (infinite[static_cast<size_t>(j)]) which += (which.empty() ? "" : ", ") + pr.names[static_cast<size_t>(j)];
            }
            if (which.empty()) {
                infinite.assign(static_cast<size_t>(p), true);
                which = "the covariates";
            }
            sd.warnings.push_back("The likelihood has no finite maximum: " + which +
                                  " separate(s) the failures perfectly, so the hazard ratio is infinite or zero. "
                                  "Its estimate, tests and limits are not available; use the likelihood ratio test.");
        }
        Eigen::MatrixXd cov = Eigen::MatrixXd::Constant(p, p, kNaN);
        if (!separated) cov = info.ldlt().solve(Eigen::MatrixXd::Identity(p, p));

        const double lr_chi2 = std::max(0.0, 2.0 * (cur_ll - null_ll));
        const double lr_p = st::math::chi2_sf(lr_chi2, static_cast<double>(p));
        const double conf_pct = get_confidence_pct(req);
        const double z_crit = st::math::normal_quantile(0.5 + 0.5 * conf_pct / 100.0);

        // Breslow baseline cumulative hazard H0(t) & baseline survival S0(t) at centered covariates
        std::vector<double> base_t, base_h0, base_s0;
        if (!separated) {
            const Eigen::VectorXd exp_eta = (Xc * beta).array().exp();
            double risk_sum = 0.0;
            std::vector<std::pair<double, double>> steps;  // time, hazard increment; latest first
            for (size_t i = n; i > 0;) {
                const double t_cur = t[i - 1];
                double d_k = 0.0;
                for (; i > 0 && t[i - 1] == t_cur; --i) {
                    risk_sum += exp_eta(static_cast<Eigen::Index>(i - 1));
                    d_k += ev[i - 1];
                }
                if (d_k > 0.0) steps.emplace_back(t_cur, d_k / risk_sum);
            }
            double cum_h0 = 0.0;
            for (auto it = steps.rbegin(); it != steps.rend(); ++it) {
                cum_h0 += it->second;
                base_t.push_back(it->first);
                base_h0.push_back(cum_h0);
                base_s0.push_back(std::exp(-cum_h0));
            }
        }
        // Back to the units of the data
        for (int j = 0; j < p; ++j) {
            beta(j) = infinite[static_cast<size_t>(j)] ? kNaN : beta(j) / x_sd(j);
            for (int k = 0; k < p; ++k) cov(j, k) /= x_sd(j) * x_sd(k);
        }

        ProcedureOutput out;
        out.warnings = sd.warnings;
        const std::string ties_note = std::string(" (") + (efron ? "Efron" : "Breslow") + " ties).";
        out.procedure_id = "COXPH";
        out.title = "Cox Proportional Hazards Regression";
        out.scalars["log_likelihood"] = cur_ll;
        out.scalars["null_log_likelihood"] = null_ll;
        out.scalars["lr_chi2"] = lr_chi2;
        out.scalars["lr_pvalue"] = lr_p;
        out.scalars["beta_1"] = beta(0);
        out.scalars["hr_1"] = std::exp(beta(0));
        out.scalars["n_events"] = static_cast<double>(n_events);
        out.analysis_summary = "Cox PH regression (n=" + std::to_string(n) +
            ", events=" + std::to_string(n_events) + "): partial logL = " + fmt_num(cur_ll) +
            ", LR chi2(" + std::to_string(p) + ") = " + fmt_num(lr_chi2) +
            " (p = " + fmt_num(lr_p) + "), HR(" + pr.names[0] + ") = " + fmt_num(std::exp(beta(0))) + "." +
            (sd.has_censoring ? " " + censor_coding_note(req) : "");

        if (req.output_enabled("coefficients")) {
            TableOutput t_tbl;
            t_tbl.key = "coefficients";
            t_tbl.title = "Coefficients & Hazard Ratios (" + fmt_num(conf_pct, 4) + "% CI)";
            t_tbl.headers = {"Covariate", "Beta", "Std. Error", "Wald z", "p-value", "Hazard Ratio", "HR Lower", "HR Upper"};
            for (int j = 0; j < p; ++j) {
                const double b = beta(j);
                const double se = std::sqrt(cov(j, j));
                const double wz = b / se;
                const double pval = normal_two_sided(wz);
                t_tbl.rows.push_back({
                    cell_str(pr.names[static_cast<size_t>(j)]),
                    cell_num(b),
                    cell_num(se),
                    cell_num(wz),
                    cell_num(pval),
                    cell_num(std::exp(b)),
                    cell_num(std::exp(b - z_crit * se)),
                    cell_num(std::exp(b + z_crit * se))
                });
            }
            t_tbl.footnotes.push_back("Likelihood Ratio Test: chi2(" + std::to_string(p) + ") = " +
                fmt_num(lr_chi2) + ", p = " + fmt_num(lr_p) + ties_note);
            out.tables.push_back(std::move(t_tbl));
        }

        if (req.output_enabled("baseline")) {
            TableOutput bt;
            bt.key = "baseline";
            bt.title = "Breslow Baseline Cumulative Hazard & Survival (at Mean Covariates)";
            bt.headers = {"Time", "H0(t)", "S0(t)"};
            for (size_t k = 0; k < base_t.size(); ++k) {
                bt.rows.push_back({cell_num(base_t[k]), cell_num(base_h0[k]), cell_num(base_s0[k])});
            }
            out.tables.push_back(std::move(bt));
        }

        if (req.output_enabled("survival_plot") && !base_t.empty()) {
            PlotSpec p_spec;
            p_spec.key = "survival_plot";
            p_spec.title = "Baseline Survival Function S0(t)";
            p_spec.kind = PlotKind::Line;
            p_spec.x_label = "Time";
            p_spec.y_label = "Baseline Survival S0(t)";
            p_spec.has_y_bounds = true; p_spec.y_min = 0.0; p_spec.y_max = 1.0;
            std::vector<double> sx = {0.0};
            std::vector<double> sy = {1.0};
            for (size_t k = 0; k < base_t.size(); ++k) {
                sx.push_back(base_t[k]);
                sy.push_back(base_s0[k]);
            }
            PlotSeries s{"S0(t)", PlotKind::Line, sx, sy};
            s.show_line = true; s.show_markers = true; s.color = "#2563EB";
            p_spec.series.push_back(std::move(s));
            out.plots.push_back(std::move(p_spec));
        }

        return out;
    }
};

// -----------------------------------------------------------------------------
// 9. LIFETABLE_INT — Actuarial Interval Life Table
// -----------------------------------------------------------------------------
class LifeTableIntProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "LIFETABLE_INT",
            "Life Tables (Intervals)",
            "Describe/Survival/Life Tables (Intervals)",
            "Describe",
            "Computes an actuarial life table from grouped interval counts (failures and withdrawals) "
            "with survival S(t), Greenwood SE, and midpoint hazard rate.",
            "Life Tables (Intervals).md",
            {"life-table", "actuarial", "survival", "hazard", "greenwood"},
            {"ACTUARIAL_LIFETABLE"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Upper", "Interval Upper Limit", InputKind::NumericColumn, true, "Upper endpoint of each interval"},
            {"Failures", "Failures (d_i)", InputKind::NumericColumn, true, "Number of events in each interval; the last interval may have no upper limit"},
            {"Censored", "Withdrawals / Censored (w_i)", InputKind::NumericColumn, false, "Optional censored counts"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"life_table", "Actuarial Life Table", OutputKind::Table, true, {}},
            {"survival_plot", "Survival Function S(t)", OutputKind::Plot, true, {}},
            {"hazard_plot", "Interval Hazard Rate h(t)", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto u_res = required_column(databook, req, "Upper");
        if (!u_res) return u_res.error();
        const auto d_res = required_column(databook, req, "Failures");
        if (!d_res) return d_res.error();
        const auto w_res = optional_column(databook, req, "Censored");
        if (!w_res) return w_res.error();
        const auto *u_col = *u_res, *d_col = *d_res, *w_col = *w_res;

        struct Interval { double upper; double failed; double withdrawn; };
        std::vector<Interval> iv;
        for (size_t r = 0; r < std::max(u_col->size(), d_col->size()); ++r) {
            if (req.is_row_excluded(r)) continue;
            const auto cell = [r](const st::model::Column* c) {
                const double v = (c && r < c->size()) ? c->as_double(r) : kNaN;
                return st::core::is_finite_data(v) ? v : kNaN;
            };
            const double u = cell(u_col), d = cell(d_col), w = w_col ? cell(w_col) : 0.0;
            if (std::isnan(u) && std::isnan(d) && (!w_col || std::isnan(w))) continue;
            const std::string where = " in row " + std::to_string(r + 1);
            if (std::isnan(d) || std::isnan(w)) return invalid_arg("Missing count" + where + "; enter 0 if there were none");
            if (d < 0.0 || w < 0.0) return invalid_arg("Negative count" + where);
            if (u <= 0.0) return invalid_arg("The upper limit" + where + " must be positive");
            iv.push_back({std::isnan(u) ? std::numeric_limits<double>::infinity() : u, d, w});
        }
        const size_t k = iv.size();
        if (k < 1) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "No valid intervals");
        }
        std::stable_sort(iv.begin(), iv.end(), [](const Interval& a, const Interval& b) { return a.upper < b.upper; });
        for (size_t i = 1; i < k; ++i) {
            if (iv[i].upper == iv[i - 1].upper) {
                return invalid_arg(std::isinf(iv[i].upper) ? "More than one interval has no upper limit"
                                                           : "Upper limit " + fmt_num(iv[i].upper, 6) + " appears twice");
            }
        }

        double n_at_risk = 0.0;
        for (const auto& v : iv) n_at_risk += v.failed + v.withdrawn;
        if (n_at_risk <= 0.0) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData, "Total count must be positive");
        }

        TableOutput tbl;
        tbl.key = "life_table";
        tbl.title = "Actuarial Life Table";
        tbl.headers = {"Lower", "Upper", "At Risk", "Censored", "Eff. Size", "Failed", "q_i", "p_i",
                       "S(end)", "SE(S end)", "Hazard", "SE(Hazard)", "Density", "SE(Density)", "S(start)", "SE(S start)"};

        std::vector<double> sx = {0.0}, sy = {1.0}, hx, hy;
        double lower = 0.0;
        double s_cur = 1.0;
        double se_cur = 0.0;
        double gw_sum = 0.0;
        double median_life = kNaN;

        for (const auto& [upper, failed, withdrawn] : iv) {
            const double width = upper - lower;  // infinite for an open last interval
            const bool open = std::isinf(width);
            const double n_eff = n_at_risk - 0.5 * withdrawn;
            const double q = (n_eff > 0.0) ? std::min(1.0, failed / n_eff) : kNaN;
            const double p = 1.0 - q;
            const double s_next = s_cur * p;
            const double hazard = open ? kNaN : 2.0 * q / (width * (1.0 + p));
            const double se_haz = (q > 0.0)
                ? hazard * std::sqrt(std::max(0.0, 1.0 - std::pow(0.5 * hazard * width, 2)) / (n_eff * q)) : kNaN;
            const double dens = open ? kNaN : s_cur * q / width;
            const double se_dens = (q > 0.0) ? dens * std::sqrt(gw_sum + p / (n_eff * q)) : kNaN;
            const double s_start = s_cur, se_start = se_cur;
            if (n_eff > failed) gw_sum += failed / (n_eff * (n_eff - failed));
            const double se_s = s_next * std::sqrt(gw_sum);

            if (!open && std::isnan(median_life) && s_next <= 0.5 && s_cur > 0.5) {
                median_life = lower + width * (s_cur - 0.5) / (s_cur - s_next);
            }

            tbl.rows.push_back({
                cell_num(lower), cell_num(upper), cell_num(n_at_risk), cell_num(withdrawn),
                cell_num(n_eff), cell_num(failed), cell_num(q), cell_num(p),
                cell_num(s_next), cell_num(se_s), cell_num(hazard), cell_num(se_haz),
                cell_num(dens), cell_num(se_dens), cell_num(s_start), cell_num(se_start)
            });
            n_at_risk -= failed + withdrawn;
            if (std::isnan(q)) break;  // nobody left at risk

            if (!open) {
                sx.push_back(upper);
                sy.push_back(s_next);
                hx.push_back(lower + 0.5 * width);
                hy.push_back(hazard);
            }
            s_cur = s_next;
            se_cur = se_s;
            lower = upper;
        }

        ProcedureOutput out;
        out.procedure_id = "LIFETABLE_INT";
        out.title = "Actuarial Life Table (Intervals)";
        out.scalars["final_survival"] = s_cur;
        out.scalars["median_life"] = median_life;
        out.analysis_summary = "Actuarial life table across " + std::to_string(k) +
            " intervals: final survival = " + fmt_num(s_cur) +
            (std::isfinite(median_life) ? (", median life = " + fmt_num(median_life)) : "") + ".";

        if (req.output_enabled("life_table")) out.tables.push_back(std::move(tbl));
        if (req.output_enabled("survival_plot")) {
            PlotSpec p;
            p.key = "survival_plot";
            p.title = "Actuarial Survival Curve S(t)";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = "Survival Probability S(t)";
            p.has_y_bounds = true; p.y_min = 0.0; p.y_max = 1.0;
            PlotSeries s{"S(t)", PlotKind::Line, sx, sy};
            s.show_line = true; s.show_markers = true; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }
        if (req.output_enabled("hazard_plot")) {
            PlotSpec p;
            p.key = "hazard_plot";
            p.title = "Interval Hazard Rate h(t)";
            p.kind = PlotKind::Bar;
            p.x_label = "Interval Midpoint";
            p.y_label = "Hazard Rate";
            PlotSeries s{"Hazard", PlotKind::Bar, hx, hy};
            s.color = "#DC2626";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }
        return out;
    }
};

// -----------------------------------------------------------------------------
// 10. LIFETABLE_TIME — Exact-Time Kaplan-Meier Product-Limit Life Table
// -----------------------------------------------------------------------------
class LifeTableTimeProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "LIFETABLE_TIME",
            "Life Tables (Times)",
            "Describe/Survival/Life Tables (Times)",
            "Describe",
            "Computes the exact-time Kaplan-Meier product-limit survival curve, Greenwood SE, "
            "confidence intervals, Nelson-Aalen cumulative hazard, mean and median survival time.",
            "Life Tables (Times).md",
            {"kaplan-meier", "life-table", "survival", "greenwood", "nelson-aalen"},
            {"KM", "KAPLAN_MEIER"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"Time", "Event / Censoring Time", InputKind::NumericColumn, true, "Observed survival/censoring times"},
            {"Censoring", "Censored", InputKind::AnyColumn, false, "0 = failure, 1 = censored (see the Censoring codes option)"}
        };
    }

    std::vector<OptionSpec> options() const override {
        return {
            censor_coding_option(),
            {"Confidence", "Confidence Level (%)", OptionKind::Double, 95.0, 50.0, 99.9, true, {},
             "Confidence level for Greenwood survival intervals"}
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Survival Summary", OutputKind::Table, true, {}},
            {"km_table", "Kaplan-Meier Life Table", OutputKind::Table, true, {}},
            {"survival_plot", "Kaplan-Meier Survival Curve", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        auto sd_res = extract_survival_data(databook, req, TimeRule::NonNegative);
        if (!sd_res) return sd_res.error();
        SurvivalData sd = std::move(*sd_res);
        const size_t n = sd.time.size();
        const double conf_pct = get_confidence_pct(req);
        const double z_crit = st::math::normal_quantile(0.5 + 0.5 * conf_pct / 100.0);

        std::vector<size_t> ord(n);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return sd.time[a] < sd.time[b]; });

        TableOutput km_tbl;
        km_tbl.key = "km_table";
        km_tbl.title = "Kaplan-Meier Product-Limit Table (" + fmt_num(conf_pct, 4) + "% CI)";
        km_tbl.headers = {"Time", "At Risk", "Events", "Censored", "S(t)", "Greenwood SE", "Lower CI", "Upper CI", "Cum. Hazard H(t)"};

        std::vector<double> sx = {0.0}, sy = {1.0}, s_lo = {1.0}, s_hi = {1.0};
        double s_cur = 1.0;
        double gw_sum = 0.0;
        double cum_h = 0.0;
        double median_surv = kNaN;
        double restricted_mean = 0.0;
        double prev_t = 0.0;

        size_t i = 0;
        std::vector<double> area;                            // area under S(t) between distinct times
        std::vector<std::pair<size_t, double>> var_terms;    // area index, d / (r (r - d))
        while (i < n) {
            const double t_cur = sd.time[ord[i]];
            const size_t n_risk = n - i;
            size_t d_i = 0;
            size_t c_i = 0;
            while (i < n && sd.time[ord[i]] == t_cur) {
                if (sd.event[ord[i]]) ++d_i; else ++c_i;
                ++i;
            }
            area.push_back(s_cur * (t_cur - prev_t));
            restricted_mean += area.back();
            prev_t = t_cur;
            const auto push_step = [&](double s_val, double lo, double hi) {
                sx.push_back(t_cur);
                sy.push_back(s_val);
                s_lo.push_back(lo);
                s_hi.push_back(hi);
            };
            if (d_i > 0) {
                push_step(s_cur, s_lo.back(), s_hi.back());  // step edge before drop
                const double rd = static_cast<double>(n_risk), dd = static_cast<double>(d_i);
                s_cur *= (1.0 - dd / rd);
                cum_h += dd / rd;
                if (n_risk > d_i) {
                    gw_sum += dd / (rd * (rd - dd));
                    var_terms.emplace_back(area.size(), dd / (rd * (rd - dd)));
                }
                if (!std::isfinite(median_surv) && s_cur <= 0.5 + 1e-12) median_surv = t_cur;
            }
            const double se = s_cur * std::sqrt(gw_sum);
            const double lo = std::clamp(s_cur - z_crit * se, 0.0, 1.0);
            const double hi = std::clamp(s_cur + z_crit * se, 0.0, 1.0);
            km_tbl.rows.push_back({
                cell_num(t_cur), cell_int(static_cast<int64_t>(n_risk)),
                cell_int(static_cast<int64_t>(d_i)), cell_int(static_cast<int64_t>(c_i)),
                cell_num(s_cur), cell_num(se), cell_num(lo), cell_num(hi), cell_num(cum_h)
            });
            push_step(s_cur, lo, hi);
        }
        // Var(mean) = sum over failure times of (area to the right)^2 * d / (r (r - d))
        double var_mean = 0.0;
        std::vector<double> area_right(area.size() + 1, 0.0);
        for (size_t j = area.size(); j > 0; --j) area_right[j - 1] = area_right[j] + area[j - 1];
        for (const auto& [first, term] : var_terms) var_mean += area_right[first] * area_right[first] * term;
        const double se_mean = std::sqrt(var_mean);
        if (sd.n_events == 0) {
            sd.warnings.push_back("There are no failures, so the survival function is 1 at every time. " + censor_coding_note(req));
        }

        ProcedureOutput out;
        out.warnings = sd.warnings;
        out.procedure_id = "LIFETABLE_TIME";
        out.title = "Kaplan-Meier Life Table (Exact Times)";
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["n_events"] = static_cast<double>(sd.n_events);
        out.scalars["n_censored"] = static_cast<double>(sd.n_censored);
        out.scalars["final_survival"] = s_cur;
        out.scalars["median_survival"] = median_surv;
        out.scalars["rmst"] = restricted_mean;
        out.scalars["rmst_se"] = se_mean;
        out.analysis_summary = "Kaplan-Meier estimate (n=" + std::to_string(n) +
            ", events=" + std::to_string(sd.n_events) + ", censored=" + std::to_string(sd.n_censored) +
            "): final S(t) = " + fmt_num(s_cur) +
            (std::isfinite(median_surv) ? (", median = " + fmt_num(median_surv)) : "") +
            ", RMST = " + fmt_num(restricted_mean) + "." +
            (sd.has_censoring ? " " + censor_coding_note(req) : "");

        if (req.output_enabled("summary")) {
            TableOutput stbl;
            stbl.key = "summary";
            stbl.title = "Survival Summary";
            stbl.headers = {"Metric", "Value"};
            stbl.rows = {
                {cell_str("Total Subjects"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Events"), cell_int(static_cast<int64_t>(sd.n_events))},
                {cell_str("Right-Censored"), cell_int(static_cast<int64_t>(sd.n_censored))},
                {cell_str("Median Survival Time"), cell_num(median_surv)},
                {cell_str("Restricted Mean Survival Time"), cell_num(restricted_mean)},
                {cell_str("Std. Error of the Mean"), cell_num(se_mean)},
                {cell_str("Final Survival S(t_max)"), cell_num(s_cur)}
            };
            out.tables.push_back(std::move(stbl));
        }

        if (req.output_enabled("km_table")) out.tables.push_back(std::move(km_tbl));
        if (req.output_enabled("survival_plot")) {
            PlotSpec p;
            p.key = "survival_plot";
            p.title = "Kaplan-Meier Survival Function";
            p.kind = PlotKind::Line;
            p.x_label = "Time";
            p.y_label = "Survival Probability S(t)";
            p.has_y_bounds = true; p.y_min = 0.0; p.y_max = 1.0;
            PlotSeries s{"S(t)", PlotKind::Line, sx, sy};
            s.lower = s_lo; s.upper = s_hi;
            s.show_line = true; s.show_markers = false; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }
        return out;
    }
};

}  // namespace

void register_forecast_life_life(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<WeibullProcedure>());
    registry.register_procedure(std::make_shared<LifeRegProcedure>());
    registry.register_procedure(std::make_shared<CoxPhProcedure>());
    registry.register_procedure(std::make_shared<LifeTableIntProcedure>());
    registry.register_procedure(std::make_shared<LifeTableTimeProcedure>());
}

}  // namespace st::proc::fl_detail
