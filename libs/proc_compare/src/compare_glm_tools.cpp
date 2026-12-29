// =============================================================================
//  compare_glm_tools.cpp — selection, transformation, MANOVA, comparisons and
//  diagnostics used by the General Linear Models procedure
// =============================================================================

#include "compare_glm_tools.hpp"

#include "st/core/number.hpp"
#include "st/math/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

namespace st::proc::cmp_detail {

using namespace st::engine;

// ---- Stepwise selection -----------------------------------------------------

namespace {

// Every factor and covariate of an effect, covariates numbered after the factors.
std::vector<int> term_parts(const TermSpec& t, std::size_t n_factors) {
    std::vector<int> out = t.all_factors();
    for (int c : t.covariates) out.push_back(static_cast<int>(n_factors) + c);
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace

StepwiseResult select_terms(const LinearModelDesign& d, const StepwiseOptions& o, st::core::JobContext& job) {
    StepwiseResult out;
    out.steps.key = "stepwise";
    out.steps.title = std::string("Stepwise Selection (") + (o.forward ? "Forward" : "Backward") + ")";
    out.steps.headers = {"Step", "Action", "Effect", "F-Ratio", "P-Value", "Error DF", "MSE", "R-Squared (%)"};
    const std::size_t k = d.terms.size();
    const auto full = fit_linear(d.X, d.y, false, job);
    const double noise = ss_noise(static_cast<double>(full.n), d.y.cwiseAbs().maxCoeff());

    struct Size {
        double sse;
        int rank;
    };
    std::map<std::vector<bool>, Size> cache;
    const auto fit_model = [&](const std::vector<bool>& in) {
        if (const auto it = cache.find(in); it != cache.end()) return it->second;
        std::vector<int> cols;
        if (d.constant) cols.push_back(0);
        for (std::size_t t = 0; t < k; ++t) {
            if (in[t]) cols.insert(cols.end(), d.terms[t].col_indices.begin(), d.terms[t].col_indices.end());
        }
        Size s{full.sse - full.reduced_sse + full.reduced_y.squaredNorm(), 0};
        if (!cols.empty()) {
            const auto f = fit_linear(subset_columns(full.reduced_X, cols), full.reduced_y, false, job);
            s = {full.sse - full.reduced_sse + f.sse, f.rank};
        }
        cache.emplace(in, s);
        return s;
    };
    const double sst = fit_model(std::vector<bool>(k, false)).sse;
    const auto test = [&](const std::vector<bool>& small, const std::vector<bool>& large) {
        const Size a = fit_model(small), b = fit_model(large);
        return f_test(std::max(0.0, a.sse - b.sse), b.rank - a.rank, b.sse, full.n - b.rank, noise);
    };
    std::vector<std::vector<int>> parts;
    for (const auto& t : d.terms) parts.push_back(term_parts(t, d.factors.size()));
    // small is one of the lower order effects of large
    const auto lower = [&](std::size_t small, std::size_t large) {
        return parts[small].size() < parts[large].size() &&
               std::includes(parts[large].begin(), parts[large].end(), parts[small].begin(), parts[small].end());
    };

    std::vector<bool> in(k, !o.forward);
    std::set<std::vector<bool>> seen = {in};
    const auto record = [&](const std::string& action, std::size_t t, const FTest& f) {
        const Size s = fit_model(in);
        const int dfe = full.n - s.rank;
        ++out.count;
        out.steps.rows.push_back({cell_int(out.count), cell_str(action), cell_str(d.terms[t].label), cell_num(f.f), cell_num(f.p), cell_int(dfe),
                                  cell_num(dfe > 0 ? s.sse / dfe : kNaN), cell_num(sst > noise ? 100.0 * std::max(0.0, 1.0 - s.sse / sst) : kNaN)});
    };
    const auto remove_one = [&] {
        double worst = -1.0;
        std::size_t pick = k;
        FTest shown;
        for (std::size_t t = 0; t < k; ++t) {
            if (!in[t]) continue;
            bool needed = false;
            for (std::size_t u = 0; o.retain_lower && u < k; ++u) needed = needed || (in[u] && lower(t, u));
            if (needed) continue;
            auto without = in;
            without[t] = false;
            const auto f = test(without, in);
            const double p = std::isnan(f.p) ? 1.0 : f.p;  // the effect adds nothing the others do not explain
            if (p > o.p_remove && p >= worst) {
                worst = p;
                pick = t;
                shown = f;
            }
        }
        if (pick == k) return false;
        in[pick] = false;
        record("Removed", pick, shown);
        return true;
    };
    const auto enter_one = [&] {
        double best = kInf;
        std::size_t pick = k;
        FTest shown;
        for (std::size_t t = 0; t < k; ++t) {
            if (in[t]) continue;
            bool ready = true;
            for (std::size_t u = 0; o.retain_lower && u < k; ++u) ready = ready && (in[u] || !lower(u, t));
            if (!ready) continue;
            auto with = in;
            with[t] = true;
            const auto f = test(in, with);
            const bool better = f.p < best || (f.p == best && f.f > shown.f);
            if (f.p <= o.p_enter && better) {
                best = f.p;
                pick = t;
                shown = f;
            }
        }
        if (pick == k) return false;
        in[pick] = true;
        record("Entered", pick, shown);
        return true;
    };
    bool finished = false;
    while (out.count < o.max_steps) {
        job.throw_if_cancelled();
        const bool changed = o.forward && out.count == 0 ? enter_one() : (remove_one() || enter_one());
        if (!changed) {
            finished = true;
            break;
        }
        if (!seen.insert(in).second) {
            out.warning = "Stepwise selection stopped because it returned to an earlier model; set P-to-enter no higher than P-to-remove.";
            finished = true;
            break;
        }
    }
    if (!finished) out.warning = "Stepwise selection stopped at the maximum number of steps.";
    for (std::size_t t = 0; t < k; ++t) {
        if (in[t]) out.kept.push_back(t);
    }
    out.steps.footnotes.push_back("P-to-enter = " + fmt_num(o.p_enter) + ", P-to-remove = " + fmt_num(o.p_remove) +
                                  ". F compares the models with and without the effect; the other columns describe the model after the step.");
    if (out.count == 0) out.steps.footnotes.push_back("No effect was entered or removed.");
    return out;
}

// ---- Box-Cox transformation -------------------------------------------------

namespace {

constexpr double kPowerLimit = 5.0;  // powers are searched in [-5, 5], as in the Box-Cox Transformations procedure

// ((e^log_u)^lambda - 1) / lambda without cancellation
double unit_power(double log_u, double lambda) { return std::abs(lambda) < 1e-10 ? log_u : std::expm1(lambda * log_u) / lambda; }

// W without its additive constant, which only matters for a model without a constant term
double scaled_power(double y, double shift, double log_g, double lambda) {
    return std::exp(log_g) * unit_power(std::log(y + shift) - log_g, lambda);
}

double power_offset(double log_g, double lambda) { return 1.0 - std::exp(log_g) * unit_power(-log_g, lambda); }

}  // namespace

double BoxCox::apply(double y) const {
    if (!active) return y;
    if (!(y + shift > 0.0)) return kNaN;
    return power_offset(log_g, lambda) + scaled_power(y, shift, log_g, lambda);
}

double BoxCox::inverse(double w) const {
    if (!active) return w;
    const double t = (w - power_offset(log_g, lambda)) / std::exp(log_g);
    double log_u = t;
    if (std::abs(lambda) >= 1e-10) {
        if (!(1.0 + lambda * t > 0.0)) return kNaN;
        log_u = std::log1p(lambda * t) / lambda;
    }
    const double y = std::exp(log_u + log_g) - shift;
    return std::isfinite(y) ? y : kNaN;
}

st::core::Result<BoxCox> fit_box_cox(const std::vector<double>& y, const std::string& name, const LinearModelDesign& d,
                                     double power, double shift, bool optimize, st::core::JobContext& job) {
    using st::core::ErrorCode;
    using st::core::make_error;
    BoxCox out;
    out.lambda = power;
    out.shift = shift;
    if (!optimize && power == 1.0) return out;
    out.active = true;
    out.optimized = optimize;
    const double n = static_cast<double>(y.size());
    for (double v : y) {
        if (!(v + shift > 0.0)) {
            return make_error(ErrorCode::InvalidArgument, name + " + shift must be positive for a Box-Cox transformation; increase the shift");
        }
        out.log_g += std::log(v + shift) / n;
    }
    const auto overflow = [&] { return make_error(ErrorCode::InvalidArgument, name + " cannot be raised to this power without overflow"); };
    if (!optimize) {
        for (double v : y) {
            if (!std::isfinite(out.apply(v))) return overflow();
        }
        return out;
    }

    const auto fit = fit_linear(d.X, d.y, false, job);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(subset_columns(d.X, fit.kept));
    const auto sse = [&](double lambda) {
        job.throw_if_cancelled();
        Eigen::VectorXd w(static_cast<Eigen::Index>(y.size()));
        const double offset = d.constant ? 0.0 : power_offset(out.log_g, lambda);
        for (Eigen::Index i = 0; i < w.size(); ++i) {
            w(i) = d.root_weight(i) * (offset + scaled_power(y[static_cast<std::size_t>(i)], shift, out.log_g, lambda));
        }
        if (!w.allFinite()) return kInf;
        w = (qr.householderQ().adjoint() * w).eval();
        return w.tail(w.size() - fit.rank).squaredNorm();
    };
    const auto nll = [&](double lambda) {
        const double s = sse(lambda);
        return std::isfinite(s) ? 0.5 * n * std::log(std::max(s, 1e-300)) : 1e300;
    };
    constexpr int kGrid = 100;
    const double step = 2.0 * kPowerLimit / kGrid;
    double best = 0.0, best_value = nll(0.0);
    for (int i = 0; i <= kGrid; ++i) {
        const double lambda = -kPowerLimit + step * i;
        if (const double v = nll(lambda); v < best_value) {
            best_value = v;
            best = lambda;
        }
    }
    const auto found = st::math::minimize_1d(nll, std::max(-kPowerLimit, best - step), std::min(kPowerLimit, best + step), 1e-9, 200);
    if (found.fval >= 1e299) return overflow();
    out.lambda = found.x[0];
    out.at_limit = std::abs(out.lambda) > kPowerLimit - 1e-6;
    if (std::exp(2.0 * found.fval / n) <= ss_noise(n, std::exp(out.log_g))) {
        return make_error(ErrorCode::InvalidArgument, "The Box-Cox power cannot be estimated: the model fits " + name + " exactly");
    }
    // Likelihood ratio interval
    const double cutoff = found.fval + 0.5 * st::math::chi2_quantile(0.95, 1.0);
    const auto crossing = [&](double end) {
        if (nll(end) < cutoff) return kNaN;
        double inside = out.lambda, outside = end;
        for (int i = 0; i < 60 && std::abs(outside - inside) > 1e-10; ++i) {
            const double mid = 0.5 * (inside + outside);
            (nll(mid) < cutoff ? inside : outside) = mid;
        }
        return 0.5 * (inside + outside);
    };
    if (!out.at_limit) {
        out.ci_lower = crossing(-kPowerLimit);
        out.ci_upper = crossing(kPowerLimit);
    }
    return out;
}

// ---- MANOVA -----------------------------------------------------------------

ManovaTest manova_test(const Eigen::MatrixXd& H, const Eigen::MatrixXd& E, double df_h, double df_e) {
    ManovaTest t;
    const Eigen::Index dim = E.rows();
    const double p = static_cast<double>(dim);
    if (!(df_h > 0.0) || !(df_e >= p)) return t;
    // Unit-variance scaling, so that the check for linearly dependent responses does not depend on their units
    const Eigen::VectorXd scale = E.diagonal().cwiseSqrt().cwiseInverse();
    if (!scale.allFinite()) return t;
    const Eigen::MatrixXd Es = scale.asDiagonal() * E * scale.asDiagonal();
    if (!(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(Es, Eigen::EigenvaluesOnly).eigenvalues()(0) > 1e-10)) return t;
    const Eigen::MatrixXd Hs = scale.asDiagonal() * H * scale.asDiagonal();
    const Eigen::LLT<Eigen::MatrixXd> llt(Es);
    const Eigen::MatrixXd half = llt.matrixL().solve(Hs);
    const Eigen::MatrixXd A = llt.matrixL().solve(half.transpose());
    const Eigen::VectorXd eta = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(0.5 * (A + A.transpose()), Eigen::EigenvaluesOnly).eigenvalues();

    const int s = static_cast<int>(std::min(p, df_h));
    t.wilks = 1.0;
    t.pillai = t.hotelling = 0.0;
    for (int i = 0; i < s; ++i) {
        const double e = std::max(0.0, eta(dim - 1 - i));
        t.wilks /= 1.0 + e;
        t.pillai += e / (1.0 + e);
        t.hotelling += e;
        if (i == 0) t.roy_root = e;
    }
    t.s = s;
    t.m = 0.5 * (std::abs(p - df_h) - 1.0);
    t.n = 0.5 * (df_e - p - 1.0);
    const auto set = [](ManovaTest::F& f, double value, double df1, double df2) {
        if (!(df2 > 0.0) || std::isnan(value)) return;
        f = {value, df1, df2, f_upper(value, df1, df2)};
    };
    {  // Rao
        const double pq = p * df_h;
        const double d2 = p * p + df_h * df_h - 5.0;
        const double root = d2 > 0.0 ? std::sqrt((pq * pq - 4.0) / d2) : 1.0;
        const double df2 = (df_e - 0.5 * (p - df_h + 1.0)) * root - 0.5 * (pq - 2.0);
        const double l = std::pow(t.wilks, 1.0 / root);
        set(t.f_wilks, (1.0 - l) / l * df2 / pq, pq, df2);
    }
    const double a = 2.0 * t.m + s + 1.0;
    {
        const double b = 2.0 * t.n + s + 1.0;
        set(t.f_pillai, t.pillai / (s - t.pillai) * b / a, s * a, s * b);
    }
    {
        const double df2 = 2.0 * (s * t.n + 1.0);
        set(t.f_hotelling, t.hotelling * df2 / (s * s * a), s * a, df2);
    }
    {
        const double r = std::max(p, df_h);
        const double df2 = df_e - r + df_h;
        set(t.f_roy, t.roy_root * df2 / r, r, df2);
    }
    return t;
}

// ---- Comparisons of least squares means --------------------------------------

LevelMeans level_means(const LinearModelDesign& d, const AnovaFitSummary& fit, std::size_t term, st::core::JobContext& job) {
    LevelMeans out;
    const auto& t = d.terms[term];
    out.term = t.label;
    out.ms = fit.rows[term].den_ms;
    out.df = fit.rows[term].den_df;
    const auto used = t.all_factors();
    std::map<std::vector<int>, std::size_t> counts;
    const std::size_t n = d.factors[static_cast<std::size_t>(used[0])].obs_level.size();
    for (std::size_t i = 0; i < n; ++i) {
        std::vector<int> key;
        for (int f : used) key.push_back(d.factors[static_cast<std::size_t>(f)].obs_level[i]);
        ++counts[key];
    }
    std::vector<Eigen::VectorXd> rows;
    std::vector<int> level(d.factors.size(), 0);
    const auto name = [&](int f) {
        const auto fi = static_cast<std::size_t>(f);
        return d.factors[fi].levels[static_cast<std::size_t>(level[fi])];
    };
    for (const auto& g : t.groups) {
        job.throw_if_cancelled();
        for (std::size_t i = 0; i < t.nest.size(); ++i) level[static_cast<std::size_t>(t.nest[i])] = g.nest_levels[i];
        std::size_t cells = 1;
        for (const auto& lv : g.levels) cells *= lv.size();
        for (std::size_t c = 0; c < cells; ++c) {
            std::size_t rest = c;
            for (std::size_t a = t.factors.size(); a-- > 0;) {
                level[static_cast<std::size_t>(t.factors[a])] = g.levels[a][rest % g.levels[a].size()];
                rest /= g.levels[a].size();
            }
            std::string label, within;
            for (int f : t.factors) label += (label.empty() ? "" : ", ") + name(f);
            for (int f : t.nest) within += (within.empty() ? "" : ", ") + name(f);
            if (!within.empty()) label += " (" + within + ")";
            Eigen::VectorXd x = ls_mean_row(d, fit, t, level);
            if (x.size() == 0) {
                out.skipped += (out.skipped.empty() ? "" : "; ") + label;
                continue;
            }
            std::vector<int> key;
            for (int f : used) key.push_back(level[static_cast<std::size_t>(f)]);
            const auto it = counts.find(key);
            out.counts.push_back(it == counts.end() ? 0 : it->second);
            out.labels.push_back(label);
            rows.push_back(std::move(x));
        }
    }
    out.rows.resize(static_cast<Eigen::Index>(rows.size()), d.X.cols());
    for (std::size_t i = 0; i < rows.size(); ++i) out.rows.row(static_cast<Eigen::Index>(i)) = rows[i].transpose();
    out.cov = out.rows * fit.fit.xtx_inv * out.rows.transpose();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto e = static_cast<Eigen::Index>(i);
        out.mean.push_back(out.rows.row(e).dot(fit.fit.beta));
        out.se.push_back(std::sqrt(std::max(out.cov(e, e) * out.ms, 0.0)));
    }
    return out;
}

double multivariate_t_quantile(double conf, const Eigen::MatrixXd& R, double df, const st::core::JobContext& job) {
    if (R.rows() == 0 || !(df > 0.0) || !R.allFinite()) return kNaN;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(R);
    const double top = eig.eigenvalues().maxCoeff();
    std::vector<Eigen::Index> keep;
    for (Eigen::Index i = 0; i < R.rows(); ++i) {
        if (eig.eigenvalues()(i) > 1e-10 * top) keep.push_back(i);
    }
    const auto r = static_cast<Eigen::Index>(keep.size());
    Eigen::MatrixXd L(R.rows(), r);
    for (Eigen::Index j = 0; j < r; ++j) {
        const auto i = keep[static_cast<std::size_t>(j)];
        L.col(j) = eig.eigenvectors().col(i) * std::sqrt(eig.eigenvalues()(i));
    }
    if (r == 1) return st::math::t_quantile(0.5 + 0.5 * conf, df);
    // T = L u r with u uniform on the sphere and r^2 / rank ~ F(rank, df), so only the direction u needs integrating:
    //   P(max |T| <= c) = E_u F(c^2 / (rank max_i (L u)_i^2); rank, df).
    // The directions come from a Richtmyer lattice (fractional parts of multiples of square roots of primes).
    constexpr int kPoints = 1 << 18, kGroup = 128;
    std::vector<double> alpha;
    for (int candidate = 2; static_cast<Eigen::Index>(alpha.size()) < r; ++candidate) {
        bool prime = true;
        for (int q = 2; q * q <= candidate && prime; ++q) prime = candidate % q != 0;
        if (prime) alpha.push_back(std::sqrt(static_cast<double>(candidate)));
    }
    std::vector<double> reach;
    reach.reserve(kPoints);
    Eigen::VectorXd u(r);
    for (int i = 1; i <= kPoints; ++i) {
        if (i % 1024 == 0) job.throw_if_cancelled();
        for (Eigen::Index j = 0; j < r; ++j) {
            const double x = i * alpha[static_cast<std::size_t>(j)];
            u(j) = st::math::normal_quantile(std::clamp(x - std::floor(x), 1e-12, 1.0 - 1e-12));
        }
        const double length = u.squaredNorm();
        if (length > 0.0) reach.push_back((L * u).cwiseAbs2().maxCoeff() / length);
    }
    // Neighbours in order of size are nearly equal, so one mean stands for each group of them.
    std::sort(reach.begin(), reach.end());
    std::vector<double> node, weight;
    for (std::size_t i = 0; i < reach.size(); i += kGroup) {
        const std::size_t end = std::min(reach.size(), i + kGroup);
        node.push_back(std::accumulate(reach.begin() + static_cast<std::ptrdiff_t>(i), reach.begin() + static_cast<std::ptrdiff_t>(end), 0.0) / static_cast<double>(end - i));
        weight.push_back(static_cast<double>(end - i) / static_cast<double>(reach.size()));
    }
    const double rd = static_cast<double>(r);
    const auto cdf = [&](double c) {
        job.throw_if_cancelled();
        double total = 0.0;
        for (std::size_t i = 0; i < node.size(); ++i) total += weight[i] * st::math::f_cdf(c * c / (rd * node[i]), rd, df);
        return total;
    };
    double lo = st::math::t_quantile(0.5 + 0.5 * conf, df);
    double hi = std::max(lo, st::math::t_quantile(1.0 - 0.5 * (1.0 - conf) / static_cast<double>(R.rows()), df));
    double f_lo = cdf(lo) - conf, f_hi = cdf(hi) - conf;
    if (f_lo >= 0.0) return lo;
    if (f_hi <= 0.0) return hi;
    for (int i = 0; i < 60 && hi - lo > 1e-9 * hi; ++i) {
        double mid = i % 4 == 3 ? 0.5 * (lo + hi) : hi - f_hi * (hi - lo) / (f_hi - f_lo);
        if (!(mid > lo && mid < hi)) mid = 0.5 * (lo + hi);
        const double f = cdf(mid) - conf;
        if (std::abs(f) < 1e-12) return mid;
        if (f < 0.0) {
            lo = mid;
            f_lo = f;
            f_hi *= 0.5;
        } else {
            hi = mid;
            f_hi = f;
            f_lo *= 0.5;
        }
    }
    return 0.5 * (lo + hi);
}

double comparison_multiplier(const std::string& method, double conf, int k, double df, double comparisons) {
    if (!(df > 0.0)) return kNaN;
    const double alpha = 1.0 - conf;
    if (method == "LSD") return st::math::t_quantile(1.0 - 0.5 * alpha, df);
    if (method == "Tukey") return studentized_range_quantile(conf, k, df) / std::sqrt(2.0);
    if (method == "Scheffe") return std::sqrt((k - 1.0) * st::math::f_quantile(conf, k - 1.0, df));
    if (method == "Bonferroni") return st::math::t_quantile(1.0 - 0.5 * alpha / comparisons, df);
    return kNaN;
}

const std::vector<std::string>& glm_range_methods() {
    static const std::vector<std::string> m = {"LSD", "Tukey", "Scheffe", "Bonferroni", "SNK", "Duncan", "Multivariate t", "Dunnett"};
    return m;
}

namespace {

double difference_se(const LevelMeans& m, Eigen::Index i, Eigen::Index j) {
    return std::sqrt(std::max(0.0, (m.cov(i, i) + m.cov(j, j) - 2.0 * m.cov(i, j)) * m.ms));
}

// Means in ascending order and which pairs (by position in that order) differ significantly.
struct OrderedPairs {
    std::vector<std::size_t> order;
    std::vector<std::vector<bool>> differ;
};

OrderedPairs ordered_pairs(const LevelMeans& m, const std::string& method, double conf, double multiplier) {
    OrderedPairs out;
    const std::size_t k = m.mean.size();
    out.order.resize(k);
    std::iota(out.order.begin(), out.order.end(), std::size_t{0});
    std::stable_sort(out.order.begin(), out.order.end(), [&](std::size_t a, std::size_t b) { return m.mean[a] < m.mean[b]; });
    out.differ.assign(k, std::vector<bool>(k, false));
    const auto beyond = [&](std::size_t a, std::size_t b, double mult) {
        const std::size_t i = out.order[a], j = out.order[b];
        return m.mean[j] - m.mean[i] > mult * difference_se(m, static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
    };
    if (method != "SNK" && method != "Duncan") {
        for (std::size_t a = 0; a < k; ++a) {
            for (std::size_t b = a + 1; b < k; ++b) out.differ[a][b] = beyond(a, b, multiplier);
        }
        return out;
    }
    // From the widest range of ordered means to the narrowest; everything inside a range that is not significant is not either
    std::vector<std::pair<std::size_t, std::size_t>> same;
    for (std::size_t r = k; r >= 2; --r) {
        const double level = method == "SNK" ? conf : std::pow(conf, static_cast<double>(r) - 1.0);
        const double q = studentized_range_quantile(level, static_cast<int>(r), m.df) / std::sqrt(2.0);
        for (std::size_t a = 0; a + r <= k; ++a) {
            const std::size_t b = a + r - 1;
            if (std::any_of(same.begin(), same.end(), [&](const auto& s) { return s.first <= a && b <= s.second; })) continue;
            if (beyond(a, b, q)) out.differ[a][b] = true;
            else same.emplace_back(a, b);
        }
    }
    return out;
}

std::string group_letter(std::size_t g) {
    std::string s(1, static_cast<char>('A' + g % 26));
    return g < 26 ? s : s + std::to_string(g / 26);
}

// Every longest run of ordered means without a significant pair is one group.
std::vector<std::string> group_letters(const OrderedPairs& p) {
    const std::size_t k = p.order.size();
    std::vector<std::string> out(k);
    std::size_t groups = 0, reached = 0;
    for (std::size_t a = 0; a < k; ++a) {
        std::size_t end = a + 1;
        for (; end < k; ++end) {
            bool any = false;
            for (std::size_t i = a; i < end; ++i) any = any || p.differ[i][end];
            if (any) break;
        }
        if (end <= reached) continue;
        reached = end;
        for (std::size_t i = a; i < end; ++i) out[p.order[i]] += group_letter(groups);
        ++groups;
    }
    return out;
}

}  // namespace

std::vector<std::string> homogeneous_groups(const LevelMeans& m, const std::string& method, double conf) {
    const int k = static_cast<int>(m.mean.size());
    return group_letters(ordered_pairs(m, method, conf, comparison_multiplier(method, conf, k, m.df, 0.5 * k * (k - 1.0))));
}

st::core::Result<bool> add_multiple_range(ProcedureOutput& out, const ProcedureRequest& req, const LevelMeans& m,
                                          double conf_pct, const std::string& suffix, st::core::JobContext& job) {
    using st::core::ErrorCode;
    using st::core::make_error;
    const auto method_res = choice_option(req, "RangeMethod", "LSD", glm_range_methods());
    if (!method_res) return method_res.error();
    const auto type_res = choice_option(req, "RangeType", "all pairs", {"all pairs", "versus control", "user-specified"});
    if (!type_res) return type_res.error();
    const std::string& method = *method_res;
    const std::string& type = *type_res;
    const double conf = conf_pct / 100.0;
    const auto k = static_cast<Eigen::Index>(m.mean.size());
    if (k < 2) return make_error(ErrorCode::InsufficientData, "Multiple range tests need at least 2 means of " + m.term);
    if (!(m.df > 0.0)) return make_error(ErrorCode::InsufficientData, "Multiple range tests: " + m.term + " has no error term");
    const bool pairs = type == "all pairs", user = type == "user-specified";
    const bool stepwise = method == "SNK" || method == "Duncan";
    if ((stepwise && !pairs) || (user && (method == "Tukey" || method == "Dunnett")) || (method == "Dunnett" && type != "versus control") ||
        (method == "Multivariate t" && pairs)) {
        return make_error(ErrorCode::InvalidArgument, "RangeMethod = " + method + " is not available for RangeType = " + type);
    }

    std::vector<std::string> names;
    Eigen::MatrixXd C;
    if (user) {
        std::vector<std::vector<double>> rows;
        for (const auto& row : split_outside(req.option_str("Contrasts"), ";\n")) {
            std::vector<double> c;
            for (const auto& item : split_outside(row, " ,\t")) {
                double v = 0.0;
                const char* b = item.data();
                const char* e = b + item.size();
                if (b != e && *b == '+') ++b;
                const auto parsed = st::core::from_chars(b, e, v);
                if (parsed.ec != std::errc{} || parsed.ptr != e || !std::isfinite(v)) {
                    return make_error(ErrorCode::InvalidArgument, "Contrasts: '" + item + "' is not a number");
                }
                c.push_back(v);
            }
            if (static_cast<Eigen::Index>(c.size()) != k) {
                return make_error(ErrorCode::InvalidArgument, "Contrasts: '" + row + "' needs " + std::to_string(k) + " coefficients, one per level of " + m.term);
            }
            const double sum = std::accumulate(c.begin(), c.end(), 0.0);
            const double size = max_abs(c);
            if (size == 0.0 || std::abs(sum) > 1e-6 * size) {
                return make_error(ErrorCode::InvalidArgument, "Contrasts: the coefficients of '" + row + "' must sum to 0 and not all be 0");
            }
            rows.push_back(std::move(c));
            names.push_back(row);
        }
        if (rows.empty()) return make_error(ErrorCode::InvalidArgument, "RangeType = user-specified needs Contrasts, for example 0.5 0.5 -1");
        C.resize(static_cast<Eigen::Index>(rows.size()), k);
        for (std::size_t i = 0; i < rows.size(); ++i) {
            C.row(static_cast<Eigen::Index>(i)) = Eigen::Map<const Eigen::RowVectorXd>(rows[i].data(), k);
        }
    } else {
        std::vector<std::pair<Eigen::Index, Eigen::Index>> list;
        if (pairs) {
            for (Eigen::Index i = 0; i < k; ++i) {
                for (Eigen::Index j = i + 1; j < k; ++j) list.emplace_back(i, j);
            }
        } else {
            const int control = req.option_int("ControlLevel", 1);
            if (control < 1 || control > k) return make_error(ErrorCode::InvalidArgument, "ControlLevel must be from 1 to " + std::to_string(k));
            for (Eigen::Index i = 0; i < k; ++i) {
                if (i != control - 1) list.emplace_back(i, control - 1);
            }
        }
        if (list.size() > 100000) return make_error(ErrorCode::InvalidArgument, "Multiple range tests: " + m.term + " has too many levels to compare all pairs");
        C = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(list.size()), k);
        for (std::size_t i = 0; i < list.size(); ++i) {
            C(static_cast<Eigen::Index>(i), list[i].first) = 1.0;
            C(static_cast<Eigen::Index>(i), list[i].second) = -1.0;
            names.push_back(m.labels[static_cast<std::size_t>(list[i].first)] + " - " + m.labels[static_cast<std::size_t>(list[i].second)]);
        }
    }

    const Eigen::MatrixXd CV = C * m.cov;
    const Eigen::VectorXd var = CV.cwiseProduct(C).rowwise().sum();
    double multiplier = comparison_multiplier(method, conf, static_cast<int>(k), m.df, static_cast<double>(C.rows()));
    if (method == "Dunnett" || method == "Multivariate t") {
        const Eigen::VectorXd s = var.cwiseMax(1e-300).cwiseSqrt().cwiseInverse();
        multiplier = multivariate_t_quantile(conf, s.asDiagonal() * (CV * C.transpose()) * s.asDiagonal(), m.df, job);
    }

    TableOutput means;
    means.key = "multiple_range";
    means.title = "Multiple Range Tests for " + m.term + suffix + " (" + method + ", " + fmt_num(conf_pct, 4) + "%)";
    means.headers = {"Level", "Count", "LS Mean", "LS Sigma"};
    const auto order = ordered_pairs(m, pairs ? method : "LSD", conf, pairs ? multiplier : kInf);
    if (pairs) means.headers.push_back("Homogeneous Groups");
    const auto letters = pairs ? group_letters(order) : std::vector<std::string>{};
    for (std::size_t i = 0; i < m.mean.size(); ++i) {
        const std::size_t j = user ? i : order.order[i];  // contrast coefficients refer to the original order
        std::vector<CellValue> row = {cell_str(m.labels[j]), cell_int(static_cast<int64_t>(m.counts[j])), cell_num(m.mean[j]), cell_num(m.se[j])};
        if (pairs) row.push_back(cell_str(letters[j]));
        means.rows.push_back(std::move(row));
    }
    if (!m.skipped.empty()) means.footnotes.push_back("Not included, because their means cannot be estimated: " + m.skipped);
    out.tables.push_back(std::move(means));

    std::vector<std::size_t> position(m.mean.size());
    for (std::size_t i = 0; i < position.size(); ++i) position[order.order[i]] = i;
    TableOutput t;
    t.key = "multiple_range";
    t.title = "Contrasts for " + m.term + suffix;
    t.headers = {"Contrast", "Sig.", user ? "Estimate" : "Difference", "+/- Limits", "Std. Error"};
    std::size_t pair = 0;
    int significant = 0;
    std::vector<std::pair<std::size_t, std::size_t>> pair_list;
    for (std::size_t i = 0; pairs && i < m.mean.size(); ++i) {
        for (std::size_t j = i + 1; j < m.mean.size(); ++j) pair_list.emplace_back(i, j);
    }
    const Eigen::Map<const Eigen::VectorXd> means_vec(m.mean.data(), k);
    for (Eigen::Index i = 0; i < C.rows(); ++i, ++pair) {
        const double est = C.row(i).dot(means_vec);
        const double se = std::sqrt(std::max(0.0, var(i) * m.ms));
        bool sig = std::abs(est) > multiplier * se;
        if (stepwise) {
            const auto a = position[pair_list[pair].first], b = position[pair_list[pair].second];
            sig = order.differ[std::min(a, b)][std::max(a, b)];
        }
        significant += sig ? 1 : 0;
        t.rows.push_back({cell_str(names[static_cast<std::size_t>(i)]), cell_str(sig ? "*" : ""), cell_num(est), cell_num(multiplier * se), cell_num(se)});
    }
    t.footnotes.push_back("* denotes a statistically significant difference.");
    if (stepwise) t.footnotes.push_back("This method groups the means step by step and does not give intervals.");
    out.scalars["range_significant" + suffix] = significant;
    if (!stepwise) out.scalars["range_multiplier" + suffix] = multiplier;
    out.tables.push_back(std::move(t));
    return true;
}

// ---- Diagnostics ------------------------------------------------------------

Diagnostics glm_diagnostics(const LinearModelDesign& d, const AnovaFitSummary& fit, st::core::JobContext& job) {
    Diagnostics out;
    const Eigen::Index n = d.X.rows();
    const Eigen::Index r = fit.fit.rank;
    const auto nu = static_cast<std::size_t>(n);
    const double nd = static_cast<double>(n);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(subset_columns(d.X, fit.fit.kept));
    job.throw_if_cancelled();
    const Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(n, r);
    job.throw_if_cancelled();

    const bool exact = fit.sse <= fit.noise;
    double sum_w = 0.0, sum_abs = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) sum_w += d.root_weight(i) * d.root_weight(i);
    for (auto* v : {&out.fitted, &out.residual, &out.studentized, &out.leverage, &out.dfits, &out.mahalanobis, &out.cooks}) v->assign(nu, kNaN);
    // Formulas (31) to (39) of the specification. With weights, DFITS and Cook's distance are defined there without the
    // weight that R includes, and for n > 500 the Durbin-Watson P-value uses |D - 2|.
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto k = static_cast<std::size_t>(i);
        const double root = d.root_weight(i);
        const double w = root * root;
        const double e = fit.fit.residuals(i) / root;
        const double h = Q.row(i).squaredNorm();
        out.fitted[k] = fit.fit.fitted(i) / root;
        out.residual[k] = e;
        out.leverage[k] = h;
        sum_abs += w * std::abs(e);
        if (!(h < 1.0 - 1e-10)) continue;  // the model reproduces this observation whatever its value
        if (d.constant) out.mahalanobis[k] = (h - w / sum_w) / (1.0 - h) * nd * (nd - 2.0) / (nd - 1.0);
        if (exact) continue;
        out.cooks[k] = e * e / (static_cast<double>(r) * fit.mse) * h / ((1.0 - h) * (1.0 - h));
        const double mse_i = (fit.sse - w * e * e / (1.0 - h)) / (fit.df_error - 1.0);
        if (fit.df_error > 1 && mse_i > 0.0) {
            out.studentized[k] = e * root / std::sqrt(mse_i * (1.0 - h));
            out.dfits[k] = out.studentized[k] / root * std::sqrt(h / (1.0 - h));
        }
    }
    out.mae = sum_abs / sum_w;

    if (exact || n < 3) return out;
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < nu; ++i) {
        if (i > 0) num += (out.residual[i] - out.residual[i - 1]) * (out.residual[i] - out.residual[i - 1]);
        den += out.residual[i] * out.residual[i];
    }
    const double dw = num / den;
    out.durbin_watson = dw;
    if (n > 500) {
        out.dw_p = normal_upper(std::abs(dw - 2.0) / std::sqrt(4.0 / nd));
    } else if (n > 100) {
        out.dw_p = st::math::beta_cdf(0.25 * dw, 0.5 * (nd - 1.0), 0.5 * (nd - 1.0));
    } else {
        // Durbin and Watson (1951), section 4: a beta distribution with the mean and variance of D/4, from the traces of
        // MA and (MA)^2 with M = I - QQ' and A the matrix of the sum of squared differences
        const auto times_A = [&](const Eigen::MatrixXd& V) {
            Eigen::MatrixXd out_v = 2.0 * V;
            out_v.row(0) -= V.row(0);
            out_v.row(n - 1) -= V.row(n - 1);
            out_v.topRows(n - 1) -= V.bottomRows(n - 1);
            out_v.bottomRows(n - 1) -= V.topRows(n - 1);
            return out_v;
        };
        const Eigen::MatrixXd AQ = times_A(Q);
        const double k = nd - static_cast<double>(r);
        const double trace1 = 2.0 * (nd - 1.0) - Q.cwiseProduct(AQ).sum();
        const double trace2 = 6.0 * nd - 8.0 - 2.0 * AQ.squaredNorm() + (Q.transpose() * AQ).squaredNorm();
        const double mean = trace1 / k;
        const double variance = 2.0 * (trace2 - k * mean * mean) / (k * (k + 2.0));
        if (variance > 1e-12) {
            const double sum = mean * (4.0 - mean) / variance - 1.0;
            const double a = 0.25 * mean * sum;
            out.dw_p = st::math::beta_cdf(0.25 * dw, a, sum - a);
        }
    }
    return out;
}

}  // namespace st::proc::cmp_detail
