// =============================================================================
//  kriging.cpp — sample variogram, variogram models and ordinary kriging
// =============================================================================

#include "st/math/kriging.hpp"

#include "st/math/optimize.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <numeric>

namespace st::math {

namespace {
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
}  // namespace

// Documentation, equations 3-8. The exponential and Gaussian models use the effective range
// a = 3 r and a = sqrt(3) r.
double VariogramParams::shape(double h) const {
    if (h <= 0.0) return 0.0;
    if (model == "power") return std::pow(h, range);
    const double u = h / range;
    if (model == "exponential") return -std::expm1(-3.0 * u);
    if (model == "gaussian") return -std::expm1(-3.0 * u * u);
    if (u >= 1.0) return 1.0;
    if (model == "circular") return 1.0 - 2.0 / std::numbers::pi * (std::acos(u) - u * std::sqrt(1.0 - u * u));
    if (model == "pentaspherical") return u * (15.0 / 8.0 + u * u * (-5.0 / 4.0 + 3.0 / 8.0 * u * u));
    return 1.5 * u - 0.5 * u * u * u;
}

// Beyond 2000 points an evenly spaced subset is used, since the number of pairs grows with the square.
std::vector<VariogramLag> sample_variogram(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z,
                                           double max_lag, double increment, const st::core::JobContext& job) {
    const bool centred = increment > 0.0;
    const size_t n_lags = centred ? static_cast<size_t>(max_lag / increment * (1.0 + 1e-12)) : 15;
    std::vector<VariogramLag> lags(n_lags);
    if (n_lags == 0) return lags;
    const size_t step = (x.size() + 1999) / 2000;
    for (size_t i = 0; i < x.size(); i += step) {
        job.throw_if_cancelled();
        for (size_t j = i + step; j < x.size(); j += step) {
            const double h = std::hypot(x[i] - x[j], y[i] - y[j]);
            size_t at = 0;
            if (centred) {
                const double k = std::floor(h / increment + 0.5);
                if (k < 1.0 || k > static_cast<double>(n_lags)) continue;
                at = static_cast<size_t>(k) - 1;
            } else {
                if (h > max_lag) continue;
                at = std::min(n_lags - 1, static_cast<size_t>(h / max_lag * static_cast<double>(n_lags)));
            }
            lags[at].h += h;
            lags[at].gamma += 0.5 * (z[i] - z[j]) * (z[i] - z[j]);
            lags[at].pairs += 1.0;
        }
    }
    for (size_t i = 0; i < n_lags; ++i) {
        if (lags[i].pairs == 0.0) continue;
        lags[i].h = centred ? increment * static_cast<double>(i + 1) : lags[i].h / lags[i].pairs;
        lags[i].gamma /= lags[i].pairs;
    }
    std::erase_if(lags, [](const VariogramLag& l) { return l.pairs == 0.0; });
    return lags;
}

void assess_variogram(const std::vector<VariogramLag>& lags, VariogramFit& fit) {
    if (fit.weights.size() != lags.size()) {
        fit.weights.clear();
        for (const auto& l : lags) fit.weights.push_back(l.pairs);
    }
    double sw = 0.0, swg = 0.0, sse = 0.0, sst = 0.0;
    for (size_t i = 0; i < lags.size(); ++i) {
        sw += fit.weights[i];
        swg += fit.weights[i] * lags[i].gamma;
    }
    for (size_t i = 0; i < lags.size(); ++i) {
        sse += fit.weights[i] * std::pow(lags[i].gamma - fit.params.gamma(lags[i].h), 2);
        sst += fit.weights[i] * std::pow(lags[i].gamma - swg / sw, 2);
    }
    const double n = static_cast<double>(lags.size()), df = n - fit.n_estimated;
    fit.r_squared = sst > 0.0 ? 1.0 - sse / sst : kNaN;
    fit.rmse = df > 0.0 && sw > 0.0 ? std::sqrt(sse / sw * n / df) : kNaN;
}

std::optional<VariogramFit> fit_variogram(const std::vector<VariogramLag>& lags, const VariogramRequest& rq, double max_lag) {
    if (lags.size() < 3) return std::nullopt;
    VariogramFit out;
    out.params.model = rq.model;
    const bool power = !out.params.bounded();
    const bool free_scale = !rq.scale && !rq.sill;
    out.n_estimated = (rq.nugget ? 0 : 1) + (free_scale ? 1 : 0) + (rq.range ? 0 : 1);
    if (static_cast<size_t>(out.n_estimated) >= lags.size()) return std::nullopt;
    const bool counts = rq.weights.starts_with("counts");
    const auto first_weights = [&] {
        std::vector<double> w;
        for (const auto& l : lags) w.push_back(counts ? l.pairs : 1.0);
        return w;
    };
    std::vector<double> w = first_weights();
    const int rounds = rq.weights == "none" || rq.weights == "counts" ? 1 : 2;

    // Weighted sum of squares with the best nugget and scale for one range. Both stay non-negative.
    const auto solve = [&](double range, VariogramParams& best) {
        VariogramParams p;
        p.model = rq.model;
        p.range = range;
        double s1 = 0.0, sf = 0.0, sff = 0.0, sg = 0.0, sfg = 0.0;
        std::vector<double> f(lags.size());
        for (size_t i = 0; i < lags.size(); ++i) {
            f[i] = p.shape(lags[i].h);
            s1 += w[i];
            sf += w[i] * f[i];
            sff += w[i] * f[i] * f[i];
            sg += w[i] * lags[i].gamma;
            sfg += w[i] * f[i] * lags[i].gamma;
        }
        double least = std::numeric_limits<double>::infinity();
        const auto consider = [&](double nugget, double scale) {
            if (!(nugget >= 0.0) || !(scale >= 0.0)) return;
            double s = 0.0;
            for (size_t i = 0; i < lags.size(); ++i) s += w[i] * std::pow(lags[i].gamma - nugget - scale * f[i], 2);
            if (s < least) {
                least = s;
                p.nugget = nugget;
                p.scale = scale;
                best = p;
            }
        };
        if (rq.nugget) {
            const double c0 = *rq.nugget;
            if (rq.scale) consider(c0, *rq.scale);
            else if (rq.sill) consider(c0, *rq.sill - c0);
            else consider(c0, sff > 0.0 ? std::max(0.0, (sfg - c0 * sf) / sff) : 0.0);
        } else if (rq.scale) {
            consider(std::max(0.0, (sg - *rq.scale * sf) / s1), *rq.scale);
        } else if (rq.sill) {
            // gamma = nugget (1 - f) + sill f
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < lags.size(); ++i) {
                num += w[i] * (1.0 - f[i]) * (lags[i].gamma - *rq.sill * f[i]);
                den += w[i] * (1.0 - f[i]) * (1.0 - f[i]);
            }
            const double c0 = den > 0.0 ? std::clamp(num / den, 0.0, *rq.sill) : 0.0;
            consider(c0, *rq.sill - c0);
        } else {
            if (const double det = s1 * sff - sf * sf; det > 1e-14 * s1 * sff) consider((sff * sg - sf * sfg) / det, (s1 * sfg - sf * sg) / det);
            consider(0.0, sff > 0.0 ? std::max(0.0, sfg / sff) : 0.0);
            consider(sg / s1, 0.0);
        }
        return least;
    };

    for (int round = 0; round < rounds; ++round) {
        double a = rq.range.value_or(0.0);
        VariogramParams p;
        const auto sse = [&](double r) { return solve(r, p); };
        if (!rq.range) {
            // The sum of squares can have several minima: scan, then refine around the best range
            const double lo = power ? 0.01 : 0.5 * lags.front().h, hi = power ? 1.99 : 3.0 * max_lag;
            constexpr int kScan = 60;
            const double ratio = std::pow(hi / lo, 1.0 / kScan);
            double best = std::numeric_limits<double>::infinity();
            for (int i = 0; i <= kScan; ++i) {
                const double r = lo * std::pow(ratio, i);
                if (const double s = sse(r); s < best) {
                    best = s;
                    a = r;
                }
            }
            a = minimize_1d(sse, std::max(lo, a / ratio), std::min(hi, a * ratio), 1e-10 * a, 200).x[0];
            out.at_largest_range = a > 0.99 * hi;
        }
        if (!std::isfinite(sse(a)) || !(p.scale > 0.0 || (rq.allow_pure_nugget && !rq.nugget && p.nugget > 0.0))) return std::nullopt;
        out.params = p;
        out.weights = w;
        if (round + 1 == rounds) break;
        for (size_t i = 0; i < lags.size(); ++i) {
            const double g = p.gamma(lags[i].h);
            w[i] = (counts ? lags[i].pairs : 1.0) / (g * g);
            if (rq.weights == "countssampleandmodel") w[i] *= lags[i].gamma / g;
        }
    }
    assess_variogram(lags, out);
    return out;
}

Eigen::MatrixXd OrdinaryKriging::system(const std::vector<size_t>& idx) const {
    const auto m = static_cast<Eigen::Index>(idx.size());
    Eigen::MatrixXd K = Eigen::MatrixXd::Constant(m + 1, m + 1, 1.0);
    for (Eigen::Index i = 0; i < m; ++i) {
        const size_t a = idx[static_cast<size_t>(i)];
        K(i, i) = level * (1.0 + 1e-10);
        for (Eigen::Index j = i + 1; j < m; ++j) {
            const size_t b = idx[static_cast<size_t>(j)];
            K(i, j) = K(j, i) = covariance(std::hypot(x[a] - x[b], y[a] - y[b]));
        }
    }
    K(m, m) = 0.0;
    // The unbiasedness row is scaled with the sill, so the conditioning does not depend on the units of Z
    K.row(m).head(m) *= level;
    K.col(m).head(m) *= level;
    return K;
}

void OrdinaryKriging::fit() {
    if (local()) return;
    std::vector<size_t> all(x.size());
    std::iota(all.begin(), all.end(), size_t{0});
    lu.compute(system(all));
}

std::pair<double, double> OrdinaryKriging::solve_at(double px, double py, const std::vector<size_t>& idx,
                                                    const Eigen::PartialPivLU<Eigen::MatrixXd>& sys) const {
    const auto m = static_cast<Eigen::Index>(idx.size());
    Eigen::VectorXd k0(m + 1);
    for (Eigen::Index i = 0; i < m; ++i) {
        k0(i) = covariance(std::hypot(x[idx[static_cast<size_t>(i)]] - px, y[idx[static_cast<size_t>(i)]] - py));
    }
    k0(m) = level;
    const Eigen::VectorXd w = sys.solve(k0);
    double est = 0.0;
    for (Eigen::Index i = 0; i < m; ++i) est += w(i) * z[idx[static_cast<size_t>(i)]];
    return {est, std::max(0.0, level - w.dot(k0))};
}

std::pair<double, double> OrdinaryKriging::predict(double px, double py, size_t skip) const {
    std::vector<size_t> idx(x.size());
    std::iota(idx.begin(), idx.end(), size_t{0});
    if (!local()) return solve_at(px, py, idx, lu);
    if (skip < idx.size()) idx.erase(idx.begin() + static_cast<std::ptrdiff_t>(skip));
    const auto dist2 = [&](size_t i) { return (x[i] - px) * (x[i] - px) + (y[i] - py) * (y[i] - py); };
    const auto closer = [&](size_t a, size_t b) {
        const double da = dist2(a), db = dist2(b);
        return da != db ? da < db : a < b;
    };
    const size_t most = std::min(max_points, idx.size());
    std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(most - 1), idx.end(), closer);
    idx.resize(most);
    if (std::isfinite(max_radius)) {
        std::sort(idx.begin(), idx.end(), closer);
        size_t inside = 0;
        while (inside < idx.size() && dist2(idx[inside]) <= max_radius * max_radius) ++inside;
        idx.resize(std::min(most, std::max(inside, min_points)));
    }
    return solve_at(px, py, idx, Eigen::PartialPivLU<Eigen::MatrixXd>(system(idx)));
}

std::vector<double> OrdinaryKriging::loocv_errors(const st::core::JobContext& job) const {
    const size_t n = x.size();
    std::vector<double> errs(n, kNaN);
    if (!local()) {
        const auto m = static_cast<Eigen::Index>(n);
        const Eigen::MatrixXd Kinv = lu.inverse();
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(m + 1);
        for (Eigen::Index i = 0; i < m; ++i) rhs(i) = z[static_cast<size_t>(i)];
        const Eigen::VectorXd alpha = Kinv * rhs;
        for (Eigen::Index i = 0; i < m; ++i) errs[static_cast<size_t>(i)] = alpha(i) / Kinv(i, i);
        return errs;
    }
    for (size_t i = 0; i < n; i += (n + 4999) / 5000) {
        if (i % 64 == 0) job.throw_if_cancelled();
        errs[i] = z[i] - predict(x[i], y[i], i).first;
    }
    return errs;
}

size_t merge_same_locations(std::vector<double>& x, std::vector<double>& y, std::vector<double>& z) {
    std::map<std::pair<double, double>, std::pair<double, double>> sites;  // location -> sum of z, count
    for (size_t i = 0; i < x.size(); ++i) {
        auto& site = sites[{x[i], y[i]}];
        site.first += z[i];
        site.second += 1.0;
    }
    const size_t merged = x.size() - sites.size();
    if (merged == 0) return 0;
    x.clear();
    y.clear();
    z.clear();
    for (const auto& [loc, sum] : sites) {
        x.push_back(loc.first);
        y.push_back(loc.second);
        z.push_back(sum.first / sum.second);
    }
    return merged;
}

bool KrigingRegion::contains(double px, double py) const {
    if (x.empty()) return true;
    bool inside = false;
    for (size_t i = 0, j = x.size() - 1; i < x.size(); j = i++) {
        const double cross = (x[j] - x[i]) * (py - y[i]) - (y[j] - y[i]) * (px - x[i]);
        const double tol = 1e-12 * (std::abs(x[j] - x[i]) + std::abs(y[j] - y[i])) * (std::abs(px - x[i]) + std::abs(py - y[i]));
        if (std::abs(cross) <= tol && px >= std::min(x[i], x[j]) && px <= std::max(x[i], x[j]) && py >= std::min(y[i], y[j]) &&
            py <= std::max(y[i], y[j])) {
            return true;
        }
        if ((y[i] > py) != (y[j] > py) && px < (x[j] - x[i]) * (py - y[i]) / (y[j] - y[i]) + x[i]) inside = !inside;
    }
    return inside;
}

st::core::Result<KrigingRegion> make_kriging_region(const std::vector<double>& x, const std::vector<double>& y) {
    const auto invalid = [](std::string text) { return st::core::make_error(st::core::ErrorCode::InvalidArgument, std::move(text)); };
    KrigingRegion region;
    for (size_t r = 0; r < std::max(x.size(), y.size()); ++r) {
        const bool has_x = r < x.size() && st::core::is_finite_data(x[r]), has_y = r < y.size() && st::core::is_finite_data(y[r]);
        if (has_x != has_y) return invalid("Boundary, row " + std::to_string(r + 1) + ": only one of the two coordinates is given");
        if (!has_x) continue;
        region.x.push_back(x[r]);
        region.y.push_back(y[r]);
    }
    if (region.x.size() > 1 && region.x.front() == region.x.back() && region.y.front() == region.y.back()) {
        region.x.pop_back();
        region.y.pop_back();
    } else {
        region.was_open = true;
    }
    double area = 0.0;
    for (size_t i = 0, j = region.x.size() - 1; i < region.x.size(); j = i++) {
        area += (region.x[j] - region.x[0]) * (region.y[i] - region.y[0]) - (region.x[i] - region.x[0]) * (region.y[j] - region.y[0]);
    }
    if (region.x.size() < 3 || area == 0.0) return invalid("The boundary needs at least three points that enclose an area");
    return region;
}

}  // namespace st::math
