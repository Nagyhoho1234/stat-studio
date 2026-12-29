// =============================================================================
//  describe_association.cpp — association measures and ordinal tests for r x c tables
//  Formulas (25)-(53) of "Contingency Tables.md".
// =============================================================================

#include "describe_association.hpp"

#include "describe_helpers.hpp"

#include <algorithm>
#include <cmath>

namespace st::proc::detail {

namespace {

using Eigen::Index;
using st::math::DistKind;

double ratio(double num, double den) { return den > 0.0 ? num / den : kUndefined; }

double normal_two_sided(double z) { return 2.0 * dist_sf(DistKind::Normal, std::abs(z), {0.0, 1.0}); }

double entropy(const Eigen::VectorXd& totals, double n) {
    double h = 0.0;
    for (const double t : totals) {
        if (t > 0.0) h -= t / n * std::log(t / n);
    }
    return h;
}

// sqrt(1 - SSW / SST) for scores that vary over the rows of `counts`, grouped by its columns.
double eta_by_column(const Eigen::MatrixXd& counts, const Eigen::VectorXd& scores) {
    const Eigen::VectorXd totals = counts.rowwise().sum();
    const double n = totals.sum();
    const double mean = totals.dot(scores) / n;
    const double sst = totals.dot((scores.array() - mean).square().matrix());
    double ssb = 0.0;
    for (Index j = 0; j < counts.cols(); ++j) {
        const double nj = counts.col(j).sum();
        if (nj <= 0.0) continue;
        const double d = counts.col(j).dot(scores) / nj - mean;
        ssb += nj * d * d;
    }
    return std::sqrt(std::clamp(ratio(ssb, sst), 0.0, 1.0));
}

}  // namespace

AssociationResult compute_association(const Eigen::MatrixXd& counts, const std::vector<double>& row_scores,
                                      const std::vector<double>& col_scores) {
    AssociationResult res;
    const Index r = counts.rows();
    const Index c = counts.cols();
    const Eigen::VectorXd rt = counts.rowwise().sum();
    const Eigen::VectorXd ct = counts.colwise().sum();
    const double n = rt.sum();
    if (r < 2 || c < 2 || !(n > 0.0)) return res;

    double joint = 0.0;  // joint entropy
    double g2 = 0.0;
    for (Index i = 0; i < r; ++i) {
        for (Index j = 0; j < c; ++j) {
            const double o = counts(i, j);
            if (o <= 0.0) continue;
            joint -= o / n * std::log(o / n);
            g2 += 2.0 * o * std::log(o / rt(i) * (n / ct(j)));
        }
    }
    res.lr_chi2 = std::max(0.0, g2);
    res.lr_p_value = dist_sf(DistKind::ChiSquared, res.lr_chi2, {static_cast<double>((r - 1) * (c - 1))});

    const double max_r = rt.maxCoeff();
    const double max_c = ct.maxCoeff();
    const double by_col = counts.colwise().maxCoeff().sum();
    const double by_row = counts.rowwise().maxCoeff().sum();
    res.lambda = {ratio(by_col + by_row - max_r - max_c, 2.0 * n - max_r - max_c), ratio(by_col - max_r, n - max_r),
                  ratio(by_row - max_c, n - max_c)};

    const double hx = entropy(rt, n);
    const double hy = entropy(ct, n);
    const double shared = std::max(0.0, hx + hy - joint);
    res.uncertainty = {ratio(2.0 * shared, hx + hy), ratio(shared, hx), ratio(shared, hy)};

    // Concordant minus discordant and total untied pairs, from running sums over the rows above.
    double concordant = 0.0;
    double discordant = 0.0;
    Eigen::VectorXd above = Eigen::VectorXd::Zero(c);
    for (Index i = 0; i < r; ++i) {
        const double all = above.sum();
        double left = 0.0;
        for (Index j = 0; j < c; ++j) {
            concordant += counts(i, j) * left;
            discordant += counts(i, j) * std::max(0.0, all - left - above(j));
            left += above(j);
        }
        above += counts.row(i).transpose();
    }
    const double s = concordant - discordant;
    const double wr = n * n - rt.squaredNorm();  // twice the number of pairs not tied on rows
    const double wc = n * n - ct.squaredNorm();
    res.somers_d = {ratio(4.0 * s, wr + wc), ratio(2.0 * s, wc), ratio(2.0 * s, wr)};
    res.gamma = ratio(s, concordant + discordant);
    res.tau_b = ratio(2.0 * s, std::sqrt(wr) * std::sqrt(wc));
    const double m = static_cast<double>(std::min(r, c));
    res.tau_c = 2.0 * m * s / ((m - 1.0) * n * n);
    if (n > 10.0) {
        const auto sum = [](const Eigen::VectorXd& t, auto f) {
            double total = 0.0;
            for (const double v : t) total += (v * v - v) * f(v);
            return total;
        };
        const auto a = [](double v) { return 2.0 * v + 5.0; };
        const auto b = [](double v) { return v - 2.0; };
        const auto one = [](double) { return 1.0; };
        const double nn = n * n - n;
        const double var = (nn * (2.0 * n + 5.0) - sum(ct, a) - sum(rt, a)) / 18.0 +
                           sum(ct, b) * sum(rt, b) / (9.0 * nn * (n - 2.0)) + sum(ct, one) * sum(rt, one) / (2.0 * nn);
        if (var > 0.0) res.tau_b_p_value = normal_two_sided(s / std::sqrt(var));
    }

    const Eigen::VectorXd u = Eigen::Map<const Eigen::VectorXd>(row_scores.data(), r);
    const Eigen::VectorXd v = Eigen::Map<const Eigen::VectorXd>(col_scores.data(), c);
    res.eta.rows_dependent = eta_by_column(counts, u);
    res.eta.cols_dependent = eta_by_column(counts.transpose(), v);
    const Eigen::VectorXd du = (u.array() - rt.dot(u) / n).matrix();
    const Eigen::VectorXd dv = (v.array() - ct.dot(v) / n).matrix();
    const double suu = rt.dot(du.cwiseAbs2());
    const double svv = ct.dot(dv.cwiseAbs2());
    if (suu > 0.0 && svv > 0.0) {
        const double rr = std::clamp(du.dot(counts * dv) / (std::sqrt(suu) * std::sqrt(svv)), -1.0, 1.0);
        res.pearson_r = rr;
        if (n > 2.0 && 1.0 - std::abs(rr) > 1e-14) {
            res.pearson_p_value = st::math::t_two_sided_p(rr * std::sqrt((n - 2.0) / ((1.0 - rr) * (1.0 + rr))), n - 2.0);
        }
        if (n > 1.0) {
            res.trend_m2 = (n - 1.0) * rr * rr;
            res.trend_p_value = dist_sf(DistKind::ChiSquared, res.trend_m2, {1.0});
        }
    }

    // Ranks of the row categories: every observation in a row is tied.
    Eigen::VectorXd ranks(r);
    double before = 0.0;
    double ties = 0.0;
    for (Index i = 0; i < r; ++i) {
        ranks(i) = before + 0.5 * (rt(i) + 1.0);
        before += rt(i);
        ties += rt(i) * (rt(i) * rt(i) - 1.0);
    }
    const Eigen::VectorXd rank_sums = counts.transpose() * ranks;
    for (Index j = 0; j < c; ++j) {
        res.col_totals.push_back(ct(j));
        res.mean_ranks.push_back(ratio(rank_sums(j), ct(j)));
    }
    if (c == 2) {
        const double n1 = ct(0), n2 = ct(1);
        const double u1 = rank_sums(0) - 0.5 * n1 * (n1 + 1.0);
        res.rank_statistic = std::max(u1, n1 * n2 - u1);
        const double var = n1 * n2 / 12.0 * (n + 1.0 - ties / (n * (n - 1.0)));
        if (n > 1.0 && var > 0.0) {
            res.rank_p_value = normal_two_sided(std::max(0.0, res.rank_statistic - 0.5 * n1 * n2 - 0.5) / std::sqrt(var));
        }
    } else {
        double h = 0.0;
        for (Index j = 0; j < c; ++j) {
            const double d = res.mean_ranks[static_cast<std::size_t>(j)] - 0.5 * (n + 1.0);
            h += ct(j) * d * d;
        }
        const double correction = 1.0 - ties / (n * n * n - n);
        if (n > 1.0 && correction > 0.0) {
            res.rank_statistic = 12.0 / (n * (n + 1.0)) * h / correction;
            res.rank_p_value = dist_sf(DistKind::ChiSquared, res.rank_statistic, {static_cast<double>(c - 1)});
        }
    }
    return res;
}

namespace {

RatioEstimate with_limits(double estimate, double variance_of_log, double conf) {
    RatioEstimate res{estimate, kUndefined, kUndefined};
    if (std::isfinite(variance_of_log) && estimate > 0.0 && std::isfinite(estimate)) {
        const double half = st::math::normal_quantile(0.5 + 0.5 * conf) * std::sqrt(variance_of_log);
        res.lower = estimate * std::exp(-half);
        res.upper = estimate * std::exp(half);
    }
    return res;
}

}  // namespace

RatioEstimate odds_ratio_2x2(const Eigen::MatrixXd& o, double conf) {
    return with_limits(ratio(o(0, 0) * o(1, 1), o(0, 1) * o(1, 0)), o.cwiseInverse().sum(), conf);
}

RatioEstimate relative_risk_2x2(const Eigen::MatrixXd& o, double conf) {
    const double p1 = ratio(o(0, 0), o.row(0).sum());
    const double p2 = ratio(o(1, 0), o.row(1).sum());
    return with_limits(ratio(p1, p2), (1.0 - p1) / o(0, 0) + (1.0 - p2) / o(1, 0), conf);
}

}  // namespace st::proc::detail
