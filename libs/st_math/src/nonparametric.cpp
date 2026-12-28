#include "st/math/nonparametric.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace st::math {

std::vector<double> compute_ranks(const std::vector<double>& x) {
    const std::size_t n = x.size();
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return x[a] < x[b]; });
    std::vector<double> ranks(n, 0.0);
    std::size_t i = 0;
    while (i < n) {
        std::size_t j = i + 1;
        while (j < n && x[idx[j]] == x[idx[i]]) ++j;
        const double avg_rank = 0.5 * static_cast<double>(i + 1 + j);
        for (std::size_t k = i; k < j; ++k) ranks[idx[k]] = avg_rank;
        i = j;
    }
    return ranks;
}

TestResult sign_test(const std::vector<double>& x, double mu0) {
    TestResult r;
    r.name = "Sign Test";
    size_t pos = 0, neg = 0;
    for (double v : x) {
        if (!st::core::is_finite_data(v)) continue;
        if (v > mu0) ++pos;
        else if (v < mu0) ++neg;
    }
    const size_t n = pos + neg;
    r.statistic = static_cast<double>(pos);
    if (n == 0) {
        r.p_value = 1.0;
        return r;
    }
    const double kmin = static_cast<double>(std::min(pos, neg));
    r.p_value = std::min(1.0, 2.0 * binomial_cdf(kmin, static_cast<double>(n), 0.5));
    return r;
}

TestResult wilcoxon_signed_rank(const std::vector<double>& x, double mu0) {
    TestResult r;
    r.name = "Wilcoxon Signed-Rank Test";
    std::vector<double> diffs, absd;
    for (double v : x) {
        if (!st::core::is_finite_data(v)) continue;
        const double d = v - mu0;
        if (d != 0.0) {
            diffs.push_back(d);
            absd.push_back(std::abs(d));
        }
    }
    const size_t n = diffs.size();
    if (n == 0) return r;
    const auto ranks = compute_ranks(absd);
    double w_pos = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (diffs[i] > 0.0) w_pos += ranks[i];
    }
    const double nd = static_cast<double>(n);
    const double mean = nd * (nd + 1.0) / 4.0;
    const double sd = std::sqrt(nd * (nd + 1.0) * (2.0 * nd + 1.0) / 24.0);
    const double z = (sd > 0.0) ? (w_pos - mean) / sd : 0.0;
    r.statistic = w_pos;
    r.p_value = 2.0 * (1.0 - normal_cdf(std::abs(z)));
    return r;
}

TestResult mann_whitney_u(const std::vector<double>& x, const std::vector<double>& y) {
    TestResult r;
    r.name = "Mann-Whitney (Wilcoxon) W Test";
    std::vector<double> combined;
    size_t n1 = 0, n2 = 0;
    for (double v : x) if (st::core::is_finite_data(v)) { combined.push_back(v); ++n1; }
    for (double v : y) if (st::core::is_finite_data(v)) { combined.push_back(v); ++n2; }
    if (n1 == 0 || n2 == 0) return r;
    const auto ranks = compute_ranks(combined);
    double r1 = 0.0;
    for (size_t i = 0; i < n1; ++i) r1 += ranks[i];
    const double n1d = static_cast<double>(n1);
    const double n2d = static_cast<double>(n2);
    const double u1 = r1 - n1d * (n1d + 1.0) * 0.5;
    const double mean = n1d * n2d * 0.5;
    const double sd = std::sqrt(n1d * n2d * (n1d + n2d + 1.0) / 12.0);
    const double z = (sd > 0.0) ? (u1 - mean) / sd : 0.0;
    r.statistic = u1;
    r.p_value = 2.0 * (1.0 - normal_cdf(std::abs(z)));
    return r;
}

TestResult kruskal_wallis(const std::vector<std::vector<double>>& groups) {
    TestResult r;
    r.name = "Kruskal-Wallis Test";
    std::vector<double> combined;
    std::vector<size_t> sizes;
    for (const auto& g : groups) {
        size_t cnt = 0;
        for (double v : g) {
            if (st::core::is_finite_data(v)) {
                combined.push_back(v);
                ++cnt;
            }
        }
        if (cnt > 0) sizes.push_back(cnt);
    }
    const size_t k = sizes.size();
    const size_t n = combined.size();
    if (k < 2 || n <= k) return r;
    const auto ranks = compute_ranks(combined);
    double h = 0.0;
    size_t offset = 0;
    const double nd = static_cast<double>(n);
    for (size_t sz : sizes) {
        double rsum = 0.0;
        for (size_t i = 0; i < sz; ++i) rsum += ranks[offset + i];
        offset += sz;
        h += (rsum * rsum) / static_cast<double>(sz);
    }
    h = (12.0 / (nd * (nd + 1.0))) * h - 3.0 * (nd + 1.0);
    r.statistic = std::max(0.0, h);
    r.df = static_cast<double>(k - 1);
    r.p_value = 1.0 - chi2_cdf(r.statistic, r.df);
    return r;
}

TestResult friedman_test(const std::vector<std::vector<double>>& blocks) {
    TestResult r;
    r.name = "Friedman Test";
    if (blocks.empty() || blocks.front().size() < 2) return r;
    const size_t b = blocks.size();
    const size_t k = blocks.front().size();
    std::vector<double> rsums(k, 0.0);
    for (const auto& row : blocks) {
        if (row.size() != k) continue;
        const auto rk = compute_ranks(row);
        for (size_t j = 0; j < k; ++j) rsums[j] += rk[j];
    }
    const double bd = static_cast<double>(b);
    const double kd = static_cast<double>(k);
    double sum_sq = 0.0;
    for (double rs : rsums) sum_sq += rs * rs;
    const double q = (12.0 / (bd * kd * (kd + 1.0))) * sum_sq - 3.0 * bd * (kd + 1.0);
    r.statistic = std::max(0.0, q);
    r.df = kd - 1.0;
    r.p_value = 1.0 - chi2_cdf(r.statistic, r.df);
    return r;
}

double spearman_rho(const std::vector<double>& x, const std::vector<double>& y) {
    const size_t n = std::min(x.size(), y.size());
    std::vector<double> cx, cy;
    for (size_t i = 0; i < n; ++i) {
        if (st::core::is_finite_data(x[i]) && st::core::is_finite_data(y[i])) {
            cx.push_back(x[i]);
            cy.push_back(y[i]);
        }
    }
    if (cx.size() < 2) return std::numeric_limits<double>::quiet_NaN();
    return correlation_pearson(compute_ranks(cx), compute_ranks(cy));
}

double kendall_tau(const std::vector<double>& x, const std::vector<double>& y) {
    const size_t n = std::min(x.size(), y.size());
    std::vector<double> cx, cy;
    for (size_t i = 0; i < n; ++i) {
        if (st::core::is_finite_data(x[i]) && st::core::is_finite_data(y[i])) {
            cx.push_back(x[i]);
            cy.push_back(y[i]);
        }
    }
    const size_t m = cx.size();
    if (m < 2) return std::numeric_limits<double>::quiet_NaN();
    long long conc = 0, disc = 0;
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = i + 1; j < m; ++j) {
            const double dx = cx[i] - cx[j];
            const double dy = cy[i] - cy[j];
            const double prod = dx * dy;
            if (prod > 0.0) ++conc;
            else if (prod < 0.0) ++disc;
        }
    }
    const double total = static_cast<double>(m * (m - 1)) * 0.5;
    return static_cast<double>(conc - disc) / total;
}

}  // namespace st::math
