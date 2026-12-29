#include "st/math/nonparametric.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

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

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

TestResult not_computable(const char* name) {
    TestResult r;
    r.name = name;
    r.statistic = kNaN;
    r.p_value = kNaN;
    return r;
}

// Sum of t^3 - t over the groups of tied values.
double tie_sum(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    double sum = 0.0;
    for (std::size_t i = 0; i < v.size();) {
        std::size_t j = i + 1;
        while (j < v.size() && v[j] == v[i]) ++j;
        const double t = static_cast<double>(j - i);
        sum += t * t * t - t;
        i = j;
    }
    return sum;
}

// Combines the two tail probabilities P(S <= s) and P(S >= s).
double tail_p(double lower, double upper, Alternative alternative) {
    switch (alternative) {
        case Alternative::Less:    return std::min(1.0, lower);
        case Alternative::Greater: return std::min(1.0, upper);
        case Alternative::TwoSided: break;
    }
    return std::min(1.0, 2.0 * std::min(lower, upper));
}

// Normal approximation with a continuity correction of 0.5.
void apply_normal(TestResult& r, double mean, double sd, Alternative alternative) {
    const double d = r.statistic - mean;
    const double lower = normal_cdf((d + 0.5) / sd);
    const double upper = normal_sf((d - 0.5) / sd);
    r.p_value = tail_p(lower, upper, alternative);
    const double shift = (alternative == Alternative::TwoSided)
        ? (d > 0.0 ? -0.5 : (d < 0.0 ? 0.5 : 0.0))
        : (alternative == Alternative::Greater ? -0.5 : 0.5);
    r.z_score = (d + shift) / sd;
}

// Exact p from the null counts of an integer statistic s = 0..counts.size()-1.
void apply_exact(TestResult& r, const std::vector<double>& counts, Alternative alternative) {
    const auto s = static_cast<std::size_t>(std::llround(r.statistic));
    const double total = std::accumulate(counts.begin(), counts.end(), 0.0);
    const auto at = counts.begin() + static_cast<std::ptrdiff_t>(s);
    r.p_value = tail_p(std::accumulate(counts.begin(), at + 1, 0.0) / total,
                       std::accumulate(at, counts.end(), 0.0) / total, alternative);
    r.exact = true;
}

}  // namespace

TestResult sign_test(const std::vector<double>& x, double mu0, Alternative alternative) {
    TestResult r;
    r.name = "Sign Test";
    size_t pos = 0, neg = 0;
    for (double v : x) {
        if (!st::core::is_finite_data(v)) continue;
        if (v > mu0) ++pos;
        else if (v < mu0) ++neg;
    }
    if (pos + neg == 0) return not_computable("Sign Test");
    const double n = static_cast<double>(pos + neg);
    r.statistic = static_cast<double>(pos);
    // P(S >= pos) = P(S <= neg) by symmetry.
    r.p_value = tail_p(binomial_cdf(static_cast<double>(pos), n, 0.5),
                       binomial_cdf(static_cast<double>(neg), n, 0.5), alternative);
    r.exact = true;
    return r;
}

TestResult wilcoxon_signed_rank(const std::vector<double>& x, double mu0, Alternative alternative) {
    constexpr const char* kName = "Wilcoxon Signed-Rank Test";
    TestResult r;
    r.name = kName;
    std::vector<double> diffs, absd;
    bool zeros = false;
    // Differences that are equal on paper (98.7 - 98.6 and 98.5 - 98.6) differ by rounding.
    double magnitude = std::abs(mu0);
    for (double v : x) if (st::core::is_finite_data(v)) magnitude = std::max(magnitude, std::abs(v));
    const double tol = 1e-12 * magnitude;
    for (double v : x) {
        if (!st::core::is_finite_data(v)) continue;
        const double d = v - mu0;
        if (std::abs(d) > tol) {
            diffs.push_back(d);
            absd.push_back(std::abs(d));
        } else {
            zeros = true;
        }
    }
    const size_t n = diffs.size();
    if (n == 0) return not_computable(kName);
    std::vector<double*> by_size(n);
    for (size_t i = 0; i < n; ++i) by_size[i] = &absd[i];
    std::sort(by_size.begin(), by_size.end(), [](const double* a, const double* b) { return *a < *b; });
    for (size_t i = 1; i < n; ++i) {
        if (*by_size[i] - *by_size[i - 1] <= tol) *by_size[i] = *by_size[i - 1];
    }
    const auto ranks = compute_ranks(absd);
    for (size_t i = 0; i < n; ++i) {
        if (diffs[i] > 0.0) r.statistic += ranks[i];
    }
    const double nd = static_cast<double>(n);
    const double ties = tie_sum(absd);
    if (n <= 50 && ties == 0.0 && !zeros) {
        // Number of subsets of {1..n} with each possible rank sum.
        std::vector<double> counts(n * (n + 1) / 2 + 1, 0.0);
        counts[0] = 1.0;
        for (size_t k = 1; k <= n; ++k) {
            for (size_t s = counts.size(); s-- > k;) counts[s] += counts[s - k];
        }
        apply_exact(r, counts, alternative);
        return r;
    }
    const double var = nd * (nd + 1.0) * (2.0 * nd + 1.0) / 24.0 - ties / 48.0;
    apply_normal(r, nd * (nd + 1.0) / 4.0, std::sqrt(var), alternative);
    return r;
}

TestResult mann_whitney_u(const std::vector<double>& x, const std::vector<double>& y,
                          Alternative alternative) {
    constexpr const char* kName = "Mann-Whitney (Wilcoxon) W Test";
    TestResult r;
    r.name = kName;
    std::vector<double> combined;
    size_t n1 = 0, n2 = 0;
    for (double v : x) if (st::core::is_finite_data(v)) { combined.push_back(v); ++n1; }
    for (double v : y) if (st::core::is_finite_data(v)) { combined.push_back(v); ++n2; }
    if (n1 == 0 || n2 == 0) return not_computable(kName);
    const auto ranks = compute_ranks(combined);
    double r1 = 0.0;
    for (size_t i = 0; i < n1; ++i) r1 += ranks[i];
    const double n1d = static_cast<double>(n1);
    const double n2d = static_cast<double>(n2);
    const double nd = n1d + n2d;
    r.statistic = r1 - n1d * (n1d + 1.0) * 0.5;
    const double ties = tie_sum(combined);
    const size_t small = std::min(n1, n2);
    const size_t large = std::max(n1, n2);
    if (ties == 0.0 && small <= 8 && large <= 5000) {
        // Coefficients of the Gaussian binomial [n1+n2 choose small]: the null counts of U.
        const size_t len = small * large + 1;
        std::vector<double> counts(len, 0.0);
        counts[0] = 1.0;
        for (size_t i = 1; i <= small; ++i) {
            for (size_t s = len; s-- > large + i;) counts[s] -= counts[s - (large + i)];
            for (size_t s = i; s < len; ++s) counts[s] += counts[s - i];
        }
        apply_exact(r, counts, alternative);
        return r;
    }
    const double var = n1d * n2d / 12.0 * ((nd + 1.0) - ties / (nd * (nd - 1.0)));
    if (!(var > 0.0)) return not_computable(kName);
    apply_normal(r, n1d * n2d * 0.5, std::sqrt(var), alternative);
    return r;
}

TestResult kruskal_wallis(const std::vector<std::vector<double>>& groups) {
    constexpr const char* kName = "Kruskal-Wallis Test";
    TestResult r;
    r.name = kName;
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
    if (k < 2 || n <= k) return not_computable(kName);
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
    const double correction = 1.0 - tie_sum(combined) / (nd * nd * nd - nd);
    if (!(correction > 0.0)) return not_computable(kName);
    r.statistic = std::max(0.0, h / correction);
    r.df = static_cast<double>(k - 1);
    r.p_value = chi2_sf(r.statistic, r.df);
    return r;
}

TestResult friedman_test(const std::vector<std::vector<double>>& blocks) {
    constexpr const char* kName = "Friedman Test";
    TestResult r;
    r.name = kName;
    if (blocks.empty() || blocks.front().size() < 2) return not_computable(kName);
    const size_t k = blocks.front().size();
    std::vector<double> rsums(k, 0.0);
    double ties = 0.0;
    double bd = 0.0;
    for (const auto& row : blocks) {
        if (row.size() != k ||
            !std::all_of(row.begin(), row.end(), [](double v) { return st::core::is_finite_data(v); })) {
            continue;
        }
        const auto rk = compute_ranks(row);
        for (size_t j = 0; j < k; ++j) rsums[j] += rk[j];
        ties += tie_sum(row);
        bd += 1.0;
    }
    if (bd == 0.0) return not_computable(kName);
    const double kd = static_cast<double>(k);
    double sum_sq = 0.0;
    for (double rs : rsums) sum_sq += rs * rs;
    const double q = (12.0 / (bd * kd * (kd + 1.0))) * sum_sq - 3.0 * bd * (kd + 1.0);
    const double correction = 1.0 - ties / (bd * kd * (kd * kd - 1.0));
    if (!(correction > 0.0)) return not_computable(kName);
    r.statistic = std::max(0.0, q / correction);
    r.df = kd - 1.0;
    r.p_value = chi2_sf(r.statistic, r.df);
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

namespace {
// Sorts v and returns the number of exchanges a bubble sort would need.
long long count_inversions(std::vector<double>& v) {
    std::vector<double> buf(v.size());
    long long inversions = 0;
    for (size_t width = 1; width < v.size(); width *= 2) {
        for (size_t lo = 0; lo < v.size(); lo += 2 * width) {
            const size_t mid = std::min(lo + width, v.size());
            const size_t hi = std::min(lo + 2 * width, v.size());
            size_t a = lo, b = mid, k = lo;
            while (a < mid && b < hi) {
                if (v[b] < v[a]) {
                    inversions += static_cast<long long>(mid - a);
                    buf[k++] = v[b++];
                } else {
                    buf[k++] = v[a++];
                }
            }
            while (a < mid) buf[k++] = v[a++];
            while (b < hi) buf[k++] = v[b++];
        }
        v.swap(buf);
    }
    return inversions;
}

// Sums over groups of t tied values (v sorted): t(t-1)/2, t(t-1)(t-2), t(t-1)(2t+5).
struct TieSums { double pairs{0.0}, triples{0.0}, var{0.0}; };
TieSums kendall_ties(const std::vector<double>& v) {
    TieSums out;
    for (size_t i = 0; i < v.size();) {
        size_t j = i + 1;
        while (j < v.size() && v[j] == v[i]) ++j;
        const double t = static_cast<double>(j - i);
        out.pairs += t * (t - 1.0) / 2.0;
        out.triples += t * (t - 1.0) * (t - 2.0);
        out.var += t * (t - 1.0) * (2.0 * t + 5.0);
        i = j;
    }
    return out;
}
}  // namespace

double kendall_tau(const std::vector<double>& x, const std::vector<double>& y) {
    return kendall_tau_test(x, y).statistic;
}

TestResult kendall_tau_test(const std::vector<double>& x, const std::vector<double>& y,
                            Alternative alternative) {
    constexpr const char* kName = "Kendall Rank Correlation";
    std::vector<std::pair<double, double>> pts;
    for (size_t i = 0; i < std::min(x.size(), y.size()); ++i) {
        if (st::core::is_finite_data(x[i]) && st::core::is_finite_data(y[i])) pts.emplace_back(x[i], y[i]);
    }
    const size_t n = pts.size();
    if (n < 2) return not_computable(kName);
    // Knight (1966): order by x then y; discordant pairs are the inversions left in y.
    std::sort(pts.begin(), pts.end());
    double joint = 0.0;
    for (size_t i = 0; i < n;) {
        size_t j = i + 1;
        while (j < n && pts[j] == pts[i]) ++j;
        const double t = static_cast<double>(j - i);
        joint += t * (t - 1.0) / 2.0;
        i = j;
    }
    std::vector<double> xs(n), ys(n);
    for (size_t i = 0; i < n; ++i) {
        xs[i] = pts[i].first;
        ys[i] = pts[i].second;
    }
    const double discordant = static_cast<double>(count_inversions(ys));
    const TieSums tx = kendall_ties(xs);
    const TieSums ty = kendall_ties(ys);
    const double nd = static_cast<double>(n);
    const double total = nd * (nd - 1.0) / 2.0;
    if (!(total > tx.pairs) || !(total > ty.pairs)) return not_computable(kName);
    const double s = total - tx.pairs - ty.pairs + joint - 2.0 * discordant;
    TestResult r;
    r.name = kName;
    r.statistic = std::clamp(s / std::sqrt(total - tx.pairs) / std::sqrt(total - ty.pairs), -1.0, 1.0);

    if (n <= 33 && tx.pairs == 0.0 && ty.pairs == 0.0) {
        // Permutations of n items by number of concordant pairs.
        std::vector<double> counts{1.0};
        for (size_t m = 2; m <= n; ++m) {
            std::vector<double> next(counts.size() + m - 1, 0.0);
            for (size_t i = 0; i < counts.size(); ++i) {
                for (size_t k = 0; k < m; ++k) next[i + k] += counts[i];
            }
            counts = std::move(next);
        }
        const double tau = r.statistic;
        r.statistic = total - discordant;
        apply_exact(r, counts, alternative);
        r.statistic = tau;
        return r;
    }
    double var = (nd * (nd - 1.0) * (2.0 * nd + 5.0) - tx.var - ty.var) / 18.0 +
                 (2.0 * tx.pairs) * (2.0 * ty.pairs) / (2.0 * nd * (nd - 1.0));
    if (n > 2) var += tx.triples * ty.triples / (9.0 * nd * (nd - 1.0) * (nd - 2.0));
    if (!(var > 0.0)) {
        r.p_value = kNaN;
        return r;
    }
    r.z_score = s / std::sqrt(var);
    r.p_value = tail_p(normal_cdf(r.z_score), normal_sf(r.z_score), alternative);
    return r;
}

}  // namespace st::math
