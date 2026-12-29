#include "st/math/descriptive.hpp"
#include "st/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>

namespace st::math {

std::vector<double> clean_and_sort(const std::vector<double>& data) {
    std::vector<double> out;
    out.reserve(data.size());
    for (double v : data) {
        if (st::core::is_finite_data(v)) out.push_back(v);
    }
    std::sort(out.begin(), out.end());
    return out;
}

bool effectively_constant(const std::vector<double>& data) {
    double lo = std::numeric_limits<double>::infinity();
    double hi = -lo;
    for (double v : data) {
        if (!st::core::is_finite_data(v)) continue;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    if (!(lo < hi)) return true;
    const double eps = std::numeric_limits<double>::epsilon();
    return hi / 2.0 - lo / 2.0 <= 2.0 * eps * std::max(std::abs(lo), std::abs(hi));
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty() || std::isnan(p)) return std::numeric_limits<double>::quiet_NaN();
    const double n = static_cast<double>(sorted.size());
    const double h = n * std::clamp(p, 0.0, 100.0) / 100.0;
    const double nearest = std::round(h);
    const auto at = [&](double rank) {  // 1-based order statistic, clamped to the sample
        return sorted[static_cast<std::size_t>(std::clamp(rank, 1.0, n)) - 1];
    };
    if (std::abs(h - nearest) <= 1e-9 * std::max(1.0, h)) {
        const double a = at(nearest);
        const double b = at(nearest + 1.0);
        return a == b ? a : a / 2.0 + b / 2.0;
    }
    return at(std::floor(h) + 1.0);
}

SummaryStats compute_summary_stats(const std::vector<double>& raw_data,
                                   double trim_fraction,
                                   double winsor_fraction) {
    SummaryStats s;
    const auto sorted = clean_and_sort(raw_data);
    const std::size_t n = sorted.size();
    s.count = n;
    if (n == 0) return s;

    const double nd = static_cast<double>(n);
    s.minimum = sorted.front();
    s.maximum = sorted.back();
    s.range = s.maximum - s.minimum;
    const bool constant = effectively_constant(sorted);
    s.skewness = s.stnd_skewness = s.kurtosis = s.stnd_kurtosis = std::numeric_limits<double>::quiet_NaN();

    double sum = 0.0;
    double sum_sq = 0.0;
    bool all_pos = true;
    double sum_log = 0.0;
    double sum_inv = 0.0;
    for (double v : sorted) {
        sum += v;
        sum_sq += v * v;
        if (v > 0.0) {
            sum_log += std::log(v);
            sum_inv += 1.0 / v;
        } else {
            all_pos = false;
        }
    }
    s.sum = sum;
    s.sum_of_squares = sum_sq;
    if (constant) {
        s.mean = s.minimum;
    } else {
        s.mean = std::isfinite(sum) ? sum / nd : 0.0;
        double correction = 0.0;
        for (double v : sorted) correction += (v - s.mean) / nd;
        s.mean += correction;
    }
    s.median = percentile_sorted(sorted, 50.0);

    // Mode (only if a value occurs strictly more often than all others and > 1)
    std::map<double, std::size_t> counts;
    std::size_t max_cnt = 0;
    for (double v : sorted) {
        const auto c = ++counts[v];
        if (c > max_cnt) max_cnt = c;
    }
    if (max_cnt > 1) {
        int ties = 0;
        double mode_val = 0.0;
        for (const auto& [val, cnt] : counts) {
            if (cnt == max_cnt) {
                ++ties;
                mode_val = val;
            }
        }
        if (ties == 1) s.mode = mode_val;
    }

    if (all_pos) {
        s.geometric_mean = std::exp(sum_log / nd);
        s.harmonic_mean = nd / sum_inv;
        if (n > 1) {
            const double log_mean = sum_log / nd;
            double log_ss = 0.0;
            for (double v : sorted) {
                const double d = std::log(v) - log_mean;
                log_ss += d * d;
            }
            s.geometric_stddev = std::exp(std::sqrt(log_ss / (nd - 1.0)));
        }
    }

    // Trimmed mean
    const double tf = std::clamp(trim_fraction, 0.0, 0.49);
    const auto r = static_cast<std::size_t>(std::floor(tf * nd));
    const double k = 1.0 - (tf * nd - static_cast<double>(r));
    if (n > 2 * r + 2) {
        double tsum = 0.0;
        for (std::size_t i = r + 1; i + r + 1 < n; ++i) tsum += sorted[i];
        tsum += k * (sorted[r] + sorted[n - 1 - r]);
        s.trimmed_mean = tsum / (nd * (1.0 - 2.0 * tf));
    } else {
        s.trimmed_mean = s.median;
    }

    // Winsorized mean & sigma
    const double wf = std::clamp(winsor_fraction, 0.0, 0.49);
    const auto wr = static_cast<std::size_t>(std::floor(wf * nd));
    if (wr < n - wr) {
        std::vector<double> wdata = sorted;
        const double lo_v = sorted[wr];
        const double hi_v = sorted[n - 1 - wr];
        for (std::size_t i = 0; i < wr; ++i) {
            wdata[i] = lo_v;
            wdata[n - 1 - i] = hi_v;
        }
        double wsum = 0.0;
        for (double v : wdata) wsum += v;
        s.winsorized_mean = wsum / nd;
        if (n > 1) {
            double wss = 0.0;
            for (double v : wdata) {
                const double d = v - s.winsorized_mean;
                wss += d * d;
            }
            // sqrt(n * SSw / (h (h - 1))) with h = n - 2g; reproduces the spec's 0.705612.
            const double h = nd - 2.0 * static_cast<double>(wr);
            if (h > 1.0 && !constant) s.winsorized_sigma = std::sqrt(nd * wss / (h * (h - 1.0)));
        }
    } else {
        s.winsorized_mean = s.median;
    }

    // Moments of the deviations divided by the largest one, so that no power over- or underflows.
    double m2 = 0.0, m3 = 0.0, m4 = 0.0, abs_dev = 0.0;
    const double dev_scale =
        constant ? 1.0 : std::max(std::abs(s.maximum - s.mean), std::abs(s.minimum - s.mean));
    for (double v : sorted) {
        if (constant) break;
        const double d = (v - s.mean) / dev_scale;
        const double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
        abs_dev += std::abs(d);
    }
    s.mean_abs_deviation = abs_dev / nd * dev_scale;
    if (n > 1) {
        s.stddev = std::sqrt(m2 / (nd - 1.0)) * dev_scale;
        s.variance = s.stddev * s.stddev;
        s.std_error = s.stddev / std::sqrt(nd);
        if (s.mean > 0.0) {
            s.coeff_of_variation = (s.stddev / s.mean) * 100.0;
        }
    }

    // Gini coefficient (defined when mean > 0)
    if (s.mean > 0.0 && n > 1 && !constant) {
        double weighted = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            weighted += (2.0 * static_cast<double>(i + 1) - nd - 1.0) * sorted[i];
        }
        s.gini = weighted / (nd * (nd - 1.0) * s.mean);
    } else if (s.mean > 0.0 && n > 1) {
        s.gini = 0.0;
    }

    // MAD (median absolute deviation) & biweight midvariance sqrt (Sbi)
    std::vector<double> adivs(n);
    for (std::size_t i = 0; i < n; ++i) adivs[i] = std::abs(sorted[i] - s.median);
    std::sort(adivs.begin(), adivs.end());
    s.mad = percentile_sorted(adivs, 50.0);

    if (s.mad > 0.0 && n > 1) {
        double num = 0.0, den = 0.0;
        for (double v : sorted) {
            const double u = (v - s.median) / (9.0 * s.mad);
            if (std::abs(u) < 1.0) {
                const double u2 = u * u;
                const double t1 = 1.0 - u2;
                num += (v - s.median) * (v - s.median) * t1 * t1 * t1 * t1;
                den += t1 * (1.0 - 5.0 * u2);
            }
        }
        if (std::abs(den) > 1e-15) {
            s.sbi = std::sqrt(nd * num) / std::abs(den);
        }
    }

    // Quantiles
    s.q1 = percentile_sorted(sorted, 25.0);
    s.q3 = percentile_sorted(sorted, 75.0);
    s.iqr = s.q3 - s.q1;
    s.sextile_1_6 = percentile_sorted(sorted, 100.0 / 6.0);
    s.sextile_5_6 = percentile_sorted(sorted, 500.0 / 6.0);
    s.intersextile_range = s.sextile_5_6 - s.sextile_1_6;

    // Skewness & Excess Kurtosis (Statgraphics standardized versions)
    if (n >= 3 && s.stddev > 0.0) {
        const double sd3 = std::pow(m2 / (nd - 1.0), 1.5);
        s.skewness = (nd / ((nd - 1.0) * (nd - 2.0))) * (m3 / sd3);
        s.stnd_skewness = s.skewness / std::sqrt(6.0 / nd);
    }
    if (n >= 4 && s.stddev > 0.0) {
        const double sd4 = (m2 / (nd - 1.0)) * (m2 / (nd - 1.0));
        const double term1 = (nd * (nd + 1.0)) / ((nd - 1.0) * (nd - 2.0) * (nd - 3.0)) * (m4 / sd4);
        const double term2 = 3.0 * (nd - 1.0) * (nd - 1.0) / ((nd - 2.0) * (nd - 3.0));
        s.kurtosis = term1 - term2;
        s.stnd_kurtosis = s.kurtosis / std::sqrt(24.0 / nd);
    }

    return s;
}

double weighted_mean(const std::vector<double>& x, const std::vector<double>& w) {
    double sum_w = 0.0, sum_wx = 0.0;
    const bool use_w = (w.size() == x.size() && !w.empty());
    for (std::size_t i = 0; i < x.size(); ++i) {
        if (!st::core::is_finite_data(x[i])) continue;
        const double wi = use_w ? w[i] : 1.0;
        if (!st::core::is_finite_data(wi) || wi < 0.0) continue;
        sum_w += wi;
        sum_wx += wi * x[i];
    }
    return sum_w > 0.0 ? sum_wx / sum_w : std::numeric_limits<double>::quiet_NaN();
}

double covariance_sample(const std::vector<double>& x, const std::vector<double>& y) {
    const std::size_t n = std::min(x.size(), y.size());
    double sx = 0.0, sy = 0.0;
    std::size_t m = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (st::core::is_finite_data(x[i]) && st::core::is_finite_data(y[i])) {
            sx += x[i];
            sy += y[i];
            ++m;
        }
    }
    if (m < 2) return std::numeric_limits<double>::quiet_NaN();
    const double mx = sx / static_cast<double>(m);
    const double my = sy / static_cast<double>(m);
    double cov = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (st::core::is_finite_data(x[i]) && st::core::is_finite_data(y[i])) {
            cov += (x[i] - mx) * (y[i] - my);
        }
    }
    return cov / static_cast<double>(m - 1);
}

double correlation_pearson(const std::vector<double>& x, const std::vector<double>& y) {
    const std::size_t n = std::min(x.size(), y.size());
    double sx = 0.0, sy = 0.0;
    std::size_t m = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (st::core::is_finite_data(x[i]) && st::core::is_finite_data(y[i])) {
            sx += x[i];
            sy += y[i];
            ++m;
        }
    }
    if (m < 2) return std::numeric_limits<double>::quiet_NaN();
    const double mx = sx / static_cast<double>(m);
    const double my = sy / static_cast<double>(m);
    double sxx = 0.0, syy = 0.0, sxy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (st::core::is_finite_data(x[i]) && st::core::is_finite_data(y[i])) {
            const double dx = x[i] - mx;
            const double dy = y[i] - my;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
    }
    const double denom = std::sqrt(sxx * syy);
    return denom > 0.0 ? std::clamp(sxy / denom, -1.0, 1.0) : 0.0;
}

HistogramResult compute_histogram(const std::vector<double>& raw_data, int nbins) {
    HistogramResult h;
    const auto sorted = clean_and_sort(raw_data);
    if (sorted.empty()) return h;
    const std::size_t n = sorted.size();
    const double mn = sorted.front();
    const double mx = sorted.back();
    if (nbins <= 0) {
        nbins = std::max(1, static_cast<int>(std::ceil(1.0 + 3.322 * std::log10(static_cast<double>(n)))));
    }
    nbins = std::min(nbins, kMaxHistogramBins);
    const double span = (mx > mn) ? (mx - mn) : 1.0;
    // The padding must survive rounding at the magnitude of the data.
    const double magnitude = std::max(std::abs(mn), std::abs(mx));
    const double pad = std::max((mx > mn) ? span * 1e-6 : 0.5, magnitude * 1e-12);
    const double lo = mn - pad;
    const double hi = mx + pad;
    h.bin_width = (hi - lo) / static_cast<double>(nbins);
    h.edges.resize(static_cast<std::size_t>(nbins) + 1);
    h.midpoints.resize(static_cast<std::size_t>(nbins));
    h.counts.assign(static_cast<std::size_t>(nbins), 0);
    h.rel_freq.assign(static_cast<std::size_t>(nbins), 0.0);
    h.cum_freq.assign(static_cast<std::size_t>(nbins), 0.0);
    for (int i = 0; i <= nbins; ++i) {
        h.edges[static_cast<std::size_t>(i)] = lo + h.bin_width * static_cast<double>(i);
    }
    for (int i = 0; i < nbins; ++i) {
        h.midpoints[static_cast<std::size_t>(i)] = lo + h.bin_width * (static_cast<double>(i) + 0.5);
    }
    for (double v : sorted) {
        int idx = static_cast<int>(std::floor((v - lo) / h.bin_width));
        idx = std::clamp(idx, 0, nbins - 1);
        ++h.counts[static_cast<std::size_t>(idx)];
    }
    double cum = 0.0;
    for (int i = 0; i < nbins; ++i) {
        const double rf = static_cast<double>(h.counts[static_cast<std::size_t>(i)]) / static_cast<double>(n);
        cum += rf;
        h.rel_freq[static_cast<std::size_t>(i)] = rf;
        h.cum_freq[static_cast<std::size_t>(i)] = cum;
    }
    return h;
}

KdeResult compute_kde(const std::vector<double>& raw_data, size_t grid_points, double bandwidth) {
    KdeResult r;
    const auto sorted = clean_and_sort(raw_data);
    if (sorted.size() < 2 || grid_points < 2) return r;
    if (!(bandwidth > 0.0) && effectively_constant(sorted)) return r;
    grid_points = std::min<size_t>(grid_points, 10000);
    const auto st = compute_summary_stats(sorted);
    double bw = bandwidth;
    if (!(bw > 0.0)) {
        const double s_eff = (st.iqr > 0.0) ? std::min(st.stddev, st.iqr / 1.34) : st.stddev;
        bw = 0.9 * s_eff * std::pow(static_cast<double>(sorted.size()), -0.2);
    }
    r.bandwidth = bw;
    const double lo = sorted.front() - 3.0 * bw;
    const double hi = sorted.back() + 3.0 * bw;
    const double step = (hi - lo) / static_cast<double>(grid_points - 1);
    const double inv_norm = 1.0 / (static_cast<double>(sorted.size()) * bw * std::sqrt(2.0 * 3.14159265358979323846));
    r.x.resize(grid_points);
    r.density.resize(grid_points, 0.0);
    for (size_t i = 0; i < grid_points; ++i) {
        const double xi = lo + step * static_cast<double>(i);
        r.x[i] = xi;
        double sum = 0.0;
        for (double v : sorted) {
            const double u = (xi - v) / bw;
            sum += std::exp(-0.5 * u * u);
        }
        r.density[i] = sum * inv_norm;
    }
    return r;
}

std::string format_stem_and_leaf(const std::vector<double>& raw_data, bool flag_outliers) {
    const auto sorted = clean_and_sort(raw_data);
    if (sorted.empty()) return "(no data)";
    const std::size_t n = sorted.size();

    // Outside points, by the box-and-whisker fences.
    std::size_t first = 0;
    std::size_t last = n;  // one past the last value in the body
    const double q1 = percentile_sorted(sorted, 25.0);
    const double q3 = percentile_sorted(sorted, 75.0);
    const double iqr = q3 - q1;
    if (flag_outliers && iqr > 0.0 && std::isfinite(iqr)) {
        const double slack = 1e-9 * iqr;  // a value on the fence is not outside
        while (sorted[first] < q1 - 1.5 * iqr - slack) ++first;
        while (sorted[last - 1] > q3 + 1.5 * iqr + slack) --last;
    }
    const double lo = sorted[first];
    const double hi = sorted[last - 1];
    const double magnitude = std::max(std::abs(lo), std::abs(hi));

    // Narrowest row width of 1, 2 or 5 times a power of ten that keeps the display short.
    // Leaves are the digit below the stem: 10, 5 or 2 distinct leaf digits per row.
    int exponent = 0;           // leaf unit = 10^exponent
    int leaves_per_row = 10;
    if (effectively_constant({lo, hi})) {
        exponent = (magnitude > 0.0) ? static_cast<int>(std::floor(std::log10(magnitude))) - 1 : 0;
    } else {
        const double max_rows = std::max(8.0, std::ceil(1.0 + 3.322 * std::log10(static_cast<double>(n))));
        exponent = static_cast<int>(std::floor(std::log10((hi - lo) / max_rows))) - 1;
        const auto fits = [&](int digits) { return (hi - lo) / (digits * std::pow(10.0, exponent)) <= max_rows; };
        for (;; ++exponent) {
            if (fits(2)) { leaves_per_row = 2; break; }
            if (fits(5)) { leaves_per_row = 5; break; }
            if (fits(10)) { leaves_per_row = 10; break; }
        }
    }
    // Stems beyond 15 digits cannot be resolved in double precision.
    if (magnitude > 0.0) exponent = std::max(exponent, static_cast<int>(std::floor(std::log10(magnitude))) - 14);
    const double unit = std::pow(10.0, exponent);

    // Rows are numbered by value; -1 is the "-0" row next to zero.
    struct Row { std::string leaves; std::size_t count{0}; };
    std::map<long long, Row> rows;
    for (std::size_t i = first; i < last; ++i) {
        const double v = sorted[i];
        const auto units = static_cast<long long>(std::floor(std::abs(v) / unit * (1.0 + 1e-14) + 1e-7));
        const bool negative = v < 0.0;
        const long long band = units / leaves_per_row;
        auto& row = rows[negative ? -band - 1 : band];
        row.leaves.push_back(static_cast<char>('0' + units % 10));
        ++row.count;
    }

    const auto number = [](double v) {
        std::ostringstream o;
        o << std::setprecision(10) << v;
        return o.str();
    };
    const auto list = [&](std::size_t a, std::size_t b) {
        constexpr std::size_t kMaxListed = 50;
        std::string text;
        for (std::size_t i = a; i < std::min(b, a + kMaxListed); ++i) text += (text.empty() ? "" : " ") + number(sorted[i]);
        if (b - a > kMaxListed) text += " ... (" + std::to_string(b - a) + " values)";
        return text;
    };
    std::ostringstream oss;
    oss << "Stem-and-leaf display: unit = " << number(unit) << "   1|2 represents " << number(12.0 * unit) << "\n";
    if (first > 0) oss << "         LO|" << list(0, first) << "\n";
    std::size_t below = first;
    for (long long key = rows.begin()->first; key <= rows.rbegin()->first; ++key) {
        const auto it = rows.find(key);
        const Row row = (it != rows.end()) ? it->second : Row{};
        const std::size_t through = below + row.count;
        // The row holding the median (both middle values if n is even) shows its own count.
        const bool median_row = below <= (n - 1) / 2 && through > n / 2;
        const std::string depth = median_row ? "(" + std::to_string(row.count) + ")"
                                             : std::to_string(std::min(through, n - below));
        const long long band = (key < 0) ? -key - 1 : key;
        const std::string stem = (key < 0 ? "-" : "") + std::to_string(band * leaves_per_row / 10);
        oss << std::setw(6) << depth << std::setw(5) << stem << "|" << row.leaves << "\n";
        below = through;
    }
    if (last < n) oss << "         HI|" << list(last, n) << "\n";
    return oss.str();
}

}  // namespace st::math
