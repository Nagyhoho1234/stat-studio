#pragma once
// =============================================================================
//  st/math/descriptive.hpp — summary statistics, percentiles, stem-leaf, hist
// =============================================================================

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace st::math {

struct SummaryStats {
    size_t count{0};
    double mean{0.0};
    double median{0.0};
    std::optional<double> mode;
    std::optional<double> geometric_mean;
    std::optional<double> harmonic_mean;
    double trimmed_mean{0.0};
    double winsorized_mean{0.0};
    double variance{0.0};
    double stddev{0.0};
    std::optional<double> coeff_of_variation;
    std::optional<double> gini;
    double std_error{0.0};
    std::optional<double> geometric_stddev;
    double winsorized_sigma{0.0};
    double mean_abs_deviation{0.0};
    double mad{0.0};
    double sbi{0.0};
    double minimum{0.0};
    double maximum{0.0};
    double range{0.0};
    double q1{0.0};
    double q3{0.0};
    double iqr{0.0};
    double sextile_1_6{0.0};
    double sextile_5_6{0.0};
    double intersextile_range{0.0};
    double skewness{0.0};
    double stnd_skewness{0.0};
    double kurtosis{0.0};
    double stnd_kurtosis{0.0};
    double sum{0.0};
    double sum_of_squares{0.0};
};

// Removes NaN / kNoDataValue / non-finite entries and returns sorted copy.
[[nodiscard]] std::vector<double> clean_and_sort(const std::vector<double>& data);

// Percentile (p in [0, 100]) on an already-sorted non-empty vector.
[[nodiscard]] double percentile_sorted(const std::vector<double>& sorted, double p);

// Computes all 33 Statgraphics One-Variable Analysis summary statistics.
[[nodiscard]] SummaryStats compute_summary_stats(const std::vector<double>& raw_data,
                                                 double trim_fraction = 0.05,
                                                 double winsor_fraction = 0.05);

// Weighted mean and variance (if weights empty, equal weights).
[[nodiscard]] double weighted_mean(const std::vector<double>& x,
                                   const std::vector<double>& w = {});
[[nodiscard]] double correlation_pearson(const std::vector<double>& x,
                                         const std::vector<double>& y);
[[nodiscard]] double covariance_sample(const std::vector<double>& x,
                                       const std::vector<double>& y);

struct HistogramResult {
    std::vector<double> edges;       // nbins + 1
    std::vector<double> midpoints;   // nbins
    std::vector<size_t> counts;      // nbins
    std::vector<double> rel_freq;    // nbins (fraction)
    std::vector<double> cum_freq;    // nbins (cumulative fraction)
    double bin_width{0.0};
};

[[nodiscard]] HistogramResult compute_histogram(const std::vector<double>& raw_data,
                                                int nbins = 0);

// Gaussian / Epanechnikov kernel density estimate.
struct KdeResult {
    std::vector<double> x;
    std::vector<double> density;
    double bandwidth{0.0};
};
[[nodiscard]] KdeResult compute_kde(const std::vector<double>& raw_data,
                                    size_t grid_points = 128,
                                    double bandwidth = 0.0);

[[nodiscard]] std::string format_stem_and_leaf(const std::vector<double>& raw_data);

}  // namespace st::math
