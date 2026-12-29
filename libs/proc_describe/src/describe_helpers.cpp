#include "describe_helpers.hpp"

#include "st/math/goodness_of_fit.hpp"

#include <boost/math/distributions.hpp>
#include <boost/math/quadrature/gauss.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numbers>
#include <numeric>
#include <sstream>

namespace st::proc::detail {

namespace {

// Fourth powers of the data are needed for kurtosis; outside this range they overflow or vanish.
constexpr double kMaxMagnitude = 1e75;
constexpr double kMinRange = 1e-75;

std::optional<st::core::Error> check_magnitude(const std::vector<double>& values, const std::string& name) {
    if (values.empty()) return std::nullopt;
    const auto [lo, hi] = std::minmax_element(values.begin(), values.end());
    if (std::max(std::abs(*lo), std::abs(*hi)) > kMaxMagnitude) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Values in " + name + " are too large to analyze (limit 1e75); rescale the data");
    }
    if (*hi > *lo && *hi - *lo < kMinRange) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Differences between values in " + name +
                                    " are too small to analyze (limit 1e-75); rescale the data");
    }
    return std::nullopt;
}

// Distinct labels of a column: numeric/date columns in numeric order, text alphabetically.
class LevelSet {
public:
    explicit LevelSet(const st::model::Column& col, bool order_of_appearance = false)
        : numeric_(col.type != st::model::ColumnType::Text), by_appearance_(order_of_appearance) {}
    void add(const std::string& label, double value) {
        const double position = by_appearance_ ? static_cast<double>(levels_.size()) : 0.0;
        levels_.try_emplace(label, numeric_ ? value : position);
    }
    [[nodiscard]] std::vector<std::string> ordered() const {
        std::vector<std::pair<double, std::string>> v;
        v.reserve(levels_.size());
        for (const auto& [label, value] : levels_) v.emplace_back(value, label);
        std::sort(v.begin(), v.end());
        std::vector<std::string> out;
        out.reserve(v.size());
        for (auto& p : v) out.push_back(std::move(p.second));
        return out;
    }

    // Scores matching ordered(): the numeric values, or 1, 2, ... for text.
    [[nodiscard]] std::vector<double> scores() const {
        std::vector<double> out;
        out.reserve(levels_.size());
        for (const auto& [label, value] : levels_) out.push_back(numeric_ ? value : static_cast<double>(out.size() + 1));
        std::sort(out.begin(), out.end());
        return out;
    }

private:
    bool numeric_;
    bool by_appearance_;
    std::map<std::string, double> levels_;
};

}  // namespace

std::string fmt_num(double v, int sig) {
    if (!std::isfinite(v)) return "N/A";
    std::ostringstream oss;
    oss << std::setprecision(sig) << v;
    return oss.str();
}

double normalize_conf_level(double raw, double fallback_frac) {
    if (!std::isfinite(raw) || raw <= 0.0) return fallback_frac;
    if (raw > 1.0 && raw < 100.0) return raw / 100.0;
    if (raw > 0.0 && raw < 1.0) return raw;
    return fallback_frac;
}

st::engine::CellValue num_cell(double v) {
    if (std::isnan(v)) return std::monostate{};
    return v;
}

std::optional<double> optional_double(const st::engine::ProcedureRequest& request, const std::string& key) {
    const double v = request.option_double(key, std::numeric_limits<double>::quiet_NaN());
    if (std::isnan(v)) return std::nullopt;
    return v;
}

bool is_constant(const std::vector<double>& values) { return st::math::effectively_constant(values); }

std::optional<st::core::Error> require_variation(const std::vector<double>& values, const std::string& name) {
    if (!is_constant(values)) return std::nullopt;
    return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                "All values of " + name + " are identical; nothing can be estimated");
}

st::math::SummaryStats describe_stats(const std::vector<double>& values, double trim_fraction,
                                      double winsor_fraction) {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    auto s = st::math::compute_summary_stats(values, trim_fraction, winsor_fraction);
    if (s.count > 0 && is_constant(values)) {
        // The accumulated mean can differ from the common value in the last bit; undo that.
        s.mean = s.trimmed_mean = s.winsorized_mean = s.median = s.minimum;
        s.variance = s.stddev = s.std_error = s.winsorized_sigma = 0.0;
        s.mean_abs_deviation = s.mad = s.sbi = 0.0;
        if (s.coeff_of_variation) s.coeff_of_variation = 0.0;
        if (s.gini) s.gini = 0.0;
        if (s.geometric_stddev) s.geometric_stddev = 1.0;
        s.skewness = s.stnd_skewness = s.kurtosis = s.stnd_kurtosis = nan;
    }
    if (s.count < 2) s.variance = s.stddev = s.std_error = s.winsorized_sigma = nan;
    if (s.count < 3) s.skewness = s.stnd_skewness = nan;
    if (s.count < 4) s.kurtosis = s.stnd_kurtosis = nan;
    return s;
}

double dist_sf(st::math::DistKind kind, double x, const std::vector<double>& p) {
    using st::math::DistKind;
    namespace bm = boost::math;
    namespace bp = boost::math::policies;
    // Invalid parameters give NaN instead of an exception.
    using Quiet = bp::policy<bp::domain_error<bp::ignore_error>, bp::pole_error<bp::ignore_error>,
                             bp::overflow_error<bp::ignore_error>, bp::evaluation_error<bp::ignore_error>>;
    const double a = !p.empty() ? p[0] : 0.0;
    const double b = p.size() > 1 ? p[1] : 1.0;
    auto sf = [](const auto& d, double v) { return bm::cdf(bm::complement(d, v)); };
    if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
    if (std::isinf(x)) return x > 0.0 ? 0.0 : 1.0;
    switch (kind) {
        case DistKind::Normal:       return st::math::normal_sf(x, a, b);
        case DistKind::Lognormal:    return x > 0.0 ? sf(bm::lognormal_distribution<double, Quiet>(a, b), x) : 1.0;
        case DistKind::Exponential:  return x > 0.0 ? sf(bm::exponential_distribution<double, Quiet>(a), x) : 1.0;
        case DistKind::Weibull:      return x > 0.0 ? sf(bm::weibull_distribution<double, Quiet>(a, b), x) : 1.0;
        case DistKind::Gamma:        return st::math::gamma_sf(x, a, b);
        case DistKind::Beta:         return st::math::beta_sf(x, a, b);
        case DistKind::Logistic:     return sf(bm::logistic_distribution<double, Quiet>(a, b), x);
        case DistKind::Loglogistic:  return x > 0.0 ? sf(bm::logistic_distribution<double, Quiet>(a, b), std::log(x)) : 1.0;
        case DistKind::ExtremeValue: return sf(bm::extreme_value_distribution<double, Quiet>(a, b), x);
        case DistKind::Uniform:      return sf(bm::uniform_distribution<double, Quiet>(a, b), x);
        case DistKind::Cauchy:       return sf(bm::cauchy_distribution<double, Quiet>(a, b), x);
        case DistKind::Laplace:      return sf(bm::laplace_distribution<double, Quiet>(a, b), x);
        case DistKind::Pareto:       return x > b ? sf(bm::pareto_distribution<double, Quiet>(b, a), x) : 1.0;
        case DistKind::ChiSquared:   return st::math::chi2_sf(x, a);
        case DistKind::StudentT:     return st::math::t_sf(x, a);
        case DistKind::FisherF:      return st::math::f_sf(x, a, b);
        case DistKind::Poisson:      return x >= 0.0 ? sf(bm::poisson_distribution<double, Quiet>(a), std::floor(x)) : 1.0;
        case DistKind::Binomial:     return x < 0.0 ? 1.0 : x >= a ? 0.0 : sf(bm::binomial_distribution<double, Quiet>(a, b), std::floor(x));
        case DistKind::NegativeBinomial: return x >= 0.0 ? sf(bm::negative_binomial_distribution<double, Quiet>(a, b), std::floor(x)) : 1.0;
        case DistKind::Geometric:    return x >= 0.0 ? sf(bm::geometric_distribution<double, Quiet>(a), std::floor(x)) : 1.0;
    }
    return std::numeric_limits<double>::quiet_NaN();
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

st::core::Result<NumericColumnData> extract_numeric_column(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& col_name) {
    if (col_name.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Required numeric column name is empty");
    }
    const auto* col = databook.resolve_column(col_name);
    if (!col) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column not found: " + col_name);
    }
    if (col->type == st::model::ColumnType::Text) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column is not numeric: " + col->name);
    }
    NumericColumnData out;
    out.name = col->name;
    out.units = col->units;
    out.total_rows = col->size();
    out.values.reserve(out.total_rows);
    out.row_indices.reserve(out.total_rows);
    for (std::size_t r = 0; r < out.total_rows; ++r) {
        if (request.is_row_excluded(r)) continue;
        const double v = col->as_double(r);
        if (st::core::is_finite_data(v)) {
            out.values.push_back(v);
            out.row_indices.push_back(r);
        } else {
            ++out.missing_count;
        }
    }
    if (auto err = check_magnitude(out.values, out.name)) return *err;
    return out;
}

st::core::Result<MultiNumericData> extract_multi_numeric(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::vector<std::string>& col_names) {
    if (col_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "At least one numeric column is required");
    }
    std::vector<const st::model::Column*> ptrs;
    ptrs.reserve(col_names.size());
    std::size_t max_rows = 0;
    MultiNumericData out;
    for (const auto& name : col_names) {
        const auto* col = databook.resolve_column(name);
        if (!col) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Column not found: " + name);
        }
        if (col->type == st::model::ColumnType::Text) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Column is not numeric: " + col->name);
        }
        ptrs.push_back(col);
        out.names.push_back(col->name);
        max_rows = std::max(max_rows, col->size());
    }
    out.total_rows = max_rows;
    out.cols.resize(ptrs.size());
    for (std::size_t r = 0; r < max_rows; ++r) {
        if (request.is_row_excluded(r)) continue;
        bool ok = true;
        for (const auto* col : ptrs) {
            if (r >= col->size() || !st::core::is_finite_data(col->as_double(r))) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            ++out.dropped_rows;
            continue;
        }
        out.row_indices.push_back(r);
        for (std::size_t j = 0; j < ptrs.size(); ++j) {
            out.cols[j].push_back(ptrs[j]->as_double(r));
        }
    }
    for (std::size_t j = 0; j < ptrs.size(); ++j) {
        if (auto err = check_magnitude(out.cols[j], out.names[j])) return *err;
    }
    return out;
}

st::core::Result<CategoryColumnData> extract_category_column(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& col_name) {
    if (col_name.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Required column name is empty");
    }
    const auto* col = databook.resolve_column(col_name);
    if (!col) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column not found: " + col_name);
    }
    CategoryColumnData out;
    out.name = col->name;
    const std::size_t nrows = col->size();
    out.values.reserve(nrows);
    out.row_indices.reserve(nrows);
    LevelSet levels(*col);
    for (std::size_t r = 0; r < nrows; ++r) {
        if (request.is_row_excluded(r)) continue;
        if (col->is_missing(r)) {
            ++out.missing_count;
            continue;
        }
        out.values.push_back(col->as_string(r));
        out.row_indices.push_back(r);
        levels.add(out.values.back(), col->as_double(r));
    }
    out.levels = levels.ordered();
    return out;
}

st::core::Result<PairedCategoryData> extract_contingency(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& row_col_name,
    const std::string& col_col_name,
    const std::string& freq_col_name,
    bool order_of_appearance) {
    const auto* rcol = databook.resolve_column(row_col_name);
    const auto* ccol = databook.resolve_column(col_col_name);
    if (!rcol) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Row variable column not found: " + row_col_name);
    }
    if (!ccol) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column variable column not found: " + col_col_name);
    }
    const st::model::Column* fcol = nullptr;
    if (!freq_col_name.empty()) {
        fcol = databook.resolve_column(freq_col_name);
        if (!fcol || fcol->type == st::model::ColumnType::Text) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Invalid frequency column: " + freq_col_name);
        }
    }
    PairedCategoryData out;
    out.row_name = rcol->name;
    out.col_name = ccol->name;
    const std::size_t nrows = std::max(rcol->size(), ccol->size());
    LevelSet rlevels(*rcol, order_of_appearance);
    LevelSet clevels(*ccol, order_of_appearance);
    std::vector<double> wts;
    for (std::size_t r = 0; r < nrows; ++r) {
        if (request.is_row_excluded(r)) continue;
        if (rcol->is_missing(r) || ccol->is_missing(r)) {
            ++out.missing_count;
            continue;
        }
        double w = 1.0;
        if (fcol) {
            w = fcol->as_double(r);
            if (!st::core::is_finite_data(w)) {
                ++out.missing_count;
                continue;
            }
            if (w < 0.0) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Negative frequency in " + fcol->name + ", row " + std::to_string(r + 1));
            }
            if (w == 0.0) continue;  // contributes nothing; an all-zero level would distort the degrees of freedom
        }
        out.row_vals.push_back(rcol->as_string(r));
        out.col_vals.push_back(ccol->as_string(r));
        wts.push_back(w);
        rlevels.add(out.row_vals.back(), rcol->as_double(r));
        clevels.add(out.col_vals.back(), ccol->as_double(r));
    }
    if (out.row_vals.empty()) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    fcol ? "No complete rows with a positive frequency found"
                                         : "No complete paired observations found");
    }
    out.row_levels = rlevels.ordered();
    out.col_levels = clevels.ordered();
    out.row_scores = rlevels.scores();
    out.col_scores = clevels.scores();
    constexpr std::size_t kMaxCells = 40000;
    if (out.row_levels.size() * out.col_levels.size() > kMaxCells) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "The table would have " + std::to_string(out.row_levels.size()) + " x " +
                                    std::to_string(out.col_levels.size()) + " cells (limit " +
                                    std::to_string(kMaxCells) + "); use columns with fewer distinct values");
    }
    std::map<std::string, Eigen::Index> rmap;
    std::map<std::string, Eigen::Index> cmap;
    for (const auto& l : out.row_levels) rmap.emplace(l, static_cast<Eigen::Index>(rmap.size()));
    for (const auto& l : out.col_levels) cmap.emplace(l, static_cast<Eigen::Index>(cmap.size()));
    out.counts = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(out.row_levels.size()),
                                       static_cast<Eigen::Index>(out.col_levels.size()));
    for (std::size_t i = 0; i < out.row_vals.size(); ++i) {
        out.counts(rmap[out.row_vals[i]], cmap[out.col_vals[i]]) += wts[i];
        out.total += wts[i];
    }
    if (!std::isfinite(out.total)) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Frequencies are too large to total");
    }
    return out;
}

st::core::Result<GroupedData> extract_grouped_numeric(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    const std::string& data_col_name,
    const std::string& group_col_name) {
    const auto* dcol = databook.resolve_column(data_col_name);
    const auto* gcol = databook.resolve_column(group_col_name);
    if (!dcol || dcol->type == st::model::ColumnType::Text) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Invalid numeric data column: " + data_col_name);
    }
    if (!gcol) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Group column not found: " + group_col_name);
    }
    GroupedData out;
    out.data_name = dcol->name;
    out.group_name = gcol->name;
    const std::size_t nrows = std::max(dcol->size(), gcol->size());
    LevelSet levels(*gcol);
    std::vector<double> all;
    for (std::size_t r = 0; r < nrows; ++r) {
        if (request.is_row_excluded(r)) continue;
        const double v = dcol->as_double(r);
        if (!st::core::is_finite_data(v) || gcol->is_missing(r)) {
            ++out.missing_count;
            continue;
        }
        const std::string grp = gcol->as_string(r);
        out.groups[grp].push_back(v);
        levels.add(grp, gcol->as_double(r));
        all.push_back(v);
    }
    if (auto err = check_magnitude(all, out.data_name)) return *err;
    out.group_order = levels.ordered();
    if (out.groups.empty()) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "No valid grouped observations found");
    }
    return out;
}

// ---- Shapiro-Wilk (Royston AS R94 approximation) ---------------------------
NormalityResult shapiro_wilk_test(const std::vector<double>& raw) {
    const auto r = st::math::shapiro_wilk_test(raw);
    if (std::isnan(r.p_value)) return {};
    return {r.statistic, r.p_value, true};
}

Chi2IndepResult compute_chi2_independence(const Eigen::MatrixXd& obs) {
    Chi2IndepResult res;
    const auto base = st::math::chi2_independence(obs);
    if (base.expected.size() == 0) return res;
    res.chi2 = base.chi2;
    res.df = base.df;
    res.p_value = base.p_value;
    res.cramers_v = base.cramers_v;
    res.phi = base.phi;
    res.expected = base.expected;

    const Eigen::VectorXd row_sums = obs.rowwise().sum();
    const Eigen::VectorXd col_sums = obs.colwise().sum();
    const double total = row_sums.sum();
    res.contingency_coeff = std::sqrt(res.chi2 / (res.chi2 + total));
    res.adj_residuals = Eigen::MatrixXd::Constant(obs.rows(), obs.cols(), std::numeric_limits<double>::quiet_NaN());
    double yates = 0.0;
    for (Eigen::Index i = 0; i < obs.rows(); ++i) {
        for (Eigen::Index j = 0; j < obs.cols(); ++j) {
            const double e = res.expected(i, j);
            if (!(e > 0.0)) continue;
            const double d = obs(i, j) - e;
            const double v = e * (1.0 - row_sums(i) / total) * (1.0 - col_sums(j) / total);
            if (v > 0.0) res.adj_residuals(i, j) = d / std::sqrt(v);
            const double dy = std::max(0.0, std::abs(d) - 0.5);
            yates += (dy * dy) / e;
        }
    }
    if (obs.rows() == 2 && obs.cols() == 2) {
        res.yates_chi2 = yates;
        res.yates_p_value = st::math::chi2_sf(yates, 1.0);
    }
    return res;
}

namespace {
double log_factorial(std::int64_t n) {
    return std::lgamma(static_cast<double>(n) + 1.0);
}
double hypergeom_log_pmf(std::int64_t x, std::int64_t r1, std::int64_t r2, std::int64_t c1, std::int64_t n) {
    return log_factorial(r1) + log_factorial(r2) + log_factorial(c1) + log_factorial(n - c1)
           - log_factorial(n) - log_factorial(x) - log_factorial(r1 - x)
           - log_factorial(c1 - x) - log_factorial(r2 - c1 + x);
}
}  // namespace

Fisher2x2Result compute_fisher_exact_2x2(std::int64_t a, std::int64_t b,
                                         std::int64_t c, std::int64_t d) {
    Fisher2x2Result res;
    constexpr std::int64_t kMaxCount = 1'000'000'000'000;  // keeps every total exact in a double
    if (a < 0 || b < 0 || c < 0 || d < 0) return res;
    if (a > kMaxCount || b > kMaxCount || c > kMaxCount || d > kMaxCount) return res;
    const std::int64_t r1 = a + b;
    const std::int64_t r2 = c + d;
    const std::int64_t c1 = a + c;
    const std::int64_t n = r1 + r2;
    if (n == 0) return res;

    const std::int64_t xmin = std::max<std::int64_t>(0, c1 - r2);
    const std::int64_t xmax = std::min(r1, c1);
    const auto mode = std::clamp(static_cast<std::int64_t>(
        std::floor((static_cast<double>(r1) + 1.0) * (static_cast<double>(c1) + 1.0) / (static_cast<double>(n) + 2.0))),
        xmin, xmax);

    // pmf(x+1)/pmf(x)
    auto up = [&](std::int64_t x) {
        return static_cast<double>(r1 - x) * static_cast<double>(c1 - x) /
               (static_cast<double>(x + 1) * static_cast<double>(r2 - c1 + x + 1));
    };
    // Sum of pmf from x0 outwards (away from the mode), relative to pmf(x0). Terms decrease, so the
    // sum is cut once they no longer matter; the cost is O(sqrt(n)), not O(n).
    auto tail = [&](std::int64_t x0, int dir) {
        double term = 1.0;
        double sum = 1.0;
        for (std::int64_t x = x0; (dir > 0) ? x < xmax : x > xmin; x += dir) {
            term *= (dir > 0) ? up(x) : 1.0 / up(x - 1);
            sum += term;
            if (term < 1e-18 * sum) break;
        }
        return sum;
    };
    const double lp_mode = hypergeom_log_pmf(mode, r1, r2, c1, n);
    const double lp_obs = hypergeom_log_pmf(a, r1, r2, c1, n);
    const double norm = tail(mode, 1) + tail(mode, -1) - 1.0;  // total mass / pmf(mode)
    auto prob = [&](std::int64_t x0, int dir) {
        return std::exp(hypergeom_log_pmf(x0, r1, r2, c1, n) - lp_mode) * tail(x0, dir) / norm;
    };
    const double p_at = std::exp(lp_obs - lp_mode) / norm;
    if (a <= mode) {
        res.p_left = prob(a, -1);
        res.p_right = 1.0 - res.p_left + p_at;
    } else {
        res.p_right = prob(a, 1);
        res.p_left = 1.0 - res.p_right + p_at;
    }

    // Two-sided: all tables no more probable than the observed one. The relative tolerance (1e-7, as
    // in R) keeps mirror-image tables whose log-probabilities differ only by rounding.
    const double cut = lp_obs + 1e-7;
    double two = 0.0;
    if (hypergeom_log_pmf(mode, r1, r2, c1, n) <= cut) {
        two = 1.0;
    } else {
        if (hypergeom_log_pmf(xmin, r1, r2, c1, n) <= cut) {
            std::int64_t lo = xmin, hi = mode;  // pmf(lo) <= cut < pmf(hi)
            while (hi - lo > 1) {
                const std::int64_t mid = lo + (hi - lo) / 2;
                (hypergeom_log_pmf(mid, r1, r2, c1, n) <= cut ? lo : hi) = mid;
            }
            two += prob(lo, -1);
        }
        if (hypergeom_log_pmf(xmax, r1, r2, c1, n) <= cut) {
            std::int64_t lo = mode, hi = xmax;  // pmf(hi) <= cut < pmf(lo)
            while (hi - lo > 1) {
                const std::int64_t mid = lo + (hi - lo) / 2;
                (hypergeom_log_pmf(mid, r1, r2, c1, n) <= cut ? hi : lo) = mid;
            }
            two += prob(hi, 1);
        }
    }
    res.p_left = std::clamp(res.p_left, 0.0, 1.0);
    res.p_right = std::clamp(res.p_right, 0.0, 1.0);
    res.p_two_sided = std::clamp(two, 0.0, 1.0);
    res.valid = true;
    return res;
}

GrubbsTestResult compute_grubbs_test(const std::vector<double>& raw, double alpha) {
    GrubbsTestResult res;
    const auto g = st::math::grubbs_outlier_test(raw);
    if (std::isnan(g.p_value)) return res;
    res.g_stat = g.g_stat;
    res.index = g.index;
    res.value = g.value;
    res.p_value = g.p_value;
    res.valid = true;
    const double n = static_cast<double>(st::math::clean_and_sort(raw).size());
    const double t = st::math::t_quantile(1.0 - alpha / (2.0 * n), n - 2.0);
    res.g_crit = ((n - 1.0) / std::sqrt(n)) * std::sqrt((t * t) / (n - 2.0 + t * t));
    return res;
}

namespace {

// Normal cdf without the overhead of a distribution object; called ~10^4 times per Dixon p-value.
double phi_cdf(double z) { return 0.5 * std::erfc(-z / std::numbers::sqrt2); }
double phi_pdf(double z) { return std::exp(-0.5 * z * z) / std::sqrt(2.0 * kPi); }

// Integral of phi(v) phi(v + w) g(v, w) over all v and w > 0, i.e. over a pair of order statistics.
template <typename G>
double order_pair_integral(const G& g) {
    using Rule = boost::math::quadrature::gauss<double, 30>;
    double total = 0.0;
    for (double v = -8.5; v <= 8.5; v += 0.17) {  // trapezoid: spectrally accurate for this decay
        auto inner = [&](double w) { return phi_pdf(v + w) * g(v, w); };
        total += phi_pdf(v) * (Rule::integrate(inner, 0.0, 4.0) + Rule::integrate(inner, 4.0, 14.0));
    }
    return total * 0.17;
}

// P(R >= r) for R = (x(n) - x(n-k)) / (x(n) - x(2)), k = 1 or 2, in a normal sample of size n.
double dixon_one_sided_p(double r, int n, int k) {
    const int m = n - 3;  // observations strictly between x(2) and x(n)
    const double coef = static_cast<double>(n) * (n - 1.0) * (n - 2.0);
    const double p = coef * order_pair_integral([&](double v, double w) {
        const double fv = phi_cdf(v);
        const double fc = phi_cdf(v + w * (1.0 - r));
        const double below = std::max(0.0, fc - fv);
        double prob = std::pow(below, m);
        if (k == 2) prob += m * std::pow(below, m - 1) * std::max(0.0, phi_cdf(v + w) - fc);
        return fv * prob;
    });
    return std::clamp(p, 0.0, 1.0);
}

// P(max of the two end gaps / range >= r).
double dixon_two_sided_p(double r, int n) {
    const int m = n - 2;
    const double p = static_cast<double>(n) * (n - 1.0) * order_pair_integral([&](double v, double w) {
        const double one = phi_cdf(v + w * (1.0 - r)) - phi_cdf(v);
        const double both = r < 0.5 ? phi_cdf(v + w * (1.0 - r)) - phi_cdf(v + w * r) : 0.0;
        return 2.0 * std::pow(std::max(0.0, one), m) - std::pow(std::max(0.0, both), m);
    });
    return std::clamp(p, 0.0, 1.0);
}

}  // namespace

std::vector<DixonSituation> compute_dixon_tests(const std::vector<double>& raw) {
    const auto x = st::math::clean_and_sort(raw);
    const std::size_t n = x.size();
    std::vector<DixonSituation> out;
    if (n < 4 || n > 30 || is_constant(x)) return out;
    const int ni = static_cast<int>(n);

    auto add = [&](const char* label, double num, double den, auto&& p_of) {
        if (den > 0.0) {
            const double r = num / den;
            out.push_back({label, r, p_of(r)});
        }
    };
    const double hi = x[n - 1] - x[n - 2];
    const double lo = x[1] - x[0];
    add("1 outlier on right", hi, x[n - 1] - x[1], [&](double r) { return dixon_one_sided_p(r, ni, 1); });
    add("1 outlier on left", lo, x[n - 2] - x[0], [&](double r) { return dixon_one_sided_p(r, ni, 1); });
    add("2 outliers on right", x[n - 1] - x[n - 3], x[n - 1] - x[1], [&](double r) { return dixon_one_sided_p(r, ni, 2); });
    add("2 outliers on left", x[2] - x[0], x[n - 2] - x[0], [&](double r) { return dixon_one_sided_p(r, ni, 2); });
    add("1 outlier on either side", std::max(hi, lo), x[n - 1] - x[0], [&](double r) { return dixon_two_sided_p(r, ni); });
    return out;
}

double normal_two_sided_k(double n, double p_prop, double conf) {
    if (n <= 1.0) return std::numeric_limits<double>::quiet_NaN();
    const double df = n - 1.0;
    const double zp = st::math::normal_quantile(0.5 * (1.0 + p_prop));
    const double chi2_low = st::math::chi2_quantile(1.0 - conf, df);
    // Howe (1969) with Guenther (1977) correction
    const double k_howe = zp * std::sqrt((df * (1.0 + 1.0 / n)) / std::max(chi2_low, 1e-12));
    const double corr = 1.0 + (n - 3.0 - chi2_low) / (2.0 * (n + 1.0) * (n + 1.0));
    return k_howe * std::sqrt(std::max(corr, 0.5));
}

double normal_one_sided_k(double n, double p_prop, double conf) {
    if (n <= 1.0) return std::numeric_limits<double>::quiet_NaN();
    const double df = n - 1.0;
    const double zp = st::math::normal_quantile(p_prop);
    const double ncp = zp * std::sqrt(n);
    boost::math::non_central_t_distribution<double> dist(df, ncp);
    return boost::math::quantile(dist, std::clamp(conf, 1e-9, 1.0 - 1e-9)) / std::sqrt(n);
}

NonparamTolResult compute_nonparam_tolerance(const std::vector<double>& sorted,
                                             double p_prop, double conf,
                                             bool two_sided) {
    NonparamTolResult res;
    const std::size_t n = sorted.size();
    if (n < 2) return res;

    // Exact: P(content >= p_prop) = sum_{j=0}^{s-r-1} C(n,j) p^j (1-p)^{n-j} = binom_cdf(s-r-1, n, p)
    // With m = (r - 1) + (n - s) observations trimmed outside [X_(r), X_(s)],
    // s - r = n - 1 - m, so k_max = s - r - 1 = n - 2 - m.
    auto conf_for_trimmed = [&](std::size_t m) -> double {
        if (m + 2 > n) return 0.0;
        const double k_max = static_cast<double>(n - 2 - m);
        return st::math::binomial_cdf(k_max, static_cast<double>(n), p_prop);
    };

    if (two_sided) {
        if (n < 2) return res;
        const double max_conf = conf_for_trimmed(0);
        if (max_conf < conf) {
            res.lower_rank = 1;
            res.upper_rank = n;
            res.lower_value = sorted.front();
            res.upper_value = sorted.back();
            res.achieved_conf = max_conf;
            res.feasible = false;
            return res;
        }
        std::size_t best_m = 0;
        double best_conf = max_conf;
        for (std::size_t m = 1; m + 2 <= n; ++m) {
            const double c_val = conf_for_trimmed(m);
            if (c_val >= conf) {
                best_m = m;
                best_conf = c_val;
            } else {
                break;
            }
        }
        const std::size_t trim_lo = best_m / 2;
        const std::size_t trim_hi = best_m - trim_lo;
        res.lower_rank = trim_lo + 1;
        res.upper_rank = n - trim_hi;
        res.lower_value = sorted[res.lower_rank - 1];
        res.upper_value = sorted[res.upper_rank - 1];
        res.achieved_conf = best_conf;
        res.feasible = true;
    } else {
        // One-sided upper bound X_(s): P(1 - F(X_(s)) <= 1-p) = P(F(X_(s)) >= p) = P(Bin(n, p) <= s - 1)
        auto one_conf = [&](std::size_t s_rank) -> double {
            return st::math::binomial_cdf(static_cast<double>(s_rank - 1), static_cast<double>(n), p_prop);
        };
        const double max_conf = one_conf(n);
        if (max_conf < conf) {
            res.lower_rank = 1;
            res.upper_rank = n;
            res.lower_value = sorted.front();
            res.upper_value = sorted.back();
            res.achieved_conf = max_conf;
            res.feasible = false;
            return res;
        }
        std::size_t best_s = n;
        double best_conf = max_conf;
        for (std::size_t s_rank = 1; s_rank <= n; ++s_rank) {
            const double c_val = one_conf(s_rank);
            if (c_val >= conf) {
                best_s = s_rank;
                best_conf = c_val;
                break;
            }
        }
        res.lower_rank = n - best_s + 1;
        res.upper_rank = best_s;
        res.lower_value = sorted[res.lower_rank - 1];
        res.upper_value = sorted[res.upper_rank - 1];
        res.achieved_conf = best_conf;
        res.feasible = true;
    }
    return res;
}

std::optional<st::math::DistKind> parse_dist_kind(const std::string& name) {
    const std::string s = to_lower_ascii(name);
    if (s == "normal" || s == "gaussian" || s == "norm") return st::math::DistKind::Normal;
    if (s == "lognormal" || s == "lognorm") return st::math::DistKind::Lognormal;
    if (s == "exponential" || s == "exp") return st::math::DistKind::Exponential;
    if (s == "weibull") return st::math::DistKind::Weibull;
    if (s == "gamma") return st::math::DistKind::Gamma;
    if (s == "beta") return st::math::DistKind::Beta;
    if (s == "logistic") return st::math::DistKind::Logistic;
    if (s == "loglogistic" || s == "log-logistic") return st::math::DistKind::Loglogistic;
    if (s == "extremevalue" || s == "extreme value" || s == "gumbel" || s == "sev" || s == "lev")
        return st::math::DistKind::ExtremeValue;
    if (s == "uniform" || s == "unif") return st::math::DistKind::Uniform;
    if (s == "cauchy") return st::math::DistKind::Cauchy;
    if (s == "laplace" || s == "double exponential") return st::math::DistKind::Laplace;
    if (s == "pareto") return st::math::DistKind::Pareto;
    if (s == "chisquared" || s == "chi-squared" || s == "chi2") return st::math::DistKind::ChiSquared;
    if (s == "studentt" || s == "student's t" || s == "t") return st::math::DistKind::StudentT;
    if (s == "fisherf" || s == "f") return st::math::DistKind::FisherF;
    if (s == "poisson") return st::math::DistKind::Poisson;
    if (s == "binomial") return st::math::DistKind::Binomial;
    if (s == "negativebinomial" || s == "negative binomial" || s == "negbin")
        return st::math::DistKind::NegativeBinomial;
    if (s == "geometric") return st::math::DistKind::Geometric;
    return std::nullopt;
}

std::string dist_kind_label(st::math::DistKind kind) {
    switch (kind) {
        case st::math::DistKind::Normal:           return "Normal";
        case st::math::DistKind::Lognormal:        return "Lognormal";
        case st::math::DistKind::Exponential:      return "Exponential";
        case st::math::DistKind::Weibull:          return "Weibull";
        case st::math::DistKind::Gamma:            return "Gamma";
        case st::math::DistKind::Beta:             return "Beta";
        case st::math::DistKind::Logistic:         return "Logistic";
        case st::math::DistKind::Loglogistic:      return "Loglogistic";
        case st::math::DistKind::ExtremeValue:     return "Extreme Value";
        case st::math::DistKind::Uniform:          return "Uniform";
        case st::math::DistKind::Cauchy:           return "Cauchy";
        case st::math::DistKind::Laplace:          return "Laplace";
        case st::math::DistKind::Pareto:           return "Pareto";
        case st::math::DistKind::ChiSquared:       return "Chi-Squared";
        case st::math::DistKind::StudentT:         return "Student's t";
        case st::math::DistKind::FisherF:          return "Fisher's F";
        case st::math::DistKind::Poisson:          return "Poisson";
        case st::math::DistKind::Binomial:         return "Binomial";
        case st::math::DistKind::NegativeBinomial: return "Negative Binomial";
        case st::math::DistKind::Geometric:        return "Geometric";
    }
    return "Normal";
}

double corr_pvalue(double r, std::size_t n) {
    if (n < 3 || !std::isfinite(r)) return std::numeric_limits<double>::quiet_NaN();
    const double r_clamped = std::clamp(r, -1.0, 1.0);
    if (std::abs(r_clamped) >= 1.0 - 1e-12) return 0.0;
    const double df = static_cast<double>(n - 2);
    const double t_abs = std::abs(r_clamped) * std::sqrt(df / (1.0 - r_clamped * r_clamped));
    return std::clamp(2.0 * dist_sf(st::math::DistKind::StudentT, t_abs, {df}), 0.0, 1.0);
}

double log_normal_pdf(double x, double mu, double sigma) {
    const double s = std::max(sigma, 1e-12);
    const double z = (x - mu) / s;
    return -0.5 * std::log(2.0 * kPi) - std::log(s) - 0.5 * z * z;
}

}  // namespace st::proc::detail
