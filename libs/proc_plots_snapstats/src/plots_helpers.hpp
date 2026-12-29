#pragma once
// =============================================================================
//  plots_helpers.hpp — shared internal helpers for proc_plots_snapstats
// =============================================================================

#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/math/descriptive.hpp"
#include "st/math/distributions.hpp"
#include "st/model/datasheet.hpp"

#include "st/math/nonparametric.hpp"
#include "st/math/goodness_of_fit.hpp"

#include <Eigen/Dense>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace st::proc::ps {

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

[[nodiscard]] std::string fmt_num(double v, int sig = 6);
[[nodiscard]] std::string to_lower_ascii(std::string_view s);
[[nodiscard]] std::string to_upper_ascii(std::string_view s);
// Confidence option as a fraction. Accepts percent (95) or a fraction (0.95); anything else is an error.
[[nodiscard]] st::core::Result<double> confidence_level(const st::engine::ProcedureRequest& req);
// Integer option that must lie in [lo, hi]; out-of-range values are an error, never silently changed.
[[nodiscard]] st::core::Result<int> bounded_int(const st::engine::ProcedureRequest& req, const char* key,
                                                int fallback, int lo, int hi);

// ---- Test statistics that stay honest for degenerate or tiny-scale data -----
// Is a spread indistinguishable from zero for values of this magnitude?
[[nodiscard]] bool negligible_spread(double spread, double magnitude) noexcept;
// diff / se. Zero se: +/-inf for a real difference, NaN (not computable) for none.
[[nodiscard]] double t_ratio(double diff, double se, double magnitude) noexcept;
[[nodiscard]] double max_abs(const std::vector<double>& v) noexcept;
[[nodiscard]] bool is_constant(const std::vector<double>& v);
[[nodiscard]] std::string conclude(double p, double alpha, const char* reject, const char* accept);
[[nodiscard]] double pearson_or_nan(const std::vector<double>& x, const std::vector<double>& y);
[[nodiscard]] double spearman_or_nan(const std::vector<double>& x, const std::vector<double>& y);

struct NormalityTests {
    double w{kNaN};
    double w_p{kNaN};
    double a2_star{kNaN};
    double a2_p{kNaN};
    std::string note;  // why a value is missing
};
[[nodiscard]] NormalityTests normality_tests(const std::vector<double>& x);

// "N row(s) ignored ..." warning, only when N > 0.
void note_dropped(st::engine::ProcedureOutput& out, std::size_t n, const std::string& where = {});
[[nodiscard]] const char* palette_color(std::size_t idx) noexcept;

struct NumCol {
    std::string name;
    std::string units;
    std::vector<double> values;
    std::vector<std::size_t> row_indices;
    std::size_t total_rows{0};
    std::size_t missing_count{0};
};

[[nodiscard]] st::core::Result<NumCol> get_numeric_col(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::string& col_name);

// Convenience: tries field keys in order; if none specified, returns error.
[[nodiscard]] std::string pick_input(const st::engine::ProcedureRequest& req,
                                     std::initializer_list<const char*> keys);
[[nodiscard]] std::vector<std::string> pick_input_list(const st::engine::ProcedureRequest& req,
                                                       std::initializer_list<const char*> keys);

// Optional column input: nullptr when the field is empty, an error when a name is given but does not exist.
[[nodiscard]] st::core::Result<const st::model::Column*> resolve_optional(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    std::initializer_list<const char*> keys);

struct MultiNum {
    std::vector<std::string> names;
    std::vector<std::vector<double>> cols;  // cols[j][i]
    std::vector<std::size_t> row_indices;
    std::size_t total_rows{0};
    std::size_t dropped_rows{0};
};

[[nodiscard]] st::core::Result<MultiNum> get_multi_numeric(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::vector<std::string>& col_names);

struct CatCol {
    std::string name;
    std::vector<std::string> values;
    std::vector<std::size_t> row_indices;
    std::size_t missing_count{0};
};

[[nodiscard]] st::core::Result<CatCol> get_category_col(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::string& col_name);

struct GroupedNum {
    std::string data_name;
    std::string group_name;
    std::vector<std::string> order;
    std::map<std::string, std::vector<double>> groups;
    std::size_t missing_count{0};
};

[[nodiscard]] st::core::Result<GroupedNum> get_grouped_numeric(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::string& data_col,
    const std::string& group_col);

// Natural cubic spline interpolation (sorted unique x required internally).
struct CubicSplineModel {
    std::vector<double> x;
    std::vector<double> a, b, c, d;
    [[nodiscard]] double eval(double xq) const noexcept;
    [[nodiscard]] double deriv(double xq) const noexcept;
};

[[nodiscard]] st::core::Result<CubicSplineModel> fit_natural_cubic_spline(
    const std::vector<double>& x_in,
    const std::vector<double>& y_in);

// 2D Gaussian kernel density on a grid (ny rows x nx cols).
struct BivariateKde {
    std::vector<double> gx;
    std::vector<double> gy;
    std::vector<std::vector<double>> density;  // [iy][ix]
    double hx{1.0};
    double hy{1.0};
};

[[nodiscard]] BivariateKde compute_bivariate_kde(
    const std::vector<double>& x,
    const std::vector<double>& y,
    std::size_t nx = 24,
    std::size_t ny = 24,
    double bw_scale = 1.0,
    const st::core::JobContext* job = nullptr);

// 2D ordinary kriging on a regular grid with a spherical variogram. Parameters left negative are
// fitted to the empirical semivariogram by weighted least squares (weights N(h)/h^2).
struct KrigingGrid {
    std::vector<double> gx;
    std::vector<double> gy;
    std::vector<std::vector<double>> z_hat;
    std::vector<std::vector<double>> variance;
    double nugget{0.0};
    double sill{1.0};
    double range{1.0};
    bool fitted{false};           // false: default values, too few pairs to fit
    std::size_t neighbours{0};    // points used per grid node
};

[[nodiscard]] st::core::Result<KrigingGrid> compute_ordinary_kriging(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& z,
    std::size_t nx = 20,
    std::size_t ny = 20,
    double nugget_in = -1.0,
    double sill_in = -1.0,
    double range_in = -1.0,
    const st::core::JobContext* job = nullptr);

// Curve fitting model catalog (for SNAPCURVEFIT and STATLETREGRESSION).
struct CurveFitResult {
    std::string model_name;
    double r_squared{0.0};
    double adj_r_squared{0.0};
    double rmse{0.0};
    double sse{0.0};
    double a{0.0};
    double b{0.0};
    double c{0.0};
    double f_stat{kNaN};
    double p_value{kNaN};
    bool has_c{false};
    std::string equation;
    std::vector<double> fitted;
    std::vector<double> residuals;
};

[[nodiscard]] std::vector<CurveFitResult> fit_curve_library(
    const std::vector<double>& x,
    const std::vector<double>& y);

[[nodiscard]] CurveFitResult evaluate_single_curve(
    const std::string& model_name,
    const std::vector<double>& x,
    const std::vector<double>& y);

// Process capability metrics.
struct CapabilityMetrics {
    std::size_t n{0};
    double mean{0.0};
    double sigma_overall{0.0};
    double sigma_within{0.0};
    bool has_lsl{false};
    bool has_usl{false};
    double lsl{0.0};
    double usl{0.0};
    // Everything that cannot be computed (one-sided Cp, no spread, ...) stays NaN.
    double cp{kNaN};
    double cpl{kNaN};
    double cpu{kNaN};
    double cpk{kNaN};
    double pp{kNaN};
    double ppl{kNaN};
    double ppu{kNaN};
    double ppk{kNaN};
    double cpm{kNaN};
    double ppm_below{kNaN};
    double ppm_above{kNaN};
    double ppm_total{kNaN};
    double pct_oob_obs{kNaN};
    double z_bench{kNaN};
};

[[nodiscard]] CapabilityMetrics compute_capability(
    const std::vector<double>& x,
    bool has_lsl, double lsl,
    bool has_usl, double usl,
    bool has_target = false, double target = 0.0,
    int subgroup_size = 1,
    const std::vector<std::size_t>& row_indices = {});

// Reads lsl/usl/target/subgroup_size. At least one limit must have been supplied and LSL < USL.
struct SpecLimits {
    bool has_lsl{false}, has_usl{false}, has_target{false};
    double lsl{0.0}, usl{0.0}, target{0.0};
    int subgroup_size{1};
};
[[nodiscard]] st::core::Result<SpecLimits> read_spec_limits(const st::engine::ProcedureRequest& req);
[[nodiscard]] std::vector<st::engine::OptionSpec> spec_limit_options();

// One-way ANOVA summary.
struct OneWayAnova {
    int k{0};
    int n_total{0};
    double ss_between{0.0};
    double ss_within{0.0};
    double ss_total{0.0};
    int df_between{0};
    int df_within{0};
    double ms_between{0.0};
    double ms_within{0.0};
    double f_stat{kNaN};   // +inf: zero within-group variance; NaN: not computable
    double p_value{kNaN};
    double pooled_sd{0.0};
};

[[nodiscard]] OneWayAnova compute_one_way_anova(
    const std::vector<std::vector<double>>& groups);

// Parse distribution kind from string.
[[nodiscard]] st::core::Result<st::math::DistKind> parse_dist_kind(const std::string& name);
[[nodiscard]] std::string dist_kind_label(st::math::DistKind kind);

// US state centroid lookup (2-letter code or full name -> (name, abbr, lon, lat)).
struct StateCentroid {
    const char* abbr;
    const char* name;
    double lon;
    double lat;
};
[[nodiscard]] const StateCentroid* find_us_state(std::string_view key);

// CSV text (header + rows). Numbers are written in shortest round-trip form, missing cells are empty.
[[nodiscard]] std::string csv_escape(std::string_view field);
[[nodiscard]] std::string columns_to_csv(const std::vector<const st::model::Column*>& cols,
                                         const std::vector<std::size_t>& rows);

// Adds one group to a summary-form box plot. Whiskers end at the most extreme points inside the
// 1.5 IQR fences; points beyond them go to `outside`.
void append_box_point(st::engine::PlotSeries& box,
                      st::engine::PlotSeries& outside,
                      double pos,
                      const std::string& label,
                      const std::vector<double>& vals);
[[nodiscard]] st::engine::PlotSeries make_outside_series();
void whisker_ends(const std::vector<double>& vals, double q1, double q3, double& lo, double& hi);

// Stacked bars: fills lower/upper with the accumulated segment ends.
void stack_from_zero(std::vector<st::engine::PlotSeries>& bars);

// Convenience metadata factory.
[[nodiscard]] inline st::engine::ProcedureMetadata make_meta(
    std::string id,
    std::string display_name,
    std::string menu_path,
    std::string category,
    std::string summary,
    std::vector<std::string> tags = {}) {
    st::engine::ProcedureMetadata m;
    m.id = std::move(id);
    m.display_name = std::move(display_name);
    m.menu_path = std::move(menu_path);
    m.category = std::move(category);
    m.summary = std::move(summary);
    m.tags = std::move(tags);
    return m;
}

}  // namespace st::proc::ps
