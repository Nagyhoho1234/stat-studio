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

#include <Eigen/Dense>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace st::proc::ps {

inline constexpr double kPi = 3.14159265358979323846;

[[nodiscard]] std::string fmt_num(double v, int sig = 6);
[[nodiscard]] std::string to_lower_ascii(std::string_view s);
[[nodiscard]] std::string to_upper_ascii(std::string_view s);
[[nodiscard]] double normalize_conf_level(double raw, double fallback = 0.95);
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
    double bw_scale = 1.0);

// 2D ordinary kriging on a regular grid with spherical variogram fitted by WLS/heuristic.
struct KrigingGrid {
    std::vector<double> gx;
    std::vector<double> gy;
    std::vector<std::vector<double>> z_hat;
    std::vector<std::vector<double>> variance;
    double nugget{0.0};
    double sill{1.0};
    double range{1.0};
};

[[nodiscard]] st::core::Result<KrigingGrid> compute_ordinary_kriging(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const std::vector<double>& z,
    std::size_t nx = 20,
    std::size_t ny = 20,
    double nugget_in = -1.0,
    double sill_in = -1.0,
    double range_in = -1.0);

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
    double f_stat{0.0};
    double p_value{1.0};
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
    double cp{0.0};
    double cpl{0.0};
    double cpu{0.0};
    double cpk{0.0};
    double pp{0.0};
    double ppl{0.0};
    double ppu{0.0};
    double ppk{0.0};
    double cpm{0.0};
    double ppm_below{0.0};
    double ppm_above{0.0};
    double ppm_total{0.0};
    double pct_oob_obs{0.0};
    double z_bench{0.0};
};

[[nodiscard]] CapabilityMetrics compute_capability(
    const std::vector<double>& x,
    bool has_lsl, double lsl,
    bool has_usl, double usl,
    bool has_target = false, double target = 0.0,
    int subgroup_size = 1);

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
    double f_stat{0.0};
    double p_value{1.0};
    double pooled_sd{0.0};
};

[[nodiscard]] OneWayAnova compute_one_way_anova(
    const std::vector<std::vector<double>>& groups);

// Parse distribution kind from string.
[[nodiscard]] st::math::DistKind parse_dist_kind(const std::string& name);
[[nodiscard]] std::string dist_kind_label(st::math::DistKind kind);

// US state centroid lookup (2-letter code or full name -> (name, abbr, lon, lat)).
struct StateCentroid {
    const char* abbr;
    const char* name;
    double lon;
    double lat;
};
[[nodiscard]] const StateCentroid* find_us_state(std::string_view key);

// CSV formatting helper.
[[nodiscard]] std::string csv_escape(std::string_view field);
[[nodiscard]] std::string datasheet_to_csv(const st::model::Datasheet& sheet,
                                           std::size_t max_rows = 500);

// Create a box/whisker plot series entry helper.
void append_box_point(st::engine::PlotSeries& box,
                      double pos,
                      const std::string& label,
                      const std::vector<double>& vals);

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
