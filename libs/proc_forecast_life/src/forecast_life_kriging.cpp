// =============================================================================
//  forecast_life_kriging.cpp — KRIGING, two-dimensional ordinary kriging
// =============================================================================

#include "forecast_life_common.hpp"

#include "st/math/kriging.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::fl_detail {

namespace {

using namespace st::engine;
using st::math::OrdinaryKriging;
using st::math::VariogramFit;
using st::math::VariogramParams;
using st::math::VariogramRequest;

// -----------------------------------------------------------------------------
// 20. KRIGING — 2D Ordinary Kriging
// -----------------------------------------------------------------------------
class KrigingProcedure final : public IProcedure {
public:
    ProcedureMetadata metadata() const override {
        return {
            "KRIGING",
            "Kriging",
            "Tools/Spatial/Kriging",
            "Tools",
            "Performs 2D ordinary kriging with circular, exponential, Gaussian, pentaspherical, power or spherical "
            "variogram models, leave-one-out cross-validation, and prediction/variance grids.",
            "Kriging.md",
            {"kriging", "geostatistics", "spatial", "variogram", "interpolation", "heatmap"},
            {"ORDINARY_KRIGING"}
        };
    }

    std::vector<InputFieldSpec> inputs() const override {
        return {
            {"X", "X Coordinate", InputKind::NumericColumn, true, "Easting / X coordinate"},
            {"Y", "Y Coordinate", InputKind::NumericColumn, true, "Northing / Y coordinate"},
            {"Z", "Variable (Z)", InputKind::NumericColumn, true, "Measured variable to interpolate"},
            {"XBoundary", "X Boundaries", InputKind::NumericColumn, false, "Corner points of the region along X, in order"},
            {"YBoundary", "Y Boundaries", InputKind::NumericColumn, false, "Corner points of the region along Y, in order"}
        };
    }

    std::vector<OptionSpec> options() const override {
        const auto automatic = [](const char* key, const char* label, double lo, double hi, const char* text) {
            return OptionSpec{key, label, OptionKind::Double, nullptr, lo, hi, hi > lo, {}, text};
        };
        return {
            {"Variogram", "Variogram Model", OptionKind::Enum, "Spherical", 0.0, 0.0, false,
             {"Circular", "Exponential", "Gaussian", "Pentaspherical", "Power", "Spherical"}, "Semivariogram model"},
            {"IncludeNugget", "Estimate Nugget", OptionKind::Bool, false, 0.0, 0.0, false, {},
             "Fits the nugget to the sample variogram instead of using the value below"},
            {"Nugget", "Nugget (C0)", OptionKind::Double, 0.0, 0.0, 1e12, true, {},
             "Nugget effect (0 = exact interpolator)"},
            {"Sill", "Total Sill (C0+C1, 0=auto)", OptionKind::Double, 0.0, 0.0, 1e12, true, {},
             "Total sill (0 = fitted to the sample variogram)"},
            {"Range", "Range (a, 0=auto)", OptionKind::Double, 0.0, 0.0, 1e12, true, {},
             "Range (0 = fitted to the sample variogram)"},
            automatic("PowerFactor", "Power Function Factor (w)", 0.0, 0.0, "Unset: fitted. For the power function only"),
            automatic("PowerExponent", "Power Function Exponent", 0.001, 1.999, "Unset: fitted. Between 0 and 2"),
            {"Weights", "Variogram Weights", OptionKind::Enum, "CountsAndModel", 0.0, 0.0, false,
             {"None", "Counts", "Model", "CountsAndModel", "CountsSampleAndModel"}, "Weights of the least squares fit"},
            automatic("MaxLag", "Variogram Maximum Lag Distance", 0.0, 0.0, "Unset: half the diagonal of the area"),
            automatic("LagIncrement", "Variogram Increment", 0.0, 0.0,
                      "Distance between variogram estimates. Unset: 15 classes, each at the mean distance of its pairs"),
            automatic("MaxRadius", "Kriging Maximum Radius", 0.0, 0.0, "Unset: no limit"),
            {"MaxPoints", "Kriging Maximum Points", OptionKind::Int, nullptr, 1.0, 1000.0, true, {},
             "Unset: all points up to 1000 data points, 48 beyond that or with another neighbourhood setting"},
            {"MinPoints", "Kriging Minimum Points", OptionKind::Int, nullptr, 1.0, 1000.0, true, {},
             "Nearest points used even if they lie outside the maximum radius. Unset: 1"},
            {"GridX", "Grid Columns (nx)", OptionKind::Int, 25, 5.0, 100.0, true, {}, ""},
            {"GridY", "Grid Rows (ny)", OptionKind::Int, 25, 5.0, 100.0, true, {}, ""},
            automatic("GridXFrom", "Grid X From", 0.0, 0.0, "Unset: smallest coordinate of the data or the region"),
            automatic("GridXTo", "Grid X To", 0.0, 0.0, ""),
            automatic("GridXBy", "Grid X By", 0.0, 0.0, "Unset: from the number of grid columns"),
            automatic("GridYFrom", "Grid Y From", 0.0, 0.0, "Unset: smallest coordinate of the data or the region"),
            automatic("GridYTo", "Grid Y To", 0.0, 0.0, ""),
            automatic("GridYBy", "Grid Y By", 0.0, 0.0, "Unset: from the number of grid rows")
        };
    }

    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"summary", "Variogram & Cross-Validation Summary", OutputKind::Table, true, {}},
            {"variogram", "Variogram", OutputKind::Table, true, {}},
            {"kriging_table", "Kriging Table", OutputKind::Table, false, {}},
            {"location_plot", "2-Dimensional Location Plot", OutputKind::Plot, true, {}},
            {"scatter3d", "3-Dimensional Scatterplot", OutputKind::Plot, false, {}},
            {"variogram_plot", "Sample & Model Variogram", OutputKind::Plot, true, {}},
            {"prediction_map", "Kriging Prediction Heatmap", OutputKind::Plot, true, {}},
            {"prediction_surface", "Perspective Diagram", OutputKind::Plot, false, {}},
            {"variance_map", "Kriging Variance Heatmap", OutputKind::Plot, true, {}},
            {"variance_surface", "Perspective Diagram of Variance", OutputKind::Plot, false, {}},
            {"cv_plot", "Cross-Validation Scatter", OutputKind::Plot, true, {}}
        };
    }

    st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& req,
        st::core::JobContext& job) const override {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
        }
        const auto xc_res = required_column(databook, req, "X");
        if (!xc_res) return xc_res.error();
        const auto yc_res = required_column(databook, req, "Y");
        if (!yc_res) return yc_res.error();
        const auto zc_res = required_column(databook, req, "Z");
        if (!zc_res) return zc_res.error();
        const auto *xc = *xc_res, *yc = *yc_res, *zc = *zc_res;
        std::vector<std::vector<double>> aligned;
        (void)extract_aligned_columns({xc, yc, zc}, req, aligned);
        std::vector<std::string> warnings;

        st::math::KrigingRegion region;
        {
            const auto xb = optional_column(databook, req, "XBoundary"), yb = optional_column(databook, req, "YBoundary");
            if (!xb) return xb.error();
            if (!yb) return yb.error();
            if ((*xb == nullptr) != (*yb == nullptr)) return invalid_arg("The boundary of the region needs both an X and a Y column");
            if (*xb) {
                std::vector<double> bx, by;
                for (size_t r = 0; r < (*xb)->size(); ++r) bx.push_back((*xb)->as_double(r));
                for (size_t r = 0; r < (*yb)->size(); ++r) by.push_back((*yb)->as_double(r));
                auto made = st::math::make_kriging_region(bx, by);
                if (!made) return made.error();
                region = std::move(*made);
                if (region.was_open) warnings.push_back("The last boundary point differs from the first one; the polygon was closed with a straight line.");
            }
        }

        if (const size_t merged = st::math::merge_same_locations(aligned[0], aligned[1], aligned[2]); merged > 0) {
            warnings.push_back(std::to_string(merged) + " point(s) share a location with another one; each such location was replaced by its mean value.");
        }
        const size_t n = aligned[0].size();
        if (n < 4) {
            return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                        "KRIGING requires at least 4 complete (X, Y, Z) points at different locations");
        }
        constexpr size_t kMaxPoints = 50000;
        if (n > kMaxPoints) return invalid_arg("KRIGING handles at most " + std::to_string(kMaxPoints) + " points");

        const auto [xmin_it, xmax_it] = std::minmax_element(aligned[0].begin(), aligned[0].end());
        const auto [ymin_it, ymax_it] = std::minmax_element(aligned[1].begin(), aligned[1].end());
        const double xmin = *xmin_it, xmax = *xmax_it;
        const double ymin = *ymin_it, ymax = *ymax_it;
        const double diag = std::hypot(xmax - xmin, ymax - ymin);
        const auto z_stats = st::math::compute_summary_stats(aligned[2]);

        for (const char* key : {"PowerFactor", "MaxLag", "LagIncrement", "MaxRadius", "GridXBy", "GridYBy"}) {
            if (!(req.option_double(key, 1.0) > 0.0)) return invalid_arg(std::string(key) + " must be positive");
        }

        // ---- Grid
        struct Axis {
            std::vector<double> at;
        };
        const auto make_axis = [&](const std::string& name, double lo, double hi, int count) -> st::core::Result<Axis> {
            const double from = req.option_double("Grid" + name + "From", lo), to = req.option_double("Grid" + name + "To", hi);
            const double by = req.option_double("Grid" + name + "By", 0.0);
            Axis a;
            if (!(to >= from)) return invalid_arg("The grid must run from a smaller to a larger " + name);
            if (by > 0.0) {
                const double steps = std::floor((to - from) / by * (1.0 + 1e-12));
                if (steps > 499.0) return invalid_arg("The grid can have at most 500 values of " + name);
                for (int i = 0; i <= static_cast<int>(steps); ++i) a.at.push_back(from + by * i);
            } else {
                const double span = to > from ? to - from : 1e-6;
                for (int i = 0; i < count; ++i) a.at.push_back(from + span * static_cast<double>(i) / static_cast<double>(count - 1));
            }
            return a;
        };
        const auto extent = [](const std::vector<double>& v, double lo, double hi) {
            return v.empty() ? std::pair{lo, hi} : std::pair{*std::min_element(v.begin(), v.end()), *std::max_element(v.begin(), v.end())};
        };
        const auto [gx_lo, gx_hi] = extent(region.x, xmin, xmax);
        const auto [gy_lo, gy_hi] = extent(region.y, ymin, ymax);
        const auto ax = make_axis("X", gx_lo, gx_hi, std::clamp(req.option_int("GridX", 25), 5, 100));
        if (!ax) return ax.error();
        const auto ay = make_axis("Y", gy_lo, gy_hi, std::clamp(req.option_int("GridY", 25), 5, 100));
        if (!ay) return ay.error();
        const std::vector<double>&gx = ax->at, &gy = ay->at;
        const size_t nx = gx.size(), ny = gy.size();
        if (nx * ny > 100000) return invalid_arg("The grid can have at most 100000 points");

        // ---- Variogram
        VariogramRequest vr;
        vr.model = to_lower_copy(req.option_str("Variogram", "Spherical"));
        vr.weights = to_lower_copy(req.option_str("Weights", "CountsAndModel"));
        const double nugget_in = req.option_double("Nugget", 0.0), sill_in = req.option_double("Sill", 0.0), range_in = req.option_double("Range", 0.0);
        const double factor_in = req.option_double("PowerFactor", 0.0), exponent_in = req.option_double("PowerExponent", 0.0);
        const bool power = vr.model == "power";
        if (nugget_in < 0.0 || sill_in < 0.0 || range_in < 0.0) return invalid_arg("Nugget, sill and range cannot be negative");
        const bool fit_nugget = req.option_bool("IncludeNugget", false);
        if (fit_nugget && nugget_in > 0.0) return invalid_arg("Either estimate the nugget or enter its value, not both");
        vr.nugget = fit_nugget ? std::optional<double>() : std::optional<double>(nugget_in);
        if (power) {
            if (sill_in > 0.0 || range_in > 0.0) return invalid_arg("The power function has no sill or range; use its factor and exponent");
            if (factor_in > 0.0) vr.scale = factor_in;
            if (exponent_in > 0.0) vr.range = exponent_in;
        } else {
            if (factor_in > 0.0 || exponent_in > 0.0) return invalid_arg("A factor and an exponent apply to the power function only");
            if (sill_in > 0.0 && sill_in <= nugget_in) return invalid_arg("The total sill must be larger than the nugget");
            if (sill_in > 0.0) vr.sill = sill_in;
            if (range_in > 0.0) vr.range = range_in;
        }
        const double max_lag = req.option_double("MaxLag", 0.5 * diag);
        const double increment = req.option_double("LagIncrement", 0.0);
        if (increment > max_lag) return invalid_arg("The variogram increment is larger than the maximum lag distance");
        if (increment > 0.0 && max_lag / increment > 1000.0) return invalid_arg("The variogram can have at most 1000 lags; use a larger increment");
        const auto lags = st::math::sample_variogram(aligned[0], aligned[1], aligned[2], max_lag, increment, job);
        const bool automatic = fit_nugget || !(vr.scale || vr.sill) || !vr.range;
        VariogramFit vfit;
        if (automatic) {
            if (!(z_stats.variance > 0.0)) return invalid_arg("Z has the same value everywhere, so no variogram can be fitted");
            if (const auto f = st::math::fit_variogram(lags, vr, max_lag)) {
                vfit = *f;
                if (vfit.at_largest_range && !power) {
                    warnings.push_back("The sample variogram does not level off within the area, so the fitted range is only the largest value tried and the sill is uncertain.");
                }
            } else {
                vfit.params.model = vr.model;
                vfit.params.nugget = vr.nugget.value_or(0.0);
                vfit.params.range = vr.range.value_or(power ? 1.0 : 0.5 * diag);
                vfit.params.scale = vr.scale   ? *vr.scale
                                    : vr.sill ? *vr.sill - vfit.params.nugget
                                    : power   ? z_stats.variance / std::pow(0.5 * diag, vfit.params.range)
                                              : z_stats.variance;
                warnings.push_back(power ? "The variogram could not be fitted; the power function was set to reach the sample variance at half the diagonal of the area."
                                         : "The variogram could not be fitted; the sample variance and half the diagonal of the area were used as sill and range.");
                st::math::assess_variogram(lags, vfit);
            }
        } else {
            vfit.params = {vr.model, nugget_in, power ? factor_in : sill_in - nugget_in, *vr.range};
            st::math::assess_variogram(lags, vfit);
        }
        const VariogramParams& vp = vfit.params;

        OrdinaryKriging engine;
        engine.x = std::move(aligned[0]);
        engine.y = std::move(aligned[1]);
        engine.z = std::move(aligned[2]);
        engine.params = vp;
        engine.level = power ? vp.gamma(std::hypot(std::max(xmax, gx.back()) - std::min(xmin, gx.front()), std::max(ymax, gy.back()) - std::min(ymin, gy.front())))
                             : vp.sill();
        engine.max_radius = req.option_double("MaxRadius", std::numeric_limits<double>::infinity());
        const int max_points = req.option_int("MaxPoints", 0), min_points = req.option_int("MinPoints", 0);
        engine.search = std::isfinite(engine.max_radius) || max_points > 0 || min_points > 0;
        if (max_points > 0) engine.max_points = static_cast<size_t>(max_points);
        engine.min_points = static_cast<size_t>(std::max(1, min_points));
        if (engine.min_points > engine.max_points) {
            if (max_points > 0) return invalid_arg("The minimum number of points is larger than the maximum");
            engine.max_points = engine.min_points;
        }
        // Rough count of operations, to refuse settings that would run for hours
        if (engine.search && static_cast<double>(nx * ny + std::min<size_t>(n, 5000)) * std::pow(static_cast<double>(std::min(n, engine.max_points)), 3) > 2e12) {
            return invalid_arg("Too many points per estimate for this grid; reduce the maximum number of points or the grid");
        }
        engine.fit();
        if (engine.local() && !engine.search) {
            warnings.push_back("With more than " + std::to_string(OrdinaryKriging::kGlobal) + " points every prediction uses the " +
                               std::to_string(OrdinaryKriging::kNear) + " nearest points only.");
        }

        // Exactness / LOOCV diagnostics
        const auto cv_err = engine.loocv_errors(job);
        double cv_me = 0.0, cv_mae = 0.0, cv_mse = 0.0, n_cv = 0.0;
        std::vector<double> cv_pred, cv_obs;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(cv_err[i])) continue;
            cv_pred.push_back(engine.z[i] - cv_err[i]);
            cv_obs.push_back(engine.z[i]);
            cv_me += cv_err[i];
            cv_mae += std::abs(cv_err[i]);
            cv_mse += cv_err[i] * cv_err[i];
            n_cv += 1.0;
        }
        cv_me /= n_cv;
        cv_mae /= n_cv;
        cv_mse /= n_cv;
        const double cv_rmse = std::sqrt(cv_mse);

        // Prediction and kriging variance; grid points outside the region stay empty
        std::vector<std::vector<double>> pred_grid(ny, std::vector<double>(nx, kNaN)), var_grid = pred_grid;
        std::vector<std::string> col_lbl(nx), row_lbl(ny);
        double pred_min = kNaN, pred_max = kNaN, var_max = kNaN;
        for (size_t ix = 0; ix < nx; ++ix) col_lbl[ix] = fmt_num(gx[ix], 4);
        for (size_t iy = 0; iy < ny; ++iy) {
            row_lbl[iy] = fmt_num(gy[iy], 4);
            for (size_t ix = 0; ix < nx; ++ix) {
                if (ix % 16 == 0) job.throw_if_cancelled();
                if (!region.contains(gx[ix], gy[iy])) continue;
                const auto [est, v] = engine.predict(gx[ix], gy[iy]);
                pred_grid[iy][ix] = est;
                var_grid[iy][ix] = v;
                pred_min = std::fmin(pred_min, est);
                pred_max = std::fmax(pred_max, est);
                var_max = std::fmax(var_max, v);
            }
        }
        if (std::isnan(pred_min)) warnings.push_back("No grid point lies inside the boundary; use a finer grid.");

        const auto [mid_est, mid_var] = engine.predict(0.5 * (xmin + xmax), 0.5 * (ymin + ymax));

        // Distances between observations
        double d_min = kNaN, d_max = kNaN, d_near = kNaN;
        if (constexpr size_t kMaxDistances = 10000; n <= kMaxDistances) {
            std::vector<double> nearest(n, std::numeric_limits<double>::infinity());
            double far = 0.0;
            for (size_t i = 0; i < n; ++i) {
                if (i % 256 == 0) job.throw_if_cancelled();
                for (size_t j = i + 1; j < n; ++j) {
                    const double d2 = (engine.x[i] - engine.x[j]) * (engine.x[i] - engine.x[j]) + (engine.y[i] - engine.y[j]) * (engine.y[i] - engine.y[j]);
                    nearest[i] = std::min(nearest[i], d2);
                    nearest[j] = std::min(nearest[j], d2);
                    far = std::max(far, d2);
                }
            }
            d_min = std::sqrt(*std::min_element(nearest.begin(), nearest.end()));
            d_max = std::sqrt(far);
            d_near = 0.0;
            for (double v : nearest) d_near += std::sqrt(v) / static_cast<double>(n);
        }

        ProcedureOutput out;
        out.warnings = warnings;
        out.procedure_id = "KRIGING";
        out.title = "Ordinary Kriging (" + vp.model + ")";
        out.scalars["n"] = static_cast<double>(n);
        out.scalars["nugget"] = vp.nugget;
        if (power) {
            out.scalars["power_factor"] = vp.scale;
            out.scalars["power_exponent"] = vp.range;
        } else {
            out.scalars["sill"] = vp.sill();
            out.scalars["range"] = vp.range;
        }
        out.scalars["variogram_r2"] = vfit.r_squared;
        out.scalars["variogram_rmse"] = vfit.rmse;
        out.scalars["cv_me"] = cv_me;
        out.scalars["cv_mae"] = cv_mae;
        out.scalars["cv_rmse"] = cv_rmse;
        out.scalars["pred_min"] = pred_min;
        out.scalars["pred_max"] = pred_max;
        out.scalars["center_pred"] = mid_est;
        out.scalars["center_var"] = mid_var;
        out.scalars["max_var"] = var_max;

        const std::string model_text = "nugget=" + fmt_num(vp.nugget) + (power ? ", factor=" + fmt_num(vp.scale) + ", exponent=" + fmt_num(vp.range)
                                                                              : ", sill=" + fmt_num(vp.sill()) + ", range=" + fmt_num(vp.range));
        out.analysis_summary = "2D Ordinary Kriging (" + vp.model + ", n=" + std::to_string(n) + ", " + model_text +
            "): LOOCV RMSE = " + fmt_num(cv_rmse) + ", MAE = " + fmt_num(cv_mae) + ".";

        const std::string weight_text = req.option_str("Weights", "CountsAndModel");
        if (req.output_enabled("summary")) {
            const auto span_text = [](double a, double b) { return fmt_num(a, 6) + " to " + fmt_num(b, 6); };
            TableOutput t;
            t.key = "summary";
            t.title = "Variogram Model & Cross-Validation Summary";
            t.headers = {"Metric", "Value"};
            t.rows = {
                {cell_str("Variogram Model"), cell_str(vp.model)},
                {cell_str("Sample Points"), cell_int(static_cast<int64_t>(n))},
                {cell_str("Nugget (C0)"), cell_num(vp.nugget)}
            };
            if (power) {
                t.rows.push_back({cell_str("Factor (w)"), cell_num(vp.scale)});
                t.rows.push_back({cell_str("Exponent"), cell_num(vp.range)});
            } else {
                t.rows.push_back({cell_str("Total Sill (C0+C1)"), cell_num(vp.sill())});
                t.rows.push_back({cell_str("Range (a)"), cell_num(vp.range)});
            }
            const std::vector<std::vector<CellValue>> rest = {
                {cell_str("Grid Size"), cell_str(std::to_string(nx) + " x " + std::to_string(ny))},
                {cell_str("LOOCV Mean Error"), cell_num(cv_me)},
                {cell_str("LOOCV MAE"), cell_num(cv_mae)},
                {cell_str("LOOCV RMSE"), cell_num(cv_rmse)},
                {cell_str("Grid Pred Min"), cell_num(pred_min)},
                {cell_str("Grid Pred Max"), cell_num(pred_max)},
                {cell_str("Max Kriging Variance"), cell_num(var_max)},
                {cell_str("Range of " + zc->name), cell_str(span_text(z_stats.minimum, z_stats.maximum))},
                {cell_str("Range of " + xc->name), cell_str(span_text(xmin, xmax))},
                {cell_str("Range of " + yc->name), cell_str(span_text(ymin, ymax))},
                {cell_str("Minimum Distance"), cell_num(d_min)},
                {cell_str("Maximum Distance"), cell_num(d_max)},
                {cell_str("Average Distance Between Nearest Neighbors"), cell_num(d_near)}
            };
            t.rows.insert(t.rows.end(), rest.begin(), rest.end());
            if (automatic) {
                t.footnotes.push_back("Variogram parameters that were not entered were fitted to the sample variogram by weighted least squares (weights: " +
                                      weight_text + ").");
            }
            if (engine.search) {
                t.footnotes.push_back("Each estimate uses at most " + std::to_string(engine.max_points) + " nearest points" +
                                      (std::isfinite(engine.max_radius) ? " within a distance of " + fmt_num(engine.max_radius, 6) + ", but at least " +
                                                                              std::to_string(engine.min_points) : "") + ".");
            }
            if (std::isnan(d_min)) t.footnotes.push_back("Distances between observations are not listed for more than 10000 points.");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("variogram") && !lags.empty()) {
            TableOutput t;
            t.key = "variogram";
            t.title = "Variogram for " + zc->name + " - " + vp.model + ": " + model_text;
            t.headers = {"Lag", "Sample Semivariance", "Pairs", "Model Semivariance", "Residual"};
            double total = 0.0;
            for (const auto& l : lags) {
                t.rows.push_back({cell_num(l.h), cell_num(l.gamma), cell_int(static_cast<int64_t>(l.pairs)), cell_num(vp.gamma(l.h)), cell_num(l.gamma - vp.gamma(l.h))});
                total += l.pairs;
            }
            t.rows.push_back({cell_str("Total"), std::monostate{}, cell_int(static_cast<int64_t>(total)), std::monostate{}, std::monostate{}});
            t.footnotes.push_back("R-squared = " + fmt_num(100.0 * vfit.r_squared, 6) + "%, RMSE = " + fmt_num(vfit.rmse, 6) +
                                  (automatic ? " (weighted; weights: " + weight_text + ")." : " (weighted by the number of pairs)."));
            if (n > 2000) t.footnotes.push_back("An evenly spaced subset of at most 2000 points was used.");
            out.tables.push_back(std::move(t));
        }

        if (req.output_enabled("kriging_table", false)) {
            TableOutput t;
            t.key = "kriging_table";
            t.title = "Kriging Table for " + zc->name;
            t.headers = {xc->name, yc->name, zc->name, "Variance"};
            for (size_t ix = 0; ix < nx; ++ix) {
                for (size_t iy = 0; iy < ny; ++iy) {
                    if (std::isnan(pred_grid[iy][ix])) continue;
                    t.rows.push_back({cell_num(gx[ix]), cell_num(gy[iy]), cell_num(pred_grid[iy][ix]), cell_num(var_grid[iy][ix])});
                }
            }
            out.tables.push_back(std::move(t));
        }

        const auto location_plot = [&](const char* key, const std::string& title) {
            PlotSpec p;
            p.key = key;
            p.title = title;
            p.x_label = xc->name;
            p.y_label = yc->name;
            PlotSeries s{"Observations", PlotKind::Scatter, engine.x, engine.y};
            s.show_markers = true; s.show_line = false; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            return p;
        };
        if (req.output_enabled("location_plot")) {
            PlotSpec p = location_plot("location_plot", "Locations of the Observations");
            if (!region.x.empty()) {
                PlotSeries b{"Boundary", PlotKind::Line, region.x, region.y};
                b.x.push_back(region.x.front());
                b.y.push_back(region.y.front());
                b.show_line = true; b.show_markers = false; b.color = "#64748B";
                p.series.push_back(std::move(b));
            }
            out.plots.push_back(std::move(p));
        }
        if (req.output_enabled("scatter3d", false)) {
            PlotSpec p = location_plot("scatter3d", "3-D Scatterplot of " + zc->name);
            p.kind = PlotKind::Bubble;
            p.z_label = zc->name;
            auto& s = p.series.front();
            s.name = zc->name;
            s.kind = PlotKind::Bubble;
            s.z = engine.z;
            const double span = z_stats.maximum > z_stats.minimum ? z_stats.maximum - z_stats.minimum : 1.0;
            for (double v : s.z) s.size.push_back(6.0 + 18.0 * (v - z_stats.minimum) / span);
            out.plots.push_back(std::move(p));
        }

        if (req.output_enabled("variogram_plot") && !lags.empty()) {
            PlotSpec p;
            p.key = "variogram_plot";
            p.title = "Sample Variogram and Model";
            p.kind = PlotKind::Scatter;
            p.x_label = "Distance";
            p.y_label = "Semivariance";
            PlotSeries pts;
            pts.name = "Sample";
            pts.kind = PlotKind::Scatter;
            for (const auto& l : lags) {
                pts.x.push_back(l.h);
                pts.y.push_back(l.gamma);
            }
            pts.show_markers = true; pts.show_line = false; pts.color = "#2563EB";
            PlotSeries line;
            line.name = "Model (" + vp.model + ")";
            line.kind = PlotKind::Line;
            for (int i = 0; i <= 60; ++i) {
                const double h = max_lag * static_cast<double>(i) / 60.0;
                line.x.push_back(h);
                line.y.push_back(vp.gamma(h));
            }
            line.show_line = true; line.show_markers = false; line.color = "#DC2626";
            p.series.push_back(std::move(pts));
            p.series.push_back(std::move(line));
            out.plots.push_back(std::move(p));
        }

        const auto map = [&](const char* key, const char* title, PlotKind kind, const std::vector<std::vector<double>>& values, const std::string& z_label) {
            PlotSpec p;
            p.key = key;
            p.title = title;
            p.kind = kind;
            p.x_label = xc->name;
            p.y_label = yc->name;
            p.z_label = z_label;
            p.matrix = values;
            p.col_labels = col_lbl;
            p.row_labels = row_lbl;
            p.has_x_bounds = true; p.x_min = gx.front(); p.x_max = gx.back();
            p.has_y_bounds = true; p.y_min = gy.front(); p.y_max = gy.back();
            out.plots.push_back(std::move(p));
        };
        if (req.output_enabled("prediction_map")) map("prediction_map", "Ordinary Kriging Prediction Surface", PlotKind::Heatmap, pred_grid, zc->name);
        if (req.output_enabled("prediction_surface", false)) map("prediction_surface", "Perspective Diagram of the Kriging Prediction", PlotKind::Surface3D, pred_grid, zc->name);
        if (req.output_enabled("variance_map")) map("variance_map", "Ordinary Kriging Estimation Variance", PlotKind::Heatmap, var_grid, "Variance");
        if (req.output_enabled("variance_surface", false)) map("variance_surface", "Perspective Diagram of the Kriging Variance", PlotKind::Surface3D, var_grid, "Variance");

        if (req.output_enabled("cv_plot")) {
            PlotSpec p;
            p.key = "cv_plot";
            p.title = "Leave-One-Out Cross-Validation: Observed vs. Predicted";
            p.kind = PlotKind::Scatter;
            p.x_label = "Predicted " + zc->name;
            p.y_label = "Observed " + zc->name;
            PlotSeries s{"LOOCV", PlotKind::Scatter, cv_pred, cv_obs};
            s.show_markers = true; s.show_line = false; s.color = "#2563EB";
            p.series.push_back(std::move(s));
            out.plots.push_back(std::move(p));
        }

        return out;
    }
};

}  // namespace

void register_forecast_life_kriging(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<KrigingProcedure>());
}

}  // namespace st::proc::fl_detail
