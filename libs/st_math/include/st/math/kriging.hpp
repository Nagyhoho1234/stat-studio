#pragma once
// =============================================================================
//  st/math/kriging.hpp — sample variogram, variogram models and ordinary kriging in two dimensions
// =============================================================================

#include "st/core/job.hpp"
#include "st/core/types.hpp"

#include <Eigen/Dense>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace st::math {

// gamma(h) = nugget + scale * shape(h) for h > 0 and 0 at h = 0. `scale` is the partial sill, or
// the factor w of the power function. `range` is a, or the exponent of the power function.
struct VariogramParams {
    std::string model{"spherical"};  // circular, exponential, gaussian, pentaspherical, power, spherical
    double nugget{0.0};
    double scale{1.0};
    double range{1.0};

    [[nodiscard]] bool bounded() const { return model != "power"; }
    [[nodiscard]] double sill() const { return bounded() ? nugget + scale : std::numeric_limits<double>::quiet_NaN(); }
    [[nodiscard]] double shape(double h) const;
    [[nodiscard]] double gamma(double h) const { return nugget + scale * shape(h); }  // limit for h -> 0 included
};

struct VariogramLag {
    double h{0.0};
    double gamma{0.0};  // half the mean squared difference
    double pairs{0.0};
};

// increment > 0: lags increment, 2 increment, ... up to max_lag, each with the pairs whose distance is
// within half an increment. Otherwise 15 classes up to max_lag at the mean distance of their pairs.
[[nodiscard]] std::vector<VariogramLag> sample_variogram(const std::vector<double>& x, const std::vector<double>& y,
                                                         const std::vector<double>& z, double max_lag, double increment,
                                                         const st::core::JobContext& job);

struct VariogramFit {
    VariogramParams params;
    std::vector<double> weights;  // of the final round
    int n_estimated{0};
    bool at_largest_range{false};
    double r_squared{std::numeric_limits<double>::quiet_NaN()};       // weighted
    double rmse{std::numeric_limits<double>::quiet_NaN()};            // weighted, divided by lags minus estimated parameters
};

// Weighted least squares. Unset members of the request are estimated. Weights (Kriging.md, equations
// 9-11): none, counts, model, countsandmodel, countssampleandmodel.
struct VariogramRequest {
    std::string model{"spherical"};
    std::string weights{"countsandmodel"};
    std::optional<double> nugget{0.0}, scale, sill, range;  // sill = nugget + scale
    bool allow_pure_nugget{false};  // accept an estimated nugget with scale 0; otherwise that counts as no fit
};
[[nodiscard]] std::optional<VariogramFit> fit_variogram(const std::vector<VariogramLag>& lags, const VariogramRequest& request, double max_lag);

// R-squared and root mean squared error of given parameters
void assess_variogram(const std::vector<VariogramLag>& lags, VariogramFit& fit);

// Ordinary kriging. Up to `global_limit` points one system with all data is solved; larger data sets and
// explicit neighbourhood settings (`search`) use the nearest points of every target.
class OrdinaryKriging {
public:
    static constexpr std::size_t kGlobal = 1000;
    static constexpr std::size_t kNear = 48;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    VariogramParams params;
    double level{1.0};  // covariance at h = 0; for the power function any large enough constant gives the same result
    bool search{false};
    double max_radius{std::numeric_limits<double>::infinity()};
    std::size_t min_points{1}, max_points{kNear};  // min_points nearest points are used even outside the radius
    std::size_t global_limit{kGlobal};

    [[nodiscard]] bool local() const { return search || x.size() > global_limit; }

    // Factorizes the all-data system; call after the members are set and before the functions below
    void fit();

    // Prediction and kriging variance; `skip` leaves one data point out (neighbourhoods only).
    [[nodiscard]] std::pair<double, double> predict(double px, double py, std::size_t skip = static_cast<std::size_t>(-1)) const;

    // Leave-one-out errors: from the inverse of the all-data system (Dubrule), or by direct
    // re-prediction with neighbourhoods. Points beyond the first 5000 evenly spaced ones stay NaN.
    [[nodiscard]] std::vector<double> loocv_errors(const st::core::JobContext& job) const;

private:
    Eigen::PartialPivLU<Eigen::MatrixXd> lu;  // all-data system

    [[nodiscard]] double covariance(double h) const { return h <= 0.0 ? level : level - params.gamma(h); }
    [[nodiscard]] Eigen::MatrixXd system(const std::vector<std::size_t>& idx) const;
    [[nodiscard]] std::pair<double, double> solve_at(double px, double py, const std::vector<std::size_t>& idx,
                                                     const Eigen::PartialPivLU<Eigen::MatrixXd>& sys) const;
};

// Points at the same location make the kriging system singular: each such location is replaced by the
// mean of its values. Returns the number of points that were merged; the order is kept if there are none.
std::size_t merge_same_locations(std::vector<double>& x, std::vector<double>& y, std::vector<double>& z);

// Closed polygon that limits the kriged region; points on the border count as inside. Empty: no limit.
struct KrigingRegion {
    std::vector<double> x, y;  // corner points, the first one not repeated
    bool was_open{false};      // the last point given differed from the first

    [[nodiscard]] bool contains(double px, double py) const;
};

// From the corner points in order; rows without both coordinates are skipped.
[[nodiscard]] st::core::Result<KrigingRegion> make_kriging_region(const std::vector<double>& x, const std::vector<double>& y);

}  // namespace st::math
