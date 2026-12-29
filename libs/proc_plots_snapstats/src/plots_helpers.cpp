#include "plots_helpers.hpp"

#include "st/math/linalg.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

namespace st::proc::ps {

std::string fmt_num(double v, int sig) {
    if (std::isnan(v)) return "n/a";
    if (std::isinf(v)) return v > 0.0 ? "inf" : "-inf";
    if (v == 0.0) return "0";
    std::ostringstream oss;
    oss << std::setprecision(sig) << v;
    return oss.str();
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

std::string to_upper_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    }
    return out;
}

st::core::Result<double> confidence_level(const st::engine::ProcedureRequest& req) {
    const double raw = req.option_double("confidence", 95.0);
    const double level = raw >= 1.0 ? raw / 100.0 : raw;
    if (!(level > 0.0 && level < 1.0)) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Confidence level must be between 0 and 100 percent.");
    }
    return level;
}

st::core::Result<int> bounded_int(const st::engine::ProcedureRequest& req, const char* key,
                                  int fallback, int lo, int hi) {
    const int v = req.option_int(key, fallback);
    if (v < lo || v > hi) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    std::string("Option '") + key + "' must be between " + std::to_string(lo) +
                                        " and " + std::to_string(hi) + " (got " + std::to_string(v) + ").");
    }
    return v;
}

bool negligible_spread(double spread, double magnitude) noexcept {
    return !(spread > 1e-14 * std::abs(magnitude));
}

double t_ratio(double diff, double se, double magnitude) noexcept {
    if (!negligible_spread(se, magnitude)) return diff / se;
    if (negligible_spread(std::abs(diff), magnitude)) return kNaN;
    return diff > 0.0 ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
}

double max_abs(const std::vector<double>& v) noexcept {
    double m = 0.0;
    for (double x : v) m = std::max(m, std::abs(x));
    return m;
}

bool is_constant(const std::vector<double>& v) {
    return st::math::effectively_constant(v);
}

std::string conclude(double p, double alpha, const char* reject, const char* accept) {
    if (std::isnan(p)) return "Not computable";
    return p < alpha ? reject : accept;
}

double pearson_or_nan(const std::vector<double>& x, const std::vector<double>& y) {
    if (x.size() < 2 || is_constant(x) || is_constant(y)) return kNaN;
    return st::math::correlation_pearson(x, y);
}

double spearman_or_nan(const std::vector<double>& x, const std::vector<double>& y) {
    if (x.size() < 2 || is_constant(x) || is_constant(y)) return kNaN;
    return st::math::spearman_rho(x, y);
}

NormalityTests normality_tests(const std::vector<double>& x) {
    NormalityTests t;
    if (x.size() < 3) {
        t.note = "Normality tests need at least 3 observations.";
        return t;
    }
    if (is_constant(x)) {
        t.note = "Normality tests are not computable: the data have no variation.";
        return t;
    }
    if (x.size() > 5000) {
        t.note = "Shapiro-Wilk is not computed for more than 5000 observations; use Anderson-Darling.";
    } else {
        const auto sw = st::math::shapiro_wilk_test(x);
        t.w = sw.statistic;
        t.w_p = sw.p_value;
    }
    const auto ad = st::math::anderson_darling_normal(x);
    t.a2_star = ad.a2_star;
    t.a2_p = ad.p_value;
    return t;
}

void note_dropped(st::engine::ProcedureOutput& out, std::size_t n, const std::string& where) {
    if (n == 0) return;
    out.warnings.push_back(std::to_string(n) + (n == 1 ? " row" : " rows") + " with missing values ignored" +
                           (where.empty() ? "." : " (" + where + ")."));
}

const char* palette_color(std::size_t idx) noexcept {
    static constexpr const char* kColors[] = {
        "#2563EB", "#DC2626", "#16A34A", "#D97706",
        "#7C3AED", "#0891B2", "#DB2777", "#65A30D",
        "#475569", "#EA580C", "#0D9488", "#9333EA"
    };
    return kColors[idx % (sizeof(kColors) / sizeof(kColors[0]))];
}

std::string pick_input(const st::engine::ProcedureRequest& req,
                       std::initializer_list<const char*> keys) {
    for (const char* k : keys) {
        auto v = req.input_str(k);
        if (!v.empty()) return v;
    }
    return {};
}

std::vector<std::string> pick_input_list(const st::engine::ProcedureRequest& req,
                                         std::initializer_list<const char*> keys) {
    for (const char* k : keys) {
        auto v = req.input_list(k);
        if (!v.empty()) return v;
    }
    return {};
}

st::core::Result<const st::model::Column*> resolve_optional(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    std::initializer_list<const char*> keys) {
    const std::string name = pick_input(req, keys);
    if (name.empty()) return static_cast<const st::model::Column*>(nullptr);
    const auto* c = db.resolve_column(name);
    if (!c) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + name);
    }
    return c;
}

st::core::Result<NumCol> get_numeric_col(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::string& col_name) {
    if (col_name.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Missing required numeric column name.");
    }
    const auto* col = db.resolve_column(col_name);
    if (!col) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column not found: " + col_name);
    }
    if (col->type == st::model::ColumnType::Text) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column is not numeric: " + col_name);
    }
    NumCol out;
    out.name = col->name;
    out.units = col->units;
    out.total_rows = col->size();
    out.values.reserve(out.total_rows);
    out.row_indices.reserve(out.total_rows);
    for (std::size_t r = 0; r < out.total_rows; ++r) {
        if (req.is_row_excluded(r)) continue;
        const double v = col->as_double(r);
        if (st::core::is_finite_data(v)) {
            out.values.push_back(v);
            out.row_indices.push_back(r);
        } else {
            ++out.missing_count;
        }
    }
    return out;
}

st::core::Result<MultiNum> get_multi_numeric(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::vector<std::string>& col_names) {
    if (col_names.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "No numeric columns specified.");
    }
    std::vector<const st::model::Column*> ptrs;
    ptrs.reserve(col_names.size());
    std::size_t max_rows = 0;
    MultiNum out;
    for (const auto& name : col_names) {
        const auto* c = db.resolve_column(name);
        if (!c) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Column not found: " + name);
        }
        if (c->type == st::model::ColumnType::Text) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Column is not numeric: " + name);
        }
        ptrs.push_back(c);
        out.names.push_back(c->name);
        max_rows = std::max(max_rows, c->size());
    }
    out.total_rows = max_rows;
    out.cols.resize(ptrs.size());
    for (std::size_t r = 0; r < max_rows; ++r) {
        if (req.is_row_excluded(r)) continue;
        bool ok = true;
        for (const auto* c : ptrs) {
            if (!st::core::is_finite_data(c->as_double(r))) {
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
    return out;
}

st::core::Result<CatCol> get_category_col(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::string& col_name) {
    if (col_name.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Missing required categorical column name.");
    }
    const auto* col = db.resolve_column(col_name);
    if (!col) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Column not found: " + col_name);
    }
    CatCol out;
    out.name = col->name;
    for (std::size_t r = 0; r < col->size(); ++r) {
        if (req.is_row_excluded(r)) continue;
        if (col->is_missing(r)) {
            ++out.missing_count;
            continue;
        }
        out.values.push_back(col->as_string(r));
        out.row_indices.push_back(r);
    }
    return out;
}

st::core::Result<GroupedNum> get_grouped_numeric(
    const st::model::DataBook& db,
    const st::engine::ProcedureRequest& req,
    const std::string& data_col,
    const std::string& group_col) {
    const auto* dc = db.resolve_column(data_col);
    const auto* gc = db.resolve_column(group_col);
    if (!dc) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Data column not found: " + data_col);
    }
    if (!gc) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Group column not found: " + group_col);
    }
    if (dc->type == st::model::ColumnType::Text) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Data column is not numeric: " + data_col);
    }
    GroupedNum out;
    out.data_name = dc->name;
    out.group_name = gc->name;
    const std::size_t n = std::min(dc->size(), gc->size());
    for (std::size_t r = 0; r < n; ++r) {
        if (req.is_row_excluded(r)) continue;
        const double v = dc->as_double(r);
        if (!st::core::is_finite_data(v) || gc->is_missing(r)) {
            ++out.missing_count;
            continue;
        }
        const std::string g = gc->as_string(r);
        if (out.groups.find(g) == out.groups.end()) {
            out.order.push_back(g);
        }
        out.groups[g].push_back(v);
    }
    if (out.order.empty()) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "No valid grouped observations found.");
    }
    return out;
}

double CubicSplineModel::eval(double xq) const noexcept {
    if (x.empty()) return 0.0;
    if (x.size() == 1) return a[0];
    std::size_t i = 0;
    if (xq <= x.front()) {
        i = 0;
    } else if (xq >= x.back()) {
        i = x.size() - 2;
    } else {
        auto it = std::upper_bound(x.begin(), x.end(), xq);
        i = static_cast<std::size_t>(std::distance(x.begin(), it)) - 1;
        if (i >= x.size() - 1) i = x.size() - 2;
    }
    const double dx = xq - x[i];
    return a[i] + b[i] * dx + c[i] * dx * dx + d[i] * dx * dx * dx;
}

double CubicSplineModel::deriv(double xq) const noexcept {
    if (x.size() < 2) return 0.0;
    std::size_t i = 0;
    if (xq <= x.front()) {
        i = 0;
    } else if (xq >= x.back()) {
        i = x.size() - 2;
    } else {
        auto it = std::upper_bound(x.begin(), x.end(), xq);
        i = static_cast<std::size_t>(std::distance(x.begin(), it)) - 1;
        if (i >= x.size() - 1) i = x.size() - 2;
    }
    const double dx = xq - x[i];
    return b[i] + 2.0 * c[i] * dx + 3.0 * d[i] * dx * dx;
}

st::core::Result<CubicSplineModel> fit_natural_cubic_spline(
    const std::vector<double>& x_in,
    const std::vector<double>& y_in) {
    const std::size_t m = std::min(x_in.size(), y_in.size());
    if (m < 3) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "At least 3 points are required for cubic spline interpolation.");
    }
    std::vector<std::pair<double, double>> pts;
    pts.reserve(m);
    for (std::size_t i = 0; i < m; ++i) {
        if (std::isfinite(x_in[i]) && std::isfinite(y_in[i])) {
            pts.emplace_back(x_in[i], y_in[i]);
        }
    }
    std::sort(pts.begin(), pts.end(), [](const auto& p1, const auto& p2) {
        return p1.first < p2.first;
    });

    // Collapse duplicate x values by averaging y.
    std::vector<double> xs;
    std::vector<double> ys;
    for (std::size_t i = 0; i < pts.size();) {
        std::size_t j = i + 1;
        double sum_y = pts[i].second;
        while (j < pts.size() && pts[j].first == pts[i].first) {
            sum_y += pts[j].second;
            ++j;
        }
        xs.push_back(pts[i].first);
        ys.push_back(sum_y / static_cast<double>(j - i));
        i = j;
    }
    const std::size_t n = xs.size();
    if (n < 3) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "At least 3 distinct X values are required for cubic spline.");
    }

    const std::size_t nm1 = n - 1;
    std::vector<double> h(nm1, 0.0);
    for (std::size_t i = 0; i < nm1; ++i) h[i] = xs[i + 1] - xs[i];

    std::vector<double> alpha(nm1, 0.0);
    for (std::size_t i = 1; i < nm1; ++i) {
        alpha[i] = (3.0 / h[i]) * (ys[i + 1] - ys[i]) - (3.0 / h[i - 1]) * (ys[i] - ys[i - 1]);
    }

    std::vector<double> l(n, 1.0), mu(n, 0.0), z(n, 0.0);
    for (std::size_t i = 1; i < nm1; ++i) {
        l[i] = 2.0 * (xs[i + 1] - xs[i - 1]) - h[i - 1] * mu[i - 1];
        mu[i] = h[i] / l[i];
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
    }

    CubicSplineModel model;
    model.x = std::move(xs);
    model.a = ys;
    model.b.assign(nm1, 0.0);
    model.c.assign(n, 0.0);
    model.d.assign(nm1, 0.0);

    for (std::size_t idx = nm1; idx-- > 0;) {
        model.c[idx] = z[idx] - mu[idx] * model.c[idx + 1];
        model.b[idx] = (model.a[idx + 1] - model.a[idx]) / h[idx]
                       - h[idx] * (model.c[idx + 1] + 2.0 * model.c[idx]) / 3.0;
        model.d[idx] = (model.c[idx + 1] - model.c[idx]) / (3.0 * h[idx]);
    }
    return model;
}

BivariateKde compute_bivariate_kde(
    const std::vector<double>& x,
    const std::vector<double>& y,
    std::size_t nx,
    std::size_t ny,
    double bw_scale,
    const st::core::JobContext* job) {
    BivariateKde res;
    const std::size_t n = std::min(x.size(), y.size());
    if (n == 0 || nx < 2 || ny < 2) return res;

    const auto sx = st::math::compute_summary_stats(x);
    const auto sy = st::math::compute_summary_stats(y);
    const double nd = static_cast<double>(n);
    const double factor = std::pow(nd, -1.0 / 6.0);
    const double scale = (bw_scale > 0.0 && std::isfinite(bw_scale)) ? bw_scale : 1.0;

    res.hx = (sx.stddev > 0.0 ? sx.stddev : 1.0) * factor * scale;
    res.hy = (sy.stddev > 0.0 ? sy.stddev : 1.0) * factor * scale;

    const double xmin = sx.minimum - 1.5 * res.hx;
    const double xmax = sx.maximum + 1.5 * res.hx;
    const double ymin = sy.minimum - 1.5 * res.hy;
    const double ymax = sy.maximum + 1.5 * res.hy;

    res.gx.resize(nx);
    res.gy.resize(ny);
    for (std::size_t i = 0; i < nx; ++i) {
        res.gx[i] = xmin + (xmax - xmin) * static_cast<double>(i) / static_cast<double>(nx - 1);
    }
    for (std::size_t j = 0; j < ny; ++j) {
        res.gy[j] = ymin + (ymax - ymin) * static_cast<double>(j) / static_cast<double>(ny - 1);
    }

    res.density.assign(ny, std::vector<double>(nx, 0.0));
    const double norm = 1.0 / (2.0 * kPi * nd * res.hx * res.hy);
    for (std::size_t j = 0; j < ny; ++j) {
        if (job) job->throw_if_cancelled();
        for (std::size_t i = 0; i < nx; ++i) {
            double acc = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                const double ux = (res.gx[i] - x[k]) / res.hx;
                const double uy = (res.gy[j] - y[k]) / res.hy;
                acc += std::exp(-0.5 * (ux * ux + uy * uy));
            }
            res.density[j][i] = norm * acc;
        }
    }
    return res;
}

static double spherical_cov(double h, double nugget, double sill, double range) noexcept {
    const double c1 = std::max(0.0, sill - nugget);
    if (h <= 1e-12 * range) return sill;
    if (h >= range) return 0.0;
    const double r = h / range;
    return c1 * (1.0 - 1.5 * r + 0.5 * r * r * r);
}

namespace {

struct SphericalFit {
    double nugget{0.0}, sill{0.0}, range{0.0};
    bool ok{false};
};

// Weighted least squares fit of a spherical model to the empirical semivariogram.
SphericalFit fit_spherical(const std::vector<double>& x, const std::vector<double>& y,
                           const std::vector<double>& z, double span) {
    SphericalFit best;
    constexpr std::size_t kLags = 12;
    constexpr std::size_t kMaxPoints = 1500;  // pairs grow with n^2; the variogram needs no more
    const double max_h = 0.5 * span;
    const std::size_t step = x.size() > kMaxPoints ? (x.size() + kMaxPoints - 1) / kMaxPoints : 1;
    std::vector<double> sum_h(kLags, 0.0), sum_g(kLags, 0.0), cnt(kLags, 0.0);
    for (std::size_t i = 0; i < x.size(); i += step) {
        for (std::size_t j = i + step; j < x.size(); j += step) {
            const double h = std::hypot(x[i] - x[j], y[i] - y[j]);
            if (h <= 0.0 || h > max_h) continue;
            const auto k = std::min(kLags - 1, static_cast<std::size_t>(h / max_h * static_cast<double>(kLags)));
            sum_h[k] += h;
            sum_g[k] += 0.5 * (z[i] - z[j]) * (z[i] - z[j]);
            cnt[k] += 1.0;
        }
    }
    std::vector<double> lag, gam, wt;
    double pairs = 0.0;
    for (std::size_t k = 0; k < kLags; ++k) {
        if (cnt[k] <= 0.0) continue;
        lag.push_back(sum_h[k] / cnt[k]);
        gam.push_back(sum_g[k] / cnt[k]);
        wt.push_back(cnt[k] / (lag.back() * lag.back()));
        pairs += cnt[k];
    }
    if (lag.size() < 4 || pairs < 30.0) return best;

    double best_err = std::numeric_limits<double>::infinity();
    for (int ir = 1; ir <= 80; ++ir) {
        const double range = 0.025 * static_cast<double>(ir) * span;
        double sw = 0, sf = 0, sff = 0, sg = 0, sfg = 0;
        std::vector<double> f(lag.size());
        for (std::size_t k = 0; k < lag.size(); ++k) {
            const double r = std::min(1.0, lag[k] / range);
            f[k] = 1.5 * r - 0.5 * r * r * r;
            sw += wt[k];
            sf += wt[k] * f[k];
            sff += wt[k] * f[k] * f[k];
            sg += wt[k] * gam[k];
            sfg += wt[k] * f[k] * gam[k];
        }
        // gamma = c0 + c1 f(h) with c0, c1 >= 0: try the free fit, then both boundaries.
        const double det = sw * sff - sf * sf;
        std::vector<std::pair<double, double>> cand = {{0.0, sfg / sff}, {sg / sw, 0.0}};
        if (det > 1e-12 * sw * sff) cand.emplace_back((sff * sg - sf * sfg) / det, (sw * sfg - sf * sg) / det);
        for (const auto& [c0, c1] : cand) {
            if (c0 < 0.0 || c1 < 0.0) continue;
            double err = 0.0;
            for (std::size_t k = 0; k < lag.size(); ++k) {
                const double d = gam[k] - c0 - c1 * f[k];
                err += wt[k] * d * d;
            }
            if (err < best_err) {
                best_err = err;
                best = {c0, c0 + c1, range, c0 + c1 > 0.0};
            }
        }
    }
    return best;
}

}  // namespace

st::core::Result<KrigingGrid> compute_ordinary_kriging(
    const std::vector<double>& px,
    const std::vector<double>& py,
    const std::vector<double>& pz,
    std::size_t nx,
    std::size_t ny,
    double nugget_in,
    double sill_in,
    double range_in,
    const st::core::JobContext* job) {
    const std::size_t n = std::min({px.size(), py.size(), pz.size()});
    if (n < 3) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "At least 3 spatial points are required for kriging.");
    }
    if (is_constant(px) || is_constant(py)) {
        return st::core::make_error(st::core::ErrorCode::InsufficientData,
                                    "Kriging needs locations that vary in both X and Y.");
    }
    const auto sx = st::math::compute_summary_stats(px);
    const auto sy = st::math::compute_summary_stats(py);
    const auto sz = st::math::compute_summary_stats(pz);
    const double span = std::hypot(sx.range, sy.range);

    KrigingGrid grid;
    const bool flat = is_constant(pz);
    const SphericalFit fit = flat ? SphericalFit{} : fit_spherical(px, py, pz, span);
    grid.fitted = fit.ok;
    grid.sill = sill_in > 0.0 ? sill_in : (fit.ok ? fit.sill : sz.variance);
    grid.nugget = nugget_in >= 0.0 ? nugget_in : (fit.ok ? fit.nugget : 0.1 * grid.sill);
    grid.range = range_in > 0.0 ? range_in : (fit.ok ? fit.range : 0.5 * span);
    if (nugget_in >= 0.0 && !flat && grid.nugget >= grid.sill) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Nugget (" + fmt_num(grid.nugget) + ") must be smaller than the sill (" +
                                        fmt_num(grid.sill) + ").");
    }
    if (nugget_in < 0.0) grid.nugget = std::min(grid.nugget, grid.sill);

    grid.gx.resize(nx);
    grid.gy.resize(ny);
    for (std::size_t i = 0; i < nx; ++i) {
        grid.gx[i] = sx.minimum + sx.range * static_cast<double>(i) / static_cast<double>(std::max<std::size_t>(1, nx - 1));
    }
    for (std::size_t j = 0; j < ny; ++j) {
        grid.gy[j] = sy.minimum + sy.range * static_cast<double>(j) / static_cast<double>(std::max<std::size_t>(1, ny - 1));
    }
    grid.z_hat.assign(ny, std::vector<double>(nx, sz.mean));
    grid.variance.assign(ny, std::vector<double>(nx, 0.0));
    if (flat) {
        grid.neighbours = n;
        return grid;
    }

    // Few points: one factorization for all nodes. Many points: every node uses its nearest neighbours,
    // so no observation is dropped from the data set.
    constexpr std::size_t kGlobalLimit = 250;
    constexpr std::size_t kNeighbours = 64;
    const bool global = n <= kGlobalLimit;
    grid.neighbours = global ? n : kNeighbours;
    std::vector<std::size_t> idx(n);
    std::iota(idx.begin(), idx.end(), std::size_t{0});

    auto factorize = [&](std::size_t m) {
        const auto dim = static_cast<Eigen::Index>(m + 1);
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(dim, dim);
        for (std::size_t i = 0; i < m; ++i) {
            const auto ei = static_cast<Eigen::Index>(i);
            for (std::size_t j = 0; j < m; ++j) {
                const double d = std::hypot(px[idx[i]] - px[idx[j]], py[idx[i]] - py[idx[j]]);
                double cov = spherical_cov(d, grid.nugget, grid.sill, grid.range) / grid.sill;
                if (i == j) cov += 1e-6;  // keeps duplicate locations solvable
                A(ei, static_cast<Eigen::Index>(j)) = cov;
            }
            A(ei, dim - 1) = 1.0;
            A(dim - 1, ei) = 1.0;
        }
        return Eigen::PartialPivLU<Eigen::MatrixXd>(A);
    };
    Eigen::PartialPivLU<Eigen::MatrixXd> lu;
    if (global) lu = factorize(n);

    std::vector<double> dist(n);
    for (std::size_t j = 0; j < ny; ++j) {
        if (job) job->throw_if_cancelled();
        for (std::size_t i = 0; i < nx; ++i) {
            if (!global) {
                for (std::size_t k = 0; k < n; ++k) dist[k] = std::hypot(grid.gx[i] - px[k], grid.gy[j] - py[k]);
                std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(kNeighbours), idx.end(),
                                 [&](std::size_t a, std::size_t b) {
                                     return dist[a] != dist[b] ? dist[a] < dist[b] : a < b;
                                 });
                lu = factorize(kNeighbours);
            }
            const std::size_t m = grid.neighbours;
            Eigen::VectorXd rhs(static_cast<Eigen::Index>(m + 1));
            for (std::size_t k = 0; k < m; ++k) {
                const double d = std::hypot(grid.gx[i] - px[idx[k]], grid.gy[j] - py[idx[k]]);
                rhs(static_cast<Eigen::Index>(k)) = spherical_cov(d, grid.nugget, grid.sill, grid.range) / grid.sill;
            }
            rhs(static_cast<Eigen::Index>(m)) = 1.0;
            const Eigen::VectorXd w = lu.solve(rhs);
            double est = 0.0;
            for (std::size_t k = 0; k < m; ++k) est += w(static_cast<Eigen::Index>(k)) * pz[idx[k]];
            if (!std::isfinite(est)) {
                return st::core::make_error(st::core::ErrorCode::SingularMatrix, "The kriging system could not be solved.");
            }
            grid.z_hat[j][i] = est;
            grid.variance[j][i] = std::max(0.0, grid.sill * (1.0 - w.dot(rhs)));
        }
    }
    return grid;
}

static CurveFitResult build_curve_eval(
    const std::string& name,
    const std::vector<double>& y_obs,
    const std::vector<double>& y_hat,
    double a, double b, double c, bool has_c,
    const std::string& eq,
    int k_params) {
    CurveFitResult r;
    r.model_name = name;
    r.a = a;
    r.b = b;
    r.c = c;
    r.has_c = has_c;
    r.equation = eq;
    const std::size_t n = std::min(y_obs.size(), y_hat.size());
    r.fitted = y_hat;
    r.residuals.resize(n, 0.0);
    double sum_y = 0.0;
    for (std::size_t i = 0; i < n; ++i) sum_y += y_obs[i];
    const double mean_y = sum_y / static_cast<double>(n);
    double sst = 0.0, sse = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        r.residuals[i] = y_obs[i] - y_hat[i];
        sse += r.residuals[i] * r.residuals[i];
        sst += (y_obs[i] - mean_y) * (y_obs[i] - mean_y);
    }
    r.sse = sse;
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) sum_sq += y_obs[i] * y_obs[i];
    const bool exact = sse <= 1e-26 * sum_sq;  // residuals are rounding noise
    r.r_squared = sst > 1e-26 * sum_sq ? (exact ? 1.0 : 1.0 - sse / sst) : kNaN;
    const int df_e = static_cast<int>(n) - k_params;
    const int df_r = k_params - 1;
    if (df_e > 0) {
        r.adj_r_squared = 1.0 - (1.0 - r.r_squared) * static_cast<double>(n - 1) / static_cast<double>(df_e);
        r.rmse = std::sqrt(sse / static_cast<double>(df_e));
        // A transformed model can fit worse than the mean on the original scale; F is undefined then.
        const double ssr = sst - sse;
        if (df_r > 0 && std::isfinite(r.r_squared) && ssr > 0.0) {
            r.f_stat = exact ? std::numeric_limits<double>::infinity()
                             : (ssr / static_cast<double>(df_r)) / (sse / static_cast<double>(df_e));
            r.p_value = st::math::f_sf(r.f_stat, static_cast<double>(df_r), static_cast<double>(df_e));
        }
    }
    return r;
}

CurveFitResult evaluate_single_curve(
    const std::string& model_name,
    const std::vector<double>& x,
    const std::vector<double>& y) {
    const std::size_t n = std::min(x.size(), y.size());
    CurveFitResult fail;
    fail.model_name = model_name;
    if (n < 3 || is_constant(x) || is_constant(y)) return fail;

    const std::string key = to_lower_ascii(model_name);
    bool all_x_pos = true, all_y_pos = true, all_x_nz = true, all_y_nz = true;
    for (std::size_t i = 0; i < n; ++i) {
        if (x[i] <= 0.0) all_x_pos = false;
        if (y[i] <= 0.0) all_y_pos = false;
        if (x[i] == 0.0) all_x_nz = false;
        if (y[i] == 0.0) all_y_nz = false;
    }

    // Coefficients that only carry rounding noise are shown as 0.
    const double y_mag = max_abs(y), x_mag = max_abs(x);
    auto clean = [&](double coef, double x_scale) { return std::abs(coef) * x_scale <= 1e-12 * y_mag ? 0.0 : coef; };
    bool lin_ok = true;
    auto fit_lin = [&](const Eigen::VectorXd& tx, const Eigen::VectorXd& ty) -> std::pair<double, double> {
        Eigen::MatrixXd X(static_cast<Eigen::Index>(n), 2);
        X.col(0).setOnes();
        X.col(1) = tx;
        auto res = st::math::fit_ols(X, ty, true);
        if (!res || !std::isfinite(res->beta(0)) || !std::isfinite(res->beta(1))) {
            lin_ok = false;
            return {0.0, 0.0};
        }
        return {res->beta(0), res->beta(1)};
    };

    Eigen::VectorXd vx(static_cast<Eigen::Index>(n));
    Eigen::VectorXd vy(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
        vx(static_cast<Eigen::Index>(i)) = x[i];
        vy(static_cast<Eigen::Index>(i)) = y[i];
    }
    std::vector<double> yhat(n, 0.0);

    if (key == "linear") {
        auto [a, b] = fit_lin(vx, vy);
        if (!lin_ok) return fail;
        for (std::size_t i = 0; i < n; ++i) yhat[i] = a + b * x[i];
        return build_curve_eval("Linear", y, yhat, a, b, 0.0, false,
                                "Y = " + fmt_num(clean(a, 1.0)) + " + " + fmt_num(clean(b, x_mag)) + "*X", 2);
    }
    if (key == "quadratic" && n >= 4) {
        Eigen::MatrixXd X(static_cast<Eigen::Index>(n), 3);
        for (std::size_t i = 0; i < n; ++i) {
            X(static_cast<Eigen::Index>(i), 0) = 1.0;
            X(static_cast<Eigen::Index>(i), 1) = x[i];
            X(static_cast<Eigen::Index>(i), 2) = x[i] * x[i];
        }
        auto res = st::math::fit_ols(X, vy, true);
        if (!res) return fail;
        const double a = res->beta(0), b = res->beta(1), c = res->beta(2);
        for (std::size_t i = 0; i < n; ++i) yhat[i] = a + b * x[i] + c * x[i] * x[i];
        return build_curve_eval("Quadratic", y, yhat, a, b, c, true,
                                "Y = " + fmt_num(clean(a, 1.0)) + " + " + fmt_num(clean(b, x_mag)) + "*X + " +
                                    fmt_num(clean(c, x_mag * x_mag)) + "*X^2", 3);
    }
    if (key == "exponential" && all_y_pos) {
        auto [a, b] = fit_lin(vx, vy.array().log().matrix());
        if (!lin_ok) return fail;
        for (std::size_t i = 0; i < n; ++i) yhat[i] = std::exp(std::clamp(a + b * x[i], -700.0, 700.0));
        return build_curve_eval("Exponential", y, yhat, a, b, 0.0, false,
                                "Y = exp(" + fmt_num(a) + " + " + fmt_num(b) + "*X)", 2);
    }
    if (key == "logarithmic" && all_x_pos) {
        auto [a, b] = fit_lin(vx.array().log().matrix(), vy);
        if (!lin_ok) return fail;
        for (std::size_t i = 0; i < n; ++i) yhat[i] = a + b * std::log(x[i]);
        return build_curve_eval("Logarithmic", y, yhat, a, b, 0.0, false,
                                "Y = " + fmt_num(a) + " + " + fmt_num(b) + "*ln(X)", 2);
    }
    if (key == "power" && all_x_pos && all_y_pos) {
        auto [la, b] = fit_lin(vx.array().log().matrix(), vy.array().log().matrix());
        if (!lin_ok) return fail;
        const double a = std::exp(std::clamp(la, -700.0, 700.0));
        for (std::size_t i = 0; i < n; ++i) yhat[i] = a * std::pow(x[i], b);
        return build_curve_eval("Power", y, yhat, a, b, 0.0, false,
                                "Y = " + fmt_num(a) + " * X^(" + fmt_num(b) + ")", 2);
    }
    if (key == "sqrt_x" && all_x_pos) {
        auto [a, b] = fit_lin(vx.array().sqrt().matrix(), vy);
        if (!lin_ok) return fail;
        for (std::size_t i = 0; i < n; ++i) yhat[i] = a + b * std::sqrt(x[i]);
        return build_curve_eval("Sqrt-X", y, yhat, a, b, 0.0, false,
                                "Y = " + fmt_num(a) + " + " + fmt_num(b) + "*sqrt(X)", 2);
    }
    if (key == "reciprocal_x" && all_x_nz) {
        auto [a, b] = fit_lin(vx.array().inverse().matrix(), vy);
        if (!lin_ok) return fail;
        for (std::size_t i = 0; i < n; ++i) yhat[i] = a + b / x[i];
        return build_curve_eval("Reciprocal-X", y, yhat, a, b, 0.0, false,
                                "Y = " + fmt_num(a) + " + " + fmt_num(b) + "/X", 2);
    }
    if (key == "s_curve" && all_x_nz && all_y_pos) {
        auto [a, b] = fit_lin(vx.array().inverse().matrix(), vy.array().log().matrix());
        if (!lin_ok) return fail;
        for (std::size_t i = 0; i < n; ++i) yhat[i] = std::exp(std::clamp(a + b / x[i], -700.0, 700.0));
        return build_curve_eval("S-Curve", y, yhat, a, b, 0.0, false,
                                "Y = exp(" + fmt_num(a) + " + " + fmt_num(b) + "/X)", 2);
    }
    if (key == "reciprocal_y" && all_y_nz) {
        auto [a, b] = fit_lin(vx, vy.array().inverse().matrix());
        if (!lin_ok) return fail;
        for (std::size_t i = 0; i < n; ++i) {
            const double denom = a + b * x[i];
            if (denom == 0.0) return fail;
            yhat[i] = 1.0 / denom;
        }
        return build_curve_eval("Reciprocal-Y", y, yhat, a, b, 0.0, false,
                                "Y = 1 / (" + fmt_num(a) + " + " + fmt_num(b) + "*X)", 2);
    }
    if (key == "double_reciprocal" && all_x_nz && all_y_nz) {
        auto [a, b] = fit_lin(vx.array().inverse().matrix(), vy.array().inverse().matrix());
        if (!lin_ok) return fail;
        for (std::size_t i = 0; i < n; ++i) {
            const double denom = a + b / x[i];
            if (denom == 0.0) return fail;
            yhat[i] = 1.0 / denom;
        }
        return build_curve_eval("Double Reciprocal", y, yhat, a, b, 0.0, false,
                                "Y = 1 / (" + fmt_num(a) + " + " + fmt_num(b) + "/X)", 2);
    }
    return fail;
}

std::vector<CurveFitResult> fit_curve_library(
    const std::vector<double>& x,
    const std::vector<double>& y) {
    static const char* kModels[] = {
        "linear", "quadratic", "exponential", "logarithmic", "power",
        "sqrt_x", "reciprocal_x", "s_curve", "reciprocal_y", "double_reciprocal"
    };
    std::vector<CurveFitResult> out;
    for (const char* m : kModels) {
        auto res = evaluate_single_curve(m, x, y);
        if (!res.equation.empty() && std::isfinite(res.r_squared)) {
            out.push_back(std::move(res));
        }
    }
    // Models that agree to 10 digits are ties; the stable sort then keeps the simpler one first.
    std::stable_sort(out.begin(), out.end(), [](const CurveFitResult& a, const CurveFitResult& b) {
        return std::round(a.r_squared * 1e10) > std::round(b.r_squared * 1e10);
    });
    return out;
}

CapabilityMetrics compute_capability(
    const std::vector<double>& x,
    bool has_lsl, double lsl,
    bool has_usl, double usl,
    bool has_target, double target,
    int subgroup_size,
    const std::vector<std::size_t>& row_indices) {
    CapabilityMetrics m;
    const auto s = st::math::compute_summary_stats(x);
    m.n = s.count;
    m.mean = s.mean;
    m.sigma_overall = s.stddev;
    m.sigma_within = s.stddev;
    m.has_lsl = has_lsl;
    m.has_usl = has_usl;
    m.lsl = lsl;
    m.usl = usl;
    std::size_t oob = 0;
    for (double v : x) {
        if ((has_lsl && v < lsl) || (has_usl && v > usl)) ++oob;
    }
    if (!x.empty()) m.pct_oob_obs = 100.0 * static_cast<double>(oob) / static_cast<double>(x.size());
    m.sigma_within = kNaN;
    if (s.count < 2 || is_constant(x)) return m;

    // Within-subgroup sigma: average moving range (individuals) or average of R/d2 (subgroups).
    static constexpr double kD2[] = {0.0, 1.128, 1.128, 1.693, 2.059, 2.326, 2.534, 2.704, 2.847, 2.970, 3.078};
    if (subgroup_size >= 2 && subgroup_size <= 10) {
        // Subgroups are blocks of consecutive datasheet rows, so excluded or missing rows do not shift them.
        const auto g = static_cast<std::size_t>(subgroup_size);
        std::map<std::size_t, std::vector<double>> blocks;
        for (std::size_t i = 0; i < x.size(); ++i) {
            blocks[(i < row_indices.size() ? row_indices[i] : i) / g].push_back(x[i]);
        }
        double sum = 0.0;
        std::size_t n_sub = 0;
        for (const auto& [id, v] : blocks) {
            (void)id;
            if (v.size() < 2) continue;
            const auto [mn, mx] = std::minmax_element(v.begin(), v.end());
            sum += (*mx - *mn) / kD2[v.size()];
            ++n_sub;
        }
        if (n_sub > 0) m.sigma_within = sum / static_cast<double>(n_sub);
    } else if (subgroup_size == 1) {
        double mr_sum = 0.0;
        for (std::size_t i = 1; i < x.size(); ++i) mr_sum += std::abs(x[i] - x[i - 1]);
        m.sigma_within = mr_sum / static_cast<double>(x.size() - 1) / 1.128;
    }
    const bool within_ok = m.sigma_within > 0.0;

    if (has_lsl && has_usl) {
        if (within_ok) m.cp = (usl - lsl) / (6.0 * m.sigma_within);
        m.pp = (usl - lsl) / (6.0 * m.sigma_overall);
        if (has_target) m.cpm = (usl - lsl) / (6.0 * std::hypot(m.sigma_overall, m.mean - target));
    }
    m.ppm_below = 0.0;
    m.ppm_above = 0.0;
    if (has_lsl) {
        if (within_ok) m.cpl = (m.mean - lsl) / (3.0 * m.sigma_within);
        m.ppl = (m.mean - lsl) / (3.0 * m.sigma_overall);
        m.ppm_below = 1e6 * st::math::normal_cdf((lsl - m.mean) / m.sigma_overall);
    }
    if (has_usl) {
        if (within_ok) m.cpu = (usl - m.mean) / (3.0 * m.sigma_within);
        m.ppu = (usl - m.mean) / (3.0 * m.sigma_overall);
        m.ppm_above = 1e6 * st::math::normal_cdf((m.mean - usl) / m.sigma_overall);
    }
    // fmin ignores the NaN of a missing side.
    m.cpk = std::fmin(m.cpl, m.cpu);
    m.ppk = std::fmin(m.ppl, m.ppu);
    m.ppm_total = m.ppm_below + m.ppm_above;
    if (m.ppm_total > 0.0 && m.ppm_total < 1e6) {
        m.z_bench = -st::math::normal_quantile(m.ppm_total / 1e6);
    }
    return m;
}

st::core::Result<SpecLimits> read_spec_limits(const st::engine::ProcedureRequest& req) {
    SpecLimits s;
    auto given = [&](const char* key) {
        return req.options.is_object() && req.options.contains(key) && !req.options[key].is_null() &&
               !(req.options[key].is_string() && req.options[key].get<std::string>().empty());
    };
    // Older projects store has_lsl/has_usl switches; an explicit false still turns the limit off.
    s.has_lsl = given("lsl") && req.option_bool("has_lsl", true);
    s.has_usl = given("usl") && req.option_bool("has_usl", true);
    s.has_target = given("target");
    s.lsl = req.option_double("lsl", kNaN);
    s.usl = req.option_double("usl", kNaN);
    s.target = req.option_double("target", kNaN);
    if ((s.has_lsl && !std::isfinite(s.lsl)) || (s.has_usl && !std::isfinite(s.usl)) ||
        (s.has_target && !std::isfinite(s.target))) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Specification limits must be numbers.");
    }
    if (!s.has_lsl && !s.has_usl) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Enter at least one specification limit (lsl or usl).");
    }
    if (s.has_lsl && s.has_usl && !(s.lsl < s.usl)) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "The lower specification limit must be smaller than the upper one.");
    }
    auto sg = bounded_int(req, "subgroup_size", 1, 1, 10);
    if (!sg) return sg.error();
    s.subgroup_size = *sg;
    return s;
}

std::vector<st::engine::OptionSpec> spec_limit_options() {
    using st::engine::OptionKind;
    return {
        {"lsl", "Lower Spec Limit (LSL)", OptionKind::Double, nullptr, 0, 0, false, {},
         "Lower specification limit; leave empty if there is none. At least one limit is required."},
        {"usl", "Upper Spec Limit (USL)", OptionKind::Double, nullptr, 0, 0, false, {},
         "Upper specification limit; leave empty if there is none. At least one limit is required."},
        {"target", "Nominal / Target", OptionKind::Double, nullptr, 0, 0, false, {},
         "Optional; Cpm is only calculated when a target is given."},
        {"has_lsl", "Use LSL", OptionKind::Bool, true, 0, 0, false, {}, "Off: ignore the lower limit"},
        {"has_usl", "Use USL", OptionKind::Bool, true, 0, 0, false, {}, "Off: ignore the upper limit"},
        {"subgroup_size", "Subgroup Size", OptionKind::Int, 1, 1, 10, true, {},
         "Consecutive rows per subgroup; 1 = individuals (moving range)"}
    };
}

OneWayAnova compute_one_way_anova(const std::vector<std::vector<double>>& groups) {
    OneWayAnova a;
    std::vector<std::size_t> ns;
    std::vector<double> means;
    double grand_sum = 0.0;
    int total_n = 0;
    for (const auto& g : groups) {
        if (g.empty()) continue;
        double s = 0.0;
        for (double v : g) s += v;
        ns.push_back(g.size());
        means.push_back(s / static_cast<double>(g.size()));
        grand_sum += s;
        total_n += static_cast<int>(g.size());
    }
    a.k = static_cast<int>(ns.size());
    a.n_total = total_n;
    if (a.k < 2 || total_n <= a.k) return a;
    const double grand_mean = grand_sum / static_cast<double>(total_n);

    std::size_t gi = 0;
    for (const auto& g : groups) {
        if (g.empty()) continue;
        a.ss_between += static_cast<double>(g.size()) * (means[gi] - grand_mean) * (means[gi] - grand_mean);
        for (double v : g) {
            a.ss_within += (v - means[gi]) * (v - means[gi]);
        }
        ++gi;
    }
    a.ss_total = a.ss_between + a.ss_within;
    a.df_between = a.k - 1;
    a.df_within = total_n - a.k;
    a.ms_between = a.ss_between / static_cast<double>(a.df_between);
    a.ms_within = a.ss_within / static_cast<double>(a.df_within);
    a.pooled_sd = std::sqrt(std::max(0.0, a.ms_within));
    double sum_sq = 0.0;
    for (const auto& g : groups) for (double v : g) sum_sq += v * v;
    const double noise = 1e-28 * sum_sq * static_cast<double>(total_n);
    if (a.ss_within > noise) {
        a.f_stat = a.ms_between / a.ms_within;
    } else if (a.ss_between > noise) {
        a.f_stat = std::numeric_limits<double>::infinity();
    }
    a.p_value = st::math::f_sf(a.f_stat, static_cast<double>(a.df_between), static_cast<double>(a.df_within));
    return a;
}

st::core::Result<st::math::DistKind> parse_dist_kind(const std::string& name) {
    const std::string k = to_lower_ascii(name);
    if (k.find("lognorm") != std::string::npos) return st::math::DistKind::Lognormal;
    if (k.find("expon") != std::string::npos) return st::math::DistKind::Exponential;
    if (k.find("weib") != std::string::npos) return st::math::DistKind::Weibull;
    if (k.find("gamma") != std::string::npos) return st::math::DistKind::Gamma;
    if (k.find("beta") != std::string::npos) return st::math::DistKind::Beta;
    if (k.find("loglog") != std::string::npos) return st::math::DistKind::Loglogistic;
    if (k.find("logistic") != std::string::npos) return st::math::DistKind::Logistic;
    if (k.find("extreme") != std::string::npos || k.find("gumbel") != std::string::npos)
        return st::math::DistKind::ExtremeValue;
    if (k.find("unif") != std::string::npos) return st::math::DistKind::Uniform;
    if (k.find("cauchy") != std::string::npos) return st::math::DistKind::Cauchy;
    if (k.find("laplace") != std::string::npos) return st::math::DistKind::Laplace;
    if (k.find("pareto") != std::string::npos) return st::math::DistKind::Pareto;
    if (k == "normal") return st::math::DistKind::Normal;
    return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Unknown distribution: " + name);
}

std::string dist_kind_label(st::math::DistKind kind) {
    switch (kind) {
        case st::math::DistKind::Normal:       return "Normal";
        case st::math::DistKind::Lognormal:    return "Lognormal";
        case st::math::DistKind::Exponential:  return "Exponential";
        case st::math::DistKind::Weibull:      return "Weibull";
        case st::math::DistKind::Gamma:        return "Gamma";
        case st::math::DistKind::Beta:         return "Beta";
        case st::math::DistKind::Logistic:     return "Logistic";
        case st::math::DistKind::Loglogistic:  return "Log-Logistic";
        case st::math::DistKind::ExtremeValue: return "Extreme Value (Gumbel)";
        case st::math::DistKind::Uniform:      return "Uniform";
        case st::math::DistKind::Cauchy:       return "Cauchy";
        case st::math::DistKind::Laplace:      return "Laplace";
        case st::math::DistKind::Pareto:       return "Pareto";
        default:                               return "Normal";
    }
}

const StateCentroid* find_us_state(std::string_view key) {
    static constexpr std::array<StateCentroid, 51> kStates = {{
        {"AL", "Alabama", -86.79, 32.81}, {"AK", "Alaska", -152.40, 61.37},
        {"AZ", "Arizona", -111.43, 33.73}, {"AR", "Arkansas", -92.37, 34.97},
        {"CA", "California", -119.68, 36.12}, {"CO", "Colorado", -105.31, 39.06},
        {"CT", "Connecticut", -72.76, 41.60}, {"DE", "Delaware", -75.51, 39.32},
        {"DC", "District of Columbia", -77.01, 38.90}, {"FL", "Florida", -81.69, 27.77},
        {"GA", "Georgia", -83.64, 33.04}, {"HI", "Hawaii", -157.50, 21.09},
        {"ID", "Idaho", -114.48, 44.24}, {"IL", "Illinois", -88.99, 40.35},
        {"IN", "Indiana", -86.26, 39.85}, {"IA", "Iowa", -93.21, 42.01},
        {"KS", "Kansas", -96.73, 38.53}, {"KY", "Kentucky", -84.67, 37.67},
        {"LA", "Louisiana", -91.87, 31.17}, {"ME", "Maine", -69.38, 44.69},
        {"MD", "Maryland", -76.80, 39.06}, {"MA", "Massachusetts", -71.53, 42.23},
        {"MI", "Michigan", -84.54, 43.33}, {"MN", "Minnesota", -93.90, 45.69},
        {"MS", "Mississippi", -89.68, 32.74}, {"MO", "Missouri", -92.29, 38.46},
        {"MT", "Montana", -110.45, 46.92}, {"NE", "Nebraska", -98.27, 41.13},
        {"NV", "Nevada", -117.06, 38.31}, {"NH", "New Hampshire", -71.56, 43.45},
        {"NJ", "New Jersey", -74.52, 40.30}, {"NM", "New Mexico", -106.25, 34.84},
        {"NY", "New York", -74.95, 42.17}, {"NC", "North Carolina", -79.81, 35.63},
        {"ND", "North Dakota", -99.78, 47.53}, {"OH", "Ohio", -82.76, 40.39},
        {"OK", "Oklahoma", -96.93, 35.57}, {"OR", "Oregon", -122.07, 44.57},
        {"PA", "Pennsylvania", -77.21, 40.59}, {"RI", "Rhode Island", -71.51, 41.68},
        {"SC", "South Carolina", -80.95, 33.86}, {"SD", "South Dakota", -99.44, 44.30},
        {"TN", "Tennessee", -86.69, 35.75}, {"TX", "Texas", -97.56, 31.05},
        {"UT", "Utah", -111.86, 40.15}, {"VT", "Vermont", -72.71, 44.05},
        {"VA", "Virginia", -78.17, 37.77}, {"WA", "Washington", -121.49, 47.40},
        {"WV", "West Virginia", -80.95, 38.49}, {"WI", "Wisconsin", -89.62, 44.27},
        {"WY", "Wyoming", -107.30, 42.76}
    }};
    const auto first = key.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return nullptr;
    key = key.substr(first, key.find_last_not_of(" \t\r\n") - first + 1);
    const std::string up = to_upper_ascii(key);
    for (const auto& s : kStates) {
        if (up == s.abbr || up == to_upper_ascii(s.name)) return &s;
    }
    return nullptr;
}

std::string csv_escape(std::string_view field) {
    bool needs_quote = false;
    for (char ch : field) {
        if (ch == ',' || ch == '"' || ch == '\n' || ch == '\r') {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) return std::string(field);
    std::string out;
    out.reserve(field.size() + 2);
    out.push_back('"');
    for (char ch : field) {
        if (ch == '"') out.push_back('"');
        out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

std::string columns_to_csv(const std::vector<const st::model::Column*>& cols,
                           const std::vector<std::size_t>& rows) {
    std::string out;
    for (std::size_t c = 0; c < cols.size(); ++c) {
        if (c > 0) out.push_back(',');
        out += csv_escape(cols[c]->name);
    }
    out.push_back('\n');
    char buf[64];
    for (std::size_t r : rows) {
        for (std::size_t c = 0; c < cols.size(); ++c) {
            if (c > 0) out.push_back(',');
            const auto& col = *cols[c];
            if (col.is_missing(r)) {
                // A lone empty field would read back as a blank line and lose the row.
                if (cols.size() == 1) out += "\"\"";
                continue;
            }
            if (col.type == st::model::ColumnType::Numeric) {
                const auto res = std::to_chars(buf, buf + sizeof(buf), col.numeric[r]);
                out.append(buf, res.ptr);
            } else {
                out += csv_escape(col.as_string(r));
            }
        }
        out.push_back('\n');
    }
    return out;
}

void whisker_ends(const std::vector<double>& vals, double q1, double q3, double& lo, double& hi) {
    const double reach = 1.5 * (q3 - q1);
    lo = q1;
    hi = q3;
    for (double v : vals) {
        if (v >= q1 - reach) lo = std::min(lo, v);
        if (v <= q3 + reach) hi = std::max(hi, v);
    }
}

st::engine::PlotSeries make_outside_series() {
    st::engine::PlotSeries s;
    s.name = "Outside points";
    s.kind = st::engine::PlotKind::Scatter;
    s.color = "#DC2626";
    return s;
}

void append_box_point(st::engine::PlotSeries& box,
                      st::engine::PlotSeries& outside,
                      double pos,
                      const std::string& label,
                      const std::vector<double>& vals) {
    const auto s = st::math::compute_summary_stats(vals);
    if (s.count == 0) return;
    double lo = s.q1, hi = s.q3;
    whisker_ends(vals, s.q1, s.q3, lo, hi);
    box.x.push_back(pos);
    box.y.push_back(s.mean);
    box.lower.push_back(s.q1);
    box.upper.push_back(s.q3);
    box.extra.push_back(s.median);
    box.size.push_back(lo);
    box.z.push_back(hi);
    box.labels.push_back(label);
    for (double v : vals) {
        if (v < lo || v > hi) {
            outside.x.push_back(pos);
            outside.y.push_back(v);
        }
    }
}

void stack_from_zero(std::vector<st::engine::PlotSeries>& bars) {
    std::vector<double> pos, neg;
    for (auto& s : bars) {
        pos.resize(std::max(pos.size(), s.y.size()), 0.0);
        neg.resize(pos.size(), 0.0);
        s.lower.clear();
        s.upper.clear();
        for (std::size_t i = 0; i < s.y.size(); ++i) {
            double& base = s.y[i] >= 0.0 ? pos[i] : neg[i];
            const double next = base + s.y[i];
            s.lower.push_back(std::min(base, next));
            s.upper.push_back(std::max(base, next));
            base = next;
        }
        s.stacked = true;
    }
}

}  // namespace st::proc::ps
