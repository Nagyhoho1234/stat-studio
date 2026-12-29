#pragma once
// =============================================================================
//  st/io/shape_layout.hpp — Layout of plots made of outlines (PlotSpec::shapes) and of surfaces,
//  shared by the HTML export and the plot canvas so that both look the same
// =============================================================================

#include "st/core/number.hpp"
#include "st/engine/output.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <vector>

namespace st::io {

struct ShapeBounds {
    double x_min{0.0}, x_max{1.0}, y_min{0.0}, y_max{1.0};
};

// Range of all outlines, rays and points, or the explicit bounds of the plot.
[[nodiscard]] inline ShapeBounds shape_bounds(const st::engine::PlotSpec& spec) {
    double lo[2] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    double hi[2] = {-lo[0], -lo[1]};
    const auto add = [&](int axis, double v) {
        if (!std::isfinite(v)) return;
        lo[axis] = std::min(lo[axis], v);
        hi[axis] = std::max(hi[axis], v);
    };
    for (const auto& s : spec.shapes) {
        for (const auto& ring : s.rings) for (std::size_t i = 0; i + 1 < ring.size(); i += 2) add(0, ring[i]), add(1, ring[i + 1]);
        for (std::size_t i = 0; i + 1 < s.rays.size(); i += 2) add(0, s.rays[i]), add(1, s.rays[i + 1]);
    }
    for (const auto& s : spec.series) {
        for (std::size_t i = 0; i < std::min(s.x.size(), s.y.size()); ++i) add(0, s.x[i]), add(1, s.y[i]);
    }
    if (spec.has_x_bounds && spec.x_max > spec.x_min) lo[0] = spec.x_min, hi[0] = spec.x_max;
    if (spec.has_y_bounds && spec.y_max > spec.y_min) lo[1] = spec.y_min, hi[1] = spec.y_max;
    for (int k = 0; k < 2; ++k) {
        if (!(lo[k] <= hi[k])) lo[k] = 0.0, hi[k] = 1.0;
        lo[k] = std::clamp(lo[k], -4e307, 4e307);  // keeps hi - lo finite
        hi[k] = std::clamp(hi[k], -4e307, 4e307);
        const double size = std::max(std::abs(lo[k]), std::abs(hi[k]));
        if (hi[k] - lo[k] <= 1e-12 * size || hi[k] == lo[k]) {
            const double pad = size > 0.0 ? 0.05 * size : 0.5;
            lo[k] -= pad;
            hi[k] += pad;
        }
    }
    return {lo[0], hi[0], lo[1], hi[1]};
}

// Widens one axis so that a y unit is `aspect` times as long on the page as an x unit (0: no change).
inline void keep_aspect(ShapeBounds& b, double aspect, double width, double height) {
    if (!(aspect > 0.0)) return;
    const double per_x = width / (b.x_max - b.x_min), per_y = height / (b.y_max - b.y_min);
    if (per_y > aspect * per_x) {
        const double c = 0.5 * (b.y_min + b.y_max), half = 0.5 * height / (aspect * per_x);
        b.y_min = c - half;
        b.y_max = c + half;
    } else {
        const double c = 0.5 * (b.x_min + b.x_max), half = 0.5 * width * aspect / per_y;
        b.x_min = c - half;
        b.x_max = c + half;
    }
}

// ---- Surfaces ---------------------------------------------------------------
// The part of a Surface3D plot inside the region limits. Positions u (columns) and v (rows) run from 0 to 1.
class SurfaceRegion {
public:
    struct Part {
        double u0, u1, v0, v1;
        std::array<double, 4> z;  // at (u0, v0), (u1, v0), (u1, v1), (u0, v1)
        bool inside;
        std::array<bool, 4> limit;  // the edges after these corners that lie on a limit
        [[nodiscard]] double mean() const { return 0.25 * (z[0] + z[1] + z[2] + z[3]); }
    };

    SurfaceRegion(const st::engine::PlotSpec& spec, std::size_t rows, std::size_t cols) : m_(spec.matrix), rows_(rows), cols_(cols) {
        active_ = cut(spec.region_x_lower, spec.region_x_upper, spec.has_x_bounds, spec.x_min, spec.x_max, spec.col_labels, cols, u_);
        active_ = cut(spec.region_y_lower, spec.region_y_upper, spec.has_y_bounds, spec.y_min, spec.y_max, spec.row_labels, rows, v_) || active_;
    }
    [[nodiscard]] bool active() const noexcept { return active_; }

    // The patch between rows r, r + 1 and columns c, c + 1, cut at the limits; the parts farthest from the viewer first.
    [[nodiscard]] std::vector<Part> parts(std::size_t r, std::size_t c) const {
        const double du = static_cast<double>(cols_ - 1), dv = static_cast<double>(rows_ - 1);
        const auto us = pieces(static_cast<double>(c) / du, static_cast<double>(c + 1) / du, u_);
        const auto vs = pieces(static_cast<double>(r) / dv, static_cast<double>(r + 1) / dv, v_);
        const auto height = [&](double u, double v) {
            const double a = (u - us.front()) / (us.back() - us.front()), b = (v - vs.front()) / (vs.back() - vs.front());
            return (1.0 - b) * ((1.0 - a) * m_[r][c] + a * m_[r][c + 1]) + b * ((1.0 - a) * m_[r + 1][c] + a * m_[r + 1][c + 1]);
        };
        std::vector<Part> out;
        for (std::size_t j = 0; j + 1 < vs.size(); ++j) {
            for (std::size_t i = 0; i + 1 < us.size(); ++i) {
                const double u0 = us[i], u1 = us[i + 1], v0 = vs[j], v1 = vs[j + 1], u = 0.5 * (u0 + u1), v = 0.5 * (v0 + v1);
                const bool in_u = u >= u_[0] && u <= u_[1], in_v = v >= v_[0] && v <= v_[1];
                const auto on = [](double at, const std::array<double, 2>& limits) { return at == limits[0] || at == limits[1]; };
                out.push_back({u0, u1, v0, v1, {height(u0, v0), height(u1, v0), height(u1, v1), height(u0, v1)}, in_u && in_v,
                               {in_u && on(v0, v_), in_v && on(u1, u_), in_u && on(v1, v_), in_v && on(u0, u_)}});
            }
        }
        return out;
    }

private:
    static constexpr double kFar = std::numeric_limits<double>::infinity();

    static std::vector<double> pieces(double from, double to, const std::array<double, 2>& limits) {
        std::vector<double> at = {from};
        for (const double l : limits) if (l > from && l < to && l > at.back()) at.push_back(l);
        at.push_back(to);
        return at;
    }
    // Limits of one axis as positions. False when there are none or the position of the grid is not known.
    static bool cut(const std::optional<double>& lower, const std::optional<double>& upper, bool bounds, double first, double last,
                    const std::vector<std::string>& labels, std::size_t n, std::array<double, 2>& out) {
        if (!lower && !upper) return false;
        std::vector<double> at;
        if (bounds) {
            at = {first, last};
        } else {
            for (std::size_t i = 0; i < std::min(n, labels.size()); ++i) {
                double v = 0.0;
                const auto res = st::core::from_chars(labels[i].data(), labels[i].data() + labels[i].size(), v);
                if (res.ec != std::errc() || res.ptr != labels[i].data() + labels[i].size()) return false;
                at.push_back(v);
            }
            if (at.size() < n) return false;
        }
        const bool falling = at.back() < at.front();
        const double sign = falling ? -1.0 : 1.0;
        for (std::size_t i = 0; i + 1 < at.size(); ++i) if (!(sign * at[i + 1] > sign * at[i])) return false;
        const auto position = [&](double v) {
            if (sign * v < sign * at.front()) return -kFar;
            if (sign * v > sign * at.back()) return kFar;
            std::size_t i = 0;
            while (i + 2 < at.size() && sign * v > sign * at[i + 1]) ++i;
            return (static_cast<double>(i) + (v - at[i]) / (at[i + 1] - at[i])) / static_cast<double>(at.size() - 1);
        };
        const double a = lower ? position(*lower) : (falling ? kFar : -kFar), b = upper ? position(*upper) : (falling ? -kFar : kFar);
        out = falling ? std::array{b, a} : std::array{a, b};
        return true;
    }

    const std::vector<std::vector<double>>& m_;
    std::size_t rows_, cols_;
    std::array<double, 2> u_{-kFar, kFar}, v_{-kFar, kFar};
    bool active_{false};
};

// Red shades for the part outside the limits, darker for higher values; both renderers use other hues for the rest.
[[nodiscard]] inline std::array<int, 3> outside_color(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return {static_cast<int>(std::lround(254.0 - t * 101.0)), static_cast<int>(std::lround(202.0 - t * 175.0)), static_cast<int>(std::lround(202.0 - t * 175.0))};
}

// ---- Labels -----------------------------------------------------------------
using PixelRings = std::vector<std::vector<double>>;  // x0, y0, x1, y1, ... on the page

struct PixelShape {
    PixelRings rings;
    double left{0.0}, right{0.0}, top{0.0}, bottom{0.0};

    void measure() {
        left = top = std::numeric_limits<double>::infinity();
        right = bottom = -left;
        for (const auto& r : rings) {
            for (std::size_t i = 0; i + 1 < r.size(); i += 2) {
                left = std::min(left, r[i]);
                right = std::max(right, r[i]);
                top = std::min(top, r[i + 1]);
                bottom = std::max(bottom, r[i + 1]);
            }
        }
    }
    [[nodiscard]] bool contains(double x, double y) const {
        if (!(x >= left && x <= right && y >= top && y <= bottom)) return false;
        bool in = false;
        for (const auto& r : rings) {
            for (std::size_t i = 0, j = r.size() - 2; i + 1 < r.size(); j = i, i += 2) {
                if ((r[i + 1] > y) != (r[j + 1] > y) && x < (r[j] - r[i]) * (y - r[i + 1]) / (r[j + 1] - r[i + 1]) + r[i]) in = !in;
            }
        }
        return in;
    }
};

struct LabelRequest {
    std::size_t shape{0};             // its own outline; may have no rings (a point label)
    double x{0.0}, y{0.0};            // wanted centre
    double width{0.0}, height{0.0};   // of the text
    double dx{0.0}, dy{0.0};          // not both 0: put there by the user, relative to (x, y)
};
struct Dot {  // a marker that labels should not cover
    double x{0.0}, y{0.0}, radius{0.0};
};
struct LabelPlace {
    double x{0.0}, y{0.0};            // centre of the text
    bool shown{false};
    bool leader{false};               // set aside: draw a line from the text to the wanted position
};

// Labels stay in their region when they fit. Others are set aside, preferably outside all outlines, and are left
// out where nothing is free. Labels do not overlap each other, except those that the user has placed.
[[nodiscard]] inline std::vector<LabelPlace> place_labels(const std::vector<LabelRequest>& labels, const std::vector<PixelShape>& shapes,
                                                          const std::vector<Dot>& dots, double left, double top, double right, double bottom) {
    std::vector<LabelPlace> out(labels.size());
    const auto free_at = [&](std::size_t i, double x, double y) {
        const auto& a = labels[i];
        if (x - 0.5 * a.width < left || x + 0.5 * a.width > right || y - 0.5 * a.height < top || y + 0.5 * a.height > bottom) return false;
        for (std::size_t k = 0; k < labels.size(); ++k) {
            if (out[k].shown && std::abs(out[k].x - x) < 0.5 * (a.width + labels[k].width) + 1.0 &&
                std::abs(out[k].y - y) < 0.5 * (a.height + labels[k].height)) {
                return false;
            }
        }
        return true;
    };
    // Share of the text (sampled at 9 positions) lying on `s`.
    const auto cover = [&](const LabelRequest& a, const PixelShape& s, double x, double y) {
        int hits = 0;
        for (const double fx : {-0.45, 0.0, 0.45}) for (const double fy : {-0.35, 0.0, 0.35}) hits += s.contains(x + fx * a.width, y + fy * a.height);
        return hits;
    };
    for (std::size_t i = 0; i < labels.size(); ++i) {
        const auto& a = labels[i];
        if (a.dx == 0.0 && a.dy == 0.0) continue;
        const double hw = std::min(0.5 * a.width, 0.5 * (right - left)), hh = std::min(0.5 * a.height, 0.5 * (bottom - top));
        const double x = std::clamp(a.x + a.dx, left + hw, right - hw), y = std::clamp(a.y + a.dy, top + hh, bottom - hh);
        const bool near_by = std::abs(x - a.x) <= hw + 10.0 && std::abs(y - a.y) <= hh + 10.0;
        out[i] = {x, y, true, !near_by && !(a.shape < shapes.size() && cover(a, shapes[a.shape], x, y) > 0)};
    }
    std::vector<std::size_t> rest;
    for (std::size_t i = 0; i < labels.size(); ++i) {
        if (out[i].shown) continue;
        const auto& a = labels[i];
        const bool region = a.shape < shapes.size() && !shapes[a.shape].rings.empty();
        // Moved a little when the text then lies better inside its region.
        int best = region ? 6 : 9;
        for (const double dy : {0.0, -5.0, 5.0, -10.0, 10.0}) {
            for (const double dx : {0.0, -6.0, 6.0, -12.0, 12.0, -20.0, 20.0, -28.0, 28.0}) {
                if (best == 9) break;
                const int hits = cover(a, shapes[a.shape], a.x + dx, a.y + dy);
                if (hits <= best || !free_at(i, a.x + dx, a.y + dy)) continue;
                best = hits;
                out[i] = {a.x + dx, a.y + dy, true, false};
            }
        }
        if (!out[i].shown) rest.push_back(i);
    }
    const bool crowded = labels.size() > 120;  // leaders would cover the plot; only labels that fit
    for (const std::size_t i : rest) {
        const auto& a = labels[i];
        const bool region = a.shape < shapes.size() && !shapes[a.shape].rings.empty();
        const auto open = [&](double x, double y) {
            return std::none_of(shapes.begin(), shapes.end(), [&](const PixelShape& s) {
                return x + 0.5 * a.width > s.left && x - 0.5 * a.width < s.right && y + 0.5 * a.height > s.top && y - 0.5 * a.height < s.bottom &&
                       cover(a, s, x, y) > 0;
            });
        };
        const auto dotted = [&](double x, double y) {
            return std::any_of(dots.begin(), dots.end(), [&](const Dot& d) {
                const double dx = std::max(std::abs(d.x - x) - 0.5 * a.width, 0.0), dy = std::max(std::abs(d.y - y) - 0.5 * a.height, 0.0);
                return dx * dx + dy * dy < d.radius * d.radius;
            });
        };
        double own = 6.0;  // from the centre of the marker to the text
        for (const auto& d : dots) if (d.x == a.x && d.y == a.y) own = std::max(own, d.radius + 3.0);
        static constexpr std::array<double, 7> kFar = {16.0, 24.0, 32.0, 42.0, 54.0, 68.0, 84.0};
        const std::array<double, 2> near = {own, own + 10.0};
        const auto search = [&](std::span<const double> distances, bool only_open, bool avoid_dots) {
            for (const double d : distances) {
                for (int k = 0; k < 16 && !out[i].shown; ++k) {
                    // Right first, then alternating up and down
                    const double angle = (k % 2 ? 1.0 : -1.0) * ((k + 1) / 2) * 0.39269908169872414;
                    const double c = std::cos(angle), s = std::sin(angle);
                    const double x = a.x + c * (d + 0.5 * a.width), y = a.y + s * (d + 0.5 * a.height);
                    if (free_at(i, x, y) && (!only_open || open(x, y)) && (!avoid_dots || !dotted(x, y))) out[i] = {x, y, true, region || d > own};
                }
            }
        };
        if (!region) {
            search(near, false, true);
            search(near, false, false);
            continue;
        }
        if (!crowded) search(kFar, true, true);
        if (!out[i].shown && cover(a, shapes[a.shape], a.x, a.y) >= 3 && free_at(i, a.x, a.y)) out[i] = {a.x, a.y, true, false};
    }
    return out;
}

}  // namespace st::io
