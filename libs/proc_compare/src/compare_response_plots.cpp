// =============================================================================
//  compare_response_plots.cpp — plots of a fitted response drawn as diagrams
// =============================================================================

#include "compare_response_plots.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {

using namespace st::engine;

namespace {

struct Point {
    double x, y;
};

// The axes are named by captions, since a diagram has none of its own.
PlotSpec diagram(const std::string& key, const std::string& title) {
    PlotSpec p;
    p.key = key;
    p.title = title;
    p.kind = PlotKind::Diagram;
    p.show_legend = false;
    return p;
}

PlotSeries strokes(const char* color, double width, const char* style = "solid") {
    PlotSeries s;
    s.kind = PlotKind::Line;
    s.show_line = true;
    s.show_markers = false;
    s.color = color;
    s.line_width = width;
    s.line_style = style;
    return s;
}

// Pieces of a series are separated by a missing point.
void add_line(PlotSeries& s, const std::vector<Point>& points) {
    for (const Point& p : points) {
        s.x.push_back(p.x);
        s.y.push_back(p.y);
    }
    s.x.push_back(kNaN);
    s.y.push_back(kNaN);
}

PlotSeries captions(const std::string& name) {
    PlotSeries s;
    s.name = name;
    s.kind = PlotKind::Scatter;
    s.show_markers = false;
    s.color = "#334155";
    return s;
}

void add_caption(PlotSeries& s, Point p, const std::string& text) {
    s.x.push_back(p.x);
    s.y.push_back(p.y);
    s.labels.push_back(text);
}

// Blue for low values through green to red for high ones
const char* level_color(double t) {
    static constexpr std::array<const char*, 9> kColors = {"#1D4ED8", "#0284C7", "#0891B2", "#0D9488", "#16A34A", "#65A30D", "#CA8A04", "#EA580C", "#DC2626"};
    return kColors[static_cast<std::size_t>(std::clamp(t, 0.0, 1.0) * 8.0 + 0.5)];
}

double position(double v, double lo, double hi) { return hi > lo ? (v - lo) / (hi - lo) : 0.5; }

std::pair<double, double> range_of(const std::vector<const ResponseGrid*>& grids) {
    double lo = kInf, hi = -kInf;
    for (const auto* g : grids) {
        for (const auto& row : *g) {
            for (double v : row) {
                if (!std::isfinite(v)) continue;
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
    }
    return {lo, hi};
}

std::string levels_text(const std::vector<double>& levels) {
    if (levels.empty()) return "The predicted values cross no contour";
    if (levels.size() == 1) return "Contour at " + fmt_num(levels[0]);
    return "Contours from " + fmt_num(levels.front()) + " to " + fmt_num(levels.back()) + " by " + fmt_num(levels[1] - levels[0]);
}

// The contours of one grid on one face, a series per level. place: from the unit square of the grid to the diagram.
template <class Place>
void add_contours(std::vector<PlotSeries>& lines, PlotSeries& labels, const std::vector<double>& levels, const ResponseGrid& grid, Place place) {
    for (std::size_t k = 0; k < levels.size(); ++k) {
        const auto pieces = contour_segments(grid, levels[k]);
        if (pieces.empty()) continue;
        for (const auto& s : pieces) add_line(lines[k], {place(s.x0, s.y0), place(s.x1, s.y1)});
        // The label goes on the piece farthest from the border, where there is most room
        const auto room = [](const Segment& s) {
            const double x = 0.5 * (s.x0 + s.x1), y = 0.5 * (s.y0 + s.y1);
            return std::min({x, 1.0 - x, y, 1.0 - y});
        };
        const auto& best = *std::max_element(pieces.begin(), pieces.end(), [&](const auto& a, const auto& b) { return room(a) < room(b); });
        add_caption(labels, place(0.5 * (best.x0 + best.x1), 0.5 * (best.y0 + best.y1)), fmt_num(levels[k]));
    }
}

std::vector<PlotSeries> contour_series(const std::vector<double>& levels) {
    std::vector<PlotSeries> out;
    for (std::size_t k = 0; k < levels.size(); ++k) {
        out.push_back(strokes(level_color(levels.size() > 1 ? static_cast<double>(k) / static_cast<double>(levels.size() - 1) : 0.5), 1.5));
        out.back().name = fmt_num(levels[k]);
    }
    return out;
}

void append(PlotSpec& p, std::vector<PlotSeries> list) {
    for (auto& s : list) {
        if (!s.x.empty()) p.series.push_back(std::move(s));
    }
}

// A cube seen from the front, a little from the right and above
Point project(double x, double y, double z) { return {1.2 * x + 0.5 * z, y + 0.4 * z}; }

// Edges (those behind the cube dashed), ranges and names of the axes
void add_cube_frame(PlotSpec& p, const std::array<ResponseAxis, 3>& axes) {
    PlotSeries front = strokes("#334155", 1.5), back = strokes("#94A3B8", 1.0, "dash");
    front.name = "Cube";
    back.name = "Hidden edges";
    add_line(front, {project(0, 0, 0), project(1, 0, 0), project(1, 1, 0), project(0, 1, 0), project(0, 0, 0)});
    add_line(front, {project(1, 0, 0), project(1, 0, 1), project(1, 1, 1), project(0, 1, 1), project(0, 1, 0)});
    add_line(front, {project(1, 1, 0), project(1, 1, 1)});
    add_line(back, {project(0, 0, 0), project(0, 0, 1), project(1, 0, 1)});
    add_line(back, {project(0, 0, 1), project(0, 1, 1)});
    p.series.push_back(std::move(front));
    p.series.push_back(std::move(back));
    auto text = captions("Axes");
    add_caption(text, {0.0, -0.12}, fmt_num(axes[0].low));
    add_caption(text, {0.6, -0.12}, axes[0].name);
    add_caption(text, {1.2, -0.12}, fmt_num(axes[0].high));
    add_caption(text, {-0.15, 0.0}, fmt_num(axes[1].low));
    add_caption(text, {-0.25, 0.5}, axes[1].name);
    add_caption(text, {-0.15, 1.0}, fmt_num(axes[1].high));
    add_caption(text, {1.38, 0.0}, fmt_num(axes[2].low));
    add_caption(text, {1.65, 0.16}, axes[2].name);
    add_caption(text, {1.86, 0.36}, fmt_num(axes[2].high));
    p.series.push_back(std::move(text));
}

}  // namespace

std::vector<double> contour_levels(const ContourRange& r, double lo, double hi) {
    std::vector<double> out;
    if (r.by > 0.0) {
        for (int k = 0; r.from + k * r.by <= r.to + 1e-9 * r.by; ++k) out.push_back(r.from + k * r.by);
        return out;
    }
    if (!(hi - lo > 1e-9 * std::max(std::abs(lo), std::abs(hi)))) return out;  // constant, or nothing to draw
    const double raw = (hi - lo) / 8.0, unit = std::pow(10.0, std::floor(std::log10(raw)));
    double by = 10.0 * unit;
    for (double m : {5.0, 2.0, 1.0}) {
        if (m * unit >= raw * (1.0 - 1e-9)) by = m * unit;
    }
    for (double k = std::floor(lo / by) + 1.0; k * by < hi; k += 1.0) out.push_back(k * by);
    return out;
}

std::vector<Segment> contour_segments(const ResponseGrid& g, double level) {
    std::vector<Segment> out;
    for (std::size_t r = 0; r + 1 < g.size(); ++r) {
        for (std::size_t c = 0; c + 1 < g[r].size(); ++c) {
            // Corners counterclockwise from the lower left; side i joins corner i to the next
            const std::array<double, 4> v = {g[r][c], g[r][c + 1], g[r + 1][c + 1], g[r + 1][c]};
            if (!std::all_of(v.begin(), v.end(), [](double a) { return std::isfinite(a); })) continue;
            static constexpr std::array<double, 5> kx = {0.0, 1.0, 1.0, 0.0, 0.0}, ky = {0.0, 0.0, 1.0, 1.0, 0.0};
            std::array<Point, 4> cross{};
            std::array<bool, 4> crossed{};
            int count = 0;
            for (std::size_t i = 0; i < 4; ++i) {
                const double a = v[i], b = v[(i + 1) % 4];
                crossed[i] = (a >= level) != (b >= level);
                if (!crossed[i]) continue;
                ++count;
                const double t = (level - a) / (b - a);
                cross[i] = {(static_cast<double>(c) + kx[i] + t * (kx[i + 1] - kx[i])) / static_cast<double>(g[r].size() - 1),
                            (static_cast<double>(r) + ky[i] + t * (ky[i + 1] - ky[i])) / static_cast<double>(g.size() - 1)};
            }
            const auto join = [&](std::size_t i, std::size_t j) { out.push_back({cross[i].x, cross[i].y, cross[j].x, cross[j].y}); };
            if (count == 2) {
                std::size_t i = 0;
                while (!crossed[i]) ++i;
                std::size_t j = i + 1;
                while (!crossed[j]) ++j;
                join(i, j);
            } else if (count == 4) {
                // A saddle: the value in the middle tells which corners belong together
                const bool middle = 0.25 * (v[0] + v[1] + v[2] + v[3]) >= level;
                if (middle == (v[0] >= level)) {
                    join(0, 1);  // cuts off corners 1 and 3
                    join(2, 3);
                } else {
                    join(3, 0);  // cuts off corners 0 and 2
                    join(1, 2);
                }
            }
        }
    }
    return out;
}

PlotSpec square_plot(const std::string& response, const std::array<ResponseAxis, 2>& axes, const std::array<double, 4>& corner) {
    auto p = diagram("square", "Square Plot for " + response);
    constexpr double w = 1.6;
    PlotSeries frame = strokes("#334155", 1.5);
    frame.name = "Square";
    add_line(frame, {{0.0, 0.0}, {w, 0.0}, {w, 1.0}, {0.0, 1.0}, {0.0, 0.0}});
    p.series.push_back(std::move(frame));
    auto values = captions("Predicted");
    for (std::size_t i = 0; i < 4; ++i) {
        add_caption(values, {i % 2 == 0 ? 0.17 : w - 0.17, i < 2 ? 0.07 : 0.93}, fmt_num(corner[i]));
        values.z.push_back(corner[i]);
    }
    p.series.push_back(std::move(values));
    auto text = captions("Axes");
    add_caption(text, {0.0, -0.07}, fmt_num(axes[0].low));
    add_caption(text, {0.5 * w, -0.14}, axes[0].name);
    add_caption(text, {w, -0.07}, fmt_num(axes[0].high));
    add_caption(text, {-0.12, 0.0}, fmt_num(axes[1].low));
    add_caption(text, {-0.2, 0.5}, axes[1].name);
    add_caption(text, {-0.12, 1.0}, fmt_num(axes[1].high));
    p.series.push_back(std::move(text));
    return p;
}

PlotSpec cube_plot(const std::string& response, const std::array<ResponseAxis, 3>& axes, const std::array<double, 8>& corner) {
    auto p = diagram("cube", "Cube Plot for " + response);
    add_cube_frame(p, axes);
    auto values = captions("Predicted");
    for (std::size_t i = 0; i < 8; ++i) {
        const double x = static_cast<double>(i % 2), y = static_cast<double>(i / 2 % 2), z = static_cast<double>(i / 4);
        const Point at = project(x, y, z);
        add_caption(values, {at.x + (x > 0.0 ? -0.14 : 0.14), at.y + 0.06}, fmt_num(corner[i]));
        values.z.push_back(corner[i]);
    }
    p.series.push_back(std::move(values));
    return p;
}

PlotSpec trellis_plot(const std::string& by, const std::array<ResponseAxis, 2>& axes, const std::vector<TrellisPanel>& panels, const ContourRange& range) {
    auto p = diagram("trellis", "Contours of Estimated Response Surface Segmented by " + by);
    std::vector<const ResponseGrid*> grids;
    std::size_t rows = 1, columns = 1;
    for (const auto& a : panels) {
        grids.push_back(&a.grid);
        rows = std::max(rows, a.row + 1);
        columns = std::max(columns, a.column + 1);
    }
    const auto [lo, hi] = range_of(grids);
    const auto levels = contour_levels(range, lo, hi);
    p.subtitle = levels_text(levels);
    constexpr double w = 1.2, h = 0.8, step_x = 1.3, step_y = 1.0;
    PlotSeries frames = strokes("#64748B", 1.0);
    frames.name = "Panels";
    auto lines = contour_series(levels);
    auto labels = captions("Levels"), titles = captions("Panel titles"), text = captions("Axes");
    for (const auto& a : panels) {
        const double x = step_x * static_cast<double>(a.column), y = -step_y * static_cast<double>(a.row);
        add_line(frames, {{x, y}, {x + w, y}, {x + w, y + h}, {x, y + h}, {x, y}});
        add_caption(titles, {x + 0.5 * w, y + h + 0.08}, a.title);
        add_contours(lines, labels, levels, a.grid, [&](double u, double v) { return Point{x + w * u, y + h * v}; });
        const bool lowest = std::none_of(panels.begin(), panels.end(), [&](const auto& b) { return b.column == a.column && b.row > a.row; });
        if (lowest) {
            add_caption(text, {x + 0.1, y - 0.08}, fmt_num(axes[0].low, 4));
            add_caption(text, {x + w - 0.1, y - 0.08}, fmt_num(axes[0].high, 4));
        }
        if (a.column == 0) {
            add_caption(text, {-0.15, y + 0.05}, fmt_num(axes[1].low, 4));
            add_caption(text, {-0.15, y + h - 0.05}, fmt_num(axes[1].high, 4));
        }
    }
    const double bottom = -step_y * static_cast<double>(rows - 1);
    add_caption(text, {0.5 * (step_x * static_cast<double>(columns - 1) + w), bottom - 0.2}, axes[0].name);
    add_caption(text, {-0.3, 0.5 * (bottom + h)}, axes[1].name);
    p.series.push_back(std::move(frames));
    append(p, std::move(lines));
    append(p, {std::move(labels), std::move(titles), std::move(text)});
    return p;
}

PlotSpec contour_cube_plot(const std::array<ResponseAxis, 3>& axes, const ResponseAt& f, int size, const ContourRange& range) {
    auto p = diagram("contours_3d", "3-D Contours of Estimated Response Surface");
    // The faces in view: first two axes at the low end of the third, first and third at the high end of the second,
    // third and second at the high end of the first
    const auto face = [&](const auto& at) {
        ResponseGrid g;
        for (int r = 0; r < size; ++r) {
            g.emplace_back();
            for (int c = 0; c < size; ++c) g.back().push_back(at(c / (size - 1.0), r / (size - 1.0)));
        }
        return g;
    };
    const auto front = face([&](double u, double v) { return f(u, v, 0.0); });
    const auto top = face([&](double u, double v) { return f(u, 1.0, v); });
    const auto side = face([&](double u, double v) { return f(1.0, v, u); });
    const auto [lo, hi] = range_of({&front, &top, &side});
    const auto levels = contour_levels(range, lo, hi);
    p.subtitle = levels_text(levels);
    auto lines = contour_series(levels);
    auto labels = captions("Levels");
    add_contours(lines, labels, levels, front, [](double u, double v) { return project(u, v, 0.0); });
    add_contours(lines, labels, levels, top, [](double u, double v) { return project(u, 1.0, v); });
    add_contours(lines, labels, levels, side, [](double u, double v) { return project(1.0, v, u); });
    add_cube_frame(p, axes);
    append(p, std::move(lines));
    append(p, {std::move(labels)});
    return p;
}

PlotSpec mesh_cube_plot(const std::array<ResponseAxis, 3>& axes, const ResponseAt& f, int size) {
    auto p = diagram("mesh_3d", "3-D Mesh Plot of Estimated Response");
    std::vector<std::pair<Point, double>> points;
    double lo = kInf, hi = -kInf;
    for (int k = size - 1; k >= 0; --k) {  // the back first
        for (int j = 0; j < size; ++j) {
            for (int i = 0; i < size; ++i) {
                const double x = i / (size - 1.0), y = j / (size - 1.0), z = k / (size - 1.0);
                const double v = f(x, y, z);
                if (!std::isfinite(v)) continue;
                points.emplace_back(project(x, y, z), v);
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        }
    }
    add_cube_frame(p, axes);
    constexpr int kBands = 9;
    std::vector<PlotSeries> bands;
    auto key = captions("Scale");
    for (int b = 0; b < kBands; ++b) {
        PlotSeries s;
        s.kind = PlotKind::Scatter;
        s.color = level_color(b / (kBands - 1.0));
        s.marker_size = 5.0;
        s.name = fmt_num(lo + (hi - lo) * b / kBands, 4) + " to " + fmt_num(lo + (hi - lo) * (b + 1) / kBands, 4);
        bands.push_back(std::move(s));
    }
    for (const auto& [at, v] : points) {
        auto& s = bands[static_cast<std::size_t>(std::min(kBands - 1.0, std::floor(position(v, lo, hi) * kBands)))];
        s.x.push_back(at.x);
        s.y.push_back(at.y);
        s.z.push_back(v);
    }
    int line = 0;
    for (auto& s : bands) {  // the colour key, beside the cube
        if (s.x.empty()) continue;
        const double y = 0.45 + 0.11 * line++;
        s.x.push_back(1.95);
        s.y.push_back(y);
        add_caption(key, {2.25, y}, s.name);
    }
    append(p, std::move(bands));
    append(p, {std::move(key)});
    return p;
}

}  // namespace st::proc::cmp_detail
