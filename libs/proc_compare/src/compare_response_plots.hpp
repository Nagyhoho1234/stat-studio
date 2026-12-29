#pragma once
// =============================================================================
//  compare_response_plots.hpp — square, cube, trellis, 3-D contour and 3-D mesh
//  plots of a fitted response, drawn as diagrams (lines, points and captions)
// =============================================================================

#include "compare_common.hpp"

#include <array>
#include <functional>
#include <string>
#include <vector>

namespace st::proc::cmp_detail {

struct ResponseAxis {
    std::string name;
    double low{0.0};
    double high{1.0};
    // Value at fraction t of the range
    [[nodiscard]] double at(double t) const { return low + (high - low) * t; }
};

// Values on a regular grid over the unit square: grid[row][column], row 0 at the low end of the vertical axis.
using ResponseGrid = std::vector<std::vector<double>>;

// Contours at from, from + by, ..., to. by = 0: chosen from the range of the data.
struct ContourRange {
    double from{0.0}, to{0.0}, by{0.0};
};
std::vector<double> contour_levels(const ContourRange& r, double lo, double hi);

struct Segment {
    double x0, y0, x1, y1;
};
// Straight pieces of the line where the grid, interpolated along the cell edges, equals the level. Cells with NaN are left out.
std::vector<Segment> contour_segments(const ResponseGrid& grid, double level);

// Corner values in the order (low, low), (high, low), (low, high), (high, high) of the axes; the cube adds the third axis last.
st::engine::PlotSpec square_plot(const std::string& response, const std::array<ResponseAxis, 2>& axes, const std::array<double, 4>& corner);
st::engine::PlotSpec cube_plot(const std::string& response, const std::array<ResponseAxis, 3>& axes, const std::array<double, 8>& corner);

struct TrellisPanel {
    std::string title;
    std::size_t row{0}, column{0};
    ResponseGrid grid;
};
st::engine::PlotSpec trellis_plot(const std::string& by, const std::array<ResponseAxis, 2>& axes, const std::vector<TrellisPanel>& panels, const ContourRange& range);

// The response at fractions (0 to 1) of the ranges of the three axes
using ResponseAt = std::function<double(double, double, double)>;
st::engine::PlotSpec contour_cube_plot(const std::array<ResponseAxis, 3>& axes, const ResponseAt& f, int size, const ContourRange& range);
st::engine::PlotSpec mesh_cube_plot(const std::array<ResponseAxis, 3>& axes, const ResponseAt& f, int size);

}  // namespace st::proc::cmp_detail
