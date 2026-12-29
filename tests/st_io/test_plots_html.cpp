// SVG rendering of the plot kinds and the HTML report around them. Expected
// positions follow from the geometry of each plot, not from the renderer.

#include "st/io/html_publish.hpp"
#include "st/io/sample_datasets.hpp"
#include "st/io/text_encoding.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <regex>
#include <string>
#include <utility>
#include <vector>

namespace {

using Catch::Approx;
using st::engine::PlotFrame;
using st::engine::PlotKind;
using st::engine::PlotSeries;
using st::engine::PlotSpec;
using st::io::render_plot_svg;

struct Rect { double x, y, w, h; };
using Point = std::pair<double, double>;

std::size_t count(const std::string& text, const std::string& what) {
    std::size_t n = 0;
    for (auto p = text.find(what); p != std::string::npos; p = text.find(what, p + what.size())) ++n;
    return n;
}

double attr(const std::string& tag, const std::string& name) {
    const auto p = tag.find(" " + name + "=\"");
    REQUIRE(p != std::string::npos);
    return std::stod(tag.substr(p + name.size() + 3));
}

// All tags of one element that contain `mark`.
std::vector<std::string> tags(const std::string& svg, const std::string& element, const std::string& mark) {
    std::vector<std::string> out;
    for (auto p = svg.find("<" + element + " "); p != std::string::npos; p = svg.find("<" + element + " ", p + 1)) {
        const std::string tag = svg.substr(p, svg.find('>', p) - p);
        if (tag.find(mark) != std::string::npos) out.push_back(tag);
    }
    return out;
}

std::vector<Rect> rects(const std::string& svg, const std::string& mark) {
    std::vector<Rect> out;
    for (const auto& t : tags(svg, "rect", mark)) {
        out.push_back({attr(t, "x"), attr(t, "y"), attr(t, "width"), attr(t, "height")});
    }
    return out;
}

std::vector<Point> circles(const std::string& svg, const std::string& mark) {
    std::vector<Point> out;
    for (const auto& t : tags(svg, "circle", mark)) out.emplace_back(attr(t, "cx"), attr(t, "cy"));
    return out;
}

std::vector<Point> points(const std::string& tag) {
    const auto p = tag.find(" points=\"") + 9;
    std::string list = tag.substr(p, tag.find('"', p) - p);
    std::replace(list.begin(), list.end(), ',', ' ');
    std::istringstream in(list);
    std::vector<Point> out;
    for (double x = 0, y = 0; in >> x >> y;) out.emplace_back(x, y);
    return out;
}

PlotSeries series(PlotKind kind, std::vector<double> x, std::vector<double> y, std::string color) {
    PlotSeries s;
    s.kind = kind;
    s.x = std::move(x);
    s.y = std::move(y);
    s.color = std::move(color);
    return s;
}

PlotSpec spec_of(PlotKind kind, std::vector<PlotSeries> list) {
    PlotSpec p;
    p.kind = kind;
    p.series = std::move(list);
    return p;
}

constexpr double kTol = 0.03;  // coordinates are written with two decimals
const std::string kA = "#111111";
const std::string kB = "#222222";
const std::string kC = "#333333";

}  // namespace

TEST_CASE("Violin plots draw the density, not only the quartile box", "[io][plots]") {
    // Two modes at 0 and 4 with nothing between them.
    auto s = series(PlotKind::Violin, {0, 1, 2, 3, 4}, {0.4, 0.1, 0.0, 0.1, 0.2}, kA);
    s.name = "v";
    s.lower = {0.5};
    s.upper = {3.5};
    s.extra = {2.0};
    const std::string svg = render_plot_svg(spec_of(PlotKind::Violin, {s}));
    const auto outline = tags(svg, "polygon", "st-violin");
    REQUIRE(outline.size() == 1);
    const auto pts = points(outline[0]);
    REQUIRE(pts.size() == 10);  // right side up, left side down
    const auto width = [&](std::size_t k) { return pts[k].first - pts[9 - k].first; };
    CHECK(width(0) > 50.0);
    CHECK(width(1) == Approx(width(0) / 4).margin(kTol));
    CHECK(width(2) == Approx(0.0).margin(kTol));
    CHECK(width(4) == Approx(width(0) / 2).margin(kTol));
    CHECK(pts[0].second > pts[4].second);  // larger values are higher up
}

TEST_CASE("Box plots place overlay series on the boxes", "[io][plots]") {
    auto box = series(PlotKind::BoxWhisker, {1, 2}, {5, 6}, kA);
    box.lower = {4, 5};
    box.upper = {6, 7};
    box.extra = {5, 6};
    box.size = {3, 4};
    box.z = {8, 9};
    box.labels = {"first", "second"};
    auto outside = series(PlotKind::Scatter, {2}, {20}, kB);
    outside.name = "Outside";
    const std::string svg = render_plot_svg(spec_of(PlotKind::BoxWhisker, {box, outside}));
    const auto boxes = rects(svg, kA);
    REQUIRE(boxes.size() == 2);  // the outside points are not a third group
    const auto marks = circles(svg, kB);
    REQUIRE(marks.size() == 1);
    CHECK(marks[0].first == Approx(boxes[1].x + boxes[1].w / 2).margin(kTol));
    CHECK(marks[0].second < boxes[1].y);
}

TEST_CASE("Stacked bars share one slot and add up", "[io][plots]") {
    auto a = series(PlotKind::Bar, {}, {2, 4}, kA);
    auto b = series(PlotKind::Bar, {}, {-3, 1}, kB);
    auto c = series(PlotKind::Bar, {}, {1, 5}, kC);
    SECTION("grouped") {
        const std::string svg = render_plot_svg(spec_of(PlotKind::Bar, {a, b, c}));
        CHECK(rects(svg, kB)[0].x > rects(svg, kA)[0].x);
    }
    SECTION("stacked, negative values downwards") {
        a.stacked = b.stacked = c.stacked = true;
        const std::string svg = render_plot_svg(spec_of(PlotKind::Bar, {a, b, c}));
        const auto ra = rects(svg, kA), rb = rects(svg, kB), rc = rects(svg, kC);
        REQUIRE((ra.size() == 2 && rb.size() == 2 && rc.size() == 2));
        CHECK(ra[0].x == rb[0].x);
        CHECK(ra[0].x == rc[0].x);
        const double unit = ra[0].h / 2;
        CHECK(rb[0].h == Approx(3 * unit).margin(kTol));
        CHECK(rb[0].y == Approx(ra[0].y + ra[0].h).margin(kTol));  // starts at zero, goes down
        CHECK(rc[0].y + rc[0].h == Approx(ra[0].y).margin(kTol));  // on top of a
        CHECK(rc[1].y + rc[1].h == Approx(rb[1].y).margin(kTol));  // a, b, c in order
        CHECK(rc[1].y >= 0.0);                                     // the total of 10 fits
    }
    SECTION("Likert: segment ends given by the procedure") {
        a.stacked = b.stacked = true;
        a.y = {30};
        a.lower = {-40};
        a.upper = {-10};
        b.y = {20};
        b.lower = {-10};  // the middle level straddles zero
        b.upper = {10};
        const std::string svg = render_plot_svg(spec_of(PlotKind::Bar, {a, b}));
        const auto ra = rects(svg, kA), rb = rects(svg, kB);
        CHECK(ra[0].y == Approx(rb[0].y + rb[0].h).margin(kTol));
        CHECK(ra[0].h == Approx(1.5 * rb[0].h).margin(kTol));
    }
}

TEST_CASE("Waterfall bars float at the running total", "[io][plots]") {
    auto s = series(PlotKind::Waterfall, {1, 2, 3}, {10, 5, -3}, kA);
    SECTION("ends given") {
        s.lower = {0, 10, 12};
        s.upper = {10, 15, 15};
    }
    SECTION("ends derived from the steps") {}
    const auto r = rects(render_plot_svg(spec_of(PlotKind::Waterfall, {s})), "st-waterfall");
    REQUIRE(r.size() == 3);
    CHECK(r[1].h == Approx(r[0].h * 0.5).margin(kTol));
    CHECK(r[2].h == Approx(r[0].h * 0.3).margin(kTol));
    CHECK(r[1].y + r[1].h == Approx(r[0].y).margin(kTol));
    CHECK(r[2].y == Approx(r[1].y).margin(kTol));
}

TEST_CASE("Candlesticks show open, high, low and close", "[io][plots]") {
    auto s = series(PlotKind::Candlestick, {1, 2}, {12, 9}, kA);  // close
    s.extra = {10, 12};                                           // open
    s.upper = {14, 13};
    s.lower = {8, 8};
    auto avg = series(PlotKind::Line, {1, 2}, {12, 10.5}, kB);
    const std::string svg = render_plot_svg(spec_of(PlotKind::Candlestick, {s, avg}));
    const auto body = rects(svg, "st-candle");
    REQUIRE(body.size() == 2);
    CHECK(body[1].h == Approx(body[0].h * 1.5).margin(kTol));  // |12-9| against |10-12|
    CHECK(body[0].y == Approx(body[1].y).margin(kTol));        // both reach up to 12
    CHECK(tags(svg, "polyline", kB).size() == 1);

    s.extra.clear();  // high-low-close only
    const std::string hlc = render_plot_svg(spec_of(PlotKind::Candlestick, {s}));
    CHECK(rects(hlc, "st-candle").empty());
    CHECK(tags(hlc, "line", "stroke=\"#334155\"").size() == 4);  // a stem and a close tick each
}

TEST_CASE("Polar plots keep the aspect ratio", "[io][plots]") {
    const auto s = series(PlotKind::Polar, {2, 0, -2}, {0, 2, 0}, kA);  // r = 2 at 0, 90, 180 degrees
    const auto pts = circles(render_plot_svg(spec_of(PlotKind::Polar, {s})), kA);
    REQUIRE(pts.size() == 3);
    const double cx = (pts[0].first + pts[2].first) / 2;
    CHECK(pts[1].first == Approx(cx).margin(kTol));
    CHECK(pts[0].second - pts[1].second == Approx(pts[0].first - cx).margin(kTol));
    CHECK(pts[0].second == Approx(pts[2].second).margin(kTol));
}

TEST_CASE("Ternary plots accept proportions and triangle coordinates", "[io][plots]") {
    // 20% left, 30% right, 50% top, plus the three pure components.
    const double h = std::sqrt(3.0) / 2;
    auto xy = series(PlotKind::Ternary, {0.3 + 0.25, 0, 1, 0.5}, {0.5 * h, 0, 0, h}, kA);
    xy.z = {0.2, 1, 0, 0};
    PlotSpec a = spec_of(PlotKind::Ternary, {xy});
    a.col_labels = {"Left", "Right", "Top"};
    auto prop = series(PlotKind::Ternary, {0.5, 0, 0, 1}, {0.2, 1, 0, 0}, kA);
    prop.z = {0.3, 0, 1, 0};
    PlotSpec b = spec_of(PlotKind::Ternary, {prop});
    b.x_label = "Top";
    b.y_label = "Left";
    b.z_label = "Right";

    const std::string sa = render_plot_svg(a), sb = render_plot_svg(b);
    const auto pa = circles(sa, kA), pb = circles(sb, kA);
    REQUIRE(pa.size() == 4);
    REQUIRE(pb.size() == 4);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(pa[i].first == Approx(pb[i].first).margin(kTol));
        CHECK(pa[i].second == Approx(pb[i].second).margin(kTol));
    }
    const auto tri = tags(sa, "polygon", "st-ternary");
    REQUIRE(tri.size() == 1);
    const auto corner = points(tri[0]);  // left, right, top
    REQUIRE(corner.size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(pa[i + 1].first == Approx(corner[i].first).margin(kTol));
        CHECK(pa[i + 1].second == Approx(corner[i].second).margin(kTol));
    }
    CHECK(pa[0].first == Approx(0.2 * corner[0].first + 0.3 * corner[1].first + 0.5 * corner[2].first).margin(kTol));
    for (const char* name : {">Left<", ">Right<", ">Top<"}) {
        CHECK(sa.find(name) != std::string::npos);
        CHECK(sb.find(name) != std::string::npos);
    }
}

TEST_CASE("Radar plots draw one polygon per case", "[io][plots]") {
    auto s = series(PlotKind::Radar, {0, 1, 2, 3}, {1, 0.5, 1, 0}, kA);
    PlotSpec p = spec_of(PlotKind::Radar, {s, series(PlotKind::Radar, {0, 1, 2, 3}, {1, 1, 1, 1}, kB)});
    p.col_labels = {"a1", "a2", "a3", "a4"};
    const std::string svg = render_plot_svg(p);
    const auto poly = tags(svg, "polygon", "st-radar");
    REQUIRE(poly.size() == 2);
    const auto first = points(poly[0]), full = points(poly[1]);
    REQUIRE(first.size() == 4);
    const double cx = full[0].first, cy = full[1].second, r = cy - full[0].second;  // up, right, down, left
    CHECK(full[1].first - cx == Approx(r).margin(kTol));
    CHECK(first[1].first - cx == Approx(r / 2).margin(kTol));
    CHECK(first[3].first == Approx(cx).margin(kTol));
    CHECK(svg.find(">a3<") != std::string::npos);
}

TEST_CASE("Surfaces are drawn from the matrix", "[io][plots]") {
    PlotSpec p;
    p.kind = PlotKind::Surface3D;
    p.matrix = {{0, 1, 2}, {1, 2, 3}, {2, 3, 10}};
    CHECK(tags(render_plot_svg(p), "polygon", "st-surface").size() == 4);
    // The last patch is the nearest one: corners (r,c), (r,c+1), (r+1,c+1), (r+1,c). The edge
    // where the column changes ends in its corners 3 and 4, so the x label belongs on that side.
    p.x_label = "columns";
    p.y_label = "rows";
    const std::string labelled = render_plot_svg(p);
    const auto near_patch = points(tags(labelled, "polygon", "st-surface").back());
    REQUIRE(near_patch.size() == 4);
    const auto label_x = [&](const std::string& text) {
        const auto at = labelled.rfind("<text ", labelled.find(">" + text + "<"));
        return attr(labelled.substr(at, labelled.find('>', at) - at), "x");
    };
    const double front = near_patch[2].first;
    CHECK((near_patch[3].first < front) == (label_x("columns") < front));
    CHECK((near_patch[1].first < front) == (label_x("rows") < front));
    p.matrix[0][0] = std::nan("");  // a hole, not a failure
    CHECK(tags(render_plot_svg(p), "polygon", "st-surface").size() == 3);
}

TEST_CASE("The part of a surface outside the limits is marked", "[io][plots]") {
    PlotSpec p;
    p.kind = PlotKind::Surface3D;
    p.matrix = {{0, 1, 2}, {1, 2, 3}, {2, 3, 4}};
    p.col_labels = {"10", "20", "30"};
    p.row_labels = {"1", "2", "3"};
    const auto plain = render_plot_svg(p);
    CHECK(tags(plain, "polygon", "st-surface").size() == 4);
    CHECK(tags(plain, "polygon", "st-outside").empty());
    CHECK(tags(plain, "rect", "st-region-key").empty());

    // x <= 15 cuts the first column of patches in halves: 2 inside, 2 + 2 outside.
    p.region_x_upper = 15.0;
    const auto one = render_plot_svg(PlotSpec::from_json(p.to_json()));
    CHECK(tags(one, "polygon", "st-surface").size() == 6);
    CHECK(tags(one, "polygon", "st-outside").size() == 4);
    CHECK(tags(one, "rect", "st-region-key").size() == 2);
    CHECK(one.find("Outside limits") != std::string::npos);

    // A window inside the central four patches: 4 parts inside, each patch in 4 parts.
    p.region_x_lower = 15.0;
    p.region_x_upper = 25.0;
    p.region_y_lower = 1.5;
    p.region_y_upper = 2.5;
    auto svg = render_plot_svg(p);
    CHECK(tags(svg, "polygon", "st-surface").size() == 16);
    CHECK(tags(svg, "polygon", "st-outside").size() == 12);
    p.has_x_bounds = p.has_y_bounds = true;  // evenly spaced positions instead of labels
    p.x_min = 10;
    p.x_max = 30;
    p.y_min = 1;
    p.y_max = 3;
    p.col_labels = p.row_labels = {"a", "b", "c"};
    CHECK(tags(render_plot_svg(p), "polygon", "st-outside").size() == 12);
    p.region_x_lower = p.region_y_lower = -1e300;  // limits beyond the grid leave everything inside
    p.region_x_upper = p.region_y_upper = 1e300;
    CHECK(tags(render_plot_svg(p), "polygon", "st-outside").empty());
    p.region_x_upper = -5.0;
    CHECK(tags(render_plot_svg(p), "polygon", "st-outside").size() == 4);
    p.has_x_bounds = p.has_y_bounds = false;  // positions unknown: nothing is claimed
    CHECK(tags(render_plot_svg(p), "rect", "st-region-key").empty());
}

TEST_CASE("Diagram captions are drawn", "[io][plots]") {
    auto line = series(PlotKind::Line, {0, 1}, {0, 1}, kA);
    line.show_line = true;
    auto names = series(PlotKind::Scatter, {0.5}, {0.5}, kB);
    names.show_markers = false;
    names.labels = {"Case <1>"};
    CHECK(render_plot_svg(spec_of(PlotKind::Diagram, {line, names})).find("Case &lt;1&gt;") != std::string::npos);
}

TEST_CASE("Diagrams have no axes and keep their proportions", "[io][plots]") {
    auto square = series(PlotKind::Line, {0, 1, 1, 0, 0}, {0, 0, 1, 1, 0}, kA);
    square.show_line = true;
    square.show_markers = false;
    auto p = spec_of(PlotKind::Diagram, {square});
    p.x_label = "never shown";
    const auto svg = render_plot_svg(p, 900, 400);
    CHECK(svg.find("<line") == std::string::npos);  // neither grid nor ticks
    CHECK(svg.find("<text") == std::string::npos);
    const auto lines = tags(svg, "polyline", kA);
    REQUIRE(lines.size() == 1);
    double x0 = 0, y0 = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    REQUIRE(std::sscanf(lines[0].substr(lines[0].find("points=\"") + 8).c_str(), "%lf,%lf %lf,%lf %lf,%lf", &x0, &y0, &x1, &y1, &x2, &y2) == 6);
    CHECK(x1 - x0 == Approx(y1 - y2).epsilon(1e-3));
    CHECK(x1 - x0 > 200.0);
    CHECK(y2 >= 0.0);
    CHECK(y0 <= 400.0);
    CHECK(render_plot_svg(spec_of(PlotKind::Line, {square})).find("<line") != std::string::npos);  // other plots keep theirs
    p.series[0].labels = {"", "corner"};  // as in cause-and-effect diagrams
    CHECK(count(render_plot_svg(p), ">corner</text>") == 1);
    p.show_legend = true;
    p.series[0].name = "Set";
    p.series.push_back(p.series[0]);
    p.series[1].name = "Other";
    p.series.push_back(p.series[0]);
    p.series[2].name = "Captions";
    p.series[2].show_line = p.series[2].show_markers = false;
    CHECK(count(render_plot_svg(p), ">Other</text>") == 1);
    CHECK(count(render_plot_svg(p), ">Captions</text>") == 0);  // captions are not in the legend
}

TEST_CASE("Heatmap cells can be crossed out, rounded and left blank", "[io][plots]") {
    PlotSpec p;
    p.kind = PlotKind::Heatmap;
    p.matrix = {{1.0, 0.123456, -0.7}, {0.123456, 1.0, -0.0001}, {-0.7, -0.0001, 1.0}};
    const auto before = render_plot_svg(p);
    CHECK(before.find(">0.123<") != std::string::npos);
    CHECK(count(before, ">X<") == 0);

    p.cell_decimals = 2;
    p.crossed_cells = {{false, true}, {true}};  // shorter rows are allowed
    p.show_diagonal = false;
    p.has_z_bounds = true;
    p.z_min = -1.0;
    p.z_max = 1.0;
    const auto svg = render_plot_svg(PlotSpec::from_json(p.to_json()));
    CHECK(count(svg, ">X<") == 2);
    CHECK(count(svg, ">0.12<") == 0);
    CHECK(count(svg, ">-0.70<") == 2);
    CHECK(count(svg, ">0.00<") == 2);  // not "-0.00"
    CHECK(count(svg, ">1.00<") == 0);
    CHECK(tags(svg, "rect", "fill=\"#FFFFFF\" stroke=\"#E2E8F0\"").size() == 3 + tags(before, "rect", "fill=\"#FFFFFF\" stroke=\"#E2E8F0\"").size());
    CHECK(svg.find(">-1<") != std::string::npos);  // ends of the colour scale
    p.show_cell_values = false;
    const auto quiet = render_plot_svg(p);
    CHECK(count(quiet, ">X<") == 2);
    CHECK(count(quiet, ">-0.70<") == 0);
    const auto json = PlotSpec{}.to_json();
    for (const char* key : {"crossed_cells", "cell_decimals", "show_cell_values", "show_diagonal", "z_min", "frames"}) CHECK_FALSE(json.contains(key));
}

TEST_CASE("Long labels are cut between characters", "[io][plots][utf8]") {
    // The two-byte letters fall on every byte offset the old cut used.
    for (const std::string pad : {"", "x"}) {
        const std::string label = pad + "\xC3\xA1\xC5\xB1\xC3\xA1\xC5\xB1\xC3\xA1\xC5\xB1\xC3\xA1\xC5\xB1\xC3\xA1\xC5\xB1"
                                        "\xC3\xA1\xC5\xB1\xC3\xA1\xC5\xB1\xC3\xA1\xC5\xB1\xC3\xA1\xC5\xB1";
        for (const PlotKind kind : {PlotKind::Bar, PlotKind::Pareto, PlotKind::Heatmap, PlotKind::Waterfall}) {
            auto s = series(kind, {}, {3, 2}, kA);
            s.name = label;
            s.labels = {label, label};
            PlotSpec p = spec_of(kind, {s, s});
            p.matrix = {{1, 2}, {3, 4}};
            p.row_labels = p.col_labels = {label, label};
            const std::string svg = render_plot_svg(p);
            CHECK(st::io::is_valid_utf8(svg));
            CHECK(svg.find("...") != std::string::npos);
        }
    }
    // Twelve two-byte letters are twelve characters: not cut.
    std::string twelve;
    for (int i = 0; i < 12; ++i) twelve += "\xC3\xA1";
    auto s = series(PlotKind::Bar, {}, {1}, kA);
    s.labels = {twelve};
    CHECK(render_plot_svg(spec_of(PlotKind::Bar, {s})).find(">" + twelve + "<") != std::string::npos);
}

TEST_CASE("Axes keep the shape of very small and closely spaced values", "[io][plots]") {
    const auto tiny = circles(render_plot_svg(spec_of(PlotKind::Scatter,
        {series(PlotKind::Scatter, {1, 2, 3}, {1e-15, 2e-15, 3e-15}, kA)})), kA);
    REQUIRE(tiny.size() == 3);
    CHECK(tiny[0].second - tiny[2].second > 100.0);
    CHECK(tiny[0].second - tiny[1].second == Approx(tiny[1].second - tiny[2].second).margin(kTol));

    const std::string svg = render_plot_svg(spec_of(PlotKind::Scatter,
        {series(PlotKind::Scatter, {1, 2, 3}, {100001, 100002, 100003}, kA)}));
    CHECK(svg.find(">100001<") != std::string::npos);
    CHECK(svg.find(">100002<") != std::string::npos);

    // Constant and extreme data still finish with a finite picture.
    for (const double v : {0.0, 1e17, 1e308}) {
        const std::string flat = render_plot_svg(spec_of(PlotKind::Scatter,
            {series(PlotKind::Scatter, {1, 2}, {-v, v}, kA)}));
        CHECK(flat.find("nan") == std::string::npos);
        CHECK(flat.find("inf") == std::string::npos);
        CHECK(circles(flat, kA).size() == 2);
    }
}

TEST_CASE("HTML reports show procedure warnings and small scalars", "[io][html]") {
    st::engine::ProcedureOutput out;
    out.procedure_id = "X";
    out.warnings = {"3 rows with n<2 ignored"};
    out.scalars["p_value"] = 2.5e-15;
    for (const std::string& html : {st::io::export_output_html(out, "T"), st::io::export_session_html({out}, "S")}) {
        CHECK(html.find("<strong>Warnings</strong>") != std::string::npos);
        CHECK(html.find("<li>3 rows with n&lt;2 ignored</li>") != std::string::npos);
        CHECK(html.find("2.5e-15") != std::string::npos);  // was shown as 0
    }
}

TEST_CASE("Script images are embedded as data URIs only", "[io][html][security]") {
    st::engine::ProcedureOutput out;
    out.procedure_id = "X";
    out.images.push_back({"k1", "\"><script>alert(1)</script>", "image/svg+xml",
                          "<svg onload=\"alert(2)\"><script>alert(3)</script></svg>"});
    // Every byte value class and all three padding lengths; expected text from Python's base64.
    out.images.push_back({"png0", "", "image/png", std::string("\x89PNG\r\n\x1a\n\x00", 9)});
    out.images.push_back({"png1", "", "image/png", std::string("\xFF\xFE\xFD\xFC", 4)});
    out.images.push_back({"png2", "", "image/png", std::string("\xFB\xEF", 2)});
    out.images.push_back({"html", "", "text/html", "<b>SECRETBODY</b>"});
    out.images.push_back({"odd", "", "image/png\" onerror=\"alert(4)", "Q"});
    for (const std::string& html : {st::io::export_output_html(out, "T"), st::io::export_session_html({out}, "S")}) {
        CHECK(html.find("<script") == std::string::npos);
        CHECK(html.find("onload") == std::string::npos);
        CHECK(html.find("onerror=\"") == std::string::npos);
        CHECK(html.find("SECRETBODY") == std::string::npos);
        CHECK(html.find("alt=\"&quot;&gt;&lt;script&gt;alert(1)&lt;/script&gt;\"") != std::string::npos);
        CHECK(html.find("src=\"data:image/svg+xml;base64,"
                        "PHN2ZyBvbmxvYWQ9ImFsZXJ0KDIpIj48c2NyaXB0PmFsZXJ0KDMpPC9zY3JpcHQ+PC9zdmc+\"") != std::string::npos);
        CHECK(html.find("src=\"data:image/png;base64,iVBORw0KGgoA\"") != std::string::npos);
        CHECK(html.find("src=\"data:image/png;base64,//79/A==\"") != std::string::npos);
        CHECK(html.find("src=\"data:image/png;base64,++8=\"") != std::string::npos);
        CHECK(count(html, "<img ") == 4);
        CHECK(count(html, "Image not shown") == 2);
    }
}

TEST_CASE("HTML files are written atomically to non-ASCII paths", "[io][html]") {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / L"st_html_\u0151\u4E2D";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const fs::path file = dir / L"jelent\u00E9s.html";
    st::engine::ProcedureOutput out;
    out.title = "Report";
    REQUIRE(st::io::write_output_html(out, file, "").has_value());
    REQUIRE(st::io::write_output_html(out, file, "Second").has_value());
    std::ifstream in(file, std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(in), {}};
    in.close();
    CHECK(text.find("<h1>Second</h1>") != std::string::npos);
    CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 1);  // no temporary left
    CHECK_FALSE(st::io::write_output_html(out, dir / "missing" / "a.html", "").has_value());
    fs::remove_all(dir);
}

TEST_CASE("Generated sample data are labelled as simulated", "[io][samples]") {
    for (const auto& info : st::io::list_sample_datasets()) {
        CHECK(info.description.starts_with("Simulated "));
    }
}

TEST_CASE("Outlines, rays and labels are drawn where the data are", "[io][html][plot]") {
    PlotSpec p;
    p.kind = PlotKind::GeoMap;
    p.show_axes = false;
    p.aspect = 2.0;  // a y unit is twice as long as an x unit
    st::engine::PlotShape a, tiny;
    a.name = a.label = "Big <A>";
    a.fill = "#112233";
    a.rings = {{0, 0, 40, 0, 40, 20, 0, 20}, {10, 5, 20, 5, 20, 10, 10, 10}};
    a.label_x = 30;
    a.label_y = 15;
    a.rays = {0, 0, 40, 20};
    tiny.name = tiny.label = "Somewhere";
    tiny.rings = {{41, 0, 42, 0, 42, 1, 41, 1}};
    tiny.label_x = 41.5;
    tiny.label_y = 0.5;
    p.shapes = {a, tiny};
    p.has_x_bounds = p.has_y_bounds = true;  // room for the label beside the outlines
    p.x_min = -20;
    p.x_max = 70;
    p.y_min = -10;
    p.y_max = 30;
    p.legend = {{"Heading", ""}, {"Class & 1", "#112233"}};
    const auto svg = render_plot_svg(p, 640, 480);
    const auto paths = tags(svg, "path", "fill-rule=\"evenodd\"");
    REQUIRE(paths.size() == 2);
    const auto d = paths[0].substr(paths[0].find(" d=\"") + 4);
    CHECK(count(d.substr(0, d.find('"')), "Z") == 2);  // the outline and its hole
    double x0 = 0, y0 = 0, x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    REQUIRE(std::sscanf(d.c_str(), "M%lf %lfL%lf %lfL%lf %lf", &x0, &y0, &x1, &y1, &x2, &y2) == 6);
    CHECK((y1 - y2) / 20.0 == Approx(2.0 * (x1 - x0) / 40.0).epsilon(1e-3));
    CHECK(x0 >= 0.0);
    CHECK(y2 >= 0.0);
    CHECK(tags(svg, "path", "st-rays").size() == 1);
    CHECK(tags(svg, "line", "st-leader").size() == 1);  // only the label that does not fit is set aside
    CHECK(svg.find("Big &lt;A&gt;") != std::string::npos);
    CHECK(svg.find("Class &amp; 1") != std::string::npos);
    CHECK(svg.find("<A>") == std::string::npos);
}

TEST_CASE("Labels moved by the user stay where they were put", "[io][html][plot]") {
    PlotSpec p;
    p.show_axes = false;
    st::engine::PlotShape s;
    s.label = "Here";
    s.rings = {{0, 0, 100, 0, 100, 100, 0, 100}};
    s.label_x = 50;
    s.label_y = 50;
    p.shapes = {s};
    const auto at = [&] {
        const auto svg = render_plot_svg(p, 640, 480);
        const auto text = tags(svg, "text", "").back();
        double x = 0, y = 0;
        CHECK(std::sscanf(text.c_str() + text.find("x=\""), "x=\"%lf\" y=\"%lf\"", &x, &y) == 2);
        return std::vector<double>{x, y, static_cast<double>(tags(svg, "line", "st-leader").size())};
    };
    const auto before = at();
    p.shapes[0].label_dx = 25;
    p.shapes[0].label_dy = 10;
    const auto after = at();
    CHECK(after[0] > before[0] + 60.0);
    CHECK(after[1] < before[1] - 20.0);
    CHECK(after[2] == 0.0);  // still on its region
    p.shapes[0].label_dx = 1e9;
    CHECK(at()[0] < 640.0);
}

TEST_CASE("Outlines survive the JSON round trip", "[io][html][plot]") {
    PlotSpec p;
    st::engine::PlotShape s;
    s.name = "n";
    s.label = "l";
    s.fill = "#010203";
    s.line_color = "";
    s.ray_color = "#040506";
    s.label_x = 1.5;
    s.label_y = 2.5;
    s.line_width = 3.0;
    s.rings = {{0, 1, 2, 3, 4, 5}, {6, 7, 8, 9, 10, 11}};
    s.rays = {1, 2, 3, 4};
    s.label_dx = -0.5;
    p.shapes = {s};
    p.legend = {{"a", "#111111"}, {"b", ""}};
    p.aspect = 1.25;
    p.show_axes = false;
    PlotFrame first, second;
    first.label = "1990";
    second.label = "2000";
    second.subtitle = "Year = 2000";
    second.fills = {"#0A0B0C"};
    second.names = {"n: 5"};
    second.labels = {""};
    second.series = {series(PlotKind::Bubble, {1}, {2}, kA)};
    second.legend = {{"c", "#222222"}};
    second.annotations = {"note"};
    p.frames = {first, second};
    p.frame = 1;
    p.frame_name = "Year";
    p.frame_playback = false;
    const auto q = PlotSpec::from_json(p.to_json());
    REQUIRE(q.shapes.size() == 1);
    CHECK(q.shapes[0].rings == s.rings);
    CHECK(q.shapes[0].rays == s.rays);
    CHECK(q.shapes[0].line_color.empty());
    CHECK(q.shapes[0].ray_color == s.ray_color);
    CHECK(q.shapes[0].label_y == 2.5);
    CHECK(q.legend.at(1).label == "b");
    CHECK(q.aspect == 1.25);
    CHECK(q.shapes[0].label_dx == -0.5);
    REQUIRE(q.frames.size() == 2);
    CHECK(q.frame == 1);
    CHECK(q.frame_name == "Year");
    CHECK_FALSE(q.frame_playback);
    CHECK(q.frames[0].series.empty());
    CHECK(q.frames[1].label == "2000");
    CHECK(q.frames[1].subtitle == "Year = 2000");
    CHECK(q.frames[1].fills == second.fills);
    CHECK(q.frames[1].names == second.names);
    CHECK(q.frames[1].labels == second.labels);
    CHECK(q.frames[1].series.at(0).y == std::vector<double>{2});
    CHECK(q.frames[1].legend.at(0).color == "#222222");
    CHECK(q.frames[1].annotations == second.annotations);
    // A damaged file must not lead outside the list.
    auto j = p.to_json();
    j["frame"] = 99;
    j["frames"].push_back(5);
    CHECK(PlotSpec::from_json(j).frame == 0);
    j["frame"] = "x";
    j["frames"][1]["fills"] = 3;
    CHECK(PlotSpec::from_json(j).frames.size() == 2);
    CHECK_FALSE(q.show_axes);
    CHECK_FALSE(PlotSpec{}.to_json().contains("shapes"));  // other plots are stored as before
    CHECK(PlotSpec::from_json(PlotSpec{}.to_json()).show_axes);
}

TEST_CASE("Labels of neighbouring vertical lines do not overlap", "[io][html][plot]") {
    PlotSpec p;
    p.kind = PlotKind::Line;
    PlotSeries s;
    s.x = {0, 100};
    s.y = {0, 1};
    p.series = {s};
    p.ref_lines = {{false, 50.0, "Alternative", "#ABCDEF", "solid"}, {false, 51.0, "Upper limit", "#ABCDEF", "dash"}, {false, 99.9, "At the edge", "#ABCDEF", "dash"}};
    const auto texts = tags(render_plot_svg(p, 640, 480), "text", "#ABCDEF");
    REQUIRE(texts.size() == 3);
    CHECK(attr(texts[1], "y") >= attr(texts[0], "y") + 10.0);
    CHECK(attr(texts[2], "y") == attr(texts[0], "y"));
    CHECK(attr(texts[2], "x") < 640.0 - 50.0);
}

TEST_CASE("Histogram heights do not depend on the class limits", "[plots][html]") {
    PlotSeries s;
    s.kind = PlotKind::Histogram;
    s.x = {1005, 1015, 1025};
    s.y = {2, 5, 1};
    s.lower = {1000, 1010, 1020};
    s.upper = {1010, 1020, 1030};
    const std::string svg = render_plot_svg(spec_of(PlotKind::Histogram, {s}));
    double tallest = 0.0;
    const std::regex bar("<rect x=\"[^\"]*\" y=\"[^\"]*\" width=\"[^\"]*\" height=\"([0-9.]+)\" fill=\"[^\"]*\" fill-opacity=\"0.75\"");
    for (std::sregex_iterator it(svg.begin(), svg.end(), bar), end; it != end; ++it) tallest = std::max(tallest, std::stod((*it)[1]));
    CHECK(tallest > 100.0);
}
