// =============================================================================
//  tests/ui/test_render.cpp — Geometry of the plot canvas, measured in pixels
// =============================================================================
//  Every test draws in pure colours nothing else in the plot uses and compares
//  where those pixels are with where the data says they belong.

#include "st/engine/procedure.hpp"
#include "st/engine/registry.hpp"
#include "st/proc/plots_snapstats.hpp"
#include "st/ui/plot_canvas_widget.hpp"

#include <QElapsedTimer>
#include <QImage>
#include <QRect>
#include <QTest>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

using st::engine::PlotKind;
using st::engine::PlotSeries;
using st::engine::PlotSpec;

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

[[nodiscard]] QImage render(const PlotSpec& spec, int w = 800, int h = 600, double scale = 1.0) {
    st::ui::PlotCanvasWidget canvas;
    st::model::GraphicsProfile profile;
    profile.show_grid_x = false;
    profile.show_grid_y = false;
    profile.show_legend = false;
    canvas.setGraphicsProfile(profile);
    canvas.setPlotSpec(spec);
    return canvas.renderToImage(w, h, scale);
}

// 'r', 'g' or 'b' when that channel clearly dominates.
[[nodiscard]] char hueOf(QRgb c) {
    const int r = qRed(c), g = qGreen(c), b = qBlue(c);
    if (r > g + 60 && r > b + 60) return 'r';
    if (g > r + 60 && g > b + 60) return 'g';
    if (b > r + 60 && b > g + 60) return 'b';
    return ' ';
}

[[nodiscard]] QRect boxOf(const QImage& img, char hue) {
    QRect box;
    for (int y = 0; y < img.height(); ++y) {
        for (int x = 0; x < img.width(); ++x) {
            if (hueOf(img.pixel(x, y)) == hue) box |= QRect(x, y, 1, 1);
        }
    }
    return box;
}

[[nodiscard]] int widthAt(const QImage& img, char hue, int y) {
    int n = 0;
    for (int x = 0; x < img.width(); ++x) n += hueOf(img.pixel(x, y)) == hue;
    return n;
}

[[nodiscard]] PlotSeries series(PlotKind kind, const std::string& color, std::vector<double> x,
                                std::vector<double> y) {
    PlotSeries s;
    s.name = color;
    s.kind = kind;
    s.color = color;
    s.x = std::move(x);
    s.y = std::move(y);
    return s;
}

[[nodiscard]] bool near(double a, double b, double tol) { return std::abs(a - b) <= tol; }

const std::string kRed = "#FF0000";
const std::string kGreen = "#00C000";
const std::string kBlue = "#0000FF";

}  // namespace

#define NEAR(a, b, tol) QVERIFY2(near((a), (b), (tol)), qPrintable(QStringLiteral("%1 vs %2").arg(double(a)).arg(double(b))))

class RenderTests : public QObject {
    Q_OBJECT
private slots:
    void stackedBars();
    void histogramShowsSpecLimits();
    void extremeRangesFinish();
    void tinyRangeKeepsItsShape();
    void missingValues();
    void boxColoursAndPositions();
    void oneSeriesManyBoxes();
    void violinFollowsDensity();
    void polarIsCartesian();
    void ternaryEncodings();
    void surfacePeak();
    void surfaceLabels();
    void trellisPanels();
    void chernoffFaces();
    void windRoseWedges();
    void diagramGeometry();
    void floatingWaterfall();
    void highLowClose();
    void parallelScale();
    void realProcedures();
    void scaledExport();
    void wheelNeedsCtrlOrFocus();
};

void RenderTests::stackedBars() {
    PlotSpec spec;
    spec.kind = PlotKind::Bar;
    for (const auto& [color, value] : {std::pair{kRed, 3.0}, {kBlue, 6.0}}) {
        auto s = series(PlotKind::Bar, color, {}, {value});
        s.labels = {"A"};
        s.stacked = true;
        spec.series.push_back(s);
    }
    const QImage img = render(spec);
    const QRect red = boxOf(img, 'r');
    const QRect blue = boxOf(img, 'b');
    QVERIFY(!red.isEmpty() && !blue.isEmpty());
    NEAR(red.center().x(), blue.center().x(), 2);
    NEAR(blue.bottom(), red.top(), 3);                          // on top of it, not beside
    NEAR(blue.height() / double(red.height()), 2.0, 0.08);      // 6 : 3

    // The same data side by side.
    for (auto& s : spec.series) s.stacked = false;
    const QImage flat = render(spec);
    QVERIFY(boxOf(flat, 'r').right() <= boxOf(flat, 'b').left() + 2);
    NEAR(boxOf(flat, 'r').bottom(), boxOf(flat, 'b').bottom(), 2);

    // Diverging charts give the ends of each part.
    auto split = spec;
    for (auto& s : split.series) s.stacked = true;
    split.series[0].lower = {-3.0};
    split.series[0].upper = {0.0};
    split.series[1].lower = {0.0};
    split.series[1].upper = {6.0};
    const QImage div = render(split);
    NEAR(boxOf(div, 'b').bottom(), boxOf(div, 'r').top(), 3);
    NEAR(boxOf(div, 'b').height() / double(boxOf(div, 'r').height()), 2.0, 0.08);

    // Negative parts go down from zero instead of eating the positive ones.
    spec.series[1].y = {-3.0};
    for (auto& s : spec.series) s.stacked = true;
    const QImage neg = render(spec);
    NEAR(boxOf(neg, 'r').bottom(), boxOf(neg, 'b').top(), 3);
    NEAR(boxOf(neg, 'r').height(), boxOf(neg, 'b').height(), 4);
}

void RenderTests::histogramShowsSpecLimits() {
    PlotSpec spec;
    spec.kind = PlotKind::Histogram;
    spec.series.push_back(series(PlotKind::Histogram, kBlue, {4, 5, 6}, {2, 5, 2}));
    spec.ref_lines.push_back({false, 0.0, "", kRed, "solid"});
    spec.ref_lines.push_back({false, 10.0, "", kRed, "solid"});
    const QImage img = render(spec);
    const QRect lines = boxOf(img, 'r');
    const QRect bars = boxOf(img, 'b');
    QVERIFY(!lines.isEmpty() && !bars.isEmpty());
    // Lines at 0 and 10 are 10 units apart; bars cover 3.5 to 6.5.
    const double unit = lines.width() / 10.0;
    NEAR(bars.center().x(), lines.center().x(), 3);
    NEAR(bars.width(), 3.0 * unit, 0.35 * unit);
}

void RenderTests::extremeRangesFinish() {
    QElapsedTimer t;
    t.start();
    for (const auto kind : {PlotKind::Scatter, PlotKind::Line, PlotKind::Bar, PlotKind::Histogram,
                            PlotKind::BoxWhisker, PlotKind::ControlChart, PlotKind::Pareto,
                            PlotKind::Candlestick, PlotKind::Waterfall, PlotKind::Polar, PlotKind::MultiPanel}) {
        for (const auto& y : std::vector<std::vector<double>>{
                 {1e17, 1e17, 1e17}, {1e17, 1e17 + 16, 1e17}, {-1.7e308, 0, 1.7e308},
                 {5e-324, 0, 5e-324}, {0, 0, 0}, {kNaN, kNaN, kNaN}, {kInf, -kInf, 1}, {}}) {
            PlotSpec spec;
            spec.kind = kind;
            auto s = series(kind, kBlue, {1, 2, 3}, y);
            s.x.resize(y.size());
            s.lower = s.upper = s.extra = y;
            spec.series.push_back(s);
            QVERIFY(!render(spec, 320, 200).isNull());
        }
    }
    QVERIFY2(t.elapsed() < 30000, qPrintable(QString::number(t.elapsed())));

    // A constant series is drawn in the middle, not lost.
    PlotSpec flat;
    flat.series.push_back(series(PlotKind::Scatter, kBlue, {1, 2, 3}, {1e17, 1e17, 1e17}));
    const QImage img = render(flat);
    NEAR(boxOf(img, 'b').center().y(), img.height() / 2.0, img.height() * 0.15);
}

void RenderTests::tinyRangeKeepsItsShape() {
    PlotSpec spec;
    spec.series.push_back(series(PlotKind::Scatter, kBlue, {1, 2, 3}, {1e-15, 2e-15, 3e-15}));
    const QImage img = render(spec);
    QVERIFY2(boxOf(img, 'b').height() > img.height() / 2, "small values were flattened to a line");
}

void RenderTests::missingValues() {
    PlotSpec with;
    with.series.push_back(series(PlotKind::Scatter, kBlue, {1, 2, 3, 4}, {1, kNaN, 3, kInf}));
    PlotSpec without;
    without.series.push_back(series(PlotKind::Scatter, kBlue, {1, 3}, {1, 3}));
    QCOMPARE(boxOf(render(with), 'b').height(), boxOf(render(without), 'b').height());
}

void RenderTests::boxColoursAndPositions() {
    PlotSpec spec;
    spec.kind = PlotKind::BoxWhisker;
    spec.series.push_back(series(PlotKind::BoxWhisker, kGreen, {}, {}));  // empty group is skipped
    auto summary = series(PlotKind::BoxWhisker, kRed, {}, {});
    summary.lower = {2};
    summary.upper = {4};
    summary.extra = {3, 0, 10};  // median, whisker low, whisker high
    spec.series.push_back(summary);
    spec.series.push_back(series(PlotKind::BoxWhisker, kBlue, {}, {4, 5, 6, 7, 8}));
    const QImage img = render(spec);
    const QRect red = boxOf(img, 'r');
    const QRect blue = boxOf(img, 'b');
    QVERIFY(boxOf(img, 'g').isEmpty());
    QVERIFY(red.right() < blue.left());
    // Red spans 0..10 and blue 4..8 on the same axis.
    const double unit = red.height() / 10.0;
    NEAR(blue.height(), 4.0 * unit, 0.3 * unit);
    NEAR(red.bottom() - blue.bottom(), 4.0 * unit, 0.3 * unit);
}

void RenderTests::oneSeriesManyBoxes() {
    PlotSpec spec;
    spec.kind = PlotKind::BoxWhisker;
    auto s = series(PlotKind::BoxWhisker, kBlue, {1, 2, 3}, {});
    s.lower = {1, 5, 9};
    s.upper = {2, 6, 10};
    s.extra = {1.5, 5.5, 9.5};
    s.size = {0, 4, 8};
    s.z = {3, 7, 11};
    s.labels = {"a", "b", "c"};
    spec.series.push_back(s);
    auto mean = series(PlotKind::Scatter, kRed, {3}, {9.5});
    spec.series.push_back(mean);
    const QImage img = render(spec);
    // Three separate columns of blue
    int runs = 0;
    bool inside = false;
    for (int x = 0; x < img.width(); ++x) {
        bool any = false;
        for (int y = 0; y < img.height() && !any; ++y) any = hueOf(img.pixel(x, y)) == 'b';
        if (any && !inside) ++runs;
        inside = any;
    }
    QCOMPARE(runs, 3);
    // The mean belongs to the third box: right of the middle.
    QVERIFY(boxOf(img, 'r').left() > img.width() / 2);
}

void RenderTests::violinFollowsDensity() {
    PlotSpec spec;
    spec.kind = PlotKind::Violin;
    // Two modes, at 2 and 8, with a waist at 5
    auto s = series(PlotKind::Violin, kBlue, {}, {});
    for (int i = 0; i <= 100; ++i) {
        const double v = i / 10.0;
        s.x.push_back(v);
        s.y.push_back(std::exp(-(v - 2) * (v - 2)) + std::exp(-(v - 8) * (v - 8)));
    }
    s.lower = {2};
    s.upper = {8};
    s.extra = {5, 0, 10};
    spec.series.push_back(s);
    const QImage img = render(spec);
    const QRect box = boxOf(img, 'b');
    const auto yAt = [&](double v) { return static_cast<int>(box.bottom() - v / 10.0 * box.height()); };
    QVERIFY(widthAt(img, 'b', yAt(8)) > 4 * widthAt(img, 'b', yAt(4.8)));
    NEAR(widthAt(img, 'b', yAt(2)), widthAt(img, 'b', yAt(8)), 8);
}

void RenderTests::polarIsCartesian() {
    PlotSpec spec;
    spec.kind = PlotKind::Polar;
    spec.series.push_back(series(PlotKind::Polar, kRed, {1}, {0}));    // angle 0
    spec.series.push_back(series(PlotKind::Polar, kBlue, {0}, {1}));   // 90 degrees
    spec.series.push_back(series(PlotKind::Polar, kGreen, {-1}, {0})); // 180 degrees
    const QImage img = render(spec);
    const QPoint r = boxOf(img, 'r').center(), b = boxOf(img, 'b').center(), g = boxOf(img, 'g').center();
    NEAR(r.y(), g.y(), 2);
    NEAR(b.x(), (r.x() + g.x()) / 2.0, 2);
    NEAR(r.y() - b.y(), (r.x() - g.x()) / 2.0, 3);  // the same radius, upwards
}

void RenderTests::ternaryEncodings() {
    // The three pure components and the centre, first as proportions.
    PlotSpec mix;
    mix.kind = PlotKind::Ternary;
    auto add = [](PlotSpec& spec, const std::string& color, double x, double y, double z) {
        auto s = series(PlotKind::Ternary, color, {x}, {y});
        s.z = {z};
        spec.series.push_back(s);
    };
    add(mix, kRed, 1, 0, 0);
    add(mix, kGreen, 0, 1, 0);
    add(mix, kBlue, 0, 0, 1);
    QImage img = render(mix);
    QPoint top = boxOf(img, 'r').center(), left = boxOf(img, 'g').center(), right = boxOf(img, 'b').center();
    QVERIFY(top.y() < left.y() - 100);
    NEAR(left.y(), right.y(), 2);
    NEAR(top.x(), (left.x() + right.x()) / 2.0, 2);
    // Equilateral
    NEAR(left.y() - top.y(), (right.x() - left.x()) * std::sqrt(3.0) / 2.0, 4);

    // TERNARYPLOT: plot coordinates tx = b + c/2, ty = c sqrt(3)/2, z = a.
    const double h = std::sqrt(3.0) / 2.0;
    PlotSpec tp;
    tp.kind = PlotKind::Ternary;
    tp.col_labels = {"a", "b", "c"};
    add(tp, kGreen, 0, 0, 1);           // pure a
    add(tp, kBlue, 1, 0, 0);            // pure b
    add(tp, kRed, 0.5, h, 0);           // pure c
    img = render(tp);
    NEAR(boxOf(img, 'g').center().x(), left.x(), 2);
    NEAR(boxOf(img, 'g').center().y(), left.y(), 2);
    NEAR(boxOf(img, 'b').center().x(), right.x(), 2);
    NEAR(boxOf(img, 'r').center().y(), top.y(), 2);
    // Centroid: a third of the height above the base
    tp.series.clear();
    add(tp, kRed, 0.5, h / 3.0, 1.0 / 3.0);
    img = render(tp);
    NEAR(boxOf(img, 'r').center().x(), top.x(), 2);
    NEAR(boxOf(img, 'r').center().y(), left.y() - (left.y() - top.y()) / 3.0, 3);
}

void RenderTests::surfacePeak() {
    const auto spec = [](std::size_t pr, std::size_t pc) {
        PlotSpec s;
        s.kind = PlotKind::Surface3D;
        s.matrix.assign(9, std::vector<double>(9, 0.0));
        // Two by two, so that one patch is flat and has the top colour, yellow
        for (std::size_t k = 0; k < 4; ++k) s.matrix[pr + k / 2][pc + k % 2] = 1.0;
        return s;
    };
    // Moving the peak along the columns moves it right, along the rows left.
    const auto topOf = [](const QImage& img) {
        for (int y = 0; y < img.height(); ++y) {
            for (int x = 0; x < img.width(); ++x) {
                const QRgb c = img.pixel(x, y);
                if (qRed(c) > 200 && qGreen(c) > 180 && qBlue(c) < 100) return QPoint(x, y);
            }
        }
        return QPoint(-1, -1);
    };
    const QPoint right = topOf(render(spec(1, 6)));
    const QPoint left = topOf(render(spec(6, 1)));
    const QPoint back = topOf(render(spec(1, 1)));
    QVERIFY(right.x() > 0 && left.x() > 0 && back.x() > 0);
    QVERIFY(left.x() < back.x() - 50);
    QVERIFY(right.x() > back.x() + 50);
    QVERIFY(back.y() < right.y());
}

void RenderTests::surfaceLabels() {
    // Where the picture changes when an axis title is added.
    const auto centre = [](const std::string& x, const std::string& y) {
        PlotSpec s;
        s.kind = PlotKind::Surface3D;
        s.matrix.assign(4, std::vector<double>(4, 0.0));
        s.matrix[0][0] = 1.0;
        const QImage bare = render(s);
        s.x_label = x;
        s.y_label = y;
        const QImage named = render(s);
        QRect box;
        for (int py = 0; py < bare.height(); ++py) {
            for (int px = 0; px < bare.width(); ++px) {
                if (bare.pixel(px, py) != named.pixel(px, py)) box |= QRect(px, py, 1, 1);
            }
        }
        return box.isEmpty() ? -1 : box.center().x();
    };
    // Columns (x) run along the front left edge, rows (y) along the front right one.
    const int x = centre("title", "");
    const int y = centre("", "title");
    QVERIFY(x > 0 && x < 400);
    QVERIFY(y > 400);
}

void RenderTests::trellisPanels() {
    PlotSpec spec;
    spec.kind = PlotKind::MultiPanel;
    for (const auto& c : {kRed, kBlue, kGreen}) {
        spec.series.push_back(series(PlotKind::Scatter, c, {0, 1, 2}, {0, 1, 2}));
    }
    const QImage img = render(spec);
    const QRect a = boxOf(img, 'r'), b = boxOf(img, 'b'), c = boxOf(img, 'g');
    QVERIFY(a.right() < b.left());    // first row
    QVERIFY(a.bottom() < c.top());    // second row
    NEAR(a.top(), b.top(), 2);
    NEAR(a.width(), b.width(), 2);
    NEAR(a.height(), c.height(), 2);  // one common scale
}

void RenderTests::chernoffFaces() {
    const std::vector<std::string> names{"Face Height", "Face Width"};
    PlotSpec spec;
    spec.kind = PlotKind::Diagram;
    for (const auto& [color, w] : {std::pair{kRed, 0.0}, {kBlue, 1.0}}) {
        auto s = series(PlotKind::Radar, color, {}, {0.5, w});
        s.labels = names;
        spec.series.push_back(s);
    }
    const QImage img = render(spec);
    const QRect narrow = boxOf(img, 'r'), wide = boxOf(img, 'b');
    QVERIFY(!narrow.isEmpty() && !wide.isEmpty());
    QVERIFY(wide.width() > narrow.width() * 1.3);
    NEAR(wide.height(), narrow.height(), 4);
}

void RenderTests::windRoseWedges() {
    PlotSpec spec;
    spec.kind = PlotKind::Polar;
    // 90 degrees wide: the first centred on north, radius 0-10, the second on east, 5-10.
    auto north = series(PlotKind::Polar, kRed, {0}, {10});
    north.lower = {0}; north.upper = {10}; north.extra = {0}; north.size = {90};
    auto east = series(PlotKind::Polar, kBlue, {10}, {0});
    east.lower = {5}; east.upper = {10}; east.extra = {90}; east.size = {90};
    spec.series = {north, east};
    const QImage img = render(spec);
    const QRect n = boxOf(img, 'r'), e = boxOf(img, 'b');
    const double r = n.height();                 // apex in the centre, arc on top
    NEAR(n.width(), r * std::sqrt(2.0), 4);      // chord of a quarter circle
    NEAR(e.height(), r * std::sqrt(2.0), 4);
    // Centre = bottom of the north sector; the ring starts at 5 cos(45 degrees).
    NEAR(e.left() - n.center().x(), 5.0 * std::cos(0.785398) / 10.0 * r, 4);
    NEAR(e.right() - n.center().x(), r, 4);
    NEAR(e.center().y(), n.bottom(), 4);
}

void RenderTests::diagramGeometry() {
    PlotSpec spec;
    spec.kind = PlotKind::Diagram;
    PlotSeries circle = series(PlotKind::Line, kRed, {}, {});
    for (int a = 0; a <= 72; ++a) {
        circle.x.push_back(std::cos(a * 0.0872665));
        circle.y.push_back(std::sin(a * 0.0872665));
    }
    circle.show_markers = false;
    PlotSeries text = series(PlotKind::Scatter, kBlue, {0}, {0});
    text.show_markers = false;
    text.show_line = false;
    text.labels = {"MMMM"};
    spec.series = {circle, text};
    const QImage img = render(spec);
    const QRect box = boxOf(img, 'r');
    NEAR(box.width(), box.height(), 2);  // a circle stays one in an 800 x 600 plot
    QCOMPARE(boxOf(img, 'b').isEmpty(), true);  // text, no marker
    int dark = 0;
    for (int y = box.center().y() - 12; y < box.center().y() + 12; ++y) {
        for (int x = box.center().x() - 60; x < box.center().x() + 60; ++x) dark += qGray(img.pixel(x, y)) < 120;
    }
    QVERIFY(dark > 20);
}

void RenderTests::floatingWaterfall() {
    PlotSpec spec;
    spec.kind = PlotKind::Waterfall;
    // From 100 down to 60, then up to 90
    auto s = series(PlotKind::Waterfall, kBlue, {1, 2}, {-40, 30});
    s.lower = {60, 60};
    s.upper = {100, 90};
    spec.series = {s};
    const QImage img = render(spec);
    const QRect down = boxOf(img, 'r'), up = boxOf(img, 'g');
    QVERIFY(!down.isEmpty() && !up.isEmpty());
    NEAR(up.height() * 40.0, down.height() * 30.0, 120);
    NEAR(down.bottom(), up.bottom(), 2);
}

void RenderTests::highLowClose() {
    PlotSpec spec;
    spec.kind = PlotKind::Candlestick;
    auto s = series(PlotKind::Candlestick, kBlue, {1}, {5});
    s.lower = {0};
    s.upper = {10};
    spec.series = {s};
    const QImage img = render(spec);
    const QRect box = boxOf(img, 'b');
    QVERIFY(!box.isEmpty());
    int wide = 0;
    for (int y = box.top(); y <= box.bottom(); ++y) wide += widthAt(img, 'b', y) > 10;
    QVERIFY(wide >= 1 && wide <= 4);  // a tick at the close, no body
    QVERIFY(widthAt(img, 'b', box.center().y()) > 10 || widthAt(img, 'b', box.center().y() + 1) > 10);
}

void RenderTests::parallelScale() {
    PlotSpec spec;
    spec.kind = PlotKind::ParallelCoords;
    spec.series = {series(PlotKind::ParallelCoords, kRed, {}, {0.4, 0.4}),
                   series(PlotKind::ParallelCoords, kBlue, {}, {0.6, 0.6})};
    const QImage img = render(spec);
    const double gap = boxOf(img, 'r').center().y() - boxOf(img, 'b').center().y();
    QVERIFY(gap > 50 && gap < 150);  // a fifth of the axis, not all of it
}

void RenderTests::realProcedures() {
    // What the plots library emits today must be drawn as documented in its convention.
    st::engine::ProcedureRegistry registry;
    st::proc::register_plots_snapstats_procedures(registry);
    st::model::DataBook book;
    auto& sheet = book.active_sheet();
    using st::model::Column;
    (void)sheet.add_column(Column::make_text("What", {"a", "b", "c", "d", "e", "f"}));
    (void)sheet.add_column(Column::make_numeric("Step", {10, -4, 3, 5, -2, 1}));
    (void)sheet.add_column(Column::make_numeric("Hi", {12, 13, 14, 15, 13, 16}));
    (void)sheet.add_column(Column::make_numeric("Lo", {8, 9, 10, 9, 8, 11}));
    (void)sheet.add_column(Column::make_numeric("Cl", {9, 12, 11, 14, 10, 12}));
    int drawn = 0;
    for (const auto& meta : registry.list_all()) {
        const auto proc = registry.find(meta.id);
        const bool code = std::find(meta.tags.begin(), meta.tags.end(), "interface") != meta.tags.end();
        if (code) continue;
        st::engine::ProcedureRequest req;
        for (const auto& in : proc->inputs()) {
            if (!in.required) continue;
            const bool text = in.kind == st::engine::InputKind::CategoricalColumn;
            req.inputs[in.key] = text ? "What" : in.key.starts_with("H") ? "Hi" : in.key.starts_with("L") ? "Lo" : "Cl";
        }
        st::core::JobContext job;
        const auto res = st::engine::execute_procedure(*proc, book, req, job);
        if (!res) continue;
        for (const auto& plot : res->plots) {
            const QImage img = render(plot, 480, 360);
            QVERIFY2(!img.isNull(), meta.id.c_str());
            ++drawn;
        }
    }
    qInfo("%d plots drawn", drawn);
    QVERIFY(drawn > 20);
}

void RenderTests::scaledExport() {
    PlotSpec spec;
    spec.series.push_back(series(PlotKind::Scatter, kBlue, {1, 2}, {1, 2}));
    const QImage one = render(spec, 400, 300);
    const QImage three = render(spec, 400, 300, 3.0);
    QCOMPARE(three.size(), QSize(1200, 900));
    const QRect a = boxOf(one, 'b'), b = boxOf(three, 'b');
    NEAR(b.width(), 3 * a.width(), 8);
    NEAR(b.left(), 3 * a.left(), 6);
}

void RenderTests::wheelNeedsCtrlOrFocus() {
    st::ui::PlotCanvasWidget canvas;
    canvas.resize(400, 300);
    const auto wheel = [&](Qt::KeyboardModifiers mods) {
        QWheelEvent e(QPointF(200, 150), canvas.mapToGlobal(QPointF(200, 150)), {}, QPoint(0, 120),
                      Qt::NoButton, mods, Qt::NoScrollPhase, false);
        e.accept();
        QCoreApplication::sendEvent(&canvas, &e);
        return e.isAccepted();
    };
    QVERIFY(!wheel(Qt::NoModifier));  // left to the scroll area around it
    QVERIFY(wheel(Qt::ControlModifier));
}

QTEST_MAIN(RenderTests)
#include "test_render.moc"
