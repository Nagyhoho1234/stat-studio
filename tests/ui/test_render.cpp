// =============================================================================
//  tests/ui/test_render.cpp — Geometry of the plot canvas, measured in pixels
// =============================================================================
//  Every test draws in pure colours nothing else in the plot uses and compares
//  where those pixels are with where the data says they belong.

#include "st/engine/procedure.hpp"
#include "st/engine/registry.hpp"
#include "st/proc/plots_snapstats.hpp"
#include "st/ui/plot_canvas_widget.hpp"

#include <QComboBox>
#include <QElapsedTimer>
#include <QImage>
#include <QLabel>
#include <QPixmap>
#include <QRect>
#include <QSignalSpy>
#include <QSlider>
#include <QSpinBox>
#include <QTest>
#include <QToolButton>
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
    void initTestCase() {
        QFont f = QApplication::font();
        f.setStyleStrategy(QFont::NoSubpixelAntialias);  // the tests look for colours, and such text has coloured fringes
        QApplication::setFont(f);
    }
    void shapesKeepAspectAndHoles();
    void shapeLabelsStayInside();
    void sunflowerPlotIsDrawn();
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
    void confidenceBandIsFilled();
    void heatmapCellOptions();
    void diagramHasNoAxes();
    void sliderShowsTheFrames();
    void playbackRunsAndStops();
    void clickSelectsRegions();
    void selectedPointFollowsTheFrames();
    void labelsCanBeMoved();
    void keyboardControlsTheMap();
    void controlsLeaveTheWheelToThePage();
    void hostileNamesStayText();
    void surfaceRegionIsShaded();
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

void RenderTests::shapesKeepAspectAndHoles() {
    PlotSpec spec;
    st::engine::PlotShape s;
    s.fill = kBlue;
    s.line_color = "";
    s.rings = {{0, 0, 30, 0, 30, 10, 0, 10}, {10, 2, 20, 2, 20, 8, 10, 8}};
    spec.shapes = {s};
    spec.show_axes = false;
    spec.aspect = 1.0;
    for (const double scale : {1.0, 2.0}) {
        const QImage img = render(spec, 800, 600, scale);
        const QRect box = boxOf(img, 'b');
        NEAR(box.width(), 3 * box.height(), 6);
        QVERIFY(box.left() > 0 && box.right() < img.width() - 1);
        QCOMPARE(hueOf(img.pixel(box.center())), ' ');  // the hole is not filled
        QCOMPARE(hueOf(img.pixel(box.left() + box.width() / 6, box.center().y())), 'b');
    }
}

void RenderTests::shapeLabelsStayInside() {
    // A label at the edge is moved, not cut; text pixels are dark on the white page.
    PlotSpec spec;
    st::engine::PlotShape s;
    s.fill = "";
    s.line_color = "";
    s.label = "A rather long name";
    s.rings = {{0, 0, 1, 0, 1, 1, 0, 1}, {99, 99, 100, 99, 100, 100, 99, 100}};
    s.label_x = 99.5;
    s.label_y = 99.5;
    spec.shapes = {s};
    spec.show_axes = false;
    const QImage img = render(spec, 400, 300);
    QRect dark;
    for (int y = 0; y < img.height(); ++y) for (int x = 0; x < img.width(); ++x) if (qGray(img.pixel(x, y)) < 100) dark |= QRect(x, y, 1, 1);
    QVERIFY(dark.width() > 60);
    QVERIFY(dark.right() < 400 - 5);
    QVERIFY(dark.top() > 2);
}

void RenderTests::sunflowerPlotIsDrawn() {
    st::engine::ProcedureRegistry reg;
    st::proc::register_plots_snapstats_procedures(reg);
    st::model::DataBook book;
    std::vector<double> x, y;
    for (int i = 0; i < 60; ++i) {
        x.push_back(i < 5 ? 0.0 : 1.0);  // 5 observations: yellow, 55: green
        y.push_back(i < 5 ? 0.0 : 1.0);
    }
    book.active_sheet().add_column(st::model::Column::make_numeric("X", x));
    book.active_sheet().add_column(st::model::Column::make_numeric("Y", y));
    st::engine::ProcedureRequest req;
    req.inputs = {{"X", "X"}, {"Y", "Y"}};
    req.options = {{"bins", 4}};
    st::core::JobContext job;
    const auto res = st::engine::execute_procedure(*reg.find("SUNFLOWERPLOT"), book, req, job);
    QVERIFY(res.has_value());
    const QImage img = render(res->plots.at(0));
    const QRect green = boxOf(img, 'g');
    QVERIFY(green.width() > 40);
    // Upright hexagon: the slanted sides take the upper quarter, so halfway down them it has half its width.
    const auto width_at = [&](double part) {
        int n = 0;
        const int row = green.top() + static_cast<int>(part * green.height());
        for (int k = green.left(); k <= green.right(); ++k) n += img.pixelColor(k, row).green() > 180 && img.pixelColor(k, row).red() < 140;
        return n;
    };
    NEAR(width_at(0.125), green.width() / 2, 8);
    NEAR(width_at(0.45), green.width(), 12);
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

void RenderTests::confidenceBandIsFilled() {
    auto s = series(PlotKind::Line, "#0000FF", {0, 10}, {5, 5});
    s.lower = {0, 0};
    s.upper = {10, 10};
    s.show_line = true;
    s.show_markers = false;
    const auto shaded = [&](PlotKind kind, double x, double y) {
        PlotSpec spec;
        spec.kind = kind;
        spec.series = {s};
        spec.has_x_bounds = spec.has_y_bounds = true;
        spec.x_min = spec.y_min = 0;
        spec.x_max = spec.y_max = 10;
        const QImage img = render(spec);
        const QColor c = img.pixelColor(68 + static_cast<int>(x / 10.0 * (800 - 68 - 24)), 550 - static_cast<int>(y / 10.0 * (550 - 20)));
        return c.blue() > c.red() + 15;  // 12 % blue on the page
    };
    for (const PlotKind kind : {PlotKind::Line, PlotKind::ProbabilityPlot, PlotKind::QuantilePlot}) {
        for (const double x : {1.0, 4.0, 9.0}) for (const double y : {1.0, 8.0}) QVERIFY(shaded(kind, x, y));
    }
    QVERIFY(!shaded(PlotKind::Scatter, 4.0, 8.0));  // error bars, as before
    QVERIFY(!shaded(PlotKind::ErrorBar, 4.0, 8.0));

    // Where the limits are missing there is no band.
    s.x = {0, 2, 4, 10};
    s.y = {5, 5, 5, 5};
    s.lower = {kNaN, kNaN, 0, 0};
    s.upper = {kNaN, kNaN, 10, 10};
    QVERIFY(!shaded(PlotKind::Line, 1.0, 8.0));
    QVERIFY(shaded(PlotKind::Line, 7.0, 8.0));
}

void RenderTests::heatmapCellOptions() {
    PlotSpec spec;
    spec.kind = PlotKind::Heatmap;
    spec.matrix = {{1.0, 0.5}, {0.5, 1.0}};
    const QImage before = render(spec);
    const QRect area(68, 20, 800 - 68 - 74, 530);
    const auto cell = [&](int row, int column) { return QPoint(area.left() + (2 * column + 1) * area.width() / 4 - 60, area.top() + (2 * row + 1) * area.height() / 4 - 60); };
    // Pixels in the middle of a cell that differ from its fill, i.e. the text
    const auto ink = [&](const QImage& img, int row, int column) {
        const QPoint c = cell(row, column) + QPoint(60, 60);
        QRect box;
        for (int y = c.y() - 20; y <= c.y() + 20; ++y) {
            for (int x = c.x() - 60; x <= c.x() + 60; ++x) if (std::abs(qGray(img.pixel(x, y)) - qGray(img.pixel(cell(row, column)))) > 40) box |= QRect(x, y, 1, 1);
        }
        return box.width();
    };
    QVERIFY(before.pixelColor(cell(0, 0)) != QColor(Qt::white));
    const int normal = ink(before, 0, 1);
    QVERIFY(normal > 12);

    spec.show_diagonal = false;
    spec.has_z_bounds = true;
    spec.z_min = -1.0;
    spec.z_max = 1.0;
    spec.crossed_cells = {{false, true}, {false, false}};
    spec.cell_decimals = 6;
    const QImage img = render(spec);
    QCOMPARE(img.pixelColor(cell(0, 0)), QColor(Qt::white));
    QCOMPARE(img.pixelColor(cell(1, 1)), QColor(Qt::white));
    QCOMPARE(ink(img, 0, 0), 0);
    QVERIFY(ink(img, 0, 1) > 3 && ink(img, 0, 1) < 12);  // X
    QVERIFY(ink(img, 1, 0) > normal + 10);               // 0.500000
    QVERIFY(img.pixelColor(cell(1, 0)) != before.pixelColor(cell(1, 0)));  // the scale now runs from -1 to 1
    spec.show_cell_values = false;
    QCOMPARE(ink(render(spec), 1, 0), 0);
}

void RenderTests::diagramHasNoAxes() {
    PlotSpec spec;
    spec.kind = PlotKind::Diagram;
    auto s = series(PlotKind::Line, "#0000FF", {0, 1, 1, 0, 0}, {0, 0, 1, 1, 0});
    s.show_line = true;
    s.show_markers = false;
    spec.series = {s};
    spec.x_label = spec.y_label = "never shown";
    const QImage img = render(spec, 900, 400);
    const QRect box = boxOf(img, 'b');
    NEAR(box.width(), box.height(), 3);
    for (int y = 0; y < img.height(); ++y) {
        for (int x = 0; x < img.width(); ++x) if (!box.adjusted(-3, -3, 3, 3).contains(x, y)) QVERIFY(qGray(img.pixel(x, y)) > 200);
    }
}

// Two squares side by side, "west" and "east". In frame k = 0, 1, 2 the western one is red, green, blue.
[[nodiscard]] static PlotSpec framedMap() {
    PlotSpec spec;
    spec.title = "Map";
    spec.show_axes = false;
    spec.aspect = 1.0;
    st::engine::PlotShape a, b;
    a.name = "west: 0";
    b.name = "east: 9";
    a.rings = {{0, 0, 10, 0, 10, 10, 0, 10}};
    b.rings = {{20, 0, 30, 0, 30, 10, 20, 10}};
    a.fill = "#FF0000";
    b.fill = "#E2E8F0";
    a.label = "W";
    a.label_x = a.label_y = 5;
    spec.shapes = {a, b};
    for (int k = 0; k < 3; ++k) {
        st::engine::PlotFrame f;
        f.label = std::to_string(2000 + k);
        f.subtitle = "Year = " + f.label;
        f.fills = {k == 0 ? "#FF0000" : k == 1 ? "#00FF00" : "#0000FF", "#E2E8F0"};
        f.names = {"west: " + std::to_string(k), "east: 9"};
        spec.frames.push_back(f);
    }
    spec.subtitle = "Year = 2000";
    spec.frame_name = "Year";
    return spec;
}

struct ShownCanvas {
    st::ui::PlotCanvasWidget w;
    explicit ShownCanvas(const PlotSpec& spec, int width = 800, int height = 600) {
        w.resize(width, height);
        w.setPlotSpec(spec);
        w.show();
        (void)QTest::qWaitForWindowExposed(&w);
        (void)w.grab();
    }
    QImage grab() { return w.grab().toImage(); }
    QToolButton* button(const char* name) {
        for (auto* b : w.findChildren<QToolButton*>()) if (b->accessibleName() == QLatin1String(name)) return b;
        return nullptr;
    }
};

void RenderTests::sliderShowsTheFrames() {
    ShownCanvas c(framedMap());
    auto* slider = c.w.findChild<QSlider*>();
    QVERIFY(slider);
    QCOMPARE(slider->accessibleName(), QStringLiteral("Year"));
    QCOMPARE(slider->maximum(), 2);
    QSignalSpy changed(&c.w, &st::ui::PlotCanvasWidget::frameChanged);
    const QRect red = boxOf(c.grab(), 'r');
    QVERIFY(red.width() > 100);
    QVERIFY(red.top() > slider->mapTo(&c.w, QPoint(0, slider->height())).y());  // the controls do not cover the plot
    slider->setFocus();
    QTest::keyClick(slider, Qt::Key_Right);
    QCOMPARE(c.w.currentFrame(), 1);
    QCOMPARE(changed.count(), 1);
    QCOMPARE(boxOf(c.grab(), 'g'), red);  // same place, other colour
    slider->setValue(2);
    QCOMPARE(c.w.currentFrame(), 2);
    QVERIFY(slider->accessibleDescription().startsWith(QStringLiteral("2002 (3 of 3)")));
    // The plot handed out, and with it every export, shows this frame.
    QCOMPARE(c.w.plotSpec().frame, std::size_t{2});
    QCOMPARE(c.w.plotSpec().subtitle, std::string("Year = 2002"));
    QCOMPARE(c.w.plotSpec().shapes[0].fill, std::string("#0000FF"));
    QVERIFY(boxOf(c.w.renderToImage(800, 600), 'b').width() > 100);
    c.w.setCurrentFrame(-5);
    QCOMPARE(c.w.currentFrame(), 0);

    PlotSpec quiet = framedMap();
    quiet.frame_playback = false;
    c.w.setPlotSpec(quiet);
    QCOMPARE(c.w.findChildren<QSlider*>().size(), 1);
    QVERIFY(c.w.findChildren<QToolButton*>().isEmpty());
    quiet.frames.clear();
    c.w.setPlotSpec(quiet);
    QVERIFY(!c.w.findChild<QSlider*>());
    c.w.setPlotSpec(PlotSpec{});  // a plot without anything to control has no controls
    QVERIFY(c.w.findChildren<QLabel*>().isEmpty());

    // Narrow windows: two rows, everything inside
    ShownCanvas n(framedMap(), 340, 300);
    for (auto* b : n.w.findChildren<QToolButton*>()) QVERIFY(n.w.rect().contains(QRect(b->mapTo(&n.w, QPoint(0, 0)), b->size())));
    QVERIFY(boxOf(n.grab(), 'r').width() > 40);
}

void RenderTests::playbackRunsAndStops() {
    ShownCanvas c(framedMap());
    auto* rate = c.w.findChild<QSpinBox*>();
    QVERIFY(rate);
    QCOMPARE(rate->value(), 5);
    rate->setValue(30);
    QSignalSpy changed(&c.w, &st::ui::PlotCanvasWidget::frameChanged);
    c.button("Play forward")->click();
    QVERIFY(c.w.isPlaying());
    QTRY_VERIFY_WITH_TIMEOUT(!c.w.isPlaying(), 5000);  // ends at the last frame
    QCOMPARE(c.w.currentFrame(), 2);
    QCOMPARE(changed.count(), 2);
    c.button("Play backward")->click();
    QTRY_VERIFY_WITH_TIMEOUT(!c.w.isPlaying(), 5000);
    QCOMPARE(c.w.currentFrame(), 0);

    changed.clear();
    c.w.findChild<QComboBox*>()->setCurrentIndex(1);  // down
    c.button("Replay over and over")->click();
    QCOMPARE(c.w.currentFrame(), 2);  // starts at the other end
    QTRY_VERIFY_WITH_TIMEOUT(changed.count() >= 7, 5000);
    QVERIFY(c.w.isPlaying());
    QCOMPARE(changed.at(1).at(0).toInt(), 1);
    QCOMPARE(changed.at(2).at(0).toInt(), 0);
    QCOMPARE(changed.at(3).at(0).toInt(), 2);
    c.button("Stop")->click();
    QVERIFY(!c.w.isPlaying());
    c.button("Last")->click();
    QCOMPARE(c.w.currentFrame(), 2);
    c.button("First")->click();
    QCOMPARE(c.w.currentFrame(), 0);
    c.w.play(1, true);
    c.w.hide();
    QVERIFY(!c.w.isPlaying());  // nothing runs behind other tabs
}

void RenderTests::clickSelectsRegions() {
    ShownCanvas c(framedMap());
    QSignalSpy chosen(&c.w, &st::ui::PlotCanvasWidget::selectionChanged);
    const QRect west = boxOf(c.grab(), 'r');
    const QPoint in_west = west.topLeft() + QPoint(15, 15), in_east = in_west + QPoint(2 * west.width(), 0);
    const int dark_before = [&] {
        const QImage img = c.grab();
        int n = 0;
        for (int x = west.left() - 6; x <= west.left() + 6; ++x) n += qGray(img.pixel(x, west.center().y())) < 60;
        return n;
    }();
    QTest::mouseClick(&c.w, Qt::LeftButton, {}, in_west);
    QCOMPARE(c.w.selectedItems(), QStringList{"west: 0"});
    QCOMPARE(chosen.count(), 1);
    const QImage img = c.grab();
    int dark = 0;
    for (int x = west.left() - 6; x <= west.left() + 6; ++x) dark += qGray(img.pixel(x, west.center().y())) < 60;
    QVERIFY(dark > dark_before);  // outlined
    const auto readout = [&] {
        for (auto* l : c.w.findChildren<QLabel*>()) if (l->text().contains(QStringLiteral("west"))) return l->text();
        return QString();
    };
    QVERIFY(readout().contains(QStringLiteral("west: 0")));
    c.w.setCurrentFrame(2);
    QVERIFY(readout().contains(QStringLiteral("west: 2")));
    QVERIFY(readout().contains(QStringLiteral("Year = 2002")));
    QTest::mouseClick(&c.w, Qt::LeftButton, Qt::ControlModifier, in_east);
    QCOMPARE(c.w.selectedItems(), (QStringList{"west: 2", "east: 9"}));
    QTest::mouseClick(&c.w, Qt::LeftButton, Qt::ControlModifier, in_west);
    QCOMPARE(c.w.selectedItems(), QStringList{"east: 9"});
    QTest::mouseClick(&c.w, Qt::LeftButton, {}, QPoint(west.right() + west.width() / 2, west.center().y()));  // between them
    QVERIFY(c.w.selectedItems().isEmpty());

    // Dragging moves the map and selects nothing. Exports do not show the selection.
    const QImage clean = c.w.renderToImage(640, 480);
    QTest::mouseClick(&c.w, Qt::LeftButton, {}, in_west);
    QCOMPARE(c.w.renderToImage(640, 480), clean);
    chosen.clear();
    QTest::mousePress(&c.w, Qt::LeftButton, {}, in_west);
    QTest::mouseMove(&c.w, in_west + QPoint(30, 0));
    QTest::mouseMove(&c.w, in_west + QPoint(60, 0));
    QTest::mouseRelease(&c.w, Qt::LeftButton, {}, in_west + QPoint(60, 0));
    QCOMPARE(chosen.count(), 0);
    QVERIFY(boxOf(c.grab(), 'b').left() > west.left() + 30);
}

void RenderTests::selectedPointFollowsTheFrames() {
    PlotSpec spec = framedMap();
    auto s = series(PlotKind::Bubble, "#FF0000", {15}, {5});
    s.labels = {"Town"};
    s.z = {7};
    s.size = {10};
    spec.series = {s};
    for (auto& f : spec.frames) f.fills = {"#E2E8F0", "#E2E8F0"};
    spec.shapes[0].fill = "#E2E8F0";
    spec.frames[0].series = {s};
    s.z = {8};
    spec.frames[1].series = {s};
    spec.frames[2].series = {series(PlotKind::Bubble, "#FF0000", {}, {})};
    ShownCanvas c(spec);
    QTest::mouseClick(&c.w, Qt::LeftButton, {}, boxOf(c.grab(), 'r').center());
    QCOMPARE(c.w.selectedItems(), QStringList{"Town: 7"});
    c.w.setCurrentFrame(1);
    QCOMPARE(c.w.selectedItems(), QStringList{"Town: 8"});
    c.w.setCurrentFrame(2);
    QCOMPARE(c.w.selectedItems(), QStringList{"Town: no data"});
}

void RenderTests::labelsCanBeMoved() {
    ShownCanvas c(framedMap());
    const QRect west = boxOf(c.grab(), 'r');
    const QPoint from = west.center(), to = from + QPoint(50, -40);
    QTest::mousePress(&c.w, Qt::LeftButton, {}, from);
    QTest::mouseMove(&c.w, from + QPoint(10, 0));
    QTest::mouseMove(&c.w, to);
    QTest::mouseRelease(&c.w, Qt::LeftButton, {}, to);
    const auto& s = c.w.plotSpec().shapes[0];
    const double unit = west.width() / 10.0;  // pixels
    QVERIFY(std::abs(s.label_dx * unit - 50.0) < 3.0);
    QVERIFY(std::abs(s.label_dy * unit - 40.0) < 3.0);  // y runs upwards in the data
    QCOMPARE(boxOf(c.grab(), 'r'), west);  // the map stayed
    QVERIFY(c.w.selectedItems().isEmpty());
    c.w.setCurrentFrame(1);
    QVERIFY(c.w.plotSpec().shapes[0].label_dx != 0.0);

    // A new result of the same plot takes the positions over.
    st::ui::PlotCanvasWidget next;
    next.setPlotSpec(framedMap());
    next.keepLabelsOf(c.w.plotSpec());
    QCOMPARE(next.plotSpec().shapes[0].label_dx, c.w.plotSpec().shapes[0].label_dx);
    QCOMPARE(next.plotSpec().shapes[1].label_dx, 0.0);

    // A click without movement selects the region of the label.
    QTest::mouseClick(&c.w, Qt::LeftButton, {}, to);
    QCOMPARE(c.w.selectedItems(), QStringList{"west: 1"});
}

void RenderTests::keyboardControlsTheMap() {
    ShownCanvas c(framedMap());
    QCOMPARE(c.w.focusPolicy(), Qt::StrongFocus);  // reached with Tab
    c.w.setFocus(Qt::TabFocusReason);
    QTest::keyClick(&c.w, Qt::Key_Right);
    QCOMPARE(c.w.selectedItems(), QStringList{"east: 9"});  // alphabetical order
    QVERIFY(c.w.accessibleDescription().contains(QStringLiteral("east: 9")));
    QTest::keyClick(&c.w, Qt::Key_Right);
    QCOMPARE(c.w.selectedItems(), QStringList{"west: 0"});
    QTest::keyClick(&c.w, Qt::Key_Right);
    QCOMPARE(c.w.selectedItems(), QStringList{"east: 9"});
    QTest::keyClicks(&c.w, QStringLiteral("w"));
    QCOMPARE(c.w.selectedItems(), QStringList{"west: 0"});

    QTest::keyClick(&c.w, Qt::Key_PageDown);
    QCOMPARE(c.w.currentFrame(), 1);
    QTest::keyClick(&c.w, Qt::Key_End);
    QCOMPARE(c.w.currentFrame(), 2);
    QTest::keyClick(&c.w, Qt::Key_Home);
    QCOMPARE(c.w.currentFrame(), 0);
    QTest::keyClick(&c.w, Qt::Key_Space);
    QVERIFY(c.w.isPlaying());
    QTest::keyClick(&c.w, Qt::Key_Space);
    QVERIFY(!c.w.isPlaying());

    (void)c.grab();
    QTest::keyClick(&c.w, Qt::Key_Right, Qt::AltModifier);
    QTest::keyClick(&c.w, Qt::Key_Right, Qt::AltModifier);
    const double unit = boxOf(c.w.renderToImage(800, 600), 'r').width() / 10.0;
    const double moved = c.w.plotSpec().shapes[0].label_dx * unit;
    QVERIFY2(moved > 6.0 && moved < 12.0, qPrintable(QString::number(moved)));  // two steps of 4 pixels
    (void)c.grab();
    QTest::keyClick(&c.w, Qt::Key_Backspace);
    QCOMPARE(c.w.plotSpec().shapes[0].label_dx, 0.0);
    QTest::keyClick(&c.w, Qt::Key_Escape);
    QVERIFY(c.w.selectedItems().isEmpty());

    // Every control can be reached and tells its name.
    for (auto* w : c.w.findChildren<QWidget*>()) {
        if (!qobject_cast<QToolButton*>(w) && !qobject_cast<QSlider*>(w) && !qobject_cast<QComboBox*>(w) && !qobject_cast<QSpinBox*>(w)) continue;
        QVERIFY(w->focusPolicy() & Qt::TabFocus);
        QVERIFY(!w->accessibleName().isEmpty());
    }
}

void RenderTests::controlsLeaveTheWheelToThePage() {
    ShownCanvas c(framedMap());
    auto* slider = c.w.findChild<QSlider*>();
    c.button("Stop")->setFocus();
    const auto wheel = [&] {
        const QPointF at(slider->rect().center());
        QWheelEvent e(at, slider->mapToGlobal(at), {}, QPoint(0, 120), Qt::NoButton, Qt::NoModifier, Qt::NoScrollPhase, false);
        QCoreApplication::sendEvent(slider, &e);
    };
    wheel();
    QCOMPARE(c.w.currentFrame(), 0);
    slider->setFocus();
    wheel();
    QVERIFY(c.w.currentFrame() > 0);
}

void RenderTests::surfaceRegionIsShaded() {
    PlotSpec spec;
    spec.kind = PlotKind::Surface3D;
    spec.matrix.assign(21, std::vector<double>(21, 1.0));  // a flat square seen from above
    spec.matrix[0][0] = 0.999;
    spec.has_x_bounds = spec.has_y_bounds = true;
    spec.x_min = spec.y_min = 0;
    spec.x_max = spec.y_max = 10;
    const auto red = [](const QImage& img) {
        int n = 0;
        for (int y = 0; y < img.height(); ++y) for (int x = 0; x < img.width(); ++x) n += hueOf(img.pixel(x, y)) == 'r';
        return n;
    };
    QCOMPARE(red(render(spec)), 0);
    spec.region_x_lower = 2.5;  // a quarter of the square lies outside
    const QImage quarter = render(spec);
    const QRect left = boxOf(quarter, 'r');
    spec.region_x_lower.reset();
    spec.region_x_upper = 2.5;
    const QImage rest = render(spec);
    const double part = static_cast<double>(red(quarter)) / (red(quarter) + red(rest));
    QVERIFY2(std::abs(part - 0.25) < 0.02, qPrintable(QString::number(part)));
    QVERIFY(left.left() < boxOf(rest, 'r').left() + 5 && left.right() < boxOf(rest, 'r').right());  // small x lies on the left
}

void RenderTests::hostileNamesStayText() {
    // Names come from data and boundary files; frames may have any length.
    PlotSpec spec = framedMap();
    spec.shapes[0].name = "<img src='file:///x.png'>";
    spec.frame_name = "<b>Year</b>";
    spec.frames[1].fills.assign(50, "#00FF00");
    spec.frames[1].names = {"<h1>big</h1>"};
    spec.frames[2].fills.clear();
    spec.frame = 77;
    ShownCanvas c(spec);
    QCOMPARE(c.w.currentFrame(), 0);
    for (auto* l : c.w.findChildren<QLabel*>()) QCOMPARE(l->textFormat(), Qt::PlainText);
    c.w.setCurrentFrame(1);
    QTest::keyClick(&c.w, Qt::Key_Right);
    for (auto* l : c.w.findChildren<QLabel*>()) QVERIFY(!l->toolTip().contains(QStringLiteral("<h1>")));
    c.w.setCurrentFrame(2);
    QCOMPARE(c.w.selectedItems().size(), 1);
}

QTEST_MAIN(RenderTests)
#include "test_render.moc"
