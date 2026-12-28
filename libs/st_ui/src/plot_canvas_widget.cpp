#include "st/ui/plot_canvas_widget.hpp"

#include <QFont>
#include <QFontMetricsF>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QSvgGenerator>
#include <QToolTip>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>

namespace st::ui {

namespace {

[[nodiscard]] bool is_finite_d(double v) noexcept {
    return std::isfinite(v);
}

[[nodiscard]] double nice_step(double range, int targetTicks) {
    if (range <= 0.0 || !std::isfinite(range)) return 1.0;
    const double rough = range / std::max(1, targetTicks);
    const double exp10 = std::pow(10.0, std::floor(std::log10(rough)));
    const double f = rough / exp10;
    double nf = 1.0;
    if (f < 1.5) nf = 1.0;
    else if (f < 3.0) nf = 2.0;
    else if (f < 7.0) nf = 5.0;
    else nf = 10.0;
    return nf * exp10;
}

[[nodiscard]] QString fmt_num(double v) {
    if (!std::isfinite(v)) return QStringLiteral("NaN");
    if (std::abs(v) < 1e-12) return QStringLiteral("0");
    if (std::abs(v) >= 1e6 || std::abs(v) < 1e-3) {
        return QString::number(v, 'g', 4);
    }
    return QString::number(v, 'g', 5);
}

[[nodiscard]] Qt::PenStyle parse_pen_style(const std::string& style) {
    if (style == "dash" || style == "dashed") return Qt::DashLine;
    if (style == "dot" || style == "dotted") return Qt::DotLine;
    if (style == "dashdot") return Qt::DashDotLine;
    return Qt::SolidLine;
}

[[nodiscard]] double det_jitter(std::size_t idx, uint64_t seed) noexcept {
    uint64_t z = (idx + 1ULL) * 0x9E3779B97F4A7C15ULL + seed;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
    return (u - 0.5) * 2.0;
}

[[nodiscard]] QColor viridis_color(double t) {
    t = std::clamp(t, 0.0, 1.0);
    // Clean 5-stop Viridis-inspired ramp
    struct Stop { double p; int r, g, b; };
    static constexpr Stop kStops[5] = {
        {0.00, 68,  1,   84},
        {0.25, 59,  82,  139},
        {0.50, 33,  145, 140},
        {0.75, 94,  201, 98},
        {1.00, 253, 231, 37}
    };
    for (int i = 0; i < 4; ++i) {
        if (t <= kStops[i + 1].p) {
            const double f = (t - kStops[i].p) / (kStops[i + 1].p - kStops[i].p);
            const int r = static_cast<int>(kStops[i].r + f * (kStops[i + 1].r - kStops[i].r));
            const int g = static_cast<int>(kStops[i].g + f * (kStops[i + 1].g - kStops[i].g));
            const int b = static_cast<int>(kStops[i].b + f * (kStops[i + 1].b - kStops[i].b));
            return QColor(r, g, b);
        }
    }
    return QColor(253, 231, 37);
}

[[nodiscard]] double map_x(double x, const QRectF& area, double xMin, double xMax) {
    const double span = (xMax - xMin);
    if (std::abs(span) < 1e-18) return area.center().x();
    return area.left() + (x - xMin) / span * area.width();
}

[[nodiscard]] double map_y(double y, const QRectF& area, double yMin, double yMax) {
    const double span = (yMax - yMin);
    if (std::abs(span) < 1e-18) return area.center().y();
    return area.bottom() - (y - yMin) / span * area.height();
}

}  // namespace

PlotCanvasWidget::PlotCanvasWidget(QWidget* parent) : QWidget(parent) {
    setMinimumSize(280, 200);
    setMouseTracking(true);
    setAutoFillBackground(false);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
}

void PlotCanvasWidget::setPlotSpec(const st::engine::PlotSpec& spec) {
    spec_ = spec;
    jitterX_ = spec.jitter_x;
    jitterY_ = spec.jitter_y;
    zoom_ = 1.0;
    panX_ = 0.0;
    panY_ = 0.0;
    update();
}

void PlotCanvasWidget::setGraphicsProfile(const st::model::GraphicsProfile& profile) {
    profile_ = profile;
    update();
}

void PlotCanvasWidget::setJitter(double jx, double jy) {
    jitterX_ = jx;
    jitterY_ = jy;
    update();
}

void PlotCanvasWidget::resetView() {
    zoom_ = 1.0;
    panX_ = 0.0;
    panY_ = 0.0;
    update();
}

QImage PlotCanvasWidget::renderToImage(int width, int height) const {
    QImage img(std::max(64, width), std::max(64, height), QImage::Format_ARGB32_Premultiplied);
    img.fill(QColor(QString::fromStdString(profile_.background_color)));
    QPainter painter(&img);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setRenderHint(QPainter::TextAntialiasing, true);
    paintScene(painter, QRectF(0.0, 0.0, static_cast<double>(img.width()), static_cast<double>(img.height())), nullptr);
    return img;
}

bool PlotCanvasWidget::exportPng(const QString& filePath, int width, int height) const {
    const QImage img = renderToImage(width, height);
    return img.save(filePath, "PNG");
}

bool PlotCanvasWidget::exportSvg(const QString& filePath, int width, int height) const {
    QSvgGenerator gen;
    gen.setFileName(filePath);
    gen.setSize(QSize(std::max(64, width), std::max(64, height)));
    gen.setViewBox(QRect(0, 0, std::max(64, width), std::max(64, height)));
    gen.setTitle(QString::fromStdString(spec_.title));
    QPainter painter(&gen);
    painter.setRenderHint(QPainter::Antialiasing, true);
    paintScene(painter, QRectF(0.0, 0.0, static_cast<double>(width), static_cast<double>(height)), nullptr);
    return painter.isActive();
}

void PlotCanvasWidget::paintEvent(QPaintEvent* /*event*/) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing, true);
    p.setRenderHint(QPainter::TextAntialiasing, true);
    hoverPoints_.clear();
    paintScene(p, rect(), &hoverPoints_);
}

void PlotCanvasWidget::mousePressEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton) {
        dragging_ = true;
        lastDragPos_ = event->position();
        setCursor(Qt::ClosedHandCursor);
    }
    QWidget::mousePressEvent(event);
}

void PlotCanvasWidget::mouseMoveEvent(QMouseEvent* event) {
    const QPointF pos = event->position();
    if (dragging_) {
        const QPointF delta = pos - lastDragPos_;
        lastDragPos_ = pos;
        const double w = std::max(1.0, static_cast<double>(width()) - 110.0);
        const double h = std::max(1.0, static_cast<double>(height()) - 90.0);
        panX_ -= (delta.x() / w) / zoom_;
        panY_ += (delta.y() / h) / zoom_;
        update();
        return;
    }

    // Hover tooltip lookup
    double bestDist = 14.0;
    const HoverPoint* best = nullptr;
    for (const auto& hp : hoverPoints_) {
        const double d = std::hypot(hp.screenPos.x() - pos.x(), hp.screenPos.y() - pos.y());
        if (d < bestDist) {
            bestDist = d;
            best = &hp;
        }
    }
    if (best) {
        QToolTip::showText(event->globalPosition().toPoint(), best->text, this);
        emit pointHovered(best->text);
    } else {
        QToolTip::hideText();
    }
    QWidget::mouseMoveEvent(event);
}

void PlotCanvasWidget::mouseReleaseEvent(QMouseEvent* event) {
    if (dragging_) {
        dragging_ = false;
        unsetCursor();
    }
    QWidget::mouseReleaseEvent(event);
}

void PlotCanvasWidget::mouseDoubleClickEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton) {
        resetView();
        emit plotDoubleClicked();
    }
    QWidget::mouseDoubleClickEvent(event);
}

void PlotCanvasWidget::wheelEvent(QWheelEvent* event) {
    const double steps = static_cast<double>(event->angleDelta().y()) / 120.0;
    const double factor = std::pow(1.15, steps);
    zoom_ = std::clamp(zoom_ * factor, 0.25, 20.0);
    update();
    event->accept();
}

QColor PlotCanvasWidget::seriesColor(std::size_t idx, const st::engine::PlotSeries& s) const {
    if (!s.color.empty()) {
        const QColor c(QString::fromStdString(s.color));
        if (c.isValid()) return c;
    }
    if (!profile_.palette.empty()) {
        const QColor c(QString::fromStdString(profile_.palette[idx % profile_.palette.size()]));
        if (c.isValid()) return c;
    }
    static const QColor kFallback[6] = {
        QColor("#2563EB"), QColor("#DC2626"), QColor("#16A34A"),
        QColor("#D97706"), QColor("#7C3AED"), QColor("#0891B2")
    };
    return kFallback[idx % 6];
}

void PlotCanvasWidget::computeAutoBounds(double& xMin, double& xMax,
                                         double& yMin, double& yMax) const {
    xMin = std::numeric_limits<double>::infinity();
    xMax = -std::numeric_limits<double>::infinity();
    yMin = std::numeric_limits<double>::infinity();
    yMax = -std::numeric_limits<double>::infinity();

    auto includeX = [&](double v) {
        if (is_finite_d(v)) { xMin = std::min(xMin, v); xMax = std::max(xMax, v); }
    };
    auto includeY = [&](double v) {
        if (is_finite_d(v)) { yMin = std::min(yMin, v); yMax = std::max(yMax, v); }
    };

    for (const auto& s : spec_.series) {
        for (std::size_t i = 0; i < s.x.size(); ++i) includeX(s.x[i]);
        for (std::size_t i = 0; i < s.y.size(); ++i) includeY(s.y[i]);
        for (std::size_t i = 0; i < s.lower.size(); ++i) includeY(s.lower[i]);
        for (std::size_t i = 0; i < s.upper.size(); ++i) includeY(s.upper[i]);
        for (std::size_t i = 0; i < s.extra.size(); ++i) includeY(s.extra[i]);
        if (s.x.empty() && !s.y.empty()) {
            includeX(1.0);
            includeX(static_cast<double>(s.y.size()));
        }
    }

    for (const auto& rl : spec_.ref_lines) {
        if (rl.horizontal) includeY(rl.value);
        else includeX(rl.value);
    }

    if (spec_.has_x_bounds && spec_.x_max > spec_.x_min) {
        xMin = spec_.x_min;
        xMax = spec_.x_max;
    }
    if (spec_.has_y_bounds && spec_.y_max > spec_.y_min) {
        yMin = spec_.y_min;
        yMax = spec_.y_max;
    }

    if (!std::isfinite(xMin) || !std::isfinite(xMax)) { xMin = 0.0; xMax = 1.0; }
    if (!std::isfinite(yMin) || !std::isfinite(yMax)) { yMin = 0.0; yMax = 1.0; }

    if (std::abs(xMax - xMin) < 1e-12) { xMin -= 0.5; xMax += 0.5; }
    if (std::abs(yMax - yMin) < 1e-12) { yMin -= 0.5; yMax += 0.5; }

    // Apply mild padding when no explicit bounds were given
    if (!spec_.has_x_bounds) {
        const double dx = (xMax - xMin) * 0.05;
        xMin -= dx; xMax += dx;
    }
    if (!spec_.has_y_bounds) {
        const double dy = (yMax - yMin) * 0.08;
        yMin -= dy; yMax += dy;
    }

    // Apply interactive zoom & pan
    const double xCenter = 0.5 * (xMin + xMax) + panX_ * (xMax - xMin);
    const double yCenter = 0.5 * (yMin + yMax) + panY_ * (yMax - yMin);
    const double xHalf = 0.5 * (xMax - xMin) / zoom_;
    const double yHalf = 0.5 * (yMax - yMin) / zoom_;
    xMin = xCenter - xHalf;
    xMax = xCenter + xHalf;
    yMin = yCenter - yHalf;
    yMax = yCenter + yHalf;
}

void PlotCanvasWidget::paintScene(QPainter& p, const QRectF& bounds,
                                  std::vector<HoverPoint>* hoverOut) const {
    const QColor bg(QString::fromStdString(profile_.background_color));
    const QColor textCol(QString::fromStdString(profile_.text_color));
    const QString fontFam = QString::fromStdString(profile_.font_family);

    p.fillRect(bounds, bg.isValid() ? bg : Qt::white);

    // Header title / subtitle
    double topMargin = 20.0;
    if (!spec_.title.empty()) {
        QFont tf(fontFam, profile_.title_font_size, QFont::DemiBold);
        p.setFont(tf);
        p.setPen(textCol);
        p.drawText(QRectF(bounds.left() + 14.0, bounds.top() + 8.0, bounds.width() - 28.0, 26.0),
                   Qt::AlignHCenter | Qt::AlignVCenter,
                   QString::fromStdString(spec_.title));
        topMargin += 26.0;
    }
    if (!spec_.subtitle.empty()) {
        QFont sf(fontFam, std::max(8, profile_.axis_font_size - 1));
        p.setFont(sf);
        p.setPen(QColor("#64748B"));
        p.drawText(QRectF(bounds.left() + 14.0, bounds.top() + 34.0, bounds.width() - 28.0, 18.0),
                   Qt::AlignHCenter | Qt::AlignVCenter,
                   QString::fromStdString(spec_.subtitle));
        topMargin += 18.0;
    }

    const bool hasLegend = profile_.show_legend && spec_.show_legend && spec_.series.size() > 1;
    const double rightMargin = hasLegend ? 132.0 :
        ((spec_.kind == st::engine::PlotKind::Heatmap ||
          spec_.kind == st::engine::PlotKind::Contour ||
          spec_.kind == st::engine::PlotKind::Surface3D) ? 74.0 :
         (spec_.kind == st::engine::PlotKind::Pareto ? 58.0 : 24.0));
    const double leftMargin = 68.0;
    const double bottomMargin = 50.0;

    QRectF area(bounds.left() + leftMargin,
                bounds.top() + topMargin,
                std::max(40.0, bounds.width() - leftMargin - rightMargin),
                std::max(40.0, bounds.height() - topMargin - bottomMargin));

    // Plot area background
    const QColor plotBg(QString::fromStdString(profile_.plot_area_color));
    p.fillRect(area, plotBg.isValid() ? plotBg : Qt::white);

    // Check if empty
    const bool hasMatrix = !spec_.matrix.empty();
    const bool hasSeries = !spec_.series.empty();
    if (!hasMatrix && !hasSeries) {
        p.setPen(QColor("#94A3B8"));
        p.setFont(QFont(fontFam, profile_.axis_font_size));
        p.drawText(area, Qt::AlignCenter, QStringLiteral("No data to display"));
        return;
    }

    switch (spec_.kind) {
        case st::engine::PlotKind::Bar:
        case st::engine::PlotKind::Histogram:
            drawBarOrHist(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Pareto:
            drawPareto(p, area, hoverOut);
            break;
        case st::engine::PlotKind::BoxWhisker:
        case st::engine::PlotKind::Violin:
            drawBoxOrViolin(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Heatmap:
        case st::engine::PlotKind::Contour:
        case st::engine::PlotKind::Surface3D:
            drawHeatmapOrContour(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Pie:
            drawPie(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Polar:
        case st::engine::PlotKind::Radar:
            drawPolarOrRadar(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Candlestick:
            drawCandlestick(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Waterfall:
            drawWaterfall(p, area, hoverOut);
            break;
        case st::engine::PlotKind::ParallelCoords:
            drawParallelCoords(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Ternary:
            drawTernary(p, area, hoverOut);
            break;
        default:
            drawCartesian(p, area, hoverOut);
            break;
    }

    if (hasLegend && spec_.kind != st::engine::PlotKind::Pie) {
        drawLegend(p, bounds, area);
    }

    // Subtle footer annotations
    if (!spec_.annotations.empty()) {
        p.setFont(QFont(fontFam, 8));
        p.setPen(QColor("#475569"));
        QString joined;
        for (std::size_t i = 0; i < spec_.annotations.size() && i < 2; ++i) {
            if (i > 0) joined += QStringLiteral("  |  ");
            joined += QString::fromStdString(spec_.annotations[i]);
        }
        p.drawText(QRectF(bounds.left() + 12.0, bounds.bottom() - 18.0, bounds.width() - 24.0, 16.0),
                   Qt::AlignLeft | Qt::AlignVCenter, joined);
    }
}

void PlotCanvasWidget::drawAxesAndGrid(QPainter& p, const QRectF& area,
                                       double xMin, double xMax, double yMin, double yMax,
                                       bool categoricalX,
                                       const std::vector<QString>& xCats) const {
    const QColor gridCol(QString::fromStdString(profile_.grid_color));
    const QColor axisCol(QString::fromStdString(profile_.axis_color));
    const QColor textCol(QString::fromStdString(profile_.text_color));
    const QFont labelFont(QString::fromStdString(profile_.font_family), profile_.label_font_size);
    const QFont axisFont(QString::fromStdString(profile_.font_family), profile_.axis_font_size, QFont::Medium);

    // Y grid & ticks
    const double yStep = nice_step(yMax - yMin, 6);
    const double yStart = std::ceil(yMin / yStep) * yStep;
    p.setFont(labelFont);
    for (double yv = yStart; yv <= yMax + 1e-12; yv += yStep) {
        const double sy = map_y(yv, area, yMin, yMax);
        if (sy < area.top() - 1.0 || sy > area.bottom() + 1.0) continue;
        if (profile_.show_grid_y) {
            p.setPen(QPen(gridCol, 1.0));
            p.drawLine(QPointF(area.left(), sy), QPointF(area.right(), sy));
        }
        p.setPen(axisCol);
        p.drawLine(QPointF(area.left() - 4.0, sy), QPointF(area.left(), sy));
        p.setPen(textCol);
        p.drawText(QRectF(area.left() - 62.0, sy - 9.0, 54.0, 18.0),
                   Qt::AlignRight | Qt::AlignVCenter, fmt_num(yv));
    }

    // X grid & ticks
    if (categoricalX && !xCats.empty()) {
        const std::size_t n = xCats.size();
        const std::size_t stride = std::max<std::size_t>(1, n / 12);
        for (std::size_t i = 0; i < n; i += stride) {
            const double sx = area.left() + (static_cast<double>(i) + 0.5) / static_cast<double>(n) * area.width();
            p.setPen(axisCol);
            p.drawLine(QPointF(sx, area.bottom()), QPointF(sx, area.bottom() + 4.0));
            p.setPen(textCol);
            p.drawText(QRectF(sx - 38.0, area.bottom() + 5.0, 76.0, 18.0),
                       Qt::AlignHCenter | Qt::AlignTop, xCats[i].left(12));
        }
    } else {
        const double xStep = nice_step(xMax - xMin, 7);
        const double xStart = std::ceil(xMin / xStep) * xStep;
        for (double xv = xStart; xv <= xMax + 1e-12; xv += xStep) {
            const double sx = map_x(xv, area, xMin, xMax);
            if (sx < area.left() - 1.0 || sx > area.right() + 1.0) continue;
            if (profile_.show_grid_x) {
                p.setPen(QPen(gridCol, 1.0));
                p.drawLine(QPointF(sx, area.top()), QPointF(sx, area.bottom()));
            }
            p.setPen(axisCol);
            p.drawLine(QPointF(sx, area.bottom()), QPointF(sx, area.bottom() + 4.0));
            p.setPen(textCol);
            p.drawText(QRectF(sx - 34.0, area.bottom() + 5.0, 68.0, 18.0),
                       Qt::AlignHCenter | Qt::AlignTop, fmt_num(xv));
        }
    }

    // Plot frame border
    p.setPen(QPen(axisCol, 1.2));
    p.drawRect(area);

    // Axis titles
    p.setFont(axisFont);
    p.setPen(textCol);
    if (!spec_.x_label.empty()) {
        p.drawText(QRectF(area.left(), area.bottom() + 24.0, area.width(), 20.0),
                   Qt::AlignHCenter | Qt::AlignVCenter,
                   QString::fromStdString(spec_.x_label));
    }
    if (!spec_.y_label.empty()) {
        p.save();
        p.translate(area.left() - 56.0, area.center().y());
        p.rotate(-90.0);
        p.drawText(QRectF(-area.height() * 0.5, -14.0, area.height(), 20.0),
                   Qt::AlignCenter, QString::fromStdString(spec_.y_label));
        p.restore();
    }
}

void PlotCanvasWidget::drawReferenceLines(QPainter& p, const QRectF& area,
                                          double xMin, double xMax, double yMin, double yMax) const {
    const QFont lf(QString::fromStdString(profile_.font_family), std::max(8, profile_.label_font_size - 1));
    p.setFont(lf);
    for (const auto& rl : spec_.ref_lines) {
        if (!is_finite_d(rl.value)) continue;
        QColor c(QString::fromStdString(rl.color));
        if (!c.isValid()) c = QColor("#DC2626");
        QPen pen(c, 1.4, parse_pen_style(rl.style));
        p.setPen(pen);
        if (rl.horizontal) {
            const double sy = map_y(rl.value, area, yMin, yMax);
            if (sy >= area.top() && sy <= area.bottom()) {
                p.drawLine(QPointF(area.left(), sy), QPointF(area.right(), sy));
                if (!rl.label.empty()) {
                    p.drawText(QPointF(area.right() - 88.0, sy - 4.0),
                               QString::fromStdString(rl.label));
                }
            }
        } else {
            const double sx = map_x(rl.value, area, xMin, xMax);
            if (sx >= area.left() && sx <= area.right()) {
                p.drawLine(QPointF(sx, area.top()), QPointF(sx, area.bottom()));
                if (!rl.label.empty()) {
                    p.drawText(QPointF(sx + 4.0, area.top() + 12.0),
                               QString::fromStdString(rl.label));
                }
            }
        }
    }
}

void PlotCanvasWidget::drawLegend(QPainter& p, const QRectF& bounds, const QRectF& area) const {
    const double lx = area.right() + 12.0;
    const double ly = area.top() + 4.0;
    const double lw = std::max(80.0, bounds.right() - lx - 10.0);
    const QFont lf(QString::fromStdString(profile_.font_family), std::max(8, profile_.label_font_size - 1));
    p.setFont(lf);
    double y = ly;
    for (std::size_t i = 0; i < spec_.series.size() && y < area.bottom() - 16.0; ++i) {
        const auto& s = spec_.series[i];
        const QColor c = seriesColor(i, s);
        p.fillRect(QRectF(lx, y + 4.0, 12.0, 8.0), c);
        p.setPen(QColor(QString::fromStdString(profile_.text_color)));
        const QString lbl = s.name.empty() ? QStringLiteral("Series %1").arg(i + 1)
                                           : QString::fromStdString(s.name);
        p.drawText(QRectF(lx + 16.0, y, lw - 16.0, 16.0),
                   Qt::AlignLeft | Qt::AlignVCenter, lbl.left(18));
        y += 18.0;
    }
}

void PlotCanvasWidget::drawCartesian(QPainter& p, const QRectF& area,
                                     std::vector<HoverPoint>* hoverOut) const {
    double xMin = 0, xMax = 1, yMin = 0, yMax = 1;
    computeAutoBounds(xMin, xMax, yMin, yMax);
    drawAxesAndGrid(p, area, xMin, xMax, yMin, yMax);

    p.save();
    p.setClipRect(area);
    drawReferenceLines(p, area, xMin, xMax, yMin, yMax);

    const double jxSpan = jitterX_ * (xMax - xMin) * 0.02;
    const double jySpan = jitterY_ * (yMax - yMin) * 0.02;

    for (std::size_t si = 0; si < spec_.series.size(); ++si) {
        const auto& s = spec_.series[si];
        const QColor c = seriesColor(si, s);
        const std::size_t n = s.y.size();
        if (n == 0) continue;

        const bool drawLine = s.show_line ||
                              s.kind == st::engine::PlotKind::Line ||
                              s.kind == st::engine::PlotKind::ControlChart ||
                              s.kind == st::engine::PlotKind::DensityTrace ||
                              spec_.kind == st::engine::PlotKind::Line ||
                              spec_.kind == st::engine::PlotKind::ControlChart ||
                              spec_.kind == st::engine::PlotKind::DensityTrace;
        const bool drawMarkers = s.show_markers ||
                                 s.kind == st::engine::PlotKind::Scatter ||
                                 s.kind == st::engine::PlotKind::Bubble ||
                                 s.kind == st::engine::PlotKind::ControlChart ||
                                 spec_.kind == st::engine::PlotKind::Scatter ||
                                 spec_.kind == st::engine::PlotKind::Bubble;

        // Error bars / confidence band
        if (s.lower.size() == n && s.upper.size() == n) {
            p.setPen(QPen(c, 1.2));
            for (std::size_t i = 0; i < n; ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
                if (!is_finite_d(xv) || !is_finite_d(s.lower[i]) || !is_finite_d(s.upper[i])) continue;
                const double sx = map_x(xv, area, xMin, xMax);
                const double syLo = map_y(s.lower[i], area, yMin, yMax);
                const double syHi = map_y(s.upper[i], area, yMin, yMax);
                p.drawLine(QPointF(sx, syLo), QPointF(sx, syHi));
                p.drawLine(QPointF(sx - 4.0, syLo), QPointF(sx + 4.0, syLo));
                p.drawLine(QPointF(sx - 4.0, syHi), QPointF(sx + 4.0, syHi));
            }
        }

        // Line path
        if (drawLine) {
            QPainterPath path;
            bool started = false;
            for (std::size_t i = 0; i < n; ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
                const double yv = s.y[i];
                if (!is_finite_d(xv) || !is_finite_d(yv)) {
                    started = false;
                    continue;
                }
                const double sx = map_x(xv, area, xMin, xMax);
                const double sy = map_y(yv, area, yMin, yMax);
                if (!started) { path.moveTo(sx, sy); started = true; }
                else { path.lineTo(sx, sy); }
            }
            p.setPen(QPen(c, std::max(1.0, s.line_width), parse_pen_style(s.line_style)));
            p.setBrush(Qt::NoBrush);
            p.drawPath(path);
        }

        // Markers
        if (drawMarkers) {
            // Find UCL/LCL for ControlChart highlighting
            double ucl = std::numeric_limits<double>::infinity();
            double lcl = -std::numeric_limits<double>::infinity();
            if (spec_.kind == st::engine::PlotKind::ControlChart || s.kind == st::engine::PlotKind::ControlChart) {
                for (const auto& rl : spec_.ref_lines) {
                    if (!rl.horizontal) continue;
                    const std::string& lbl = rl.label;
                    if (lbl.find("UCL") != std::string::npos) ucl = rl.value;
                    if (lbl.find("LCL") != std::string::npos) lcl = rl.value;
                }
            }

            const double baseR = std::max(2.0, s.marker_size * 0.55);
            for (std::size_t i = 0; i < n; ++i) {
                double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
                double yv = s.y[i];
                if (!is_finite_d(xv) || !is_finite_d(yv)) continue;
                const double rawX = xv;
                const double rawY = yv;
                if (jxSpan > 0.0) xv += det_jitter(i, 11ULL + si) * jxSpan;
                if (jySpan > 0.0) yv += det_jitter(i, 97ULL + si) * jySpan;
                const double sx = map_x(xv, area, xMin, xMax);
                const double sy = map_y(yv, area, yMin, yMax);

                double r = baseR;
                if ((spec_.kind == st::engine::PlotKind::Bubble || s.kind == st::engine::PlotKind::Bubble) &&
                    i < s.size.size() && is_finite_d(s.size[i])) {
                    r = std::clamp(std::sqrt(std::max(0.0, s.size[i])) * 2.5, 3.0, 22.0);
                }

                const bool ooc = (rawY > ucl || rawY < lcl);
                QColor fillCol = ooc ? QColor("#DC2626") : c;
                if (spec_.kind == st::engine::PlotKind::Bubble) {
                    fillCol.setAlpha(155);
                }
                p.setPen(QPen(fillCol.darker(120), ooc ? 1.5 : 0.8));
                p.setBrush(fillCol);
                p.drawEllipse(QPointF(sx, sy), r, r);

                if (hoverOut) {
                    QString tip = s.name.empty() ? QString() : (QString::fromStdString(s.name) + QStringLiteral(": "));
                    if (i < s.labels.size() && !s.labels[i].empty()) {
                        tip += QString::fromStdString(s.labels[i]) + QStringLiteral(" ");
                    }
                    tip += QStringLiteral("(%1, %2)").arg(fmt_num(rawX), fmt_num(rawY));
                    hoverOut->push_back({QPointF(sx, sy), tip});
                }
            }
        }
    }

    p.restore();
}

void PlotCanvasWidget::drawBarOrHist(QPainter& p, const QRectF& area,
                                     std::vector<HoverPoint>* hoverOut) const {
    const auto& s0 = spec_.series[0];
    const std::size_t n = s0.y.size();
    if (n == 0) return;

    const bool isHist = (spec_.kind == st::engine::PlotKind::Histogram);
    std::vector<QString> cats;
    if (!isHist) {
        cats.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (i < s0.labels.size() && !s0.labels[i].empty()) cats.push_back(QString::fromStdString(s0.labels[i]));
            else if (i < s0.x.size()) cats.push_back(fmt_num(s0.x[i]));
            else cats.push_back(QString::number(i + 1));
        }
    }

    double xMin = 0.0, xMax = static_cast<double>(std::max<std::size_t>(1, n));
    double yMin = 0.0, yMax = 1.0;
    bool firstY = true;
    for (const auto& s : spec_.series) {
        for (double yv : s.y) {
            if (!is_finite_d(yv)) continue;
            if (firstY) { yMin = std::min(0.0, yv); yMax = std::max(0.0, yv); firstY = false; }
            else { yMin = std::min(yMin, yv); yMax = std::max(yMax, yv); }
        }
        if (isHist) {
            for (double xv : s.x) {
                if (is_finite_d(xv)) {
                    xMin = (s.x.front() == xv) ? xv : std::min(xMin, xv);
                    xMax = (s.x.front() == xv) ? xv : std::max(xMax, xv);
                }
            }
        }
    }
    if (isHist && !s0.x.empty()) {
        double minX = s0.x.front();
        double maxX = s0.x.front();
        for (double xv : s0.x) { if (is_finite_d(xv)) { minX = std::min(minX, xv); maxX = std::max(maxX, xv); } }
        const double binW = (n > 1) ? std::max(1e-9, (maxX - minX) / static_cast<double>(n - 1)) : 1.0;
        xMin = minX - binW * 0.5;
        xMax = maxX + binW * 0.5;
    }
    if (spec_.has_y_bounds && spec_.y_max > spec_.y_min) { yMin = spec_.y_min; yMax = spec_.y_max; }
    if (std::abs(yMax - yMin) < 1e-12) yMax = yMin + 1.0;
    yMax += (yMax - yMin) * 0.08;

    drawAxesAndGrid(p, area, xMin, xMax, yMin, yMax, !isHist, cats);

    p.save();
    p.setClipRect(area);
    const double sy0 = map_y(0.0, area, yMin, yMax);
    const std::size_t nSeries = spec_.series.size();
    const double groupW = area.width() / static_cast<double>(n);
    const double barW = isHist ? (groupW * 0.94) : (groupW * 0.78 / static_cast<double>(std::max<std::size_t>(1, nSeries)));

    for (std::size_t si = 0; si < nSeries; ++si) {
        const auto& s = spec_.series[si];
        QColor c = seriesColor(si, s);
        if (s.show_line && si > 0) {
            // Overlay density / normal curve
            QPainterPath path;
            bool started = false;
            for (std::size_t i = 0; i < s.y.size(); ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i);
                if (!is_finite_d(xv) || !is_finite_d(s.y[i])) continue;
                const double sx = map_x(xv, area, xMin, xMax);
                const double sy = map_y(s.y[i], area, yMin, yMax);
                if (!started) { path.moveTo(sx, sy); started = true; }
                else { path.lineTo(sx, sy); }
            }
            p.setPen(QPen(c, 2.0));
            p.setBrush(Qt::NoBrush);
            p.drawPath(path);
            continue;
        }
        QColor fill = c;
        if (isHist) fill.setAlpha(185);
        p.setPen(QPen(c.darker(125), 0.9));
        p.setBrush(fill);
        for (std::size_t i = 0; i < s.y.size(); ++i) {
            if (!is_finite_d(s.y[i])) continue;
            const double sy = map_y(s.y[i], area, yMin, yMax);
            const double sx = isHist && i < s.x.size()
                ? map_x(s.x[i], area, xMin, xMax) - barW * 0.5
                : area.left() + static_cast<double>(i) * groupW + groupW * 0.11 + static_cast<double>(si) * barW;
            const QRectF r(sx, std::min(sy, sy0), std::max(2.0, barW), std::abs(sy0 - sy));
            p.drawRect(r);
            if (hoverOut) {
                QString lbl = (i < cats.size()) ? cats[i] : fmt_num((i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1));
                hoverOut->push_back({r.center(), QStringLiteral("%1: %2").arg(lbl, fmt_num(s.y[i]))});
            }
        }
    }
    drawReferenceLines(p, area, xMin, xMax, yMin, yMax);
    p.restore();
}

void PlotCanvasWidget::drawPareto(QPainter& p, const QRectF& area,
                                  std::vector<HoverPoint>* hoverOut) const {
    const auto& s0 = spec_.series[0];
    const std::size_t n = s0.y.size();
    if (n == 0) return;

    std::vector<QString> cats;
    double total = 0.0;
    double yMax = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (i < s0.labels.size() && !s0.labels[i].empty()) cats.push_back(QString::fromStdString(s0.labels[i]));
        else cats.push_back(QString::number(i + 1));
        if (is_finite_d(s0.y[i]) && s0.y[i] > 0.0) {
            total += s0.y[i];
            yMax = std::max(yMax, s0.y[i]);
        }
    }
    if (yMax <= 0.0) yMax = 1.0;
    if (total <= 0.0) total = 1.0;
    yMax *= 1.1;

    drawAxesAndGrid(p, area, 0.0, static_cast<double>(n), 0.0, yMax, true, cats);

    // Bars
    const double groupW = area.width() / static_cast<double>(n);
    const double barW = groupW * 0.72;
    const QColor barCol = seriesColor(0, s0);
    p.setPen(QPen(barCol.darker(125), 1.0));
    p.setBrush(barCol);

    QPainterPath cumPath;
    double cum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = is_finite_d(s0.y[i]) ? std::max(0.0, s0.y[i]) : 0.0;
        const double sx = area.left() + static_cast<double>(i) * groupW + (groupW - barW) * 0.5;
        const double sy = map_y(v, area, 0.0, yMax);
        const QRectF r(sx, sy, barW, area.bottom() - sy);
        p.drawRect(r);

        cum += v;
        const double pct = 100.0 * cum / total;
        const double cx = sx + barW * 0.5;
        const double cy = map_y(pct, area, 0.0, 100.0);
        if (i == 0) cumPath.moveTo(cx, cy);
        else cumPath.lineTo(cx, cy);

        if (hoverOut) {
            hoverOut->push_back({QPointF(cx, sy),
                QStringLiteral("%1: %2 (%3%)").arg(cats[i], fmt_num(v), QString::number(pct, 'f', 1))});
        }
    }

    // Cumulative % line & right axis
    p.setPen(QPen(QColor("#DC2626"), 2.0));
    p.setBrush(Qt::NoBrush);
    p.drawPath(cumPath);
    p.setFont(QFont(QString::fromStdString(profile_.font_family), profile_.label_font_size));
    p.setPen(QColor("#DC2626"));
    for (int pct = 0; pct <= 100; pct += 25) {
        const double sy = map_y(static_cast<double>(pct), area, 0.0, 100.0);
        p.drawLine(QPointF(area.right(), sy), QPointF(area.right() + 4.0, sy));
        p.drawText(QRectF(area.right() + 6.0, sy - 8.0, 42.0, 16.0),
                   Qt::AlignLeft | Qt::AlignVCenter, QStringLiteral("%1%").arg(pct));
    }
}

void PlotCanvasWidget::drawBoxOrViolin(QPainter& p, const QRectF& area,
                                       std::vector<HoverPoint>* hoverOut) const {
    const std::size_t n = spec_.series.size();
    if (n == 0) return;

    std::vector<QString> cats;
    double yMin = std::numeric_limits<double>::infinity();
    double yMax = -std::numeric_limits<double>::infinity();

    struct BoxStats { double lo, q1, med, q3, hi; std::vector<double> outliers; QString name; };
    std::vector<BoxStats> boxes;
    boxes.reserve(n);

    for (std::size_t si = 0; si < n; ++si) {
        const auto& s = spec_.series[si];
        BoxStats b{};
        b.name = s.name.empty() ? QStringLiteral("G%1").arg(si + 1) : QString::fromStdString(s.name);
        if (!s.lower.empty() && !s.upper.empty() && !s.extra.empty()) {
            b.q1 = s.lower[0];
            b.q3 = s.upper[0];
            b.med = s.extra[0];
            b.lo = (s.lower.size() > 1) ? s.lower[1] : b.q1;
            b.hi = (s.upper.size() > 1) ? s.upper[1] : b.q3;
        } else {
            std::vector<double> vals;
            vals.reserve(s.y.size());
            for (double v : s.y) if (is_finite_d(v)) vals.push_back(v);
            if (vals.empty()) continue;
            std::sort(vals.begin(), vals.end());
            auto pct = [&](double q) {
                const double pos = q * static_cast<double>(vals.size() - 1);
                const std::size_t idx = static_cast<std::size_t>(pos);
                const double frac = pos - static_cast<double>(idx);
                if (idx + 1 < vals.size()) return vals[idx] * (1.0 - frac) + vals[idx + 1] * frac;
                return vals[idx];
            };
            b.q1 = pct(0.25);
            b.med = pct(0.50);
            b.q3 = pct(0.75);
            const double iqr = b.q3 - b.q1;
            const double loFence = b.q1 - 1.5 * iqr;
            const double hiFence = b.q3 + 1.5 * iqr;
            b.lo = b.q1; b.hi = b.q3;
            for (double v : vals) {
                if (v < loFence || v > hiFence) b.outliers.push_back(v);
                else { b.lo = std::min(b.lo, v); b.hi = std::max(b.hi, v); }
            }
        }
        yMin = std::min(yMin, b.lo);
        yMax = std::max(yMax, b.hi);
        for (double ov : b.outliers) { yMin = std::min(yMin, ov); yMax = std::max(yMax, ov); }
        cats.push_back(b.name);
        boxes.push_back(std::move(b));
    }
    if (boxes.empty()) return;
    if (std::abs(yMax - yMin) < 1e-12) { yMin -= 0.5; yMax += 0.5; }
    const double pad = (yMax - yMin) * 0.1;
    yMin -= pad; yMax += pad;

    drawAxesAndGrid(p, area, 0.0, static_cast<double>(boxes.size()), yMin, yMax, true, cats);

    const double slotW = area.width() / static_cast<double>(boxes.size());
    const double boxW = std::min(56.0, slotW * 0.5);

    for (std::size_t i = 0; i < boxes.size(); ++i) {
        const auto& b = boxes[i];
        const QColor c = seriesColor(i, spec_.series[i]);
        const double cx = area.left() + (static_cast<double>(i) + 0.5) * slotW;
        const double syLo = map_y(b.lo, area, yMin, yMax);
        const double syQ1 = map_y(b.q1, area, yMin, yMax);
        const double syMed = map_y(b.med, area, yMin, yMax);
        const double syQ3 = map_y(b.q3, area, yMin, yMax);
        const double syHi = map_y(b.hi, area, yMin, yMax);

        if (spec_.kind == st::engine::PlotKind::Violin) {
            // Symmetric diamond/violin envelope using quartiles and whiskers
            QPainterPath vp;
            vp.moveTo(cx, syHi);
            vp.cubicTo(cx + boxW * 0.65, syQ3, cx + boxW * 0.65, syQ1, cx, syLo);
            vp.cubicTo(cx - boxW * 0.65, syQ1, cx - boxW * 0.65, syQ3, cx, syHi);
            QColor vc = c; vc.setAlpha(110);
            p.setBrush(vc);
            p.setPen(QPen(c.darker(120), 1.4));
            p.drawPath(vp);
        }

        // Whiskers
        p.setPen(QPen(c.darker(130), 1.4));
        p.drawLine(QPointF(cx, syLo), QPointF(cx, syHi));
        p.drawLine(QPointF(cx - boxW * 0.28, syLo), QPointF(cx + boxW * 0.28, syLo));
        p.drawLine(QPointF(cx - boxW * 0.28, syHi), QPointF(cx + boxW * 0.28, syHi));

        // Box
        QColor fill = c; fill.setAlpha(spec_.kind == st::engine::PlotKind::Violin ? 200 : 140);
        p.setBrush(fill);
        const double innerW = (spec_.kind == st::engine::PlotKind::Violin) ? boxW * 0.28 : boxW;
        p.drawRect(QRectF(cx - innerW * 0.5, syQ3, innerW, std::max(2.0, syQ1 - syQ3)));

        // Median line
        p.setPen(QPen(QColor("#0F172A"), 2.2));
        p.drawLine(QPointF(cx - innerW * 0.5, syMed), QPointF(cx + innerW * 0.5, syMed));

        // Outliers
        p.setPen(QPen(QColor("#DC2626"), 1.0));
        p.setBrush(QColor("#DC2626"));
        for (double ov : b.outliers) {
            const double oy = map_y(ov, area, yMin, yMax);
            p.drawEllipse(QPointF(cx, oy), 3.2, 3.2);
        }

        if (hoverOut) {
            hoverOut->push_back({QPointF(cx, syMed),
                QStringLiteral("%1 | Q1=%2 Med=%3 Q3=%4")
                    .arg(b.name, fmt_num(b.q1), fmt_num(b.med), fmt_num(b.q3))});
        }
    }
    drawReferenceLines(p, area, 0.0, static_cast<double>(boxes.size()), yMin, yMax);
}

void PlotCanvasWidget::drawHeatmapOrContour(QPainter& p, const QRectF& area,
                                            std::vector<HoverPoint>* hoverOut) const {
    if (spec_.matrix.empty() || spec_.matrix[0].empty()) {
        drawCartesian(p, area, hoverOut);
        return;
    }
    const std::size_t rows = spec_.matrix.size();
    const std::size_t cols = spec_.matrix[0].size();
    double vMin = std::numeric_limits<double>::infinity();
    double vMax = -std::numeric_limits<double>::infinity();
    for (const auto& row : spec_.matrix) {
        for (double v : row) {
            if (is_finite_d(v)) { vMin = std::min(vMin, v); vMax = std::max(vMax, v); }
        }
    }
    if (!std::isfinite(vMin) || !std::isfinite(vMax)) { vMin = 0.0; vMax = 1.0; }
    if (std::abs(vMax - vMin) < 1e-12) vMax = vMin + 1.0;

    const double cw = area.width() / static_cast<double>(cols);
    const double ch = area.height() / static_cast<double>(rows);
    const bool annotateCells = (rows <= 12 && cols <= 12);
    p.setFont(QFont(QString::fromStdString(profile_.font_family), 8));

    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols && c < spec_.matrix[r].size(); ++c) {
            const double v = spec_.matrix[r][c];
            const QRectF cell(area.left() + static_cast<double>(c) * cw,
                              area.top() + static_cast<double>(r) * ch,
                              cw, ch);
            if (!is_finite_d(v)) {
                p.fillRect(cell, QColor("#E2E8F0"));
                continue;
            }
            const double t = (v - vMin) / (vMax - vMin);
            const QColor col = viridis_color(t);
            p.fillRect(cell, col);
            if (annotateCells) {
                p.setPen(t > 0.62 ? QColor("#0F172A") : Qt::white);
                p.drawText(cell, Qt::AlignCenter, QString::number(v, 'f', 2));
            }
            if (hoverOut) {
                const QString rl = (r < spec_.row_labels.size()) ? QString::fromStdString(spec_.row_labels[r]) : QString::number(r);
                const QString cl = (c < spec_.col_labels.size()) ? QString::fromStdString(spec_.col_labels[c]) : QString::number(c);
                hoverOut->push_back({cell.center(), QStringLiteral("(%1, %2): %3").arg(rl, cl, fmt_num(v))});
            }
        }
    }

    // Simple contour level edge markers when kind == Contour
    if (spec_.kind == st::engine::PlotKind::Contour) {
        p.setPen(QPen(QColor(255, 255, 255, 160), 1.0));
        const int levels = 6;
        for (int lv = 1; lv < levels; ++lv) {
            const double thr = vMin + (vMax - vMin) * (static_cast<double>(lv) / levels);
            for (std::size_t r = 0; r + 1 < rows; ++r) {
                for (std::size_t c = 0; c + 1 < cols && c + 1 < spec_.matrix[r].size() && c + 1 < spec_.matrix[r + 1].size(); ++c) {
                    const double v = spec_.matrix[r][c];
                    const double vx = spec_.matrix[r][c + 1];
                    const double vy = spec_.matrix[r + 1][c];
                    const double sx = area.left() + (static_cast<double>(c) + 0.5) * cw;
                    const double sy = area.top() + (static_cast<double>(r) + 0.5) * ch;
                    if ((v < thr) != (vx < thr)) p.drawLine(QPointF(sx + cw * 0.5, sy - ch * 0.5), QPointF(sx + cw * 0.5, sy + ch * 0.5));
                    if ((v < thr) != (vy < thr)) p.drawLine(QPointF(sx - cw * 0.5, sy + ch * 0.5), QPointF(sx + cw * 0.5, sy + ch * 0.5));
                }
            }
        }
    }

    p.setPen(QPen(QColor(QString::fromStdString(profile_.axis_color)), 1.2));
    p.drawRect(area);

    // Axis labels
    p.setPen(QColor(QString::fromStdString(profile_.text_color)));
    const std::size_t cStep = std::max<std::size_t>(1, cols / 10);
    for (std::size_t c = 0; c < spec_.col_labels.size() && c < cols; c += cStep) {
        const double cx = area.left() + (static_cast<double>(c) + 0.5) * cw;
        p.drawText(QRectF(cx - 32.0, area.bottom() + 4.0, 64.0, 18.0),
                   Qt::AlignHCenter | Qt::AlignTop, QString::fromStdString(spec_.col_labels[c]).left(10));
    }
    const std::size_t rStep = std::max<std::size_t>(1, rows / 12);
    for (std::size_t r = 0; r < spec_.row_labels.size() && r < rows; r += rStep) {
        const double ry = area.top() + (static_cast<double>(r) + 0.5) * ch;
        p.drawText(QRectF(area.left() - 62.0, ry - 9.0, 56.0, 18.0),
                   Qt::AlignRight | Qt::AlignVCenter, QString::fromStdString(spec_.row_labels[r]).left(10));
    }

    // Colorbar
    const double bx = area.right() + 14.0;
    const double bw = 16.0;
    const int steps = 40;
    for (int i = 0; i < steps; ++i) {
        const double t = 1.0 - static_cast<double>(i) / static_cast<double>(steps - 1);
        const double y0 = area.top() + static_cast<double>(i) * area.height() / steps;
        p.fillRect(QRectF(bx, y0, bw, area.height() / steps + 1.0), viridis_color(t));
    }
    p.setPen(QColor("#334155"));
    p.drawRect(QRectF(bx, area.top(), bw, area.height()));
    p.drawText(QRectF(bx + bw + 4.0, area.top() - 4.0, 44.0, 16.0), Qt::AlignLeft, fmt_num(vMax));
    p.drawText(QRectF(bx + bw + 4.0, area.center().y() - 8.0, 44.0, 16.0), Qt::AlignLeft, fmt_num(0.5 * (vMin + vMax)));
    p.drawText(QRectF(bx + bw + 4.0, area.bottom() - 12.0, 44.0, 16.0), Qt::AlignLeft, fmt_num(vMin));
}

void PlotCanvasWidget::drawPie(QPainter& p, const QRectF& area,
                               std::vector<HoverPoint>* hoverOut) const {
    const auto& s0 = spec_.series[0];
    double total = 0.0;
    for (double v : s0.y) if (is_finite_d(v) && v > 0.0) total += v;
    if (total <= 0.0) return;

    const double dia = std::min(area.width(), area.height()) * 0.78;
    const QRectF pieRect(area.center().x() - dia * 0.5, area.center().y() - dia * 0.5, dia, dia);
    int startAngle16 = 90 * 16;
    p.setFont(QFont(QString::fromStdString(profile_.font_family), profile_.label_font_size));

    for (std::size_t i = 0; i < s0.y.size(); ++i) {
        const double v = is_finite_d(s0.y[i]) ? std::max(0.0, s0.y[i]) : 0.0;
        const double frac = v / total;
        const int span16 = static_cast<int>(std::round(frac * 360.0 * 16.0));
        const QColor c = seriesColor(i, s0);
        p.setBrush(c);
        p.setPen(QPen(Qt::white, 1.5));
        p.drawPie(pieRect, startAngle16, -span16);

        const double midDeg = (static_cast<double>(startAngle16) - 0.5 * span16) / 16.0;
        const double midRad = midDeg * std::numbers::pi / 180.0;
        const QPointF pt(pieRect.center().x() + std::cos(midRad) * dia * 0.34,
                         pieRect.center().y() - std::sin(midRad) * dia * 0.34);
        const QString lbl = (i < s0.labels.size() && !s0.labels[i].empty())
            ? QString::fromStdString(s0.labels[i]) : QStringLiteral("Slice %1").arg(i + 1);
        if (frac >= 0.06) {
            p.setPen(Qt::white);
            p.drawText(QRectF(pt.x() - 36.0, pt.y() - 10.0, 72.0, 20.0),
                       Qt::AlignCenter, QStringLiteral("%1%").arg(QString::number(frac * 100.0, 'f', 1)));
        }
        if (hoverOut) {
            hoverOut->push_back({pt, QStringLiteral("%1: %2 (%3%)")
                .arg(lbl, fmt_num(v), QString::number(frac * 100.0, 'f', 1))});
        }
        startAngle16 -= span16;
    }
}

void PlotCanvasWidget::drawPolarOrRadar(QPainter& p, const QRectF& area,
                                        std::vector<HoverPoint>* hoverOut) const {
    const double rad = std::min(area.width(), area.height()) * 0.42;
    const QPointF center = area.center();
    double vMax = 1e-9;
    std::size_t nAxes = 0;
    for (const auto& s : spec_.series) {
        nAxes = std::max(nAxes, s.y.size());
        for (double v : s.y) if (is_finite_d(v)) vMax = std::max(vMax, std::abs(v));
    }
    if (nAxes == 0) return;

    // Concentric rings
    p.setPen(QPen(QColor("#CBD5E1"), 1.0));
    p.setBrush(Qt::NoBrush);
    for (int r = 1; r <= 4; ++r) {
        const double rr = rad * (static_cast<double>(r) / 4.0);
        p.drawEllipse(center, rr, rr);
    }

    // Spokes & labels
    p.setFont(QFont(QString::fromStdString(profile_.font_family), profile_.label_font_size));
    for (std::size_t i = 0; i < nAxes; ++i) {
        const double ang = -std::numbers::pi * 0.5 + 2.0 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(nAxes);
        const QPointF edge(center.x() + std::cos(ang) * rad, center.y() + std::sin(ang) * rad);
        p.setPen(QPen(QColor("#CBD5E1"), 1.0));
        p.drawLine(center, edge);
        if (!spec_.series.empty() && i < spec_.series[0].labels.size()) {
            const QPointF lp(center.x() + std::cos(ang) * (rad + 18.0),
                             center.y() + std::sin(ang) * (rad + 18.0));
            p.setPen(QColor(QString::fromStdString(profile_.text_color)));
            p.drawText(QRectF(lp.x() - 32.0, lp.y() - 9.0, 64.0, 18.0),
                       Qt::AlignCenter, QString::fromStdString(spec_.series[0].labels[i]).left(10));
        }
    }

    // Series polygons
    for (std::size_t si = 0; si < spec_.series.size(); ++si) {
        const auto& s = spec_.series[si];
        if (s.y.empty()) continue;
        QPolygonF poly;
        for (std::size_t i = 0; i < s.y.size(); ++i) {
            const double v = is_finite_d(s.y[i]) ? std::max(0.0, s.y[i]) : 0.0;
            const double ang = -std::numbers::pi * 0.5 + 2.0 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(nAxes);
            const double rr = rad * (v / vMax);
            const QPointF pt(center.x() + std::cos(ang) * rr, center.y() + std::sin(ang) * rr);
            poly.push_back(pt);
            if (hoverOut) hoverOut->push_back({pt, fmt_num(v)});
        }
        const QColor c = seriesColor(si, s);
        QColor fill = c; fill.setAlpha(60);
        p.setBrush(fill);
        p.setPen(QPen(c, 2.0));
        p.drawPolygon(poly);
    }
}

void PlotCanvasWidget::drawCandlestick(QPainter& p, const QRectF& area,
                                       std::vector<HoverPoint>* hoverOut) const {
    const auto& s = spec_.series[0];
    const std::size_t n = s.y.size();
    if (n == 0 || s.lower.size() != n || s.upper.size() != n) {
        drawCartesian(p, area, hoverOut);
        return;
    }
    double yMin = s.lower[0], yMax = s.upper[0];
    for (std::size_t i = 0; i < n; ++i) {
        yMin = std::min({yMin, s.lower[i], s.y[i]});
        yMax = std::max({yMax, s.upper[i], s.y[i]});
    }
    if (std::abs(yMax - yMin) < 1e-12) { yMin -= 0.5; yMax += 0.5; }
    drawAxesAndGrid(p, area, 0.0, static_cast<double>(n), yMin, yMax);
    const double slotW = area.width() / static_cast<double>(n);
    const double bw = std::max(3.0, slotW * 0.56);
    for (std::size_t i = 0; i < n; ++i) {
        const double open = (i < s.extra.size()) ? s.extra[i] : s.y[i];
        const double close = s.y[i];
        const bool up = close >= open;
        const QColor c = up ? QColor("#16A34A") : QColor("#DC2626");
        const double cx = area.left() + (static_cast<double>(i) + 0.5) * slotW;
        p.setPen(QPen(c.darker(120), 1.2));
        p.drawLine(QPointF(cx, map_y(s.lower[i], area, yMin, yMax)),
                   QPointF(cx, map_y(s.upper[i], area, yMin, yMax)));
        const double syO = map_y(open, area, yMin, yMax);
        const double syC = map_y(close, area, yMin, yMax);
        p.setBrush(c);
        p.drawRect(QRectF(cx - bw * 0.5, std::min(syO, syC), bw, std::max(2.0, std::abs(syC - syO))));
    }
}

void PlotCanvasWidget::drawWaterfall(QPainter& p, const QRectF& area,
                                     std::vector<HoverPoint>* hoverOut) const {
    const auto& s = spec_.series[0];
    const std::size_t n = s.y.size();
    if (n == 0) return;

    std::vector<QString> cats;
    double cum = 0.0, yMin = 0.0, yMax = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        cats.push_back(i < s.labels.size() ? QString::fromStdString(s.labels[i]) : QString::number(i + 1));
        cum += is_finite_d(s.y[i]) ? s.y[i] : 0.0;
        yMin = std::min(yMin, cum);
        yMax = std::max(yMax, cum);
    }
    if (std::abs(yMax - yMin) < 1e-12) yMax = yMin + 1.0;
    drawAxesAndGrid(p, area, 0.0, static_cast<double>(n), yMin, yMax * 1.1, true, cats);

    const double slotW = area.width() / static_cast<double>(n);
    const double bw = slotW * 0.68;
    double run = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double delta = is_finite_d(s.y[i]) ? s.y[i] : 0.0;
        const double next = run + delta;
        const double sy0 = map_y(run, area, yMin, yMax * 1.1);
        const double sy1 = map_y(next, area, yMin, yMax * 1.1);
        const double sx = area.left() + static_cast<double>(i) * slotW + (slotW - bw) * 0.5;
        const QColor c = delta >= 0.0 ? QColor("#16A34A") : QColor("#DC2626");
        p.setBrush(c);
        p.setPen(QPen(c.darker(120), 1.0));
        const QRectF r(sx, std::min(sy0, sy1), bw, std::max(2.0, std::abs(sy1 - sy0)));
        p.drawRect(r);
        if (hoverOut) hoverOut->push_back({r.center(), QStringLiteral("%1: %2 (cum %3)").arg(cats[i], fmt_num(delta), fmt_num(next))});
        run = next;
    }
}

void PlotCanvasWidget::drawParallelCoords(QPainter& p, const QRectF& area,
                                          std::vector<HoverPoint>* /*hoverOut*/) const {
    if (spec_.series.empty()) return;
    std::size_t nAxes = 0;
    for (const auto& s : spec_.series) nAxes = std::max(nAxes, s.y.size());
    if (nAxes < 2) return;

    std::vector<double> axMin(nAxes, std::numeric_limits<double>::infinity());
    std::vector<double> axMax(nAxes, -std::numeric_limits<double>::infinity());
    for (const auto& s : spec_.series) {
        for (std::size_t a = 0; a < s.y.size(); ++a) {
            if (is_finite_d(s.y[a])) {
                axMin[a] = std::min(axMin[a], s.y[a]);
                axMax[a] = std::max(axMax[a], s.y[a]);
            }
        }
    }

    p.setPen(QPen(QColor("#94A3B8"), 1.2));
    for (std::size_t a = 0; a < nAxes; ++a) {
        const double sx = area.left() + area.width() * static_cast<double>(a) / static_cast<double>(nAxes - 1);
        p.drawLine(QPointF(sx, area.top()), QPointF(sx, area.bottom()));
        if (a < spec_.col_labels.size()) {
            p.drawText(QRectF(sx - 36.0, area.bottom() + 4.0, 72.0, 18.0),
                       Qt::AlignCenter, QString::fromStdString(spec_.col_labels[a]).left(10));
        }
    }

    for (std::size_t si = 0; si < spec_.series.size(); ++si) {
        const auto& s = spec_.series[si];
        QColor c = seriesColor(si, s);
        c.setAlpha(150);
        p.setPen(QPen(c, 1.3));
        QPainterPath path;
        bool started = false;
        for (std::size_t a = 0; a < s.y.size(); ++a) {
            if (!is_finite_d(s.y[a]) || axMax[a] <= axMin[a]) { started = false; continue; }
            const double sx = area.left() + area.width() * static_cast<double>(a) / static_cast<double>(nAxes - 1);
            const double sy = map_y(s.y[a], area, axMin[a], axMax[a]);
            if (!started) { path.moveTo(sx, sy); started = true; }
            else path.lineTo(sx, sy);
        }
        p.drawPath(path);
    }
}

void PlotCanvasWidget::drawTernary(QPainter& p, const QRectF& area,
                                   std::vector<HoverPoint>* hoverOut) const {
    const double h = std::min(area.height() * 0.9, area.width() * 0.866);
    const double w = h / 0.866;
    const QPointF top(area.center().x(), area.center().y() - h * 0.5);
    const QPointF left(area.center().x() - w * 0.5, area.center().y() + h * 0.5);
    const QPointF right(area.center().x() + w * 0.5, area.center().y() + h * 0.5);

    QPolygonF tri{top, left, right};
    p.setPen(QPen(QColor("#1E293B"), 1.5));
    p.setBrush(QColor("#F8FAFC"));
    p.drawPolygon(tri);

    for (std::size_t si = 0; si < spec_.series.size(); ++si) {
        const auto& s = spec_.series[si];
        const QColor c = seriesColor(si, s);
        p.setBrush(c);
        p.setPen(QPen(c.darker(120), 0.8));
        for (std::size_t i = 0; i < s.x.size() && i < s.y.size(); ++i) {
            const double a = s.x[i];
            const double b = s.y[i];
            const double d = (i < s.z.size()) ? s.z[i] : std::max(0.0, 1.0 - a - b);
            const double sum = std::max(1e-12, a + b + d);
            const double fa = a / sum, fb = b / sum, fd = d / sum;
            const QPointF pt = top * fa + left * fb + right * fd;
            p.drawEllipse(pt, 4.0, 4.0);
            if (hoverOut) {
                hoverOut->push_back({pt, QStringLiteral("(%1, %2, %3)")
                    .arg(fmt_num(fa), fmt_num(fb), fmt_num(fd))});
            }
        }
    }
}

}  // namespace st::ui
