#pragma once
// =============================================================================
//  st/ui/plot_canvas_widget.hpp — Interactive QPainter renderer for all PlotKinds
// =============================================================================

#include "st/engine/output.hpp"
#include "st/model/preferences.hpp"

#include <QImage>
#include <QPointF>
#include <QRectF>
#include <QWidget>

#include <vector>

namespace st::ui {

class PlotCanvasWidget : public QWidget {
    Q_OBJECT
public:
    explicit PlotCanvasWidget(QWidget* parent = nullptr);

    void setPlotSpec(const st::engine::PlotSpec& spec);
    [[nodiscard]] const st::engine::PlotSpec& plotSpec() const noexcept { return spec_; }

    void setGraphicsProfile(const st::model::GraphicsProfile& profile);
    [[nodiscard]] const st::model::GraphicsProfile& graphicsProfile() const noexcept { return profile_; }

    void setJitter(double jx, double jy);
    void resetView();

    [[nodiscard]] QImage renderToImage(int width = 960, int height = 600, double scale = 1.0) const;
    bool exportPng(const QString& filePath, int width = 1200, int height = 760,
                   double scale = 1.0) const;
    bool exportSvg(const QString& filePath, int width = 1000, int height = 640) const;

signals:
    void plotDoubleClicked();
    void pointHovered(const QString& tooltip);

protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;

private:
    struct HoverPoint {
        QPointF screenPos;
        QString text;
    };

    void paintScene(QPainter& p, const QRectF& bounds, std::vector<HoverPoint>* hoverOut) const;
    void computeAutoBounds(double& xMin, double& xMax, double& yMin, double& yMax) const;
    [[nodiscard]] QColor seriesColor(std::size_t idx, const st::engine::PlotSeries& s) const;

    void drawAxesAndGrid(QPainter& p, const QRectF& area,
                         double xMin, double xMax, double yMin, double yMax,
                         bool categoricalX = false,
                         const std::vector<QString>& xCats = {}) const;
    void drawReferenceLines(QPainter& p, const QRectF& area,
                            double xMin, double xMax, double yMin, double yMax) const;
    void drawLegend(QPainter& p, const QRectF& bounds, const QRectF& area) const;

    void drawCartesian(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawBarOrHist(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawPareto(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawBoxOrViolin(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawHeatmapOrContour(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawPie(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawPolar(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawRadar(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawSurface(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawMultiPanel(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawDiagram(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawCandlestick(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawWaterfall(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawParallelCoords(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;
    void drawTernary(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;

    st::engine::PlotSpec spec_;
    st::model::GraphicsProfile profile_;
    double zoom_{1.0};
    double panX_{0.0};
    double panY_{0.0};
    double jitterX_{0.0};
    double jitterY_{0.0};
    bool dragging_{false};
    QPointF lastDragPos_;
    mutable std::vector<HoverPoint> hoverPoints_;
};

}  // namespace st::ui
