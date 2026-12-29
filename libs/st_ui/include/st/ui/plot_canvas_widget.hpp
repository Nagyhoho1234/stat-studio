#pragma once
// =============================================================================
//  st/ui/plot_canvas_widget.hpp — Interactive QPainter renderer for all PlotKinds
// =============================================================================

#include "st/engine/output.hpp"
#include "st/model/preferences.hpp"

#include <QImage>
#include <QPainterPath>
#include <QPointF>
#include <QRectF>
#include <QString>
#include <QStringList>
#include <QTimer>
#include <QWidget>

#include <array>
#include <vector>

class QLabel;
class QSlider;
class QSpinBox;
class QToolButton;

namespace st::ui {

class PlotCanvasWidget : public QWidget {
    Q_OBJECT
public:
    explicit PlotCanvasWidget(QWidget* parent = nullptr);

    void setPlotSpec(const st::engine::PlotSpec& spec);
    // The plot as shown: with the frame chosen by the user and the labels where the user has put them.
    [[nodiscard]] const st::engine::PlotSpec& plotSpec() const noexcept { return spec_; }

    void setGraphicsProfile(const st::model::GraphicsProfile& profile);
    [[nodiscard]] const st::model::GraphicsProfile& graphicsProfile() const noexcept { return profile_; }

    void setJitter(double jx, double jy);
    void resetView();

    [[nodiscard]] QImage renderToImage(int width = 960, int height = 600, double scale = 1.0) const;
    bool exportPng(const QString& filePath, int width = 1200, int height = 760,
                   double scale = 1.0) const;
    bool exportSvg(const QString& filePath, int width = 1000, int height = 640) const;

    // Plots with frames show a slider above the plot and, if wanted, playback buttons.
    [[nodiscard]] int frameCount() const noexcept { return static_cast<int>(spec_.frames.size()); }
    [[nodiscard]] int currentFrame() const noexcept { return static_cast<int>(spec_.frame); }
    void setCurrentFrame(int index);
    void play(int direction, bool loop);  // 1 = forward, -1 = backward
    void stop();
    [[nodiscard]] bool isPlaying() const { return timer_.isActive(); }

    // Outlines and labelled points of plots with shapes can be selected; the line below the plot shows their values.
    [[nodiscard]] QStringList selectedItems() const;
    void clearSelection();

    // Takes over the labels that the user has moved in an earlier version of this plot.
    void keepLabelsOf(const st::engine::PlotSpec& previous);

signals:
    void plotDoubleClicked();
    void frameChanged(int index);
    void selectionChanged(const QStringList& items);
    void pointHovered(const QString& tooltip);

protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void focusInEvent(QFocusEvent* event) override;
    void focusOutEvent(QFocusEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void hideEvent(QHideEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    struct Item {  // an outline, or a point known by its label and position
        int shape{-1};
        QString label;
        double x{0.0}, y{0.0};
        [[nodiscard]] bool valid() const { return shape >= 0 || !label.isEmpty(); }
        bool operator==(const Item&) const = default;
    };
    struct HoverPoint {
        QPointF screenPos;
        QString text;
        QPainterPath area{};  // not empty: the text belongs to this whole outline, not to a point
        Item item{};
    };
    struct LabelBox {
        std::size_t shape{0};
        QRectF box;
        QPointF anchor;
    };
    enum class Drag { None, Click, Pan, Label };

    void buildControls();
    void showFrameText();
    void markPlaying();
    void nextFrame();
    void updateReadout();
    [[nodiscard]] QRectF plotRect() const;
    [[nodiscard]] std::vector<Item> items() const;
    [[nodiscard]] QString itemText(const Item& item) const;
    void select(std::vector<Item> items);
    [[nodiscard]] const HoverPoint* hoverAt(const QPointF& pos) const;
    [[nodiscard]] int labelAt(const QPointF& pos) const;
    void moveLabel(const LabelBox& label, const QPointF& centre);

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
    void drawShapes(QPainter& p, const QRectF& bounds, double topMargin, std::vector<HoverPoint>* hoverOut) const;
    void drawTernary(QPainter& p, const QRectF& area, std::vector<HoverPoint>* hoverOut) const;

    st::engine::PlotSpec spec_;
    st::model::GraphicsProfile profile_;
    double zoom_{1.0};
    double panX_{0.0};
    double panY_{0.0};
    double jitterX_{0.0};
    double jitterY_{0.0};
    Drag drag_{Drag::None};
    bool dragMoved_{false};
    QPointF pressPos_, lastDragPos_;
    LabelBox dragLabel_;
    bool keyboardFocus_{false};
    std::vector<Item> selected_;
    QTimer timer_;
    int direction_{1};
    bool loop_{false};
    QWidget* bar_{nullptr};
    QLabel* readout_{nullptr};
    QLabel* frameText_{nullptr};
    QSlider* slider_{nullptr};
    QSpinBox* rate_{nullptr};
    std::array<QToolButton*, 3> playButtons_{};  // backward, forward, replay
    mutable std::vector<LabelBox> labelBoxes_;
    mutable QPointF pixelsPerUnit_{1.0, -1.0};
    mutable std::vector<HoverPoint> hoverPoints_;
};

}  // namespace st::ui
