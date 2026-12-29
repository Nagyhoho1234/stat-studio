#include "st/ui/plot_canvas_widget.hpp"

#include "st/io/shape_layout.hpp"

#include <QBoxLayout>
#include <QComboBox>
#include <QFont>
#include <QFontMetricsF>
#include <QIcon>
#include <QKeyEvent>
#include <QLabel>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPixmap>
#include <QSignalBlocker>
#include <QSlider>
#include <QSpinBox>
#include <QStyle>
#include <QSvgGenerator>
#include <QTextDocument>
#include <QToolButton>
#include <QToolTip>
#include <QWheelEvent>


#include <algorithm>
#include <array>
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
    if (!(range > 0.0) || !std::isfinite(range)) return 1.0;
    const double rough = range / std::max(1, targetTicks);
    const double exp10 = std::pow(10.0, std::floor(std::log10(rough)));
    if (!(exp10 > 0.0)) return range;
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
    if (v == 0.0) return QStringLiteral("0");
    if (std::abs(v) >= 1e6 || std::abs(v) < 1e-3) {
        return QString::number(v, 'g', 4);
    }
    return QString::number(v, 'g', 5);
}

// Tick label with enough digits to tell neighbouring ticks apart.
[[nodiscard]] QString fmt_tick(double v, double step) {
    if (std::abs(v) < step * 1e-6) return QStringLiteral("0");
    const double mag = std::abs(v);
    const int step10 = static_cast<int>(std::floor(std::log10(step) + 1e-9));
    if (mag < 1e6 && step >= 1e-4) return QString::number(v, 'f', std::max(0, -step10));
    const int digits = static_cast<int>(std::floor(std::log10(mag) + 1e-9)) - step10 + 1;
    return QString::number(v, 'g', std::clamp(digits, 1, 12));
}

// Calls fn(value, step) for each axis tick. The tick index is an integer and the
// number of ticks is limited, so a step below the spacing of doubles at `lo`
// cannot loop forever.
template <class F>
void for_each_tick(double lo, double hi, int target, F&& fn) {
    if (!std::isfinite(lo) || !std::isfinite(hi) || !(hi > lo)) return;
    const double step = nice_step(hi - lo, target);
    const double first = std::ceil(lo / step - 1e-9);
    double prev = std::numeric_limits<double>::quiet_NaN();
    for (int k = 0; k < 50; ++k) {
        const double v = (first + k) * step;
        if (v > hi + step * 1e-9 || v == prev) return;
        fn(v, step);
        prev = v;
    }
}

// Make [lo, hi] a usable axis range: finite, ordered and not empty. "Empty" is
// judged relative to the values, so data in the 1e-15 range keeps its shape and
// constant data at 1e17 gets room around it.
void fix_range(double& lo, double& hi) {
    if (!std::isfinite(lo) || !std::isfinite(hi) || hi < lo) { lo = 0.0; hi = 1.0; return; }
    constexpr double kLimit = 4e307;  // keeps hi - lo and the padding finite
    lo = std::clamp(lo, -kLimit, kLimit);
    hi = std::clamp(hi, -kLimit, kLimit);
    const double mag = std::max(std::abs(lo), std::abs(hi));
    if (hi - lo <= mag * 1e-12) {
        const double pad = mag > 0.0 ? mag * 0.05 : 0.5;
        lo -= pad;
        hi += pad;
    }
}

[[nodiscard]] double quantile_sorted(const std::vector<double>& v, double q) {
    const double pos = q * static_cast<double>(v.size() - 1);
    const auto i = static_cast<std::size_t>(pos);
    const double f = pos - static_cast<double>(i);
    return i + 1 < v.size() ? v[i] * (1.0 - f) + v[i + 1] * f : v[i];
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
    if (!(std::abs(span) > 0.0)) return area.center().x();
    return area.left() + (x - xMin) / span * area.width();
}

[[nodiscard]] double map_y(double y, const QRectF& area, double yMin, double yMax) {
    const double span = (yMax - yMin);
    if (!(std::abs(span) > 0.0)) return area.center().y();
    return area.bottom() - (y - yMin) / span * area.height();
}

}  // namespace

// ---- Controls of plots with frames --------------------------------------------------------------------------
namespace {

enum class MediaIcon { Stop, First, Back, Forward, Last, Replay };

QIcon media_icon(MediaIcon kind) {
    constexpr double kScale = 4.0;  // sharp on high resolution screens
    QPixmap map(static_cast<int>(18 * kScale), static_cast<int>(18 * kScale));
    map.setDevicePixelRatio(kScale);
    map.fill(Qt::transparent);
    QPainter p(&map);
    p.setRenderHint(QPainter::Antialiasing, true);
    const QColor ink("#0F172A");
    p.setPen(Qt::NoPen);
    p.setBrush(ink);
    if (kind == MediaIcon::Back || kind == MediaIcon::First) {  // mirrored
        p.translate(18.0, 0.0);
        p.scale(-1.0, 1.0);
    }
    switch (kind) {
        case MediaIcon::Stop: p.drawRect(QRectF(4, 4, 10, 10)); break;
        case MediaIcon::Back:
        case MediaIcon::Forward: p.drawPolygon(QPolygonF{{5, 3}, {15, 9}, {5, 15}}); break;
        case MediaIcon::First:
        case MediaIcon::Last:
            p.drawPolygon(QPolygonF{{3, 3}, {12, 9}, {3, 15}});
            p.drawRect(QRectF(12, 3, 2.5, 12));
            break;
        case MediaIcon::Replay:
            p.setBrush(Qt::NoBrush);
            p.setPen(QPen(ink, 2.0));
            p.drawArc(QRectF(3.5, 3.5, 11, 11), 60 * 16, -300 * 16);
            p.setPen(Qt::NoPen);
            p.setBrush(ink);
            p.drawPolygon(QPolygonF{{7, 0.5}, {13, 4}, {7.5, 8}});
            break;
    }
    p.end();
    return QIcon(map);
}

// Tooltips take text that looks like HTML for HTML, which could load pictures from anywhere.
QString plain_tip(const QString& text) {
    return Qt::mightBeRichText(text) ? QStringLiteral("<p style='white-space:pre'>%1</p>").arg(text.toHtmlEscaped()) : text;
}

// Two groups side by side, or one above the other where the plot is narrow
class FrameBar final : public QWidget {
public:
    explicit FrameBar(QWidget* parent) : QWidget(parent), groups_(new QBoxLayout(QBoxLayout::LeftToRight, this)) {
        groups_->setContentsMargins(8, 4, 8, 4);
        groups_->setSpacing(6);
        setAttribute(Qt::WA_NoMousePropagation);
        setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
    }
    QHBoxLayout* add_group(int stretch) {
        auto* row = new QHBoxLayout();
        row->setSpacing(4);
        groups_->addLayout(row, stretch);
        return row;
    }

protected:
    void resizeEvent(QResizeEvent* event) override {
        const auto wanted = width() >= 640 ? QBoxLayout::LeftToRight : QBoxLayout::TopToBottom;
        if (groups_->direction() != wanted) groups_->setDirection(wanted);
        QWidget::resizeEvent(event);
    }

private:
    QBoxLayout* groups_;
};

}  // namespace

PlotCanvasWidget::PlotCanvasWidget(QWidget* parent) : QWidget(parent) {
    auto* column = new QVBoxLayout(this);
    column->setContentsMargins(0, 0, 0, 0);
    column->setSpacing(0);
    column->addStretch(1);
    timer_.setTimerType(Qt::PreciseTimer);
    connect(&timer_, &QTimer::timeout, this, &PlotCanvasWidget::nextFrame);
    setMinimumSize(280, 200);
    setMouseTracking(true);
    setAutoFillBackground(false);
    setFocusPolicy(Qt::ClickFocus);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
}

void PlotCanvasWidget::setPlotSpec(const st::engine::PlotSpec& spec) {
    spec_ = spec;
    jitterX_ = spec.jitter_x;
    jitterY_ = spec.jitter_y;
    zoom_ = 1.0;
    panX_ = 0.0;
    panY_ = 0.0;
    if (spec_.frame >= spec_.frames.size()) spec_.frame = 0;
    drag_ = Drag::None;
    const bool had_selection = !selected_.empty();
    selected_.clear();
    buildControls();
    if (had_selection) emit selectionChanged({});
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

QImage PlotCanvasWidget::renderToImage(int width, int height, double scale) const {
    const int w = std::max(64, width);
    const int h = std::max(64, height);
    const double k = std::clamp(scale, 0.25, 8.0);
    QImage img(static_cast<int>(std::lround(w * k)), static_cast<int>(std::lround(h * k)),
               QImage::Format_ARGB32_Premultiplied);
    if (img.isNull()) return img;
    img.fill(QColor(QString::fromStdString(profile_.background_color)));
    QPainter painter(&img);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setRenderHint(QPainter::TextAntialiasing, true);
    painter.scale(k, k);
    paintScene(painter, QRectF(0.0, 0.0, w, h), nullptr);
    painter.end();
    // Set last: font sizes in points follow the image DPI while painting.
    img.setDotsPerMeterX(static_cast<int>(std::lround(96.0 * k / 0.0254)));
    img.setDotsPerMeterY(static_cast<int>(std::lround(96.0 * k / 0.0254)));
    return img;
}

bool PlotCanvasWidget::exportPng(const QString& filePath, int width, int height, double scale) const {
    const QImage img = renderToImage(width, height, scale);
    return !img.isNull() && img.save(filePath, "PNG");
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
    labelBoxes_.clear();
    const QColor bg(QString::fromStdString(profile_.background_color));
    p.fillRect(rect(), bg.isValid() ? bg : Qt::white);
    paintScene(p, plotRect(), &hoverPoints_);
    if (keyboardFocus_ && hasFocus() && readout_) {
        p.setPen(QPen(QColor("#2563EB"), 2.0));
        p.setBrush(Qt::NoBrush);
        p.drawRect(plotRect().adjusted(1.0, 1.0, -1.0, -1.0));
    }
}

QRectF PlotCanvasWidget::plotRect() const {
    QRectF r = rect();
    if (bar_) r.setTop(bar_->geometry().bottom() + 1.0);
    if (readout_) r.setBottom(readout_->geometry().top());
    return r;
}

// ---- Frames ---------------------------------------------------------------------------------------------------
void PlotCanvasWidget::buildControls() {
    stop();
    delete bar_;  // with everything on it
    delete readout_;
    bar_ = nullptr;
    readout_ = nullptr;
    slider_ = nullptr;
    frameText_ = nullptr;
    rate_ = nullptr;
    auto* column = static_cast<QVBoxLayout*>(layout());
    const bool frames = frameCount() > 1, selectable = !items().empty();
    setFocusPolicy(frames || selectable ? Qt::StrongFocus : Qt::ClickFocus);
    setAccessibleName(QString::fromStdString(spec_.title));

    if (frames) {
        const QString name = spec_.frame_name.empty() ? QStringLiteral("Slice") : QString::fromStdString(spec_.frame_name);
        auto* bar = new FrameBar(this);
        bar_ = bar;
        const auto text = [&](const QString& words) {
            auto* l = new QLabel(words, bar);
            l->setTextFormat(Qt::PlainText);
            l->setStyleSheet(QStringLiteral("border:none; background:transparent; color:#0F172A;"));
            return l;
        };
        auto* row = bar->add_group(1);
        row->addWidget(text(fontMetrics().elidedText(name, Qt::ElideRight, 120)));
        frameText_ = text({});
        int widest = 24;
        for (const auto& f : spec_.frames) widest = std::max(widest, fontMetrics().horizontalAdvance(QString::fromStdString(f.label)) + 8);
        frameText_->setFixedWidth(std::min(widest, 140));
        frameText_->setAlignment(Qt::AlignCenter);
        row->addWidget(frameText_);
        slider_ = new QSlider(Qt::Horizontal, bar);
        slider_->setRange(0, frameCount() - 1);
        slider_->setPageStep(std::max(1, frameCount() / 10));
        slider_->setValue(currentFrame());
        slider_->setAccessibleName(name);
        slider_->setStyleSheet(QStringLiteral("QSlider{border:none; background:transparent;}"));
        slider_->setMinimumWidth(80);
        slider_->installEventFilter(this);
        connect(slider_, &QSlider::valueChanged, this, [this](int k) { setCurrentFrame(k); });
        connect(slider_, &QSlider::sliderPressed, this, &PlotCanvasWidget::stop);
        row->addWidget(slider_, 1);

        if (spec_.frame_playback) {
            row = bar->add_group(0);
            const auto button = [&](MediaIcon icon, const QString& what, auto&& action) {
                auto* b = new QToolButton(bar);
                b->setIcon(media_icon(icon));
                b->setIconSize(QSize(18, 18));
                b->setToolTip(what);
                b->setAccessibleName(what);
                b->setFocusPolicy(Qt::StrongFocus);
                b->setAutoRaise(true);
                b->setStyleSheet(QStringLiteral("QToolButton{border:1px solid transparent; border-radius:4px; padding:2px; background:transparent;}"
                                                "QToolButton:hover{background:#E2E8F0;} QToolButton:focus{border-color:#2563EB;}"
                                                "QToolButton[active=\"true\"]{background:#BFDBFE;}"));
                connect(b, &QToolButton::clicked, this, action);
                row->addWidget(b);
                return b;
            };
            button(MediaIcon::Stop, QStringLiteral("Stop"), [this] { stop(); });
            button(MediaIcon::First, QStringLiteral("First"), [this] { stop(); setCurrentFrame(0); });
            playButtons_[0] = button(MediaIcon::Back, QStringLiteral("Play backward"), [this] { play(-1, false); });
            playButtons_[1] = button(MediaIcon::Forward, QStringLiteral("Play forward"), [this] { play(1, false); });
            button(MediaIcon::Last, QStringLiteral("Last"), [this] { stop(); setCurrentFrame(frameCount() - 1); });
            auto* direction = new QComboBox(bar);
            playButtons_[2] = button(MediaIcon::Replay, QStringLiteral("Replay over and over"),
                                     [this, direction] { play(direction->currentIndex() == 0 ? 1 : -1, true); });
            direction->addItems({QStringLiteral("Up"), QStringLiteral("Down")});
            direction->setAccessibleName(QStringLiteral("Replay direction"));
            direction->setToolTip(QStringLiteral("Replay direction"));
            direction->installEventFilter(this);
            row->addWidget(direction);
            row->addSpacing(4);
            row->addWidget(text(QStringLiteral("Frames/s")));
            rate_ = new QSpinBox(bar);
            rate_->setRange(1, 30);
            rate_->setValue(5);
            rate_->setAccessibleName(QStringLiteral("Frames per second"));
            rate_->setToolTip(QStringLiteral("Frames per second"));
            rate_->installEventFilter(this);
            connect(rate_, &QSpinBox::valueChanged, this, [this](int fps) { timer_.setInterval(1000 / fps); });
            timer_.setInterval(1000 / rate_->value());
            row->addWidget(rate_);
            row->addStretch(1);
        }
        column->insertWidget(0, bar);
        bar->show();
        showFrameText();
    }
    if (selectable) {
        readout_ = new QLabel(this);
        readout_->setTextFormat(Qt::PlainText);
        readout_->setAttribute(Qt::WA_NoMousePropagation);
        readout_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Fixed);
        readout_->setStyleSheet(QStringLiteral("QLabel{border:none; background:transparent; color:#0F172A; padding:2px 8px 4px 8px;}"));
        column->addWidget(readout_);
        readout_->show();
    }
    updateReadout();
}

bool PlotCanvasWidget::eventFilter(QObject* watched, QEvent* event) {
    // As for the plot itself, the wheel scrolls the page around it until the control has been clicked.
    if (event->type() == QEvent::Wheel) {
        if (const auto* w = qobject_cast<QWidget*>(watched); w && !w->hasFocus()) {
            event->ignore();
            return true;
        }
    }
    return QWidget::eventFilter(watched, event);
}

void PlotCanvasWidget::showFrameText() {
    if (!slider_) return;
    const QString label = QString::fromStdString(spec_.frames[spec_.frame].label);
    frameText_->setText(fontMetrics().elidedText(label, Qt::ElideRight, frameText_->width()));
    slider_->setAccessibleDescription(QStringLiteral("%1 (%2 of %3)").arg(label).arg(currentFrame() + 1).arg(frameCount()));
}

void PlotCanvasWidget::setCurrentFrame(int index) {
    if (frameCount() == 0) return;
    const auto k = static_cast<std::size_t>(std::clamp(index, 0, frameCount() - 1));
    if (k == spec_.frame) return;
    spec_.frame = k;
    const auto& f = spec_.frames[k];
    spec_.subtitle = f.subtitle;
    for (std::size_t i = 0; i < spec_.shapes.size(); ++i) {
        auto& s = spec_.shapes[i];
        if (i < f.fills.size()) s.fill = f.fills[i];
        if (i < f.names.size()) s.name = f.names[i];
        if (i < f.labels.size()) s.label = f.labels[i];
    }
    if (!f.series.empty()) spec_.series = f.series;
    if (!f.legend.empty()) spec_.legend = f.legend;
    if (!f.annotations.empty()) spec_.annotations = f.annotations;
    if (slider_) {
        const QSignalBlocker quiet(slider_);
        slider_->setValue(static_cast<int>(k));
    }
    showFrameText();
    updateReadout();
    update();
    emit frameChanged(static_cast<int>(k));
}

void PlotCanvasWidget::play(int direction, bool loop) {
    if (frameCount() < 2) return;
    direction_ = direction < 0 ? -1 : 1;
    loop_ = loop;
    const int start = direction_ > 0 ? 0 : frameCount() - 1, end = frameCount() - 1 - start;
    if (currentFrame() == end) setCurrentFrame(start);
    timer_.start();
    markPlaying();
}

void PlotCanvasWidget::stop() {
    timer_.stop();
    markPlaying();
}

void PlotCanvasWidget::markPlaying() {
    if (!rate_) return;  // no playback buttons
    const int active = !timer_.isActive() ? -1 : loop_ ? 2 : direction_ > 0 ? 1 : 0;
    for (int k = 0; k < 3; ++k) {
        auto* b = playButtons_[static_cast<std::size_t>(k)];
        b->setProperty("active", k == active);
        b->style()->unpolish(b);
        b->style()->polish(b);
    }
}

void PlotCanvasWidget::nextFrame() {
    int k = currentFrame() + direction_;
    if (k < 0 || k >= frameCount()) {
        if (!loop_) {
            stop();
            return;
        }
        k = direction_ > 0 ? 0 : frameCount() - 1;
    }
    setCurrentFrame(k);
}

void PlotCanvasWidget::hideEvent(QHideEvent* event) {
    stop();
    QWidget::hideEvent(event);
}

// ---- Selection ------------------------------------------------------------------------------------------------
// Everything that can be selected: labelled points first, then named outlines, each in alphabetical order.
std::vector<PlotCanvasWidget::Item> PlotCanvasWidget::items() const {
    std::vector<Item> points, outlines;
    if (spec_.shapes.empty()) return points;
    for (const auto& s : spec_.series) {
        if (!s.show_markers) continue;
        for (std::size_t i = 0; i < std::min({s.x.size(), s.y.size(), s.labels.size()}); ++i) {
            if (!s.labels[i].empty() && is_finite_d(s.x[i]) && is_finite_d(s.y[i])) points.push_back({-1, QString::fromStdString(s.labels[i]), s.x[i], s.y[i]});
        }
    }
    for (std::size_t i = 0; i < spec_.shapes.size(); ++i) {
        const auto& s = spec_.shapes[i];
        if (!s.name.empty() && !s.rings.empty()) outlines.push_back({static_cast<int>(i), QString::fromStdString(s.name), 0.0, 0.0});
    }
    for (auto* list : {&points, &outlines}) {
        std::stable_sort(list->begin(), list->end(), [](const Item& a, const Item& b) { return a.label.compare(b.label, Qt::CaseInsensitive) < 0; });
    }
    points.insert(points.end(), outlines.begin(), outlines.end());
    return points;
}

// Name and current value. The value changes with the frame.
QString PlotCanvasWidget::itemText(const Item& item) const {
    if (item.shape >= 0) return QString::fromStdString(spec_.shapes[static_cast<std::size_t>(item.shape)].name);
    for (const auto& s : spec_.series) {
        for (std::size_t i = 0; i < std::min({s.x.size(), s.y.size(), s.labels.size()}); ++i) {
            if (s.x[i] == item.x && s.y[i] == item.y && QString::fromStdString(s.labels[i]) == item.label) {
                return i < s.z.size() ? QStringLiteral("%1: %2").arg(item.label, fmt_num(s.z[i])) : item.label;
            }
        }
    }
    return item.label + QStringLiteral(": no data");
}

QStringList PlotCanvasWidget::selectedItems() const {
    QStringList out;
    for (const auto& i : selected_) out << itemText(i);
    return out;
}

void PlotCanvasWidget::clearSelection() { select({}); }

void PlotCanvasWidget::select(std::vector<Item> items) {
    if (items == selected_) return;
    selected_ = std::move(items);
    updateReadout();
    update();
    emit selectionChanged(selectedItems());
}

void PlotCanvasWidget::updateReadout() {
    if (!readout_) return;
    QString text = selectedItems().join(QStringLiteral(";  "));
    if (text.isEmpty()) {
        text = QStringLiteral("Click an item or use the arrow keys to see its value. Ctrl+click selects several.");
        if (std::any_of(spec_.shapes.begin(), spec_.shapes.end(), [](const auto& s) { return !s.label.empty(); })) {
            text += QStringLiteral(" Drag a label to move it, or press Alt and an arrow key.");
        }
    } else if (frameCount() > 1 && !spec_.subtitle.empty() && spec_.frame_playback) {
        text = QStringLiteral("%1  (%2)").arg(text, QString::fromStdString(spec_.subtitle));
    }
    setAccessibleDescription(text);
    readout_->setToolTip(plain_tip(text));
    readout_->setText(readout_->fontMetrics().elidedText(text, Qt::ElideRight, std::max(40, width() - 18)));
}

void PlotCanvasWidget::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    updateReadout();
}

const PlotCanvasWidget::HoverPoint* PlotCanvasWidget::hoverAt(const QPointF& pos) const {
    double bestDist = 14.0;
    const HoverPoint* best = nullptr;
    for (const auto& hp : hoverPoints_) {
        if (!hp.area.isEmpty()) continue;
        const double d = std::hypot(hp.screenPos.x() - pos.x(), hp.screenPos.y() - pos.y());
        if (d < bestDist) {
            bestDist = d;
            best = &hp;
        }
    }
    if (!best) {
        for (const auto& hp : hoverPoints_) if (hp.area.contains(pos)) best = &hp;
    }
    return best;
}

// ---- Labels ---------------------------------------------------------------------------------------------------
int PlotCanvasWidget::labelAt(const QPointF& pos) const {
    for (std::size_t i = labelBoxes_.size(); i-- > 0;) if (labelBoxes_[i].box.contains(pos)) return static_cast<int>(i);
    return -1;
}

void PlotCanvasWidget::moveLabel(const LabelBox& label, const QPointF& centre) {
    auto& s = spec_.shapes[label.shape];
    const QRectF page = plotRect();
    const QPointF to(std::clamp(centre.x(), page.left(), page.right()), std::clamp(centre.y(), page.top(), page.bottom()));
    s.label_dx = (to.x() - label.anchor.x()) / pixelsPerUnit_.x();
    s.label_dy = (to.y() - label.anchor.y()) / pixelsPerUnit_.y();
    if (s.label_dx == 0.0 && s.label_dy == 0.0) s.label_dx = 0.001 / pixelsPerUnit_.x();  // 0 would mean "not moved"
    update();
}

void PlotCanvasWidget::keepLabelsOf(const st::engine::PlotSpec& previous) {
    // Labels are the same when they belong to the same place, whatever their order.
    for (const auto& old : previous.shapes) {
        if (old.label_dx == 0.0 && old.label_dy == 0.0) continue;
        for (auto& s : spec_.shapes) {
            if (s.label_x != old.label_x || s.label_y != old.label_y || s.rings.empty() != old.rings.empty()) continue;
            s.label_dx = old.label_dx;
            s.label_dy = old.label_dy;
        }
    }
    update();
}

void PlotCanvasWidget::mousePressEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton) {
        pressPos_ = lastDragPos_ = event->position();
        keyboardFocus_ = false;
        const int label = labelAt(pressPos_);
        drag_ = label >= 0 ? Drag::Label : Drag::Click;
        if (label >= 0) dragLabel_ = labelBoxes_[static_cast<std::size_t>(label)];
        update();
    }
    QWidget::mousePressEvent(event);
}

void PlotCanvasWidget::mouseMoveEvent(QMouseEvent* event) {
    const QPointF pos = event->position();
    if (drag_ != Drag::None) {
        const bool far = (pos - pressPos_).manhattanLength() > 3.0;
        if (drag_ == Drag::Label) {
            if (far) dragMoved_ = true;
            if (dragMoved_) {
                setCursor(Qt::ClosedHandCursor);
                moveLabel(dragLabel_, dragLabel_.box.center() + pos - pressPos_);
            }
            return;
        }
        if (drag_ == Drag::Click && !far) return;
        if (drag_ == Drag::Click) setCursor(Qt::ClosedHandCursor);
        drag_ = Drag::Pan;
        const QPointF delta = pos - lastDragPos_;
        lastDragPos_ = pos;
        const double w = std::max(1.0, static_cast<double>(width()) - 110.0);
        const double h = std::max(1.0, static_cast<double>(height()) - 90.0);
        panX_ -= (delta.x() / w) / zoom_;
        panY_ += (delta.y() / h) / zoom_;
        update();
        return;
    }

    const HoverPoint* best = hoverAt(pos);
    if (readout_) {
        if (labelAt(pos) >= 0) setCursor(Qt::OpenHandCursor);
        else if (best && best->item.valid()) setCursor(Qt::PointingHandCursor);
        else unsetCursor();
    }
    if (best) {
        QToolTip::showText(event->globalPosition().toPoint(), plain_tip(best->text), this);
        emit pointHovered(best->text);
    } else {
        QToolTip::hideText();
    }
    QWidget::mouseMoveEvent(event);
}

void PlotCanvasWidget::mouseReleaseEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton && drag_ != Drag::None) {
        if (readout_ && (drag_ == Drag::Click || (drag_ == Drag::Label && !dragMoved_))) {
            Item item;
            if (const HoverPoint* at = hoverAt(event->position())) item = at->item;
            if (const auto& s = spec_.shapes[dragLabel_.shape < spec_.shapes.size() ? dragLabel_.shape : 0];
                drag_ == Drag::Label && !s.rings.empty() && !s.name.empty()) item = {static_cast<int>(dragLabel_.shape), {}, 0.0, 0.0};
            std::vector<Item> chosen;
            if (event->modifiers() & Qt::ControlModifier) {
                chosen = selected_;
                if (const auto it = std::find(chosen.begin(), chosen.end(), item); it != chosen.end()) chosen.erase(it);
                else if (item.valid()) chosen.push_back(item);
            } else if (item.valid()) {
                chosen.push_back(item);
            }
            select(std::move(chosen));
        }
        drag_ = Drag::None;
        dragMoved_ = false;
        unsetCursor();
    }
    QWidget::mouseReleaseEvent(event);
}

void PlotCanvasWidget::focusInEvent(QFocusEvent* event) {
    keyboardFocus_ = event->reason() == Qt::TabFocusReason || event->reason() == Qt::BacktabFocusReason;
    QWidget::focusInEvent(event);
    update();
}

void PlotCanvasWidget::focusOutEvent(QFocusEvent* event) {
    QWidget::focusOutEvent(event);
    update();
}

// Arrow keys and first letters select items; with Alt the arrows move the label of the selected one and Backspace puts
// it back. Page Up/Down, Home and End change the frame, the space bar starts and stops playback.
void PlotCanvasWidget::keyPressEvent(QKeyEvent* event) {
    const int key = event->key();
    const auto mods = event->modifiers() & ~Qt::KeypadModifier;
    const QPointF step = key == Qt::Key_Left    ? QPointF(-1, 0)
                         : key == Qt::Key_Right ? QPointF(1, 0)
                         : key == Qt::Key_Up    ? QPointF(0, -1)
                         : key == Qt::Key_Down  ? QPointF(0, 1)
                                                : QPointF();
    const bool arrow = !step.isNull();
    if (frameCount() > 1 && mods == Qt::NoModifier) {
        const auto go = [&](int k) {
            stop();
            setCurrentFrame(k);
        };
        if (key == Qt::Key_PageUp) return go(currentFrame() - 1);
        if (key == Qt::Key_PageDown) return go(currentFrame() + 1);
        if (key == Qt::Key_Home) return go(0);
        if (key == Qt::Key_End) return go(frameCount() - 1);
        if (key == Qt::Key_Space && spec_.frame_playback) {
            if (isPlaying()) stop();
            else play(1, false);
            return;
        }
    }
    if (readout_) {
        if (((arrow && mods == Qt::AltModifier) || (key == Qt::Key_Backspace && mods == Qt::NoModifier)) && !selected_.empty()) {
            const Item& item = selected_.back();
            const auto own = std::find_if(labelBoxes_.begin(), labelBoxes_.end(), [&](const LabelBox& l) {
                const auto& s = spec_.shapes[l.shape];
                return item.shape >= 0 ? static_cast<int>(l.shape) == item.shape : s.rings.empty() && s.label_x == item.x && s.label_y == item.y;
            });
            if (own != labelBoxes_.end()) {
                auto& s = spec_.shapes[own->shape];
                if (arrow) {
                    own->box.translate(4.0 * step);  // several key presses may come before the next repaint
                    moveLabel(*own, own->box.center());
                } else {
                    s.label_dx = s.label_dy = 0.0;
                    update();
                }
            }
            return;
        }
        const QString typed = event->text();
        const bool letter = typed.size() == 1 && typed[0].isLetterOrNumber() && !(mods & ~Qt::ShiftModifier);
        if ((arrow && mods == Qt::NoModifier) || letter) {
            keyboardFocus_ = true;
            const auto all = items();
            const auto n = static_cast<std::ptrdiff_t>(all.size());
            if (n == 0) return;
            std::ptrdiff_t at = -1;
            if (!selected_.empty()) {
                at = std::distance(all.begin(), std::find_if(all.begin(), all.end(), [&](const Item& i) {
                                       return i.shape >= 0 ? i.shape == selected_.back().shape : i == selected_.back();
                                   }));
                if (at == n) at = -1;
            }
            const bool back = step.x() < 0 || step.y() < 0;
            if (!letter) {
                at = back ? (at <= 0 ? n - 1 : at - 1) : (at + 1) % n;
            } else {
                std::ptrdiff_t k = 1;
                while (k <= n && !all[static_cast<std::size_t>((at + k + n) % n)].label.startsWith(typed, Qt::CaseInsensitive)) ++k;
                if (k > n) return;
                at = (at + k + n) % n;
            }
            Item item = all[static_cast<std::size_t>(at)];
            if (item.shape >= 0) item.label.clear();  // the name changes with the frame
            select({item});
            return;
        }
        if (key == Qt::Key_Escape && !selected_.empty()) {
            clearSelection();
            return;
        }
    }
    QWidget::keyPressEvent(event);
}

void PlotCanvasWidget::mouseDoubleClickEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton) {
        resetView();
        emit plotDoubleClicked();
    }
    QWidget::mouseDoubleClickEvent(event);
}

void PlotCanvasWidget::wheelEvent(QWheelEvent* event) {
    // Inside a scroll area the wheel scrolls the page until the plot was clicked.
    if (!hasFocus() && !(event->modifiers() & Qt::ControlModifier)) {
        event->ignore();
        return;
    }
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

    fix_range(xMin, xMax);
    fix_range(yMin, yMax);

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

    if (!spec_.shapes.empty()) {
        drawShapes(p, bounds, topMargin, hoverOut);
        return;
    }

    const bool hasLegend = profile_.show_legend && spec_.show_legend && spec_.series.size() > 1;
    const double rightMargin = hasLegend ? 132.0 :
        ((spec_.kind == st::engine::PlotKind::Heatmap ||
          spec_.kind == st::engine::PlotKind::Contour) ? 74.0 :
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
    const bool hasSeries = std::any_of(spec_.series.begin(), spec_.series.end(), [](const auto& ser) {
        return !ser.y.empty() || !ser.lower.empty();
    });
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
            drawHeatmapOrContour(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Surface3D:
            drawSurface(p, area, hoverOut);
            break;
        case st::engine::PlotKind::MultiPanel:
            drawMultiPanel(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Diagram:
            drawDiagram(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Pie:
            drawPie(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Polar:
            drawPolar(p, area, hoverOut);
            break;
        case st::engine::PlotKind::Radar:
            drawRadar(p, area, hoverOut);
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

    if (hasLegend && spec_.kind != st::engine::PlotKind::Pie &&
        spec_.kind != st::engine::PlotKind::MultiPanel) {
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
    p.setFont(labelFont);
    for_each_tick(yMin, yMax, 6, [&](double yv, double step) {
        const double sy = map_y(yv, area, yMin, yMax);
        if (sy < area.top() - 1.0 || sy > area.bottom() + 1.0) return;
        if (profile_.show_grid_y) {
            p.setPen(QPen(gridCol, 1.0));
            p.drawLine(QPointF(area.left(), sy), QPointF(area.right(), sy));
        }
        p.setPen(axisCol);
        p.drawLine(QPointF(area.left() - 4.0, sy), QPointF(area.left(), sy));
        p.setPen(textCol);
        p.drawText(QRectF(area.left() - 62.0, sy - 9.0, 54.0, 18.0),
                   Qt::AlignRight | Qt::AlignVCenter, fmt_tick(yv, step));
    });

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
        for_each_tick(xMin, xMax, 7, [&](double xv, double step) {
            const double sx = map_x(xv, area, xMin, xMax);
            if (sx < area.left() - 1.0 || sx > area.right() + 1.0) return;
            if (profile_.show_grid_x) {
                p.setPen(QPen(gridCol, 1.0));
                p.drawLine(QPointF(sx, area.top()), QPointF(sx, area.bottom()));
            }
            p.setPen(axisCol);
            p.drawLine(QPointF(sx, area.bottom()), QPointF(sx, area.bottom() + 4.0));
            p.setPen(textCol);
            p.drawText(QRectF(sx - 34.0, area.bottom() + 5.0, 68.0, 18.0),
                       Qt::AlignHCenter | Qt::AlignTop, fmt_tick(xv, step));
        });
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
    const QFontMetricsF metrics(lf, p.device());
    std::vector<QRectF> texts;  // labels of vertical lines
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
                    const QString label = QString::fromStdString(rl.label);
                    const double width = metrics.horizontalAdvance(label), row = metrics.height();
                    const double left = std::max(area.left(), std::min(sx + 4.0, area.right() - width));
                    // One line lower as long as it would cover another label
                    QRectF box(left, area.top() + 12.0 - metrics.ascent(), width, row - 1.0);
                    while (std::any_of(texts.begin(), texts.end(), [&](const auto& t) { return t.intersects(box.adjusted(-4.0, 0.0, 4.0, 0.0)); })) box.translate(0.0, row);
                    texts.push_back(box);
                    p.drawText(QPointF(left, box.top() + metrics.ascent()), label);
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
        if (spec_.kind == st::engine::PlotKind::Diagram && !s.show_markers && !s.show_line) continue;  // captions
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

        // Confidence band / error bars
        const bool band = s.lower.size() == n && s.upper.size() == n &&
                          (spec_.kind == st::engine::PlotKind::Line || spec_.kind == st::engine::PlotKind::ProbabilityPlot ||
                           spec_.kind == st::engine::PlotKind::QuantilePlot);
        const auto bar = [&](std::size_t i) {
            const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
            if (!is_finite_d(xv) || !is_finite_d(s.lower[i]) || !is_finite_d(s.upper[i])) return;
            const double sx = map_x(xv, area, xMin, xMax);
            const double syLo = map_y(s.lower[i], area, yMin, yMax);
            const double syHi = map_y(s.upper[i], area, yMin, yMax);
            p.setPen(QPen(c, 1.2));
            p.drawLine(QPointF(sx, syLo), QPointF(sx, syHi));
            p.drawLine(QPointF(sx - 4.0, syLo), QPointF(sx + 4.0, syLo));
            p.drawLine(QPointF(sx - 4.0, syHi), QPointF(sx + 4.0, syHi));
        };
        if (band) {  // in pieces between missing limits
            QPolygonF high, low;
            const auto finish = [&](std::size_t next) {
                if (high.size() == 1) {
                    bar(next - 1);  // a single point has no area
                } else if (high.size() > 1) {
                    std::reverse(low.begin(), low.end());
                    high += low;
                    QColor shade = c;
                    shade.setAlphaF(0.12F);
                    p.setPen(Qt::NoPen);
                    p.setBrush(shade);
                    p.drawPolygon(high);
                }
                high.clear();
                low.clear();
            };
            for (std::size_t i = 0; i < n; ++i) {
                const double xv = (i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1);
                if (!is_finite_d(xv) || !is_finite_d(s.lower[i]) || !is_finite_d(s.upper[i])) {
                    finish(i);
                    continue;
                }
                const double sx = map_x(xv, area, xMin, xMax);
                high << QPointF(sx, map_y(s.upper[i], area, yMin, yMax));
                low << QPointF(sx, map_y(s.lower[i], area, yMin, yMax));
            }
            finish(n);
        } else if (s.lower.size() == n && s.upper.size() == n) {
            for (std::size_t i = 0; i < n; ++i) bar(i);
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

    const std::size_t nSeries = spec_.series.size();
    // Diverging charts place their stacked bars themselves, from lower to upper.
    const auto has_ends = [](const st::engine::PlotSeries& s) {
        return s.lower.size() == s.y.size() && s.upper.size() == s.y.size();
    };
    const auto is_overlay = [&](std::size_t si) { return si > 0 && spec_.series[si].show_line; };

    // Value range, with stacked series added up per category (negative values stack downwards).
    double yMin = 0.0, yMax = 0.0;
    std::size_t nSlots = 0;       // side-by-side bars per category
    bool stackSlot = false;       // one of them holds the stack
    std::vector<double> pos(n, 0.0), neg(n, 0.0);
    for (std::size_t si = 0; si < nSeries; ++si) {
        const auto& s = spec_.series[si];
        const bool stacked = !isHist && !is_overlay(si) && s.stacked;
        if (!is_overlay(si) && !(stacked && stackSlot)) ++nSlots;
        stackSlot = stackSlot || stacked;
        for (std::size_t i = 0; i < s.y.size(); ++i) {
            double v = s.y[i];
            if (!is_finite_d(v)) continue;
            if (stacked && has_ends(s)) {
                if (!is_finite_d(s.lower[i]) || !is_finite_d(s.upper[i])) continue;
                yMin = std::min({yMin, s.lower[i], s.upper[i]});
                yMax = std::max({yMax, s.lower[i], s.upper[i]});
                continue;
            }
            if (stacked && i < n) v = (v >= 0.0 ? pos[i] : neg[i]) += v;
            yMin = std::min(yMin, v);
            yMax = std::max(yMax, v);
        }
    }
    for (const auto& rl : spec_.ref_lines) {
        if (rl.horizontal && is_finite_d(rl.value)) {
            yMin = std::min(yMin, rl.value);
            yMax = std::max(yMax, rl.value);
        }
    }
    if (spec_.has_y_bounds && spec_.y_max > spec_.y_min) { yMin = spec_.y_min; yMax = spec_.y_max; }
    if (yMax <= yMin) yMax = yMin + 1.0;
    fix_range(yMin, yMax);
    const double yPad = (yMax - yMin) * 0.08;
    yMax += yPad;
    if (yMin < 0.0 && !spec_.has_y_bounds) yMin -= yPad;

    // Bars sit at their category index. Histogram bars sit at their x value, and
    // the axis also covers reference lines (specification limits) and overlay curves.
    double xMin = 0.0, xMax = static_cast<double>(n);
    double binW = 1.0;
    if (isHist) {
        std::vector<double> centres;
        for (double xv : s0.x) if (is_finite_d(xv)) centres.push_back(xv);
        std::sort(centres.begin(), centres.end());
        if (!centres.empty()) {
            double gap = std::numeric_limits<double>::infinity();
            for (std::size_t i = 1; i < centres.size(); ++i) {
                if (centres[i] > centres[i - 1]) gap = std::min(gap, centres[i] - centres[i - 1]);
            }
            binW = std::isfinite(gap) ? gap : (centres[0] != 0.0 ? std::abs(centres[0]) * 0.1 : 1.0);
            xMin = centres.front() - binW * 0.5;
            xMax = centres.back() + binW * 0.5;
        }
        const auto include = [&](double v) {
            if (is_finite_d(v)) { xMin = std::min(xMin, v); xMax = std::max(xMax, v); }
        };
        for (std::size_t si = 1; si < nSeries; ++si) {
            for (double xv : spec_.series[si].x) include(xv);
        }
        const double barsMin = xMin, barsMax = xMax;
        for (const auto& rl : spec_.ref_lines) if (!rl.horizontal) include(rl.value);
        const double xPad = (xMax - xMin) * 0.03;  // keep a limit off the frame
        if (xMin < barsMin) xMin -= xPad;
        if (xMax > barsMax) xMax += xPad;
        if (spec_.has_x_bounds && spec_.x_max > spec_.x_min) { xMin = spec_.x_min; xMax = spec_.x_max; }
        fix_range(xMin, xMax);
    }

    drawAxesAndGrid(p, area, xMin, xMax, yMin, yMax, !isHist, cats);

    p.save();
    p.setClipRect(area);
    const double sy0 = map_y(0.0, area, yMin, yMax);
    const double groupW = area.width() / static_cast<double>(n);
    const double barW = isHist ? binW / (xMax - xMin) * area.width() * 0.96
                               : groupW * 0.78 / static_cast<double>(std::max<std::size_t>(1, nSlots));

    std::fill(pos.begin(), pos.end(), 0.0);
    std::fill(neg.begin(), neg.end(), 0.0);
    std::size_t nextSlot = 0;
    std::size_t stackAt = nSlots;  // slot of the stack, once assigned
    for (std::size_t si = 0; si < nSeries; ++si) {
        const auto& s = spec_.series[si];
        QColor c = seriesColor(si, s);
        if (is_overlay(si)) {
            // Overlay density / normal curve (histogram) or line over the categories
            QPainterPath path;
            bool started = false;
            for (std::size_t i = 0; i < s.y.size(); ++i) {
                const double xv = isHist && i < s.x.size() ? s.x[i] : static_cast<double>(i) + 0.5;
                if (!is_finite_d(xv) || !is_finite_d(s.y[i])) { started = false; continue; }
                const double sx = map_x(xv, area, xMin, xMax);
                const double sy = map_y(s.y[i], area, yMin, yMax);
                if (!started) { path.moveTo(sx, sy); started = true; }
                else { path.lineTo(sx, sy); }
            }
            p.setPen(QPen(c, 2.0, parse_pen_style(s.line_style)));
            p.setBrush(Qt::NoBrush);
            p.drawPath(path);
            continue;
        }
        const bool stacked = !isHist && s.stacked;
        std::size_t slot = 0;
        if (stacked) {
            if (stackAt == nSlots) stackAt = nextSlot++;
            slot = stackAt;
        } else {
            slot = nextSlot++;
        }
        QColor fill = c;
        if (isHist) fill.setAlpha(185);
        p.setPen(QPen(c.darker(125), 0.9));
        p.setBrush(fill);
        for (std::size_t i = 0; i < s.y.size(); ++i) {
            const double v = s.y[i];
            if (!is_finite_d(v)) continue;
            double from = 0.0;
            double to = v;
            if (stacked && has_ends(s)) {
                from = s.lower[i];
                to = s.upper[i];
                if (!is_finite_d(from) || !is_finite_d(to)) continue;
            } else if (stacked && i < n) {
                double& acc = v >= 0.0 ? pos[i] : neg[i];
                from = acc;
                to = acc += v;
            }
            const double syFrom = stacked ? map_y(from, area, yMin, yMax) : sy0;
            const double sy = map_y(to, area, yMin, yMax);
            const double sx = isHist
                ? map_x(i < s.x.size() ? s.x[i] : static_cast<double>(i), area, xMin, xMax) - barW * 0.5
                : area.left() + static_cast<double>(i) * groupW + groupW * 0.11 + static_cast<double>(slot) * barW;
            const QRectF r(sx, std::min(sy, syFrom), std::max(2.0, barW), std::abs(syFrom - sy));
            p.drawRect(r);
            if (hoverOut) {
                QString lbl = (i < cats.size()) ? cats[i] : fmt_num((i < s.x.size()) ? s.x[i] : static_cast<double>(i + 1));
                if (nSeries > 1 && !s.name.empty()) lbl += QStringLiteral(", ") + QString::fromStdString(s.name);
                hoverOut->push_back({r.center(), QStringLiteral("%1: %2").arg(lbl, fmt_num(v))});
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
    using st::engine::PlotKind;
    struct Box {
        double lo{0}, q1{0}, med{0}, q3{0}, hi{0};
        std::vector<double> outliers;
        std::vector<double> at, width;  // violin outline: value and density
        QString name;
        QColor color;
        double x{0};  // position given by the procedure, matches overlay series
    };
    std::vector<Box> boxes;
    double yMin = std::numeric_limits<double>::infinity();
    double yMax = -std::numeric_limits<double>::infinity();
    const auto include = [&](double v) {
        if (is_finite_d(v)) { yMin = std::min(yMin, v); yMax = std::max(yMax, v); }
    };

    const auto is_box_kind = [](PlotKind k) { return k == PlotKind::BoxWhisker || k == PlotKind::Violin; };
    const bool typed = std::any_of(spec_.series.begin(), spec_.series.end(),
                                   [&](const auto& s) { return is_box_kind(s.kind); });
    double maxDensity = 0.0;

    for (std::size_t si = 0; si < spec_.series.size(); ++si) {
        const auto& s = spec_.series[si];
        if (typed && !is_box_kind(s.kind)) {  // e.g. group means drawn over the boxes
            for (double v : s.y) include(v);
            continue;
        }
        const QColor color = seriesColor(si, s);
        const QString name = s.name.empty() ? QStringLiteral("G%1").arg(si + 1) : QString::fromStdString(s.name);
        const std::size_t m = s.lower.size();
        const bool summary = m > 0 && s.upper.size() == m && s.extra.size() >= m;

        if (summary) {
            // One box per entry: lower = Q1, upper = Q3, extra = median. Whiskers are
            // size/z per entry, or extra[1..2] when there is a single box.
            for (std::size_t i = 0; i < m; ++i) {
                Box b;
                b.q1 = s.lower[i];
                b.q3 = s.upper[i];
                b.med = s.extra[i];
                if (!is_finite_d(b.q1) || !is_finite_d(b.q3) || !is_finite_d(b.med)) continue;
                b.lo = b.q1;
                b.hi = b.q3;
                if (m == 1 && s.extra.size() >= 3) {
                    b.lo = s.extra[1];
                    b.hi = s.extra[2];
                } else if (s.size.size() == m && s.z.size() == m) {
                    b.lo = s.size[i];
                    b.hi = s.z[i];
                }
                if (!is_finite_d(b.lo)) b.lo = b.q1;
                if (!is_finite_d(b.hi)) b.hi = b.q3;
                b.lo = std::min(b.lo, b.q1);
                b.hi = std::max(b.hi, b.q3);
                b.name = (i < s.labels.size() && !s.labels[i].empty()) ? QString::fromStdString(s.labels[i])
                       : (m == 1 ? name : QStringLiteral("G%1").arg(i + 1));
                b.color = color;
                b.x = (s.x.size() == m) ? s.x[i] : static_cast<double>(boxes.size() + 1);
                boxes.push_back(std::move(b));
            }
        } else {
            std::vector<double> vals;
            for (double v : s.y) if (is_finite_d(v)) vals.push_back(v);
            if (vals.empty()) continue;
            std::sort(vals.begin(), vals.end());
            Box b;
            b.q1 = quantile_sorted(vals, 0.25);
            b.med = quantile_sorted(vals, 0.50);
            b.q3 = quantile_sorted(vals, 0.75);
            const double iqr = b.q3 - b.q1;
            b.lo = b.q1;
            b.hi = b.q3;
            for (double v : vals) {
                if (v < b.q1 - 1.5 * iqr || v > b.q3 + 1.5 * iqr) b.outliers.push_back(v);
                else { b.lo = std::min(b.lo, v); b.hi = std::max(b.hi, v); }
            }
            b.name = name;
            b.color = color;
            b.x = static_cast<double>(boxes.size() + 1);
            boxes.push_back(std::move(b));
        }

        // The density trace of a violin: x = value, y = density.
        if (spec_.kind == PlotKind::Violin && m == 1 && !boxes.empty() &&
            s.x.size() == s.y.size() && s.x.size() > 2) {
            auto& b = boxes.back();
            for (std::size_t i = 0; i < s.x.size(); ++i) {
                if (!is_finite_d(s.x[i]) || !is_finite_d(s.y[i])) continue;
                b.at.push_back(s.x[i]);
                b.width.push_back(std::max(0.0, s.y[i]));
                maxDensity = std::max(maxDensity, s.y[i]);
                include(s.x[i]);
            }
        }
    }
    if (boxes.empty()) return;

    std::vector<QString> cats;
    for (const auto& b : boxes) {
        cats.push_back(b.name);
        include(b.lo);
        include(b.hi);
        for (double ov : b.outliers) include(ov);
    }
    for (const auto& rl : spec_.ref_lines) if (rl.horizontal) include(rl.value);
    fix_range(yMin, yMax);
    const double pad = (yMax - yMin) * 0.08;
    yMin -= pad;
    yMax += pad;
    if (spec_.has_y_bounds && spec_.y_max > spec_.y_min) { yMin = spec_.y_min; yMax = spec_.y_max; }

    const double nBoxes = static_cast<double>(boxes.size());
    drawAxesAndGrid(p, area, 0.0, nBoxes, yMin, yMax, true, cats);
    p.save();
    p.setClipRect(area);

    const double slotW = area.width() / nBoxes;
    const double boxW = std::min(56.0, slotW * 0.5);

    for (std::size_t i = 0; i < boxes.size(); ++i) {
        const auto& b = boxes[i];
        const QColor c = b.color;
        const double cx = area.left() + (static_cast<double>(i) + 0.5) * slotW;
        const auto sy = [&](double v) { return map_y(v, area, yMin, yMax); };
        const bool violin = !b.at.empty() && maxDensity > 0.0;

        if (violin) {
            const double half = std::min(110.0, slotW * 0.42);
            QPolygonF outline;
            for (std::size_t k = 0; k < b.at.size(); ++k) {
                outline.push_back(QPointF(cx + half * b.width[k] / maxDensity, sy(b.at[k])));
            }
            for (std::size_t k = b.at.size(); k-- > 0;) {
                outline.push_back(QPointF(cx - half * b.width[k] / maxDensity, sy(b.at[k])));
            }
            QColor vc = c;
            vc.setAlpha(110);
            p.setBrush(vc);
            p.setPen(QPen(c.darker(120), 1.4));
            p.drawPolygon(outline);
        }

        // Whiskers
        p.setPen(QPen(c.darker(130), 1.4));
        if (b.lo < b.q1) {
            p.drawLine(QPointF(cx, sy(b.lo)), QPointF(cx, sy(b.q1)));
            p.drawLine(QPointF(cx - boxW * 0.28, sy(b.lo)), QPointF(cx + boxW * 0.28, sy(b.lo)));
        }
        if (b.hi > b.q3) {
            p.drawLine(QPointF(cx, sy(b.q3)), QPointF(cx, sy(b.hi)));
            p.drawLine(QPointF(cx - boxW * 0.28, sy(b.hi)), QPointF(cx + boxW * 0.28, sy(b.hi)));
        }

        // Box and median
        QColor fill = c;
        fill.setAlpha(violin ? 200 : 140);
        p.setBrush(fill);
        const double innerW = violin ? boxW * 0.28 : boxW;
        p.drawRect(QRectF(cx - innerW * 0.5, sy(b.q3), innerW, std::max(2.0, sy(b.q1) - sy(b.q3))));
        p.setPen(QPen(QColor("#0F172A"), 2.2));
        p.drawLine(QPointF(cx - innerW * 0.5, sy(b.med)), QPointF(cx + innerW * 0.5, sy(b.med)));

        // Outliers
        p.setPen(QPen(QColor("#DC2626"), 1.0));
        p.setBrush(QColor("#DC2626"));
        for (double ov : b.outliers) p.drawEllipse(QPointF(cx, sy(ov)), 3.2, 3.2);

        if (hoverOut) {
            hoverOut->push_back({QPointF(cx, sy(b.med)),
                QStringLiteral("%1 | Q1=%2 Med=%3 Q3=%4")
                    .arg(b.name, fmt_num(b.q1), fmt_num(b.med), fmt_num(b.q3))});
        }
    }

    // Overlay series: a marker at the box with the same position
    for (std::size_t si = 0; typed && si < spec_.series.size(); ++si) {
        const auto& s = spec_.series[si];
        if (is_box_kind(s.kind)) continue;
        const QColor c = seriesColor(si, s);
        p.setPen(QPen(c.darker(120), 0.8));
        p.setBrush(c);
        for (std::size_t k = 0; k < s.y.size(); ++k) {
            const double xv = k < s.x.size() ? s.x[k] : static_cast<double>(k + 1);
            const auto it = std::find_if(boxes.begin(), boxes.end(), [&](const Box& b) { return b.x == xv; });
            if (it == boxes.end() || !is_finite_d(s.y[k])) continue;
            const QPointF pt(area.left() + (static_cast<double>(it - boxes.begin()) + 0.5) * slotW,
                             map_y(s.y[k], area, yMin, yMax));
            const double r = std::max(2.0, s.marker_size * 0.55);
            p.drawEllipse(pt, r, r);
            if (hoverOut) {
                hoverOut->push_back({pt, QStringLiteral("%1 %2: %3")
                    .arg(it->name, QString::fromStdString(s.name), fmt_num(s.y[k]))});
            }
        }
    }
    drawReferenceLines(p, area, 0.0, nBoxes, yMin, yMax);
    p.restore();
}

void PlotCanvasWidget::drawHeatmapOrContour(QPainter& p, const QRectF& area,
                                            std::vector<HoverPoint>* hoverOut) const {
    if (std::all_of(spec_.matrix.begin(), spec_.matrix.end(), [](const auto& r) { return r.empty(); })) {
        drawCartesian(p, area, hoverOut);
        return;
    }
    const std::size_t rows = spec_.matrix.size();
    std::size_t cols = 0;
    for (const auto& row : spec_.matrix) cols = std::max(cols, row.size());
    double vMin = std::numeric_limits<double>::infinity();
    double vMax = -std::numeric_limits<double>::infinity();
    for (const auto& row : spec_.matrix) {
        for (double v : row) {
            if (is_finite_d(v)) { vMin = std::min(vMin, v); vMax = std::max(vMax, v); }
        }
    }
    if (!std::isfinite(vMin) || !std::isfinite(vMax)) { vMin = 0.0; vMax = 1.0; }
    if (spec_.has_z_bounds && spec_.z_max > spec_.z_min) { vMin = spec_.z_min; vMax = spec_.z_max; }
    if (!(vMax > vMin)) vMax = vMin + 1.0;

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
            if (r == c && !spec_.show_diagonal) {
                p.fillRect(cell, Qt::white);
                continue;
            }
            if (!is_finite_d(v)) {
                p.fillRect(cell, QColor("#E2E8F0"));
                continue;
            }
            const double t = (v - vMin) / (vMax - vMin);
            const bool crossed = r < spec_.crossed_cells.size() && c < spec_.crossed_cells[r].size() && spec_.crossed_cells[r][c];
            const QColor col = viridis_color(t);
            p.fillRect(cell, col);
            if (crossed ? std::min(cw, ch) >= 9.0 : annotateCells && spec_.show_cell_values) {
                p.setPen(t > 0.62 ? QColor("#0F172A") : Qt::white);
                QString text = crossed ? QStringLiteral("X") : QString::number(v, 'f', spec_.cell_decimals >= 0 ? std::min(spec_.cell_decimals, 15) : 2);
                if (spec_.cell_decimals >= 0 && text.startsWith(QLatin1Char('-')) && text.toDouble() == 0.0) text.remove(0, 1);  // no "-0.00"
                p.drawText(cell, Qt::AlignCenter, text);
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

void PlotCanvasWidget::drawPolar(QPainter& p, const QRectF& area,
                                 std::vector<HoverPoint>* hoverOut) const {
    // Polar series carry Cartesian coordinates: x = r cos(theta), y = r sin(theta).
    // Wind rose: lower/upper = radii, extra = centre and size = width of the sector in
    // degrees, clockwise from north.
    const auto is_wedge = [](const st::engine::PlotSeries& s) {
        const std::size_t n = s.x.size();
        return n > 0 && s.lower.size() == n && s.upper.size() == n && s.extra.size() == n && s.size.size() == n;
    };
    const bool compass = std::any_of(spec_.series.begin(), spec_.series.end(), is_wedge);
    double rMax = 0.0;
    for (const auto& s : spec_.series) {
        for (std::size_t i = 0; i < s.x.size() && i < s.y.size(); ++i) {
            const double r = std::hypot(s.x[i], s.y[i]);
            if (is_finite_d(r)) rMax = std::max(rMax, r);
            if (is_wedge(s) && is_finite_d(s.upper[i])) rMax = std::max(rMax, s.upper[i]);
        }
    }
    if (!(rMax > 0.0)) rMax = 1.0;
    const double step = nice_step(rMax, 4);
    const double rings = std::ceil(rMax / step - 1e-9);
    const double scale = std::min(area.width(), area.height()) * 0.44 / (rings * step);
    const QPointF center = area.center();
    const auto to_px = [&](double x, double y) {
        return QPointF(center.x() + x * scale, center.y() - y * scale);
    };

    p.setFont(QFont(QString::fromStdString(profile_.font_family), profile_.label_font_size));
    const QColor textCol(QString::fromStdString(profile_.text_color));
    const double outer = rings * step * scale;
    for (int deg = 0; deg < 360; deg += 45) {
        const double th = deg * std::numbers::pi / 180.0;
        const QPointF dir(std::cos(th), -std::sin(th));
        p.setPen(QPen(QColor("#CBD5E1"), 1.0));
        p.drawLine(center, center + dir * outer);
        const QPointF lp = center + dir * (outer + 14.0);
        p.setPen(textCol);
        const int shown = compass ? (450 - deg) % 360 : deg;
        p.drawText(QRectF(lp.x() - 20.0, lp.y() - 9.0, 40.0, 18.0), Qt::AlignCenter,
                   QString::number(shown) + QChar(0x00B0));
    }
    p.setBrush(Qt::NoBrush);
    for (int k = 1; k <= static_cast<int>(rings); ++k) {
        p.setPen(QPen(QColor("#CBD5E1"), 1.0));
        p.drawEllipse(center, k * step * scale, k * step * scale);
        p.setPen(textCol);
        p.drawText(QPointF(center.x() + 3.0, center.y() - k * step * scale - 2.0), fmt_tick(k * step, step));
    }

    for (std::size_t si = 0; si < spec_.series.size(); ++si) {
        const auto& s = spec_.series[si];
        const QColor c = seriesColor(si, s);
        if (is_wedge(s)) {
            p.setPen(QPen(c.darker(120), 0.8));
            p.setBrush(c);
            for (std::size_t i = 0; i < s.x.size(); ++i) {
                const double r0 = s.lower[i], r1 = s.upper[i], mid = s.extra[i];
                const double w = std::min(s.size[i], 360.0);
                if (!is_finite_d(r0) || !is_finite_d(r1) || !is_finite_d(mid) || !(w > 0.0) || !(r1 > r0)) continue;
                const int steps = std::max(2, static_cast<int>(std::ceil(w / 3.0)));
                const auto on_arc = [&](double r, int k) {
                    const double az = (mid - w * 0.5 + w * k / steps) * std::numbers::pi / 180.0;
                    return to_px(r * std::sin(az), r * std::cos(az));
                };
                QPolygonF wedge;
                for (int k = 0; k <= steps; ++k) wedge.push_back(on_arc(r1, k));
                for (int k = steps; k >= 0; --k) wedge.push_back(on_arc(r0, k));
                p.drawPolygon(wedge);
                if (hoverOut) {
                    const double az = mid * std::numbers::pi / 180.0, r = 0.5 * (r0 + r1);
                    const QString where = i < s.labels.size() ? QString::fromStdString(s.labels[i])
                                                              : fmt_num(mid) + QChar(0x00B0);
                    hoverOut->push_back({to_px(r * std::sin(az), r * std::cos(az)),
                                         QStringLiteral("%1 %2: %3").arg(QString::fromStdString(s.name), where,
                                                                         fmt_num(r1 - r0))});
                }
            }
            continue;
        }
        QPolygonF pts;
        for (std::size_t i = 0; i < s.x.size() && i < s.y.size(); ++i) {
            if (!is_finite_d(s.x[i]) || !is_finite_d(s.y[i])) continue;
            const QPointF pt = to_px(s.x[i], s.y[i]);
            pts.push_back(pt);
            if (hoverOut) {
                double deg = std::atan2(s.y[i], s.x[i]) * 180.0 / std::numbers::pi;
                if (deg < 0.0) deg += 360.0;
                hoverOut->push_back({pt, QStringLiteral("r = %1, %2%3")
                    .arg(fmt_num(std::hypot(s.x[i], s.y[i])), QString::number(deg, 'f', 1), QString(QChar(0x00B0)))});
            }
        }
        if (s.show_line) {
            p.setPen(QPen(c, std::max(1.0, s.line_width), parse_pen_style(s.line_style)));
            p.setBrush(Qt::NoBrush);
            p.drawPolyline(pts);
        }
        if (s.show_markers) {
            p.setPen(QPen(c.darker(120), 0.8));
            p.setBrush(c);
            const double r = std::max(2.0, s.marker_size * 0.55);
            for (const auto& pt : pts) p.drawEllipse(pt, r, r);
        }
    }
}

void PlotCanvasWidget::drawRadar(QPainter& p, const QRectF& area,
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
    double yMin = std::numeric_limits<double>::infinity();
    double yMax = -std::numeric_limits<double>::infinity();
    for (const auto& ser : spec_.series) {
        for (const auto* v : {&ser.y, &ser.lower, &ser.upper}) {
            for (double d : *v) if (is_finite_d(d)) { yMin = std::min(yMin, d); yMax = std::max(yMax, d); }
        }
    }
    fix_range(yMin, yMax);
    // Period i is centred on x = i, counted from 1.
    const double xMin = 0.5, xMax = static_cast<double>(n) + 0.5;
    drawAxesAndGrid(p, area, xMin, xMax, yMin, yMax);
    const double bw = std::max(3.0, area.width() / static_cast<double>(n) * 0.56);
    for (std::size_t i = 0; i < n; ++i) {
        const double close = s.y[i];
        const bool hasOpen = i < s.extra.size() && is_finite_d(s.extra[i]);
        const double open = hasOpen ? s.extra[i] : close;
        if (!is_finite_d(close) || !is_finite_d(s.lower[i]) || !is_finite_d(s.upper[i])) continue;
        const QColor c = !hasOpen ? seriesColor(0, s) : close >= open ? QColor("#16A34A") : QColor("#DC2626");
        const double cx = map_x(static_cast<double>(i + 1), area, xMin, xMax);
        p.setPen(QPen(c.darker(120), 1.2));
        p.drawLine(QPointF(cx, map_y(s.lower[i], area, yMin, yMax)),
                   QPointF(cx, map_y(s.upper[i], area, yMin, yMax)));
        const double syO = map_y(open, area, yMin, yMax);
        const double syC = map_y(close, area, yMin, yMax);
        if (hasOpen) {
            p.setBrush(c);
            p.drawRect(QRectF(cx - bw * 0.5, std::min(syO, syC), bw, std::max(2.0, std::abs(syC - syO))));
        } else {
            p.drawLine(QPointF(cx, syC), QPointF(cx + bw * 0.5, syC));  // high-low-close
        }
        if (hoverOut) {
            hoverOut->push_back({QPointF(cx, syC), QStringLiteral("%1: H %2  L %3  C %4")
                .arg(i + 1).arg(fmt_num(s.upper[i]), fmt_num(s.lower[i]), fmt_num(close))});
        }
    }
    // Moving averages and similar lines
    for (std::size_t si = 1; si < spec_.series.size(); ++si) {
        const auto& l = spec_.series[si];
        QPolygonF line;
        for (std::size_t i = 0; i < l.y.size(); ++i) {
            const double xv = i < l.x.size() ? l.x[i] : static_cast<double>(i + 1);
            if (is_finite_d(xv) && is_finite_d(l.y[i])) {
                line.push_back(QPointF(map_x(xv, area, xMin, xMax), map_y(l.y[i], area, yMin, yMax)));
            }
        }
        p.setPen(QPen(seriesColor(si, l), std::max(1.0, l.line_width), parse_pen_style(l.line_style)));
        p.setBrush(Qt::NoBrush);
        p.drawPolyline(line);
    }
}

void PlotCanvasWidget::drawWaterfall(QPainter& p, const QRectF& area,
                                     std::vector<HoverPoint>* hoverOut) const {
    const auto& s = spec_.series[0];
    const std::size_t n = s.y.size();
    if (n == 0) return;

    // lower/upper: the total before and after the step, else accumulate from 0.
    const bool ends = s.lower.size() == n && s.upper.size() == n;
    const auto finite_or = [](double v, double other) { return is_finite_d(v) ? v : other; };
    std::vector<QString> cats;
    double cum = 0.0, yMin = 0.0, yMax = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        cats.push_back(i < s.labels.size() ? QString::fromStdString(s.labels[i]) : QString::number(i + 1));
        cum += is_finite_d(s.y[i]) ? s.y[i] : 0.0;
        yMin = std::min({yMin, cum, ends ? finite_or(s.lower[i], 0.0) : 0.0});
        yMax = std::max({yMax, cum, ends ? finite_or(s.upper[i], 0.0) : 0.0});
    }
    if (!(yMax > yMin)) yMax = yMin + 1.0;
    const double room = 0.05 * (yMax - yMin);
    if (yMax > 0.0) yMax += room;
    if (yMin < 0.0) yMin -= room;
    drawAxesAndGrid(p, area, 0.0, static_cast<double>(n), yMin, yMax, true, cats);

    const double slotW = area.width() / static_cast<double>(n);
    const double bw = slotW * 0.68;
    double run = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double delta = is_finite_d(s.y[i]) ? s.y[i] : 0.0;
        if (ends) run = finite_or(delta >= 0.0 ? s.lower[i] : s.upper[i], run);
        const double next = ends ? finite_or(delta >= 0.0 ? s.upper[i] : s.lower[i], run) : run + delta;
        const double sy0 = map_y(run, area, yMin, yMax);
        const double sy1 = map_y(next, area, yMin, yMax);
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

    // Values in [0, 1] are normalised already, over all rows; keep that scale.
    const bool normalised = std::all_of(axMin.begin(), axMin.end(), [](double v) { return !(v < -1e-9); }) &&
                            std::all_of(axMax.begin(), axMax.end(), [](double v) { return !(v > 1.0 + 1e-9); });
    if (normalised) {
        std::fill(axMin.begin(), axMin.end(), 0.0);
        std::fill(axMax.begin(), axMax.end(), 1.0);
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
        p.setBrush(Qt::NoBrush);
        QPainterPath path;
        bool started = false;
        for (std::size_t a = 0; a < s.y.size(); ++a) {
            if (!is_finite_d(s.y[a])) { started = false; continue; }
            const double sx = area.left() + area.width() * static_cast<double>(a) / static_cast<double>(nAxes - 1);
            const double sy = map_y(s.y[a], area, axMin[a], axMax[a]);  // constant axis: centre
            if (!started) { path.moveTo(sx, sy); started = true; }
            else path.lineTo(sx, sy);
        }
        p.drawPath(path);
    }
}

// Outlines with their points and lines: maps, sunflower plots. The layout is shared with the HTML export.
void PlotCanvasWidget::drawShapes(QPainter& p, const QRectF& bounds, double topMargin, std::vector<HoverPoint>* hoverOut) const {
    const QString family = QString::fromStdString(profile_.font_family);
    const QFont small(family, std::max(8, profile_.label_font_size - 1));
    QFont smallBold = small;
    smallBold.setWeight(QFont::DemiBold);
    const QColor textCol(QString::fromStdString(profile_.text_color));
    // Metrics for the device being painted on: its resolution changes the size of point fonts.
    const QFontMetricsF metrics(smallBold, p.device());

    struct Entry {
        QString label;
        QColor color;  // invalid: a heading
    };
    const auto entries = [&](const std::vector<st::engine::PlotLegendEntry>& legend, const std::vector<st::engine::PlotSeries>& list) {
        std::vector<Entry> out;
        if (!profile_.show_legend || !spec_.show_legend) return out;
        for (const auto& e : legend) out.push_back({QString::fromStdString(e.label), e.color.empty() ? QColor() : QColor(QString::fromStdString(e.color))});
        const auto named = std::count_if(list.begin(), list.end(), [](const auto& s) { return !s.name.empty() && !s.y.empty(); });
        for (std::size_t i = 0; i < list.size(); ++i) {
            const auto& s = list[i];
            if (!s.name.empty() && !s.y.empty() && (named > 1 || !legend.empty())) out.push_back({QString::fromStdString(s.name), seriesColor(i, s)});
        }
        return out;
    };
    const auto key = entries(spec_.legend, spec_.series);
    double right = 18.0;
    for (const auto& e : key) right = std::max(right, metrics.horizontalAdvance(e.label) + 44.0);
    for (const auto& f : spec_.frames) {  // room for the widest key, so that the plot does not move during playback
        if (f.legend.empty() && f.series.empty()) continue;
        for (const auto& e : entries(f.legend.empty() ? spec_.legend : f.legend, f.series)) right = std::max(right, metrics.horizontalAdvance(e.label) + 44.0);
    }
    if (right > 18.0) right = std::clamp(right, 90.0, std::max(90.0, 0.32 * bounds.width()));
    const double left = spec_.show_axes ? 68.0 : 18.0;
    const double bottom = spec_.show_axes ? 50.0 : (spec_.annotations.empty() ? 14.0 : 26.0);
    const QRectF area(bounds.left() + left, bounds.top() + topMargin, std::max(40.0, bounds.width() - left - right),
                      std::max(40.0, bounds.height() - topMargin - bottom));
    const QColor plotBg(QString::fromStdString(profile_.plot_area_color));
    p.fillRect(area, plotBg.isValid() ? plotBg : Qt::white);

    auto b = st::io::shape_bounds(spec_);
    st::io::keep_aspect(b, spec_.aspect, area.width(), area.height());
    const double cx = 0.5 * (b.x_min + b.x_max) + panX_ * (b.x_max - b.x_min), cy = 0.5 * (b.y_min + b.y_max) + panY_ * (b.y_max - b.y_min);
    const double hx = 0.5 * (b.x_max - b.x_min) / zoom_, hy = 0.5 * (b.y_max - b.y_min) / zoom_;
    b = {cx - hx, cx + hx, cy - hy, cy + hy};
    if (spec_.show_axes) drawAxesAndGrid(p, area, b.x_min, b.x_max, b.y_min, b.y_max);
    const auto at = [&](double x, double y) { return QPointF(map_x(x, area, b.x_min, b.x_max), map_y(y, area, b.y_min, b.y_max)); };
    if (hoverOut) pixelsPerUnit_ = QPointF(area.width() / (b.x_max - b.x_min), -area.height() / (b.y_max - b.y_min));

    p.save();
    p.setClipRect(area);
    if (spec_.show_axes) drawReferenceLines(p, area, b.x_min, b.x_max, b.y_min, b.y_max);
    std::vector<st::io::PixelShape> shapes(spec_.shapes.size());
    std::vector<st::io::LabelRequest> labels;
    std::vector<st::io::Dot> dots;
    for (std::size_t i = 0; i < spec_.shapes.size(); ++i) {
        const auto& s = spec_.shapes[i];
        QPainterPath path;
        path.setFillRule(Qt::OddEvenFill);
        for (const auto& ring : s.rings) {
            std::vector<double> pixels;
            for (std::size_t k = 0; k + 1 < ring.size(); k += 2) {
                if (!is_finite_d(ring[k]) || !is_finite_d(ring[k + 1])) continue;
                const QPointF q = at(ring[k], ring[k + 1]);
                if (pixels.empty()) path.moveTo(q);
                else path.lineTo(q);
                pixels.push_back(q.x());
                pixels.push_back(q.y());
            }
            if (pixels.empty()) continue;
            path.closeSubpath();
            shapes[i].rings.push_back(std::move(pixels));
        }
        shapes[i].measure();
        if (!path.isEmpty()) {
            const QColor fill(QString::fromStdString(s.fill)), line(QString::fromStdString(s.line_color));
            p.setBrush(!s.fill.empty() && fill.isValid() ? QBrush(fill) : QBrush(Qt::NoBrush));
            if (!s.line_color.empty() && line.isValid()) p.setPen(QPen(line, std::clamp(s.line_width, 0.1, 10.0), Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            else p.setPen(Qt::NoPen);
            p.drawPath(path);
            if (hoverOut && !s.name.empty()) hoverOut->push_back({path.boundingRect().center(), QString::fromStdString(s.name), path, {static_cast<int>(i), {}, 0.0, 0.0}});
        }
        if (!s.label.empty() && is_finite_d(s.label_x) && is_finite_d(s.label_y)) {
            const QPointF q = at(s.label_x, s.label_y);
            // While zoomed in, labels of places outside the view are not wanted at its edge.
            const QPointF moved = at(s.label_x + s.label_dx, s.label_y + s.label_dy);
            const bool place = is_finite_d(moved.x()) && is_finite_d(moved.y());  // otherwise the label stays at its own point
            if (area.contains(q)) {
                labels.push_back({i, q.x(), q.y(), metrics.horizontalAdvance(QString::fromStdString(s.label)) + 2.0, 0.8 * metrics.height(),
                                  place ? moved.x() - q.x() : 0.0, place ? moved.y() - q.y() : 0.0});
            }
        }
    }
    p.setBrush(Qt::NoBrush);
    for (const auto& s : spec_.shapes) {
        std::vector<QLineF> rays;
        for (std::size_t k = 0; k + 3 < s.rays.size(); k += 4) {
            if (!is_finite_d(s.rays[k]) || !is_finite_d(s.rays[k + 1]) || !is_finite_d(s.rays[k + 2]) || !is_finite_d(s.rays[k + 3])) continue;
            rays.emplace_back(at(s.rays[k], s.rays[k + 1]), at(s.rays[k + 2], s.rays[k + 3]));
        }
        if (rays.empty()) continue;
        p.setPen(QPen(QColor(QString::fromStdString(s.ray_color)), 0.8));
        p.drawLines(rays.data(), static_cast<int>(rays.size()));
    }

    for (std::size_t si = 0; si < spec_.series.size(); ++si) {
        const auto& s = spec_.series[si];
        const std::size_t n = std::min(s.x.size(), s.y.size());
        QColor c = seriesColor(si, s);
        if (s.show_line) {
            QPainterPath path;
            bool started = false;
            for (std::size_t i = 0; i < n; ++i) {
                if (!is_finite_d(s.x[i]) || !is_finite_d(s.y[i])) {
                    started = false;
                    continue;
                }
                if (started) path.lineTo(at(s.x[i], s.y[i]));
                else path.moveTo(at(s.x[i], s.y[i]));
                started = true;
            }
            p.setPen(QPen(c, std::max(1.0, s.line_width), parse_pen_style(s.line_style)));
            p.setBrush(Qt::NoBrush);
            p.drawPath(path);
        }
        if (!s.show_markers) continue;
        const bool sized = !s.size.empty();
        dots.reserve(labels.empty() ? 0 : dots.size() + n);
        c.setAlphaF(sized ? 0.7F : 0.85F);
        p.setBrush(c);
        p.setPen(QPen(sized ? QColor("#1F2937") : QColor(Qt::white), 0.6));
        for (std::size_t i = 0; i < n; ++i) {
            if (!is_finite_d(s.x[i]) || !is_finite_d(s.y[i])) continue;
            const double r = sized ? (i < s.size.size() && is_finite_d(s.size[i]) ? std::clamp(s.size[i], 0.5, 200.0) : 3.0)
                                   : std::clamp(0.55 * s.marker_size, 1.2, 8.0);
            const QPointF q = at(s.x[i], s.y[i]);
            if (!labels.empty()) dots.push_back({q.x(), q.y(), r});
            p.drawEllipse(q, r, r);
            if (hoverOut) {
                QString tip = i < s.labels.size() && !s.labels[i].empty() ? QString::fromStdString(s.labels[i])
                                                                          : QStringLiteral("(%1, %2)").arg(fmt_num(s.x[i]), fmt_num(s.y[i]));
                if (i < s.z.size()) tip += QStringLiteral(": ") + fmt_num(s.z[i]);
                const bool named = i < s.labels.size() && !s.labels[i].empty();
                hoverOut->push_back({q, tip, {}, named ? Item{-1, QString::fromStdString(s.labels[i]), s.x[i], s.y[i]} : Item{}});
            }
        }
    }
    if (hoverOut) {
        const auto mark = [&](auto&& draw) {  // dark on a light rim: visible on every fill
            p.setBrush(Qt::NoBrush);
            p.setPen(QPen(Qt::white, 5.0, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            draw();
            p.setPen(QPen(QColor("#0F172A"), 2.5, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
            draw();
        };
        for (const auto& hp : *hoverOut) {
            if (!hp.item.valid() || std::find(selected_.begin(), selected_.end(), hp.item) == selected_.end()) continue;
            if (!hp.area.isEmpty()) mark([&] { p.drawPath(hp.area); });
        }
        for (const auto& item : selected_) {  // rings around points, whether or not they have a value in this frame
            if (item.shape >= 0) continue;
            double r = 6.0;
            for (const auto& s : spec_.series) {
                for (std::size_t i = 0; i < std::min({s.x.size(), s.y.size(), s.size.size()}); ++i) {
                    if (s.x[i] == item.x && s.y[i] == item.y && is_finite_d(s.size[i])) r = std::max(r, std::clamp(s.size[i], 0.5, 200.0) + 2.0);
                }
            }
            mark([&] { p.drawEllipse(at(item.x, item.y), r, r); });
        }
    }

    const auto places = st::io::place_labels(labels, shapes, dots, area.left(), area.top(), area.right(), area.bottom());
    for (std::size_t i = 0; i < labels.size(); ++i) {
        const auto& l = labels[i];
        if (!places[i].shown) continue;
        const QRectF box(places[i].x - 0.5 * l.width, places[i].y - 0.5 * l.height, l.width, l.height);
        if (hoverOut) labelBoxes_.push_back({l.shape, box, QPointF(l.x, l.y)});
        if (places[i].leader) {
            p.setPen(QPen(QColor("#0F172A"), 0.9));
            p.drawLine(QPointF(l.x, l.y), QPointF(std::clamp(l.x, box.left(), box.right()), std::clamp(l.y, box.top(), box.bottom())));
        }
        // A light halo keeps the text readable on dark fills.
        const QString words = QString::fromStdString(spec_.shapes[l.shape].label);
        p.setFont(smallBold);
        p.setPen(QColor(255, 255, 255, 190));
        for (const auto& [dx, dy] : {std::pair{-1.0, 0.0}, {1.0, 0.0}, {0.0, -1.0}, {0.0, 1.0}}) {
            p.drawText(box.adjusted(-20.0, -8.0, 20.0, 8.0).translated(dx, dy), Qt::AlignCenter, words);
        }
        p.setPen(QColor("#0F172A"));
        p.drawText(box.adjusted(-20.0, -8.0, 20.0, 8.0), Qt::AlignCenter, words);
    }
    p.restore();

    const double lx = area.right() + 14.0, room = bounds.right() - lx - 6.0, row = std::max(16.0, metrics.height() + 2.0);
    double y = area.top() + 4.0;
    for (std::size_t i = 0; i < key.size(); ++i) {
        const auto& e = key[i];
        const bool last = y + 2.0 * row > area.bottom() && i + 1 < key.size();
        const double indent = last || e.color.isValid() ? 16.0 : 0.0;
        if (!last && e.color.isValid()) {
            p.setPen(QPen(QColor("#94A3B8"), 0.5));
            p.setBrush(e.color);
            p.drawRect(QRectF(lx, y + 0.5 * row - 5.0, 10.0, 10.0));
        }
        p.setFont(indent > 0.0 ? small : smallBold);
        p.setPen(textCol);
        const QString label = last ? QStringLiteral("%1 more").arg(key.size() - i) : e.label;
        p.drawText(QRectF(lx + indent, y, room - indent, row), Qt::AlignLeft | Qt::AlignVCenter, metrics.elidedText(label, Qt::ElideRight, room - indent));
        if (last) break;
        y += row;
    }
    if (!spec_.annotations.empty()) {
        p.setFont(QFont(family, 8));
        p.setPen(QColor("#475569"));
        QStringList notes;
        for (const auto& a : spec_.annotations) notes << QString::fromStdString(a);
        p.drawText(QRectF(bounds.left() + 12.0, bounds.bottom() - 20.0, bounds.width() - 24.0, 16.0), Qt::AlignLeft | Qt::AlignVCenter,
                   notes.join(QStringLiteral("  |  ")));
    }
}

void PlotCanvasWidget::drawTernary(QPainter& p, const QRectF& area,
                                   std::vector<HoverPoint>* hoverOut) const {
    const double kH = std::sqrt(3.0) * 0.5;
    const double h = std::min(area.height() * 0.9, area.width() * kH);
    const double w = h / kH;
    const QPointF top(area.center().x(), area.center().y() - h * 0.5);
    const QPointF left(area.center().x() - w * 0.5, area.center().y() + h * 0.5);
    const QPointF right(area.center().x() + w * 0.5, area.center().y() + h * 0.5);

    // Two encodings are in use. Mixture designs give the three proportions in
    // x, y, z. TERNARYPLOT gives plot coordinates of a unit triangle, tx = b + c/2
    // and ty = c * sqrt(3)/2, with z = a, so that a + tx + ty/sqrt(3) = 1.
    bool cartesian = true;
    bool proportions = true;
    for (const auto& s : spec_.series) {
        if (s.z.size() < s.x.size()) cartesian = false;
        for (std::size_t i = 0; i < s.x.size() && i < s.y.size() && i < s.z.size(); ++i) {
            if (!is_finite_d(s.x[i]) || !is_finite_d(s.y[i]) || !is_finite_d(s.z[i])) continue;
            if (std::abs(s.z[i] + s.x[i] + s.y[i] / std::sqrt(3.0) - 1.0) > 1e-6) cartesian = false;
            if (std::abs(s.z[i] + s.x[i] + s.y[i] - 1.0) > 1e-6) proportions = false;
        }
    }
    // Points that all lie on one edge fit both; only TERNARYPLOT names the components.
    if (cartesian && proportions) cartesian = spec_.col_labels.size() == 3;

    p.setPen(QPen(QColor("#1E293B"), 1.5));
    p.setBrush(QColor("#F8FAFC"));
    p.drawPolygon(QPolygonF{top, left, right});
    p.setPen(QPen(QColor("#CBD5E1"), 0.8));
    for (int k = 1; k < 5; ++k) {
        const double f = k / 5.0;
        p.drawLine(top * f + left * (1.0 - f), top * f + right * (1.0 - f));
        p.drawLine(left * f + top * (1.0 - f), left * f + right * (1.0 - f));
        p.drawLine(right * f + top * (1.0 - f), right * f + left * (1.0 - f));
    }

    std::array<QString, 3> names;  // top, left, right
    if (spec_.col_labels.size() == 3) {
        const std::array<int, 3> at = cartesian ? std::array{2, 0, 1} : std::array{0, 1, 2};
        for (std::size_t k = 0; k < 3; ++k) {
            names[k] = QString::fromStdString(spec_.col_labels[static_cast<std::size_t>(at[k])]);
        }
    } else {
        names = {QString::fromStdString(spec_.x_label), QString::fromStdString(spec_.y_label),
                 QString::fromStdString(spec_.z_label)};
    }
    p.setFont(QFont(QString::fromStdString(profile_.font_family), profile_.axis_font_size));
    p.setPen(QColor(QString::fromStdString(profile_.text_color)));
    p.drawText(QRectF(top.x() + 8.0, top.y() - 8.0, 160.0, 18.0), Qt::AlignLeft | Qt::AlignVCenter, names[0]);
    p.drawText(QRectF(left.x() - 80.0, left.y() + 3.0, 160.0, 18.0), Qt::AlignCenter, names[1]);
    p.drawText(QRectF(right.x() - 80.0, right.y() + 3.0, 160.0, 18.0), Qt::AlignCenter, names[2]);

    for (std::size_t si = 0; si < spec_.series.size(); ++si) {
        const auto& s = spec_.series[si];
        const QColor c = seriesColor(si, s);
        p.setBrush(c);
        p.setPen(QPen(c.darker(120), 0.8));
        for (std::size_t i = 0; i < s.x.size() && i < s.y.size(); ++i) {
            double fTop = 0.0, fLeft = 0.0, fRight = 0.0;
            if (cartesian) {
                fTop = s.y[i] / kH;
                fLeft = s.z[i];
                fRight = 1.0 - fTop - fLeft;
            } else {
                const double d = i < s.z.size() ? s.z[i] : std::max(0.0, 1.0 - s.x[i] - s.y[i]);
                const double sum = s.x[i] + s.y[i] + d;
                fTop = s.x[i] / sum;
                fLeft = s.y[i] / sum;
                fRight = d / sum;
            }
            if (!is_finite_d(fTop) || !is_finite_d(fLeft) || !is_finite_d(fRight)) continue;
            const QPointF pt = top * fTop + left * fLeft + right * fRight;
            p.drawEllipse(pt, 4.0, 4.0);
            if (hoverOut) {
                const auto a = cartesian ? std::array{fLeft, fRight, fTop} : std::array{fTop, fLeft, fRight};
                hoverOut->push_back({pt, QStringLiteral("(%1, %2, %3)")
                    .arg(fmt_num(a[0]), fmt_num(a[1]), fmt_num(a[2]))});
            }
        }
    }
}

void PlotCanvasWidget::drawSurface(QPainter& p, const QRectF& area,
                                   std::vector<HoverPoint>* hoverOut) const {
    const std::size_t rows = spec_.matrix.size();
    std::size_t cols = rows > 0 ? spec_.matrix[0].size() : 0;
    for (const auto& r : spec_.matrix) cols = std::min(cols, r.size());
    if (rows < 2 || cols < 2) {
        drawHeatmapOrContour(p, area, hoverOut);
        return;
    }
    double vMin = std::numeric_limits<double>::infinity();
    double vMax = -std::numeric_limits<double>::infinity();
    for (const auto& row : spec_.matrix) {
        for (double v : row) if (is_finite_d(v)) { vMin = std::min(vMin, v); vMax = std::max(vMax, v); }
    }
    fix_range(vMin, vMax);

    // Isometric projection of the unit cube. u runs along the columns (right and
    // towards the viewer), v along the rows (left and towards the viewer), w is up.
    const double sx = area.width() * 0.46;
    const double sy = area.height() * 0.24;
    const double sz = area.height() * 0.44;
    const QPointF origin(area.center().x(), area.top() + sz + area.height() * 0.04);
    const auto project = [&](double u, double v, double w) {
        return QPointF(origin.x() + (u - v) * sx, origin.y() + (u + v) * sy - w * sz);
    };
    const auto at = [&](std::size_t r, std::size_t c) {
        return project(static_cast<double>(c) / static_cast<double>(cols - 1),
                       static_cast<double>(r) / static_cast<double>(rows - 1),
                       (spec_.matrix[r][c] - vMin) / (vMax - vMin));
    };

    p.setPen(QPen(QColor("#94A3B8"), 1.0));
    p.setBrush(QColor("#F8FAFC"));
    p.drawPolygon(QPolygonF{project(0, 0, 0), project(1, 0, 0), project(1, 1, 0), project(0, 1, 0)});
    p.drawLine(project(0, 0, 0), project(0, 0, 1));
    p.drawLine(project(1, 0, 0), project(1, 0, 1));
    p.drawLine(project(0, 1, 0), project(0, 1, 1));
    p.drawLine(project(0, 0, 1), project(1, 0, 1));
    p.drawLine(project(0, 0, 1), project(0, 1, 1));

    const auto outside = [](double t) {
        const auto [r, g, b] = st::io::outside_color(t);
        return QColor(r, g, b);
    };
    const st::io::SurfaceRegion region(spec_, rows, cols);
    // Far patches first
    for (std::size_t d = 0; d + 3 <= rows + cols - 1; ++d) {
        for (std::size_t r = 0; r + 1 < rows && r <= d; ++r) {
            const std::size_t c = d - r;
            if (c + 1 >= cols) continue;
            const double z[4] = {spec_.matrix[r][c], spec_.matrix[r][c + 1],
                                 spec_.matrix[r + 1][c + 1], spec_.matrix[r + 1][c]};
            if (!std::all_of(std::begin(z), std::end(z), is_finite_d)) continue;
            const double t = (0.25 * (z[0] + z[1] + z[2] + z[3]) - vMin) / (vMax - vMin);
            p.setBrush(viridis_color(t));
            p.setPen(QPen(QColor(15, 23, 42, 90), 0.6));
            if (!region.active()) {
                p.drawPolygon(QPolygonF{at(r, c), at(r, c + 1), at(r + 1, c + 1), at(r + 1, c)});
                continue;
            }
            for (const auto& part : region.parts(r, c)) {
                const auto height = [&](std::size_t k) { return (part.z[k] - vMin) / (vMax - vMin); };
                const QPolygonF corners{project(part.u0, part.v0, height(0)), project(part.u1, part.v0, height(1)),
                                        project(part.u1, part.v1, height(2)), project(part.u0, part.v1, height(3))};
                const double share = (part.mean() - vMin) / (vMax - vMin);
                p.setPen(QPen(QColor(15, 23, 42, 90), 0.6));
                p.setBrush(part.inside ? viridis_color(share) : outside(share));
                p.drawPolygon(corners);
                p.setPen(QPen(QColor("#0F172A"), 2.0));
                for (int k = 0; k < 4; ++k) if (part.limit[static_cast<std::size_t>(k)]) p.drawLine(corners[k], corners[(k + 1) % 4]);
            }
        }
    }

    p.setFont(QFont(QString::fromStdString(profile_.font_family), profile_.label_font_size));
    p.setPen(QColor(QString::fromStdString(profile_.text_color)));
    if (region.active() && profile_.show_legend && spec_.show_legend) {
        double y = area.top() + 4.0;
        const double width = QFontMetricsF(p.font(), p.device()).horizontalAdvance(QStringLiteral("Outside limits")) + 18.0;
        for (const auto& [name, color] : {std::pair{QStringLiteral("Within limits"), viridis_color(0.6)}, {QStringLiteral("Outside limits"), outside(0.6)}}) {
            const QRectF row(area.right() - width, y, width, 16.0);
            p.fillRect(QRectF(row.left(), y + 3.0, 10.0, 10.0), color);
            p.drawText(row.adjusted(15.0, 0.0, 10.0, 0.0), Qt::AlignLeft | Qt::AlignVCenter, name);
            y += 18.0;
        }
    }
    const auto text = [&](QPointF pt, const QString& t, Qt::Alignment align = Qt::AlignCenter) {
        p.drawText(QRectF(pt.x() - 60.0, pt.y() - 9.0, 120.0, 18.0), static_cast<int>((align | Qt::AlignVCenter).toInt()), t);
    };
    const auto label = [&](const std::vector<std::string>& v, std::size_t i) {
        return i < v.size() ? QString::fromStdString(v[i]) : QString();
    };
    // Columns (x) vary along the front left edge, v = 1; rows (y) along the front
    // right edge, u = 1.
    text(project(0.05, 1, 0) + QPointF(-68.0, 10.0), label(spec_.col_labels, 0), Qt::AlignRight);
    text(project(0.95, 1, 0) + QPointF(-68.0, 10.0), label(spec_.col_labels, cols - 1), Qt::AlignRight);
    text(project(1, 0.05, 0) + QPointF(68.0, 10.0), label(spec_.row_labels, 0), Qt::AlignLeft);
    text(project(1, 0.95, 0) + QPointF(68.0, 10.0), label(spec_.row_labels, rows - 1), Qt::AlignLeft);
    text(project(0.5, 1, 0) + QPointF(-74.0, 14.0), QString::fromStdString(spec_.x_label), Qt::AlignRight);
    text(project(1, 0.5, 0) + QPointF(74.0, 14.0), QString::fromStdString(spec_.y_label), Qt::AlignLeft);
    text(project(0, 1, 0) + QPointF(-64.0, 0.0), fmt_num(vMin), Qt::AlignRight);
    text(project(0, 1, 1) + QPointF(-64.0, 0.0), fmt_num(vMax), Qt::AlignRight);
    if (hoverOut) {
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                if (!is_finite_d(spec_.matrix[r][c])) continue;
                hoverOut->push_back({at(r, c), QStringLiteral("(%1, %2): %3")
                    .arg(label(spec_.row_labels, r), label(spec_.col_labels, c), fmt_num(spec_.matrix[r][c]))});
            }
        }
    }
}

void PlotCanvasWidget::drawMultiPanel(QPainter& p, const QRectF& area,
                                      std::vector<HoverPoint>* hoverOut) const {
    const std::size_t n = spec_.series.size();
    double xMin = 0, xMax = 1, yMin = 0, yMax = 1;
    computeAutoBounds(xMin, xMax, yMin, yMax);
    const QRectF whole(area.left(), area.top(), area.width() + 100.0 * (profile_.show_legend && spec_.show_legend && n > 1),
                       area.height());
    const auto nCols = static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(n))));
    const std::size_t nRows = (n + nCols - 1) / nCols;
    const double cw = whole.width() / static_cast<double>(nCols);
    const double ch = whole.height() / static_cast<double>(nRows);
    const QColor textCol(QString::fromStdString(profile_.text_color));
    const QFont lf(QString::fromStdString(profile_.font_family), std::max(7, profile_.label_font_size - 1));

    for (std::size_t si = 0; si < n; ++si) {
        const auto& s = spec_.series[si];
        const std::size_t row = si / nCols;
        const std::size_t col = si % nCols;
        const QRectF cell(whole.left() + static_cast<double>(col) * cw, whole.top() + static_cast<double>(row) * ch, cw, ch);
        const QRectF strip(cell.left() + 3.0, cell.top() + 2.0, cell.width() - 6.0, 16.0);
        const QRectF panel(strip.left(), strip.bottom(), strip.width(), std::max(10.0, cell.height() - 22.0));
        p.fillRect(strip, QColor("#E2E8F0"));
        p.setFont(lf);
        p.setPen(textCol);
        p.drawText(strip, Qt::AlignCenter, QString::fromStdString(s.name));
        for_each_tick(xMin, xMax, 4, [&](double v, double step) {
            const double sx = map_x(v, panel, xMin, xMax);
            p.setPen(QPen(QColor(QString::fromStdString(profile_.grid_color)), 1.0));
            p.drawLine(QPointF(sx, panel.top()), QPointF(sx, panel.bottom()));
            if (si + nCols >= n) {
                p.setPen(textCol);
                p.drawText(QRectF(sx - 30.0, panel.bottom() + 2.0, 60.0, 14.0), Qt::AlignHCenter | Qt::AlignTop, fmt_tick(v, step));
            }
        });
        for_each_tick(yMin, yMax, 4, [&](double v, double step) {
            const double sy = map_y(v, panel, yMin, yMax);
            p.setPen(QPen(QColor(QString::fromStdString(profile_.grid_color)), 1.0));
            p.drawLine(QPointF(panel.left(), sy), QPointF(panel.right(), sy));
            if (col == 0) {
                p.setPen(textCol);
                p.drawText(QRectF(panel.left() - 58.0, sy - 8.0, 54.0, 16.0), Qt::AlignRight | Qt::AlignVCenter, fmt_tick(v, step));
            }
        });
        p.setBrush(Qt::NoBrush);
        p.setPen(QPen(QColor(QString::fromStdString(profile_.axis_color)), 1.0));
        p.drawRect(panel);
        p.save();
        p.setClipRect(panel);
        const QColor c = seriesColor(si, s);
        p.setPen(QPen(c.darker(120), 0.8));
        p.setBrush(c);
        const double r = std::max(2.0, s.marker_size * 0.5);
        for (std::size_t i = 0; i < s.x.size() && i < s.y.size(); ++i) {
            if (!is_finite_d(s.x[i]) || !is_finite_d(s.y[i])) continue;
            const QPointF pt(map_x(s.x[i], panel, xMin, xMax), map_y(s.y[i], panel, yMin, yMax));
            p.drawEllipse(pt, r, r);
            if (hoverOut) {
                hoverOut->push_back({pt, QStringLiteral("%1: (%2, %3)")
                    .arg(QString::fromStdString(s.name), fmt_num(s.x[i]), fmt_num(s.y[i]))});
            }
        }
        p.restore();
    }
    p.setFont(QFont(QString::fromStdString(profile_.font_family), profile_.axis_font_size, QFont::Medium));
    p.setPen(textCol);
    p.drawText(QRectF(whole.left(), whole.bottom() + 18.0, whole.width(), 20.0), Qt::AlignCenter,
               QString::fromStdString(spec_.x_label));
    p.save();
    p.translate(whole.left() - 58.0, whole.center().y());
    p.rotate(-90.0);
    p.drawText(QRectF(-whole.height() * 0.5, -10.0, whole.height(), 20.0), Qt::AlignCenter,
               QString::fromStdString(spec_.y_label));
    p.restore();
}

void PlotCanvasWidget::drawDiagram(QPainter& p, const QRectF& area,
                                   std::vector<HoverPoint>* hoverOut) const {
    // Series of facial features scaled to 0..1 are Chernoff faces; anything else
    // (cause-and-effect, Euler) is plain geometry.
    const bool faces = std::all_of(spec_.series.begin(), spec_.series.end(), [](const auto& s) {
        return s.kind == st::engine::PlotKind::Radar && s.labels.size() == s.y.size() && !s.y.empty();
    }) && spec_.series[0].labels[0] == "Face Height";
    if (!faces) {
        // Polylines, points and texts in data coordinates: equal aspect, no axes.
        double x0 = 0, x1 = 1, y0 = 0, y1 = 1;
        computeAutoBounds(x0, x1, y0, y1);
        const double k = std::min(area.width() / (x1 - x0), area.height() / (y1 - y0));
        const auto to_px = [&](double x, double y) {
            return area.center() + QPointF((x - 0.5 * (x0 + x1)) * k, (0.5 * (y0 + y1) - y) * k);
        };
        p.setFont(QFont(QString::fromStdString(profile_.font_family), profile_.label_font_size));
        for (std::size_t si = 0; si < spec_.series.size(); ++si) {
            const auto& s = spec_.series[si];
            const QColor c = seriesColor(si, s);
            const bool line = s.kind == st::engine::PlotKind::Line || s.show_line;
            const std::size_t m = std::min(s.x.size(), s.y.size());
            QPainterPath path;
            bool started = false;
            for (std::size_t i = 0; line && i < m; ++i) {
                if (!is_finite_d(s.x[i]) || !is_finite_d(s.y[i])) { started = false; continue; }
                if (started) path.lineTo(to_px(s.x[i], s.y[i]));
                else path.moveTo(to_px(s.x[i], s.y[i]));
                started = true;
            }
            p.setPen(QPen(c, std::max(1.0, s.line_width), parse_pen_style(s.line_style)));
            p.setBrush(Qt::NoBrush);
            p.drawPath(path);
            const double r = std::max(2.0, s.marker_size * 0.55);
            for (std::size_t i = 0; i < m; ++i) {
                if (!is_finite_d(s.x[i]) || !is_finite_d(s.y[i])) continue;
                const QPointF pt = to_px(s.x[i], s.y[i]);
                if (s.show_markers) {
                    p.setPen(QPen(c.darker(120), 0.8));
                    p.setBrush(c);
                    p.drawEllipse(pt, r, r);
                }
                if (i < s.labels.size() && !s.labels[i].empty()) {
                    const QString text = QString::fromStdString(s.labels[i]);
                    p.setPen(QColor(QString::fromStdString(profile_.text_color)));
                    if (s.show_markers || line) {
                        p.drawText(QRectF(pt.x() + r + 3.0, pt.y() - 18.0, 260.0, 18.0),
                                   Qt::AlignLeft | Qt::AlignVCenter, text);
                    } else {
                        const QRectF box(pt.x() - 130.0, pt.y() - 9.0, 260.0, 18.0);
                        p.setPen(QColor(255, 255, 255, 190));  // a light halo: contour labels lie on their line
                        for (const auto& [dx, dy] : {std::pair{-1.0, 0.0}, {1.0, 0.0}, {0.0, -1.0}, {0.0, 1.0}}) p.drawText(box.translated(dx, dy), Qt::AlignCenter, text);
                        p.setPen(QColor(QString::fromStdString(profile_.text_color)));
                        p.drawText(box, Qt::AlignCenter, text);
                    }
                    if (hoverOut) hoverOut->push_back({pt, text});
                }
            }
        }
        return;
    }
    const std::size_t n = spec_.series.size();
    const auto nCols = static_cast<std::size_t>(
        std::ceil(std::sqrt(static_cast<double>(n) * area.width() / std::max(1.0, area.height()))));
    const std::size_t nRows = (n + nCols - 1) / nCols;
    const double cw = area.width() / static_cast<double>(nCols);
    const double ch = area.height() / static_cast<double>(nRows);
    p.setFont(QFont(QString::fromStdString(profile_.font_family), profile_.label_font_size));
    for (std::size_t si = 0; si < n; ++si) {
        const auto& s = spec_.series[si];
        // A feature without a variable stays at its middle value.
        const auto f = [&](const char* name) {
            for (std::size_t i = 0; i < s.labels.size(); ++i) {
                if (s.labels[i] == name && is_finite_d(s.y[i])) return std::clamp(s.y[i], 0.0, 1.0);
            }
            return 0.5;
        };
        const QRectF cell(area.left() + static_cast<double>(si % nCols) * cw,
                          area.top() + static_cast<double>(si / nCols) * ch, cw, ch - 16.0);
        const double u = std::min(cell.width(), cell.height()) * 0.5;
        const QPointF c = cell.center();
        const double fw = u * (0.55 + 0.35 * f("Face Width"));
        const double fh = u * (0.60 + 0.35 * f("Face Height"));
        const QColor line = seriesColor(si, s).darker(130);
        QColor skin = seriesColor(si, s);
        skin.setAlpha(45);
        p.setPen(QPen(line, 1.6));
        p.setBrush(skin);
        const double ear = u * (0.05 + 0.12 * f("Ear Size"));
        p.drawEllipse(QPointF(c.x() - fw, c.y()), ear, ear * 1.4);
        p.drawEllipse(QPointF(c.x() + fw, c.y()), ear, ear * 1.4);
        p.drawEllipse(c, fw, fh);
        const double ex = fw * (0.28 + 0.24 * f("Eye Spacing"));
        const double ey = c.y() - fh * 0.22;
        const double er = u * (0.06 + 0.09 * f("Eye Size"));
        const double slant = er * 1.6 * (f("Eyebrow Slant") - 0.5);
        for (const double side : {-1.0, 1.0}) {
            const QPointF eye(c.x() + side * ex, ey);
            p.setBrush(Qt::white);
            p.drawEllipse(eye, er, er * 0.75);
            p.setBrush(line);
            const double pr = er * (0.2 + 0.45 * f("Pupil Size"));
            p.drawEllipse(eye, pr, pr);
            p.drawLine(QPointF(eye.x() - side * er, ey - er * 1.5 + slant),
                       QPointF(eye.x() + side * er, ey - er * 1.5 - slant));
        }
        const double nose = fh * (0.10 + 0.22 * f("Nose Length"));
        p.drawLine(QPointF(c.x(), c.y() - nose * 0.4), QPointF(c.x(), c.y() + nose * 0.6));
        const double mw = fw * (0.22 + 0.38 * f("Mouth Width"));
        const double my = c.y() + fh * 0.48;
        const double smile = fh * 0.36 * (f("Mouth Smile") - 0.5);
        QPainterPath mouth(QPointF(c.x() - mw, my - smile * 0.5));
        mouth.quadTo(QPointF(c.x(), my + smile * 1.5), QPointF(c.x() + mw, my - smile * 0.5));
        p.setBrush(Qt::NoBrush);
        p.drawPath(mouth);
        p.setPen(QColor(QString::fromStdString(profile_.text_color)));
        p.drawText(QRectF(cell.left(), cell.bottom(), cell.width(), 15.0), Qt::AlignCenter,
                   QString::fromStdString(s.name));
        if (hoverOut) {
            QString tip = QString::fromStdString(s.name);
            for (std::size_t i = 0; i < s.y.size(); ++i) {
                tip += QStringLiteral("\n%1: %2").arg(QString::fromStdString(s.labels[i]), fmt_num(s.y[i]));
            }
            hoverOut->push_back({c, tip});
        }
    }
}

}  // namespace st::ui
