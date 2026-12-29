#pragma once
// =============================================================================
//  st/ui/image_pane.hpp — Pictures written by user scripts
// =============================================================================

#include "st/engine/output.hpp"

#include <QByteArray>
#include <QImage>
#include <QString>
#include <QWidget>

namespace st::ui {

struct DecodedImage {
    QImage image;    // null: see `error`
    QByteArray svg;  // the cleaned document, for SVG images
    QString error;
};

// The bytes are untrusted: size limits apply, and SVG loses everything that refers to
// something outside the document before it is drawn.
[[nodiscard]] DecodedImage decodeImage(const st::engine::ImageOutput& source);

// Shows the picture scaled to fit, or the reason why it cannot be shown.
class ImagePane : public QWidget {
    Q_OBJECT
public:
    explicit ImagePane(const st::engine::ImageOutput& source, QWidget* parent = nullptr);

    [[nodiscard]] bool ok() const { return !decoded_.image.isNull(); }
    [[nodiscard]] const QString& message() const { return decoded_.error; }
    [[nodiscard]] const QImage& image() const { return decoded_.image; }
    [[nodiscard]] bool isSvg() const { return !decoded_.svg.isEmpty(); }
    // SVG when the name ends in .svg (only for SVG images), else PNG.
    [[nodiscard]] bool save(const QString& path) const;

    [[nodiscard]] QSize sizeHint() const override { return {480, 360}; }

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    DecodedImage decoded_;
};

}  // namespace st::ui
