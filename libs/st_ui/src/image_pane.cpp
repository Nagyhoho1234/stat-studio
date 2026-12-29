#include "st/ui/image_pane.hpp"

#include <QBuffer>
#include <QHash>
#include <QImageReader>
#include <QPainter>
#include <QRegularExpression>
#include <QSaveFile>
#include <QSvgRenderer>
#include <QXmlStreamReader>
#include <QXmlStreamWriter>

#include <algorithm>
#include <cmath>
#include <vector>

namespace st::ui {

namespace {

constexpr std::size_t kMaxBytes = 32u * 1024u * 1024u;
constexpr qint64 kMaxPixels = 64'000'000;
constexpr int kMaxSvgDepth = 200;
constexpr double kMaxSvgElements = 2e6;  // after expanding <use>
constexpr double kSvgLongSide = 1600.0;
const QString kXlink = QStringLiteral("http://www.w3.org/1999/xlink");

// Elements drawn when a referenced element is expanded.
struct Node {
    double own{0.0};
    std::vector<QString> uses;
    double total{-1.0};
    bool open{false};
};

[[nodiscard]] double expanded(QHash<QString, Node>& nodes, const QString& id, int depth) {
    const auto it = nodes.find(id);
    if (it == nodes.end()) return 0.0;
    if (it->open || depth > kMaxSvgDepth) return kMaxSvgElements * 2.0;  // refers to itself
    if (it->total >= 0.0) return it->total;
    it->open = true;
    double sum = it->own;
    const auto uses = it->uses;
    for (const auto& u : uses) sum = std::min(sum + expanded(nodes, u, depth + 1), kMaxSvgElements * 2.0);
    const auto again = nodes.find(id);
    again->open = false;
    again->total = sum;
    return sum;
}

// True when every url(...) in `value` points into the document.
[[nodiscard]] bool only_local_urls(const QString& value) {
    static const QRegularExpression url(QStringLiteral("url\\s*\\(\\s*['\"]?\\s*(.?)"),
                                        QRegularExpression::CaseInsensitiveOption |
                                            QRegularExpression::DotMatchesEverythingOption);
    auto it = url.globalMatch(value);
    while (it.hasNext()) if (it.next().captured(1) != QStringLiteral("#")) return false;
    // Escapes could hide a url() or an @import from this check.
    return !value.contains(QLatin1Char('\\')) && !value.contains(QStringLiteral("@import"), Qt::CaseInsensitive);
}

// Copies the document without references to other files, scripts and event handlers.
// Empty when it is not a usable SVG document.
[[nodiscard]] QByteArray clean_svg(const QByteArray& bytes, QString& error) {
    static const QRegularExpression ref(QStringLiteral("url\\s*\\(\\s*['\"]?\\s*#([^)'\"]*)"),
                                        QRegularExpression::CaseInsensitiveOption);
    static const QRegularExpression embedded(QStringLiteral("^\\s*data:image/(png|jpe?g);"),
                                             QRegularExpression::CaseInsensitiveOption);
    QXmlStreamReader in(bytes);
    QByteArray result;
    QXmlStreamWriter out(&result);
    QHash<QString, Node> nodes;
    const QString root = QStringLiteral("\n");  // cannot be an id
    std::vector<QString> open{root};             // enclosing elements with an id
    std::vector<bool> named;
    bool style = false;
    bool first = true;
    while (!in.atEnd()) {
        switch (in.readNext()) {
            case QXmlStreamReader::DTD:
                if (!in.entityDeclarations().isEmpty()) {
                    error = QStringLiteral("it defines XML entities");
                    return {};
                }
                break;  // left out: it may name an external file
            case QXmlStreamReader::StartElement: {
                const QString name = in.name().toString();
                if (first && name != QStringLiteral("svg")) {
                    error = QStringLiteral("it is not an SVG document");
                    return {};
                }
                first = false;
                const auto attributes = in.attributes();
                const auto outside = [&]() {  // a picture or copy from anywhere else
                    const bool image = name == QStringLiteral("image");
                    if (!image && name != QStringLiteral("use")) return false;
                    return std::none_of(attributes.begin(), attributes.end(), [&](const auto& a) {
                        const QString value = a.value().toString();
                        return a.name() == QStringLiteral("href") &&
                               (image ? embedded.match(value).hasMatch() : value.trimmed().startsWith(QLatin1Char('#')));
                    });
                };
                if (name == QStringLiteral("script") || name == QStringLiteral("foreignObject") || outside()) {
                    in.skipCurrentElement();
                    break;
                }
                if (named.size() >= static_cast<std::size_t>(kMaxSvgDepth)) {
                    error = QStringLiteral("it is nested too deeply");
                    return {};
                }
                const QString id = attributes.value(QLatin1String("id")).toString();
                named.push_back(!id.isEmpty());
                if (!id.isEmpty()) {
                    if (id != open.back()) nodes[open.back()].uses.push_back(id);  // drawn in place too
                    open.push_back(id);
                }
                nodes[open.back()].own += 1.0;
                // QSvgRenderer looks for these very prefixes.
                if (named.size() == 1) out.writeDefaultNamespace(QStringLiteral("http://www.w3.org/2000/svg"));
                out.writeStartElement(in.namespaceUri().toString(), name);
                if (named.size() == 1) out.writeNamespace(kXlink, QStringLiteral("xlink"));
                style = name == QStringLiteral("style");
                for (const auto& a : attributes) {
                    const QString key = a.name().toString();
                    const QString value = a.value().toString();
                    if (key.startsWith(QStringLiteral("on"), Qt::CaseInsensitive) || key == QStringLiteral("base")) continue;
                    if (key == QStringLiteral("href")) {
                        const QString target = value.trimmed();
                        if (target.startsWith(QLatin1Char('#'))) {
                            nodes[open.back()].uses.push_back(target.mid(1));
                        } else if (name != QStringLiteral("image") || !embedded.match(value).hasMatch()) {
                            continue;
                        }
                    } else if (!only_local_urls(value)) {
                        continue;
                    }
                    auto it = ref.globalMatch(value);
                    while (it.hasNext()) nodes[open.back()].uses.push_back(it.next().captured(1).trimmed());
                    if (key == QStringLiteral("href")) out.writeAttribute(kXlink, key, value);
                    else if (a.namespaceUri().isEmpty()) out.writeAttribute(key, value);
                    else out.writeAttribute(a.namespaceUri().toString(), key, value);
                }
                break;
            }
            case QXmlStreamReader::EndElement:
                out.writeEndElement();
                style = false;
                if (named.back()) open.pop_back();
                named.pop_back();
                break;
            case QXmlStreamReader::Characters:
                if (!style || only_local_urls(in.text().toString())) out.writeCharacters(in.text().toString());
                break;
            default:
                break;
        }
    }
    if (in.hasError() || first) {
        error = QStringLiteral("it is damaged");
        return {};
    }
    if (expanded(nodes, root, 0) > kMaxSvgElements) {
        error = QStringLiteral("it is too complex");
        return {};
    }
    return result;
}

}  // namespace

DecodedImage decodeImage(const st::engine::ImageOutput& source) {
    DecodedImage out;
    const auto fail = [&](const QString& why) {
        out.image = {};
        out.svg.clear();
        out.error = QStringLiteral("This image cannot be shown: %1.").arg(why);
        return out;
    };
    if (source.bytes.size() > kMaxBytes) return fail(QStringLiteral("it is larger than 32 MB"));
    QByteArray bytes(source.bytes.data(), static_cast<qsizetype>(source.bytes.size()));

    if (source.mime == "image/png") {
        QBuffer buffer(&bytes);
        buffer.open(QIODevice::ReadOnly);
        QImageReader reader(&buffer, "png");
        reader.setAutoDetectImageFormat(false);
        const QSize size = reader.size();
        if (!size.isValid() || size.isEmpty()) return fail(QStringLiteral("it is not a valid PNG file"));
        if (static_cast<qint64>(size.width()) * size.height() > kMaxPixels) {
            return fail(QStringLiteral("it has more than 64 million pixels"));
        }
        if (!reader.read(&out.image)) return fail(QStringLiteral("it is damaged"));
        return out;
    }
    if (source.mime == "image/svg+xml") {
        QString why;
        out.svg = clean_svg(bytes, why);
        if (out.svg.isEmpty()) return fail(why);
        QSvgRenderer renderer(out.svg);
        QSizeF size = renderer.isValid() ? QSizeF(renderer.defaultSize()) : QSizeF();
        if (size.isEmpty()) size = renderer.viewBoxF().size();
        if (!renderer.isValid() || size.isEmpty() || !std::isfinite(size.width()) || !std::isfinite(size.height())) {
            return fail(QStringLiteral("it is not a valid SVG document"));
        }
        const double scale = kSvgLongSide / std::max(size.width(), size.height());
        out.image = QImage(std::max(1, qRound(size.width() * scale)), std::max(1, qRound(size.height() * scale)),
                           QImage::Format_ARGB32_Premultiplied);
        out.image.fill(Qt::white);
        QPainter p(&out.image);
        p.setRenderHint(QPainter::Antialiasing);
        renderer.render(&p);
        return out;
    }
    return fail(QStringLiteral("the type '%1' is not supported").arg(QString::fromStdString(source.mime)));
}

ImagePane::ImagePane(const st::engine::ImageOutput& source, QWidget* parent)
    : QWidget(parent), decoded_(decodeImage(source)) {
    setMinimumSize(200, 150);
}

bool ImagePane::save(const QString& path) const {
    if (!ok()) return false;
    QSaveFile file(path);
    if (!file.open(QIODevice::WriteOnly)) return false;
    if (path.endsWith(QStringLiteral(".svg"), Qt::CaseInsensitive)) {
        if (!isSvg() || file.write(decoded_.svg) != decoded_.svg.size()) return false;
    } else if (!decoded_.image.save(&file, "PNG")) {
        return false;
    }
    return file.commit();
}

void ImagePane::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), Qt::white);
    if (!ok()) {
        p.setPen(QColor("#475569"));
        p.drawText(rect().adjusted(16, 16, -16, -16), Qt::AlignCenter | Qt::TextWordWrap, decoded_.error);
        return;
    }
    const QSize fit = decoded_.image.size().scaled(size(), Qt::KeepAspectRatio);
    p.setRenderHint(QPainter::SmoothPixmapTransform);
    p.drawImage(QRect(QPoint((width() - fit.width()) / 2, (height() - fit.height()) / 2), fit), decoded_.image);
}

}  // namespace st::ui
