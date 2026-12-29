#include "st/ui/prompts.hpp"

#include "st/app/app_service.hpp"

#include <QCoreApplication>
#include <QFileDialog>
#include <QFileInfo>
#include <QInputDialog>
#include <QMessageBox>
#include <QPushButton>
#include <QRegularExpression>

#include <cmath>

namespace st::ui {

namespace {

constexpr auto kLastFolder = "lastFolder";

[[nodiscard]] QString lastFolder() {
    const auto s = appSettings();
    return s ? s->value(QLatin1String(kLastFolder)).toString() : QString();
}

QString rememberFolder(const QString& path, bool isFolder = false) {
    if (!path.isEmpty()) {
        if (const auto s = appSettings()) {
            s->setValue(QLatin1String(kLastFolder), isFolder ? path : QFileInfo(path).absolutePath());
        }
    }
    return path;
}

}  // namespace

Prompts defaultPrompts() {
    Prompts p;
    p.warn = [](QWidget* w, const QString& title, const QString& text) {
        QMessageBox box(QMessageBox::Warning, title, text, QMessageBox::Ok, w);
        box.setTextFormat(Qt::PlainText);
        box.exec();
    };
    p.info = [](QWidget* w, const QString& title, const QString& text) {
        QMessageBox::information(w, title, text);
    };
    p.choose = [](QWidget* w, const QString& title, const QString& text, const QStringList& buttons) {
        QMessageBox box(QMessageBox::Question, title, text, QMessageBox::NoButton, w);
        box.setTextFormat(Qt::PlainText);
        QList<QPushButton*> added;
        for (const auto& b : buttons) {
            const bool last = added.size() + 1 == buttons.size();
            added.push_back(box.addButton(b, last ? QMessageBox::RejectRole : QMessageBox::AcceptRole));
        }
        box.setDefaultButton(added.front());
        box.setEscapeButton(added.back());
        box.exec();
        for (int i = 0; i < added.size(); ++i) {
            if (box.clickedButton() == added[i]) return i;
        }
        return static_cast<int>(buttons.size()) - 1;
    };
    p.openFile = [](QWidget* w, const QString& title, const QString& filter) {
        return rememberFolder(QFileDialog::getOpenFileName(w, title, lastFolder(), filter));
    };
    p.saveFile = [](QWidget* w, const QString& title, const QString& filter) {
        QString chosen;
        QString path = QFileDialog::getSaveFileName(w, title, lastFolder(), filter, &chosen);
        // The dialog asked about the name as typed, not about the one with the extension.
        static const QRegularExpression pattern(QStringLiteral("\\*(\\.\\w+)"));
        auto type = pattern.match(chosen);
        if (!type.hasMatch()) type = pattern.match(filter);  // "All Files"
        const QString full = withExtension(path, type.captured(1));
        if (full != path && QFileInfo::exists(full) &&
            !prompts().confirm(w, title, QStringLiteral("%1 already exists. Replace it?").arg(QFileInfo(full).fileName()),
                               QStringLiteral("Replace"))) {
            path.clear();
        } else {
            path = full;
        }
        return rememberFolder(path);
    };
    p.openDir = [](QWidget* w, const QString& title) {
        return rememberFolder(QFileDialog::getExistingDirectory(w, title, lastFolder()), true);
    };
    p.getText = [](QWidget* w, const QString& title, const QString& label,
                   const QString& initial) -> std::optional<QString> {
        bool ok = false;
        const QString s = QInputDialog::getText(w, title, label, QLineEdit::Normal, initial, &ok);
        if (!ok) return std::nullopt;
        return s;
    };
    p.getItem = [](QWidget* w, const QString& title, const QString& label,
                   const QStringList& items) -> std::optional<QString> {
        bool ok = false;
        const QString s = QInputDialog::getItem(w, title, label, items, 0, false, &ok);
        if (!ok) return std::nullopt;
        return s;
    };
    p.exec = [](QDialog& d) { return d.exec(); };
    return p;
}

Prompts& prompts() {
    static Prompts p = defaultPrompts();
    return p;
}

std::unique_ptr<QSettings> appSettings() {
    if (QCoreApplication::organizationName().isEmpty()) return nullptr;
    return std::make_unique<QSettings>();
}

std::filesystem::path toPath(const QString& path) {
    return st::app::path_from_utf8(path.toStdString());
}

QString withExtension(const QString& path, const QString& extension) {
    if (path.isEmpty() || !QFileInfo(path).suffix().isEmpty()) return path;
    return path + extension;
}

std::optional<double> parseNumber(const QString& text, const QLocale& locale) {
    bool ok = false;
    double v = text.trimmed().toDouble(&ok);
    if (!ok) {
        QLocale strict = locale;
        // "1,234" must not silently become 1234.
        strict.setNumberOptions(QLocale::RejectGroupSeparator);
        v = strict.toDouble(text.trimmed(), &ok);
    }
    if (!ok || !std::isfinite(v)) return std::nullopt;
    return v;
}

QString literalLabel(const QString& text) {
    QString s = text;
    return s.replace(QLatin1Char('&'), QStringLiteral("&&"));
}

QString literalLabel(const std::string& utf8) { return literalLabel(QString::fromStdString(utf8)); }

}  // namespace st::ui
