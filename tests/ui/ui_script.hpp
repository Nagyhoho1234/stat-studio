#pragma once
// Answers for StatStudio's dialogs, so that no test ever waits for a user.

#include "st/app/app_service.hpp"
#include "st/ui/prompts.hpp"

#include <QCoreApplication>
#include <QDialog>
#include <QLineEdit>
#include <QPixmap>
#include <QTest>

#include <functional>
#include <map>
#include <optional>
#include <vector>

namespace st::ui::test {

// Answers for the dialogs, and a record of what was shown.
struct Script {
    QStringList warnings;
    QStringList questions;
    int choice{0};
    QString openPath, savePath;
    QStringList texts, items;                  // consumed front to back
    std::function<int(QDialog&)> exec = [](QDialog&) { return int(QDialog::Rejected); };

    Script() {
        auto& p = prompts();
        p.warn = [this](QWidget*, const QString&, const QString& t) { warnings << t; };
        p.info = [](QWidget*, const QString&, const QString&) {};
        p.choose = [this](QWidget*, const QString&, const QString& t, const QStringList&) {
            questions << t;
            return choice;
        };
        p.openFile = [this](QWidget*, const QString&, const QString&) { return openPath; };
        p.saveFile = [this](QWidget*, const QString&, const QString&) { return savePath; };
        p.openDir = [this](QWidget*, const QString&) { return openPath; };
        p.getText = [this](QWidget*, const QString&, const QString&, const QString&) -> std::optional<QString> {
            if (texts.isEmpty()) return std::nullopt;
            return texts.takeFirst();
        };
        p.getItem = [this](QWidget*, const QString&, const QString&, const QStringList& all) -> std::optional<QString> {
            if (items.isEmpty()) return std::nullopt;
            const QString want = items.takeFirst();
            for (const auto& i : all) if (i.contains(want)) return i;
            return std::nullopt;
        };
        p.exec = [this](QDialog& d) { return exec(d); };
    }
    ~Script() { prompts() = defaultPrompts(); }
    Script(const Script&) = delete;
    Script& operator=(const Script&) = delete;
};

inline void put(st::app::AppService& app, std::size_t sheet, std::vector<st::model::Column> cols) {
    QVERIFY(app.apply_sheet_edit(sheet, "Fill", [&](st::model::Datasheet& s) { s.columns = std::move(cols); }));
}

[[nodiscard]] inline const st::model::Datasheet& sheet(const st::app::AppService& app, std::size_t i = 0) { return app.session().databook.sheet(i); }

// Fills the input dialog and presses OK.
[[nodiscard]] inline int fill(QDialog& d, const std::map<QString, QString>& values) {
    for (const auto& [key, text] : values) d.findChild<QLineEdit*>(key)->setText(text);
    d.accept();
    return d.result();
}

[[nodiscard]] inline QString qs(const std::string& s) { return QString::fromStdString(s); }

// With ST_SHOTS=<folder> a picture of the window goes there.
inline void shot(QWidget& w, const QString& name) {
    const QString dir = qEnvironmentVariable("ST_SHOTS");
    if (dir.isEmpty()) return;
    QCoreApplication::processEvents();
    const QString file = QStringLiteral("%1/%2@%3.png").arg(dir, name).arg(w.devicePixelRatio());
    if (!w.grab().save(file)) qWarning("%s was not written", qPrintable(file));
}

}  // namespace st::ui::test
