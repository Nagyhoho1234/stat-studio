#pragma once
// =============================================================================
//  st/ui/prompts.hpp — Message boxes, file dialogs and settings in one place, so
//  that tests can replace everything that would wait for the user
// =============================================================================

#include <QDialog>
#include <QLocale>
#include <QSettings>
#include <QString>
#include <QStringList>
#include <QWidget>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>

namespace st::ui {

struct Prompts {
    std::function<void(QWidget*, const QString& title, const QString& text)> warn;
    std::function<void(QWidget*, const QString& title, const QString& text)> info;
    // Index of the button pressed; the last button is also Escape / window close.
    std::function<int(QWidget*, const QString& title, const QString& text, const QStringList& buttons)> choose;
    // File functions return an empty string when cancelled.
    std::function<QString(QWidget*, const QString& title, const QString& filter)> openFile;
    std::function<QString(QWidget*, const QString& title, const QString& filter)> saveFile;
    std::function<QString(QWidget*, const QString& title)> openDir;
    std::function<std::optional<QString>(QWidget*, const QString& title, const QString& label,
                                         const QString& initial)> getText;
    std::function<std::optional<QString>(QWidget*, const QString& title, const QString& label,
                                         const QStringList& items)> getItem;
    std::function<int(QDialog&)> exec;

    [[nodiscard]] bool confirm(QWidget* parent, const QString& title, const QString& text,
                               const QString& accept) const {
        return choose(parent, title, text, {accept, QStringLiteral("Cancel")}) == 0;
    }
};

// The active set; assign members (or the whole struct) to replace them.
[[nodiscard]] Prompts& prompts();
[[nodiscard]] Prompts defaultPrompts();

// Per-user settings, or nullptr when no organization name is set (tests, self-test).
[[nodiscard]] std::unique_ptr<QSettings> appSettings();

[[nodiscard]] std::filesystem::path toPath(const QString& path);

// `path` with `extension` (".png") appended when it has none.
[[nodiscard]] QString withExtension(const QString& path, const QString& extension);

// Finite number written with a decimal point or in the user's locale.
[[nodiscard]] std::optional<double> parseNumber(const QString& text, const QLocale& locale = QLocale());

// Text for menus, tabs and check boxes, where a single '&' marks a shortcut.
[[nodiscard]] QString literalLabel(const QString& text);
[[nodiscard]] QString literalLabel(const std::string& utf8);

}  // namespace st::ui
