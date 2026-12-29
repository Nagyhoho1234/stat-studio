#include "st/ui/look.hpp"

#include "st/ui/prompts.hpp"

#include <QAction>
#include <QApplication>
#include <QGuiApplication>
#include <QKeyEvent>
#include <QPalette>
#include <QScreen>
#include <QShortcut>
#include <QStyleHints>

#include <tuple>

namespace st::ui {

namespace {

// Title bar and borders, which availableGeometry() does not account for.
constexpr QSize kFrame(16, 40);

}  // namespace

void useLightColors() {
    QGuiApplication::styleHints()->setColorScheme(Qt::ColorScheme::Light);

    const QColor text("#0F172A");
    QPalette p(QColor("#E2E8F0"), QColor("#F8FAFC"));
    for (const auto role : {QPalette::WindowText, QPalette::Text, QPalette::ButtonText, QPalette::ToolTipText}) {
        p.setColor(role, text);
    }
    p.setColor(QPalette::Base, Qt::white);
    p.setColor(QPalette::AlternateBase, QColor("#F8FAFC"));
    p.setColor(QPalette::ToolTipBase, Qt::white);
    p.setColor(QPalette::PlaceholderText, QColor("#64748B"));
    p.setColor(QPalette::Highlight, QColor("#2563EB"));
    p.setColor(QPalette::Accent, QColor("#2563EB"));
    p.setColor(QPalette::HighlightedText, Qt::white);
    p.setColor(QPalette::Link, QColor("#1D4ED8"));
    p.setColor(QPalette::LinkVisited, QColor("#6D28D9"));
    for (const auto role : {QPalette::WindowText, QPalette::Text, QPalette::ButtonText}) {
        p.setColor(QPalette::Disabled, role, QColor("#94A3B8"));
    }
    QApplication::setPalette(p);
}

QSize roomOnScreen(const QWidget& w) {
    const QScreen* screen = w.parentWidget() ? w.parentWidget()->screen() : w.screen();
    if (!screen) screen = QGuiApplication::primaryScreen();
    return screen ? screen->availableSize() - kFrame : QSize(QWIDGETSIZE_MAX, QWIDGETSIZE_MAX);
}

void resizeToFit(QWidget& w, const QSize& usual) { w.resize(usual.boundedTo(roomOnScreen(w))); }

void makeKeyboardAccessible(QToolBar& bar) {
    for (auto* action : bar.actions()) {
        if (auto* button = bar.widgetForAction(action); button && !action->isSeparator()) {
            button->setFocusPolicy(Qt::TabFocus);
        }
    }
}

void leaveWithCtrlTab(QPlainTextEdit& edit) {
    for (const auto& [keys, tab, modifier] : {std::tuple{Qt::CTRL | Qt::Key_Tab, Qt::Key_Tab, Qt::NoModifier},
                                              {Qt::CTRL | Qt::SHIFT | Qt::Key_Backtab, Qt::Key_Backtab, Qt::ShiftModifier}}) {
        auto* leave = new QShortcut(QKeySequence(keys), &edit, nullptr, nullptr, Qt::WidgetShortcut);
        QObject::connect(leave, &QShortcut::activated, &edit, [&edit, tab, modifier]() {
            edit.setTabChangesFocus(true);
            QKeyEvent press(QEvent::KeyPress, tab, modifier);
            QCoreApplication::sendEvent(&edit, &press);
            edit.setTabChangesFocus(false);
        });
    }
}

QString tabTitle(const QString& text) {
    constexpr qsizetype kMax = 28;
    return literalLabel(text.size() <= kMax ? text : text.left(kMax - 1).trimmed() + QChar(0x2026));
}

}  // namespace st::ui
