#pragma once
// =============================================================================
//  st/ui/look.hpp — Colours, window sizes and keyboard access shared by all windows
// =============================================================================

#include <QPlainTextEdit>
#include <QSize>
#include <QString>
#include <QToolBar>
#include <QWidget>

namespace st::ui {

// StatStudio draws dark text on light backgrounds everywhere, plots and reports
// included. This keeps Windows' dark mode from mixing in its white text.
void useLightColors();

// Largest size of a window's contents on the screen `w` is going to appear on.
[[nodiscard]] QSize roomOnScreen(const QWidget& w);

// Gives a window its usual size, or less on a small or highly magnified screen.
void resizeToFit(QWidget& w, const QSize& usual);

// Qt leaves tool bar buttons out of the Tab order.
void makeKeyboardAccessible(QToolBar& bar);

// Tab belongs to the text of a program; Ctrl+Tab and Ctrl+Shift+Tab leave the editor.
void leaveWithCtrlTab(QPlainTextEdit& edit);

// Tab title for `text`: cut with an ellipsis when long, '&' shown as it is.
[[nodiscard]] QString tabTitle(const QString& text);

}  // namespace st::ui
