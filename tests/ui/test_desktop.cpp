// =============================================================================
//  tests/ui/test_desktop.cpp — The application as a user meets it: every menu entry
//  and dialog, small and magnified screens, dark mode, and the keyboard alone.
//  Offscreen. With ST_SHOTS=<folder> the windows are also saved there as PNG files.
// =============================================================================

#include "ui_script.hpp"

#include "st/ui/analysis_window.hpp"
#include "st/ui/job_runner.hpp"
#include "st/ui/look.hpp"
#include "st/ui/main_window.hpp"
#include "st/ui/procedure_dialogs.hpp"

#include <QApplication>
#include <QBuffer>
#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFontDatabase>
#include <QHeaderView>
#include <QLabel>
#include <QMenu>
#include <QMenuBar>
#include <QPlainTextEdit>
#include <QProcess>
#include <QProgressBar>
#include <QScreen>
#include <QScrollArea>
#include <QScrollBar>
#include <QSettings>
#include <QSignalSpy>
#include <QStatusBar>
#include <QTableWidget>
#include <QTemporaryDir>
#include <QTextBrowser>
#include <QTimer>
#include <QToolBar>
#include <QToolButton>

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

using st::app::AppService;
using st::engine::InputFieldSpec;
using st::engine::InputKind;
using st::engine::OptionKind;
using st::engine::OptionSpec;
using st::model::Column;
using namespace st::ui;
using namespace st::ui::test;

namespace {

// ---- Data that suits most procedures -------------------------------------------

constexpr std::size_t kRows = 60;

[[nodiscard]] std::vector<Column> sampleColumns() {
    std::vector<Column> cols;
    auto num = [&](const char* name, auto f) {
        std::vector<double> v;
        for (std::size_t i = 0; i < kRows; ++i) v.push_back(f(static_cast<double>(i)));
        cols.push_back(Column::make_numeric(name, std::move(v)));
    };
    auto text = [&](const char* name, auto f) {
        std::vector<std::string> v;
        for (std::size_t i = 0; i < kRows; ++i) v.push_back(f(i));
        cols.push_back(Column::make_text(name, std::move(v)));
    };
    auto noise = [](double i, double k) { return std::sin(i * i * k + i) + 0.5 * std::cos(7.0 * i * k); };
    num("X1", [&](double i) { return 1.0 + 0.5 * i + 0.3 * noise(i, 0.7); });
    num("X2", [&](double i) { return 5.0 + 4.0 * std::sin(0.35 * i) + 0.4 * noise(i, 1.3); });
    num("X3", [&](double i) { return 10.0 + 3.0 * std::cos(0.25 * i) + 0.5 * noise(i, 0.9); });
    num("Y", [&](double i) { return 6.0 + 0.9 * i - 2.0 * std::sin(0.35 * i) + 0.8 * noise(i, 1.9); });
    num("A", [&](double i) { return 50.0 + 4.0 * noise(i, 0.31); });
    num("B", [&](double i) { return 53.0 + 4.0 * noise(i, 0.53); });
    num("Time", [](double i) { return i + 1.0; });
    num("Censor", [](double i) { return std::fmod(i, 4.0) == 3.0 ? 1.0 : 0.0; });
    num("Defects", [](double i) { return std::fmod(i * 7.0, 5.0); });
    num("Total", [](double i) { return 20.0 + 2.0 * std::fmod(i, 5.0); });
    num("Subgroup", [](double i) { return std::floor(i / 5.0) + 1.0; });
    num("Low", [&](double i) { return 45.0 + noise(i, 0.31); });
    num("High", [&](double i) { return 58.0 + noise(i, 0.53); });
    text("G", [](std::size_t i) { return i % 2 == 0 ? "G1" : "G2"; });
    text("F1", [](std::size_t i) { return i % 4 < 2 ? "A1" : "A2"; });
    text("F2", [](std::size_t i) { return i % 2 == 0 ? "B1" : "B2"; });
    text("Part", [](std::size_t i) { return "P" + std::to_string(i / 3 % 5 + 1); });
    text("Operator", [](std::size_t i) { return "Op" + std::to_string(i % 3 + 1); });
    text("Words", [](std::size_t i) { return i % 2 == 0 ? "control chart process" : "regression model process"; });
    std::vector<double> days;
    for (std::size_t i = 0; i < kRows; ++i) days.push_back(86400.0 * static_cast<double>(i));
    cols.push_back(Column::make_datetime("Day", std::move(days)));
    return cols;
}

[[nodiscard]] QString inputFor(const InputFieldSpec& f, int index) {
    const QString key = qs(f.key).toLower();
    if (!f.default_value.empty()) return qs(f.default_value);
    switch (f.kind) {
        case InputKind::ScalarNumber:   return QStringLiteral("1.5");
        case InputKind::Integer:        return QStringLiteral("5");
        case InputKind::Expression:     return QStringLiteral("X1^2");
        case InputKind::DateTimeColumn: return QStringLiteral("Day");
        case InputKind::AnyColumnList:  return QStringLiteral("F1, F2");
        case InputKind::NumericColumnList:
            return key.contains(QStringLiteral("2")) ? QStringLiteral("X3, Y") : QStringLiteral("X1, X2");
        default: break;
    }
    const std::pair<const char*, const char*> known[] = {
        {"text", "Words"}, {"cens", "Censor"}, {"event", "Censor"}, {"subgroup", "Subgroup"}, {"part", "Part"},
        {"oper", "Operator"}, {"apprais", "Operator"}, {"defect", "Defects"}, {"count", "Defects"},
        {"total", "Total"}, {"size", "Total"}, {"low", "Low"}, {"high", "High"}, {"upper", "High"},
        {"time", "Time"}, {"factor", "F1"}, {"group", "G"}};
    for (const auto& [part, column] : known) {
        if (key.contains(QLatin1String(part))) return QLatin1String(column);
    }
    if (f.kind == InputKind::CategoricalColumn) return index % 2 == 0 ? QStringLiteral("G") : QStringLiteral("F1");
    return QStringList{QStringLiteral("A"), QStringLiteral("B"), QStringLiteral("X1"), QStringLiteral("X2")}.at(index % 4);
}

[[nodiscard]] QString valueFor(const OptionSpec& o) {
    const QString key = qs(o.key).toLower();
    if (o.kind == OptionKind::String) return key.contains(QStringLiteral("list")) ? QStringLiteral("30, 30") : QStringLiteral("print(1)");
    double v = key.contains(QStringLiteral("usl")) || key.contains(QStringLiteral("upper")) ? 70.0
        : key.contains(QStringLiteral("lsl")) || key.contains(QStringLiteral("lower"))      ? 30.0
                                                                                            : 5.0;
    if (o.has_bounds) v = std::clamp(v, o.min_val, o.max_val);
    return QString::number(v);
}

// Fills whatever dialog a procedure shows before its first run.
[[nodiscard]] int fillAny(QDialog& d, const st::engine::IProcedure& proc) {
    if (auto* inputs = qobject_cast<ProcedureInputDialog*>(&d)) {
        int k = 0;
        for (const auto& f : proc.inputs()) {
            if (f.required) inputs->findChild<QLineEdit*>(qs(f.key))->setText(inputFor(f, k++));
        }
    } else if (qobject_cast<ProcedureOptionsDialog*>(&d)) {
        for (const auto& o : proc.options()) {
            if (!o.required) continue;
            if (auto* e = d.findChild<QLineEdit*>(qs(o.key))) e->setText(valueFor(o));
        }
    } else {
        return QDialog::Rejected;
    }
    d.accept();
    return d.result();
}

// ---- What a user would complain about ------------------------------------------

[[nodiscard]] bool insideOf(const QWidget* w, const char* className) {
    for (const QWidget* p = w->parentWidget(); p; p = p->parentWidget()) {
        if (p->inherits(className)) return true;
    }
    return false;
}

[[nodiscard]] QString nameOf(const QWidget* w) {
    QString text = w->objectName();
    if (const auto* l = qobject_cast<const QLabel*>(w)) text = l->text();
    if (const auto* b = qobject_cast<const QAbstractButton*>(w)) text = b->text();
    return QStringLiteral("%1 '%2'").arg(QLatin1String(w->metaObject()->className()), text.left(40));
}

// Text that is cut off, widgets outside their parent, windows too large for the screen.
[[nodiscard]] QStringList layoutProblems(QWidget& top) {
    QStringList out;
    const QSize room = roomOnScreen(top);
    const auto larger = [&](const QSize& s) { return s.width() > room.width() || s.height() > room.height(); };
    if (larger(top.size())) out << QStringLiteral("%1x%2 does not fit the screen").arg(top.width()).arg(top.height());
    if (larger(top.minimumSizeHint())) {
        out << QStringLiteral("cannot be made smaller than %1x%2").arg(top.minimumSizeHint().width()).arg(top.minimumSizeHint().height());
    }
    for (const auto* w : top.findChildren<QWidget*>()) {
        if (!w->isVisibleTo(&top) || w->isWindow() || insideOf(w, "QAbstractItemView") || insideOf(w, "QTabBar") ||
            insideOf(w, "QMenuBar") || insideOf(w, "QAbstractSpinBox") || insideOf(w, "QComboBox")) {
            continue;
        }
        const auto* area = qobject_cast<const QAbstractScrollArea*>(w->parentWidget() ? w->parentWidget()->parentWidget() : nullptr);
        const bool scrolled = area && area->viewport() == w->parentWidget();
        if (!scrolled && !w->parentWidget()->rect().contains(w->geometry())) out << nameOf(w) + QStringLiteral(" sticks out");
        if (const auto* s = qobject_cast<const QScrollArea*>(w); s && s->horizontalScrollBar()->maximum() > 0) {
            out << QStringLiteral("scrolls sideways by %1").arg(s->horizontalScrollBar()->maximum());
        }
        int need = 0, high = w->fontMetrics().height();
        if (const auto* l = qobject_cast<const QLabel*>(w)) {
            if (l->text().isEmpty()) continue;
            need = l->wordWrap() ? 0 : l->sizeHint().width();
            high = l->wordWrap() ? l->heightForWidth(l->width()) : l->sizeHint().height();
        } else if (qobject_cast<const QCheckBox*>(w)) {
            need = w->sizeHint().width();
            high = w->sizeHint().height();
        } else if (const auto* b = qobject_cast<const QAbstractButton*>(w)) {
            need = w->fontMetrics().size(Qt::TextShowMnemonic, b->text()).width() + 4;
        } else if (qobject_cast<const QComboBox*>(w) || qobject_cast<const QAbstractSpinBox*>(w)) {
            need = w->minimumSizeHint().width();
        } else if (!qobject_cast<const QLineEdit*>(w)) {
            continue;
        }
        if (w->width() < need) out << QStringLiteral("%1 is cut off: %2 of %3").arg(nameOf(w)).arg(w->width()).arg(need);
        if (w->height() < high) out << QStringLiteral("%1 is too low: %2 of %3").arg(nameOf(w)).arg(w->height()).arg(high);
    }
    return out;
}

// Presses Tab until the focus is back; every widget met must be visible at that moment.
[[nodiscard]] std::set<const QWidget*> tabThrough(QWidget& top, QStringList& problems) {
    std::set<const QWidget*> met;
    for (int i = 0; i < 2000; ++i) {
        auto* w = QApplication::focusWidget();
        if (!w || !met.insert(w).second) break;
        if (w->visibleRegion().isEmpty()) problems << nameOf(w) + QStringLiteral(" has the focus but cannot be seen");
        // A program text keeps Tab for itself; Ctrl+Tab or Shift+Tab leave it.
        const auto* text = qobject_cast<QPlainTextEdit*>(w);
        if (text && !text->isReadOnly()) QTest::keyClick(w, Qt::Key_Tab, Qt::ControlModifier);
        else QTest::keyClick(w, Qt::Key_Tab);
        if (QApplication::focusWidget() == w) {
            problems << nameOf(w) + QStringLiteral(" does not let the focus go");
            break;
        }
    }
    Q_UNUSED(top);
    return met;
}

[[nodiscard]] double contrast(const QColor& a, const QColor& b) {
    const auto luminance = [](const QColor& c) {
        const auto part = [](double v) { return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); };
        return 0.2126 * part(c.redF()) + 0.7152 * part(c.greenF()) + 0.0722 * part(c.blueF());
    };
    const double x = luminance(a), y = luminance(b);
    return (std::max(x, y) + 0.05) / (std::min(x, y) + 0.05);
}

void collectActions(const QMenu* menu, std::vector<QAction*>& out) {
    for (auto* a : menu->actions()) {
        if (a->menu()) collectActions(a->menu(), out);
        else if (!a->isSeparator()) out.push_back(a);
    }
}

// Runs `answer` on the dialog (or menu) that comes up next, as soon as it has the focus.
void whenShown(const std::function<void(QWidget*)>& answer) {
    auto* timer = new QTimer(qApp);
    auto* before = QApplication::activeModalWidget();
    QObject::connect(timer, &QTimer::timeout, timer, [timer, answer, before]() {
        auto* w = QApplication::activeModalWidget();
        if (!w || w == before || !w->isActiveWindow() || !QApplication::focusWidget()) return;
        timer->stop();
        timer->deleteLater();
        answer(w);
    });
    timer->start(10);
}

// Types into whatever has the focus.
void keys(const QString& text) { QTest::keyClicks(QApplication::focusWidget(), text); }
void key(Qt::Key k, Qt::KeyboardModifiers m = Qt::NoModifier) {
    auto* w = QApplication::activePopupWidget() ? QApplication::activePopupWidget() : QApplication::focusWidget();
    QTest::keyClick(w ? w : QApplication::activeWindow(), k, m);
}

// The offscreen platform does not give the focus back when a dialog closes; a desktop does.
[[nodiscard]] bool backTo(QWidget& win) {
    win.activateWindow();
    return QTest::qWaitForWindowActive(&win) && QTest::qWaitFor([]() { return QApplication::focusWidget() != nullptr; });
}

}  // namespace

class DesktopTests : public QObject {
    Q_OBJECT
private slots:
    void initTestCase() {
        // The font of a Windows desktop; the offscreen platform would take any.
        if (QFontDatabase::hasFamily(QStringLiteral("Segoe UI"))) QApplication::setFont(QFont(QStringLiteral("Segoe UI"), 9));
    }
    void init() { QCoreApplication::setOrganizationName(QString()); }

    void dialogsFitTheScreen();
    void windowsFitTheScreen();
    void darkModeStaysReadable();
    void tabArrowsAreVisible();
    void infiniteValuesAreShown();

    void menusReachEveryProcedure();
    void newOptionsShowUp();
    void everyProcedureRunsAndReopens();
    void keyboardOnly();
    void savingNeverReplacesSilently();
};

// ---- Screens ----------------------------------------------------------------------

void DesktopTests::dialogsFitTheScreen() {
    Script script;
    AppService app;
    put(app, 0, sampleColumns());
    MainWindow win(app);
    win.show();
    QStringList wrong;
    int dialogs = 0;
    const auto check = [&](QDialog& d, const std::string& id, const char* kind, const std::vector<std::string>& wanted) {
        ++dialogs;
        d.show();
        if (!QTest::qWaitForWindowActive(&d, 3000)) wrong << QStringLiteral("%1 %2: not active").arg(qs(id), QLatin1String(kind));
        QStringList found = layoutProblems(d);
        const auto met = tabThrough(d, found);
        for (const auto& key : wanted) {
            const auto* w = d.findChild<QWidget*>(qs(key));
            if (!w) found << QStringLiteral("no field for %1").arg(qs(key));
            else if (!met.contains(w)) found << QStringLiteral("Tab does not reach %1").arg(qs(key));
        }
        found.removeDuplicates();
        for (const auto& f : found) wrong << QStringLiteral("%1 %2: %3").arg(qs(id), QLatin1String(kind), f);
        static const std::set<std::string> pictured{"ONEVAR", "MREG", "GAGE_ANOVA", "TSFORECAST", "R_EXEC", "DOEWIZARD", "ONEWAY",
                                                    "CAPABILITY1", "STATLETSURFACE", "MATRIXPLOT"};
        if (pictured.contains(id) || !found.isEmpty()) shot(d, QStringLiteral("%1-%2").arg(QLatin1String(kind), qs(id)));
        d.hide();
    };
    for (const auto& meta : app.registry().list_all()) {
        const auto proc = app.registry().find(meta.id);
        const auto inputs = proc->inputs();
        const auto options = proc->options();
        if (!inputs.empty()) {
            std::vector<std::string> keys;
            for (const auto& f : inputs) keys.push_back(f.key);
            ProcedureInputDialog d(meta, inputs, app.session().databook, {}, &win, options);
            check(d, meta.id, "input", keys);
        }
        if (!options.empty()) {
            std::vector<std::string> keys;
            for (const auto& o : options) keys.push_back(o.key);
            ProcedureOptionsDialog d(meta, options, nlohmann::json::object(), &win);
            check(d, meta.id, "options", keys);
        }
        TablesGraphsDialog panes(meta, proc->outputs(), {}, &win);
        check(panes, meta.id, "panes", {});
        if (const auto items = proc->save_items(); !items.empty()) {
            SaveResultsDialog d(meta, items, &win, &sheet(app));
            check(d, meta.id, "save", {});
        }
    }
    qInfo("%d dialogs at %gx on %dx%d", dialogs, win.devicePixelRatio(), win.screen()->size().width(), win.screen()->size().height());
    QVERIFY2(wrong.isEmpty(), qPrintable(QStringLiteral("%1 problems\n").arg(wrong.size()) + wrong.mid(0, 60).join(QLatin1Char('\n'))));
}

void DesktopTests::windowsFitTheScreen() {
    Script script;
    QTemporaryDir dir;
    AppService app;
    put(app, 0, sampleColumns());
    MainWindow win(app);
    win.show();
    QStringList wrong;
    const auto check = [&](QWidget& w, const char* name) {
        w.show();
        QTest::qWait(30);
        for (const auto& f : layoutProblems(w)) wrong << QStringLiteral("%1: %2").arg(QLatin1String(name), f);
        shot(w, QLatin1String(name));
    };
    check(win, "main-databook");
    script.exec = [&](QDialog& d) { return fillAny(d, *app.registry().find("MREG")); };
    QSignalSpy opened(&win, &MainWindow::analysisOpened);
    win.launchProcedure("MREG");
    QTRY_COMPARE_WITH_TIMEOUT(opened.count(), 1, 20000);
    check(win, "main-results");
    auto* aw = win.analysisWindows().at(0);
    aw->findChildren<QTabWidget*>().at(0)->setCurrentIndex(1);
    check(win, "main-table");
    aw->onAddReporter();
    aw->onAddGallery();
    aw->onAddDashboard();
    aw->onAddDashboard();
    auto* tabs = win.findChild<QTabWidget*>();
    for (const auto& [index, name] : {std::pair{1, "main-reporter"}, {2, "main-gallery"}, {3, "main-dashboard"}}) {
        tabs->setCurrentIndex(index);
        check(win, name);
    }

    for (auto* m : win.menuBar()->actions()) {
        if (m->text() != QStringLiteral("&Describe")) continue;
        m->menu()->popup(win.mapToGlobal(QPoint(40, 40)));
        check(*m->menu(), "menu");
        m->menu()->hide();
    }

    PreferencesDialog prefs(app.session().preferences, &win, &app.external_code().policy);
    check(prefs, "preferences");
    StatWizardDialog wizard(app.registry(), &win);
    check(wizard, "wizard");
    XmlScriptDialog xml(app, &win);
    check(xml, "xml");
    ExpressionEvaluatorDialog expr(app, &win);
    check(expr, "expression");
    PlotExportDialog plot(&win);
    check(plot, "export-plot");
    ScriptConsentDialog consent(QStringLiteral("R"), QStringLiteral("x <- 1\ncat(\"a\u202Eb\")\n"),
                                QStringLiteral("C:/Program Files/R/R-4.4.2/bin/Rscript.exe"), &win);
    check(consent, "consent");
    QFile csv(dir.filePath(QStringLiteral("a.csv")));
    QVERIFY(csv.open(QIODevice::WriteOnly));
    csv.write("x;y\n1;2\n");
    csv.close();
    ImportOptionsDialog import(csv.fileName(), false, &win);
    check(import, "import");

    // Pictures are drawn with all the pixels the screen has.
    QImage fine(1200, 900, QImage::Format_RGB32);
    for (int y = 0; y < fine.height(); ++y) {
        for (int x = 0; x < fine.width(); ++x) fine.setPixelColor(x, y, (x / 60 + y / 60) % 2 ? Qt::blue : Qt::yellow);
    }
    QByteArray png;
    QBuffer buffer(&png);
    buffer.open(QIODevice::WriteOnly);
    QVERIFY(fine.save(&buffer, "PNG"));
    ImagePane pane({"image_1", "fine.png", "image/png", png.toStdString()});
    pane.resize(400, 300);
    check(pane, "image-pane");
    const QImage drawn = pane.grab().toImage();
    QCOMPARE(drawn.size(), QSize(400, 300) * pane.devicePixelRatio());
    QVERIFY2(wrong.isEmpty(), qPrintable(wrong.join(QLatin1Char('\n'))));
}

void DesktopTests::darkModeStaysReadable() {
    Script script;
    const QPalette before = QApplication::palette();
    QPalette dark(QColor("#2B2B2B"), QColor("#202020"));
    for (const auto role : {QPalette::WindowText, QPalette::Text, QPalette::ButtonText}) dark.setColor(role, Qt::white);
    dark.setColor(QPalette::Base, QColor("#1E1E1E"));
    QApplication::setPalette(dark);
    AppService app;
    put(app, 0, sampleColumns());
    MainWindow win(app);
    win.show();
    shot(win, QStringLiteral("dark-main"));

    const std::pair<QPalette::ColorRole, QPalette::ColorRole> pairs[] = {
        {QPalette::WindowText, QPalette::Window}, {QPalette::Text, QPalette::Base}, {QPalette::Text, QPalette::AlternateBase},
        {QPalette::ButtonText, QPalette::Button}, {QPalette::HighlightedText, QPalette::Highlight},
        {QPalette::PlaceholderText, QPalette::Base}, {QPalette::ToolTipText, QPalette::ToolTipBase}, {QPalette::Link, QPalette::Base}};
    const auto check = [&](const QWidget& w) {
        for (const auto& [text, ground] : pairs) {
            const double c = contrast(w.palette().color(text), w.palette().color(ground));
            QVERIFY2(c >= 4.5, qPrintable(QStringLiteral("%1: %2 on %3 is %4").arg(QLatin1String(w.metaObject()->className()))
                                              .arg(int(text)).arg(int(ground)).arg(c)));
            // The windows are light, so the text has to be dark.
            if (ground == QPalette::Base) QVERIFY(w.palette().color(ground).lightness() > 200);
        }
    };
    check(win);
    check(*win.findChild<DataBookWidget*>()->view(0));
    const auto proc = app.registry().find("ONEVAR");
    ProcedureInputDialog dlg(proc->metadata(), proc->inputs(), app.session().databook, {}, &win, proc->options());
    dlg.show();
    check(dlg);
    check(*dlg.findChild<QListWidget*>());
    check(*dlg.findChild<QLineEdit*>());
    // A sheet cell as drawn: dark digits on a light ground.
    const QImage img = win.findChild<DataBookWidget*>()->view(0)->viewport()->grab().toImage();
    int light = 0, darkPixels = 0;
    for (int y = 0; y < 100; ++y) {
        for (int x = 0; x < 300; ++x) {
            const int l = img.pixelColor(x, y).lightness();
            light += l > 230;
            darkPixels += l < 90;
        }
    }
    QVERIFY(light > 20000);
    QVERIFY(darkPixels > 100);
    QApplication::setPalette(before);
}

// More tabs than fit: the buttons that scroll them must show their arrows.
void DesktopTests::tabArrowsAreVisible() {
    AppService app;
    MainWindow win(app);
    win.resize(500, 400);
    win.show();
    int arrows = 0;
    for (const auto* bar : win.findChildren<QTabBar*>()) {
        for (auto* b : bar->findChildren<QToolButton*>()) {
            if (!b->isVisible() || b->arrowType() == Qt::NoArrow) continue;
            ++arrows;
            const QImage img = b->grab().toImage();
            // Away from the edge, so that a frame does not count.
            const QRect inside = img.rect().adjusted(3, 3, -3, -3);
            double best = 1;
            for (int x = inside.left(); x <= inside.right(); ++x) {
                for (int y = inside.top(); y <= inside.bottom(); ++y) {
                    best = std::max(best, contrast(img.pixelColor(x, y), img.pixelColor(inside.topLeft())));
                }
            }
            QVERIFY2(!b->isEnabled() || best > 3, qPrintable(QString::number(best)));
        }
    }
    QVERIFY(arrows >= 2);
}

void DesktopTests::infiniteValuesAreShown() {
    AppService app;
    st::engine::ProcedureOutput out;
    st::engine::TableOutput t;
    t.key = "t";
    t.headers = {"v"};
    constexpr double inf = std::numeric_limits<double>::infinity();
    t.rows = {{inf}, {-inf}, {std::nan("")}};
    out.tables.push_back(t);
    AnalysisWindow aw(app, "NOSUCH", {}, out);
    const auto* table = aw.findChild<QTableWidget*>();
    QCOMPARE(table->item(0, 0)->text(), QStringLiteral("Inf"));
    QCOMPARE(table->item(1, 0)->text(), QStringLiteral("-Inf"));
    QCOMPARE(table->item(2, 0)->text(), QStringLiteral("NaN"));
}

// ---- Whole workflows ----------------------------------------------------------------

void DesktopTests::menusReachEveryProcedure() {
    Script script;
    AppService app;
    put(app, 0, sampleColumns());
    MainWindow win(app);
    // Every top-level menu opens with Alt and a letter of its own.
    std::set<QString> letters;
    std::vector<QAction*> actions;
    for (const auto* top : win.menuBar()->actions()) {
#ifdef Q_OS_MACOS
        const auto letter = top->text();  // macOS has no letters for menus
#else
        const auto letter = QKeySequence::mnemonic(top->text()).toString();
#endif
        QVERIFY2(!letter.isEmpty() && letters.insert(letter).second, qPrintable(top->text()));
        if (top->text() != QStringLiteral("&File") && top->text() != QStringLiteral("&Help")) collectActions(top->menu(), actions);
    }
    QStringList titles;
    script.exec = [&](QDialog& d) { titles << d.windowTitle(); return int(QDialog::Rejected); };
    for (auto* a : actions) a->trigger();

    QStringList missing;
    for (const auto& m : app.registry().list_all()) {
        const auto proc = app.registry().find(m.id);
        if (proc->inputs().empty() && proc->options().empty()) continue;  // runs at once
        const QString start = qs(m.display_name) + QStringLiteral(" \u2014 ");
        const auto shown = std::count_if(titles.begin(), titles.end(), [&](const QString& t) { return t.startsWith(start); });
        if (shown == 0) missing << qs(m.id);
    }
    QVERIFY2(missing.isEmpty(), qPrintable(missing.join(QLatin1Char(' '))));
    QVERIFY(Job::waitForAll(20000));
    qInfo("%d menu entries, %d dialogs", int(actions.size()), int(titles.size()));
}

// A procedure this test makes up: whatever it declares must appear without UI changes.
void DesktopTests::newOptionsShowUp() {
    class Made final : public st::engine::IProcedure {
    public:
        st::engine::ProcedureMetadata metadata() const override {
            st::engine::ProcedureMetadata m;
            m.id = "MADE_UP";
            m.display_name = "Made Up";
            return m;
        }
        std::vector<InputFieldSpec> inputs() const override {
            std::vector<InputFieldSpec> all;
            for (int k = 0; k <= int(InputKind::Integer); ++k) {
                all.push_back({"in" + std::to_string(k), "Input " + std::to_string(k), InputKind(k), false, "Help", {}});
            }
            return all;
        }
        std::vector<OptionSpec> options() const override {
            std::vector<OptionSpec> all;
            for (const auto kind : {OptionKind::Bool, OptionKind::Int, OptionKind::Double, OptionKind::String, OptionKind::Enum}) {
                for (const bool unset : {true, false}) {
                    OptionSpec o;
                    o.key = "o" + std::to_string(int(kind)) + (unset ? "u" : "d");
                    o.label = "Option " + o.key;
                    o.kind = kind;
                    if (kind == OptionKind::Enum) o.enum_choices = {"first", "second"};
                    if (!unset) {
                        o.default_value = kind == OptionKind::Bool ? nlohmann::json(true) : kind == OptionKind::Enum ? nlohmann::json("second")
                            : kind == OptionKind::String ? nlohmann::json("s") : kind == OptionKind::Int ? nlohmann::json(3) : nlohmann::json(0.5);
                    }
                    all.push_back(o);
                }
            }
            return all;
        }
        std::vector<st::engine::OutputPaneSpec> outputs() const override { return {}; }
        st::core::Result<st::engine::ProcedureOutput> run(const st::model::DataBook&, const st::engine::ProcedureRequest& r,
                                                          st::core::JobContext&) const override {
            seen = r;
            return st::engine::ProcedureOutput{};
        }
        mutable st::engine::ProcedureRequest seen;
    };
    Script script;
    AppService app;
    put(app, 0, sampleColumns());
    const auto made = std::make_shared<Made>();
    app.registry().register_procedure(made);
    MainWindow win(app);
    script.exec = [&](QDialog& d) {
        if (qobject_cast<ProcedureInputDialog*>(&d)) {
            for (const auto& f : made->inputs()) d.findChild<QLineEdit*>(qs(f.key))->setText(inputFor(f, 0));
            for (auto* b : d.findChildren<QPushButton*>()) if (b->text().contains(QStringLiteral("Options"))) b->click();
        } else {
            for (const auto& o : made->options()) {
                auto* w = d.findChild<QWidget*>(qs(o.key));
                if (auto* c = qobject_cast<QComboBox*>(w)) c->setCurrentIndex(o.default_value.is_null() ? c->count() - 1 : 0);
                else if (auto* b = qobject_cast<QCheckBox*>(w)) b->setChecked(false);
                else if (auto* s = qobject_cast<QSpinBox*>(w)) s->setValue(7);
                else qobject_cast<QLineEdit*>(w)->setText(QStringLiteral("7"));
            }
        }
        d.accept();
        return d.result();
    };
    QSignalSpy opened(&win, &MainWindow::analysisOpened);
    win.launchProcedure("MADE_UP");
    QTRY_VERIFY2(opened.count() == 1, qPrintable(script.warnings.value(0)));
    QCOMPARE(made->seen.inputs.size(), made->inputs().size());
    const nlohmann::json want{{"o0u", false}, {"o0d", false}, {"o1u", 7}, {"o1d", 7}, {"o2u", 7.0}, {"o2d", 7.0},
                              {"o3u", "7"}, {"o3d", "7"}, {"o4u", "second"}, {"o4d", "first"}};
    QVERIFY2(made->seen.options == want, made->seen.options.dump().c_str());
}

void DesktopTests::everyProcedureRunsAndReopens() {
    Script script;
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("all.stproj"));
    QStringList failures;
    std::size_t shown = 0;
    {
        AppService app;
        put(app, 0, sampleColumns());
        MainWindow win(app);
        win.show();
        for (const auto& meta : app.registry().list_all()) {
            const auto proc = app.registry().find(meta.id);
            if (st::app::has_side_effects(*proc)) continue;  // have their own tests
            script.warnings.clear();
            QSignalSpy opened(&win, &MainWindow::analysisOpened), failed(&win, &MainWindow::analysisFailed);
            script.exec = [&](QDialog& d) {
                return failed.isEmpty() ? fillAny(d, *proc) : int(QDialog::Rejected);  // came back after an error
            };
            win.launchProcedure(meta.id);
            QVERIFY2(QTest::qWaitFor([&]() { return opened.count() + failed.count() > 0; }, 60000), meta.id.c_str());
            if (opened.isEmpty()) {
                QVERIFY2(!script.warnings.isEmpty(), meta.id.c_str());  // never fails without a word
                failures << QStringLiteral("%1: %2").arg(qs(meta.id), script.warnings.value(0));
                continue;
            }
            ++shown;
            auto* aw = win.analysisWindows().back();
            QVERIFY2(aw->findChild<QTextBrowser*>()->toPlainText().size() > 10, meta.id.c_str());
            // Options again, unchanged: the same analysis is recalculated.
            if (!proc->options().empty()) {
                script.exec = [](QDialog& d) { d.accept(); return d.result(); };
                QSignalSpy done(aw, &AnalysisWindow::rerunFinished);
                aw->onOptions();
                QVERIFY2(QTest::qWaitFor([&]() { return done.count() > 0; }, 60000), meta.id.c_str());
                QVERIFY2(done.front().front().toBool(), meta.id.c_str());
            }
        }
        QCOMPARE(app.session().analyses.size(), shown);
        QVERIFY(win.saveProject(path));
        QVERIFY(!win.isWindowModified());
    }
    qInfo("%d procedures shown; not with these data: %s", int(shown), qPrintable(failures.join(QStringLiteral(" | "))));
    QVERIFY(shown > 200);

    script.warnings.clear();
    AppService app;
    MainWindow win(app);
    QSignalSpy restored(&win, &MainWindow::projectRestored);
    QVERIFY(win.openProject(path));
    QTRY_COMPARE_WITH_TIMEOUT(restored.count(), 1, 90000);
    QVERIFY2(script.warnings.isEmpty(), qPrintable(script.warnings.join(QLatin1Char('\n'))));
    QCOMPARE(win.analysisWindows().size(), shown);
    QVERIFY(!win.isWindowModified());
}

// Real dialogs, and nothing but keys.
void DesktopTests::keyboardOnly() {
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("keys.stproj"));
    AppService app;
    put(app, 0, {Column::make_numeric("v", {2, 4, 9}), Column::make_numeric("w", {1, 1, 4})});
    app.mark_saved();
    MainWindow win(app);
    win.show();
    QVERIFY(QTest::qWaitForWindowActive(&win));

    // A cell
    auto* view = win.findChild<DataBookWidget*>()->view(0);
    view->setFocus();
    view->setCurrentIndex(view->model()->index(0, 0));
    keys(QStringLiteral("5"));
    QVERIFY(QApplication::focusWidget() != view);
    key(Qt::Key_Return);
    QTRY_COMPARE(sheet(app).columns[0].numeric[0], 5.0);
    view->setFocus();
    key(Qt::Key_Z, Qt::ControlModifier);
    QCOMPARE(sheet(app).columns[0].numeric[0], 2.0);
    key(Qt::Key_Y, Qt::ControlModifier);
    QCOMPARE(sheet(app).columns[0].numeric[0], 5.0);

    // Ctrl+K, type, Enter; second variable, Enter, OK
    QSignalSpy opened(&win, &MainWindow::analysisOpened);
    QString chosen;
    whenShown([&](QWidget* wizard) {
        keys(QStringLiteral("onevar"));
        whenShown([&](QWidget* input) {
            QVERIFY(qobject_cast<QListWidget*>(QApplication::focusWidget()) != nullptr);
            key(Qt::Key_Down);
            key(Qt::Key_Return);
            chosen = input->findChild<QLineEdit*>(QStringLiteral("Data"))->text();
            key(Qt::Key_Tab);
            key(Qt::Key_Tab);
            QVERIFY(qobject_cast<QLineEdit*>(QApplication::focusWidget()) != nullptr);
            key(Qt::Key_Return);
        });
        QTest::keyClick(wizard, Qt::Key_Return);
    });
    key(Qt::Key_K, Qt::ControlModifier);
    QTRY_COMPARE_WITH_TIMEOUT(opened.count(), 1, 20000);
    QCOMPARE(chosen, QStringLiteral("w"));
    auto* aw = win.analysisWindows().at(0);
    QCOMPARE(aw->output().scalars.at("mean"), 2.0);

    QVERIFY(backTo(win));

    // The analysis tool bar is part of the Tab order; F5 recalculates.
    auto* bar = aw->findChild<QToolBar*>();
    auto* options = bar->widgetForAction(bar->actions().at(2));
    options->setFocus(Qt::TabFocusReason);
    QCOMPARE(QApplication::focusWidget(), options);
    QSignalSpy rerun(aw, &AnalysisWindow::rerunFinished);
    whenShown([&](QWidget*) { key(Qt::Key_Escape); });
    key(Qt::Key_Space);
    QVERIFY(backTo(win));
    key(Qt::Key_F5);
    QTRY_COMPARE_WITH_TIMEOUT(rerun.count(), 1, 20000);
    QStringList problems;
    const auto met = tabThrough(win, problems);
    QVERIFY2(problems.isEmpty(), qPrintable(problems.join(QLatin1Char('\n'))));
    for (auto* a : bar->actions()) QVERIFY(a->isSeparator() || met.contains(bar->widgetForAction(a)) || !bar->widgetForAction(a)->isVisible());

    // A procedure from the menus
    whenShown([&](QWidget* w) {
        chosen = w->windowTitle();
        key(Qt::Key_Escape);
    });
    QVERIFY(backTo(win));
#ifdef Q_OS_MACOS
    for (const auto* top : win.menuBar()->actions()) {  // no Alt letters there
        if (top->text().contains(QStringLiteral("&D"))) top->menu()->popup(win.mapToGlobal(QPoint(20, 20)));
    }
#else
    key(Qt::Key_D, Qt::AltModifier);
#endif
    QTRY_VERIFY(QApplication::activePopupWidget() != nullptr);
    key(Qt::Key_Down);
    if (auto* menu = qobject_cast<QMenu*>(QApplication::activePopupWidget()); menu->activeAction()->menu()) {
        key(Qt::Key_Right);
        QTRY_VERIFY(QApplication::activePopupWidget() != menu);
    }
    key(Qt::Key_Return);
    QTRY_VERIFY(QApplication::activeModalWidget() == nullptr && chosen.contains(QStringLiteral("Data Input")));

    // Save, close the analysis, open again without saving
    whenShown([&](QWidget*) {
        keys(QDir::toNativeSeparators(path));
        key(Qt::Key_Return);
    });
    QVERIFY(backTo(win));
    key(Qt::Key_S, Qt::ControlModifier);
    QTRY_VERIFY(QFile::exists(path));
    QVERIFY(!win.isWindowModified());
    QVERIFY(backTo(win));
    key(Qt::Key_W, Qt::ControlModifier);
    QVERIFY(win.analysisWindows().empty());
    QSignalSpy restored(&win, &MainWindow::projectRestored);
    // The file dialog comes first, then the question about unsaved changes.
    const auto discard = [](QWidget* box) {
        for (auto* b : box->findChildren<QPushButton*>()) {
            if (b->text().contains(QStringLiteral("Discard"))) b->setFocus();
        }
        key(Qt::Key_Space);
    };
#ifdef Q_OS_MACOS
    // The dialog of Qt opens the folder instead of the file there. The application shows the one of the system.
    prompts().openFile = [&](QWidget*, const QString&, const QString&) { return path; };
    whenShown(discard);
#else
    whenShown([&](QWidget*) {
        keys(QDir::toNativeSeparators(path));
        whenShown(discard);
        key(Qt::Key_Return);
    });
#endif
    QVERIFY(backTo(win));
    key(Qt::Key_O, Qt::ControlModifier);
    QTRY_COMPARE_WITH_TIMEOUT(restored.count(), 1, 20000);
    QCOMPARE(win.analysisWindows().size(), std::size_t{1});
    QCOMPARE(sheet(app).columns[0].numeric[0], 5.0);
    prompts() = defaultPrompts();
    QVERIFY(win.close());
}

void DesktopTests::savingNeverReplacesSilently() {
    QTemporaryDir dir;
    QFile old(dir.filePath(QStringLiteral("a.csv")));
    QVERIFY(old.open(QIODevice::WriteOnly));
    old.write("mine");
    old.close();
    int asked = 0, choice = 1;
    prompts().choose = [&](QWidget*, const QString&, const QString&, const QStringList&) { ++asked; return choice; };
    const auto save = [&](const QString& name, const QString& filter) {
        whenShown([&](QWidget*) {
            keys(QDir::toNativeSeparators(dir.filePath(name)));
            key(Qt::Key_Return);
        });
        return QDir::fromNativeSeparators(prompts().saveFile(nullptr, QStringLiteral("Save"), filter));
    };
    // "a" becomes "a.csv", which exists although "a" does not.
    const QString filter = QStringLiteral("CSV Files (*.csv);;All Files (*.*)");
    QCOMPARE(save(QStringLiteral("a"), filter), QString());
    QCOMPARE(asked, 1);
    choice = 0;
    QCOMPARE(save(QStringLiteral("a"), filter), dir.filePath(QStringLiteral("a.csv")));
    QCOMPARE(save(QStringLiteral("b"), filter), dir.filePath(QStringLiteral("b.csv")));
    QCOMPARE(asked, 2);
    prompts() = defaultPrompts();
}

QTEST_MAIN(DesktopTests)
#include "test_desktop.moc"
