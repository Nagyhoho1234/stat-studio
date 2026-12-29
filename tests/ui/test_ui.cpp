// =============================================================================
//  tests/ui/test_ui.cpp — Offscreen Qt 6 GUI test suite for StatStudio
// =============================================================================

#include "st/app/app_service.hpp"
#include "st/ui/analysis_window.hpp"
#include "st/ui/databook_widget.hpp"
#include "st/ui/main_window.hpp"
#include "st/ui/plot_canvas_widget.hpp"
#include "st/ui/procedure_dialogs.hpp"
#include "st/ui/tool_widgets.hpp"

#include <QCheckBox>
#include <QCoreApplication>
#include <QDialogButtonBox>
#include <QFile>
#include <QImage>
#include <QLineEdit>
#include <QListWidget>
#include <QMenu>
#include <QMenuBar>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSignalSpy>
#include <QSpinBox>
#include <QSplitter>
#include <QStringList>
#include <QTabWidget>
#include <QTableView>
#include <QTableWidget>
#include <QTemporaryDir>
#include <QTest>
#include <QTextBrowser>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

[[nodiscard]] std::size_t countDistinctColors(const QImage& img) {
    std::set<QRgb> colors;
    const int stepX = std::max(1, img.width() / 160);
    const int stepY = std::max(1, img.height() / 100);
    for (int y = 0; y < img.height(); y += stepY) {
        for (int x = 0; x < img.width(); x += stepX) {
            colors.insert(img.pixel(x, y));
            if (colors.size() >= 64) {
                return colors.size();
            }
        }
    }
    return colors.size();
}

[[nodiscard]] st::engine::PlotSpec makeSamplePlotSpec(st::engine::PlotKind kind,
                                                      const std::string& title) {
    using st::engine::PlotKind;
    using st::engine::PlotSeries;
    using st::engine::PlotSpec;

    PlotSpec spec;
    spec.key = title;
    spec.title = title;
    spec.subtitle = "Offscreen Qt UI test";
    spec.kind = kind;
    spec.x_label = "X Axis";
    spec.y_label = "Y Axis";
    spec.show_legend = true;
    spec.annotations = {"n = 6", "StatStudio test"};

    switch (kind) {
        case PlotKind::Scatter: {
            PlotSeries s;
            s.name = "Observed";
            s.kind = kind;
            s.x = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
            s.y = {2.1, 3.8, 3.2, 5.5, 6.1, 7.4};
            s.show_markers = true;
            spec.series.push_back(std::move(s));
            break;
        }
        case PlotKind::Line: {
            PlotSeries s;
            s.name = "Series A";
            s.kind = kind;
            s.x = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
            s.y = {10.0, 14.0, 12.5, 16.0, 15.0, 19.0};
            s.show_line = true;
            s.show_markers = true;
            spec.series.push_back(std::move(s));
            break;
        }
        case PlotKind::Bar: {
            PlotSeries s;
            s.name = "Counts";
            s.kind = kind;
            s.y = {12.0, 25.0, 18.0, 31.0, 9.0};
            s.labels = {"A", "B", "C", "D", "E"};
            spec.series.push_back(std::move(s));
            break;
        }
        case PlotKind::Histogram: {
            PlotSeries s;
            s.name = "Frequency";
            s.kind = kind;
            s.x = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
            s.y = {3.0, 8.0, 15.0, 12.0, 6.0, 2.0};
            spec.series.push_back(std::move(s));

            PlotSeries fit;
            fit.name = "Normal Fit";
            fit.kind = PlotKind::Line;
            fit.x = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
            fit.y = {2.5, 7.8, 14.5, 12.4, 5.9, 1.8};
            fit.show_line = true;
            fit.show_markers = false;
            fit.color = "#DC2626";
            spec.series.push_back(std::move(fit));
            break;
        }
        case PlotKind::BoxWhisker: {
            PlotSeries g1;
            g1.name = "Group 1";
            g1.kind = kind;
            g1.y = {10.0, 12.0, 13.5, 14.0, 15.2, 16.0, 18.5, 26.0};
            spec.series.push_back(std::move(g1));

            PlotSeries g2;
            g2.name = "Group 2";
            g2.kind = kind;
            g2.y = {8.0, 9.5, 10.2, 11.4, 12.1, 13.0, 14.8};
            spec.series.push_back(std::move(g2));
            break;
        }
        case PlotKind::ControlChart: {
            PlotSeries s;
            s.name = "X-bar";
            s.kind = kind;
            s.x = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
            s.y = {10.1, 9.9, 10.4, 10.0, 11.3, 9.7, 10.2, 10.0};
            s.show_line = true;
            s.show_markers = true;
            spec.series.push_back(std::move(s));
            spec.ref_lines.push_back({true, 10.8, "UCL", "#DC2626", "dash"});
            spec.ref_lines.push_back({true, 10.0, "CL", "#16A34A", "solid"});
            spec.ref_lines.push_back({true, 9.2, "LCL", "#DC2626", "dash"});
            break;
        }
        case PlotKind::Pareto: {
            PlotSeries s;
            s.name = "Defects";
            s.kind = kind;
            s.y = {45.0, 25.0, 14.0, 9.0, 4.0};
            s.labels = {"Scratch", "Dent", "Warp", "Crack", "Other"};
            spec.series.push_back(std::move(s));
            break;
        }
        case PlotKind::Heatmap: {
            spec.matrix = {
                {1.0, 0.72, -0.35, 0.12},
                {0.72, 1.0, -0.18, 0.44},
                {-0.35, -0.18, 1.0, -0.61},
                {0.12, 0.44, -0.61, 1.0}
            };
            spec.row_labels = {"V1", "V2", "V3", "V4"};
            spec.col_labels = {"V1", "V2", "V3", "V4"};
            break;
        }
        case PlotKind::Pie: {
            PlotSeries s;
            s.name = "Share";
            s.kind = kind;
            s.y = {38.0, 27.0, 20.0, 15.0};
            s.labels = {"North", "South", "East", "West"};
            spec.series.push_back(std::move(s));
            break;
        }
        case PlotKind::ProbabilityPlot: {
            PlotSeries pts;
            pts.name = "Ordered Values";
            pts.kind = PlotKind::Scatter;
            pts.x = {-1.5, -0.8, -0.3, 0.1, 0.6, 1.2, 1.7};
            pts.y = {96.8, 97.4, 97.9, 98.3, 98.7, 99.1, 99.6};
            pts.show_markers = true;
            spec.series.push_back(std::move(pts));

            PlotSeries line;
            line.name = "Normal Line";
            line.kind = PlotKind::Line;
            line.x = {-1.5, 1.7};
            line.y = {96.9, 99.5};
            line.show_line = true;
            line.show_markers = false;
            line.color = "#DC2626";
            spec.series.push_back(std::move(line));
            break;
        }
        case PlotKind::DensityTrace: {
            PlotSeries s;
            s.name = "KDE";
            s.kind = kind;
            s.x = {-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0};
            s.y = {0.01, 0.05, 0.24, 0.40, 0.24, 0.05, 0.01};
            s.show_line = true;
            s.show_markers = false;
            spec.series.push_back(std::move(s));
            break;
        }
        case PlotKind::Radar: {
            PlotSeries s1;
            s1.name = "Plan A";
            s1.kind = kind;
            s1.y = {80.0, 65.0, 90.0, 70.0, 85.0};
            s1.labels = {"Cost", "Quality", "Speed", "Safety", "Yield"};
            spec.series.push_back(std::move(s1));

            PlotSeries s2;
            s2.name = "Plan B";
            s2.kind = kind;
            s2.y = {60.0, 92.0, 72.0, 88.0, 74.0};
            spec.series.push_back(std::move(s2));
            break;
        }
        case PlotKind::Candlestick: {
            PlotSeries s;
            s.name = "OHLC";
            s.kind = kind;
            s.extra = {100.0, 103.0, 101.0, 105.0, 104.0};
            s.y = {103.0, 101.0, 105.0, 104.0, 108.0};
            s.lower = {98.5, 99.5, 100.0, 102.0, 103.0};
            s.upper = {104.5, 104.0, 106.5, 107.0, 109.5};
            spec.series.push_back(std::move(s));
            break;
        }
        case PlotKind::Waterfall: {
            PlotSeries s;
            s.name = "Bridge";
            s.kind = kind;
            s.y = {100.0, 22.0, -15.0, 18.0, -9.0};
            s.labels = {"Start", "+Sales", "-Returns", "+Upsell", "-Churn"};
            spec.series.push_back(std::move(s));
            break;
        }
        case PlotKind::Ternary: {
            PlotSeries s;
            s.name = "Mixture";
            s.kind = kind;
            s.x = {0.6, 0.2, 0.3, 0.45, 0.15};
            s.y = {0.2, 0.6, 0.3, 0.25, 0.35};
            s.z = {0.2, 0.2, 0.4, 0.30, 0.50};
            spec.series.push_back(std::move(s));
            break;
        }
        default:
            break;
    }

    return spec;
}

}  // namespace

class StatStudioUiTests : public QObject {
    Q_OBJECT

private slots:
    void testMainWindowAndSelfTest();
    void testDataBookWidgetSync();
    void testProcedureDialogs();
    void testAnalysisWindow();
    void testPlotCanvasAllKinds();
    void testToolWidgets();
};

void StatStudioUiTests::testMainWindowAndSelfTest() {
    st::app::AppService app;
    st::ui::MainWindow win(app);

    QMenuBar* mb = win.menuBar();
    QVERIFY(mb != nullptr);

    QStringList actualMenus;
    for (QAction* act : mb->actions()) {
        if (act && act->menu()) {
            QString title = act->text();
            title.remove(QLatin1Char('&'));
            actualMenus.push_back(title);
        }
    }

    const QStringList expectedMenus{
        QStringLiteral("File"),
        QStringLiteral("Edit"),
        QStringLiteral("Plot"),
        QStringLiteral("Describe"),
        QStringLiteral("Compare"),
        QStringLiteral("Relate"),
        QStringLiteral("Forecast"),
        QStringLiteral("SPC"),
        QStringLiteral("DOE"),
        QStringLiteral("SnapStats"),
        QStringLiteral("Statlets"),
        QStringLiteral("Tools"),
        QStringLiteral("Interfaces"),
        QStringLiteral("Window"),
        QStringLiteral("Help")
    };

    for (const QString& expected : expectedMenus) {
        QVERIFY2(actualMenus.contains(expected),
                 qPrintable(QStringLiteral("Missing menu: %1 (found: %2)")
                                .arg(expected, actualMenus.join(QStringLiteral(", ")))));
    }

    // Verify Tools and Interfaces menus include their registered procedures
    int toolsActionCount = 0;
    int ifaceActionCount = 0;
    for (QAction* act : mb->actions()) {
        if (!act || !act->menu()) continue;
        QString title = act->text();
        title.remove(QLatin1Char('&'));
        if (title == QStringLiteral("Tools")) {
            toolsActionCount = static_cast<int>(act->menu()->actions().size());
        } else if (title == QStringLiteral("Interfaces")) {
            ifaceActionCount = static_cast<int>(act->menu()->actions().size());
        }
    }
    QVERIFY2(toolsActionCount >= 8, qPrintable(QStringLiteral("Tools menu too small: %1").arg(toolsActionCount)));
    QVERIFY2(ifaceActionCount >= 6, qPrintable(QStringLiteral("Interfaces menu too small: %1").arg(ifaceActionCount)));

    QString report;
    const bool ok = win.runSelfTest(&report);
    QVERIFY2(ok, qPrintable(report));
    QVERIFY2(report.contains(QStringLiteral("0 failed")), qPrintable(report));
}

void StatStudioUiTests::testDataBookWidgetSync() {
    st::app::AppService app;
    auto lres = app.load_sample("bodytemp", 0);
    QVERIFY2(lres.has_value(), lres ? "" : lres.error().message.c_str());

    st::ui::DataBookWidget widget(app);
    widget.refreshAll();

    auto* tabs = widget.findChild<QTabWidget*>();
    QVERIFY(tabs != nullptr);
    QCOMPARE(tabs->count(), static_cast<int>(st::model::DataBook::kMaxSheets));
    QCOMPARE(tabs->count(), 26);

    auto* view = qobject_cast<QTableView*>(tabs->widget(0));
    QVERIFY(view != nullptr);
    auto* tbl = view->model();
    QVERIFY(tbl != nullptr);

    const auto& sheet0 = app.session().databook.sheet(0);
    QVERIFY(sheet0.row_count() > 0);
    QVERIFY(sheet0.col_count() > 0);
    QCOMPARE(tbl->rowCount(), static_cast<int>(sheet0.row_count()));
    QCOMPARE(tbl->columnCount(), static_cast<int>(sheet0.col_count()));

    // Find a numeric column to edit and verify sync back to DataBook
    int numCol = -1;
    for (std::size_t c = 0; c < sheet0.columns.size(); ++c) {
        if (sheet0.columns[c].type == st::model::ColumnType::Numeric) {
            numCol = static_cast<int>(c);
            break;
        }
    }
    QVERIFY(numCol >= 0);

    QSignalSpy modifiedSpy(&widget, &st::ui::DataBookWidget::sheetModified);
    const QModelIndex cell = tbl->index(0, numCol);
    QVERIFY(cell.isValid());
    QVERIFY(tbl->flags(cell).testFlag(Qt::ItemIsEditable));
    const double originalValue = app.session().databook.sheet(0)
                                     .columns[static_cast<std::size_t>(numCol)]
                                     .numeric[0];
    const double targetValue = (cell.data().toString() == QStringLiteral("101.25")) ? 102.5 : 101.25;
    QVERIFY(tbl->setData(cell, QString::number(targetValue, 'g', 10)));

    QCOMPARE(modifiedSpy.count(), 1);
    const double synced = app.session().databook.sheet(0)
                              .columns[static_cast<std::size_t>(numCol)]
                              .numeric[0];
    QVERIFY2(std::abs(synced - targetValue) < 1e-9,
             qPrintable(QStringLiteral("Expected synced value %1, got %2")
                            .arg(targetValue)
                            .arg(synced)));

    // Verify edit is undoable and redoable via Session command stack
    QVERIFY(app.session().can_undo());
    QVERIFY(app.session().undo().has_value());
    const double undone = app.session().databook.sheet(0)
                              .columns[static_cast<std::size_t>(numCol)]
                              .numeric[0];
    QVERIFY2(std::abs(undone - originalValue) < 1e-9, "Undo did not restore original cell value");
    QVERIFY(app.session().can_redo());
    QVERIFY(app.session().redo().has_value());
    const double redone = app.session().databook.sheet(0)
                              .columns[static_cast<std::size_t>(numCol)]
                              .numeric[0];
    QVERIFY2(std::abs(redone - targetValue) < 1e-9, "Redo did not restore edited cell value");
}

void StatStudioUiTests::testProcedureDialogs() {
    st::app::AppService app;
    auto lres = app.load_sample("bodytemp", 0);
    QVERIFY2(lres.has_value(), lres ? "" : lres.error().message.c_str());

    const std::vector<std::string> procIds{"ONEVAR", "SREG", "XBARRCHART"};
    for (const auto& id : procIds) {
        auto proc = app.registry().find(id);
        QVERIFY2(proc != nullptr, id.c_str());

        const auto meta = proc->metadata();
        const auto fields = proc->inputs();
        const auto options = proc->options();
        const auto panes = proc->outputs();
        const auto saveItems = proc->save_items();

        st::engine::ProcedureRequest req;
        req.preferences = app.session().preferences;

        st::ui::ProcedureInputDialog inputDlg(meta, fields, app.session().databook, req);
        auto* varList = inputDlg.findChild<QListWidget*>();
        QVERIFY(varList != nullptr);
        QVERIFY2(varList->count() > 0, id.c_str());
        const auto selectedInputs = inputDlg.selectedInputs();
        QVERIFY(selectedInputs.size() <= fields.size());
        (void)inputDlg.selectExpression();

        st::ui::ProcedureOptionsDialog optDlg(meta, options, req.options);
        const auto optJson = optDlg.optionsJson();
        QVERIFY(optJson.is_object() || optJson.is_null());

        st::ui::TablesGraphsDialog tgDlg(meta, panes, req.enabled_outputs);
        const auto tgChecks = tgDlg.findChildren<QCheckBox*>();
        QCOMPARE(tgChecks.size(), static_cast<qsizetype>(panes.size()));
        const auto enabledOut = tgDlg.enabledOutputs();
        QVERIFY(enabledOut.size() <= panes.size());

        st::ui::SaveResultsDialog saveDlg(meta, saveItems);
        const auto saveChecks = saveDlg.findChildren<QCheckBox*>();
        QCOMPARE(saveChecks.size(), static_cast<qsizetype>(saveItems.size()));
        const auto mappings = saveDlg.selectedMappings();
        QVERIFY(mappings.size() <= saveItems.size());
    }
}

void StatStudioUiTests::testAnalysisWindow() {
    st::app::AppService app;
    st::core::JobContext job;

    struct Case {
        std::string sample;
        std::string procId;
        std::map<std::string, std::string> inputs;
    };

    const std::vector<Case> cases{
        {"bodytemp", "ONEVAR", {{"Data", "Temperature"}}},
        {"process", "XBARRCHART", {{"Data", "Measurement"}, {"Subgroup", "Subgroup"}}}
    };

    for (const auto& tc : cases) {
        auto lres = app.load_sample(tc.sample, 0);
        QVERIFY2(lres.has_value(), lres ? "" : lres.error().message.c_str());

        st::engine::ProcedureRequest req;
        req.preferences = app.session().preferences;
        req.inputs = tc.inputs;

        auto res = app.run_procedure(tc.procId, req, job);
        QVERIFY2(res.has_value(), res ? "" : res.error().message.c_str());

        st::ui::AnalysisWindow aw(app, tc.procId, req, *res);
        aw.resize(1024, 680);
        aw.show();
        QCoreApplication::processEvents();

        QCOMPARE(QString::fromStdString(aw.procedureId()), QString::fromStdString(tc.procId));

        const auto tables = aw.findChildren<QTableWidget*>();
        const auto plots = aw.findChildren<st::ui::PlotCanvasWidget*>();
        auto* summary = aw.findChild<QTextBrowser*>();
        QVERIFY(summary != nullptr);
        QVERIFY(!summary->toPlainText().trimmed().isEmpty());
        QVERIFY2(!tables.isEmpty(), tc.procId.c_str());
        QVERIFY2(!plots.isEmpty(), tc.procId.c_str());

        auto* splitter = aw.findChild<QSplitter*>();
        QVERIFY(splitter != nullptr);
        QVERIFY(splitter->count() >= 2);
        QWidget* leftPane = splitter->widget(0);
        QVERIFY(leftPane != nullptr);
        QVERIFY(!leftPane->isHidden());

        // Double-click plot canvas to maximize, then again to restore
        auto* canvas = plots.first();
        QTest::mouseDClick(canvas, Qt::LeftButton);
        QCoreApplication::processEvents();
        QVERIFY(leftPane->isHidden());

        QTest::mouseDClick(canvas, Qt::LeftButton);
        QCoreApplication::processEvents();
        QVERIFY(!leftPane->isHidden());
    }
}

void StatStudioUiTests::testPlotCanvasAllKinds() {
    using st::engine::PlotKind;

    const std::vector<std::pair<PlotKind, std::string>> kinds{
        {PlotKind::Scatter, "Scatter"},
        {PlotKind::Line, "Line"},
        {PlotKind::Bar, "Bar"},
        {PlotKind::Histogram, "Histogram"},
        {PlotKind::BoxWhisker, "BoxWhisker"},
        {PlotKind::ControlChart, "ControlChart"},
        {PlotKind::Pareto, "Pareto"},
        {PlotKind::Heatmap, "Heatmap"},
        {PlotKind::Pie, "Pie"},
        {PlotKind::ProbabilityPlot, "ProbabilityPlot"},
        {PlotKind::DensityTrace, "DensityTrace"},
        {PlotKind::Radar, "Radar"},
        {PlotKind::Candlestick, "Candlestick"},
        {PlotKind::Waterfall, "Waterfall"},
        {PlotKind::Ternary, "Ternary"}
    };

    QCOMPARE(kinds.size(), std::size_t{15});

    st::ui::PlotCanvasWidget canvas;
    st::model::GraphicsProfile profile;
    canvas.setGraphicsProfile(profile);

    for (const auto& [kind, label] : kinds) {
        const auto spec = makeSamplePlotSpec(kind, label);
        canvas.setPlotSpec(spec);
        const QImage img = canvas.renderToImage(640, 400);
        QVERIFY2(!img.isNull(), label.c_str());
        QCOMPARE(img.width(), 640);
        QCOMPARE(img.height(), 400);
        const std::size_t distinct = countDistinctColors(img);
        QVERIFY2(distinct >= 3,
                 qPrintable(QStringLiteral("%1 rendered with only %2 distinct colors")
                                .arg(QString::fromStdString(label))
                                .arg(static_cast<qulonglong>(distinct))));
    }

    QTemporaryDir tempDir;
    QVERIFY(tempDir.isValid());
    const QString svgPath = tempDir.filePath(QStringLiteral("test_plot.svg"));
    canvas.setPlotSpec(makeSamplePlotSpec(PlotKind::Scatter, "SVG Export Test"));
    QVERIFY(canvas.exportSvg(svgPath, 640, 400));

    QFile svgFile(svgPath);
    QVERIFY(svgFile.open(QIODevice::ReadOnly));
    const QByteArray svgBytes = svgFile.readAll();
    QVERIFY(!svgBytes.isEmpty());
    QVERIFY(svgBytes.contains("<svg"));
}

void StatStudioUiTests::testToolWidgets() {
    st::app::AppService app;
    auto lres = app.load_sample("bodytemp", 0);
    QVERIFY2(lres.has_value(), lres ? "" : lres.error().message.c_str());

    const auto& profile = app.session().preferences.graphics_profile;
    const auto spec = makeSamplePlotSpec(st::engine::PlotKind::Scatter, "Tool Widget Plot");

    // 1. StatReporterWidget
    {
        st::ui::StatReporterWidget reporter;
        reporter.appendEntry(QStringLiteral("One-Variable Summary"),
                             QStringLiteral("<p>Mean = 98.25</p>"),
                             QStringLiteral("ONEVAR"));
        const QString html = reporter.combinedHtml();
        QVERIFY(html.contains(QStringLiteral("One-Variable Summary")));
        QVERIFY(html.contains(QStringLiteral("Mean = 98.25")));
        QVERIFY(html.contains(QStringLiteral("ONEVAR")));
        reporter.clearAll();
        QVERIFY(!reporter.combinedHtml().contains(QStringLiteral("Mean = 98.25")));
    }

    // 2. StatGalleryWidget
    {
        st::ui::StatGalleryWidget gallery;
        gallery.addPlot(QStringLiteral("Sample Scatter"), spec, profile);
        QCOMPARE(gallery.findChildren<st::ui::PlotCanvasWidget*>().size(), qsizetype{1});
        gallery.clearAll();
    }

    // 3. DashboardWidget
    {
        st::ui::DashboardWidget dashboard;
        dashboard.addCard(QStringLiteral("Process Monitor"),
                          QStringLiteral("warning"),
                          QStringLiteral("Mean shifted +0.3 sigma"),
                          QStringLiteral("XBARRCHART"),
                          spec,
                          profile);
        QCOMPARE(dashboard.findChildren<st::ui::PlotCanvasWidget*>().size(), qsizetype{1});
        dashboard.clearAll();
    }

    // 4. StatWizardDialog
    {
        st::ui::StatWizardDialog wizard(app.registry());
        auto* list = wizard.findChild<QListWidget*>();
        auto* search = wizard.findChild<QLineEdit*>();
        QVERIFY(list != nullptr);
        QVERIFY(search != nullptr);
        QVERIFY(list->count() > 0);
        search->setText(QStringLiteral("ONEVAR"));
        QVERIFY(list->count() > 0);
        bool foundOnevar = false;
        for (int i = 0; i < list->count(); ++i) {
            if (list->item(i)->data(Qt::UserRole).toString() == QStringLiteral("ONEVAR")) {
                foundOnevar = true;
                break;
            }
        }
        QVERIFY(foundOnevar);
    }

    // 5. XmlScriptDialog
    {
        st::ui::XmlScriptDialog xmlDlg(app);
        QSignalSpy spy(&xmlDlg, &st::ui::XmlScriptDialog::scriptExecuted);
        QPushButton* runBtn = nullptr;
        QPushButton* serBtn = nullptr;
        for (auto* btn : xmlDlg.findChildren<QPushButton*>()) {
            if (btn->text() == QStringLiteral("Run Script")) runBtn = btn;
            if (btn->text() == QStringLiteral("Serialize Session")) serBtn = btn;
        }
        QVERIFY(runBtn != nullptr);
        QVERIFY(serBtn != nullptr);

        runBtn->click();
        QTRY_COMPARE_WITH_TIMEOUT(spy.count(), 1, 20000);  // runs on a worker thread
        const int procsRun = spy.at(0).at(0).toInt();
        const int errors = spy.at(0).at(1).toInt();
        QVERIFY(procsRun >= 1);
        QCOMPARE(errors, 0);

        serBtn->click();
        const auto editors = xmlDlg.findChildren<QPlainTextEdit*>();
        QVERIFY(!editors.isEmpty());
        QVERIFY(!editors.first()->toPlainText().trimmed().isEmpty());
    }

    // 6. ExpressionEvaluatorDialog
    {
        st::ui::ExpressionEvaluatorDialog exprDlg(app);
        auto edits = exprDlg.findChildren<QLineEdit*>();
        auto* browser = exprDlg.findChild<QTextBrowser*>();
        QPushButton* evalBtn = nullptr;
        for (auto* btn : exprDlg.findChildren<QPushButton*>()) {
            if (btn->text() == QStringLiteral("Evaluate")) evalBtn = btn;
        }
        QVERIFY(!edits.isEmpty());
        QVERIFY(browser != nullptr);
        QVERIFY(evalBtn != nullptr);

        edits.first()->setText(QStringLiteral("MEAN(Temperature)"));
        evalBtn->click();
        const QString outText = browser->toPlainText().trimmed();
        QVERIFY(!outText.isEmpty());
        QVERIFY2(!outText.contains(QStringLiteral("Error:")), qPrintable(outText));
    }

    // 7. PreferencesDialog
    {
        st::model::SystemPreferences prefs = app.session().preferences;
        const int newDigits = (prefs.significant_digits == 8) ? 7 : 8;
        st::ui::PreferencesDialog prefsDlg(prefs);

        auto spins = prefsDlg.findChildren<QSpinBox*>();
        QVERIFY(!spins.isEmpty());
        spins.first()->setValue(newDigits);

        auto* box = prefsDlg.findChild<QDialogButtonBox*>();
        QVERIFY(box != nullptr);
        QPushButton* okBtn = box->button(QDialogButtonBox::Ok);
        QVERIFY(okBtn != nullptr);
        okBtn->click();

        QCOMPARE(prefs.significant_digits, newDigits);
    }
}

QTEST_MAIN(StatStudioUiTests)
#include "test_ui.moc"
