#include "st/ui/main_window.hpp"

#include "st/ui/analysis_window.hpp"
#include "st/ui/plot_canvas_widget.hpp"
#include "st/ui/procedure_dialogs.hpp"

#include <QApplication>
#include <QFileDialog>
#include <QImage>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QStatusBar>
#include <QTabBar>
#include <QToolBar>

#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <vector>

namespace st::ui {

namespace {

[[nodiscard]] bool image_has_non_blank_pixels(const QImage& img) {
    if (img.isNull() || img.width() < 8 || img.height() < 8) return false;
    const QRgb ref = img.pixel(0, 0);
    int diffCount = 0;
    const int stepX = std::max(1, img.width() / 64);
    const int stepY = std::max(1, img.height() / 64);
    for (int y = 0; y < img.height(); y += stepY) {
        for (int x = 0; x < img.width(); x += stepX) {
            if (img.pixel(x, y) != ref) {
                if (++diffCount >= 12) return true;
            }
        }
    }
    return false;
}

}  // namespace

MainWindow::MainWindow(st::app::AppService& app, QWidget* parent)
    : QMainWindow(parent), app_(app) {
    setWindowTitle(QStringLiteral("StatStudio — Statistical Analytics & SPC Workbench"));
    resize(1380, 860);

    applyLightTheme();

    workspace_ = new QTabWidget(this);
    workspace_->setTabsClosable(true);
    workspace_->setDocumentMode(true);
    setCentralWidget(workspace_);

    databookWidget_ = new DataBookWidget(app_, workspace_);
    reporterWidget_ = new StatReporterWidget(workspace_);
    galleryWidget_ = new StatGalleryWidget(workspace_);
    dashboardWidget_ = new DashboardWidget(workspace_);

    workspace_->addTab(databookWidget_, QStringLiteral("DataBook"));
    workspace_->addTab(reporterWidget_, QStringLiteral("StatReporter"));
    workspace_->addTab(galleryWidget_, QStringLiteral("StatGallery"));
    workspace_->addTab(dashboardWidget_, QStringLiteral("Dashboard"));

    // Core workspace tabs cannot be closed
    if (auto* tb = workspace_->tabBar()) {
        for (int i = 0; i < 4; ++i) {
            tb->setTabButton(i, QTabBar::RightSide, nullptr);
            tb->setTabButton(i, QTabBar::LeftSide, nullptr);
        }
    }

    connect(workspace_, &QTabWidget::tabCloseRequested, this, &MainWindow::onCloseTab);
    connect(databookWidget_, &DataBookWidget::statusMessage, this,
            [this](const QString& m) { statusBar()->showMessage(m, 4000); });

    buildMenus();
    buildQuickToolbar();

    statusBar()->showMessage(
        QStringLiteral("Ready — %1 procedures registered across %2 domains")
            .arg(static_cast<int>(app_.registry().size()))
            .arg(static_cast<int>(st::app::compiled_proc_domains().size())));
}

void MainWindow::applyLightTheme() {
    setStyleSheet(QStringLiteral(
        "QMainWindow { background: #F8FAFC; color: #0F172A; }"
        "QMenuBar { background: #FFFFFF; border-bottom: 1px solid #E2E8F0; padding: 2px 4px; }"
        "QMenuBar::item:selected { background: #EFF6FF; color: #1D4ED8; }"
        "QMenu { background: #FFFFFF; border: 1px solid #CBD5E1; }"
        "QMenu::item:selected { background: #2563EB; color: #FFFFFF; }"
        "QToolBar { background: #F1F5F9; border-bottom: 1px solid #CBD5E1; spacing: 4px; padding: 3px; }"
        "QToolButton { padding: 4px 8px; border-radius: 4px; color: #1E293B; }"
        "QToolButton:hover { background: #DBEAFE; color: #1D4ED8; }"
        "QTabBar::tab { background: #E2E8F0; color: #334155; padding: 6px 14px; border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px; }"
        "QTabBar::tab:selected { background: #FFFFFF; color: #1E3A8A; font-weight: 600; border-bottom: 2px solid #2563EB; }"
        "QTableWidget { background: #FFFFFF; alternate-background-color: #F8FAFC; gridline-color: #E2E8F0; }"
        "QHeaderView::section { background: #F1F5F9; color: #1E293B; font-weight: 600; padding: 4px; border: 1px solid #E2E8F0; }"
        "QStatusBar { background: #FFFFFF; border-top: 1px solid #E2E8F0; color: #475569; }"
    ));
}

void MainWindow::buildMenus() {
    auto* mb = menuBar();

    // File
    auto* fileMenu = mb->addMenu(QStringLiteral("&File"));
    fileMenu->addAction(QStringLiteral("&New Project"), this, &MainWindow::onNewProject);
    fileMenu->addAction(QStringLiteral("&Open Project (.stproj)..."), this, &MainWindow::onOpenProject);
    fileMenu->addAction(QStringLiteral("&Save Project (.stproj)..."), this, &MainWindow::onSaveProject);
    fileMenu->addSeparator();
    fileMenu->addAction(QStringLiteral("Import CSV/TSV..."), this, &MainWindow::onImportCsv);
    fileMenu->addAction(QStringLiteral("Export CSV..."), this, &MainWindow::onExportCsv);
    fileMenu->addAction(QStringLiteral("Import GeoEAS (.dat)..."), this, &MainWindow::onImportGeoEas);
    fileMenu->addAction(QStringLiteral("Export GeoEAS (.dat)..."), this, &MainWindow::onExportGeoEas);
    fileMenu->addSeparator();
    fileMenu->addAction(QStringLiteral("Import GeostatWorkbench Project (.gwproj)..."), this, &MainWindow::onImportGwproj);
    fileMenu->addAction(QStringLiteral("Import GeostatWorkbench Columns (.gwcol)..."), this, &MainWindow::onImportGwcol);
    fileMenu->addAction(QStringLiteral("Export GeostatWorkbench Columns (.gwcol)..."), this, &MainWindow::onExportGwcol);
    fileMenu->addSeparator();
    auto* samplesMenu = fileMenu->addMenu(QStringLiteral("Load Sample Dataset"));
    for (const auto& s : st::app::AppService::list_samples()) {
        const QString name = QString::fromStdString(s.name);
        samplesMenu->addAction(
            QStringLiteral("%1 — %2").arg(name, QString::fromStdString(s.description).left(48)),
            this, [this, name]() { onLoadSample(name); });
    }
    fileMenu->addSeparator();
    fileMenu->addAction(QStringLiteral("E&xit"), this, &QWidget::close);

    // Edit
    auto* editMenu = mb->addMenu(QStringLiteral("&Edit"));
    editMenu->addAction(QStringLiteral("Undo"), this, [this]() {
        if (app_.session().can_undo()) {
            (void)app_.session().undo();
            databookWidget_->refreshAll();
        }
    });
    editMenu->addAction(QStringLiteral("Redo"), this, [this]() {
        if (app_.session().can_redo()) {
            (void)app_.session().redo();
            databookWidget_->refreshAll();
        }
    });
    editMenu->addSeparator();
    editMenu->addAction(QStringLiteral("Preferences..."), this, &MainWindow::onPreferences);

    // Dynamic statistical domain menus matching the required menu bar
    const std::vector<std::string> categories{
        "Plot", "Describe", "Compare", "Relate", "Forecast",
        "SPC", "DOE", "SnapStats", "Statlets"
    };
    for (const auto& cat : categories) {
        auto* m = mb->addMenu(QString::fromStdString(cat));
        populateCategoryMenu(m, cat);
    }

    // Tools
    auto* toolsMenu = mb->addMenu(QStringLiteral("&Tools"));
    toolsMenu->addAction(QStringLiteral("StatWizard..."), this, &MainWindow::onStatWizard);
    toolsMenu->addAction(QStringLiteral("Expression Evaluator..."), this, &MainWindow::onExpressionEvaluator);
    toolsMenu->addAction(QStringLiteral("XML Script Editor (.sgs)..."), this, &MainWindow::onXmlScript);
    toolsMenu->addSeparator();
    populateCategoryMenu(toolsMenu, "Tools");

    // Interfaces
    auto* ifaceMenu = mb->addMenu(QStringLiteral("&Interfaces"));
    ifaceMenu->addAction(QStringLiteral("GeoEAS (.dat) Import..."), this, &MainWindow::onImportGeoEas);
    ifaceMenu->addAction(QStringLiteral("GeoEAS (.dat) Export..."), this, &MainWindow::onExportGeoEas);
    ifaceMenu->addAction(QStringLiteral("Run XML Script (.sgs)..."), this, &MainWindow::onXmlScript);
    ifaceMenu->addSeparator();
    populateCategoryMenu(ifaceMenu, "Interfaces");

    // Window
    auto* winMenu = mb->addMenu(QStringLiteral("&Window"));
    winMenu->addAction(QStringLiteral("DataBook"), this, [this]() { workspace_->setCurrentWidget(databookWidget_); });
    winMenu->addAction(QStringLiteral("StatReporter"), this, [this]() { workspace_->setCurrentWidget(reporterWidget_); });
    winMenu->addAction(QStringLiteral("StatGallery"), this, [this]() { workspace_->setCurrentWidget(galleryWidget_); });
    winMenu->addAction(QStringLiteral("Dashboard"), this, [this]() { workspace_->setCurrentWidget(dashboardWidget_); });

    // Help
    auto* helpMenu = mb->addMenu(QStringLiteral("&Help"));
    helpMenu->addAction(QStringLiteral("Run Self-Test"), this, [this]() {
        QString report;
        const bool ok = runSelfTest(&report);
        QMessageBox::information(this, ok ? QStringLiteral("Self-Test Passed") : QStringLiteral("Self-Test Issues"), report);
    });
    helpMenu->addAction(QStringLiteral("About StatStudio"), this, &MainWindow::onAbout);
}

void MainWindow::populateCategoryMenu(QMenu* menu, const std::string& category) {
    const auto items = app_.registry().list_by_category(category);
    if (items.empty()) {
        auto* emptyAct = menu->addAction(QStringLiteral("(no procedures registered)"));
        emptyAct->setEnabled(false);
        return;
    }

    std::map<std::string, QMenu*> submenus;
    for (const auto& m : items) {
        // Parse menu_path: Category/Sub/Item
        QMenu* target = menu;
        const auto slash1 = m.menu_path.find('/');
        if (slash1 != std::string::npos) {
            const auto slash2 = m.menu_path.find('/', slash1 + 1);
            if (slash2 != std::string::npos) {
                const std::string sub = m.menu_path.substr(slash1 + 1, slash2 - slash1 - 1);
                if (!sub.empty()) {
                    auto it = submenus.find(sub);
                    if (it == submenus.end()) {
                        auto* sm = menu->addMenu(QString::fromStdString(sub));
                        submenus[sub] = sm;
                        target = sm;
                    } else {
                        target = it->second;
                    }
                }
            }
        }
        const std::string id = m.id;
        auto* act = target->addAction(QString::fromStdString(m.display_name));
        act->setToolTip(QString::fromStdString(m.summary));
        connect(act, &QAction::triggered, this, [this, id]() { launchProcedure(id); });
    }
}

void MainWindow::buildQuickToolbar() {
    auto* tb = addToolBar(QStringLiteral("Quick Access"));
    tb->setMovable(false);

    auto* wiz = tb->addAction(QStringLiteral("StatWizard"));
    connect(wiz, &QAction::triggered, this, &MainWindow::onStatWizard);
    auto* expr = tb->addAction(QStringLiteral("Expr"));
    connect(expr, &QAction::triggered, this, &MainWindow::onExpressionEvaluator);
    auto* xml = tb->addAction(QStringLiteral("XML Script"));
    connect(xml, &QAction::triggered, this, &MainWindow::onXmlScript);
    tb->addSeparator();

    for (const auto& id : app_.session().preferences.toolbar_shortcuts) {
        if (!app_.registry().contains(id)) continue;
        auto* a = tb->addAction(QString::fromStdString(id));
        const std::string procId = id;
        connect(a, &QAction::triggered, this, [this, procId]() { launchProcedure(procId); });
    }
}

void MainWindow::launchProcedure(const std::string& procedureId) {
    auto proc = app_.registry().find(procedureId);
    if (!proc) {
        QMessageBox::warning(this, QStringLiteral("Unknown Procedure"),
                             QStringLiteral("Procedure '%1' is not registered.")
                                 .arg(QString::fromStdString(procedureId)));
        return;
    }

    st::engine::ProcedureRequest req;
    req.preferences = app_.session().preferences;

    const auto inputSpecs = proc->inputs();
    const auto optSpecs = proc->options();
    if (!inputSpecs.empty()) {
        ProcedureInputDialog dlg(proc->metadata(), inputSpecs, app_.session().databook, req, this);
        if (dlg.exec() != QDialog::Accepted) return;
        req.inputs = dlg.selectedInputs();
        req.select_expr = dlg.selectExpression();
    } else if (!optSpecs.empty()) {
        ProcedureOptionsDialog odlg(proc->metadata(), optSpecs, req.options, this);
        if (odlg.exec() != QDialog::Accepted) return;
        req.options = odlg.optionsJson();
    }

    st::core::JobContext job;
    auto res = app_.run_procedure(proc->metadata().id, req, job);
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Procedure Error"),
                             QString::fromStdString(res.error().message));
        return;
    }

    st::model::AnalysisInstance inst;
    inst.procedure_id = proc->metadata().id;
    inst.title = res->title.empty() ? proc->metadata().display_name : res->title;
    inst.inputs = req.inputs;
    inst.select_expr = req.select_expr;
    inst.options = req.options;
    inst.enabled_outputs = req.enabled_outputs;
    inst.dependencies.push_back(
        {static_cast<st::model::ObjectId>(app_.session().databook.active_sheet_index() + 1),
         app_.session().databook.active_sheet().rev,
         ""});
    app_.session().add_analysis(std::move(inst));

    openAnalysisWindow(proc->metadata().id, req, *res);
}

void MainWindow::openAnalysisWindow(const std::string& procId,
                                    const st::engine::ProcedureRequest& req,
                                    const st::engine::ProcedureOutput& out) {
    auto* aw = new AnalysisWindow(app_, procId, req, out, workspace_);
    connect(aw, &AnalysisWindow::addToReporter, this,
            [this](const QString& title, const QString& html, const QString& pid) {
                reporterWidget_->appendEntry(title, html, pid);
                app_.session().reporter.push_back(
                    {title.toStdString(), html.toStdString(), pid.toStdString()});
            });
    connect(aw, &AnalysisWindow::addToGallery, this,
            [this](const QString& title, const st::engine::PlotSpec& spec) {
                galleryWidget_->addPlot(title, spec, app_.session().preferences.graphics_profile);
                const int slotIdx = static_cast<int>(app_.session().gallery.size());
                app_.session().gallery.push_back(
                    {0, slotIdx, title.toStdString(), spec.to_json()});
            });
    connect(aw, &AnalysisWindow::addToDashboard, this,
            [this](const QString& title, const QString& status, const QString& summary,
                   const QString& pid, const st::engine::PlotSpec& spec) {
                dashboardWidget_->addCard(title, status, summary, pid, spec,
                                          app_.session().preferences.graphics_profile);
                const int cardIdx = static_cast<int>(app_.session().dashboard.size());
                app_.session().dashboard.push_back(
                    {cardIdx, title.toStdString(), status.toStdString(),
                     summary.toStdString(), pid.toStdString(), spec.to_json()});
            });
    connect(aw, &AnalysisWindow::dataBookChanged, databookWidget_, &DataBookWidget::refreshSheet);
    connect(aw, &AnalysisWindow::statusMessage, this,
            [this](const QString& m) { statusBar()->showMessage(m, 4000); });

    const QString tabTitle = QString::fromStdString(out.title.empty() ? procId : out.title).left(28);
    const int idx = workspace_->addTab(aw, tabTitle);
    workspace_->setCurrentIndex(idx);
}

void MainWindow::onNewProject() {
    app_.session().reset();
    databookWidget_->refreshAll();
    reporterWidget_->clearAll();
    galleryWidget_->clearAll();
    dashboardWidget_->clearAll();
    statusBar()->showMessage(QStringLiteral("New project created"), 3000);
}

void MainWindow::onOpenProject() {
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Open Project"), QString(),
        QStringLiteral("StatStudio Project (*.stproj *.json);;All Files (*.*)"));
    if (path.isEmpty()) return;
    auto res = app_.open_project(path.toStdString());
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Open Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    databookWidget_->refreshAll();
    reporterWidget_->clearAll();
    for (const auto& r : app_.session().reporter) {
        reporterWidget_->appendEntry(QString::fromStdString(r.title),
                                     QString::fromStdString(r.html_content),
                                     QString::fromStdString(r.source_procedure));
    }
    galleryWidget_->clearAll();
    for (const auto& g : app_.session().gallery) {
        galleryWidget_->addPlot(QString::fromStdString(g.title),
                                st::engine::PlotSpec::from_json(g.plot_json),
                                app_.session().preferences.graphics_profile);
    }
    dashboardWidget_->clearAll();
    for (const auto& d : app_.session().dashboard) {
        dashboardWidget_->addCard(QString::fromStdString(d.title),
                                  QString::fromStdString(d.alert_status),
                                  QString::fromStdString(d.summary),
                                  QString::fromStdString(d.source_procedure),
                                  st::engine::PlotSpec::from_json(d.plot_json),
                                  app_.session().preferences.graphics_profile);
    }
    st::core::JobContext job;
    for (const auto& a : app_.session().analyses) {
        st::engine::ProcedureRequest req;
        req.inputs = a.inputs;
        req.select_expr = a.select_expr;
        req.options = a.options;
        req.enabled_outputs = a.enabled_outputs;
        req.preferences = app_.session().preferences;
        auto ares = app_.run_procedure(a.procedure_id, req, job, false);
        if (ares) {
            openAnalysisWindow(a.procedure_id, req, *ares);
        }
    }
    statusBar()->showMessage(QStringLiteral("Opened %1").arg(path), 4000);
}

void MainWindow::onSaveProject() {
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Save Project"), QString(),
        QStringLiteral("StatStudio Project (*.stproj);;All Files (*.*)"));
    if (path.isEmpty()) return;
    auto res = app_.save_project(path.toStdString());
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Save Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    statusBar()->showMessage(QStringLiteral("Saved %1").arg(path), 4000);
}

void MainWindow::onImportCsv() {
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Import CSV/TSV"), QString(),
        QStringLiteral("Delimited Text (*.csv *.tsv *.txt);;All Files (*.*)"));
    if (path.isEmpty()) return;
    const auto idx = app_.session().databook.active_sheet_index();
    auto res = app_.import_csv(path.toStdString(), 0, idx);
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Import Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    databookWidget_->refreshSheet(idx);
    workspace_->setCurrentWidget(databookWidget_);
}

void MainWindow::onExportCsv() {
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export CSV"), QString(),
        QStringLiteral("CSV Files (*.csv);;All Files (*.*)"));
    if (path.isEmpty()) return;
    auto res = app_.export_csv(path.toStdString());
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Export Error"),
                             QString::fromStdString(res.error().message));
    }
}

void MainWindow::onImportGeoEas() {
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Import GeoEAS (.dat)"), QString(),
        QStringLiteral("GeoEAS Files (*.dat *.gslib *.geoeas);;All Files (*.*)"));
    if (path.isEmpty()) return;
    const auto idx = app_.session().databook.active_sheet_index();
    auto res = app_.import_geoeas(path.toStdString(), idx);
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Import Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    databookWidget_->refreshSheet(idx);
    workspace_->setCurrentWidget(databookWidget_);
}

void MainWindow::onExportGeoEas() {
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export GeoEAS (.dat)"), QString(),
        QStringLiteral("GeoEAS Files (*.dat);;All Files (*.*)"));
    if (path.isEmpty()) return;
    auto res = app_.export_geoeas(path.toStdString());
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Export Error"),
                             QString::fromStdString(res.error().message));
    }
}

void MainWindow::onImportGwproj() {
    const QString dir = QFileDialog::getExistingDirectory(
        this, QStringLiteral("Import GeostatWorkbench Project (.gwproj)"));
    if (dir.isEmpty()) return;
    auto res = app_.import_gwproj(dir.toStdString());
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Import Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    databookWidget_->refreshAll();
    workspace_->setCurrentWidget(databookWidget_);
    statusBar()->showMessage(
        QStringLiteral("Imported %1 dataset(s) from GeostatWorkbench project").arg(static_cast<int>(*res)),
        5000);
}

void MainWindow::onImportGwcol() {
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Import GeostatWorkbench Columns (.gwcol)"), QString(),
        QStringLiteral("GeostatWorkbench Columns (*.gwcol);;All Files (*.*)"));
    if (path.isEmpty()) return;
    const auto idx = app_.session().databook.active_sheet_index();
    auto res = app_.import_gwcol(path.toStdString(), idx);
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Import Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    databookWidget_->refreshSheet(idx);
    workspace_->setCurrentWidget(databookWidget_);
}

void MainWindow::onExportGwcol() {
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export GeostatWorkbench Columns (.gwcol)"), QString(),
        QStringLiteral("GeostatWorkbench Columns (*.gwcol);;All Files (*.*)"));
    if (path.isEmpty()) return;
    auto res = app_.export_gwcol(path.toStdString());
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Export Error"),
                             QString::fromStdString(res.error().message));
    }
}

void MainWindow::onLoadSample(const QString& name) {
    const auto idx = app_.session().databook.active_sheet_index();
    auto res = app_.load_sample(name.toStdString(), idx);
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Sample Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    databookWidget_->refreshSheet(idx);
    workspace_->setCurrentWidget(databookWidget_);
    statusBar()->showMessage(QStringLiteral("Loaded sample dataset '%1'").arg(name), 4000);
}

void MainWindow::onStatWizard() {
    StatWizardDialog dlg(app_.registry(), this);
    if (dlg.exec() == QDialog::Accepted && !dlg.selectedProcedureId().empty()) {
        launchProcedure(dlg.selectedProcedureId());
    }
}

void MainWindow::onXmlScript() {
    XmlScriptDialog dlg(app_, this);
    connect(&dlg, &XmlScriptDialog::scriptExecuted, this, [this](int, int) {
        databookWidget_->refreshAll();
    });
    dlg.exec();
}

void MainWindow::onExpressionEvaluator() {
    ExpressionEvaluatorDialog dlg(app_, this);
    connect(&dlg, &ExpressionEvaluatorDialog::columnCreated,
            databookWidget_, &DataBookWidget::refreshSheet);
    dlg.exec();
}

void MainWindow::onPreferences() {
    PreferencesDialog dlg(app_.session().preferences, this);
    dlg.exec();
}

void MainWindow::onAbout() {
    const auto domains = st::app::compiled_proc_domains();
    QString dlist;
    for (const auto& d : domains) {
        if (!dlist.isEmpty()) dlist += QStringLiteral(", ");
        dlist += QString::fromStdString(d);
    }
    QMessageBox::about(
        this, QStringLiteral("About StatStudio"),
        QStringLiteral("<h3>StatStudio</h3>"
                       "<p>Modern C++23 / Qt 6 statistical analytics, regression, SPC, DOE, and forecasting workbench.</p>"
                       "<p><b>Registered Procedures:</b> %1<br/>"
                       "<b>Domains:</b> %2</p>")
            .arg(static_cast<int>(app_.registry().size()))
            .arg(dlist));
}

void MainWindow::onCloseTab(int index) {
    if (index < 4) return;
    QWidget* w = workspace_->widget(index);
    workspace_->removeTab(index);
    if (w) w->deleteLater();
}

bool MainWindow::runSelfTest(QString* outReport) {
    std::ostringstream log;
    int passed = 0;
    int failed = 0;
    st::core::JobContext job;

    log << "StatStudio GUI self-test\n";
    log << "Registered procedures: " << app_.registry().size() << "\n";

    auto checkProc = [&](const std::string& sample,
                         const std::string& procId,
                         const std::map<std::string, std::string>& inputs) {
        if (!app_.registry().contains(procId)) return;
        auto lres = app_.load_sample(sample);
        if (!lres) {
            log << "[FAIL] load_sample(" << sample << "): " << lres.error().message << "\n";
            ++failed;
            return;
        }
        st::engine::ProcedureRequest req;
        req.inputs = inputs;
        auto res = app_.run_procedure(procId, req, job);
        if (!res) {
            log << "[FAIL] " << procId << ": " << res.error().message << "\n";
            ++failed;
            return;
        }
        databookWidget_->refreshAll();
        openAnalysisWindow(procId, req, *res);

        // Render first plot offscreen and verify non-blank pixels
        if (!res->plots.empty()) {
            PlotCanvasWidget canvas;
            canvas.setGraphicsProfile(app_.session().preferences.graphics_profile);
            canvas.setPlotSpec(res->plots.front());
            const QImage img = canvas.renderToImage(640, 420);
            if (!image_has_non_blank_pixels(img)) {
                log << "[FAIL] Plot render blank for " << procId << "\n";
                ++failed;
                return;
            }
        }

        log << "[PASS] " << procId << " on " << sample
            << " (" << res->tables.size() << " tables, " << res->plots.size() << " plots)\n";
        ++passed;
    };

    checkProc("bodytemp", "ONEVAR", {{"Data", "Temperature"}});
    checkProc("bodytemp", "TWOSAM", {{"Data", "Temperature"}, {"Group", "Gender"}});
    checkProc("cars", "SREG", {{"Y", "MPG"}, {"X", "Weight"}});
    checkProc("process", "XBARRCHART", {{"Data", "Measurement"}, {"Subgroup", "Subgroup"}});

    // XML script round-trip
    if (app_.registry().contains("ONEVAR")) {
        const std::string xml =
            "<statgraphics>\n"
            "  <data Source=\"sample:bodytemp\" Sheet=\"A\"/>\n"
            "  <proc Name=\"ONEVAR\">\n"
            "    <input>\n"
            "      <Data>Temperature</Data>\n"
            "    </input>\n"
            "  </proc>\n"
            "</statgraphics>\n";
        auto xres = app_.run_xml_script(xml, job);
        if (!xres || xres->errors > 0 || xres->procedures_run < 1) {
            log << "[FAIL] XML script execution\n";
            ++failed;
        } else {
            const std::string ser = app_.serialize_xml(true, true);
            if (ser.empty()) {
                log << "[FAIL] XML script serialization empty\n";
                ++failed;
            } else {
                log << "[PASS] XML script round-trip (" << ser.size() << " bytes)\n";
                ++passed;
            }
        }
    }

    log << "Summary: " << passed << " passed, " << failed << " failed\n";
    if (outReport) *outReport = QString::fromStdString(log.str());
    return failed == 0;
}

}  // namespace st::ui
