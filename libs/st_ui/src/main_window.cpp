#include "st/ui/main_window.hpp"

#include "st/ui/job_runner.hpp"
#include "st/ui/look.hpp"
#include "st/ui/plot_canvas_widget.hpp"
#include "st/ui/procedure_dialogs.hpp"
#include "st/ui/prompts.hpp"

#include <QApplication>
#include <QCloseEvent>
#include <QDir>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QMenu>
#include <QMenuBar>
#include <QMimeData>
#include <QStatusBar>
#include <QTabBar>
#include <QToolBar>
#include <QUuid>

#include <algorithm>
#include <map>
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

constexpr int kFixedTabs = 4;
constexpr int kMaxRecent = 8;
constexpr auto kRecentKey = "recentFiles";
constexpr auto kPreferencesKey = "preferences";
constexpr auto kGeometryKey = "geometry";
constexpr auto kPythonKey = "externalCode/python";
constexpr auto kRKey = "externalCode/r";
constexpr auto kTimeoutKey = "externalCode/timeoutSeconds";

[[nodiscard]] st::model::SystemPreferences defaultPreferences() {
    if (const auto s = appSettings()) {
        const auto j = nlohmann::json::parse(s->value(QLatin1String(kPreferencesKey)).toString().toStdString(),
                                             nullptr, false);
        if (j.is_object()) {
            try {
                return st::model::SystemPreferences::from_json(j);
            } catch (const std::exception&) {
                // Written by another version: start from the built-in defaults.
            }
        }
    }
    return {};
}

}  // namespace

MainWindow::MainWindow(st::app::AppService& app, QWidget* parent)
    : QMainWindow(parent), app_(app) {
    resizeToFit(*this, {1380, 860});
    setAcceptDrops(true);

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
        for (int i = 0; i < kFixedTabs; ++i) {
            tb->setTabButton(i, QTabBar::RightSide, nullptr);
            tb->setTabButton(i, QTabBar::LeftSide, nullptr);
        }
    }

    connect(workspace_, &QTabWidget::tabCloseRequested, this, &MainWindow::onCloseTab);
    connect(databookWidget_, &DataBookWidget::statusMessage, this,
            [this](const QString& m) { statusBar()->showMessage(m, 4000); });
    connect(databookWidget_, &DataBookWidget::sheetModified, this, &MainWindow::updateState);

    // Keep the session's lists in step with what the user removes.
    auto erased = [this](auto& list, int index) {
        if (static_cast<std::size_t>(index) < list.size()) list.erase(list.begin() + index);
        app_.mark_modified();
        updateState();
    };
    auto emptied = [this](auto& list) {
        list.clear();
        app_.mark_modified();
        updateState();
    };
    connect(reporterWidget_, &StatReporterWidget::entryRemoved, this,
            [this, erased](int i) { erased(app_.session().reporter, i); });
    connect(reporterWidget_, &StatReporterWidget::cleared, this,
            [this, emptied]() { emptied(app_.session().reporter); });
    connect(galleryWidget_, &StatGalleryWidget::cardRemoved, this,
            [this, erased](int i) { erased(app_.session().gallery, i); });
    connect(galleryWidget_, &StatGalleryWidget::cleared, this,
            [this, emptied]() { emptied(app_.session().gallery); });
    connect(dashboardWidget_, &DashboardWidget::cardRemoved, this,
            [this, erased](int i) { erased(app_.session().dashboard, i); });
    connect(dashboardWidget_, &DashboardWidget::cleared, this,
            [this, emptied]() { emptied(app_.session().dashboard); });

    buildMenus();
    buildQuickToolbar();
    updateState();
    connect(&autosaveTimer_, &QTimer::timeout, this, &MainWindow::autosaveNow);

    statusBar()->showMessage(
        QStringLiteral("Ready — %1 procedures registered across %2 domains")
            .arg(static_cast<int>(app_.registry().size()))
            .arg(static_cast<int>(st::app::compiled_proc_domains().size())));
}

MainWindow::~MainWindow() = default;

void MainWindow::applyLightTheme() {
    useLightColors();
    setStyleSheet(QStringLiteral(
        "QMainWindow { background: #F8FAFC; color: #0F172A; }"
        "QMenuBar { background: #FFFFFF; border-bottom: 1px solid #E2E8F0; padding: 2px 4px; }"
        "QMenuBar::item:selected { background: #EFF6FF; color: #1D4ED8; }"
        "QMenu { background: #FFFFFF; border: 1px solid #CBD5E1; }"
        "QMenu::item:selected { background: #2563EB; color: #FFFFFF; }"
        "QToolBar { background: #F1F5F9; border-bottom: 1px solid #CBD5E1; spacing: 4px; padding: 3px; }"
        "QToolButton { padding: 4px 8px; border-radius: 4px; color: #1E293B; }"
        "QToolButton:hover { background: #DBEAFE; color: #1D4ED8; }"
        "QTabBar QToolButton { padding: 0px; border-radius: 0px; border: 1px solid #CBD5E1; background: #FFFFFF; }"  // room for the arrow
        "QTabBar::tab { background: #E2E8F0; color: #334155; padding: 6px 14px; border-top-left-radius: 4px; border-top-right-radius: 4px; margin-right: 2px; }"
        "QTabBar::tab:selected { background: #FFFFFF; color: #1E3A8A; font-weight: 600; border-bottom: 2px solid #2563EB; }"
        "QTableView { background: #FFFFFF; alternate-background-color: #F8FAFC; gridline-color: #E2E8F0; }"
        "QHeaderView::section { background: #F1F5F9; color: #1E293B; font-weight: 600; padding: 4px; border: 1px solid #E2E8F0; }"
        "QStatusBar { background: #FFFFFF; border-top: 1px solid #E2E8F0; color: #475569; }"
    ));
}

void MainWindow::buildMenus() {
    auto* mb = menuBar();

    // File
    auto* fileMenu = mb->addMenu(QStringLiteral("&File"));
    fileMenu->addAction(QStringLiteral("&New Project"), QKeySequence::New, this, &MainWindow::onNewProject);
    fileMenu->addAction(QStringLiteral("&Open Project (.stproj)..."), QKeySequence::Open, this, &MainWindow::onOpenProject);
    auto* recentMenu = fileMenu->addMenu(QStringLiteral("Open &Recent"));
    connect(recentMenu, &QMenu::aboutToShow, this, [this, recentMenu]() { populateRecentMenu(recentMenu); });
    fileMenu->addAction(QStringLiteral("&Save Project"), QKeySequence::Save, this, &MainWindow::onSaveProject);
    fileMenu->addAction(QStringLiteral("Save Project &As..."), QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_S),
                        this, &MainWindow::onSaveProjectAs);
    fileMenu->addSeparator();
    // Data files go to the sheet shown in the DataBook.
    auto onSheet = [this](void (DataBookWidget::*slot)()) {
        return [this, slot]() {
            workspace_->setCurrentWidget(databookWidget_);
            (databookWidget_->*slot)();
        };
    };
    fileMenu->addAction(QStringLiteral("Import CSV/TSV..."), this, onSheet(&DataBookWidget::onImportCsv));
    fileMenu->addAction(QStringLiteral("Export CSV..."), this, onSheet(&DataBookWidget::onExportCsv));
    fileMenu->addAction(QStringLiteral("Import GeoEAS (.dat)..."), this, onSheet(&DataBookWidget::onImportGeoEas));
    fileMenu->addAction(QStringLiteral("Export GeoEAS (.dat)..."), this, onSheet(&DataBookWidget::onExportGeoEas));
    fileMenu->addSeparator();
    fileMenu->addAction(QStringLiteral("Import GeostatWorkbench Project (.gwproj)..."), this, &MainWindow::onImportGwproj);
    fileMenu->addAction(QStringLiteral("Import GeostatWorkbench Columns (.gwcol)..."), this, onSheet(&DataBookWidget::onImportGwcol));
    fileMenu->addAction(QStringLiteral("Export GeostatWorkbench Columns (.gwcol)..."), this, onSheet(&DataBookWidget::onExportGwcol));
    fileMenu->addSeparator();
    auto* samplesMenu = fileMenu->addMenu(QStringLiteral("Load Sample Dataset"));
    for (const auto& s : st::app::AppService::list_samples()) {
        const QString name = QString::fromStdString(s.name);
        samplesMenu->addAction(
            literalLabel(QStringLiteral("%1 — %2").arg(name, QString::fromStdString(s.description).left(48))),
            this, [this, name]() {
                workspace_->setCurrentWidget(databookWidget_);
                (void)databookWidget_->loadSample(name);
            });
    }
    fileMenu->addSeparator();
    fileMenu->addAction(QStringLiteral("E&xit"), QKeySequence::Quit, this, &QWidget::close);

    // Edit
    auto* editMenu = mb->addMenu(QStringLiteral("&Edit"));
    undoAction_ = editMenu->addAction(QStringLiteral("Undo"), QKeySequence::Undo, this, &MainWindow::onUndo);
    redoAction_ = editMenu->addAction(QStringLiteral("Redo"), QKeySequence::Redo, this, &MainWindow::onRedo);
    editMenu->addSeparator();
    editMenu->addAction(QStringLiteral("Preferences..."), this, &MainWindow::onPreferences);

    // Dynamic statistical domain menus matching the required menu bar
    // (each with its own Alt key).
    const std::vector<std::pair<const char*, std::string>> categories{
        {"&Plot", "Plot"}, {"&Describe", "Describe"}, {"&Compare", "Compare"}, {"&Relate", "Relate"},
        {"Forec&ast", "Forecast"}, {"&SPC", "SPC"}, {"D&OE", "DOE"}, {"S&napStats", "SnapStats"},
        {"Stat&lets", "Statlets"}
    };
    for (const auto& [title, cat] : categories) {
        populateCategoryMenu(mb->addMenu(QLatin1String(title)), cat);
    }

    // Tools
    auto* toolsMenu = mb->addMenu(QStringLiteral("&Tools"));
    toolsMenu->addAction(QStringLiteral("StatWizard..."), QKeySequence(Qt::CTRL | Qt::Key_K), this, &MainWindow::onStatWizard);
    toolsMenu->addAction(QStringLiteral("Expression Evaluator..."), this, &MainWindow::onExpressionEvaluator);
    toolsMenu->addAction(QStringLiteral("XML Script Editor (.sgs)..."), this, &MainWindow::onXmlScript);
    toolsMenu->addSeparator();
    populateCategoryMenu(toolsMenu, "Tools");

    // Interfaces
    auto* ifaceMenu = mb->addMenu(QStringLiteral("&Interfaces"));
    ifaceMenu->addAction(QStringLiteral("GeoEAS (.dat) Import..."), this, onSheet(&DataBookWidget::onImportGeoEas));
    ifaceMenu->addAction(QStringLiteral("GeoEAS (.dat) Export..."), this, onSheet(&DataBookWidget::onExportGeoEas));
    ifaceMenu->addAction(QStringLiteral("Run XML Script (.sgs)..."), this, &MainWindow::onXmlScript);
    ifaceMenu->addSeparator();
    populateCategoryMenu(ifaceMenu, "Interfaces");

    // Window
    auto* winMenu = mb->addMenu(QStringLiteral("&Window"));
    winMenu->addAction(QStringLiteral("Close Analysis"), QKeySequence(Qt::CTRL | Qt::Key_W), this,
                       [this]() { onCloseTab(workspace_->currentIndex()); });
    winMenu->addSeparator();
    winMenu->addAction(QStringLiteral("DataBook"), this, [this]() { workspace_->setCurrentWidget(databookWidget_); });
    winMenu->addAction(QStringLiteral("StatReporter"), this, [this]() { workspace_->setCurrentWidget(reporterWidget_); });
    winMenu->addAction(QStringLiteral("StatGallery"), this, [this]() { workspace_->setCurrentWidget(galleryWidget_); });
    winMenu->addAction(QStringLiteral("Dashboard"), this, [this]() { workspace_->setCurrentWidget(dashboardWidget_); });

    // Help
    auto* helpMenu = mb->addMenu(QStringLiteral("&Help"));
    helpMenu->addAction(QStringLiteral("Run Self-Test"), this, [this]() {
        QString report;
        const bool ok = runSelfTest(&report);
        prompts().info(this, ok ? QStringLiteral("Self-Test Passed") : QStringLiteral("Self-Test Issues"), report);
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
                        auto* sm = menu->addMenu(literalLabel(sub));
                        submenus[sub] = sm;
                        target = sm;
                    } else {
                        target = it->second;
                    }
                }
            }
        }
        const std::string id = m.id;
        auto* act = target->addAction(literalLabel(m.display_name));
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
    makeKeyboardAccessible(*tb);
}

void MainWindow::launchProcedure(const std::string& procedureId) {
    auto proc = app_.registry().find(procedureId);
    if (!proc) {
        prompts().warn(this, QStringLiteral("Unknown Procedure"),
                       QStringLiteral("Procedure '%1' is not registered.").arg(QString::fromStdString(procedureId)));
        emit analysisFailed();
        return;
    }
    st::engine::ProcedureRequest req;
    req.preferences = app_.session().preferences;
    launch(proc, std::move(req));
}

void MainWindow::launch(const std::shared_ptr<st::engine::IProcedure>& proc, st::engine::ProcedureRequest req) {
    const auto inputSpecs = proc->inputs();
    const auto optSpecs = proc->options();
    const bool asks = !inputSpecs.empty() || !optSpecs.empty();
    if (!inputSpecs.empty()) {
        ProcedureInputDialog dlg(proc->metadata(), inputSpecs, app_.session().databook, req, this, optSpecs);
        if (prompts().exec(dlg) != QDialog::Accepted) return;
        req.inputs = dlg.selectedInputs();
        req.select_expr = dlg.selectExpression();
        req.options = dlg.options();
    } else if (!optSpecs.empty()) {
        ProcedureOptionsDialog dlg(proc->metadata(), optSpecs, req.options, this);
        if (prompts().exec(dlg) != QDialog::Accepted) return;
        req.options = dlg.optionsJson();
    }

    if (!confirmExternalCode(this, app_, *proc, req)) {
        statusBar()->showMessage(QStringLiteral("The script was not run"), 4000);
        emit analysisFailed();
        if (asks) launch(proc, std::move(req));  // back to the dialog, nothing typed is lost
        return;
    }

    const QString name = QString::fromStdString(proc->metadata().display_name);
    auto run = std::make_shared<AnalysisRun>(app_, proc, std::move(req));
    Job::start(
        this, name, [run](st::core::JobContext& job) { run->execute(job); },
        [this, run, proc, name, asks]() {
            if (run->cancelled()) {
                statusBar()->showMessage(QStringLiteral("%1 was cancelled").arg(name), 4000);
                emit analysisFailed();
                return;
            }
            const auto& res = *run->result;
            app_.session().append_run(proc->metadata().id, res.has_value(),
                                      res ? std::string("OK") : res.error().message, run->elapsed_ms);
            if (!res) {
                prompts().warn(this, QStringLiteral("Procedure Error"), QString::fromStdString(res.error().message));
                emit analysisFailed();
                // Back to the dialog with what was entered.
                if (asks) launch(proc, run->request);
                return;
            }
            st::model::AnalysisInstance inst;
            storeRun(inst, *run);
            const auto id = app_.session().add_analysis(std::move(inst));
            app_.mark_modified();
            openAnalysisWindow(*run, id);
            updateState();
            if (!res->warnings.empty()) {
                statusBar()->showMessage(QStringLiteral("%1 finished with %2 warning(s), see Summary")
                                             .arg(name).arg(res->warnings.size()), 6000);
            }
            emit analysisOpened();
        });
}

void MainWindow::openAnalysisWindow(const AnalysisRun& run, st::model::ObjectId id, bool select) {
    auto* aw = new AnalysisWindow(app_, run, id, workspace_);
    connect(aw, &AnalysisWindow::addToReporter, this,
            [this](const QString& title, const QString& html, const QString& pid) {
                reporterWidget_->appendEntry(title, html, pid);
                app_.session().reporter.push_back(
                    {title.toStdString(), html.toStdString(), pid.toStdString()});
                app_.mark_modified();
                updateState();
            });
    connect(aw, &AnalysisWindow::addToGallery, this,
            [this](const QString& title, const st::engine::PlotSpec& spec) {
                galleryWidget_->addPlot(title, spec, app_.session().preferences.graphics_profile);
                const int slotIdx = static_cast<int>(app_.session().gallery.size());
                app_.session().gallery.push_back(
                    {0, slotIdx, title.toStdString(), spec.to_json()});
                app_.mark_modified();
                updateState();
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
                app_.mark_modified();
                updateState();
            });
    connect(aw, &AnalysisWindow::dataBookChanged, this, [this](std::size_t sheet) {
        databookWidget_->refreshSheet(sheet);
        updateState();
    });
    connect(aw, &AnalysisWindow::rerunFinished, this, &MainWindow::updateState);
    connect(aw, &AnalysisWindow::statusMessage, this, [this](const QString& m) {
        statusBar()->showMessage(m, 4000);
        updateState();
    });

    const int idx = workspace_->addTab(aw, QString());
    workspace_->setTabToolTip(idx, QString::fromStdString(run.procedure->metadata().display_name));
    if (select) workspace_->setCurrentIndex(idx);
}

std::vector<AnalysisWindow*> MainWindow::analysisWindows() const {
    std::vector<AnalysisWindow*> out;
    for (int i = kFixedTabs; i < workspace_->count(); ++i) {
        if (auto* aw = qobject_cast<AnalysisWindow*>(workspace_->widget(i))) out.push_back(aw);
    }
    return out;
}

void MainWindow::updateState() {
    const auto& s = app_.session();
    const QString file = s.file_path.empty() ? QStringLiteral("Untitled")
                                             : QFileInfo(QString::fromStdString(s.file_path)).fileName();
    setWindowTitle(QStringLiteral("%1[*] — StatStudio").arg(file));
    setWindowModified(app_.is_modified());

    auto describe = [](QAction* a, bool on, const QString& verb, const std::string& what) {
        a->setEnabled(on);
        a->setText(on && !what.empty() ? QStringLiteral("%1 %2").arg(verb, literalLabel(what)) : verb);
    };
    describe(undoAction_, s.can_undo(), QStringLiteral("Undo"), s.can_undo() ? s.undo_label() : std::string{});
    describe(redoAction_, s.can_redo(), QStringLiteral("Redo"), s.can_redo() ? s.redo_label() : std::string{});

    for (auto* aw : analysisWindows()) {
        aw->refreshStale();
        const auto& title = aw->output().title.empty() ? aw->procedureId() : aw->output().title;
        QString text = tabTitle(QString::fromStdString(title));
        if (aw->notRun()) text += QStringLiteral(" (not run yet)");
        else if (aw->isStale()) text += QStringLiteral(" (outdated)");
        // Every change of a title lays out the whole tab bar.
        if (const int i = workspace_->indexOf(aw); workspace_->tabText(i) != text) workspace_->setTabText(i, text);
    }
}

// ---- Project life cycle -------------------------------------------------------

bool MainWindow::maybeSave() {
    if (!app_.is_modified()) return true;
    const int choice = prompts().choose(
        this, QStringLiteral("Unsaved Changes"),
        QStringLiteral("The project has unsaved changes. Save them first?"),
        {QStringLiteral("Save"), QStringLiteral("Discard"), QStringLiteral("Cancel")});
    if (choice == 0) return onSaveProject();
    return choice == 1;
}

void MainWindow::closeAnalysisTabs() {
    delete restoreJob_;
    while (workspace_->count() > kFixedTabs) {
        QWidget* w = workspace_->widget(kFixedTabs);
        workspace_->removeTab(kFixedTabs);
        w->hide();
        w->deleteLater();
    }
}

void MainWindow::showSession() {
    const auto& s = app_.session();
    const auto& profile = s.preferences.graphics_profile;
    databookWidget_->refreshAll();
    reporterWidget_->clearAll();
    for (const auto& r : s.reporter) {
        reporterWidget_->appendEntry(QString::fromStdString(r.title),
                                     QString::fromStdString(r.html_content),
                                     QString::fromStdString(r.source_procedure));
    }
    galleryWidget_->clearAll();
    for (const auto& g : s.gallery) {
        galleryWidget_->addPlot(QString::fromStdString(g.title),
                                st::engine::PlotSpec::from_json(g.plot_json), profile);
    }
    dashboardWidget_->clearAll();
    for (const auto& d : s.dashboard) {
        dashboardWidget_->addCard(QString::fromStdString(d.title),
                                  QString::fromStdString(d.alert_status),
                                  QString::fromStdString(d.summary),
                                  QString::fromStdString(d.source_procedure),
                                  st::engine::PlotSpec::from_json(d.plot_json), profile);
    }
    updateState();
}

bool MainWindow::onNewProject() {
    if (!maybeSave()) return false;
    closeAnalysisTabs();
    app_.new_project();
    app_.session().preferences = defaultPreferences();
    discardAutosave();
    showSession();
    statusBar()->showMessage(QStringLiteral("New project created"), 3000);
    return true;
}

void MainWindow::onOpenProject() {
    const QString path = prompts().openFile(this, QStringLiteral("Open Project"),
                                            QStringLiteral("StatStudio Project (*.stproj *.json);;All Files (*.*)"));
    if (!path.isEmpty()) (void)openProject(path);
}

bool MainWindow::openProject(const QString& path) {
    if (!maybeSave()) return false;
    const auto res = app_.open_project(toPath(path));
    if (!res) {
        prompts().warn(this, QStringLiteral("Open Error"), QString::fromStdString(res.error().message));
        return false;
    }
    closeAnalysisTabs();
    discardAutosave();
    showSession();
    addRecent(path);
    statusBar()->showMessage(QStringLiteral("Opened %1").arg(path), 4000);
    restoreAnalyses();
    return true;
}

void MainWindow::restoreAnalyses() {
    struct Item {
        st::model::ObjectId id;
        QString title;
        std::unique_ptr<AnalysisRun> run;  // null: not run, see `why`
        QString why;
        bool waits{false};
    };
    auto items = std::make_shared<std::vector<Item>>();
    for (const auto& a : app_.session().analyses) {
        const auto proc = app_.registry().find(a.procedure_id);
        std::optional<std::size_t> sheet;
        if (!a.dependencies.empty() && a.dependencies.front().object_id >= 1 &&
            a.dependencies.front().object_id <= st::model::DataBook::kMaxSheets) {
            sheet = static_cast<std::size_t>(a.dependencies.front().object_id - 1);
        }
        Item item{a.id, QString::fromStdString(a.title.empty() ? a.procedure_id : a.title), nullptr, {}, false};
        if (!proc) {
            item.why = QStringLiteral("this procedure is not available");
        } else {
            item.run = std::make_unique<AnalysisRun>(app_, proc, requestOf(a), sheet);
            // Scripts and exports wait for the user, see AnalysisWindow::notRun().
            item.waits = st::app::has_side_effects(*proc);
            // One snapshot serves every analysis of the same sheet.
            for (const auto& other : *items) {
                if (other.run && other.run->sheet() == item.run->sheet()) {
                    item.run->databook = other.run->databook;
                    break;
                }
            }
        }
        items->push_back(std::move(item));
    }
    if (items->empty()) {
        emit projectRestored();
        return;
    }
    restoreJob_ = Job::start(
        this, QStringLiteral("Recalculating Analyses"),
        [items](st::core::JobContext& job) {
            for (auto& i : *items) {
                if (job.is_cancelled()) return;
                if (i.run && !i.waits) i.run->execute(job);
            }
        },
        [this, items]() {
            QStringList failures;
            for (auto& i : *items) {
                if (i.waits) {
                    openAnalysisWindow(*i.run, i.id);
                    continue;
                }
                if (i.run && i.run->result && *i.run->result) {
                    if (auto* inst = app_.session().find_analysis(i.id)) {
                        inst->dependencies = i.run->dependencies;
                        inst->stale = false;
                    }
                    openAnalysisWindow(*i.run, i.id);
                    continue;
                }
                const QString why = !i.run ? i.why
                    : i.run->cancelled()   ? QStringLiteral("cancelled")
                                           : QString::fromStdString(i.run->result->error().message);
                failures.push_back(QStringLiteral("%1: %2").arg(i.title, why));
            }
            updateState();
            if (!failures.isEmpty()) {
                prompts().warn(this, QStringLiteral("Analyses Not Recalculated"),
                               QStringLiteral("These analyses could not be shown. They stay in the project.\n\n") +
                                   failures.join(QLatin1Char('\n')));
            }
            emit projectRestored();
        });
}

bool MainWindow::onSaveProject() {
    const auto& current = app_.session().file_path;
    return current.empty() ? onSaveProjectAs() : saveProject(QString::fromStdString(current));
}

bool MainWindow::onSaveProjectAs() {
    const QString path = withExtension(
        prompts().saveFile(this, QStringLiteral("Save Project"),
                           QStringLiteral("StatStudio Project (*.stproj);;All Files (*.*)")),
        QStringLiteral(".stproj"));
    return !path.isEmpty() && saveProject(path);
}

bool MainWindow::saveProject(const QString& path) {
    const std::string before = app_.session().file_path;
    app_.session().file_path = path.toStdString();
    const auto res = app_.save_project(toPath(path));
    if (!res) {
        app_.session().file_path = before;
        prompts().warn(this, QStringLiteral("Save Error"), QString::fromStdString(res.error().message));
        return false;
    }
    app_.mark_saved();
    discardAutosave();
    addRecent(path);
    updateState();
    statusBar()->showMessage(QStringLiteral("Saved %1").arg(path), 4000);
    return true;
}

void MainWindow::closeEvent(QCloseEvent* event) {
    if (!maybeSave()) {
        event->ignore();
        return;
    }
    if (const auto s = appSettings()) s->setValue(QLatin1String(kGeometryKey), saveGeometry());
    app_.mark_saved();  // saved or knowingly discarded
    autosaveTimer_.stop();
    discardAutosave();
    event->accept();
}

// ---- Files --------------------------------------------------------------------

bool MainWindow::openPath(const QString& path) {
    const QFileInfo info(path);
    if (!info.exists()) {
        prompts().warn(this, QStringLiteral("Open Error"), QStringLiteral("%1 does not exist.").arg(path));
        return false;
    }
    if (info.isDir()) return importGwproj(path);
    const QString ext = info.suffix().toLower();
    if (ext == QStringLiteral("stproj") || ext == QStringLiteral("json")) return openProject(path);
    if (ext == QStringLiteral("sgs") || ext == QStringLiteral("xml")) {
        showScript(path);
        return true;
    }
    const QStringList dataTypes{QStringLiteral("csv"), QStringLiteral("tsv"), QStringLiteral("txt"), QStringLiteral("dat"),
                           QStringLiteral("gslib"), QStringLiteral("geoeas"), QStringLiteral("gwcol")};
    if (dataTypes.contains(ext)) {
        workspace_->setCurrentWidget(databookWidget_);
        if (!databookWidget_->importFile(path)) return false;
        addRecent(path);
        return true;
    }
    prompts().warn(this, QStringLiteral("Open Error"), QStringLiteral("%1 is not a supported file type.").arg(path));
    return false;
}

void MainWindow::dragEnterEvent(QDragEnterEvent* event) {
    if (event->mimeData()->hasUrls() && event->mimeData()->urls().front().isLocalFile()) {
        event->acceptProposedAction();
    }
}

void MainWindow::dropEvent(QDropEvent* event) {
    const auto urls = event->mimeData()->urls();
    if (urls.isEmpty() || !urls.front().isLocalFile()) return;
    event->acceptProposedAction();
    // Let the drag finish first: opening may show a dialog.
    QTimer::singleShot(0, this, [this, path = urls.front().toLocalFile()]() { (void)openPath(path); });
}

void MainWindow::addRecent(const QString& path) {
    const auto s = appSettings();
    if (!s) return;
    const QString full = QFileInfo(path).absoluteFilePath();
    QStringList list = s->value(QLatin1String(kRecentKey)).toStringList();
    list.removeIf([&](const QString& p) { return p.compare(full, Qt::CaseInsensitive) == 0; });
    list.prepend(full);
    s->setValue(QLatin1String(kRecentKey), list.mid(0, kMaxRecent));
}

void MainWindow::populateRecentMenu(QMenu* menu) {
    menu->clear();
    const auto s = appSettings();
    const QStringList list = s ? s->value(QLatin1String(kRecentKey)).toStringList() : QStringList();
    if (list.isEmpty()) {
        menu->addAction(QStringLiteral("(none)"))->setEnabled(false);
        return;
    }
    for (const auto& path : list) {
        menu->addAction(literalLabel(QDir::toNativeSeparators(path)), this, [this, path]() { (void)openPath(path); });
    }
}

void MainWindow::onImportGwproj() {
    const QString dir = prompts().openDir(this, QStringLiteral("Import GeostatWorkbench Project (.gwproj)"));
    if (!dir.isEmpty()) (void)importGwproj(dir);
}

bool MainWindow::importGwproj(const QString& dir) {
    std::vector<std::string> skipped;
    const auto res = app_.import_gwproj(toPath(dir), &skipped);
    if (!res) {
        prompts().warn(this, QStringLiteral("Import Error"), QString::fromStdString(res.error().message));
        return false;
    }
    databookWidget_->refreshAll();
    workspace_->setCurrentWidget(databookWidget_);
    updateState();
    statusBar()->showMessage(
        QStringLiteral("Imported %1 dataset(s) from GeostatWorkbench project").arg(static_cast<int>(*res)), 5000);
    if (!skipped.empty()) {
        QStringList names;
        for (const auto& n : skipped) names.push_back(QString::fromStdString(n));
        prompts().warn(this, QStringLiteral("Import"),
                       QStringLiteral("All 26 sheets are in use. Not imported: %1").arg(names.join(QStringLiteral(", "))));
    }
    return true;
}

// ---- Settings and autosave ------------------------------------------------------

void MainWindow::loadSettings() {
    const auto s = appSettings();
    if (!s) return;
    (void)restoreGeometry(s->value(QLatin1String(kGeometryKey)).toByteArray());
    app_.session().preferences = defaultPreferences();
    auto& code = app_.external_code().policy;
    code.python_path = s->value(QLatin1String(kPythonKey)).toString().toStdString();
    code.r_path = s->value(QLatin1String(kRKey)).toString().toStdString();
    code.timeout_seconds = std::max(1, s->value(QLatin1String(kTimeoutKey), code.timeout_seconds).toInt());
}

void MainWindow::enableAutosave(const QString& folder, int intervalMs) {
    if (!QDir().mkpath(folder)) return;
    const QString base = QDir(folder).filePath(QStringLiteral("session-%1").arg(QUuid::createUuid().toString(QUuid::WithoutBraces)));
    autosaveLock_ = std::make_unique<QLockFile>(base + QStringLiteral(".lock"));
    autosaveLock_->setStaleLockTime(0);
    if (!autosaveLock_->tryLock(0)) {
        autosaveLock_.reset();
        return;
    }
    autosaveFile_ = base + QStringLiteral(".stproj");
    autosaveTimer_.start(intervalMs);
    offerRecovery(folder);
}

void MainWindow::autosaveNow() {
    if (autosaveFile_.isEmpty() || !app_.is_modified()) return;
    const auto res = app_.save_project(toPath(autosaveFile_));
    if (!res) {
        statusBar()->showMessage(QStringLiteral("Autosave failed: %1").arg(QString::fromStdString(res.error().message)), 6000);
    }
}

void MainWindow::discardAutosave() {
    if (!autosaveFile_.isEmpty()) (void)QFile::remove(autosaveFile_);
}

void MainWindow::offerRecovery(const QString& folder) {
    const auto files = QDir(folder).entryInfoList({QStringLiteral("session-*.stproj")}, QDir::Files, QDir::Time);
    for (const auto& f : files) {
        const QString path = f.absoluteFilePath();
        if (QFileInfo(autosaveFile_) == f) continue;
        QLockFile lock(QDir(folder).filePath(f.completeBaseName() + QStringLiteral(".lock")));
        lock.setStaleLockTime(0);
        if (!lock.tryLock(0)) continue;  // belongs to a running StatStudio
        const int choice = prompts().choose(
            this, QStringLiteral("Recover Unsaved Work"),
            QStringLiteral("StatStudio closed unexpectedly. Work from %1 can be recovered.")
                .arg(QLocale().toString(f.lastModified(), QLocale::ShortFormat)),
            {QStringLiteral("Recover"), QStringLiteral("Delete It"), QStringLiteral("Ask Later")});
        if (choice == 1) (void)QFile::remove(path);
        if (choice != 0) continue;
        const auto res = app_.open_project(toPath(path));
        if (!res) {
            prompts().warn(this, QStringLiteral("Recovery Failed"), QString::fromStdString(res.error().message));
            continue;
        }
        app_.session().file_path.clear();  // Save must ask where to
        app_.mark_modified();
        closeAnalysisTabs();
        showSession();
        autosaveNow();
        if (QFile::exists(autosaveFile_)) (void)QFile::remove(path);
        restoreAnalyses();
        return;  // one project at a time; others are offered at the next start
    }
}

// ---- Commands -------------------------------------------------------------------

void MainWindow::onUndo() {
    if (!app_.session().can_undo()) return;
    const auto res = app_.undo();
    if (!res) prompts().warn(this, QStringLiteral("Undo"), QString::fromStdString(res.error().message));
    databookWidget_->refreshAll();
    updateState();
}

void MainWindow::onRedo() {
    if (!app_.session().can_redo()) return;
    const auto res = app_.redo();
    if (!res) prompts().warn(this, QStringLiteral("Redo"), QString::fromStdString(res.error().message));
    databookWidget_->refreshAll();
    updateState();
}

void MainWindow::onStatWizard() {
    StatWizardDialog dlg(app_.registry(), this);
    if (prompts().exec(dlg) == QDialog::Accepted && !dlg.selectedProcedureId().empty()) {
        launchProcedure(dlg.selectedProcedureId());
    }
}

void MainWindow::onXmlScript() { showScript(QString()); }

void MainWindow::showScript(const QString& path) {
    XmlScriptDialog dlg(app_, this);
    connect(&dlg, &XmlScriptDialog::scriptExecuted, this, [this]() {
        databookWidget_->refreshAll();
        updateState();
    });
    connect(&dlg, &XmlScriptDialog::scriptCommitted, this, [this](const std::shared_ptr<st::app::ScriptRun>& run) {
        const auto& outputs = run->result->outputs;
        const auto& records = run->session.analyses;
        for (std::size_t k = 0; k < outputs.size() && run->base_analyses + k < records.size(); ++k) {
            auto* inst = app_.session().find_analysis(records[run->base_analyses + k].id);
            const auto proc = inst ? app_.registry().find(inst->procedure_id) : nullptr;
            if (!proc) continue;
            std::optional<std::size_t> sheet;
            if (!inst->dependencies.empty()) {
                sheet = static_cast<std::size_t>(inst->dependencies.front().object_id - 1);
            }
            const auto recorded = inst->dependencies;
            AnalysisRun shown(app_, proc, requestOf(*inst), sheet);
            // A later step of the script may have changed the sheet again.
            for (auto& d : shown.dependencies) {
                for (const auto& r : recorded) {
                    if (r.object_id == d.object_id) d.rev = r.rev;
                }
            }
            shown.result = outputs[k];
            inst->dependencies = shown.dependencies;
            openAnalysisWindow(shown, inst->id, false);
        }
        updateState();
    });
    if (!path.isEmpty() && !dlg.loadFile(path)) return;
    (void)prompts().exec(dlg);
}

void MainWindow::onExpressionEvaluator() {
    ExpressionEvaluatorDialog dlg(app_, this);
    connect(&dlg, &ExpressionEvaluatorDialog::columnCreated, this, [this](std::size_t sheet) {
        databookWidget_->refreshSheet(sheet);
        updateState();
    });
    (void)prompts().exec(dlg);
}

void MainWindow::onPreferences() {
    auto& prefs = app_.session().preferences;
    const auto before = prefs.to_json();
    auto& code = app_.external_code().policy;
    PreferencesDialog dlg(prefs, this, &code);
    if (prompts().exec(dlg) != QDialog::Accepted) return;
    if (const auto s = appSettings()) {
        s->setValue(QLatin1String(kPythonKey), QString::fromStdString(code.python_path));
        s->setValue(QLatin1String(kRKey), QString::fromStdString(code.r_path));
        s->setValue(QLatin1String(kTimeoutKey), code.timeout_seconds);
    }
    const auto after = prefs.to_json();
    if (after == before) return;
    if (const auto s = appSettings()) {
        s->setValue(QLatin1String(kPreferencesKey), QString::fromStdString(after.dump()));
    }
    app_.mark_modified();
    for (auto* aw : analysisWindows()) aw->applyPreferences();
    galleryWidget_->setGraphicsProfile(prefs.graphics_profile);
    dashboardWidget_->setGraphicsProfile(prefs.graphics_profile);
    updateState();
}

void MainWindow::onAbout() {
    const auto domains = st::app::compiled_proc_domains();
    QString dlist;
    for (const auto& d : domains) {
        if (!dlist.isEmpty()) dlist += QStringLiteral(", ");
        dlist += QString::fromStdString(d);
    }
    prompts().info(
        this, QStringLiteral("About StatStudio"),
        QStringLiteral("<h3>StatStudio</h3>"
                       "<p>Modern C++23 / Qt 6 statistical analytics, regression, SPC, DOE, and forecasting workbench.</p>"
                       "<p><b>Registered Procedures:</b> %1<br/>"
                       "<b>Domains:</b> %2</p>")
            .arg(static_cast<int>(app_.registry().size()))
            .arg(dlist));
}

void MainWindow::onCloseTab(int index) {
    if (index < kFixedTabs) return;
    QWidget* w = workspace_->widget(index);
    workspace_->removeTab(index);
    if (const auto* aw = qobject_cast<AnalysisWindow*>(w); aw && app_.session().remove_analysis(aw->analysisId())) {
        app_.mark_modified();
    }
    if (w) {
        w->hide();
        w->deleteLater();
    }
    updateState();
}

bool MainWindow::runSelfTest(QString* outReport) {
    st::app::AppService service;
    MainWindow window(service);
    return window.selfTest(outReport);
}

bool MainWindow::selfTest(QString* outReport) {
    std::ostringstream log;
    int passed = 0;
    int failed = 0;
    st::core::JobContext job;

    log << "StatStudio GUI self-test\n";
    log << "Registered procedures: " << app_.registry().size() << "\n";

    auto checkProc = [&](const std::string& sample,
                         const std::string& procId,
                         const std::map<std::string, std::string>& inputs) {
        const auto proc = app_.registry().find(procId);
        if (!proc) {
            log << "[FAIL] " << procId << " is not registered\n";
            ++failed;
            return;
        }
        auto lres = app_.load_sample(sample);
        if (!lres) {
            log << "[FAIL] load_sample(" << sample << "): " << lres.error().message << "\n";
            ++failed;
            return;
        }
        st::engine::ProcedureRequest req;
        req.inputs = inputs;
        AnalysisRun run(app_, proc, req);
        run.execute(job);
        const auto& res = *run.result;
        if (!res) {
            log << "[FAIL] " << procId << ": " << res.error().message << "\n";
            ++failed;
            return;
        }
        databookWidget_->refreshAll();
        openAnalysisWindow(run, st::model::kNullObjectId);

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
    {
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
