#pragma once
// =============================================================================
//  st/ui/main_window.hpp — StatStudio desktop MainWindow
// =============================================================================

#include "st/app/app_service.hpp"
#include "st/ui/analysis_window.hpp"
#include "st/ui/databook_widget.hpp"
#include "st/ui/tool_widgets.hpp"

#include <QAction>
#include <QLockFile>
#include <QMainWindow>
#include <QTabWidget>
#include <QTimer>

#include <memory>
#include <string>
#include <vector>

namespace st::ui {

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(st::app::AppService& app, QWidget* parent = nullptr);
    ~MainWindow() override;

    // Asks for the inputs and runs in the background; analysisOpened() or
    // analysisFailed() follows unless the user cancels.
    void launchProcedure(const std::string& procedureId);

    // Runs on a session of its own; this window's project is not touched.
    bool runSelfTest(QString* outReport = nullptr);

    // Open a project, data file, script or .gwproj folder by its type.
    bool openPath(const QString& path);
    bool openProject(const QString& path);
    bool saveProject(const QString& path);

    // Window geometry and default preferences from appSettings(), if there are any.
    void loadSettings();

    // Writes unsaved work to `folder` every `intervalMs` until it is saved or
    // discarded. Files left there by a crashed session are offered first.
    void enableAutosave(const QString& folder, int intervalMs);
    void autosaveNow();

    [[nodiscard]] std::vector<AnalysisWindow*> analysisWindows() const;

signals:
    void analysisOpened();
    void analysisFailed();
    // The analyses of an opened project have been recalculated.
    void projectRestored();

protected:
    void closeEvent(QCloseEvent* event) override;
    void dragEnterEvent(QDragEnterEvent* event) override;
    void dropEvent(QDropEvent* event) override;

public slots:
    bool onNewProject();
    void onOpenProject();
    bool onSaveProject();
    bool onSaveProjectAs();
    void onUndo();
    void onRedo();
    void onImportGwproj();
    void onStatWizard();
    void onXmlScript();
    void onExpressionEvaluator();
    void onPreferences();
    void onAbout();
    void onCloseTab(int index);

private:
    void applyLightTheme();
    void buildMenus();
    void buildQuickToolbar();
    void populateCategoryMenu(QMenu* menu, const std::string& category);
    void populateRecentMenu(QMenu* menu);

    // False when the user wants to keep the current project open.
    bool maybeSave();
    void addRecent(const QString& path);
    bool importGwproj(const QString& dir);
    void showScript(const QString& path);
    // Title, undo/redo and stale marks after any change of the session.
    void updateState();
    void closeAnalysisTabs();
    void showSession();
    void restoreAnalyses();
    void launch(const std::shared_ptr<st::engine::IProcedure>& proc, st::engine::ProcedureRequest req);
    void openAnalysisWindow(const AnalysisRun& run, st::model::ObjectId id, bool select = true);
    bool selfTest(QString* outReport);
    void offerRecovery(const QString& folder);
    void discardAutosave();

    st::app::AppService& app_;
    QTabWidget* workspace_{nullptr};
    DataBookWidget* databookWidget_{nullptr};
    StatReporterWidget* reporterWidget_{nullptr};
    StatGalleryWidget* galleryWidget_{nullptr};
    DashboardWidget* dashboardWidget_{nullptr};
    QAction* undoAction_{nullptr};
    QAction* redoAction_{nullptr};
    QPointer<Job> restoreJob_;

    QTimer autosaveTimer_;
    QString autosaveFile_;
    std::unique_ptr<QLockFile> autosaveLock_;
};

}  // namespace st::ui
