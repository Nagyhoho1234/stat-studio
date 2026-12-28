#pragma once
// =============================================================================
//  st/ui/main_window.hpp — StatStudio desktop MainWindow
// =============================================================================

#include "st/app/app_service.hpp"
#include "st/ui/databook_widget.hpp"
#include "st/ui/tool_widgets.hpp"

#include <QMainWindow>
#include <QTabWidget>

#include <string>

namespace st::ui {

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(st::app::AppService& app, QWidget* parent = nullptr);

    void launchProcedure(const std::string& procedureId);
    bool runSelfTest(QString* outReport = nullptr);

private slots:
    void onNewProject();
    void onOpenProject();
    void onSaveProject();
    void onImportCsv();
    void onExportCsv();
    void onImportGeoEas();
    void onExportGeoEas();
    void onImportGwproj();
    void onImportGwcol();
    void onExportGwcol();
    void onLoadSample(const QString& name);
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
    void openAnalysisWindow(const std::string& procId,
                            const st::engine::ProcedureRequest& req,
                            const st::engine::ProcedureOutput& out);

    st::app::AppService& app_;
    QTabWidget* workspace_{nullptr};
    DataBookWidget* databookWidget_{nullptr};
    StatReporterWidget* reporterWidget_{nullptr};
    StatGalleryWidget* galleryWidget_{nullptr};
    DashboardWidget* dashboardWidget_{nullptr};
};

}  // namespace st::ui
