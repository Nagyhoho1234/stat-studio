#pragma once
// =============================================================================
//  st/ui/analysis_window.hpp — Multi-pane AnalysisWindow (tables + plots)
// =============================================================================

#include "st/app/app_service.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/ui/plot_canvas_widget.hpp"

#include <QSplitter>
#include <QTabWidget>
#include <QTextBrowser>
#include <QWidget>

#include <vector>

namespace st::ui {

class AnalysisWindow : public QWidget {
    Q_OBJECT
public:
    AnalysisWindow(st::app::AppService& app,
                   const std::string& procedureId,
                   const st::engine::ProcedureRequest& request,
                   const st::engine::ProcedureOutput& output,
                   QWidget* parent = nullptr);

    void updateOutput(const st::engine::ProcedureOutput& output);
    void rerun();

    [[nodiscard]] const std::string& procedureId() const noexcept { return procedureId_; }
    [[nodiscard]] const st::engine::ProcedureRequest& request() const noexcept { return request_; }
    [[nodiscard]] const st::engine::ProcedureOutput& output() const noexcept { return output_; }

signals:
    void addToReporter(const QString& title, const QString& html, const QString& procId);
    void addToGallery(const QString& title, const st::engine::PlotSpec& spec);
    void addToDashboard(const QString& title, const QString& status,
                        const QString& summary, const QString& procId,
                        const st::engine::PlotSpec& spec);
    void dataBookChanged(std::size_t sheetIndex);
    void statusMessage(const QString& msg);

private slots:
    void onDataInput();
    void onOptions();
    void onTablesGraphs();
    void onSaveResults();
    void onAddReporter();
    void onAddGallery();
    void onAddDashboard();
    void onExportHtml();
    void onExportPlot();
    void onToggleMaximizePlot();

private:
    void populatePanes();
    [[nodiscard]] QString buildReportHtml() const;

    st::app::AppService& app_;
    std::string procedureId_;
    st::engine::ProcedureRequest request_;
    st::engine::ProcedureOutput output_;

    QSplitter* splitter_{nullptr};
    QTabWidget* leftTabs_{nullptr};
    QTextBrowser* summaryView_{nullptr};
    QTabWidget* rightTabs_{nullptr};
    std::vector<PlotCanvasWidget*> plotWidgets_;
    bool plotMaximized_{false};
};

}  // namespace st::ui
