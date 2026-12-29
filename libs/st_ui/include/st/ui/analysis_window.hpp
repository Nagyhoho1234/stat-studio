#pragma once
// =============================================================================
//  st/ui/analysis_window.hpp — Multi-pane AnalysisWindow (tables + plots)
// =============================================================================

#include "st/app/app_service.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/ui/image_pane.hpp"
#include "st/ui/job_runner.hpp"
#include "st/ui/plot_canvas_widget.hpp"

#include <QDialog>
#include <QFrame>
#include <QLabel>
#include <QPointer>
#include <QPushButton>
#include <QSpinBox>
#include <QSplitter>
#include <QTabWidget>
#include <QTextBrowser>
#include <QWidget>

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace st::ui {

// Everything a run needs, so that it can happen on a worker thread. The DataBook is
// a snapshot whose active sheet is the one the request's column names refer to.
struct AnalysisRun {
    std::shared_ptr<const st::engine::IProcedure> procedure;
    std::shared_ptr<const st::model::DataBook> databook;
    st::engine::ProcedureRequest request;
    std::vector<st::model::Dependency> dependencies;  // first: the sheet names refer to
    std::optional<st::core::Result<st::engine::ProcedureOutput>> result;
    double elapsed_ms{0.0};

    // `sheet`: the sheet unqualified names refer to; default the active one.
    AnalysisRun(const st::app::AppService& app, std::shared_ptr<const st::engine::IProcedure> proc,
                st::engine::ProcedureRequest req, std::optional<std::size_t> sheet = std::nullopt);

    void execute(st::core::JobContext& job);
    [[nodiscard]] std::size_t sheet() const;
    [[nodiscard]] bool cancelled() const;
};

// Session record <-> request.
[[nodiscard]] st::engine::ProcedureRequest requestOf(const st::model::AnalysisInstance& inst);
void storeRun(st::model::AnalysisInstance& inst, const AnalysisRun& run);

// Size and resolution of an exported plot.
class PlotExportDialog : public QDialog {
    Q_OBJECT
public:
    explicit PlotExportDialog(QWidget* parent = nullptr);
    [[nodiscard]] int plotWidth() const { return width_->value(); }
    [[nodiscard]] int plotHeight() const { return height_->value(); }
    // Pixels per layout unit; text and lines grow with it.
    [[nodiscard]] double scale() const { return dpi_->value() / 96.0; }

private:
    QSpinBox* width_{nullptr};
    QSpinBox* height_{nullptr};
    QSpinBox* dpi_{nullptr};
};

class AnalysisWindow : public QWidget {
    Q_OBJECT
public:
    // A window for a finished run; `id` is its record in the session. Without a result
    // the window waits for the user to start the analysis.
    AnalysisWindow(st::app::AppService& app, const AnalysisRun& run,
                   st::model::ObjectId id, QWidget* parent = nullptr);

    // Without a session record; names refer to the active sheet.
    AnalysisWindow(st::app::AppService& app,
                   const std::string& procedureId,
                   const st::engine::ProcedureRequest& request,
                   const st::engine::ProcedureOutput& output,
                   QWidget* parent = nullptr);

    void updateOutput(const st::engine::ProcedureOutput& output);
    // Starts a run in the background; rerunFinished() follows.
    void rerun();

    [[nodiscard]] const std::string& procedureId() const noexcept { return procedureId_; }
    [[nodiscard]] const st::engine::ProcedureRequest& request() const noexcept { return request_; }
    [[nodiscard]] const st::engine::ProcedureOutput& output() const noexcept { return output_; }
    [[nodiscard]] st::model::ObjectId analysisId() const noexcept { return id_; }
    [[nodiscard]] std::size_t sheetIndex() const noexcept;

    // True when a sheet the results depend on has changed since the run.
    [[nodiscard]] bool isStale() const;
    // No results yet: the procedure has side effects and nobody has started it.
    [[nodiscard]] bool notRun() const noexcept { return notRun_; }
    // Show or hide the "data changed" / "not run yet" bar.
    void refreshStale();
    // Redraw with the current preferences.
    void applyPreferences();

    // The output without the tables and plots that are switched off.
    [[nodiscard]] st::engine::ProcedureOutput visibleOutput() const;

signals:
    void addToReporter(const QString& title, const QString& html, const QString& procId);
    void addToGallery(const QString& title, const st::engine::PlotSpec& spec);
    void addToDashboard(const QString& title, const QString& status,
                        const QString& summary, const QString& procId,
                        const st::engine::PlotSpec& spec);
    void dataBookChanged(std::size_t sheetIndex);
    void statusMessage(const QString& msg);
    // After every run started here; the output is updated only when ok.
    void rerunFinished(bool ok);

public slots:
    void onDataInput();
    void onOptions();
    void onTablesGraphs();
    void onSaveResults();
    void onAddReporter();
    void onAddGallery();
    void onAddDashboard();
    void onExportHtml();
    void onExportPlot();
    void onCopyPlot();
    void onToggleMaximizePlot();

private:
    void init();
    void populatePanes();
    [[nodiscard]] QString buildReportHtml() const;
    [[nodiscard]] bool paneVisible(const std::string& key) const;
    // The pane in front on the right; at most one of the two is non-null.
    [[nodiscard]] PlotCanvasWidget* currentPlot() const;
    [[nodiscard]] ImagePane* currentImage() const;
    // Tells the user when there is nothing to export yet.
    [[nodiscard]] bool needsRun(const QString& title);
    // Runs with `next`, which replaces the current request only on success. On an
    // error `retry` gets the chance to correct it.
    void runWith(st::engine::ProcedureRequest next,
                 std::function<void(const st::engine::ProcedureRequest&)> retry = {});
    void editInputs(const st::engine::ProcedureRequest& initial);
    void editOptions(const st::engine::ProcedureRequest& initial);

    st::app::AppService& app_;
    std::string procedureId_;
    st::engine::ProcedureRequest request_;
    st::engine::ProcedureOutput output_;
    st::model::ObjectId id_{st::model::kNullObjectId};
    std::vector<st::model::Dependency> deps_;
    std::vector<st::engine::OutputPaneSpec> panes_;
    QPointer<Job> job_;

    QFrame* staleBar_{nullptr};
    QLabel* staleText_{nullptr};
    QPushButton* staleButton_{nullptr};
    QSplitter* splitter_{nullptr};
    QTabWidget* leftTabs_{nullptr};
    QTextBrowser* summaryView_{nullptr};
    QTabWidget* rightTabs_{nullptr};
    bool notRun_{false};
    bool plotMaximized_{false};
};

}  // namespace st::ui
