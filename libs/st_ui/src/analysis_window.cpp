#include "st/ui/analysis_window.hpp"

#include "st/ui/procedure_dialogs.hpp"

#include <QAction>
#include <QFileDialog>
#include <QHeaderView>
#include <QMessageBox>
#include <QTableWidget>
#include <QToolBar>
#include <QVBoxLayout>

#include <cmath>

namespace st::ui {

namespace {

[[nodiscard]] QString cell_to_qstring(const st::engine::CellValue& cell, int sigDigits) {
    if (std::holds_alternative<std::monostate>(cell)) return {};
    if (std::holds_alternative<double>(cell)) {
        const double v = std::get<double>(cell);
        if (!std::isfinite(v)) return QStringLiteral("NaN");
        return QString::number(v, 'g', std::max(3, sigDigits));
    }
    if (std::holds_alternative<int64_t>(cell)) {
        return QString::number(std::get<int64_t>(cell));
    }
    if (std::holds_alternative<bool>(cell)) {
        return std::get<bool>(cell) ? QStringLiteral("true") : QStringLiteral("false");
    }
    return QString::fromStdString(std::get<std::string>(cell));
}

}  // namespace

AnalysisWindow::AnalysisWindow(st::app::AppService& app,
                               const std::string& procedureId,
                               const st::engine::ProcedureRequest& request,
                               const st::engine::ProcedureOutput& output,
                               QWidget* parent)
    : QWidget(parent), app_(app), procedureId_(procedureId), request_(request), output_(output) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(0);

    auto* tb = new QToolBar(this);
    tb->setMovable(false);
    auto addAct = [&](const QString& label, auto slot) {
        auto* a = tb->addAction(label);
        connect(a, &QAction::triggered, this, slot);
    };
    addAct(QStringLiteral("Data Input"), &AnalysisWindow::onDataInput);
    addAct(QStringLiteral("Options"), &AnalysisWindow::onOptions);
    addAct(QStringLiteral("Tables/Graphs"), &AnalysisWindow::onTablesGraphs);
    addAct(QStringLiteral("Save Results"), &AnalysisWindow::onSaveResults);
    tb->addSeparator();
    addAct(QStringLiteral("+ Reporter"), &AnalysisWindow::onAddReporter);
    addAct(QStringLiteral("+ Gallery"), &AnalysisWindow::onAddGallery);
    addAct(QStringLiteral("+ Dashboard"), &AnalysisWindow::onAddDashboard);
    tb->addSeparator();
    addAct(QStringLiteral("Export HTML"), &AnalysisWindow::onExportHtml);
    addAct(QStringLiteral("Export PNG/SVG"), &AnalysisWindow::onExportPlot);
    root->addWidget(tb);

    splitter_ = new QSplitter(Qt::Horizontal, this);
    leftTabs_ = new QTabWidget(splitter_);
    rightTabs_ = new QTabWidget(splitter_);
    splitter_->addWidget(leftTabs_);
    splitter_->addWidget(rightTabs_);
    splitter_->setStretchFactor(0, 5);
    splitter_->setStretchFactor(1, 6);
    root->addWidget(splitter_, 1);

    populatePanes();
}

void AnalysisWindow::updateOutput(const st::engine::ProcedureOutput& output) {
    output_ = output;
    populatePanes();
}

void AnalysisWindow::populatePanes() {
    leftTabs_->clear();
    rightTabs_->clear();
    plotWidgets_.clear();
    plotMaximized_ = false;
    leftTabs_->show();
    rightTabs_->show();

    const int sig = app_.session().preferences.significant_digits;

    // Summary HTML pane
    summaryView_ = new QTextBrowser(leftTabs_);
    summaryView_->setOpenExternalLinks(false);
    summaryView_->setHtml(buildReportHtml());
    leftTabs_->addTab(summaryView_, QStringLiteral("Summary"));

    // Interactive table panes
    for (const auto& t : output_.tables) {
        if (!request_.output_enabled(t.key, true)) continue;
        auto* tbl = new QTableWidget(static_cast<int>(t.rows.size()),
                                     static_cast<int>(t.headers.size()), leftTabs_);
        tbl->setAlternatingRowColors(true);
        tbl->setEditTriggers(QAbstractItemView::NoEditTriggers);
        QStringList hdrs;
        for (const auto& h : t.headers) hdrs.push_back(QString::fromStdString(h));
        tbl->setHorizontalHeaderLabels(hdrs);
        for (std::size_t r = 0; r < t.rows.size(); ++r) {
            for (std::size_t c = 0; c < t.rows[r].size() && c < t.headers.size(); ++c) {
                auto* item = new QTableWidgetItem(cell_to_qstring(t.rows[r][c], sig));
                if (std::holds_alternative<double>(t.rows[r][c]) ||
                    std::holds_alternative<int64_t>(t.rows[r][c])) {
                    item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
                }
                tbl->setItem(static_cast<int>(r), static_cast<int>(c), item);
            }
        }
        tbl->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
        tbl->horizontalHeader()->setStretchLastSection(true);
        leftTabs_->addTab(tbl, QString::fromStdString(t.title).left(22));
    }

    // Plot panes
    for (const auto& pl : output_.plots) {
        if (!request_.output_enabled(pl.key, true)) continue;
        auto* canvas = new PlotCanvasWidget(rightTabs_);
        canvas->setGraphicsProfile(app_.session().preferences.graphics_profile);
        canvas->setPlotSpec(pl);
        connect(canvas, &PlotCanvasWidget::plotDoubleClicked,
                this, &AnalysisWindow::onToggleMaximizePlot);
        plotWidgets_.push_back(canvas);
        rightTabs_->addTab(canvas, QString::fromStdString(pl.title).left(22));
    }

    if (plotWidgets_.empty()) {
        rightTabs_->hide();
    }
}

QString AnalysisWindow::buildReportHtml() const {
    const int sig = app_.session().preferences.significant_digits;
    QString html;
    html += QStringLiteral("<html><body style='font-family:Segoe UI, sans-serif; color:#0F172A; padding:8px;'>");
    html += QStringLiteral("<h2 style='margin-top:0; color:#1E3A8A;'>%1</h2>")
                .arg(QString::fromStdString(output_.title).toHtmlEscaped());

    if (!output_.analysis_summary.empty()) {
        html += QStringLiteral("<p style='background:#F1F5F9; padding:8px; border-left:3px solid #2563EB;'>%1</p>")
                    .arg(QString::fromStdString(output_.analysis_summary).toHtmlEscaped().replace('\n', QStringLiteral("<br/>")));
    }

    if (!output_.scalars.empty()) {
        html += QStringLiteral("<div style='margin:8px 0;'>");
        for (const auto& [k, v] : output_.scalars) {
            html += QStringLiteral("<span style='display:inline-block; margin:2px 6px 2px 0; padding:3px 8px; "
                                   "background:#EFF6FF; border:1px solid #BFDBFE; border-radius:4px; font-size:11px;'>"
                                   "<b>%1:</b> %2</span>")
                        .arg(QString::fromStdString(k).toHtmlEscaped(),
                             QString::number(v, 'g', std::max(3, sig)));
        }
        html += QStringLiteral("</div>");
    }

    for (const auto& t : output_.tables) {
        if (!request_.output_enabled(t.key, true)) continue;
        html += QStringLiteral("<h4 style='margin-bottom:4px; color:#1E293B;'>%1</h4>")
                    .arg(QString::fromStdString(t.title).toHtmlEscaped());
        html += QStringLiteral("<table border='1' cellspacing='0' cellpadding='4' "
                               "style='border-collapse:collapse; border-color:#CBD5E1; width:100%; font-size:12px;'>");
        html += QStringLiteral("<tr style='background:#E2E8F0;'>");
        for (const auto& h : t.headers) {
            html += QStringLiteral("<th align='left'>%1</th>").arg(QString::fromStdString(h).toHtmlEscaped());
        }
        html += QStringLiteral("</tr>");
        for (std::size_t r = 0; r < t.rows.size(); ++r) {
            const char* bg = (r % 2 == 1) ? "#F8FAFC" : "#FFFFFF";
            html += QStringLiteral("<tr style='background:%1;'>").arg(QLatin1String(bg));
            for (const auto& cell : t.rows[r]) {
                html += QStringLiteral("<td>%1</td>").arg(cell_to_qstring(cell, sig).toHtmlEscaped());
            }
            html += QStringLiteral("</tr>");
        }
        html += QStringLiteral("</table>");
        for (const auto& fn : t.footnotes) {
            html += QStringLiteral("<div style='font-size:10px; color:#64748B;'>%1</div>")
                        .arg(QString::fromStdString(fn).toHtmlEscaped());
        }
    }

    if (!output_.warnings.empty()) {
        html += QStringLiteral("<div style='margin-top:8px; padding:6px; background:#FEF3C7; border:1px solid #F59E0B;'>");
        for (const auto& w : output_.warnings) {
            html += QStringLiteral("<div>\u26A0 %1</div>").arg(QString::fromStdString(w).toHtmlEscaped());
        }
        html += QStringLiteral("</div>");
    }

    html += QStringLiteral("</body></html>");
    return html;
}

void AnalysisWindow::rerun() {
    st::core::JobContext job;
    auto res = app_.run_procedure(procedureId_, request_, job);
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Analysis Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    updateOutput(*res);
    emit statusMessage(QStringLiteral("Updated %1").arg(QString::fromStdString(procedureId_)));
}

void AnalysisWindow::onDataInput() {
    auto proc = app_.registry().find(procedureId_);
    if (!proc) return;
    ProcedureInputDialog dlg(proc->metadata(), proc->inputs(), app_.session().databook, request_, this);
    if (dlg.exec() == QDialog::Accepted) {
        request_.inputs = dlg.selectedInputs();
        request_.select_expr = dlg.selectExpression();
        rerun();
    }
}

void AnalysisWindow::onOptions() {
    auto proc = app_.registry().find(procedureId_);
    if (!proc) return;
    const auto opts = proc->options();
    if (opts.empty()) {
        QMessageBox::information(this, QStringLiteral("Options"),
                                 QStringLiteral("This procedure has no configurable options."));
        return;
    }
    ProcedureOptionsDialog dlg(proc->metadata(), opts, request_.options, this);
    if (dlg.exec() == QDialog::Accepted) {
        request_.options = dlg.optionsJson();
        rerun();
    }
}

void AnalysisWindow::onTablesGraphs() {
    auto proc = app_.registry().find(procedureId_);
    if (!proc) return;
    TablesGraphsDialog dlg(proc->metadata(), proc->outputs(), request_.enabled_outputs, this);
    if (dlg.exec() == QDialog::Accepted) {
        request_.enabled_outputs = dlg.enabledOutputs();
        populatePanes();
    }
}

void AnalysisWindow::onSaveResults() {
    if (output_.saveable_columns.empty()) {
        QMessageBox::information(this, QStringLiteral("Save Results"),
                                 QStringLiteral("No saveable columns produced by this analysis."));
        return;
    }
    auto proc = app_.registry().find(procedureId_);
    std::vector<st::engine::SaveItemSpec> items;
    if (proc) items = proc->save_items();
    if (items.empty()) {
        for (const auto& sc : output_.saveable_columns) {
            items.push_back({sc.key, sc.column.name.empty() ? sc.key : sc.column.name,
                             sc.column.name.empty() ? sc.key : sc.column.name, {}});
        }
    }
    SaveResultsDialog dlg(proc ? proc->metadata() : st::engine::ProcedureMetadata{}, items, this);
    if (dlg.exec() == QDialog::Accepted) {
        const auto mapping = dlg.selectedMappings();
        auto res = app_.save_columns(output_, mapping);
        if (!res) {
            QMessageBox::warning(this, QStringLiteral("Save Error"),
                                 QString::fromStdString(res.error().message));
            return;
        }
        emit dataBookChanged(app_.session().databook.active_sheet_index());
        emit statusMessage(QStringLiteral("Saved %1 column(s) to DataBook").arg(static_cast<int>(res->size())));
    }
}

void AnalysisWindow::onAddReporter() {
    emit addToReporter(QString::fromStdString(output_.title),
                       buildReportHtml(),
                       QString::fromStdString(procedureId_));
    emit statusMessage(QStringLiteral("Added to StatReporter"));
}

void AnalysisWindow::onAddGallery() {
    if (plotWidgets_.empty()) {
        QMessageBox::information(this, QStringLiteral("StatGallery"),
                                 QStringLiteral("No plots available to add."));
        return;
    }
    const int idx = std::clamp(rightTabs_->currentIndex(), 0, static_cast<int>(plotWidgets_.size()) - 1);
    const auto& spec = plotWidgets_[static_cast<std::size_t>(idx)]->plotSpec();
    emit addToGallery(QString::fromStdString(spec.title.empty() ? output_.title : spec.title), spec);
    emit statusMessage(QStringLiteral("Added plot to StatGallery"));
}

void AnalysisWindow::onAddDashboard() {
    st::engine::PlotSpec spec;
    if (!plotWidgets_.empty()) {
        const int idx = std::clamp(rightTabs_->currentIndex(), 0, static_cast<int>(plotWidgets_.size()) - 1);
        spec = plotWidgets_[static_cast<std::size_t>(idx)]->plotSpec();
    }
    emit addToDashboard(QString::fromStdString(output_.title),
                        QString::fromStdString(output_.alert_status),
                        QString::fromStdString(output_.analysis_summary),
                        QString::fromStdString(procedureId_),
                        spec);
    emit statusMessage(QStringLiteral("Added card to Dashboard"));
}

void AnalysisWindow::onExportHtml() {
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export HTML Report"), QString(),
        QStringLiteral("HTML Files (*.html *.htm);;All Files (*.*)"));
    if (path.isEmpty()) return;
    auto res = app_.export_html(output_, path.toStdString());
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Export Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    emit statusMessage(QStringLiteral("Exported HTML to %1").arg(path));
}

void AnalysisWindow::onExportPlot() {
    if (plotWidgets_.empty()) return;
    const int idx = std::clamp(rightTabs_->currentIndex(), 0, static_cast<int>(plotWidgets_.size()) - 1);
    auto* canvas = plotWidgets_[static_cast<std::size_t>(idx)];
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export Plot"), QString(),
        QStringLiteral("PNG Image (*.png);;SVG Vector (*.svg)"));
    if (path.isEmpty()) return;
    const bool ok = path.endsWith(QStringLiteral(".svg"), Qt::CaseInsensitive)
        ? canvas->exportSvg(path)
        : canvas->exportPng(path);
    if (!ok) {
        QMessageBox::warning(this, QStringLiteral("Export Error"),
                             QStringLiteral("Failed to write plot image."));
        return;
    }
    emit statusMessage(QStringLiteral("Exported plot to %1").arg(path));
}

void AnalysisWindow::onToggleMaximizePlot() {
    plotMaximized_ = !plotMaximized_;
    leftTabs_->setVisible(!plotMaximized_);
}

}  // namespace st::ui
