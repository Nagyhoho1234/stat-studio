#include "st/ui/analysis_window.hpp"

#include "st/ui/procedure_dialogs.hpp"
#include "st/ui/look.hpp"
#include "st/ui/prompts.hpp"

#include <QAction>
#include <QApplication>
#include <QClipboard>
#include <QDialogButtonBox>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QPushButton>
#include <QTableWidget>
#include <QToolBar>
#include <QVBoxLayout>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <utility>

namespace st::ui {

namespace {

[[nodiscard]] QString cell_to_qstring(const st::engine::CellValue& cell, int sigDigits) {
    if (std::holds_alternative<std::monostate>(cell)) return {};
    if (std::holds_alternative<double>(cell)) {
        const double v = std::get<double>(cell);
        if (std::isinf(v)) return v > 0 ? QStringLiteral("Inf") : QStringLiteral("-Inf");
        if (std::isnan(v)) return QStringLiteral("NaN");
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

// "Showing the first n of m rows", or empty.
[[nodiscard]] QString truncation_note(std::size_t rows, std::size_t shown) {
    if (shown >= rows) return {};
    return QStringLiteral("Showing the first %1 of %2 rows. HTML export contains all of them.")
        .arg(shown).arg(rows);
}

}  // namespace

// =============================================================================
//  AnalysisRun
// =============================================================================
AnalysisRun::AnalysisRun(const st::app::AppService& app,
                         std::shared_ptr<const st::engine::IProcedure> proc,
                         st::engine::ProcedureRequest req, std::optional<std::size_t> sheet)
    : procedure(std::move(proc)), request(std::move(req)) {
    request.preferences = app.session().preferences;
    // Python and R code runs only if the user approved it, however the run came about.
    request.external_code = app.external_code().for_request(*procedure, request);

    auto book = std::make_shared<st::model::DataBook>(app.session().databook);
    if (sheet) book->set_active_sheet(*sheet);
    auto used = st::app::input_sheets(*procedure, *book, request);
    // Unqualified names refer to the active sheet. If none of the inputs is on it,
    // every name is qualified and any of the used sheets serves.
    const auto home = std::find(used.begin(), used.end(), book->active_sheet_index());
    if (home != used.end()) std::iter_swap(used.begin(), home);
    book->set_active_sheet(used.front());
    for (const std::size_t i : used) {
        dependencies.push_back({static_cast<st::model::ObjectId>(i + 1), book->sheet(i).rev, {}});
    }
    databook = std::move(book);
}

void AnalysisRun::execute(st::core::JobContext& job) {
    const auto t0 = std::chrono::steady_clock::now();
    result = st::app::execute_request(*procedure, *databook, request, job);
    if (job.is_cancelled() && *result) {
        result = st::core::make_error(st::core::ErrorCode::Cancelled, "Cancelled");
    }
    elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::size_t AnalysisRun::sheet() const {
    return static_cast<std::size_t>(dependencies.front().object_id - 1);
}

bool AnalysisRun::cancelled() const {
    return !result || (!*result && result->error().code == st::core::ErrorCode::Cancelled);
}

st::engine::ProcedureRequest requestOf(const st::model::AnalysisInstance& inst) {
    st::engine::ProcedureRequest r;
    r.inputs = inst.inputs;
    r.select_expr = inst.select_expr;
    r.options = inst.options;
    r.enabled_outputs = inst.enabled_outputs;
    r.outputs_explicit = inst.outputs_explicit;
    r.pane_options = inst.pane_options;
    r.excluded_rows = inst.excluded_rows;
    return r;
}

void storeRun(st::model::AnalysisInstance& inst, const AnalysisRun& run) {
    const auto meta = run.procedure->metadata();
    inst.procedure_id = meta.id;
    inst.title = run.result && *run.result && !(*run.result)->title.empty() ? (*run.result)->title
                                                                             : meta.display_name;
    inst.inputs = run.request.inputs;
    inst.select_expr = run.request.select_expr;
    inst.options = run.request.options;
    inst.enabled_outputs = run.request.enabled_outputs;
    inst.outputs_explicit = run.request.outputs_explicit;
    inst.pane_options = run.request.pane_options;
    inst.excluded_rows = run.request.excluded_rows;
    inst.dependencies = run.dependencies;
    inst.stale = false;
}

// =============================================================================
//  PlotExportDialog
// =============================================================================
PlotExportDialog::PlotExportDialog(QWidget* parent) : QDialog(parent) {
    setWindowTitle(QStringLiteral("Export Plot"));
    auto* form = new QFormLayout(this);
    auto spin = [&](const QString& label, int lo, int hi, int value) {
        auto* sb = new QSpinBox(this);
        sb->setRange(lo, hi);
        sb->setValue(value);
        form->addRow(label, sb);
        return sb;
    };
    width_ = spin(QStringLiteral("Width (at 96 dpi):"), 200, 4000, 1200);
    height_ = spin(QStringLiteral("Height (at 96 dpi):"), 150, 4000, 760);
    dpi_ = spin(QStringLiteral("PNG resolution (dpi):"), 72, 600, 96);
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    form->addRow(buttons);
}

// =============================================================================
//  AnalysisWindow
// =============================================================================
AnalysisWindow::AnalysisWindow(st::app::AppService& app, const AnalysisRun& run,
                               st::model::ObjectId id, QWidget* parent)
    : QWidget(parent), app_(app), procedureId_(run.procedure->metadata().id), request_(run.request),
      output_(run.result && *run.result ? **run.result : st::engine::ProcedureOutput{}), id_(id),
      deps_(run.dependencies), panes_(run.procedure->outputs()), notRun_(!run.result) {
    if (notRun_) output_.title = run.procedure->metadata().display_name;
    init();
}

AnalysisWindow::AnalysisWindow(st::app::AppService& app,
                               const std::string& procedureId,
                               const st::engine::ProcedureRequest& request,
                               const st::engine::ProcedureOutput& output,
                               QWidget* parent)
    : QWidget(parent), app_(app), procedureId_(procedureId), request_(request), output_(output) {
    if (const auto proc = app_.registry().find(procedureId)) {
        panes_ = proc->outputs();
        deps_ = AnalysisRun(app_, proc, request).dependencies;
    }
    init();
}

void AnalysisWindow::init() {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(0);

    auto* tb = new QToolBar(this);
    tb->setMovable(false);
    auto addAct = [&](const QString& label, auto slot) {
        auto* a = tb->addAction(label);
        connect(a, &QAction::triggered, this, slot);
    };
    addAct(QStringLiteral("Update"), &AnalysisWindow::rerun);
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
    addAct(QStringLiteral("Copy Plot"), &AnalysisWindow::onCopyPlot);
    tb->actions().front()->setShortcut(QKeySequence::Refresh);
    tb->actions().front()->setShortcutContext(Qt::WidgetWithChildrenShortcut);
    makeKeyboardAccessible(*tb);
    root->addWidget(tb);

    staleBar_ = new QFrame(this);
    staleBar_->setObjectName(QStringLiteral("staleBar"));
    staleBar_->setStyleSheet(QStringLiteral("QFrame#staleBar { background:#FEF3C7; border-bottom:1px solid #F59E0B; }"));
    auto* bar = new QHBoxLayout(staleBar_);
    bar->setContentsMargins(8, 4, 8, 4);
    staleText_ = new QLabel(staleBar_);
    bar->addWidget(staleText_, 1);
    staleButton_ = new QPushButton(staleBar_);
    staleButton_->setObjectName(QStringLiteral("staleRun"));
    connect(staleButton_, &QPushButton::clicked, this, &AnalysisWindow::rerun);
    bar->addWidget(staleButton_);
    staleBar_->hide();
    root->addWidget(staleBar_);

    splitter_ = new QSplitter(Qt::Horizontal, this);
    leftTabs_ = new QTabWidget(splitter_);
    rightTabs_ = new QTabWidget(splitter_);
    splitter_->setStretchFactor(0, 5);
    splitter_->setStretchFactor(1, 6);
    root->addWidget(splitter_, 1);

    populatePanes();
    refreshStale();
}

std::size_t AnalysisWindow::sheetIndex() const noexcept {
    return deps_.empty() ? app_.session().databook.active_sheet_index()
                         : static_cast<std::size_t>(deps_.front().object_id - 1);
}

bool AnalysisWindow::isStale() const {
    return !notRun_ && std::any_of(deps_.begin(), deps_.end(), [&](const auto& d) {
        return app_.session().databook.sheet(static_cast<std::size_t>(d.object_id - 1)).rev != d.rev;
    });
}

void AnalysisWindow::refreshStale() {
    staleText_->setText(notRun_ ? QStringLiteral("Not run yet. This analysis runs a script or writes a file, "
                                                 "so it starts only when you ask for it.")
                                : QStringLiteral("The data has changed since these results were calculated."));
    staleButton_->setText(notRun_ ? QStringLiteral("Run") : QStringLiteral("Update"));
    staleBar_->setVisible(notRun_ || isStale());
}

void AnalysisWindow::applyPreferences() {
    const int left = leftTabs_->currentIndex();
    const int right = rightTabs_->currentIndex();
    populatePanes();
    leftTabs_->setCurrentIndex(left);
    rightTabs_->setCurrentIndex(right);
}

bool AnalysisWindow::paneVisible(const std::string& key) const {
    const auto& on = request_.enabled_outputs;
    if (std::find(on.begin(), on.end(), key) != on.end()) return true;
    const auto it = std::find_if(panes_.begin(), panes_.end(), [&](const auto& p) { return p.key == key; });
    const bool chosen = !on.empty() || request_.outputs_explicit;
    // Outputs the procedure does not declare cannot be ticked: they are hidden only
    // when everything is.
    if (it == panes_.end()) return !chosen || !on.empty();
    return !chosen && it->default_enabled;
}

st::engine::ProcedureOutput AnalysisWindow::visibleOutput() const {
    auto out = output_;
    std::erase_if(out.tables, [&](const auto& t) { return !paneVisible(t.key); });
    std::erase_if(out.plots, [&](const auto& p) { return !paneVisible(p.key); });
    std::erase_if(out.images, [&](const auto& i) { return !paneVisible(i.key); });
    // As shown: the slice the user has chosen and the labels where the user has put them.
    for (int i = 0; i < rightTabs_->count(); ++i) {
        const auto* canvas = qobject_cast<const PlotCanvasWidget*>(rightTabs_->widget(i));
        if (!canvas) continue;
        for (auto& p : out.plots) {
            if (p.key == canvas->plotSpec().key) p = canvas->plotSpec();
        }
    }
    return out;
}

PlotCanvasWidget* AnalysisWindow::currentPlot() const {
    return qobject_cast<PlotCanvasWidget*>(rightTabs_->currentWidget());
}

ImagePane* AnalysisWindow::currentImage() const {
    return qobject_cast<ImagePane*>(rightTabs_->currentWidget());
}

bool AnalysisWindow::needsRun(const QString& title) {
    if (!notRun_) return false;
    prompts().info(this, title, QStringLiteral("This analysis has not been run yet. Press Run first."));
    return true;
}

void AnalysisWindow::updateOutput(const st::engine::ProcedureOutput& output) {
    output_ = output;
    populatePanes();
}

void AnalysisWindow::populatePanes() {
    std::map<std::string, st::engine::PlotSpec> previous;  // labels the user has moved survive a rerun
    for (int i = 0; i < rightTabs_->count(); ++i) {
        if (const auto* canvas = qobject_cast<const PlotCanvasWidget*>(rightTabs_->widget(i))) {
            previous.insert_or_assign(canvas->plotSpec().key, canvas->plotSpec());
        }
    }
    // clear() only detaches the pages. The panes may be rebuilt from a signal of
    // one of them, so they are deleted later.
    for (auto* tabs : {leftTabs_, rightTabs_}) {
        while (tabs->count() > 0) {
            QWidget* page = tabs->widget(0);
            tabs->removeTab(0);
            page->hide();
            page->setParent(nullptr);
            page->deleteLater();
        }
    }
    plotMaximized_ = false;
    leftTabs_->show();
    rightTabs_->show();

    const int sig = app_.session().preferences.significant_digits;
    const auto maxRows = static_cast<std::size_t>(std::max(1, app_.session().preferences.max_table_rows));

    // Summary HTML pane
    summaryView_ = new QTextBrowser(leftTabs_);
    summaryView_->setOpenExternalLinks(false);
    summaryView_->setHtml(buildReportHtml());
    leftTabs_->addTab(summaryView_, QStringLiteral("Summary"));

    // Interactive table panes
    for (const auto& t : output_.tables) {
        if (!paneVisible(t.key)) continue;
        const std::size_t shown = std::min(t.rows.size(), maxRows);
        auto* tbl = new QTableWidget(static_cast<int>(shown),
                                     static_cast<int>(t.headers.size()), leftTabs_);
        tbl->setAlternatingRowColors(true);
        tbl->setEditTriggers(QAbstractItemView::NoEditTriggers);
        tbl->setTabKeyNavigation(false);  // Tab leaves the table
        QStringList hdrs;
        for (const auto& h : t.headers) hdrs.push_back(QString::fromStdString(h));
        tbl->setHorizontalHeaderLabels(hdrs);
        for (std::size_t r = 0; r < shown; ++r) {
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
        QWidget* page = tbl;
        if (const QString note = truncation_note(t.rows.size(), shown); !note.isEmpty()) {
            page = new QWidget(leftTabs_);
            auto* v = new QVBoxLayout(page);
            v->setContentsMargins(0, 0, 0, 0);
            v->addWidget(new QLabel(note, page));
            v->addWidget(tbl, 1);
        }
        const int tab = leftTabs_->addTab(page, tabTitle(QString::fromStdString(t.title)));
        leftTabs_->setTabToolTip(tab, QString::fromStdString(t.title));
    }

    // Plot panes
    for (const auto& pl : output_.plots) {
        if (!paneVisible(pl.key)) continue;
        auto* canvas = new PlotCanvasWidget(rightTabs_);
        canvas->setGraphicsProfile(app_.session().preferences.graphics_profile);
        canvas->setPlotSpec(pl);
        if (const auto it = previous.find(pl.key); it != previous.end()) canvas->keepLabelsOf(it->second);
        connect(canvas, &PlotCanvasWidget::plotDoubleClicked,
                this, &AnalysisWindow::onToggleMaximizePlot);
        const int tab = rightTabs_->addTab(canvas, tabTitle(QString::fromStdString(pl.title)));
        rightTabs_->setTabToolTip(tab, QString::fromStdString(pl.title));
    }

    // Pictures from user scripts
    for (const auto& image : output_.images) {
        if (!paneVisible(image.key)) continue;
        const QString title = QString::fromStdString(image.title.empty() ? image.key : image.title);
        const int tab = rightTabs_->addTab(new ImagePane(image, rightTabs_), tabTitle(title));
        rightTabs_->setTabToolTip(tab, title);
    }

    if (rightTabs_->count() == 0) rightTabs_->hide();
}

QString AnalysisWindow::buildReportHtml() const {
    const int sig = app_.session().preferences.significant_digits;
    const auto maxRows = static_cast<std::size_t>(std::max(1, app_.session().preferences.max_table_rows));
    QString html;
    html += QStringLiteral("<html><body style='font-family:Segoe UI, sans-serif; color:#0F172A; padding:8px;'>");
    html += QStringLiteral("<h2 style='margin-top:0; color:#1E3A8A;'>%1</h2>")
                .arg(QString::fromStdString(output_.title).toHtmlEscaped());

    if (!output_.analysis_summary.empty()) {
        html += QStringLiteral("<p style='background:#F1F5F9; padding:8px; border-left:3px solid #2563EB;'>%1</p>")
                    .arg(QString::fromStdString(output_.analysis_summary).toHtmlEscaped().replace('\n', QStringLiteral("<br/>")));
    }

    if (!output_.warnings.empty()) {
        html += QStringLiteral("<div style='margin-top:8px; padding:6px; background:#FEF3C7; border:1px solid #F59E0B;'>");
        for (const auto& w : output_.warnings) {
            html += QStringLiteral("<div>\u26A0 %1</div>").arg(QString::fromStdString(w).toHtmlEscaped());
        }
        html += QStringLiteral("</div>");
    }

    if (!output_.scalars.empty()) {
        html += QStringLiteral("<div style='margin:8px 0;'>");
        for (const auto& [k, v] : output_.scalars) {
            html += QStringLiteral("<span style='display:inline-block; margin:2px 6px 2px 0; padding:3px 8px; "
                                   "background:#EFF6FF; border:1px solid #BFDBFE; border-radius:4px; font-size:11px;'>"
                                   "<b>%1:</b>&nbsp;%2</span>&nbsp;&nbsp; ")
                        .arg(QString::fromStdString(k).toHtmlEscaped(),
                             QString::number(v, 'g', std::max(3, sig)));
        }
        html += QStringLiteral("</div>");
    }

    for (const auto& t : output_.tables) {
        if (!paneVisible(t.key)) continue;
        const std::size_t shown = std::min(t.rows.size(), maxRows);
        html += QStringLiteral("<h4 style='margin-bottom:4px; color:#1E293B;'>%1</h4>")
                    .arg(QString::fromStdString(t.title).toHtmlEscaped());
        html += QStringLiteral("<table border='1' cellspacing='0' cellpadding='4' "
                               "style='border-collapse:collapse; border-color:#CBD5E1; width:100%; font-size:12px;'>");
        html += QStringLiteral("<tr style='background:#E2E8F0;'>");
        for (const auto& h : t.headers) {
            html += QStringLiteral("<th align='left'>%1</th>").arg(QString::fromStdString(h).toHtmlEscaped());
        }
        html += QStringLiteral("</tr>");
        for (std::size_t r = 0; r < shown; ++r) {
            const char* bg = (r % 2 == 1) ? "#F8FAFC" : "#FFFFFF";
            html += QStringLiteral("<tr style='background:%1;'>").arg(QLatin1String(bg));
            for (const auto& cell : t.rows[r]) {
                html += QStringLiteral("<td>%1</td>").arg(cell_to_qstring(cell, sig).toHtmlEscaped());
            }
            html += QStringLiteral("</tr>");
        }
        html += QStringLiteral("</table>");
        if (const QString note = truncation_note(t.rows.size(), shown); !note.isEmpty()) {
            html += QStringLiteral("<div style='font-size:10px; color:#64748B;'>%1</div>").arg(note);
        }
        for (const auto& fn : t.footnotes) {
            html += QStringLiteral("<div style='font-size:10px; color:#64748B;'>%1</div>")
                        .arg(QString::fromStdString(fn).toHtmlEscaped());
        }
    }

    if (notRun_) html += QStringLiteral("<p>Not run yet.</p>");
    html += QStringLiteral("</body></html>");
    return html;
}

void AnalysisWindow::rerun() { runWith(request_); }

void AnalysisWindow::runWith(st::engine::ProcedureRequest next,
                             std::function<void(const st::engine::ProcedureRequest&)> retry) {
    const auto proc = app_.registry().find(procedureId_);
    if (!proc) {
        prompts().warn(this, QStringLiteral("Analysis Error"),
                       QStringLiteral("Procedure '%1' is not registered.").arg(QString::fromStdString(procedureId_)));
        emit rerunFinished(false);
        return;
    }
    // Runs started here are the user's own doing, so this is the place to ask.
    if (!confirmExternalCode(this, app_, *proc, next)) {
        emit statusMessage(QStringLiteral("The script was not run"));
        emit rerunFinished(false);
        if (retry) retry(next);
        return;
    }
    delete job_;  // a newer request replaces one still running
    auto run = std::make_shared<AnalysisRun>(app_, proc, std::move(next), sheetIndex());
    const QString id = QString::fromStdString(procedureId_);
    job_ = Job::start(
        this, id, [run](st::core::JobContext& job) { run->execute(job); },
        [this, run, id, retry = std::move(retry)]() {
            if (run->cancelled()) {
                emit statusMessage(QStringLiteral("%1 was cancelled").arg(id));
                emit rerunFinished(false);
                return;
            }
            const auto& res = *run->result;
            app_.session().append_run(procedureId_, res.has_value(),
                                      res ? std::string("OK") : res.error().message, run->elapsed_ms);
            if (!res) {
                const QPointer<AnalysisWindow> alive(this);
                prompts().warn(this, QStringLiteral("Analysis Error"), QString::fromStdString(res.error().message));
                if (!alive) return;
                emit rerunFinished(false);
                if (alive && retry) retry(run->request);
                return;
            }
            request_ = run->request;
            deps_ = run->dependencies;
            notRun_ = false;
            if (auto* inst = app_.session().find_analysis(id_)) {
                storeRun(*inst, *run);
                app_.mark_modified();
            }
            updateOutput(*res);
            refreshStale();
            emit statusMessage(res->warnings.empty()
                                   ? QStringLiteral("Updated %1").arg(id)
                                   : QStringLiteral("Updated %1, with %2 warning(s)").arg(id).arg(res->warnings.size()));
            emit rerunFinished(true);
        });
}

void AnalysisWindow::onDataInput() { editInputs(request_); }

void AnalysisWindow::editInputs(const st::engine::ProcedureRequest& initial) {
    const auto proc = app_.registry().find(procedureId_);
    if (!proc) return;
    ProcedureInputDialog dlg(proc->metadata(), proc->inputs(), app_.session().databook, initial, this,
                             proc->options(), sheetIndex());
    if (prompts().exec(dlg) != QDialog::Accepted) return;
    auto next = initial;
    next.inputs = dlg.selectedInputs();
    next.select_expr = dlg.selectExpression();
    next.options = dlg.options();
    runWith(std::move(next), [this](const auto& tried) { editInputs(tried); });
}

void AnalysisWindow::onOptions() { editOptions(request_); }

void AnalysisWindow::editOptions(const st::engine::ProcedureRequest& initial) {
    const auto proc = app_.registry().find(procedureId_);
    if (!proc) return;
    const auto opts = proc->options();
    if (opts.empty()) {
        prompts().info(this, QStringLiteral("Options"),
                       QStringLiteral("This procedure has no configurable options."));
        return;
    }
    ProcedureOptionsDialog dlg(proc->metadata(), opts, initial.options, this);
    if (prompts().exec(dlg) != QDialog::Accepted) return;
    auto next = initial;
    next.options = dlg.optionsJson();
    runWith(std::move(next), [this](const auto& tried) { editOptions(tried); });
}

void AnalysisWindow::onTablesGraphs() {
    const auto proc = app_.registry().find(procedureId_);
    if (!proc) return;
    TablesGraphsDialog dlg(proc->metadata(), panes_, request_.enabled_outputs, this, request_.outputs_explicit);
    if (prompts().exec(dlg) != QDialog::Accepted) return;
    auto next = request_;
    next.enabled_outputs = dlg.enabledOutputs();
    next.outputs_explicit = true;

    // Procedures may skip panes that are switched off; those need a new run.
    const bool complete = std::all_of(
        next.enabled_outputs.begin(), next.enabled_outputs.end(), [&](const std::string& key) {
            const auto it = std::find_if(panes_.begin(), panes_.end(), [&](const auto& p) { return p.key == key; });
            return (it != panes_.end() && it->kind == st::engine::OutputKind::SummaryText) ||
                   output_.find_table(key) || output_.find_plot(key);
        });
    if (!complete) {
        runWith(std::move(next));
        return;
    }
    request_ = std::move(next);
    if (auto* inst = app_.session().find_analysis(id_)) {
        inst->enabled_outputs = request_.enabled_outputs;
        inst->outputs_explicit = request_.outputs_explicit;
        app_.mark_modified();
    }
    populatePanes();
    emit statusMessage(QStringLiteral("Tables and graphs updated"));
}

void AnalysisWindow::onSaveResults() {
    if (output_.saveable_columns.empty()) {
        prompts().info(this, QStringLiteral("Save Results"),
                       QStringLiteral("No saveable columns produced by this analysis."));
        return;
    }
    // Offer what this run produced; the declared items only supply nicer labels.
    const auto proc = app_.registry().find(procedureId_);
    const auto declared = proc ? proc->save_items() : std::vector<st::engine::SaveItemSpec>{};
    const auto same = st::model::Datasheet::name_eq;
    std::vector<st::engine::SaveItemSpec> items;
    for (const auto& sc : output_.saveable_columns) {
        if (std::any_of(items.begin(), items.end(), [&](const auto& i) { return same(i.key, sc.key); })) continue;
        const std::string name = sc.column.name.empty() ? sc.key : sc.column.name;
        const auto it = std::find_if(declared.begin(), declared.end(),
                                     [&](const auto& d) { return same(d.key, sc.key); });
        if (it == declared.end()) items.push_back({sc.key, name, name, {}});
        else items.push_back({sc.key, it->label, it->default_column_name.empty() ? name : it->default_column_name, {}});
    }
    const std::size_t target = sheetIndex();
    SaveResultsDialog dlg(proc ? proc->metadata() : st::engine::ProcedureMetadata{}, items, this,
                          &app_.session().databook.sheet(target));
    if (prompts().exec(dlg) != QDialog::Accepted) return;
    const auto mapping = dlg.selectedMappings();
    if (mapping.empty()) return;  // save_columns would take that as "all"
    const bool wasStale = isStale();
    const auto res = app_.save_columns(output_, mapping, target);
    if (!res) {
        prompts().warn(this, QStringLiteral("Save Error"), QString::fromStdString(res.error().message));
        return;
    }
    if (auto* inst = app_.session().find_analysis(id_)) inst->save_mappings = mapping;
    // Its own result columns do not outdate the analysis, unless they replaced an input.
    const auto& names = *res;
    const bool replacedInput = std::any_of(names.begin(), names.end(), [&](const std::string& n) {
        return std::any_of(request_.inputs.begin(), request_.inputs.end(), [&](const auto& in) {
            return QString::fromStdString(in.second).contains(QString::fromStdString(n), Qt::CaseInsensitive);
        }) || QString::fromStdString(request_.select_expr).contains(QString::fromStdString(n), Qt::CaseInsensitive);
    });
    if (!wasStale && !replacedInput) {
        for (auto& d : deps_) d.rev = app_.session().databook.sheet(static_cast<std::size_t>(d.object_id - 1)).rev;
        if (auto* inst = app_.session().find_analysis(id_)) {
            inst->dependencies = deps_;
            inst->stale = false;
        }
    }
    emit dataBookChanged(target);
    emit statusMessage(QStringLiteral("Saved %1 column(s) to sheet %2")
                           .arg(names.size())
                           .arg(QLatin1Char(st::model::DataBook::sheet_letter(target))));
}

void AnalysisWindow::onAddReporter() {
    if (needsRun(QStringLiteral("StatReporter"))) return;
    emit addToReporter(QString::fromStdString(output_.title),
                       buildReportHtml(),
                       QString::fromStdString(procedureId_));
    emit statusMessage(QStringLiteral("Added to StatReporter"));
}

void AnalysisWindow::onAddGallery() {
    const auto* plot = currentPlot();
    if (!plot) {
        prompts().info(this, QStringLiteral("StatGallery"), QStringLiteral("Only plots drawn by StatStudio can be added; there is none in front."));
        return;
    }
    const auto& spec = plot->plotSpec();
    emit addToGallery(QString::fromStdString(spec.title.empty() ? output_.title : spec.title), spec);
    emit statusMessage(QStringLiteral("Added plot to StatGallery"));
}

void AnalysisWindow::onAddDashboard() {
    if (needsRun(QStringLiteral("Dashboard"))) return;
    st::engine::PlotSpec spec;
    if (const auto* plot = currentPlot()) spec = plot->plotSpec();
    emit addToDashboard(QString::fromStdString(output_.title),
                        QString::fromStdString(output_.alert_status),
                        QString::fromStdString(output_.analysis_summary),
                        QString::fromStdString(procedureId_),
                        spec);
    emit statusMessage(QStringLiteral("Added card to Dashboard"));
}

void AnalysisWindow::onExportHtml() {
    if (needsRun(QStringLiteral("Export HTML Report"))) return;
    const QString path = withExtension(
        prompts().saveFile(this, QStringLiteral("Export HTML Report"),
                           QStringLiteral("HTML Files (*.html *.htm);;All Files (*.*)")),
        QStringLiteral(".html"));
    if (path.isEmpty()) return;
    const auto res = app_.export_html(visibleOutput(), toPath(path));
    if (!res) {
        prompts().warn(this, QStringLiteral("Export Error"), QString::fromStdString(res.error().message));
        return;
    }
    emit statusMessage(QStringLiteral("Exported HTML to %1").arg(path));
}

void AnalysisWindow::onExportPlot() {
    if (const auto* image = currentImage()) {
        if (!image->ok()) {
            prompts().warn(this, QStringLiteral("Export Image"), image->message());
            return;
        }
        const QString ext = image->isSvg() ? QStringLiteral(".svg") : QStringLiteral(".png");
        const QString path = withExtension(
            prompts().saveFile(this, QStringLiteral("Export Image"),
                               image->isSvg() ? QStringLiteral("SVG Vector (*.svg);;PNG Image (*.png)")
                                              : QStringLiteral("PNG Image (*.png)")),
            ext);
        if (path.isEmpty()) return;
        if (!image->save(path)) {
            prompts().warn(this, QStringLiteral("Export Error"),
                           QStringLiteral("The image could not be written to %1").arg(path));
            return;
        }
        emit statusMessage(QStringLiteral("Exported image to %1").arg(path));
        return;
    }
    const auto* plot = currentPlot();
    if (!plot) {
        prompts().info(this, QStringLiteral("Export Plot"), QStringLiteral("This analysis shows no plots."));
        return;
    }
    PlotExportDialog dlg(this);
    if (prompts().exec(dlg) != QDialog::Accepted) return;
    const QString path = withExtension(
        prompts().saveFile(this, QStringLiteral("Export Plot"),
                           QStringLiteral("PNG Image (*.png);;SVG Vector (*.svg)")),
        QStringLiteral(".png"));
    if (path.isEmpty()) return;
    const bool ok = path.endsWith(QStringLiteral(".svg"), Qt::CaseInsensitive)
        ? plot->exportSvg(path, dlg.plotWidth(), dlg.plotHeight())
        : plot->exportPng(path, dlg.plotWidth(), dlg.plotHeight(), dlg.scale());
    if (!ok) {
        prompts().warn(this, QStringLiteral("Export Error"),
                       QStringLiteral("The plot could not be written to %1").arg(path));
        return;
    }
    emit statusMessage(QStringLiteral("Exported plot to %1").arg(path));
}

void AnalysisWindow::onCopyPlot() {
    if (const auto* image = currentImage()) {
        if (!image->ok()) return;
        QApplication::clipboard()->setImage(image->image());
        emit statusMessage(QStringLiteral("Image copied to the clipboard"));
        return;
    }
    const auto* plot = currentPlot();
    if (!plot) return;
    QApplication::clipboard()->setImage(plot->renderToImage(1200, 760));
    emit statusMessage(QStringLiteral("Plot copied to the clipboard"));
}

void AnalysisWindow::onToggleMaximizePlot() {
    plotMaximized_ = !plotMaximized_;
    leftTabs_->setVisible(!plotMaximized_);
}

}  // namespace st::ui
