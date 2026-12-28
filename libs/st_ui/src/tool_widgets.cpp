#include "st/ui/tool_widgets.hpp"

#include "st/ui/plot_canvas_widget.hpp"

#include <QAction>
#include <QCheckBox>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QPushButton>
#include <QScrollArea>
#include <QSpinBox>
#include <QToolBar>
#include <QVBoxLayout>

#include <fstream>
#include <sstream>

namespace st::ui {

// =============================================================================
//  StatReporterWidget
// =============================================================================
StatReporterWidget::StatReporterWidget(QWidget* parent) : QWidget(parent) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    auto* tb = new QToolBar(this);
    auto* expAct = tb->addAction(QStringLiteral("Export HTML"));
    auto* clrAct = tb->addAction(QStringLiteral("Clear"));
    connect(expAct, &QAction::triggered, this, &StatReporterWidget::onExportHtml);
    connect(clrAct, &QAction::triggered, this, &StatReporterWidget::clearAll);
    root->addWidget(tb);

    view_ = new QTextBrowser(this);
    view_->setHtml(QStringLiteral("<p style='color:#64748B; padding:12px;'>"
                                  "StatReporter is empty. Click <b>+ Reporter</b> in any AnalysisWindow to append sections.</p>"));
    root->addWidget(view_, 1);
}

void StatReporterWidget::appendEntry(const QString& title, const QString& html, const QString& procId) {
    bodyHtml_ += QStringLiteral("<section style='margin:12px 0; padding:12px; border:1px solid #CBD5E1; border-radius:6px;'>"
                                "<div style='font-size:11px; color:#64748B;'>%1</div>"
                                "<h3 style='margin:2px 0 8px 0; color:#1E3A8A;'>%2</h3>%3</section>")
                     .arg(procId.toHtmlEscaped(), title.toHtmlEscaped(), html);
    view_->setHtml(combinedHtml());
}

void StatReporterWidget::clearAll() {
    bodyHtml_.clear();
    view_->setHtml(QStringLiteral("<p style='color:#64748B; padding:12px;'>StatReporter cleared.</p>"));
}

QString StatReporterWidget::combinedHtml() const {
    return QStringLiteral("<html><body style='font-family:Segoe UI, sans-serif; color:#0F172A; padding:10px;'>"
                          "<h1>StatStudio Report</h1>%1</body></html>")
        .arg(bodyHtml_);
}

void StatReporterWidget::onExportHtml() {
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Export StatReporter HTML"), QString(),
        QStringLiteral("HTML Files (*.html);;All Files (*.*)"));
    if (path.isEmpty()) return;
    std::ofstream ofs(path.toStdString(), std::ios::binary);
    if (!ofs) {
        QMessageBox::warning(this, QStringLiteral("Export Error"), QStringLiteral("Cannot open file for writing."));
        return;
    }
    const std::string html_bytes = combinedHtml().toStdString();
    ofs.write(html_bytes.data(), static_cast<std::streamsize>(html_bytes.size()));
}

// =============================================================================
//  StatGalleryWidget
// =============================================================================
StatGalleryWidget::StatGalleryWidget(QWidget* parent) : QWidget(parent) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    auto* tb = new QToolBar(this);
    auto* clr = tb->addAction(QStringLiteral("Clear Gallery"));
    connect(clr, &QAction::triggered, this, &StatGalleryWidget::clearAll);
    root->addWidget(tb);

    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    container_ = new QWidget(scroll);
    grid_ = new QGridLayout(container_);
    grid_->setSpacing(10);
    scroll->setWidget(container_);
    root->addWidget(scroll, 1);
}

void StatGalleryWidget::addPlot(const QString& title, const st::engine::PlotSpec& spec,
                                const st::model::GraphicsProfile& profile) {
    auto* frame = new QFrame(container_);
    frame->setFrameShape(QFrame::StyledPanel);
    frame->setStyleSheet(QStringLiteral("background:#FFFFFF; border:1px solid #CBD5E1; border-radius:6px;"));
    auto* v = new QVBoxLayout(frame);
    auto* lbl = new QLabel(title, frame);
    lbl->setStyleSheet(QStringLiteral("font-weight:600; color:#1E293B; border:none;"));
    v->addWidget(lbl);
    auto* canvas = new PlotCanvasWidget(frame);
    canvas->setMinimumSize(320, 240);
    canvas->setGraphicsProfile(profile);
    canvas->setPlotSpec(spec);
    v->addWidget(canvas, 1);

    const int row = count_ / 2;
    const int col = count_ % 2;
    grid_->addWidget(frame, row, col);
    ++count_;
}

void StatGalleryWidget::clearAll() {
    while (QLayoutItem* item = grid_->takeAt(0)) {
        if (item->widget()) item->widget()->deleteLater();
        delete item;
    }
    count_ = 0;
}

// =============================================================================
//  DashboardWidget
// =============================================================================
DashboardWidget::DashboardWidget(QWidget* parent) : QWidget(parent) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    auto* tb = new QToolBar(this);
    auto* clr = tb->addAction(QStringLiteral("Clear Dashboard"));
    connect(clr, &QAction::triggered, this, &DashboardWidget::clearAll);
    root->addWidget(tb);

    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    container_ = new QWidget(scroll);
    grid_ = new QGridLayout(container_);
    grid_->setSpacing(12);
    scroll->setWidget(container_);
    root->addWidget(scroll, 1);
}

void DashboardWidget::addCard(const QString& title, const QString& alertStatus,
                              const QString& summary, const QString& procId,
                              const st::engine::PlotSpec& spec,
                              const st::model::GraphicsProfile& profile) {
    QString pillBg = QStringLiteral("#DCFCE7");
    QString pillFg = QStringLiteral("#166534");
    QString badge = QStringLiteral("OK");
    if (alertStatus == QStringLiteral("warning")) {
        pillBg = QStringLiteral("#FEF3C7");
        pillFg = QStringLiteral("#92400E");
        badge = QStringLiteral("WARNING");
    } else if (alertStatus == QStringLiteral("alert")) {
        pillBg = QStringLiteral("#FEE2E2");
        pillFg = QStringLiteral("#991B1B");
        badge = QStringLiteral("ALERT");
    }

    auto* card = new QFrame(container_);
    card->setStyleSheet(QStringLiteral("background:#FFFFFF; border:1px solid #CBD5E1; border-radius:8px;"));
    auto* v = new QVBoxLayout(card);
    auto* top = new QHBoxLayout();
    auto* tLbl = new QLabel(QStringLiteral("%1 (%2)").arg(title, procId), card);
    tLbl->setStyleSheet(QStringLiteral("font-weight:600; color:#0F172A; border:none;"));
    auto* statusLbl = new QLabel(badge, card);
    statusLbl->setStyleSheet(QStringLiteral("background:%1; color:%2; padding:2px 8px; border-radius:10px; font-size:10px; font-weight:700; border:none;")
                                 .arg(pillBg, pillFg));
    top->addWidget(tLbl, 1);
    top->addWidget(statusLbl);
    v->addLayout(top);

    if (!summary.isEmpty()) {
        auto* sLbl = new QLabel(summary.left(200), card);
        sLbl->setWordWrap(true);
        sLbl->setStyleSheet(QStringLiteral("color:#475569; font-size:11px; border:none;"));
        v->addWidget(sLbl);
    }

    if (!spec.series.empty() || !spec.matrix.empty()) {
        auto* canvas = new PlotCanvasWidget(card);
        canvas->setMinimumSize(280, 190);
        canvas->setGraphicsProfile(profile);
        canvas->setPlotSpec(spec);
        v->addWidget(canvas, 1);
    }

    grid_->addWidget(card, count_ / 2, count_ % 2);
    ++count_;
}

void DashboardWidget::clearAll() {
    while (QLayoutItem* item = grid_->takeAt(0)) {
        if (item->widget()) item->widget()->deleteLater();
        delete item;
    }
    count_ = 0;
}

// =============================================================================
//  StatWizardDialog
// =============================================================================
StatWizardDialog::StatWizardDialog(const st::engine::ProcedureRegistry& registry, QWidget* parent)
    : QDialog(parent), registry_(registry) {
    setWindowTitle(QStringLiteral("StatWizard — Find a Statistical Procedure"));
    resize(720, 480);

    auto* layout = new QVBoxLayout(this);
    searchEdit_ = new QLineEdit(this);
    searchEdit_->setPlaceholderText(QStringLiteral("Search by name, ID, category, or keyword (e.g. regression, t-test, control chart)..."));
    layout->addWidget(searchEdit_);

    auto* split = new QHBoxLayout();
    list_ = new QListWidget(this);
    detail_ = new QTextBrowser(this);
    split->addWidget(list_, 3);
    split->addWidget(detail_, 3);
    layout->addLayout(split, 1);

    auto* buttons = new QDialogButtonBox(this);
    auto* runBtn = buttons->addButton(QStringLiteral("Run Procedure"), QDialogButtonBox::AcceptRole);
    buttons->addButton(QDialogButtonBox::Cancel);
    connect(runBtn, &QPushButton::clicked, this, &StatWizardDialog::onAcceptSelected);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);

    connect(searchEdit_, &QLineEdit::textChanged, this, &StatWizardDialog::refreshList);
    connect(list_, &QListWidget::itemDoubleClicked, this, [this](QListWidgetItem*) { onAcceptSelected(); });
    connect(list_, &QListWidget::currentItemChanged, this, [this](QListWidgetItem* cur) {
        if (!cur) { detail_->clear(); return; }
        const std::string id = cur->data(Qt::UserRole).toString().toStdString();
        auto proc = registry_.find(id);
        if (!proc) return;
        const auto m = proc->metadata();
        detail_->setHtml(QStringLiteral("<h3>%1</h3><p><b>ID:</b> %2<br/><b>Category:</b> %3<br/><b>Menu:</b> %4</p><p>%5</p>")
                             .arg(QString::fromStdString(m.display_name).toHtmlEscaped(),
                                  QString::fromStdString(m.id).toHtmlEscaped(),
                                  QString::fromStdString(m.category).toHtmlEscaped(),
                                  QString::fromStdString(m.menu_path).toHtmlEscaped(),
                                  QString::fromStdString(m.summary).toHtmlEscaped()));
    });

    refreshList(QString());
}

void StatWizardDialog::refreshList(const QString& filter) {
    list_->clear();
    const auto items = registry_.search(filter.trimmed().toStdString());
    for (const auto& m : items) {
        auto* li = new QListWidgetItem(
            QStringLiteral("[%1] %2 — %3")
                .arg(QString::fromStdString(m.category),
                     QString::fromStdString(m.id),
                     QString::fromStdString(m.display_name)),
            list_);
        li->setData(Qt::UserRole, QString::fromStdString(m.id));
    }
    if (list_->count() > 0) list_->setCurrentRow(0);
}

void StatWizardDialog::onAcceptSelected() {
    auto* cur = list_->currentItem();
    if (!cur) return;
    selectedId_ = cur->data(Qt::UserRole).toString().toStdString();
    accept();
}

// =============================================================================
//  XmlScriptDialog
// =============================================================================
XmlScriptDialog::XmlScriptDialog(st::app::AppService& app, QWidget* parent)
    : QDialog(parent), app_(app) {
    setWindowTitle(QStringLiteral("XML Script Editor (.sgs)"));
    resize(740, 560);

    auto* layout = new QVBoxLayout(this);
    auto* tb = new QHBoxLayout();
    auto* openBtn = new QPushButton(QStringLiteral("Open .sgs"), this);
    auto* saveBtn = new QPushButton(QStringLiteral("Save .sgs"), this);
    auto* serBtn = new QPushButton(QStringLiteral("Serialize Session"), this);
    auto* runBtn = new QPushButton(QStringLiteral("Run Script"), this);
    runBtn->setDefault(true);
    tb->addWidget(openBtn);
    tb->addWidget(saveBtn);
    tb->addWidget(serBtn);
    tb->addStretch(1);
    tb->addWidget(runBtn);
    layout->addLayout(tb);

    editor_ = new QPlainTextEdit(this);
    editor_->setPlainText(QStringLiteral(
        "<statgraphics>\n"
        "  <data Source=\"sample:bodytemp\" Sheet=\"A\"/>\n"
        "  <proc Name=\"ONEVAR\">\n"
        "    <input>\n"
        "      <Data>Temperature</Data>\n"
        "    </input>\n"
        "  </proc>\n"
        "</statgraphics>\n"));
    layout->addWidget(editor_, 3);

    layout->addWidget(new QLabel(QStringLiteral("Execution Log:"), this));
    logView_ = new QPlainTextEdit(this);
    logView_->setReadOnly(true);
    layout->addWidget(logView_, 1);

    connect(openBtn, &QPushButton::clicked, this, &XmlScriptDialog::onOpenFile);
    connect(saveBtn, &QPushButton::clicked, this, &XmlScriptDialog::onSaveFile);
    connect(serBtn, &QPushButton::clicked, this, &XmlScriptDialog::onSerializeSession);
    connect(runBtn, &QPushButton::clicked, this, &XmlScriptDialog::onRunScript);
}

void XmlScriptDialog::onSerializeSession() {
    editor_->setPlainText(QString::fromStdString(app_.serialize_xml(true, true)));
}

void XmlScriptDialog::onRunScript() {
    st::core::JobContext job;
    auto res = app_.run_xml_script(editor_->toPlainText().toStdString(), job);
    logView_->clear();
    if (!res) {
        logView_->appendPlainText(QStringLiteral("ERROR: %1").arg(QString::fromStdString(res.error().message)));
        return;
    }
    logView_->appendPlainText(QStringLiteral("Done: %1 procedures run, %2 errors")
                                  .arg(res->procedures_run)
                                  .arg(res->errors));
    for (const auto& line : res->log) {
        logView_->appendPlainText(QString::fromStdString(line));
    }
    emit scriptExecuted(res->procedures_run, res->errors);
}

void XmlScriptDialog::onOpenFile() {
    const QString path = QFileDialog::getOpenFileName(
        this, QStringLiteral("Open XML Script"), QString(),
        QStringLiteral("StatStudio Script (*.sgs *.xml);;All Files (*.*)"));
    if (path.isEmpty()) return;
    std::ifstream ifs(path.toStdString(), std::ios::binary);
    if (!ifs) return;
    std::ostringstream oss;
    oss << ifs.rdbuf();
    editor_->setPlainText(QString::fromStdString(oss.str()));
}

void XmlScriptDialog::onSaveFile() {
    const QString path = QFileDialog::getSaveFileName(
        this, QStringLiteral("Save XML Script"), QString(),
        QStringLiteral("StatStudio Script (*.sgs *.xml);;All Files (*.*)"));
    if (path.isEmpty()) return;
    std::ofstream ofs(path.toStdString(), std::ios::binary);
    if (!ofs) return;
    const std::string text = editor_->toPlainText().toStdString();
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

// =============================================================================
//  ExpressionEvaluatorDialog
// =============================================================================
ExpressionEvaluatorDialog::ExpressionEvaluatorDialog(st::app::AppService& app, QWidget* parent)
    : QDialog(parent), app_(app) {
    setWindowTitle(QStringLiteral("Expression Evaluator"));
    resize(560, 340);

    auto* layout = new QVBoxLayout(this);
    auto* form = new QFormLayout();
    exprEdit_ = new QLineEdit(this);
    exprEdit_->setPlaceholderText(QStringLiteral("e.g. MEAN(Temperature) or LOG(MPG)"));
    colNameEdit_ = new QLineEdit(QStringLiteral("ExprResult"), this);
    form->addRow(QStringLiteral("Expression:"), exprEdit_);
    form->addRow(QStringLiteral("Save as column:"), colNameEdit_);
    layout->addLayout(form);

    auto* btns = new QHBoxLayout();
    auto* evalBtn = new QPushButton(QStringLiteral("Evaluate"), this);
    auto* saveBtn = new QPushButton(QStringLiteral("Save to DataBook"), this);
    btns->addWidget(evalBtn);
    btns->addWidget(saveBtn);
    btns->addStretch(1);
    layout->addLayout(btns);

    resultView_ = new QTextBrowser(this);
    layout->addWidget(resultView_, 1);

    connect(evalBtn, &QPushButton::clicked, this, &ExpressionEvaluatorDialog::onEvaluate);
    connect(saveBtn, &QPushButton::clicked, this, &ExpressionEvaluatorDialog::onSaveAsColumn);
}

void ExpressionEvaluatorDialog::onEvaluate() {
    auto res = app_.eval_expression(exprEdit_->text().trimmed().toStdString());
    if (!res) {
        resultView_->setHtml(QStringLiteral("<p style='color:#DC2626;'>Error: %1</p>")
                                 .arg(QString::fromStdString(res.error().message).toHtmlEscaped()));
        return;
    }
    if (res->is_scalar) {
        const QString val = res->is_text() ? QString::fromStdString(res->scalar_text)
                                           : QString::number(res->scalar_value, 'g', 10);
        resultView_->setHtml(QStringLiteral("<h3>Scalar Result</h3><p style='font-size:18px; color:#1E3A8A;'><b>%1</b></p>")
                                 .arg(val.toHtmlEscaped()));
    } else {
        QString preview;
        const std::size_t show = std::min<std::size_t>(res->size(), 12);
        for (std::size_t i = 0; i < show; ++i) {
            if (i > 0) preview += QStringLiteral(", ");
            preview += QString::fromStdString(res->column.as_string(i));
        }
        resultView_->setHtml(QStringLiteral("<h3>Column Result (%1 rows)</h3><p>%2%3</p>")
                                 .arg(res->size())
                                 .arg(preview.toHtmlEscaped(),
                                      res->size() > show ? QStringLiteral(", ...") : QString()));
    }
}

void ExpressionEvaluatorDialog::onSaveAsColumn() {
    auto res = app_.add_computed_column(colNameEdit_->text().trimmed().toStdString(),
                                        exprEdit_->text().trimmed().toStdString());
    if (!res) {
        QMessageBox::warning(this, QStringLiteral("Expression Error"),
                             QString::fromStdString(res.error().message));
        return;
    }
    emit columnCreated(app_.session().databook.active_sheet_index());
    resultView_->append(QStringLiteral("<p style='color:#16A34A;'>Saved column <b>%1</b> to active sheet.</p>")
                            .arg(QString::fromStdString(*res).toHtmlEscaped()));
}

// =============================================================================
//  PreferencesDialog
// =============================================================================
PreferencesDialog::PreferencesDialog(st::model::SystemPreferences& prefs, QWidget* parent)
    : QDialog(parent), prefs_(prefs) {
    setWindowTitle(QStringLiteral("Preferences"));
    resize(420, 320);

    auto* layout = new QVBoxLayout(this);
    auto* form = new QFormLayout();

    auto* sig = new QSpinBox(this); sig->setRange(2, 12); sig->setValue(prefs_.significant_digits);
    auto* conf = new QDoubleSpinBox(this); conf->setRange(50.0, 99.99); conf->setValue(prefs_.confidence_level);
    auto* alp = new QDoubleSpinBox(this); alp->setDecimals(4); alp->setRange(0.0001, 0.5); alp->setValue(prefs_.alpha);
    auto* mr = new QSpinBox(this); mr->setRange(10, 50000); mr->setValue(prefs_.max_table_rows);
    auto* gx = new QCheckBox(this); gx->setChecked(prefs_.graphics_profile.show_grid_x);
    auto* gy = new QCheckBox(this); gy->setChecked(prefs_.graphics_profile.show_grid_y);
    auto* leg = new QCheckBox(this); leg->setChecked(prefs_.graphics_profile.show_legend);
    auto* ff = new QLineEdit(QString::fromStdString(prefs_.graphics_profile.font_family), this);

    sigDigits_ = sig; confLevel_ = conf; alphaSpin_ = alp; maxRows_ = mr;
    showGridX_ = gx; showGridY_ = gy; showLegend_ = leg; fontFamily_ = ff;

    form->addRow(QStringLiteral("Significant digits:"), sig);
    form->addRow(QStringLiteral("Default confidence (%):"), conf);
    form->addRow(QStringLiteral("Default alpha:"), alp);
    form->addRow(QStringLiteral("Max table rows:"), mr);
    form->addRow(QStringLiteral("Font family:"), ff);
    form->addRow(QStringLiteral("Show X grid:"), gx);
    form->addRow(QStringLiteral("Show Y grid:"), gy);
    form->addRow(QStringLiteral("Show legend:"), leg);
    layout->addLayout(form);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(buttons, &QDialogButtonBox::accepted, this, &PreferencesDialog::onSave);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

void PreferencesDialog::onSave() {
    prefs_.significant_digits = qobject_cast<QSpinBox*>(sigDigits_)->value();
    prefs_.confidence_level = qobject_cast<QDoubleSpinBox*>(confLevel_)->value();
    prefs_.alpha = qobject_cast<QDoubleSpinBox*>(alphaSpin_)->value();
    prefs_.max_table_rows = qobject_cast<QSpinBox*>(maxRows_)->value();
    prefs_.graphics_profile.font_family = qobject_cast<QLineEdit*>(fontFamily_)->text().toStdString();
    prefs_.graphics_profile.show_grid_x = qobject_cast<QCheckBox*>(showGridX_)->isChecked();
    prefs_.graphics_profile.show_grid_y = qobject_cast<QCheckBox*>(showGridY_)->isChecked();
    prefs_.graphics_profile.show_legend = qobject_cast<QCheckBox*>(showLegend_)->isChecked();
    accept();
}

}  // namespace st::ui
