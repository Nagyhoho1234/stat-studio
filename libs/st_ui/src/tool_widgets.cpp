#include "st/ui/tool_widgets.hpp"

#include "st/ui/look.hpp"
#include "st/ui/plot_canvas_widget.hpp"
#include "st/ui/procedure_dialogs.hpp"
#include "st/ui/prompts.hpp"

#include <QAction>
#include <QCheckBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileInfo>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QProcess>
#include <QVersionNumber>
#include <QProcessEnvironment>
#include <QMenu>
#include <QScrollArea>
#include <QSaveFile>
#include <QSpinBox>
#include <QStandardPaths>
#include <QTimer>
#include <QToolBar>
#include <QToolButton>
#include <QVBoxLayout>

#include <algorithm>

namespace st::ui {

namespace {

// Writes all of `bytes` or reports why not; an existing file stays intact on failure.
bool write_file(QWidget* parent, const QString& path, const QByteArray& bytes) {
    QSaveFile f(path);
    if (f.open(QIODevice::WriteOnly) && f.write(bytes) == bytes.size() && f.commit()) return true;
    prompts().warn(parent, QStringLiteral("Save Error"),
                   QStringLiteral("%1 could not be written: %2").arg(path, f.errorString()));
    return false;
}

// Why `path` cannot be an interpreter, or empty.
[[nodiscard]] QString interpreterProblem(const QString& path) {
    if (QDir::isRelativePath(path)) return QStringLiteral("%1: the full path is needed.").arg(path);
    if (!QFileInfo(path).isFile()) return QStringLiteral("%1 does not exist.").arg(path);
    return {};
}

}  // namespace

// =============================================================================
//  StatReporterWidget
// =============================================================================
StatReporterWidget::StatReporterWidget(QWidget* parent) : QWidget(parent) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    auto* tb = new QToolBar(this);
    auto* expAct = tb->addAction(QStringLiteral("Export HTML"));
    auto* delAct = tb->addAction(QStringLiteral("Remove Entry..."));
    auto* clrAct = tb->addAction(QStringLiteral("Clear"));
    connect(expAct, &QAction::triggered, this, &StatReporterWidget::onExportHtml);
    connect(delAct, &QAction::triggered, this, &StatReporterWidget::onRemoveEntry);
    connect(clrAct, &QAction::triggered, this, &StatReporterWidget::onClear);
    makeKeyboardAccessible(*tb);
    root->addWidget(tb);

    view_ = new QTextBrowser(this);
    root->addWidget(view_, 1);
    showEntries();
}

void StatReporterWidget::showEntries() {
    view_->setHtml(entries_.empty()
        ? QStringLiteral("<p style='color:#64748B; padding:12px;'>"
                         "StatReporter is empty. Click <b>+ Reporter</b> in any AnalysisWindow to append sections.</p>")
        : combinedHtml());
}

void StatReporterWidget::appendEntry(const QString& title, const QString& html, const QString& procId) {
    entries_.push_back({title,
        QStringLiteral("<section style='margin:12px 0; padding:12px; border:1px solid #CBD5E1; border-radius:6px;'>"
                       "<div style='font-size:11px; color:#64748B;'>%1</div>"
                       "<h3 style='margin:2px 0 8px 0; color:#1E3A8A;'>%2</h3>%3</section>")
            .arg(procId.toHtmlEscaped(), title.toHtmlEscaped(), html)});
    showEntries();
}

void StatReporterWidget::clearAll() {
    entries_.clear();
    showEntries();
}

void StatReporterWidget::onClear() {
    if (entries_.empty() ||
        !prompts().confirm(this, QStringLiteral("Clear StatReporter"),
                           QStringLiteral("Remove all %1 entries? This cannot be undone.").arg(entries_.size()),
                           QStringLiteral("Clear"))) {
        return;
    }
    clearAll();
    emit cleared();
}

void StatReporterWidget::onRemoveEntry() {
    if (entries_.empty()) return;
    QStringList names;
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        names.push_back(QStringLiteral("%1. %2").arg(i + 1).arg(entries_[i].title));
    }
    const auto chosen = prompts().getItem(this, QStringLiteral("Remove Entry"), QStringLiteral("Entry:"), names);
    const auto index = chosen ? names.indexOf(*chosen) : qsizetype{-1};
    if (index < 0) return;
    entries_.erase(entries_.begin() + index);
    showEntries();
    emit entryRemoved(static_cast<int>(index));
}

QString StatReporterWidget::combinedHtml() const {
    QString body;
    for (const auto& e : entries_) body += e.html;
    return QStringLiteral("<html><head><meta charset='utf-8'></head>"
                          "<body style='font-family:Segoe UI, sans-serif; color:#0F172A; padding:10px;'>"
                          "<h1>StatStudio Report</h1>") + body + QStringLiteral("</body></html>");
}

void StatReporterWidget::onExportHtml() {
    const QString path = withExtension(
        prompts().saveFile(this, QStringLiteral("Export StatReporter HTML"),
                           QStringLiteral("HTML Files (*.html);;All Files (*.*)")),
        QStringLiteral(".html"));
    if (!path.isEmpty()) (void)write_file(this, path, combinedHtml().toUtf8());
}

// =============================================================================
//  CardGridWidget
// =============================================================================
CardGridWidget::CardGridWidget(const QString& name, QWidget* parent) : QWidget(parent), name_(name) {
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    auto* tb = new QToolBar(this);
    auto* clr = tb->addAction(QStringLiteral("Clear %1").arg(name));
    connect(clr, &QAction::triggered, this, &CardGridWidget::onClear);
    makeKeyboardAccessible(*tb);
    root->addWidget(tb);

    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    container_ = new QWidget(scroll);
    grid_ = new QGridLayout(container_);
    grid_->setSpacing(10);
    scroll->setWidget(container_);
    root->addWidget(scroll, 1);
}

void CardGridWidget::addCardFrame(QFrame* card, QHBoxLayout* header) {
    auto* remove = new QToolButton(card);
    remove->setText(QStringLiteral("\u00D7"));
    remove->setToolTip(QStringLiteral("Remove from %1").arg(name_));
    header->addWidget(remove);
    connect(remove, &QToolButton::clicked, this, [this, card]() {
        const auto it = std::find(cards_.begin(), cards_.end(), card);
        if (it == cards_.end()) return;
        const int index = static_cast<int>(it - cards_.begin());
        cards_.erase(it);
        card->hide();
        card->deleteLater();
        arrange();
        emit cardRemoved(index);
    });
    cards_.push_back(card);
    arrange();
}

void CardGridWidget::arrange() {
    while (QLayoutItem* item = grid_->takeAt(0)) delete item;
    for (std::size_t i = 0; i < cards_.size(); ++i) {
        grid_->addWidget(cards_[i], static_cast<int>(i / 2), static_cast<int>(i % 2));
    }
}

void CardGridWidget::clearAll() {
    for (auto* card : cards_) {
        card->hide();
        card->deleteLater();
    }
    cards_.clear();
    arrange();
}

void CardGridWidget::onClear() {
    if (cards_.empty() ||
        !prompts().confirm(this, QStringLiteral("Clear %1").arg(name_),
                           QStringLiteral("Remove all %1 items? This cannot be undone.").arg(cards_.size()),
                           QStringLiteral("Clear"))) {
        return;
    }
    clearAll();
    emit cleared();
}

void CardGridWidget::setGraphicsProfile(const st::model::GraphicsProfile& profile) {
    for (auto* card : cards_) {
        for (auto* canvas : card->findChildren<PlotCanvasWidget*>()) canvas->setGraphicsProfile(profile);
    }
}

// =============================================================================
//  StatGalleryWidget
// =============================================================================
StatGalleryWidget::StatGalleryWidget(QWidget* parent) : CardGridWidget(QStringLiteral("Gallery"), parent) {}

void StatGalleryWidget::addPlot(const QString& title, const st::engine::PlotSpec& spec,
                                const st::model::GraphicsProfile& profile) {
    auto* frame = new QFrame(container_);
    frame->setFrameShape(QFrame::StyledPanel);
    frame->setStyleSheet(QStringLiteral("background:#FFFFFF; border:1px solid #CBD5E1; border-radius:6px;"));
    auto* v = new QVBoxLayout(frame);
    auto* top = new QHBoxLayout();
    auto* lbl = new QLabel(title, frame);
    lbl->setTextFormat(Qt::PlainText);
    lbl->setStyleSheet(QStringLiteral("font-weight:600; color:#1E293B; border:none;"));
    top->addWidget(lbl, 1);
    v->addLayout(top);
    auto* canvas = new PlotCanvasWidget(frame);
    canvas->setMinimumSize(320, 240);
    canvas->setGraphicsProfile(profile);
    canvas->setPlotSpec(spec);
    v->addWidget(canvas, 1);
    addCardFrame(frame, top);
}

// =============================================================================
//  DashboardWidget
// =============================================================================
DashboardWidget::DashboardWidget(QWidget* parent) : CardGridWidget(QStringLiteral("Dashboard"), parent) {}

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
    tLbl->setTextFormat(Qt::PlainText);
    tLbl->setStyleSheet(QStringLiteral("font-weight:600; color:#0F172A; border:none;"));
    auto* statusLbl = new QLabel(badge, card);
    statusLbl->setStyleSheet(QStringLiteral("background:%1; color:%2; padding:2px 8px; border-radius:10px; font-size:10px; font-weight:700; border:none;")
                                 .arg(pillBg, pillFg));
    top->addWidget(tLbl, 1);
    top->addWidget(statusLbl);
    v->addLayout(top);

    if (!summary.isEmpty()) {
        auto* sLbl = new QLabel(summary.left(200), card);
        sLbl->setTextFormat(Qt::PlainText);
        sLbl->setWordWrap(true);
        sLbl->setStyleSheet(QStringLiteral("color:#475569; font-size:11px; border:none;"));
        v->addWidget(sLbl);
    }

    if (!spec.series.empty() || !spec.matrix.empty() || !spec.shapes.empty()) {
        auto* canvas = new PlotCanvasWidget(card);
        canvas->setMinimumSize(280, 190);
        canvas->setGraphicsProfile(profile);
        canvas->setPlotSpec(spec);
        v->addWidget(canvas, 1);
    }

    addCardFrame(card, top);
}

// =============================================================================
//  StatWizardDialog
// =============================================================================
StatWizardDialog::StatWizardDialog(const st::engine::ProcedureRegistry& registry, QWidget* parent)
    : QDialog(parent), registry_(registry) {
    setWindowTitle(QStringLiteral("StatWizard — Find a Statistical Procedure"));
    resizeToFit(*this, {720, 480});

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
    runButton_ = buttons->addButton(QStringLiteral("Run Procedure"), QDialogButtonBox::AcceptRole);
    buttons->addButton(QDialogButtonBox::Cancel);
    connect(runButton_, &QPushButton::clicked, this, &StatWizardDialog::onAcceptSelected);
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

    for (const auto& m : registry_.list_all()) {
        QStringList words{QString::fromStdString(m.id), QString::fromStdString(m.display_name),
                          QString::fromStdString(m.category), QString::fromStdString(m.menu_path),
                          QString::fromStdString(m.summary)};
        for (const auto& t : m.tags) words.push_back(QString::fromStdString(t));
        for (const auto& a : m.aliases) words.push_back(QString::fromStdString(a));
        entries_.push_back({m.id,
                            QStringLiteral("[%1] %2 — %3").arg(words[2], words[0], words[1]),
                            words.join(QLatin1Char('\n'))});
    }
    refreshList(QString());
}

void StatWizardDialog::refreshList(const QString& filter) {
    list_->clear();
    // Every word must occur somewhere; exact IDs come first.
    const QStringList words = filter.simplified().split(QLatin1Char(' '), Qt::SkipEmptyParts);
    for (const auto& e : entries_) {
        if (!std::all_of(words.begin(), words.end(), [&](const QString& w) {
                return e.searchText.contains(w, Qt::CaseInsensitive);
            })) {
            continue;
        }
        const QString id = QString::fromStdString(e.id);
        auto* li = new QListWidgetItem(e.label);
        li->setData(Qt::UserRole, id);
        const bool exact = id.compare(filter.trimmed(), Qt::CaseInsensitive) == 0;
        list_->insertItem(exact ? 0 : list_->count(), li);
    }
    runButton_->setEnabled(list_->count() > 0);
    if (list_->count() > 0) {
        list_->setCurrentRow(0);
    } else {
        detail_->setHtml(QStringLiteral("<p>No matches for <b>%1</b>.</p>").arg(filter.trimmed().toHtmlEscaped()));
    }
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
    resizeToFit(*this, {740, 560});

    auto* layout = new QVBoxLayout(this);
    auto* tb = new QHBoxLayout();
    auto* openBtn = new QPushButton(QStringLiteral("Open .sgs"), this);
    auto* saveBtn = new QPushButton(QStringLiteral("Save .sgs"), this);
    auto* serBtn = new QPushButton(QStringLiteral("Serialize Session"), this);
    runButton_ = new QPushButton(QStringLiteral("Run Script"), this);
    runButton_->setDefault(true);
    tb->addWidget(openBtn);
    tb->addWidget(saveBtn);
    tb->addWidget(serBtn);
    tb->addStretch(1);
    tb->addWidget(runButton_);
    layout->addLayout(tb);

    editor_ = new QPlainTextEdit(this);
    leaveWithCtrlTab(*editor_);
    editor_->setToolTip(QStringLiteral("Ctrl+Tab leaves this field."));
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
    connect(runButton_, &QPushButton::clicked, this, &XmlScriptDialog::onRunScript);
}

void XmlScriptDialog::onSerializeSession() {
    editor_->setPlainText(QString::fromStdString(app_.serialize_xml(true, true)));
}

void XmlScriptDialog::onRunScript() {
    runButton_->setEnabled(false);
    logView_->setPlainText(QStringLiteral("Running..."));
    execute(editor_->toPlainText().toStdString(), false);
}

void XmlScriptDialog::execute(const std::string& xml, bool useApprovals) {
    auto run = app_.prepare_script();
    run->use_approvals = useApprovals;
    Job::start(
        this, QStringLiteral("XML Script"),
        [run, registry = app_.registry(), xml](st::core::JobContext& job) {
            st::app::AppService::execute_script(*run, registry, xml, job);
        },
        [this, run, xml, useApprovals]() {
            // The first run leaves Python and R code out and so shows what there is.
            // After a yes the script starts again; nothing was stored until then.
            if (!useApprovals && run->result && !app_.external_code().policy.allowed) {
                const auto code = app_.external_code_in(*run);
                if (!code.empty() && confirmExternalCode(this, app_, code)) {
                    execute(xml, true);
                    return;
                }
            }
            finish(run);
        });
}

void XmlScriptDialog::finish(const std::shared_ptr<st::app::ScriptRun>& run) {
    runButton_->setEnabled(true);
    logView_->clear();
    const auto committed = app_.commit_script(*run);
    const auto& res = run->result;
    if (!res || !committed) {
        logView_->appendPlainText(QStringLiteral("ERROR: %1").arg(
            QString::fromStdString(res ? committed.error().message : res.error().message)));
        emit scriptExecuted(0, 1);
        return;
    }
    logView_->appendPlainText(QStringLiteral("Done: %1 procedures run, %2 errors, %3 warnings")
                                  .arg(res->procedures_run).arg(res->errors).arg(res->warnings));
    for (const auto& line : res->log) logView_->appendPlainText(QString::fromStdString(line));
    emit scriptExecuted(res->procedures_run, res->errors);
    emit scriptCommitted(run);
}

bool XmlScriptDialog::loadFile(const QString& path) {
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) {
        prompts().warn(this, QStringLiteral("Open Error"),
                       QStringLiteral("%1 could not be read: %2").arg(path, f.errorString()));
        return false;
    }
    editor_->setPlainText(QString::fromUtf8(f.readAll()));
    return true;
}

void XmlScriptDialog::onOpenFile() {
    const QString path = prompts().openFile(this, QStringLiteral("Open XML Script"),
                                            QStringLiteral("StatStudio Script (*.sgs *.xml);;All Files (*.*)"));
    if (!path.isEmpty()) (void)loadFile(path);
}

void XmlScriptDialog::onSaveFile() {
    const QString path = withExtension(
        prompts().saveFile(this, QStringLiteral("Save XML Script"),
                           QStringLiteral("StatStudio Script (*.sgs *.xml);;All Files (*.*)")),
        QStringLiteral(".sgs"));
    if (!path.isEmpty()) (void)write_file(this, path, editor_->toPlainText().toUtf8());
}

// =============================================================================
//  ExpressionEvaluatorDialog
// =============================================================================
ExpressionEvaluatorDialog::ExpressionEvaluatorDialog(st::app::AppService& app, QWidget* parent)
    : QDialog(parent), app_(app) {
    setWindowTitle(QStringLiteral("Expression Evaluator"));
    resizeToFit(*this, {560, 340});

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
    const std::string name = colNameEdit_->text().trimmed().toStdString();
    if (!name.empty() && app_.session().databook.active_sheet().column_index(name) &&
        !prompts().confirm(this, QStringLiteral("Replace Column"),
                           QStringLiteral("Column '%1' exists. Replace its values?").arg(QString::fromStdString(name)),
                           QStringLiteral("Replace"))) {
        return;
    }
    auto res = app_.add_computed_column(name, exprEdit_->text().trimmed().toStdString());
    if (!res) {
        prompts().warn(this, QStringLiteral("Expression Error"), QString::fromStdString(res.error().message));
        return;
    }
    emit columnCreated(app_.session().databook.active_sheet_index());
    resultView_->append(QStringLiteral("<p style='color:#16A34A;'>Saved column <b>%1</b> to active sheet.</p>")
                            .arg(QString::fromStdString(*res).toHtmlEscaped()));
}

// =============================================================================
//  PreferencesDialog
// =============================================================================
QStringList installedRscripts() {
    std::vector<std::pair<QVersionNumber, QString>> found;
    const auto env = QProcessEnvironment::systemEnvironment();
    for (const QString& root : {env.value(QStringLiteral("ProgramFiles")) + QStringLiteral("/R"),
                                env.value(QStringLiteral("LOCALAPPDATA")) + QStringLiteral("/Programs/R")}) {
        if (!QDir::isAbsolutePath(root)) continue;
        for (const auto& dir : QDir(root).entryInfoList({QStringLiteral("R-*")}, QDir::Dirs)) {
            const QString exe = dir.filePath() + QStringLiteral("/bin/Rscript.exe");
            if (QFileInfo(exe).isFile()) {
                found.emplace_back(QVersionNumber::fromString(dir.fileName().mid(2)), QDir::toNativeSeparators(exe));
            }
        }
    }
    std::stable_sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    QStringList out;
    for (const auto& [version, path] : found) if (!out.contains(path)) out << path;
    return out;
}

PreferencesDialog::PreferencesDialog(st::model::SystemPreferences& prefs, QWidget* parent,
                                     st::engine::ExternalCodePolicy* code)
    : QDialog(parent), prefs_(prefs), code_(code) {
    setWindowTitle(QStringLiteral("Preferences"));
    resizeToFit(*this, {640, 320});

    auto* layout = new QVBoxLayout(this);
    auto* form = new QFormLayout();

    auto* sig = new QSpinBox(this); sig->setRange(2, 12); sig->setValue(prefs_.significant_digits);
    auto* conf = new QDoubleSpinBox(this); conf->setRange(50.0, 99.99); conf->setValue(prefs_.confidence_level);
    auto* mr = new QSpinBox(this); mr->setRange(10, 50000); mr->setValue(prefs_.max_table_rows);
    auto* gx = new QCheckBox(this); gx->setChecked(prefs_.graphics_profile.show_grid_x);
    auto* gy = new QCheckBox(this); gy->setChecked(prefs_.graphics_profile.show_grid_y);
    auto* leg = new QCheckBox(this); leg->setChecked(prefs_.graphics_profile.show_legend);
    auto* ff = new QLineEdit(QString::fromStdString(prefs_.graphics_profile.font_family), this);

    sigDigits_ = sig; confLevel_ = conf; maxRows_ = mr;
    showGridX_ = gx; showGridY_ = gy; showLegend_ = leg; fontFamily_ = ff;

    form->addRow(QStringLiteral("Significant digits:"), sig);
    form->addRow(QStringLiteral("Default confidence (%):"), conf);
    form->addRow(QStringLiteral("Max table rows:"), mr);
    seed_ = new QLineEdit(QString::number(prefs_.random_seed), this);
    seed_->setObjectName(QStringLiteral("randomSeed"));
    seed_->setToolTip(QStringLiteral("Whole number. 0 draws new random numbers each time, any other value "
                                     "makes results repeatable."));
    form->addRow(QStringLiteral("Random seed (0 = new each time):"), seed_);
    form->addRow(QStringLiteral("Font family:"), ff);
    form->addRow(QStringLiteral("Show X grid:"), gx);
    form->addRow(QStringLiteral("Show Y grid:"), gy);
    form->addRow(QStringLiteral("Show legend:"), leg);
    if (code_) addExternalCode(form);
    layout->addLayout(form);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(buttons, &QDialogButtonBox::accepted, this, &PreferencesDialog::onSave);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons);
}

void PreferencesDialog::addExternalCode(QFormLayout* form) {
    auto pathRow = [&](const QString& label, const std::string& value, const QString& name, const QString& program) {
        auto* row = new QHBoxLayout();
        auto* edit = new QLineEdit(QString::fromStdString(value), this);
        edit->setObjectName(name);
        edit->setPlaceholderText(QStringLiteral("found automatically"));
        auto* browse = new QPushButton(QStringLiteral("Browse..."), this);
        auto* test = new QPushButton(QStringLiteral("Test"), this);
        test->setObjectName(name + QStringLiteral("Test"));
        browse->setAutoDefault(false);
        test->setAutoDefault(false);
        connect(browse, &QPushButton::clicked, this, [this, edit]() {
            const QString path = prompts().openFile(this, QStringLiteral("Choose Interpreter"),
#ifdef _WIN32
                                                    QStringLiteral("Programs (*.exe)"));
#else
                                                    QStringLiteral("All Files (*)"));
#endif
            if (!path.isEmpty()) edit->setText(QDir::toNativeSeparators(path));
        });
        connect(test, &QPushButton::clicked, this,
                [this, edit, program]() { testInterpreter(edit->text().trimmed(), program); });
        row->addWidget(edit, 1);
        if (name == QStringLiteral("rPath")) {
            if (const auto versions = installedRscripts(); !versions.isEmpty()) {
                auto* pick = new QPushButton(QStringLiteral("Installed"), this);
                pick->setObjectName(QStringLiteral("rInstalled"));
                pick->setAutoDefault(false);
                pick->setToolTip(QStringLiteral("R versions found on this computer. Packages belong to one version."));
                auto* menu = new QMenu(pick);
                for (const auto& path : versions) {
                    connect(menu->addAction(literalLabel(path)), &QAction::triggered, edit,
                            [edit, path]() { edit->setText(path); });
                }
                pick->setMenu(menu);
                row->addWidget(pick);
            }
        }
        row->addWidget(browse);
        row->addWidget(test);
        form->addRow(label, row);
        return edit;
    };
    pythonPath_ = pathRow(QStringLiteral("Python program:"), code_->python_path, QStringLiteral("pythonPath"),
                          QStringLiteral("python"));
    rPath_ = pathRow(QStringLiteral("Rscript program:"), code_->r_path, QStringLiteral("rPath"),
                     QStringLiteral("Rscript"));
    scriptTimeout_ = new QSpinBox(this);
    scriptTimeout_->setObjectName(QStringLiteral("scriptTimeout"));
    scriptTimeout_->setRange(1, 86400);
    scriptTimeout_->setSuffix(QStringLiteral(" s"));
    scriptTimeout_->setValue(code_->timeout_seconds);
    form->addRow(QStringLiteral("Stop scripts after:"), scriptTimeout_);
    testResult_ = new QLabel(this);
    testResult_->setObjectName(QStringLiteral("testResult"));
    testResult_->setTextFormat(Qt::PlainText);
    testResult_->setWordWrap(true);
    form->addRow(testResult_);
}

void PreferencesDialog::testInterpreter(const QString& path, const QString& program) {
    delete testProcess_;
    QString exe = path;
    if (exe.isEmpty()) {
        // The Microsoft Store entries only open the store.
        QStringList folders = qEnvironmentVariable("PATH").split(QDir::listSeparator(), Qt::SkipEmptyParts);
        folders.removeIf([](const QString& f) {
            return QDir::isRelativePath(f) || f.contains(QStringLiteral("WindowsApps"), Qt::CaseInsensitive);
        });
        if (!folders.isEmpty()) exe = QStandardPaths::findExecutable(program, folders);
        if (exe.isEmpty()) {
            testResult_->setText(QStringLiteral("%1 is not on the PATH. Choose the program above.").arg(program));
            return;
        }
    } else if (const QString problem = interpreterProblem(exe); !problem.isEmpty()) {
        testResult_->setText(problem);
        return;
    }
    testResult_->setText(QStringLiteral("Starting %1...").arg(QDir::toNativeSeparators(exe)));
    testProcess_ = new QProcess(this);
    auto* p = testProcess_.data();
    p->setProcessChannelMode(QProcess::MergedChannels);
    p->setStandardInputFile(QProcess::nullDevice());
#ifdef _WIN32
    p->setCreateProcessArgumentsModifier([](QProcess::CreateProcessArguments* a) {
        a->flags |= 0x08000000;  // CREATE_NO_WINDOW
    });
#endif
    connect(p, &QProcess::errorOccurred, this, [this, p, exe](QProcess::ProcessError e) {
        if (e != QProcess::FailedToStart) return;
        testResult_->setText(QStringLiteral("%1 could not be started: %2").arg(QDir::toNativeSeparators(exe), p->errorString()));
    });
    connect(p, &QProcess::finished, this, [this, p, exe](int code, QProcess::ExitStatus status) {
        const QString said = QString::fromUtf8(p->read(500)).trimmed();
        testResult_->setText(status == QProcess::NormalExit && code == 0
            ? QStringLiteral("Works: %1 (%2)").arg(said, QDir::toNativeSeparators(exe))
            : QStringLiteral("%1 does not answer to --version. %2").arg(QDir::toNativeSeparators(exe), said));
    });
    QTimer::singleShot(10000, p, [p]() { p->kill(); });
    p->start(exe, {QStringLiteral("--version")});
}

void PreferencesDialog::onSave() {
    bool seedOk = false;
    const auto seed = seed_->text().trimmed().toULongLong(&seedOk);
    if (!seedOk) {
        prompts().warn(this, QStringLiteral("Preferences"),
                       QStringLiteral("The random seed must be a whole number, 0 or larger."));
        return;
    }
    if (code_) {
        for (const auto* edit : {pythonPath_, rPath_}) {
            const QString path = edit->text().trimmed();
            const QString problem = path.isEmpty() ? QString() : interpreterProblem(path);
            if (!problem.isEmpty()) {
                testResult_->setText(problem);
                return;
            }
        }
        code_->python_path = pythonPath_->text().trimmed().toStdString();
        code_->r_path = rPath_->text().trimmed().toStdString();
        code_->timeout_seconds = scriptTimeout_->value();
    }
    prefs_.random_seed = seed;
    prefs_.significant_digits = qobject_cast<QSpinBox*>(sigDigits_)->value();
    prefs_.confidence_level = qobject_cast<QDoubleSpinBox*>(confLevel_)->value();
    prefs_.max_table_rows = qobject_cast<QSpinBox*>(maxRows_)->value();
    prefs_.graphics_profile.font_family = qobject_cast<QLineEdit*>(fontFamily_)->text().toStdString();
    prefs_.graphics_profile.show_grid_x = qobject_cast<QCheckBox*>(showGridX_)->isChecked();
    prefs_.graphics_profile.show_grid_y = qobject_cast<QCheckBox*>(showGridY_)->isChecked();
    prefs_.graphics_profile.show_legend = qobject_cast<QCheckBox*>(showLegend_)->isChecked();
    accept();
}

}  // namespace st::ui
