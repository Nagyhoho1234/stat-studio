// =============================================================================
//  tests/ui/test_workflows.cpp — What the user does: run, edit, save, reopen.
//  Offscreen; every dialog is answered by the Script below, none ever waits.
// =============================================================================

#include "st/ui/analysis_window.hpp"
#include "st/ui/job_runner.hpp"
#include "st/ui/main_window.hpp"
#include "st/ui/procedure_dialogs.hpp"
#include "st/ui/prompts.hpp"

#include <QApplication>
#include <QBuffer>
#include <QCheckBox>
#include <QClipboard>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDir>
#include <QFile>
#include <QImage>
#include <QLabel>
#include <QMenu>
#include <QMenuBar>
#include <QPlainTextEdit>
#include <QSettings>
#include <QSignalSpy>
#include <QTableWidget>
#include <QTemporaryDir>
#include <QTest>
#include <QToolButton>
#include <QUrl>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <thread>

using st::app::AppService;
using st::engine::OptionKind;
using st::engine::OptionSpec;
using st::model::Column;
using st::model::ColumnType;
using st::model::Datasheet;
using namespace st::ui;

namespace {

// Answers for the dialogs, and a record of what was shown.
struct Script {
    QStringList warnings;
    QStringList questions;
    int choice{0};
    QString openPath, savePath;
    QStringList texts, items;                  // consumed front to back
    std::function<int(QDialog&)> exec = [](QDialog&) { return int(QDialog::Rejected); };

    Script() {
        auto& p = prompts();
        p.warn = [this](QWidget*, const QString&, const QString& t) { warnings << t; };
        p.info = [](QWidget*, const QString&, const QString&) {};
        p.choose = [this](QWidget*, const QString&, const QString& t, const QStringList&) {
            questions << t;
            return choice;
        };
        p.openFile = [this](QWidget*, const QString&, const QString&) { return openPath; };
        p.saveFile = [this](QWidget*, const QString&, const QString&) { return savePath; };
        p.openDir = [this](QWidget*, const QString&) { return openPath; };
        p.getText = [this](QWidget*, const QString&, const QString&, const QString&) -> std::optional<QString> {
            if (texts.isEmpty()) return std::nullopt;
            return texts.takeFirst();
        };
        p.getItem = [this](QWidget*, const QString&, const QString&, const QStringList& all) -> std::optional<QString> {
            if (items.isEmpty()) return std::nullopt;
            const QString want = items.takeFirst();
            for (const auto& i : all) if (i.contains(want)) return i;
            return std::nullopt;
        };
        p.exec = [this](QDialog& d) { return exec(d); };
    }
    ~Script() { prompts() = defaultPrompts(); }
    Script(const Script&) = delete;
    Script& operator=(const Script&) = delete;
};

void put(AppService& app, std::size_t sheet, std::vector<Column> cols) {
    QVERIFY(app.apply_sheet_edit(sheet, "Fill", [&](Datasheet& s) { s.columns = std::move(cols); }));
}

const Datasheet& sheet(const AppService& app, std::size_t i = 0) { return app.session().databook.sheet(i); }

[[nodiscard]] OptionSpec option(const char* key, OptionKind kind, nlohmann::json def) {
    OptionSpec o;
    o.key = key;
    o.label = key;
    o.kind = kind;
    o.default_value = std::move(def);
    return o;
}

// Fills the input dialog and presses OK.
[[nodiscard]] int fill(QDialog& d, const std::map<QString, QString>& values) {
    for (const auto& [key, text] : values) d.findChild<QLineEdit*>(key)->setText(text);
    d.accept();
    return d.result();
}

// Stands in for PYTHON_EXEC: counts what it was allowed to run.
class FakeExec final : public st::engine::IProcedure {
public:
    st::engine::ProcedureMetadata metadata() const override {
        st::engine::ProcedureMetadata m;
        m.id = "PYTHON_EXEC";
        m.display_name = "Execute Script";
        m.tags = {"side-effects"};
        return m;
    }
    std::vector<st::engine::InputFieldSpec> inputs() const override { return {}; }
    std::vector<OptionSpec> options() const override { return {option("script", OptionKind::String, "")}; }
    std::vector<st::engine::OutputPaneSpec> outputs() const override { return {}; }
    st::core::Result<st::engine::ProcedureOutput> run(const st::model::DataBook&,
                                                      const st::engine::ProcedureRequest& req,
                                                      st::core::JobContext&) const override {
        ++calls;
        if (req.external_code.allowed) ++executed;
        return st::engine::ProcedureOutput{};
    }
    mutable std::atomic<int> executed{0};
    mutable std::atomic<int> calls{0};
};

[[nodiscard]] AnalysisWindow* launchOneVar(MainWindow& win, Script& script, const QString& column) {
    script.exec = [column](QDialog& d) { return fill(d, {{QStringLiteral("Data"), column}}); };
    QSignalSpy opened(&win, &MainWindow::analysisOpened);
    win.launchProcedure("ONEVAR");
    if (opened.isEmpty()) (void)opened.wait(20000);
    return win.analysisWindows().empty() ? nullptr : win.analysisWindows().back();
}

[[nodiscard]] bool rerunAndWait(AnalysisWindow* aw, const std::function<void()>& start) {
    QSignalSpy spy(aw, &AnalysisWindow::rerunFinished);
    start();
    if (spy.isEmpty() && !spy.wait(20000)) return false;
    return spy.front().front().toBool();
}

}  // namespace

class WorkflowTests : public QObject {
    Q_OBJECT
private slots:
    void init() { QCoreApplication::setOrganizationName(QString()); }

    void jobDeliversOnUiThread();
    void jobIsDroppedWithItsOwner();
    void jobShowsProgressAndCancels();

    void inputDialogRequiresFields();
    void inputDialogQuotesAndTypes();
    void requiredOptionIsAskedFor();
    void optionsKeepPrecisionAndDefaults();
    void untouchedOptionsOfEveryProcedure();
    void optionsAreValidated();
    void saveDialogChecksNames();

    void launchRecordsAnalysis();
    void failedLaunchKeepsEntries();
    void rerunUpdatesSession();
    void noOutputsMeansNone();
    void staleResultsAreMarked();
    void saveOffersEveryColumn();
    void longTablesAreCutWithNote();
    void warningsAreShown();
    void plotExport();

    void cellEditing();
    void columnsAndRows();
    void sortBothWays();
    void clipboard();
    void importOptions();
    void importAsksAndUndoes();

    void unsavedChangesPrompt();
    void projectRoundTrip();
    void unavailableAnalysisStaysInProject();
    void selfTestLeavesSessionAlone();
    void scriptsNeedConsent();
    void reloadedScriptsDoNotRun();
    void reloadedExportsDoNotWrite();
    void realScriptRunsAfterConsent();
    void imagesAreShownSafely();
    void xmlScriptsDoNotRunCode();
    void interpreterPreferences();
    void installedInterpreters();
    void clearedPanelsAreCleared();
    void scriptOpensWindows();
    void scriptFileErrorsAreShown();
    void wizardSearch();
    void ampersandsInMenus();
    void settingsPersist();
    void recovery();
};

// ---- Background jobs ----------------------------------------------------------

void WorkflowTests::jobDeliversOnUiThread() {
    QWidget owner;
    bool done = false;
    auto worker = std::make_shared<std::thread::id>();
    std::thread::id finisher;
    Job::start(&owner, QStringLiteral("t"), [worker](st::core::JobContext&) { *worker = std::this_thread::get_id(); },
               [&]() { done = true; finisher = std::this_thread::get_id(); });
    QVERIFY(!done);
    QTRY_VERIFY(done);
    QVERIFY(finisher == std::this_thread::get_id());
    QVERIFY(*worker != std::this_thread::get_id());
}

void WorkflowTests::jobIsDroppedWithItsOwner() {
    auto cancelled = std::make_shared<std::atomic<bool>>(false);
    bool done = false;
    auto* owner = new QWidget;
    Job::start(owner, QStringLiteral("t"), [cancelled](st::core::JobContext& job) {
        while (!job.is_cancelled()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        cancelled->store(true);
    }, [&]() { done = true; });
    QTest::qWait(50);
    delete owner;
    QVERIFY(Job::waitForAll(5000));
    QVERIFY(cancelled->load());
    QTest::qWait(60);
    QVERIFY(!done);
}

void WorkflowTests::jobShowsProgressAndCancels() {
    QWidget owner;
    owner.show();
    bool done = false;
    Job::start(&owner, QStringLiteral("t"), [](st::core::JobContext& job) {
        job.report_progress(0.4, "halfway");
        while (!job.is_cancelled()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }, [&]() { done = true; });
    QTRY_VERIFY(owner.findChild<QDialog*>() != nullptr);
    auto* dlg = owner.findChild<QDialog*>();
    QTRY_COMPARE(dlg->findChild<QLabel*>()->text(), QStringLiteral("halfway"));
    dlg->findChild<QPushButton*>()->click();
    QTRY_VERIFY(done);
    QVERIFY(owner.findChild<QDialog*>() == nullptr);
}

// ---- Dialogs --------------------------------------------------------------------

void WorkflowTests::inputDialogRequiresFields() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("a", {1, 2})});
    const auto proc = app.registry().find("ONEVAR");
    ProcedureInputDialog dlg(proc->metadata(), proc->inputs(), app.session().databook, {});
    dlg.show();
    dlg.accept();
    QVERIFY(dlg.isVisible());
    QVERIFY(dlg.findChild<QLabel*>(QStringLiteral("errorLabel"))->isVisible());
    dlg.findChild<QLineEdit*>(QStringLiteral("Data"))->setText(QStringLiteral("a"));
    dlg.accept();
    QCOMPARE(dlg.result(), int(QDialog::Accepted));
}

void WorkflowTests::inputDialogQuotesAndTypes() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("a,b", {1, 2}), Column::make_text("t", {"x", "y"})});
    put(app, 1, {Column::make_numeric("other", {1, 2})});
    app.session().databook.set_active_sheet(0);
    const std::vector<st::engine::InputFieldSpec> fields{
        {"List", "List", st::engine::InputKind::AnyColumnList, true, {}, {}}};
    ProcedureInputDialog dlg({}, fields, app.session().databook, {});
    auto* list = dlg.findChild<QListWidget*>();
    QCOMPARE(list->count(), 3);
    QVERIFY(list->item(0)->text().contains(QStringLiteral("numeric")));
    QVERIFY(list->item(1)->text().contains(QStringLiteral("text")));
    QCOMPARE(list->item(2)->data(Qt::UserRole).toString(), QStringLiteral("B.other"));
    emit list->itemDoubleClicked(list->item(0));
    list->setCurrentRow(1);
    emit list->itemDoubleClicked(list->item(1));
    const auto value = dlg.selectedInputs().at("List");
    QCOMPARE(value, std::string("\"a,b\", t"));
    QCOMPARE(st::engine::split_column_list(value), (std::vector<std::string>{"a,b", "t"}));
}

void WorkflowTests::requiredOptionIsAskedFor() {
    Script script;
    auto limit = option("usl", OptionKind::Double, nullptr);
    limit.required = true;
    st::model::DataBook book;
    ProcedureInputDialog dlg({}, {}, book, {}, nullptr, {limit});
    dlg.show();
    int asked = 0;
    script.exec = [&](QDialog& d) {
        ++asked;
        d.show();
        d.accept();                       // still empty: refused
        if (!d.isVisible()) return int(QDialog::Accepted);
        d.reject();
        return int(QDialog::Rejected);
    };
    dlg.accept();
    QCOMPARE(asked, 1);
    QVERIFY(dlg.isVisible());

    script.exec = [&](QDialog& d) { return fill(d, {{QStringLiteral("usl"), QStringLiteral("12.5")}}); };
    dlg.accept();
    QCOMPARE(dlg.result(), int(QDialog::Accepted));
    QCOMPARE(dlg.options().at("usl").get<double>(), 12.5);
}

void WorkflowTests::optionsKeepPrecisionAndDefaults() {
    const std::vector<OptionSpec> specs{
        option("tol", OptionKind::Double, 1e-8), option("limit", OptionKind::Double, nullptr),
        option("n", OptionKind::Int, 5), option("flag", OptionKind::Bool, true),
        option("tri", OptionKind::Bool, nullptr), option("name", OptionKind::String, "x")};
    // Nothing changed, nothing reported.
    ProcedureOptionsDialog untouched({}, specs, nlohmann::json::object());
    QVERIFY(untouched.optionsJson().empty());
    QCOMPARE(untouched.findChild<QLineEdit*>(QStringLiteral("tol"))->text(), QStringLiteral("1e-08"));

    // Values come back exactly; a key in another case and an unknown one survive.
    const nlohmann::json given{{"TOL", 1.23456789e-7}, {"limit", 0.1}, {"tri", false}, {"n", 7}, {"extra", "keep"}};
    ProcedureOptionsDialog dlg({}, specs, given);
    const auto out = dlg.optionsJson();
    QVERIFY((out == nlohmann::json{{"tol", 1.23456789e-7}, {"limit", 0.1}, {"tri", false}, {"n", 7}, {"extra", "keep"}}));

    // Clearing a field makes it unset again.
    dlg.findChild<QLineEdit*>(QStringLiteral("limit"))->clear();
    QVERIFY(!dlg.optionsJson().contains("limit"));
    dlg.resetToDefaults();
    QVERIFY((dlg.optionsJson() == nlohmann::json{{"extra", "keep"}}));
}

void WorkflowTests::untouchedOptionsOfEveryProcedure() {
    AppService app;
    int dialogs = 0, unset = 0;
    QStringList wrong;
    for (const auto& meta : app.registry().list_all()) {
        const auto specs = app.registry().find(meta.id)->options();
        if (specs.empty()) continue;
        ++dialogs;
        const QString id = QString::fromStdString(meta.id);
        bool mustAsk = false;
        ProcedureOptionsDialog dlg(meta, specs, nlohmann::json::object());
        for (const auto& o : specs) {
            if (!o.default_value.is_null()) continue;
            ++unset;
            mustAsk = mustAsk || o.required;
            // On screen it is blank or says "(auto)", never a number.
            const auto* w = dlg.findChild<QWidget*>(QString::fromStdString(o.key));
            const auto* edit = qobject_cast<const QLineEdit*>(w);
            const auto* text = qobject_cast<const QPlainTextEdit*>(w);
            const auto* combo = qobject_cast<const QComboBox*>(w);
            const bool blank = (edit && edit->text().isEmpty()) || (text && text->toPlainText().isEmpty()) ||
                               (combo && !combo->currentData().isValid());
            if (!blank) wrong << QStringLiteral("%1.%2 is not blank").arg(id, QString::fromStdString(o.key));
        }
        dlg.show();
        dlg.accept();
        // Refused exactly when a required option has no value.
        if (dlg.isVisible() != mustAsk) wrong << QStringLiteral("%1: accepted=%2").arg(id).arg(!dlg.isVisible());
        const auto out = dlg.optionsJson();
        for (const auto& [key, value] : out.items()) {
            wrong << QStringLiteral("%1 sends %2").arg(id, QString::fromStdString(key));
        }
    }
    QVERIFY2(wrong.isEmpty(), qPrintable(wrong.join(QStringLiteral("; "))));
    QVERIFY(dialogs > 100);
    qInfo("%d dialogs, %d options without a default", dialogs, unset);
}

void WorkflowTests::optionsAreValidated() {
    auto conf = option("conf", OptionKind::Double, 95.0);
    conf.has_bounds = true;
    conf.min_val = 50;
    conf.max_val = 99.99;
    ProcedureOptionsDialog dlg({}, {conf}, nlohmann::json::object());
    dlg.show();
    auto* edit = dlg.findChild<QLineEdit*>(QStringLiteral("conf"));
    for (const auto* bad : {"abc", "120", "nan", "inf"}) {
        edit->setText(QLatin1String(bad));
        dlg.accept();
        QVERIFY2(dlg.isVisible(), bad);
    }
    edit->setText(QStringLiteral("99.5"));
    dlg.accept();
    QCOMPARE(dlg.result(), int(QDialog::Accepted));

    // Decimal comma where the user's locale has one, never as a thousands separator.
    const QLocale hu(QLocale::Hungarian, QLocale::Hungary);
    const QLocale en(QLocale::English, QLocale::UnitedStates);
    QCOMPARE(parseNumber(QStringLiteral("1,5"), hu), std::optional<double>(1.5));
    QCOMPARE(parseNumber(QStringLiteral("1.5"), hu), std::optional<double>(1.5));
    QCOMPARE(parseNumber(QStringLiteral("1,500"), en), std::optional<double>());
}

void WorkflowTests::saveDialogChecksNames() {
    Script script;
    Datasheet target;
    target.columns.push_back(Column::make_numeric("Resid", {1}));
    SaveResultsDialog dlg({}, {{"R", "Residuals", "RESID", {}}, {"F", "Fits", "resid", {}}}, nullptr, &target);
    dlg.show();
    dlg.accept();                                   // same name twice
    QVERIFY(dlg.isVisible());
    QVERIFY(script.questions.isEmpty());
    auto edits = dlg.findChildren<QLineEdit*>();
    edits.at(1)->setText(QStringLiteral("FITS"));
    script.choice = 1;                              // do not replace
    dlg.accept();
    QCOMPARE(script.questions.size(), 1);
    QVERIFY(dlg.isVisible());
    script.choice = 0;
    dlg.accept();
    QCOMPARE(dlg.result(), int(QDialog::Accepted));
}

// ---- Analyses ---------------------------------------------------------------------

void WorkflowTests::launchRecordsAnalysis() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("v", {2, 4, 9})});
    app.mark_saved();
    MainWindow win(app);
    QVERIFY(!win.isWindowModified());
    auto* aw = launchOneVar(win, script, QStringLiteral("v"));
    QVERIFY(aw != nullptr);
    QCOMPARE(aw->output().scalars.at("mean"), 5.0);
    QCOMPARE(app.session().analyses.size(), std::size_t{1});
    QCOMPARE(aw->analysisId(), app.session().analyses[0].id);
    QVERIFY(win.isWindowModified());
    QCOMPARE(app.session().run_log.size(), std::size_t{1});

    win.onCloseTab(4);
    QVERIFY(app.session().analyses.empty());
}

void WorkflowTests::failedLaunchKeepsEntries() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("v", {2, 4, 9})});
    MainWindow win(app);
    int shown = 0;
    QString second;
    script.exec = [&](QDialog& d) {
        if (++shown == 1) return fill(d, {{QStringLiteral("Data"), QStringLiteral("Nope")}});
        second = d.findChild<QLineEdit*>(QStringLiteral("Data"))->text();
        return int(QDialog::Rejected);
    };
    win.launchProcedure("ONEVAR");
    QTRY_COMPARE(shown, 2);
    QCOMPARE(second, QStringLiteral("Nope"));
    QCOMPARE(script.warnings.size(), 1);
    QVERIFY(app.session().analyses.empty());
}

void WorkflowTests::rerunUpdatesSession() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("v", {2, 4, 9}), Column::make_numeric("w", {1, 1, 4})});
    MainWindow win(app);
    auto* aw = launchOneVar(win, script, QStringLiteral("v"));
    QVERIFY(aw != nullptr);
    // Another sheet is on screen by now; the analysis keeps to its own.
    app.session().databook.set_active_sheet(3);
    script.exec = [](QDialog& d) { return fill(d, {{QStringLiteral("Data"), QStringLiteral("w")}}); };
    QVERIFY(rerunAndWait(aw, [aw]() { aw->onDataInput(); }));
    QCOMPARE(aw->output().scalars.at("mean"), 2.0);
    QCOMPARE(app.session().analyses.at(0).inputs.at("Data"), std::string("w"));

    // A failing change leaves the window and the record as they were.
    int shown = 0;
    script.exec = [&](QDialog& d) {
        if (++shown == 1) return fill(d, {{QStringLiteral("Data"), QStringLiteral("gone")}});
        return int(QDialog::Rejected);
    };
    QVERIFY(!rerunAndWait(aw, [aw]() { aw->onDataInput(); }));
    QTRY_COMPARE(shown, 2);
    QCOMPARE(aw->request().inputs.at("Data"), std::string("w"));
    QCOMPARE(app.session().analyses.at(0).inputs.at("Data"), std::string("w"));
}

void WorkflowTests::noOutputsMeansNone() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("v", {2, 4, 9, 11, 5})});
    MainWindow win(app);
    auto* aw = launchOneVar(win, script, QStringLiteral("v"));
    QVERIFY(aw != nullptr);
    QVERIFY(!aw->visibleOutput().tables.empty());

    const auto tick = [&](int howMany) {
        script.exec = [howMany](QDialog& d) {
            int i = 0;
            for (auto* cb : d.findChildren<QCheckBox*>()) cb->setChecked(i++ < howMany);
            d.accept();
            return d.result();
        };
        aw->onTablesGraphs();
        QTRY_COMPARE(Job::activeWorkers(), 0);
        QTest::qWait(60);
    };
    tick(0);
    QVERIFY(aw->visibleOutput().tables.empty());
    QVERIFY(aw->visibleOutput().plots.empty());
    // It is still none after a new run.
    QVERIFY(rerunAndWait(aw, [aw]() { aw->rerun(); }));
    QVERIFY(aw->visibleOutput().tables.empty());
    // Panes switched on again come back although the last run skipped them.
    tick(1000);
    const auto panes = app.registry().find("ONEVAR")->outputs();
    const auto shown = aw->visibleOutput();
    QVERIFY(!shown.tables.empty());
    QVERIFY(!shown.plots.empty());
    QCOMPARE(app.session().analyses[0].enabled_outputs.size(), panes.size());
}

void WorkflowTests::staleResultsAreMarked() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("v", {2, 4, 9})});
    MainWindow win(app);
    auto* aw = launchOneVar(win, script, QStringLiteral("v"));
    QVERIFY(aw != nullptr);
    auto* bar = aw->findChild<QFrame*>(QStringLiteral("staleBar"));
    QVERIFY(bar->isHidden());
    auto* book = win.findChild<DataBookWidget*>();
    auto* model = book->view(0)->model();
    QVERIFY(model->setData(model->index(0, 0), QStringLiteral("5")));
    QVERIFY(!bar->isHidden());
    QVERIFY(rerunAndWait(aw, [aw]() { aw->rerun(); }));
    QVERIFY(bar->isHidden());
    QCOMPARE(aw->output().scalars.at("mean"), 6.0);  // (5+4+9)/3
}

void WorkflowTests::saveOffersEveryColumn() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("v", {2, 4, 9})});
    app.session().databook.set_active_sheet(0);
    st::engine::ProcedureOutput out;
    out.procedure_id = "ONEVAR";
    for (const char* key : {"F1", "F2", "F3"}) {
        out.saveable_columns.push_back({key, Column::make_numeric(std::string("col_") + key, {1, 2, 3})});
    }
    st::engine::ProcedureRequest req;
    req.inputs["Data"] = "v";
    AnalysisWindow aw(app, "ONEVAR", req, out);
    app.session().databook.set_active_sheet(5);  // results belong to the analysis' sheet

    qsizetype offered = 0;
    script.exec = [&](QDialog& d) {
        const auto boxes = d.findChildren<QCheckBox*>();
        offered = boxes.size();
        for (auto* b : boxes) b->setChecked(false);
        return int(QDialog::Accepted);
    };
    aw.onSaveResults();
    QCOMPARE(offered, 3);
    QCOMPARE(sheet(app).col_count(), std::size_t{1});  // nothing ticked, nothing saved

    script.exec = [&](QDialog& d) { d.accept(); return d.result(); };
    aw.onSaveResults();
    QCOMPARE(sheet(app).col_count(), std::size_t{4});
    QVERIFY(sheet(app).column("col_F3") != nullptr);
    QVERIFY(sheet(app, 5).columns.empty());
    QVERIFY(!aw.isStale());
}

void WorkflowTests::longTablesAreCutWithNote() {
    AppService app;
    app.session().preferences.max_table_rows = 10;
    st::engine::ProcedureOutput out;
    st::engine::TableOutput t;
    t.key = "t";
    t.headers = {"n"};
    for (std::int64_t i = 0; i < 25; ++i) t.rows.push_back({i});
    out.tables.push_back(t);
    AnalysisWindow aw(app, "NOSUCH", {}, out);
    QCOMPARE(aw.findChild<QTableWidget*>()->rowCount(), 10);
    QVERIFY(aw.findChild<QTextBrowser*>()->toPlainText().contains(QStringLiteral("first 10 of 25")));
    QCOMPARE(aw.visibleOutput().tables[0].rows.size(), std::size_t{25});
}

void WorkflowTests::warningsAreShown() {
    AppService app;
    st::engine::ProcedureOutput out;
    out.warnings = {"Two rows were ignored <x>"};
    AnalysisWindow aw(app, "NOSUCH", {}, out);
    QVERIFY(aw.findChild<QTextBrowser*>()->toPlainText().contains(QStringLiteral("Two rows were ignored <x>")));
}

void WorkflowTests::plotExport() {
    Script script;
    QTemporaryDir dir;
    AppService app;
    st::engine::ProcedureOutput out;
    st::engine::PlotSpec spec;
    spec.key = "p";
    st::engine::PlotSeries s;
    s.x = {1, 2};
    s.y = {1, 2};
    spec.series.push_back(s);
    out.plots.push_back(spec);
    AnalysisWindow aw(app, "NOSUCH", {}, out);
    script.exec = [](QDialog& d) {
        auto spins = d.findChildren<QSpinBox*>();
        spins.at(0)->setValue(400);
        spins.at(1)->setValue(300);
        spins.at(2)->setValue(192);  // twice 96 dpi
        return int(QDialog::Accepted);
    };
    script.savePath = dir.filePath(QStringLiteral("ábra"));  // no extension
    aw.onExportPlot();
    QCOMPARE(QImage(dir.filePath(QStringLiteral("ábra.png"))).size(), QSize(800, 600));
    script.savePath = dir.filePath(QStringLiteral("missing/x.png"));
    aw.onExportPlot();
    QCOMPARE(script.warnings.size(), 1);
    aw.onCopyPlot();
    QVERIFY(!QApplication::clipboard()->image().isNull());
}

// ---- DataBook -----------------------------------------------------------------------

void WorkflowTests::cellEditing() {
    Script script;
    AppService app;
    const double third = 1.0 / 3.0;
    put(app, 0, {Column::make_numeric("n", {third, 2}), Column::make_text("t", {"a", "b"}),
                 Column::make_datetime("d", {0.0, 86400.0})});
    DataBookWidget w(app);
    auto* m = w.view(0)->model();
    QSignalSpy status(&w, &DataBookWidget::statusMessage);
    QSignalSpy modified(&w, &DataBookWidget::sheetModified);

    QVERIFY(!m->setData(m->index(0, 0), QStringLiteral("abc")));
    QCOMPARE(sheet(app).columns[0].numeric[0], third);
    QCOMPARE(status.count(), 1);
    QCOMPARE(modified.count(), 0);

    // Opening and closing the editor changes nothing, not even the last digit.
    const auto undoBefore = app.session().undo_label();
    QVERIFY(m->setData(m->index(0, 0), m->data(m->index(0, 0), Qt::EditRole)));
    QCOMPARE(sheet(app).columns[0].numeric[0], third);
    QCOMPARE(app.session().undo_label(), undoBefore);
    QCOMPARE(modified.count(), 0);

    QVERIFY(m->setData(m->index(0, 0), QString()));
    QVERIFY(std::isnan(sheet(app).columns[0].numeric[0]));

    QCOMPARE(m->data(m->index(1, 2)).toString(), QStringLiteral("1970-01-02"));
    QVERIFY(m->setData(m->index(0, 2), QStringLiteral("2000-01-01 12:00:00")));
    QCOMPARE(sheet(app).columns[2].datetime[0], 946728000.0);  // J2000 as Unix time
    QVERIFY(!m->setData(m->index(0, 2), QStringLiteral("yesterday")));
}

void WorkflowTests::columnsAndRows() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("a", {1, 2, 3, 4}), Column::make_text("b", {"p", "q", "r", "s"})});
    DataBookWidget w(app);
    auto* view = w.view(0);

    script.texts = {QStringLiteral("A")};  // names ignore case
    script.items = {QStringLiteral("Numeric")};
    w.onAddColumn();
    QCOMPARE(script.warnings.size(), 1);
    QCOMPARE(sheet(app).columns[0].numeric, (std::vector<double>{1, 2, 3, 4}));
    QCOMPARE(sheet(app).col_count(), std::size_t{2});

    script.texts = {QStringLiteral("c")};
    script.items = {QStringLiteral("Date")};
    w.onAddColumn();
    QCOMPARE(sheet(app).columns.at(2).type, ColumnType::DateTime);
    QCOMPARE(sheet(app).columns.at(2).size(), std::size_t{4});

    view->setCurrentIndex(view->model()->index(1, 2));
    script.texts = {QStringLiteral("when")};
    w.onRenameColumn();
    QCOMPARE(sheet(app).columns.at(2).name, std::string("when"));
    w.onDeleteColumns();
    QCOMPARE(sheet(app).col_count(), std::size_t{2});

    view->setCurrentIndex(view->model()->index(1, 0));
    w.onDeleteRows();
    QCOMPARE(sheet(app).columns[0].numeric, (std::vector<double>{1, 3, 4}));
    QCOMPARE(sheet(app).columns[1].text, (std::vector<std::string>{"p", "r", "s"}));
    QCOMPARE(view->model()->rowCount(), 3);

    script.texts = {QStringLiteral("2")};
    w.onAddRows();
    QCOMPARE(view->model()->rowCount(), 5);
    QVERIFY(sheet(app).columns[0].is_missing(4));
}

void WorkflowTests::sortBothWays() {
    Script script;
    AppService app;
    const double nan = std::nan("");
    put(app, 0, {Column::make_numeric("k", {2, nan, 3, 1}), Column::make_text("t", {"two", "none", "three", "one"})});
    DataBookWidget w(app);
    script.items = {QStringLiteral("k"), QStringLiteral("Descending")};
    w.onSortColumn();
    QCOMPARE(sheet(app).columns[1].text, (std::vector<std::string>{"three", "two", "one", "none"}));
    script.items = {QStringLiteral("k"), QStringLiteral("Ascending")};
    w.onSortColumn();
    QCOMPARE(sheet(app).columns[1].text, (std::vector<std::string>{"one", "two", "three", "none"}));
}

void WorkflowTests::clipboard() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("a", {1, 2}), Column::make_text("b", {"p", "q"})});
    DataBookWidget w(app);
    auto* view = w.view(0);
    view->selectAll();
    w.copySelection();
    QCOMPARE(QApplication::clipboard()->text(), QStringLiteral("1\tp\n2\tq\n"));

    // All or nothing: "x" does not fit the numeric column.
    view->clearSelection();
    view->setCurrentIndex(view->model()->index(1, 0));
    QApplication::clipboard()->setText(QStringLiteral("7\tz\nx\ty\n"));
    w.paste();
    QCOMPARE(script.warnings.size(), 1);
    QCOMPARE(sheet(app).columns[0].numeric, (std::vector<double>{1, 2}));

    // A larger block adds rows and a column.
    QApplication::clipboard()->setText(QStringLiteral("7\tz\t0.5\r\n8\ty\t1.5\r\n"));
    w.paste();
    QCOMPARE(sheet(app).columns[0].numeric, (std::vector<double>{1, 7, 8}));
    QCOMPARE(sheet(app).columns[1].text, (std::vector<std::string>{"p", "z", "y"}));
    QCOMPARE(sheet(app).col_count(), std::size_t{3});
    QCOMPARE(sheet(app).columns[2].numeric[2], 1.5);
    QVERIFY(app.undo());
    w.refreshAll();
    QCOMPARE(sheet(app).col_count(), std::size_t{2});
    QCOMPARE(sheet(app).row_count(), std::size_t{2});

    // Into an empty sheet: with a header line, then without one.
    w.setActiveSheet(1);
    QApplication::clipboard()->setText(QStringLiteral("name\tvalue\nk\t2\n"));
    w.paste();
    QCOMPARE(sheet(app, 1).columns.at(1).name, std::string("value"));
    QCOMPARE(sheet(app, 1).row_count(), std::size_t{1});
    w.setActiveSheet(2);
    QApplication::clipboard()->setText(QStringLiteral("1\t2\n3\t4\n"));
    w.paste();
    QCOMPARE(sheet(app, 2).row_count(), std::size_t{2});
    QCOMPARE(sheet(app, 2).columns.at(1).numeric, (std::vector<double>{2, 4}));

    // Delete clears the selected cells only.
    w.setActiveSheet(0);
    view->clearSelection();
    view->setCurrentIndex(view->model()->index(0, 0));
    w.clearSelection();
    QVERIFY(sheet(app).columns[0].is_missing(0));
    QCOMPARE(sheet(app).columns[1].text[0], std::string("p"));
}

void WorkflowTests::importOptions() {
    Script script;
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("latin.csv"));
    QFile f(path);
    QVERIFY(f.open(QIODevice::WriteOnly));
    f.write("n\xF5v;x\nk\xF5;1\n");  // 0xF5: o with double acute in 1250, o with tilde in 1252
    f.close();
    AppService app;
    DataBookWidget w(app);
    script.openPath = path;
    script.exec = [](QDialog& d) {
        auto* enc = d.findChild<QComboBox*>(QStringLiteral("encoding"));
        auto* view = d.findChild<QPlainTextEdit*>();
        if (!view->toPlainText().startsWith(QStringLiteral("n\u0151v"))) return int(QDialog::Rejected);
        enc->setCurrentIndex(enc->findText(QStringLiteral("1252"), Qt::MatchContains));
        if (!view->toPlainText().startsWith(QStringLiteral("n\u00F5v"))) return int(QDialog::Rejected);
        d.accept();
        return d.result();
    };
    w.onImportCsv();
    QCOMPARE(sheet(app).col_count(), std::size_t{2});
    QCOMPARE(QString::fromStdString(sheet(app).columns[0].name), QStringLiteral("n\u00F5v"));

    // Exporting numbers only says what is missing.
    QString said;
    prompts().info = [&](QWidget*, const QString&, const QString& t) { said = t; };
    script.savePath = dir.filePath(QStringLiteral("x.gwcol"));
    w.onExportGwcol();
    QVERIFY(QFile::exists(script.savePath));
    QVERIFY(said.contains(QStringLiteral("n\u00F5v")));
}

void WorkflowTests::importAsksAndUndoes() {
    Script script;
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("őrlés.csv"));
    QFile f(path);
    QVERIFY(f.open(QIODevice::WriteOnly));
    f.write("x\n1\n2\n");
    f.close();
    AppService app;
    put(app, 0, {Column::make_numeric("mine", {1})});
    MainWindow win(app);
    script.choice = 1;
    QVERIFY(!win.openPath(path));
    QCOMPARE(script.questions.size(), 1);
    QCOMPARE(sheet(app).columns[0].name, std::string("mine"));
    script.choice = 0;
    QVERIFY(win.openPath(path));
    QCOMPARE(sheet(app).columns[0].name, std::string("x"));
    win.onUndo();
    QCOMPARE(sheet(app).columns[0].name, std::string("mine"));
    auto* view = win.findChild<DataBookWidget*>()->view(0);
    QCOMPARE(view->model()->headerData(0, Qt::Horizontal).toString(), QStringLiteral("mine"));
}

// ---- Project ---------------------------------------------------------------------------

void WorkflowTests::unsavedChangesPrompt() {
    Script script;
    QTemporaryDir dir;
    AppService app;
    MainWindow win(app);
    QVERIFY(win.onNewProject());
    QVERIFY(script.questions.isEmpty());  // nothing to lose

    put(app, 0, {Column::make_numeric("v", {1, 2})});
    script.choice = 2;  // Cancel
    QVERIFY(!win.onNewProject());
    win.show();
    QVERIFY(!win.close());
    QCOMPARE(sheet(app).col_count(), std::size_t{1});

    script.choice = 0;  // Save, but the file dialog is cancelled
    QVERIFY(!win.onNewProject());
    QCOMPARE(sheet(app).col_count(), std::size_t{1});

    script.savePath = dir.filePath(QStringLiteral("p"));
    QVERIFY(win.onNewProject());
    QVERIFY(QFile::exists(dir.filePath(QStringLiteral("p.stproj"))));
    QCOMPARE(sheet(app).col_count(), std::size_t{0});

    put(app, 0, {Column::make_numeric("v", {1, 2})});
    script.choice = 1;  // Discard
    QVERIFY(win.close());
}

void WorkflowTests::projectRoundTrip() {
    Script script;
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("mérés.stproj"));
    {
        AppService app;
        // The same column name on two sheets: the analysis is about sheet B.
        put(app, 0, {Column::make_numeric("v", {100, 200})});
        put(app, 1, {Column::make_numeric("v", {2, 4, 9})});
        app.session().databook.set_active_sheet(1);
        MainWindow win(app);
        QVERIFY(launchOneVar(win, script, QStringLiteral("v")) != nullptr);
        app.session().analyses[0].excluded_rows = {2};
        app.session().databook.set_active_sheet(0);
        QVERIFY(win.saveProject(path));
        QVERIFY(!win.isWindowModified());
    }
    AppService app;
    MainWindow win(app);
    put(app, 0, {Column::make_numeric("old", {1, 2, 3})});
    QVERIFY(launchOneVar(win, script, QStringLiteral("old")) != nullptr);
    script.choice = 1;
    QSignalSpy restored(&win, &MainWindow::projectRestored);
    QVERIFY(win.openProject(path));
    QTRY_COMPARE_WITH_TIMEOUT(restored.count(), 1, 20000);
    const auto windows = win.analysisWindows();
    QCOMPARE(windows.size(), std::size_t{1});                // the old tab is gone
    QCOMPARE(windows[0]->sheetIndex(), std::size_t{1});
    QCOMPARE(windows[0]->output().scalars.at("mean"), 3.0);  // rows 2 and 4 of sheet B
    QVERIFY(!win.isWindowModified());
    QVERIFY(script.warnings.isEmpty());
}

void WorkflowTests::unavailableAnalysisStaysInProject() {
    Script script;
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("p.stproj"));
    {
        AppService app;
        st::model::AnalysisInstance inst;
        inst.procedure_id = "FROM_THE_FUTURE";
        inst.title = "Future";
        app.session().add_analysis(inst);
        QVERIFY(app.save_project(toPath(path)));
    }
    AppService app;
    MainWindow win(app);
    QSignalSpy restored(&win, &MainWindow::projectRestored);
    QVERIFY(win.openProject(path));
    QTRY_COMPARE(restored.count(), 1);
    QCOMPARE(script.warnings.size(), 1);
    QVERIFY(script.warnings[0].contains(QStringLiteral("Future")));
    QCOMPARE(app.session().analyses.size(), std::size_t{1});
}

void WorkflowTests::selfTestLeavesSessionAlone() {
    AppService app;
    put(app, 0, {Column::make_numeric("mine", {1, 2})});
    MainWindow win(app);
    QString report;
    QVERIFY2(win.runSelfTest(&report), qPrintable(report));
    QVERIFY(report.contains(QStringLiteral("5 passed, 0 failed")));
    QCOMPARE(sheet(app).columns[0].name, std::string("mine"));
    QVERIFY(app.session().analyses.empty());
    QVERIFY(win.analysisWindows().empty());
}

// ---- Python and R code ---------------------------------------------------------------

void WorkflowTests::scriptsNeedConsent() {
    Script script;
    AppService app;
    const auto fake = std::make_shared<FakeExec>();
    app.registry().register_procedure(fake);
    MainWindow win(app);
    const QString code = QStringLiteral("x = 1\nprint(x)");
    int options = 0, consents = 0;
    QString shown;
    int answer = QDialog::Rejected;
    script.exec = [&](QDialog& d) {
        if (qobject_cast<ScriptConsentDialog*>(&d)) {
            ++consents;
            shown = d.findChild<QPlainTextEdit*>(QStringLiteral("scriptText"))->toPlainText();
            return answer;
        }
        auto* edit = d.findChild<QPlainTextEdit*>(QStringLiteral("script"));
        if (++options == 1) edit->setPlainText(code);
        else if (edit->toPlainText() != code || answer == QDialog::Rejected) return int(QDialog::Rejected);
        d.accept();
        return d.result();
    };
    // Refused: back in the dialog with the text still there, nothing ran.
    win.launchProcedure("PYTHON_EXEC");
    QCOMPARE(consents, 1);
    QCOMPARE(options, 2);
    QCOMPARE(shown, code);
    QCOMPARE(Job::activeWorkers(), 0);
    QCOMPARE(fake->executed.load(), 0);

    answer = QDialog::Accepted;
    options = 0;
    QSignalSpy opened(&win, &MainWindow::analysisOpened);
    win.launchProcedure("PYTHON_EXEC");
    QTRY_COMPARE(opened.count(), 1);
    QCOMPARE(consents, 2);
    QCOMPARE(fake->executed.load(), 1);

    // The same text again: no second question. Another text: one.
    auto* aw = win.analysisWindows().back();
    QVERIFY(rerunAndWait(aw, [aw]() { aw->rerun(); }));
    QCOMPARE(consents, 2);
    QCOMPARE(fake->executed.load(), 2);
    script.exec = [&](QDialog& d) {
        if (qobject_cast<ScriptConsentDialog*>(&d)) { ++consents; return int(QDialog::Rejected); }
        auto* edit = d.findChild<QPlainTextEdit*>(QStringLiteral("script"));
        if (edit->toPlainText() == QStringLiteral("other")) return int(QDialog::Rejected);
        edit->setPlainText(QStringLiteral("other"));
        d.accept();
        return d.result();
    };
    QVERIFY(!rerunAndWait(aw, [aw]() { aw->onOptions(); }));
    QCOMPARE(consents, 3);
    QCOMPARE(fake->executed.load(), 2);
    QCOMPARE(aw->request().options.at("script").get<std::string>(), code.toStdString());

    // Invisible characters are pointed out.
    ScriptConsentDialog plain(QStringLiteral("R"), code, {});
    QVERIFY(plain.findChild<QLabel*>(QStringLiteral("hiddenCharacters")) == nullptr);
    ScriptConsentDialog tricky(QStringLiteral("R"), QStringLiteral("a\u202Eb"), {});
    QVERIFY(tricky.findChild<QLabel*>(QStringLiteral("hiddenCharacters")) != nullptr);
}

void WorkflowTests::reloadedScriptsDoNotRun() {
    Script script;
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("p.stproj"));
    {
        AppService app;
        st::model::AnalysisInstance inst;
        inst.procedure_id = "PYTHON_EXEC";
        inst.options = {{"script", "print(1)"}};
        app.session().add_analysis(inst);
        QVERIFY(app.save_project(toPath(path)));
    }
    AppService app;
    const auto fake = std::make_shared<FakeExec>();
    app.registry().register_procedure(fake);
    MainWindow win(app);
    int consents = 0;
    int answer = QDialog::Rejected;
    script.exec = [&](QDialog& d) {
        if (qobject_cast<ScriptConsentDialog*>(&d)) ++consents;
        return answer;
    };
    QSignalSpy restored(&win, &MainWindow::projectRestored);
    QVERIFY(win.openProject(path));
    QTRY_COMPARE(restored.count(), 1);
    QCOMPARE(win.analysisWindows().size(), std::size_t{1});
    put(app, 0, {Column::make_numeric("v", {1, 2})});
    win.onUndo();
    win.onRedo();
    QTest::qWait(60);
    QCOMPARE(consents, 0);  // opening asks nothing and does not even call the procedure
    QCOMPARE(fake->calls.load(), 0);
    auto* aw = win.analysisWindows()[0];
    auto* run = aw->findChild<QPushButton*>(QStringLiteral("staleRun"));
    QVERIFY(aw->notRun() && !aw->isStale());
    QCOMPARE(run->text(), QStringLiteral("Run"));
    QVERIFY(!run->parentWidget()->isHidden());
    QVERIFY(win.findChild<QTabWidget*>()->tabText(win.findChild<QTabWidget*>()->indexOf(aw)).contains(QStringLiteral("not run")));

    // Run is the user's own request: asked, and only a yes runs it.
    QVERIFY(!rerunAndWait(aw, [run]() { run->click(); }));
    QCOMPARE(consents, 1);
    QCOMPARE(fake->calls.load(), 0);
    QVERIFY(aw->notRun());
    answer = QDialog::Accepted;
    QVERIFY(rerunAndWait(aw, [run]() { run->click(); }));
    QVERIFY(!aw->notRun());
    QVERIFY(run->parentWidget()->isHidden());
    QCOMPARE(consents, 2);
    QCOMPARE(fake->executed.load(), 1);
}

void WorkflowTests::reloadedExportsDoNotWrite() {
    Script script;
    QTemporaryDir dir;
    const QString path = dir.filePath(QStringLiteral("p.stproj"));
    const QString target = dir.filePath(QStringLiteral("target.csv"));
    {
        AppService app;
        put(app, 0, {Column::make_numeric("v", {1, 2})});
        st::model::AnalysisInstance inst;
        inst.procedure_id = "PYTHON_EXCHANGE";
        inst.options = {{"path", target.toStdString()}};
        app.session().add_analysis(inst);
        QVERIFY(app.save_project(toPath(path)));
    }
    AppService app;
    MainWindow win(app);
    QSignalSpy restored(&win, &MainWindow::projectRestored);
    QVERIFY(win.openProject(path));
    QTRY_COMPARE(restored.count(), 1);
    QVERIFY(!QFile::exists(target));
    QVERIFY(script.warnings.isEmpty());
    QCOMPARE(win.analysisWindows().size(), std::size_t{1});
    auto* aw = win.analysisWindows()[0];
    QVERIFY(aw->notRun());
    QVERIFY(rerunAndWait(aw, [aw]() { aw->findChild<QPushButton*>(QStringLiteral("staleRun"))->click(); }));
    QVERIFY(QFile::exists(target));
}

void WorkflowTests::realScriptRunsAfterConsent() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("v", {2, 4, 9})});
    MainWindow win(app);
    int consents = 0;
    script.exec = [&](QDialog& d) {
        if (qobject_cast<ScriptConsentDialog*>(&d)) { ++consents; return int(QDialog::Accepted); }
        if (auto* inputs = qobject_cast<ProcedureInputDialog*>(&d)) {
            for (auto* b : inputs->findChildren<QPushButton*>()) {
                if (b->text().startsWith(QStringLiteral("Options"))) b->click();
            }
        } else if (auto* edit = d.findChild<QPlainTextEdit*>(QStringLiteral("script"))) {
            edit->setPlainText(QStringLiteral(
                "a = 6\nprint('answer', a * 7)\ntry:\n    import matplotlib\n    matplotlib.use('Agg')\n"
                "    import matplotlib.pyplot as plt\n    plt.plot([1, 3, 2], color='#ff0000', linewidth=6)\n"
                "    plt.savefig('curve.svg')\n    print('drawn')\nexcept ImportError:\n    pass"));
        }
        d.accept();
        return d.result();
    };
    QSignalSpy opened(&win, &MainWindow::analysisOpened);
    QSignalSpy failed(&win, &MainWindow::analysisFailed);
    connect(&win, &MainWindow::analysisFailed, &win, [&]() { script.exec = [](QDialog&) { return int(QDialog::Rejected); }; });
    win.launchProcedure("PYTHON_EXEC");
    QTRY_VERIFY_WITH_TIMEOUT(opened.count() + failed.count() > 0, 70000);
    QCOMPARE(consents, 1);
    if (opened.isEmpty()) QSKIP(qPrintable(QStringLiteral("No usable Python: ") + script.warnings.value(0)));
    QVERIFY(win.analysisWindows()[0]->findChild<QTextBrowser*>()->toPlainText().contains(QStringLiteral("answer 42")));
    // With matplotlib installed, its SVG is shown: the thick red line must be there.
    if (!win.analysisWindows()[0]->findChild<QTextBrowser*>()->toPlainText().contains(QStringLiteral("drawn"))) return;
    const auto panes = win.analysisWindows()[0]->findChildren<ImagePane*>();
    QVERIFY(!panes.isEmpty());
    const auto svg = std::find_if(panes.begin(), panes.end(), [](const auto* p) { return p->isSvg(); });
    QVERIFY(svg != panes.end());
    QVERIFY2((*svg)->ok(), qPrintable((*svg)->message()));
    const QImage& img = (*svg)->image();
    int red = 0;
    for (int x = 0; x < img.width(); x += 4) {
        for (int y = 0; y < img.height(); y += 4) red += img.pixelColor(x, y) == QColor(Qt::red);
    }
    QVERIFY(red > 200);
}

void WorkflowTests::imagesAreShownSafely() {
    Script script;
    QTemporaryDir dir;
    QImage red(40, 20, QImage::Format_RGB32);
    red.fill(Qt::red);
    const QString file = dir.filePath(QStringLiteral("secret.png"));
    QVERIFY(red.save(file));
    QByteArray png;
    QBuffer buffer(&png);
    buffer.open(QIODevice::WriteOnly);
    QVERIFY(red.save(&buffer, "PNG"));

    st::engine::ProcedureOutput out;
    out.title = "Pictures";
    out.images.push_back({"image_1", "red.png", "image/png", png.toStdString()});
    // The rectangle is drawn, the picture from the disk is not.
    const std::string url = QUrl::fromLocalFile(file).toString().toStdString();
    out.images.push_back({"image_2", "blue.svg", "image/svg+xml",
        "<?xml version=\"1.0\"?><!DOCTYPE svg PUBLIC \"-//W3C//DTD SVG 1.1//EN\" \"http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd\">"
        "<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:xlink=\"http://www.w3.org/1999/xlink\" width=\"100\" height=\"50\">"
        "<defs><rect id=\"r\" width=\"50\" height=\"50\" fill=\"#0000ff\"/></defs><use xlink:href=\"#r\"/>"
        "<image x=\"50\" width=\"50\" height=\"50\" xlink:href=\"" + url + "\"/>"
        "<image x=\"50\" width=\"50\" height=\"50\" href=\"" + file.toStdString() + "\"/><script>x()</script></svg>"});
    out.images.push_back({"image_3", "bad.png", "image/png", "not a picture"});
    AppService app;
    AnalysisWindow aw(app, "PYTHON_EXEC", {}, out);
    std::vector<ImagePane*> panes;  // in tab order
    for (auto* tabs : aw.findChildren<QTabWidget*>()) {
        for (int i = 0; i < tabs->count(); ++i) {
            if (auto* pane = qobject_cast<ImagePane*>(tabs->widget(i))) panes.push_back(pane);
        }
    }
    QCOMPARE(panes.size(), std::size_t{3});
    QVERIFY2(panes[0]->ok(), qPrintable(panes[0]->message()));
    QVERIFY2(panes[1]->ok(), qPrintable(panes[1]->message()));
    QVERIFY(!panes[2]->ok());
    QVERIFY(panes[2]->message().contains(QStringLiteral("cannot be shown")));
    QCOMPARE(panes[0]->image().size(), QSize(40, 20));
    const QImage svg = panes[1]->image();
    QCOMPARE(svg.size(), QSize(1600, 800));
    QCOMPARE(svg.pixelColor(400, 400), QColor(Qt::blue));
    QCOMPARE(svg.pixelColor(1200, 400), QColor(Qt::white));

    // Export and copy take the picture in front.
    script.savePath = dir.filePath(QStringLiteral("out"));
    aw.onExportPlot();
    QCOMPARE(QImage(dir.filePath(QStringLiteral("out.png"))).size(), QSize(40, 20));
    aw.onCopyPlot();
    QCOMPARE(QApplication::clipboard()->image().size(), QSize(40, 20));

    const auto rejected = [](const std::string& mime, const std::string& bytes) {
        return !decodeImage({"k", "t", mime, bytes}).error.isEmpty();
    };
    const std::string ns = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"10\" height=\"10\">";
    QVERIFY(rejected("image/gif", png.toStdString()));
    QVERIFY(rejected("image/svg+xml", "<html/>"));
    QVERIFY(rejected("image/svg+xml", ns));
    QVERIFY(rejected("image/svg+xml", "<!DOCTYPE svg [<!ENTITY a \"b\">]>" + ns + "</svg>"));
    // Ten uses of ten uses ...: 10^9 elements
    std::string bomb = ns + "<defs><rect id=\"a0\" width=\"1\" height=\"1\"/>";
    for (int level = 1; level <= 9; ++level) {
        bomb += "<g id=\"a" + std::to_string(level) + "\">";
        for (int k = 0; k < 10; ++k) bomb += "<use href=\"#a" + std::to_string(level - 1) + "\"/>";
        bomb += "</g>";
    }
    QVERIFY(rejected("image/svg+xml", bomb + "</defs><use href=\"#a9\"/></svg>"));
    // 72 million pixels in a small file
    QImage big(9000, 8000, QImage::Format_Mono);
    big.fill(0);
    QByteArray small;
    QBuffer bigFile(&small);
    bigFile.open(QIODevice::WriteOnly);
    QVERIFY(big.save(&bigFile, "PNG"));
    QVERIFY(decodeImage({"k", "t", "image/png", small.toStdString()}).error.contains(QStringLiteral("million")));
}

void WorkflowTests::xmlScriptsDoNotRunCode() {
    Script script;
    AppService app;
    const auto fake = std::make_shared<FakeExec>();
    app.registry().register_procedure(fake);
    XmlScriptDialog dlg(app);
    dlg.findChild<QPlainTextEdit*>()->setPlainText(QStringLiteral(
        "<statgraphics><proc Name=\"PYTHON_EXEC\"><options><script>print(1)</script></options></proc></statgraphics>"));
    QSignalSpy spy(&dlg, &XmlScriptDialog::scriptExecuted);
    QVERIFY(QMetaObject::invokeMethod(&dlg, "onRunScript"));
    QTRY_COMPARE(spy.count(), 1);
    QCOMPARE(app.session().analyses.size(), std::size_t{1});
    QCOMPARE(fake->executed.load(), 0);

    // Two scripts, one question that shows both; a yes runs them once each.
    dlg.findChild<QPlainTextEdit*>()->setPlainText(QStringLiteral(
        "<statgraphics><proc Name=\"PYTHON_EXEC\"><options><script>first()</script></options></proc>"
        "<proc Name=\"PYTHON_EXEC\"><options><SCRIPT>second()</SCRIPT></options></proc></statgraphics>"));
    int consents = 0;
    QString shown;
    script.exec = [&](QDialog& d) {
        if (!qobject_cast<ScriptConsentDialog*>(&d)) return int(QDialog::Rejected);
        ++consents;
        shown = d.findChild<QPlainTextEdit*>(QStringLiteral("scriptText"))->toPlainText();
        return int(QDialog::Accepted);
    };
    QVERIFY(QMetaObject::invokeMethod(&dlg, "onRunScript"));
    QTRY_COMPARE(spy.count(), 2);
    QCOMPARE(consents, 1);
    QVERIFY(shown.contains(QStringLiteral("first()")) && shown.contains(QStringLiteral("second()")));
    QCOMPARE(fake->executed.load(), 2);
    QCOMPARE(app.session().analyses.size(), std::size_t{3});  // stored once, not twice
}

void WorkflowTests::interpreterPreferences() {
    Script script;
    st::model::SystemPreferences prefs;
    st::engine::ExternalCodePolicy code;
    PreferencesDialog dlg(prefs, nullptr, &code);
    dlg.show();
    auto* python = dlg.findChild<QLineEdit*>(QStringLiteral("pythonPath"));
    auto* result = dlg.findChild<QLabel*>(QStringLiteral("testResult"));
    auto* ok = dlg.findChild<QDialogButtonBox*>()->button(QDialogButtonBox::Ok);
    for (const auto* bad : {"python.exe", "C:/no/such/python.exe"}) {
        python->setText(QLatin1String(bad));
        ok->click();
        QVERIFY(dlg.isVisible());
        QVERIFY(!result->text().isEmpty());
    }
    // This test program exists and is no interpreter, but answers without waiting.
    const QString self = QCoreApplication::applicationFilePath();
    python->setText(self);
    dlg.findChild<QSpinBox*>(QStringLiteral("scriptTimeout"))->setValue(5);
    ok->click();
    QCOMPARE(dlg.result(), int(QDialog::Accepted));
    QCOMPARE(code.python_path, self.toStdString());
    QCOMPARE(code.timeout_seconds, 5);
    QVERIFY(!code.allowed);

    dlg.findChild<QPushButton*>(QStringLiteral("pythonPathTest"))->click();
    QTRY_VERIFY_WITH_TIMEOUT(!result->text().startsWith(QStringLiteral("Starting")), 15000);
}

void WorkflowTests::installedInterpreters() {
    const auto versions = installedRscripts();
    AppService app;
    PreferencesDialog dlg(app.session().preferences, nullptr, &app.external_code().policy);
    auto* pick = dlg.findChild<QPushButton*>(QStringLiteral("rInstalled"));
    QCOMPARE(pick != nullptr, !versions.isEmpty());
    if (versions.isEmpty()) QSKIP("no R installed");
    QCOMPARE(pick->menu()->actions().size(), versions.size());
    pick->menu()->actions().last()->trigger();
    QCOMPARE(dlg.findChild<QLineEdit*>(QStringLiteral("rPath"))->text(), versions.last());
    QVERIFY(QFile::exists(versions.last()));

    const auto fc = app.registry().find("TSFORECAST");
    ProcedureOptionsDialog arima(fc->metadata(), fc->options(), {});
    QVERIFY(arima.findChild<QLabel*>(QStringLiteral("maSignHint")) != nullptr);
}

void WorkflowTests::clearedPanelsAreCleared() {
    Script script;
    AppService app;
    put(app, 0, {Column::make_numeric("v", {2, 4, 9, 5})});
    MainWindow win(app);
    auto* aw = launchOneVar(win, script, QStringLiteral("v"));
    QVERIFY(aw != nullptr);
    for (int i = 0; i < 2; ++i) {
        aw->onAddReporter();
        aw->onAddGallery();
        aw->onAddDashboard();
    }
    auto& s = app.session();
    QCOMPARE(s.gallery.size(), std::size_t{2});
    auto* gallery = win.findChild<StatGalleryWidget*>();
    auto* reporter = win.findChild<StatReporterWidget*>();
    auto* dashboard = win.findChild<DashboardWidget*>();

    s.gallery[0].title = "first";
    s.gallery[1].title = "second";
    gallery->findChildren<QToolButton*>(QString(), Qt::FindChildrenRecursively);
    for (auto* b : gallery->findChildren<QToolButton*>()) {
        if (b->text() == QStringLiteral("\u00D7")) { b->click(); break; }
    }
    QCOMPARE(gallery->cardCount(), 1);
    QCOMPARE(s.gallery.size(), std::size_t{1});
    QCOMPARE(s.gallery[0].title, std::string("second"));

    script.items = {QStringLiteral("2.")};
    reporter->onRemoveEntry();
    QCOMPARE(s.reporter.size(), std::size_t{1});

    script.choice = 1;
    dashboard->onClear();
    QCOMPARE(s.dashboard.size(), std::size_t{2});
    script.choice = 0;
    dashboard->onClear();
    reporter->onClear();
    gallery->onClear();
    QVERIFY(s.dashboard.empty() && s.reporter.empty() && s.gallery.empty());
}

void WorkflowTests::scriptOpensWindows() {
    Script script;
    AppService app;
    MainWindow win(app);
    script.exec = [](QDialog& d) {
        auto* dlg = qobject_cast<XmlScriptDialog*>(&d);
        if (!dlg) return 0;
        QSignalSpy spy(dlg, &XmlScriptDialog::scriptExecuted);
        for (auto* b : d.findChildren<QPushButton*>()) {
            if (b->text() == QStringLiteral("Run Script")) b->click();
        }
        if (spy.isEmpty()) (void)spy.wait(20000);
        return 0;
    };
    win.onXmlScript();
    QCOMPARE(win.analysisWindows().size(), std::size_t{1});
    QVERIFY(!win.analysisWindows()[0]->isStale());
    QVERIFY(win.findChild<DataBookWidget*>()->view(0)->model()->rowCount() == 130);
}

void WorkflowTests::scriptFileErrorsAreShown() {
    Script script;
    AppService app;
    XmlScriptDialog dlg(app);
    QVERIFY(!dlg.loadFile(QStringLiteral("Z:/no/such/file.sgs")));
    QCOMPARE(script.warnings.size(), 1);
    script.savePath = QStringLiteral("Z:/no/such/file.sgs");
    QVERIFY(QMetaObject::invokeMethod(&dlg, "onSaveFile"));
    QCOMPARE(script.warnings.size(), 2);
}

void WorkflowTests::wizardSearch() {
    AppService app;
    StatWizardDialog dlg(app.registry());
    auto* list = dlg.findChild<QListWidget*>();
    auto* search = dlg.findChild<QLineEdit*>();
    const auto ids = [&]() {
        QStringList out;
        for (int i = 0; i < list->count(); ++i) out << list->item(i)->data(Qt::UserRole).toString();
        return out;
    };
    search->setText(QStringLiteral("regression simple"));  // not the order in the name
    QVERIFY(ids().contains(QStringLiteral("SREG")));
    search->setText(QStringLiteral("sreg"));
    QCOMPARE(ids().value(0), QStringLiteral("SREG"));
    for (const auto& m : app.registry().list_all()) {
        if (m.aliases.empty()) continue;
        search->setText(QString::fromStdString(m.aliases.front()));
        QVERIFY2(ids().contains(QString::fromStdString(m.id)), m.id.c_str());
        break;
    }
    search->setText(QStringLiteral("zzzz qqq"));
    QCOMPARE(list->count(), 0);
    QVERIFY(dlg.findChild<QTextBrowser*>()->toPlainText().contains(QStringLiteral("No matches")));
}

void WorkflowTests::ampersandsInMenus() {
    AppService app;
    MainWindow win(app);
    int checked = 0;
    for (const auto& m : app.registry().list_all()) {
        const QString name = QString::fromStdString(m.display_name);
        if (!name.contains(QLatin1Char('&'))) continue;
        for (const auto* a : win.findChildren<QAction*>()) {
            QString shown = a->text();
            shown.replace(QStringLiteral("&&"), QStringLiteral("\x01")).remove(QLatin1Char('&'))
                 .replace(QStringLiteral("\x01"), QStringLiteral("&"));
            if (shown == name) { ++checked; break; }
        }
    }
    QVERIFY(checked > 0);
}

void WorkflowTests::settingsPersist() {
    Script script;
    QTemporaryDir dir;
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, dir.path());
    QCoreApplication::setOrganizationName(QStringLiteral("StatStudioTest"));
    const QString project = dir.filePath(QStringLiteral("a.stproj"));
    {
        AppService app;
        MainWindow win(app);
        win.loadSettings();
        script.exec = [](QDialog& d) {
            d.findChildren<QSpinBox*>().first()->setValue(9);
            d.findChild<QSpinBox*>(QStringLiteral("scriptTimeout"))->setValue(17);
            d.findChild<QLineEdit*>(QStringLiteral("randomSeed"))->setText(QStringLiteral("4294967311"));
            d.findChild<QDialogButtonBox*>()->button(QDialogButtonBox::Ok)->click();
            return d.result();
        };
        win.onPreferences();
        QVERIFY(win.saveProject(project));
    }
    AppService app;
    MainWindow win(app);
    win.loadSettings();
    QCOMPARE(app.session().preferences.significant_digits, 9);
    QCOMPARE(app.external_code().policy.timeout_seconds, 17);
    QCOMPARE(app.session().preferences.random_seed, std::uint64_t{4294967311});
    QVERIFY(!app.external_code().policy.allowed);
    QCOMPARE(QSettings().value(QStringLiteral("recentFiles")).toStringList(), QStringList{project});
    QVERIFY(win.onNewProject());
    QCOMPARE(app.session().preferences.significant_digits, 9);
}

void WorkflowTests::recovery() {
    Script script;
    QTemporaryDir dir;
    const QString kept = dir.filePath(QStringLiteral("copy"));
    {
        AppService app;
        put(app, 0, {Column::make_numeric("precious", {1, 2})});
        MainWindow win(app);
        win.enableAutosave(dir.path(), 3600000);
        win.autosaveNow();
        const auto files = QDir(dir.path()).entryList({QStringLiteral("*.stproj")});
        QCOMPARE(files.size(), 1);

        // A second window leaves the file of the running one alone.
        AppService other;
        MainWindow second(other);
        second.enableAutosave(dir.path(), 3600000);
        QVERIFY(script.questions.isEmpty());

        // "Crash": keep the file, then let the window clean up.
        QVERIFY(QFile::copy(dir.filePath(files[0]), kept));
        QVERIFY(win.saveProject(dir.filePath(QStringLiteral("saved.json"))));
        QVERIFY(QDir(dir.path()).entryList({QStringLiteral("*.stproj")}).isEmpty());
    }
    QVERIFY(QFile::rename(kept, dir.filePath(QStringLiteral("session-dead.stproj"))));
    AppService app;
    MainWindow win(app);
    script.choice = 0;
    win.enableAutosave(dir.path(), 3600000);
    QCOMPARE(script.questions.size(), 1);
    QCOMPARE(sheet(app).columns.at(0).name, std::string("precious"));
    QVERIFY(win.isWindowModified());
    QVERIFY(app.session().file_path.empty());
    QVERIFY(!QFile::exists(dir.filePath(QStringLiteral("session-dead.stproj"))));
}

QTEST_MAIN(WorkflowTests)
#include "test_workflows.moc"
