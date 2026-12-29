// =============================================================================
//  tests/ui/test_r_scripts.cpp — R_EXEC through the application's own dialogs, with
//  the R installed on this computer. Without one the tests are reported as skipped.
// =============================================================================

#include "ui_script.hpp"

#include "st/ui/analysis_window.hpp"
#include "st/ui/job_runner.hpp"
#include "st/ui/main_window.hpp"
#include "st/ui/procedure_dialogs.hpp"

#include <QApplication>
#include <QElapsedTimer>
#include <QFile>
#include <QHeaderView>
#include <QPlainTextEdit>
#include <QProcess>
#include <QProgressBar>
#include <QSignalSpy>
#include <QStatusBar>
#include <QTableWidget>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QTextBrowser>
#include <QTimer>

using st::app::AppService;
using st::model::Column;
using namespace st::ui;
using namespace st::ui::test;

namespace {

struct InstalledR {
    QString path;
    bool ggplot{false};
};

// The newest R with ggplot2, or the newest one.
[[nodiscard]] const InstalledR& installedR() {
    static const InstalledR found = []() {
        InstalledR best;
        QStringList candidates = installedRscripts();
        const QString onPath = QStandardPaths::findExecutable(QStringLiteral("Rscript"));
        if (!onPath.isEmpty()) candidates.push_back(onPath);
        for (const auto& exe : candidates) {
            QProcess p;
            p.start(exe, {QStringLiteral("--vanilla"), QStringLiteral("-e"),
                          QStringLiteral("cat(requireNamespace('ggplot2', quietly = TRUE))")});
            if (!p.waitForFinished(60000)) continue;
            if (p.readAllStandardOutput().contains("TRUE")) return InstalledR{exe, true};
            if (best.path.isEmpty()) best.path = exe;
        }
        return best;
    }();
    return found;
}

// Goes the user's way to an R script: input dialog, Options..., OK, consent.
struct RUser {
    Script script;
    AppService app;
    MainWindow win{app};
    QString code;
    int consent{QDialog::Accepted};
    int consents{0};
    int inputDialogs{0};
    QString shown;     // text in the consent dialog
    QString kept;      // text in the options dialog when it came back

    RUser() {
        put(app, 0, {Column::make_numeric("v", {1, 2, 3, 4, 5}), Column::make_text("név", {"a", "b", "á", "b", "ő"})});
        app.external_code().policy.r_path = installedR().path.toStdString();
        script.exec = [this](QDialog& d) { return answer(d); };
    }

    int answer(QDialog& d) {
        if (auto* c = qobject_cast<ScriptConsentDialog*>(&d)) {
            ++consents;
            c->show();
            shown = c->findChild<QPlainTextEdit*>(QStringLiteral("scriptText"))->toPlainText();
            shot(*c, QStringLiteral("r-consent"));
            const QString label = consent == QDialog::Accepted ? QStringLiteral("Run Script") : QStringLiteral("Do Not Run");
            for (auto* b : c->findChildren<QPushButton*>()) if (b->text() == label) b->click();
            return c->result();
        }
        if (auto* o = qobject_cast<ProcedureOptionsDialog*>(&d)) {
            auto* edit = o->findChild<QPlainTextEdit*>(QStringLiteral("script"));
            kept = edit->toPlainText();
            edit->setPlainText(code);
            o->accept();
            return o->result();
        }
        auto* in = qobject_cast<ProcedureInputDialog*>(&d);
        if (!in) return QDialog::Rejected;
        const bool again = ++inputDialogs > 1;
        for (auto* b : in->findChildren<QPushButton*>()) if (b->text().contains(QStringLiteral("Options"))) b->click();
        if (again) return QDialog::Rejected;  // seen that it came back, leave
        in->accept();
        return in->result();
    }

    // True when results are shown, false when the run ended another way.
    [[nodiscard]] bool run(const QString& text, int timeoutMs = 60000) {
        code = text;
        inputDialogs = 0;
        kept.clear();
        script.warnings.clear();
        QSignalSpy opened(&win, &MainWindow::analysisOpened), failed(&win, &MainWindow::analysisFailed);
        win.launchProcedure("R_EXEC");
        (void)QTest::qWaitFor([&]() { return opened.count() + failed.count() > 0; }, timeoutMs);
        QCoreApplication::processEvents();
        return !opened.isEmpty();
    }
};

}  // namespace

#define NEED_R() \
    if (installedR().path.isEmpty()) QSKIP("R is not installed")

class RScriptTests : public QObject {
    Q_OBJECT
private slots:
    void rNeedsConsent();
    void rShowsTextTableAndPlot();
    void rErrorsAreShown();
    void rTimeoutAndCancel();
};

void RScriptTests::rNeedsConsent() {
    NEED_R();
    RUser user;
    QTemporaryDir dir;
    const QString proof = dir.filePath(QStringLiteral("ran.txt"));
    const QString code = QStringLiteral("writeLines('x', '%1')").arg(proof);
    user.consent = QDialog::Rejected;
    QVERIFY(!user.run(code));
    QCOMPARE(user.consents, 1);
    QCOMPARE(user.shown, code);
    QCOMPARE(user.inputDialogs, 2);  // back in the dialog
    QCOMPARE(user.kept, code);       // with the script still there
    QCOMPARE(Job::activeWorkers(), 0);
    QVERIFY(!QFile::exists(proof));
    QVERIFY(user.app.session().analyses.empty());

    user.consent = QDialog::Accepted;
    QVERIFY2(user.run(code), qPrintable(user.script.warnings.join(QLatin1Char('\n'))));
    QCOMPARE(user.consents, 2);
    QVERIFY(QFile::exists(proof));
    // Approved for this session: the same text is not asked about again.
    QVERIFY(user.run(code));
    QCOMPARE(user.consents, 2);
}

void RScriptTests::rShowsTextTableAndPlot() {
    NEED_R();
    RUser user;
    user.win.show();
    const bool gg = installedR().ggplot;
    const QString draw = gg ? QStringLiteral("library(ggplot2)\nprint(ggplot(data, aes(v, v)) + geom_point(colour = '#ff0000', size = 9))\n")
                            : QStringLiteral("plot(data$v, col = '#ff0000', pch = 19, cex = 4)\n");
    const QString code = QStringLiteral("cat('sum', sum(data$v), as.character(data[['n\u00E9v']][5]), '\\n')\n"
                                        "write.csv(data.frame(twice = data$v * 2), 'results.csv', row.names = FALSE)\n") + draw;
    QVERIFY2(user.run(code), qPrintable(user.script.warnings.join(QLatin1Char('\n'))));
    QCOMPARE(user.consents, 1);
    auto* aw = user.win.analysisWindows().at(0);
    shot(user.win, QStringLiteral("r-results"));
    QVERIFY(aw->findChild<QTextBrowser*>()->toPlainText().contains(QStringLiteral("sum 15 \u0151")));

    const QTableWidget* results = nullptr;
    for (const auto* t : aw->findChildren<QTableWidget*>()) {
        if (t->columnCount() == 1 && t->horizontalHeaderItem(0)->text() == QStringLiteral("twice")) results = t;
    }
    QVERIFY(results != nullptr);
    QCOMPARE(results->rowCount(), 5);
    QCOMPARE(results->item(4, 0)->text(), QStringLiteral("10"));

    const auto panes = aw->findChildren<ImagePane*>();
    QCOMPARE(panes.size(), 1);
    QVERIFY2(panes[0]->ok(), qPrintable(panes[0]->message()));
    const QImage& img = panes[0]->image();
    int red = 0;
    for (int x = 0; x < img.width(); x += 2) {
        for (int y = 0; y < img.height(); y += 2) {
            const QColor c = img.pixelColor(x, y);  // R on macOS writes 251, 0, 7 and a colour profile
            red += c.red() > 245 && c.green() < 10 && c.blue() < 10;
        }
    }
    QVERIFY(red > 100);

    // The results go back to the sheet.
    user.script.exec = [](QDialog& d) { d.accept(); return d.result(); };
    aw->onSaveResults();
    const auto* saved = sheet(user.app).column("twice");
    QVERIFY(saved != nullptr);
    QCOMPARE(saved->numeric, (std::vector<double>{2, 4, 6, 8, 10}));
    if (!gg) QSKIP("ggplot2 is not installed; a base R plot was tested instead");
}

void RScriptTests::rErrorsAreShown() {
    NEED_R();
    RUser user;
    for (const auto& [code, message] : {std::pair{"stop('bad thing')", "bad thing"}, {"x <- (", "unexpected end of input"}}) {
        QVERIFY(!user.run(QLatin1String(code)));
        QCOMPARE(user.script.warnings.size(), 1);
        QVERIFY2(user.script.warnings[0].contains(QLatin1String(message)), qPrintable(user.script.warnings[0]));
        QCOMPARE(user.inputDialogs, 2);
        QCOMPARE(user.kept, QLatin1String(code));
    }
    QVERIFY(user.app.session().analyses.empty());

    // A program that is not there
    user.app.external_code().policy.r_path = "C:/no/such/Rscript.exe";
    QVERIFY(!user.run(QStringLiteral("cat(1)")));
    QCOMPARE(user.script.warnings.size(), 1);
}

void RScriptTests::rTimeoutAndCancel() {
    NEED_R();
    RUser user;
    user.win.show();
    user.app.external_code().policy.timeout_seconds = 2;
    QElapsedTimer clock;
    clock.start();
    QVERIFY(!user.run(QStringLiteral("Sys.sleep(100)")));
    QVERIFY(clock.elapsed() < 30000);
    QCOMPARE(user.script.warnings.size(), 1);
    QVERIFY2(user.script.warnings[0].contains(QStringLiteral("2 s")), qPrintable(user.script.warnings[0]));

    user.app.external_code().policy.timeout_seconds = 100;
    auto* timer = new QTimer(&user.win);
    connect(timer, &QTimer::timeout, &user.win, [&, timer]() {
        for (auto* bar : user.win.findChildren<QProgressBar*>()) {
            shot(*bar->window(), QStringLiteral("progress"));
            bar->window()->findChild<QPushButton*>()->click();
            timer->stop();
        }
    });
    timer->start(100);
    clock.restart();
    QVERIFY(!user.run(QStringLiteral("Sys.sleep(99)")));
    QVERIFY(clock.elapsed() < 30000);
    QVERIFY(user.script.warnings.isEmpty());  // the user knows
    QCOMPARE(user.win.statusBar()->currentMessage(), QStringLiteral("Interface to R - Execute Script was cancelled"));
    QVERIFY(Job::waitForAll(10000));
    QVERIFY(user.app.session().analyses.empty());
}

QTEST_MAIN(RScriptTests)
#include "test_r_scripts.moc"
