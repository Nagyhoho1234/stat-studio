// =============================================================================
//  StatStudio — Qt 6 Desktop Application Entry Point
// =============================================================================

#include "st/app/app_service.hpp"
#include "st/ui/job_runner.hpp"
#include "st/ui/main_window.hpp"
#include "st/ui/prompts.hpp"

#include <QApplication>
#include <QDir>
#include <QStandardPaths>
#include <QTimer>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string_view>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

constexpr int kAutosaveMs = 2 * 60 * 1000;
constexpr int kWorkerGraceMs = 3000;

// Last resort: an exception from an event handler must not end the program.
class Application : public QApplication {
public:
    using QApplication::QApplication;

    bool notify(QObject* receiver, QEvent* event) override {
        try {
            return QApplication::notify(receiver, event);
        } catch (const std::exception& e) {
            report(QString::fromUtf8(e.what()));
        } catch (...) {
            report(QStringLiteral("unknown error"));
        }
        return false;
    }

private:
    void report(const QString& what) {
        if (reporting_) return;
        reporting_ = true;
        st::ui::prompts().warn(activeWindow(), QStringLiteral("Unexpected Error"),
                               QStringLiteral("The last action failed: %1\n\nYou can continue, but save your work "
                                              "under a new name.").arg(what));
        reporting_ = false;
    }
    bool reporting_{false};
};

// The program has no console of its own. For --self-test use the caller's, unless
// the output is already redirected.
void attachConsole() {
#ifdef _WIN32
    const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    if (out != nullptr && out != INVALID_HANDLE_VALUE && GetFileType(out) != FILE_TYPE_UNKNOWN) return;
    if (AttachConsole(ATTACH_PARENT_PROCESS)) {
        FILE* f = nullptr;
        (void)freopen_s(&f, "CONOUT$", "w", stdout);
        (void)freopen_s(&f, "CONOUT$", "w", stderr);
    }
#endif
}

int run(int argc, char** argv) {
    bool selfTest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--self-test") selfTest = true;
    }

    Application app(argc, argv);
    app.setApplicationName(QStringLiteral("StatStudio"));

    st::app::AppService service;
    st::ui::MainWindow window(service);

    if (selfTest) {
        attachConsole();
        QString report;
        const bool ok = window.runSelfTest(&report);
        std::fputs(report.toUtf8().constData(), stdout);
        std::fflush(stdout);
        return ok ? 0 : 1;
    }

    // From here on settings are read and written (see appSettings()).
    app.setOrganizationName(QStringLiteral("StatStudio"));
    window.loadSettings();
    window.show();
    // After the first paint: both may ask questions.
    const QStringList args = QApplication::arguments().mid(1);
    QTimer::singleShot(0, &window, [&window, args]() {
        const QString data = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
        window.enableAutosave(QDir(data).filePath(QStringLiteral("recovery")), kAutosaveMs);
        for (const auto& a : args) {
            if (!a.startsWith(QStringLiteral("--"))) {
                (void)window.openPath(a);
                break;
            }
        }
    });
    return app.exec();
}

}  // namespace

int main(int argc, char** argv) {
    int rc = 1;
    try {
        rc = run(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "StatStudio: %s\n", e.what());
    } catch (...) {
        std::fputs("StatStudio: unexpected failure\n", stderr);
    }
    // A cancelled analysis may take a while to notice; do not run the global
    // destructors under it.
    if (!st::ui::Job::waitForAll(kWorkerGraceMs)) std::_Exit(rc);
    return rc;
}
