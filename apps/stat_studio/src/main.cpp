// =============================================================================
//  StatStudio — Qt 6 Desktop Application Entry Point
// =============================================================================

#include "st/app/app_service.hpp"
#include "st/ui/main_window.hpp"

#include <QApplication>

#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    bool selfTest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--self-test") {
            selfTest = true;
        }
    }

    QApplication app(argc, argv);
    app.setApplicationName(QStringLiteral("StatStudio"));
    app.setOrganizationName(QStringLiteral("StatStudio"));

    st::app::AppService service;
    st::ui::MainWindow window(service);

    if (selfTest) {
        QString report;
        const bool ok = window.runSelfTest(&report);
        std::cout << report.toStdString();
        return ok ? 0 : 1;
    }

    window.show();
    return app.exec();
}
