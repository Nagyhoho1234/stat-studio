#pragma once
// =============================================================================
//  st/ui/job_runner.hpp — Background jobs with a progress dialog and Cancel
// =============================================================================

#include "st/core/job.hpp"

#include <QObject>
#include <QPointer>
#include <QString>
#include <QTimer>
#include <QWidget>

#include <functional>
#include <memory>

class QDialog;
class QLabel;
class QProgressBar;

namespace st::ui {

// Runs `work` on its own thread and then `done` on the UI thread. The worker never
// touches a QObject; this object polls it. Deleting the Job, or its owner widget,
// requests cancellation and drops `done`, so `work` must own everything it uses.
class Job : public QObject {
public:
    // Deletes itself after calling `done`.
    static Job* start(QWidget* owner, const QString& title,
                      std::function<void(st::core::JobContext&)> work,
                      std::function<void()> done);
    ~Job() override;

    void cancel();

    // Waits until no worker is left; false on timeout.
    [[nodiscard]] static bool waitForAll(int timeoutMs);
    [[nodiscard]] static int activeWorkers();

private:
    struct State;

    Job(QWidget* owner, const QString& title);
    void poll();
    void showProgress();

    std::shared_ptr<State> state_;
    std::function<void()> done_;
    QWidget* owner_;
    QString title_;
    QTimer timer_;
    int polls_{0};
    QPointer<QDialog> dialog_;
    QPointer<QLabel> stage_;
    QPointer<QProgressBar> bar_;
};

}  // namespace st::ui
