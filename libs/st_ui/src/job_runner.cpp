#include "st/ui/job_runner.hpp"

#include <QDialog>
#include <QLabel>
#include <QProgressBar>
#include <QPushButton>
#include <QVBoxLayout>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace st::ui {

namespace {

constexpr int kPollMs = 20;
constexpr int kPollsBeforeDialog = 15;  // about 300 ms

struct Workers {
    std::mutex m;
    std::condition_variable cv;
    int active{0};
};

Workers& workers() {
    static Workers* w = new Workers;  // never destroyed: detached threads may outlive main()
    return *w;
}

}  // namespace

struct Job::State {
    st::core::JobContext context;
    std::atomic<bool> finished{false};
    std::atomic<double> progress{-1.0};
    std::mutex m;
    std::string stage;
};

Job::Job(QWidget* owner, const QString& title)
    : QObject(owner), state_(std::make_shared<State>()), owner_(owner), title_(title) {}

Job* Job::start(QWidget* owner, const QString& title,
                std::function<void(st::core::JobContext&)> work, std::function<void()> done) {
    auto* job = new Job(owner, title);
    job->done_ = std::move(done);
    auto state = job->state_;
    // A plain pointer: the callback lives inside the State it writes to.
    State* s = state.get();
    state->context.set_progress_callback([s](double f, std::string_view stage) {
        s->progress.store(f);
        const std::lock_guard lock(s->m);
        s->stage.assign(stage);
    });
    {
        const std::lock_guard lock(workers().m);
        ++workers().active;
    }
    try {
        std::thread([state, work = std::move(work)]() mutable {
            try {
                work(state->context);
            } catch (...) {
                // `work` reports its own errors; without a result `done` sees none.
            }
            work = nullptr;
            state->finished.store(true);
            state.reset();
            const std::lock_guard lock(workers().m);
            --workers().active;
            workers().cv.notify_all();
        }).detach();
    } catch (...) {
        {
            const std::lock_guard lock(workers().m);
            --workers().active;
        }
        delete job;
        throw;
    }
    connect(&job->timer_, &QTimer::timeout, job, &Job::poll);
    job->timer_.start(kPollMs);
    return job;
}

Job::~Job() {
    state_->context.request_cancel();
    delete dialog_;
}

void Job::cancel() {
    state_->context.request_cancel();
    if (stage_) stage_->setText(QStringLiteral("Cancelling..."));
}

void Job::poll() {
    if (state_->finished.load()) {
        timer_.stop();
        delete dialog_;
        deleteLater();
        // `done` may delete the owner, and this object with it.
        const auto done = std::move(done_);
        if (done) done();
        return;
    }
    if (++polls_ == kPollsBeforeDialog) showProgress();
    if (!dialog_ || state_->context.is_cancelled()) return;
    const double f = state_->progress.load();
    if (f >= 0.0) {
        bar_->setRange(0, 100);
        bar_->setValue(static_cast<int>(std::clamp(f, 0.0, 1.0) * 100.0));
    }
    const std::lock_guard lock(state_->m);
    if (!state_->stage.empty()) stage_->setText(QString::fromStdString(state_->stage));
}

void Job::showProgress() {
    dialog_ = new QDialog(owner_);
    dialog_->setWindowTitle(title_);
    dialog_->setWindowModality(Qt::WindowModal);
    dialog_->setMinimumWidth(360);
    auto* layout = new QVBoxLayout(dialog_);
    stage_ = new QLabel(QStringLiteral("Calculating..."), dialog_);
    stage_->setTextFormat(Qt::PlainText);
    bar_ = new QProgressBar(dialog_);
    bar_->setRange(0, 0);
    auto* button = new QPushButton(QStringLiteral("Cancel"), dialog_);
    layout->addWidget(stage_);
    layout->addWidget(bar_);
    layout->addWidget(button, 0, Qt::AlignRight);
    connect(button, &QPushButton::clicked, this, &Job::cancel);
    // Escape and the close box hide the dialog; the job must not go on unseen.
    connect(dialog_, &QDialog::rejected, this, &Job::cancel);
    dialog_->show();
}

bool Job::waitForAll(int timeoutMs) {
    std::unique_lock lock(workers().m);
    return workers().cv.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                                 [] { return workers().active == 0; });
}

int Job::activeWorkers() {
    const std::lock_guard lock(workers().m);
    return workers().active;
}

}  // namespace st::ui
