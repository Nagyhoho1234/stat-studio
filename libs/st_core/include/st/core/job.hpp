#pragma once
// =============================================================================
//  st/core/job.hpp — cancellable progress & thread budget (matches gs_core)
// =============================================================================

#include <atomic>
#include <cstdint>
#include <functional>
#include <string_view>
#include <utility>

namespace st::core {

using ProgressCallback = std::function<void(double, std::string_view)>;

class JobContext {
public:
    explicit JobContext(uint32_t max_threads = 0) : max_threads_(max_threads) {}

    JobContext(const JobContext&) = delete;
    JobContext& operator=(const JobContext&) = delete;

    void request_cancel() noexcept { cancelled_.store(true, std::memory_order_relaxed); }
    [[nodiscard]] bool is_cancelled() const noexcept {
        return cancelled_.load(std::memory_order_relaxed);
    }
    [[nodiscard]] uint32_t max_threads() const noexcept { return max_threads_; }

    void report_progress(double fraction_0_to_1, std::string_view stage = {}) const {
        if (on_progress_) on_progress_(fraction_0_to_1, stage);
    }
    void set_progress_callback(ProgressCallback cb) { on_progress_ = std::move(cb); }
    [[nodiscard]] bool has_progress_callback() const noexcept {
        return static_cast<bool>(on_progress_);
    }

private:
    std::atomic<bool> cancelled_{false};
    uint32_t max_threads_{0};
    ProgressCallback on_progress_;
};

}  // namespace st::core
