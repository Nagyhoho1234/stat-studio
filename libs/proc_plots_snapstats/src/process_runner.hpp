#pragma once
// Runs an interpreter without a shell. Nothing here decides whether a script may run: callers check
// ProcedureRequest::external_code first.

#include "st/core/job.hpp"
#include "st/core/types.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace st::proc {

struct ProcessSpec {
    std::filesystem::path executable;  // absolute
    std::vector<std::string> arguments;  // UTF-8, without argv[0]
    std::filesystem::path working_dir;
    std::vector<std::pair<std::string, std::string>> environment;  // added to / replacing the inherited one
    int timeout_seconds{60};
    std::size_t capture_limit{4u * 1024u * 1024u};  // per stream; the rest is read and discarded
};

struct ProcessResult {
    int exit_code{-1};
    bool timed_out{false};
    std::string out_text;  // valid UTF-8, "\n" line ends
    std::string err_text;
    bool out_truncated{false};
    bool err_truncated{false};
};

// Waits for the process. On timeout or cancellation the whole process tree is killed; leftover child
// processes are killed on normal exit too. Cancellation is reported through job.is_cancelled().
[[nodiscard]] st::core::Result<ProcessResult> run_process(const ProcessSpec& spec, const st::core::JobContext& job);

// Absolute path of the interpreter: `configured` when not empty, otherwise PATH (and for R the registry and
// Program Files). Relative PATH entries, the current folder and Microsoft Store alias stubs are skipped.
[[nodiscard]] st::core::Result<std::filesystem::path> find_python(const std::string& configured);
[[nodiscard]] st::core::Result<std::filesystem::path> find_rscript(const std::string& configured);

// New empty folder below the system temporary folder, removed with its contents by the destructor.
class TempFolder {
public:
    explicit TempFolder(std::filesystem::path base = {});  // empty: the usual place for temporary files
    ~TempFolder();
    TempFolder(const TempFolder&) = delete;
    TempFolder& operator=(const TempFolder&) = delete;
    [[nodiscard]] bool ok() const noexcept { return !path_.empty(); }
    [[nodiscard]] const std::filesystem::path& path() const noexcept { return path_; }

private:
    std::filesystem::path path_;
};

[[nodiscard]] std::string random_hex();  // 32 digits, for file names nobody can predict
[[nodiscard]] std::string utf8_native(const std::filesystem::path& p);  // native separators
[[nodiscard]] std::string utf8_clean(const std::string& s);             // invalid bytes become U+FFFD

}  // namespace st::proc
