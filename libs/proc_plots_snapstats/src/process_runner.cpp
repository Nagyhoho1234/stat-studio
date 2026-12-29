#include "process_runner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string_view>
#include <system_error>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

namespace st::proc {
namespace fs = std::filesystem;
using st::core::ErrorCode;
using st::core::make_error;

namespace {

using Clock = std::chrono::steady_clock;

// Keeps the first `limit` bytes and counts the rest as truncated.
struct Capture {
    std::string text;
    std::size_t limit{0};
    bool truncated{false};

    void append(const char* data, std::size_t n) {
        const std::size_t room = limit - text.size();
        text.append(data, std::min(n, room));
        truncated = truncated || n > room;
    }
};

std::string finish_text(const Capture& c) {
    std::string raw;
    raw.reserve(c.text.size());
    for (std::size_t i = 0; i < c.text.size(); ++i) {
        if (c.text[i] == '\r' && i + 1 < c.text.size() && c.text[i + 1] == '\n') continue;
        raw += c.text[i];
    }
    return utf8_clean(raw);
}

fs::path from_utf8(const std::string& s) {
    return fs::path(std::u8string(s.begin(), s.end()));
}

bool is_program(const fs::path& p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return false;
#ifdef _WIN32
    return fs::file_size(p, ec) > 0 && !ec;  // Store alias stubs are empty
#else
    return ::access(p.c_str(), X_OK) == 0;
#endif
}

}  // namespace

std::string utf8_native(const fs::path& p) {
    const auto u = p.u8string();
    return {u.begin(), u.end()};
}

std::string utf8_clean(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    std::size_t i = 0;
    while (i < s.size()) {
        const auto b = static_cast<unsigned char>(s[i]);
        std::size_t len = b < 0x80 ? 1 : (b >= 0xC2 && b < 0xE0) ? 2 : (b >= 0xE0 && b < 0xF0) ? 3 : (b >= 0xF0 && b < 0xF5) ? 4 : 0;
        bool good = len > 0 && i + len <= s.size() && b != 0;
        for (std::size_t j = 1; good && j < len; ++j) good = (static_cast<unsigned char>(s[i + j]) & 0xC0) == 0x80;
        if (good && len > 2) {
            const auto c = static_cast<unsigned char>(s[i + 1]);
            // Overlong forms, surrogates and values above U+10FFFF.
            if ((b == 0xE0 && c < 0xA0) || (b == 0xED && c > 0x9F) || (b == 0xF0 && c < 0x90) || (b == 0xF4 && c > 0x8F)) good = false;
        }
        if (good) {
            out.append(s, i, len);
            i += len;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out;
}

std::string random_hex() {
    static constexpr char kHex[] = "0123456789abcdef";
    std::random_device rd;
    std::string s;
    for (int i = 0; i < 4; ++i) {
        const auto v = static_cast<std::uint32_t>(rd());
        for (int k = 0; k < 8; ++k) s += kHex[(v >> (4 * k)) & 0xFu];
    }
    return s;
}

TempFolder::TempFolder(fs::path base) {
    std::error_code ec;
    if (base.empty()) base = fs::temp_directory_path(ec);
    if (ec) return;
    for (int attempt = 0; attempt < 10; ++attempt) {
        const fs::path p = base / ("statstudio-" + random_hex());
#ifdef _WIN32
        const bool created = fs::create_directory(p, ec);  // inherits the per-user permissions of %TEMP%
#else
        const bool created = ::mkdir(p.c_str(), 0700) == 0;
#endif
        if (created) {
            path_ = p;
            return;
        }
    }
}

TempFolder::~TempFolder() {
    if (path_.empty()) return;
    // A killed process may hold its files for a moment longer.
    for (int attempt = 0; attempt < 40; ++attempt) {
        std::error_code ec;
        fs::remove_all(path_, ec);
        if (!ec) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

#ifdef _WIN32
// ============================================================================
// Windows
// ============================================================================
namespace {

class Handle {
public:
    Handle() = default;
    explicit Handle(HANDLE h) : h_(h) {}
    ~Handle() { reset(); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    void reset(HANDLE h = nullptr) {
        if (valid()) CloseHandle(h_);
        h_ = h;
    }
    [[nodiscard]] HANDLE get() const { return h_; }
    [[nodiscard]] bool valid() const { return h_ != nullptr && h_ != INVALID_HANDLE_VALUE; }

private:
    HANDLE h_{nullptr};
};

std::wstring widen(const std::string& s) {
    return from_utf8(s).wstring();
}

// Quoting rules of CommandLineToArgvW and the Microsoft C runtime.
void append_quoted(std::wstring& cmd, const std::wstring& arg) {
    if (!cmd.empty()) cmd += L' ';
    cmd += L'"';
    std::size_t slashes = 0;
    for (const wchar_t ch : arg) {
        if (ch == L'\\') {
            ++slashes;
            continue;
        }
        cmd.append(ch == L'"' ? 2 * slashes + 1 : slashes, L'\\');
        slashes = 0;
        cmd += ch;
    }
    cmd.append(2 * slashes, L'\\');
    cmd += L'"';
}

struct NoCase {
    bool operator()(const std::wstring& a, const std::wstring& b) const {
        return CompareStringOrdinal(a.c_str(), -1, b.c_str(), -1, TRUE) == CSTR_LESS_THAN;
    }
};

std::wstring environment_block(const std::vector<std::pair<std::string, std::string>>& extra) {
    std::map<std::wstring, std::wstring, NoCase> vars;
    if (wchar_t* all = GetEnvironmentStringsW()) {
        for (const wchar_t* p = all; *p; p += std::wcslen(p) + 1) {
            const std::wstring entry = p;
            const auto eq = entry.find(L'=', 1);  // names such as "=C:" start with '='
            if (eq != std::wstring::npos) vars[entry.substr(0, eq)] = entry.substr(eq + 1);
        }
        FreeEnvironmentStringsW(all);
    }
    for (const auto& [k, v] : extra) vars[widen(k)] = widen(v);
    std::wstring block;
    for (const auto& [k, v] : vars) {
        block += k + L'=' + v;
        block += L'\0';
    }
    block += L'\0';
    return block;
}

std::string windows_error(DWORD code) {
    return std::system_category().message(static_cast<int>(code));
}

bool make_pipe(Handle& read_end, Handle& write_end) {
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE r = nullptr, w = nullptr;
    if (!CreatePipe(&r, &w, &sa, 0)) return false;
    read_end.reset(r);
    write_end.reset(w);
    return SetHandleInformation(r, HANDLE_FLAG_INHERIT, 0) != 0;
}

void drain(HANDLE pipe, Capture& cap) {
    std::array<char, 65536> buf{};
    DWORD got = 0;
    while (ReadFile(pipe, buf.data(), static_cast<DWORD>(buf.size()), &got, nullptr) && got > 0) cap.append(buf.data(), got);
}

// Restricts inheritance to the three standard handles.
class AttributeList {
public:
    explicit AttributeList(std::array<HANDLE, 3>& handles) {
        SIZE_T bytes = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &bytes);
        memory_.resize(bytes);
        auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(memory_.data());
        if (!InitializeProcThreadAttributeList(list, 1, 0, &bytes)) return;
        list_ = list;
        ok_ = UpdateProcThreadAttribute(list_, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles.data(),
                                        handles.size() * sizeof(HANDLE), nullptr, nullptr) != 0;
    }
    ~AttributeList() {
        if (list_) DeleteProcThreadAttributeList(list_);
    }
    AttributeList(const AttributeList&) = delete;
    AttributeList& operator=(const AttributeList&) = delete;
    [[nodiscard]] bool ok() const { return ok_; }
    [[nodiscard]] LPPROC_THREAD_ATTRIBUTE_LIST get() const { return list_; }

private:
    std::vector<unsigned char> memory_;
    LPPROC_THREAD_ATTRIBUTE_LIST list_{nullptr};
    bool ok_{false};
};

void kill_job(HANDLE job) {
    TerminateJobObject(job, 1);
    // Termination is asynchronous; wait so that the temporary folder can be removed.
    for (int i = 0; i < 100; ++i) {
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION info{};
        if (!QueryInformationJobObject(job, JobObjectBasicAccountingInformation, &info, sizeof(info), nullptr) ||
            info.ActiveProcesses == 0) {
            return;
        }
        Sleep(20);
    }
}

}  // namespace

st::core::Result<ProcessResult> run_process(const ProcessSpec& spec, const st::core::JobContext& job) {
    auto fail = [&](const char* what) {
        const DWORD code = GetLastError();
        return make_error(ErrorCode::ScriptError, std::string(what) + " " + utf8_native(spec.executable) + ": " + windows_error(code));
    };

    Handle out_r, out_w, err_r, err_w;
    if (!make_pipe(out_r, out_w) || !make_pipe(err_r, err_w)) return fail("Cannot create pipes for");
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    Handle nul(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr));
    if (!nul.valid()) return fail("Cannot open the NUL device for");

    Handle job_object(CreateJobObjectW(nullptr, nullptr));
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
    if (!job_object.valid() ||
        !SetInformationJobObject(job_object.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits))) {
        return fail("Cannot create a job object for");
    }

    std::array<HANDLE, 3> inherited = {nul.get(), out_w.get(), err_w.get()};
    const AttributeList attributes(inherited);
    if (!attributes.ok()) return fail("Cannot prepare the handles for");

    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = nul.get();
    si.StartupInfo.hStdOutput = out_w.get();
    si.StartupInfo.hStdError = err_w.get();
    si.lpAttributeList = attributes.get();

    std::wstring cmd;
    append_quoted(cmd, spec.executable.wstring());
    for (const auto& a : spec.arguments) append_quoted(cmd, widen(a));
    std::wstring env = environment_block(spec.environment);

    PROCESS_INFORMATION pi{};
    // Suspended until it is in the job, so no child can escape.
    if (!CreateProcessW(spec.executable.c_str(), cmd.data(), nullptr, nullptr, TRUE,
                        CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
                        env.data(), spec.working_dir.c_str(), &si.StartupInfo, &pi)) {
        return fail("Cannot start");
    }
    Handle process(pi.hProcess), thread(pi.hThread);
    if (!AssignProcessToJobObject(job_object.get(), process.get())) {
        const auto e = fail("Cannot control");
        TerminateProcess(process.get(), 1);
        return e;
    }
    out_w.reset();
    err_w.reset();

    Capture out, err;
    out.limit = err.limit = spec.capture_limit;
    out.text.reserve(std::min<std::size_t>(spec.capture_limit, 65536));
    ProcessResult result;
    {
        std::jthread read_out(drain, out_r.get(), std::ref(out));
        std::jthread read_err(drain, err_r.get(), std::ref(err));
        const auto deadline = Clock::now() + std::chrono::seconds(spec.timeout_seconds);
        ResumeThread(thread.get());
        while (WaitForSingleObject(process.get(), 50) == WAIT_TIMEOUT) {
            if (job.is_cancelled()) break;
            if (Clock::now() >= deadline) {
                result.timed_out = true;
                break;
            }
        }
        if (!result.timed_out && !job.is_cancelled()) {
            DWORD code = 0;
            GetExitCodeProcess(process.get(), &code);
            result.exit_code = static_cast<int>(code);
        }
        // Also ends children the script left behind; they would keep the pipes open.
        kill_job(job_object.get());
    }
    result.out_text = finish_text(out);
    result.err_text = finish_text(err);
    result.out_truncated = out.truncated;
    result.err_truncated = err.truncated;
    return result;
}

#else
// ============================================================================
// POSIX
// ============================================================================
namespace {

struct Fd {
    int fd{-1};
    ~Fd() { reset(); }
    void reset() {
        if (fd >= 0) ::close(fd);
        fd = -1;
    }
};

bool make_pipe(Fd& r, Fd& w) {
    int p[2];
    if (::pipe(p) != 0) return false;
    r.fd = p[0];
    w.fd = p[1];
    return ::fcntl(r.fd, F_SETFD, FD_CLOEXEC) == 0 && ::fcntl(w.fd, F_SETFD, FD_CLOEXEC) == 0;
}

}  // namespace

st::core::Result<ProcessResult> run_process(const ProcessSpec& spec, const st::core::JobContext& job) {
    auto fail = [&](const char* what, int code) {
        return make_error(ErrorCode::ScriptError, std::string(what) + " " + utf8_native(spec.executable) + ": " + std::strerror(code));
    };
    Fd out_r, out_w, err_r, err_w, status_r, status_w;
    if (!make_pipe(out_r, out_w) || !make_pipe(err_r, err_w) || !make_pipe(status_r, status_w)) return fail("Cannot create pipes for", errno);

    // Everything that allocates is prepared before fork().
    std::map<std::string, std::string> vars;
    for (char** e = environ; e && *e; ++e) {
        const std::string entry = *e;
        const auto eq = entry.find('=');
        if (eq != std::string::npos) vars[entry.substr(0, eq)] = entry.substr(eq + 1);
    }
    for (const auto& [k, v] : spec.environment) vars[k] = v;
    std::vector<std::string> env_text, arg_text = {spec.executable.string()};
    for (const auto& [k, v] : vars) env_text.push_back(k + "=" + v);
    arg_text.insert(arg_text.end(), spec.arguments.begin(), spec.arguments.end());
    std::vector<char*> envp, argv;
    for (auto& s : env_text) envp.push_back(s.data());
    for (auto& s : arg_text) argv.push_back(s.data());
    envp.push_back(nullptr);
    argv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid < 0) return fail("Cannot start", errno);
    if (pid == 0) {
        ::setpgid(0, 0);
        const int nul = ::open("/dev/null", O_RDONLY);
        if (nul >= 0 && ::dup2(nul, 0) >= 0 && ::dup2(out_w.fd, 1) >= 0 && ::dup2(err_w.fd, 2) >= 0 &&
            ::chdir(spec.working_dir.c_str()) == 0) {
            const long max_fd = ::sysconf(_SC_OPEN_MAX);
            for (int fd = 3; fd < (max_fd > 0 && max_fd < 65536 ? static_cast<int>(max_fd) : 65536); ++fd) {
                if (fd != status_w.fd) ::close(fd);
            }
            ::execve(argv[0], argv.data(), envp.data());
        }
        const int code = errno;
        const auto ignored = ::write(status_w.fd, &code, sizeof(code));
        (void)ignored;
        ::_exit(127);
    }
    ::setpgid(pid, pid);
    out_w.reset();
    err_w.reset();
    status_w.reset();
    int start_error = 0;
    if (::read(status_r.fd, &start_error, sizeof(start_error)) == static_cast<ssize_t>(sizeof(start_error))) {
        ::waitpid(pid, nullptr, 0);
        return fail("Cannot start", start_error);
    }

    Capture out, err;
    out.limit = err.limit = spec.capture_limit;
    ProcessResult result;
    const auto deadline = Clock::now() + std::chrono::seconds(spec.timeout_seconds);
    bool exited = false, killed = false;
    int status = 0;
    std::array<char, 65536> buf{};
    while (out_r.fd >= 0 || err_r.fd >= 0 || !exited) {
        pollfd fds[2] = {{out_r.fd, POLLIN, 0}, {err_r.fd, POLLIN, 0}};
        ::poll(fds, 2, 50);
        for (int i = 0; i < 2; ++i) {
            Fd& f = i == 0 ? out_r : err_r;
            if (f.fd < 0 || fds[i].revents == 0) continue;
            const ssize_t got = ::read(f.fd, buf.data(), buf.size());
            if (got > 0) (i == 0 ? out : err).append(buf.data(), static_cast<std::size_t>(got));
            else if (got == 0 || errno != EINTR) f.reset();
        }
        if (!exited && ::waitpid(pid, &status, WNOHANG) == pid) exited = true;
        if (!killed) {
            const bool late = !exited && Clock::now() >= deadline;
            if (exited || late || job.is_cancelled()) {
                result.timed_out = late && !job.is_cancelled();
                ::kill(-pid, SIGKILL);  // the whole group, including children left behind
                killed = true;
            }
        }
    }
    if (!result.timed_out) result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    result.out_text = finish_text(out);
    result.err_text = finish_text(err);
    result.out_truncated = out.truncated;
    result.err_truncated = err.truncated;
    return result;
}
#endif

// ============================================================================
// Interpreter search
// ============================================================================
namespace {

std::vector<fs::path> path_folders() {
    std::vector<fs::path> dirs;
#ifdef _WIN32
    const DWORD need = GetEnvironmentVariableW(L"PATH", nullptr, 0);
    std::wstring all(need, L'\0');
    if (need > 0) all.resize(GetEnvironmentVariableW(L"PATH", all.data(), need));
    constexpr wchar_t kSep = L';';
#else
    const char* raw = std::getenv("PATH");
    const std::string all = raw ? raw : "";
    constexpr char kSep = ':';
#endif
    std::size_t start = 0;
    while (start <= all.size()) {
        const auto end = std::min(all.find(kSep, start), all.size());
        auto item = all.substr(start, end - start);
        std::erase(item, static_cast<fs::path::value_type>('"'));
        // "." and other relative entries would mean the current folder.
        if (fs::path p(item); p.is_absolute()) dirs.push_back(std::move(p));
        start = end + 1;
    }
    return dirs;
}

bool in_store_alias_folder([[maybe_unused]] const fs::path& dir) {
#ifdef _WIN32
    fs::path d = dir;
    if (!d.has_filename()) d = d.parent_path();
    return CompareStringOrdinal(d.filename().c_str(), -1, L"WindowsApps", -1, TRUE) == CSTR_EQUAL;
#else
    return false;
#endif
}

fs::path search_path(std::initializer_list<const char*> names) {
    for (const auto& dir : path_folders()) {
        if (in_store_alias_folder(dir)) continue;
        for (const char* name : names) {
            const fs::path p = dir / name;
            if (is_program(p)) return p;
        }
    }
    return {};
}

st::core::Result<fs::path> check_configured(const std::string& configured, const std::string& what) {
    const fs::path p = from_utf8(configured);
#ifdef _WIN32
    // Batch files would go through cmd.exe.
    const bool right_kind = CompareStringOrdinal(p.extension().c_str(), -1, L".exe", -1, TRUE) == CSTR_EQUAL;
#else
    const bool right_kind = true;
#endif
    if (!p.is_absolute() || !right_kind || !is_program(p)) {
        return make_error(ErrorCode::FileNotFound, "The configured " + what + " path is not the full path of a program: " + configured);
    }
    return p;
}

#ifdef _WIN32
fs::path r_from_registry() {
    for (const HKEY root : {HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE}) {
        for (const wchar_t* key : {L"SOFTWARE\\R-core\\R", L"SOFTWARE\\R-core\\R64"}) {
            wchar_t buf[1024];
            DWORD bytes = sizeof(buf);
            if (RegGetValueW(root, key, L"InstallPath", RRF_RT_REG_SZ | RRF_SUBKEY_WOW6464KEY, nullptr, buf, &bytes) != ERROR_SUCCESS) continue;
            const fs::path p = fs::path(buf) / "bin" / "Rscript.exe";
            if (p.is_absolute() && is_program(p)) return p;
        }
    }
    return {};
}

fs::path r_from_program_files() {
    wchar_t buf[1024];
    const DWORD n = GetEnvironmentVariableW(L"ProgramFiles", buf, 1024);
    if (n == 0 || n >= 1024) return {};
    fs::path best;
    std::array<int, 3> best_version{-1, -1, -1};
    std::error_code ec;
    for (fs::directory_iterator it(fs::path(buf) / "R", ec), end; !ec && it != end; it.increment(ec)) {
        std::array<int, 3> v{0, 0, 0};
        if (std::swscanf(it->path().filename().c_str(), L"R-%d.%d.%d", &v[0], &v[1], &v[2]) != 3) continue;
        const fs::path p = it->path() / "bin" / "Rscript.exe";
        if (v > best_version && is_program(p)) {
            best = p;
            best_version = v;
        }
    }
    return best;
}
#endif

}  // namespace

st::core::Result<fs::path> find_python(const std::string& configured) {
    if (!configured.empty()) return check_configured(configured, "Python");
#ifdef _WIN32
    fs::path p = search_path({"python.exe", "python3.exe"});
#else
    fs::path p = search_path({"python3", "python"});
#endif
    if (p.empty()) {
        return make_error(ErrorCode::FileNotFound,
                          "Python was not found. Set the Python path in Preferences, or use --python PATH on the command line.");
    }
    return p;
}

st::core::Result<fs::path> find_rscript(const std::string& configured) {
    if (!configured.empty()) return check_configured(configured, "Rscript");
#ifdef _WIN32
    fs::path p = search_path({"Rscript.exe"});
    if (p.empty()) p = r_from_registry();
    if (p.empty()) p = r_from_program_files();
#else
    fs::path p = search_path({"Rscript"});
#endif
    if (p.empty()) {
        return make_error(ErrorCode::FileNotFound,
                          "R was not found. Set the path of Rscript in Preferences, or use --rscript PATH on the command line.");
    }
    return p;
}

}  // namespace st::proc
