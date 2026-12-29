#include "file_util.hpp"

#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <system_error>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

namespace st::io::detail {

namespace fs = std::filesystem;
using st::core::ErrorCode;
using st::core::make_error;
using st::core::Result;

namespace {

[[nodiscard]] std::FILE* open_for_writing(const fs::path& path) {
#ifdef _WIN32
    std::FILE* f = nullptr;
    return _wfopen_s(&f, path.c_str(), L"wbx") == 0 ? f : nullptr;
#else
    return std::fopen(path.c_str(), "wbx");
#endif
}

[[nodiscard]] bool flush_to_disk(std::FILE* f) {
    if (std::fflush(f) != 0) return false;
#ifdef _WIN32
    return _commit(_fileno(f)) == 0;
#else
    return ::fsync(::fileno(f)) == 0;
#endif
}

}  // namespace

std::string path_to_utf8(const fs::path& path) {
    const std::u8string u8 = path.u8string();
    return {reinterpret_cast<const char*>(u8.data()), u8.size()};
}

Result<std::string> read_entire_file(const fs::path& path) {
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        return make_error(ErrorCode::FileNotFound, "File not found: " + path_to_utf8(path));
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return make_error(ErrorCode::IoError, "Failed to open file for reading: " + path_to_utf8(path));
    }
    std::ostringstream oss;
    if (ifs.peek() != std::ifstream::traits_type::eof()) oss << ifs.rdbuf();
    if (ifs.bad() || oss.bad()) {
        return make_error(ErrorCode::IoError, "I/O error while reading file: " + path_to_utf8(path));
    }
    return std::move(oss).str();
}

Result<void> write_file_atomic(const fs::path& path, std::string_view content) {
    std::error_code ec;
    fs::path target = path;
    if (fs::is_symlink(target, ec)) {  // replace the file, not the link to it
        const fs::path resolved = fs::canonical(target, ec);
        if (!ec) target = resolved;
    }

    std::random_device rd;
    fs::path tmp = target;
    tmp += "." + std::to_string(rd()) + ".tmp";

    std::FILE* f = open_for_writing(tmp);
    if (f == nullptr) {
        return make_error(ErrorCode::IoError, "Failed to open file for writing: " + path_to_utf8(path));
    }
    const bool written = std::fwrite(content.data(), 1, content.size(), f) == content.size();
    const bool flushed = written && flush_to_disk(f);
    const bool closed = std::fclose(f) == 0;
    if (!flushed || !closed) {
        fs::remove(tmp, ec);
        return make_error(ErrorCode::IoError, "I/O error while writing file: " + path_to_utf8(path),
                          "The previous version of the file was kept.");
    }
    fs::rename(tmp, target, ec);
    if (ec) {
        std::error_code ignored;
        fs::remove(tmp, ignored);
        return make_error(ErrorCode::IoError, "Could not replace file: " + path_to_utf8(path),
                          ec.message() + ". The previous version of the file was kept.");
    }
    return {};
}

}  // namespace st::io::detail
