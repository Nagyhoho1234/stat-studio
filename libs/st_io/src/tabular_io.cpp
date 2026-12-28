#include "st/io/tabular_io.hpp"

#include <fast_float/fast_float.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_set>
#include <vector>

namespace st::io {

namespace {

using st::core::ErrorCode;
using st::core::Result;
using st::core::kNoDataValue;
using st::core::make_error;
using st::model::Column;
using st::model::ColumnType;
using st::model::Datasheet;
using st::model::Session;

[[nodiscard]] std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

[[nodiscard]] std::string_view strip_utf8_bom(std::string_view sv) noexcept {
    if (sv.size() >= 3 &&
        static_cast<unsigned char>(sv[0]) == 0xEF &&
        static_cast<unsigned char>(sv[1]) == 0xBB &&
        static_cast<unsigned char>(sv[2]) == 0xBF) {
        sv.remove_prefix(3);
    }
    return sv;
}

[[nodiscard]] Result<std::string> read_entire_file(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return make_error(ErrorCode::FileNotFound,
                          "File not found: " + path.string());
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return make_error(ErrorCode::IoError,
                          "Failed to open file for reading: " + path.string());
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (ifs.bad()) {
        return make_error(ErrorCode::IoError,
                          "I/O error while reading file: " + path.string());
    }
    return oss.str();
}

[[nodiscard]] Result<void> write_entire_file(const std::filesystem::path& path,
                                             std::string_view content) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return make_error(ErrorCode::IoError,
                          "Failed to open file for writing: " + path.string());
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
    if (!ofs.good()) {
        return make_error(ErrorCode::IoError,
                          "I/O error while writing file: " + path.string());
    }
    return {};
}

[[nodiscard]] std::string format_double_exact(double v) {
    if (st::core::is_nodata(v) || !std::isfinite(v)) {
        return {};
    }
    char buf[64];
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
    if (ec != std::errc{}) {
        std::ostringstream oss;
        oss.precision(15);
        oss << v;
        return oss.str();
    }
    return std::string(buf, static_cast<std::size_t>(ptr - buf));
}

[[nodiscard]] bool is_missing_token(std::string_view trimmed) noexcept {
    if (trimmed.empty()) return true;
    if (trimmed == ".") return true;
    if (trimmed.size() <= 4) {
        const std::string lower = to_lower_ascii(trimmed);
        return lower == "na" || lower == "n/a" || lower == "nan" || lower == "null";
    }
    return false;
}

[[nodiscard]] bool try_parse_number(std::string_view raw,
                                    double& out_val,
                                    bool geoeas_sentinel) noexcept {
    std::string_view s = trim_ascii(raw);
    if (is_missing_token(s)) {
        out_val = std::numeric_limits<double>::quiet_NaN();
        return true;
    }
    // Strip optional leading '+' for broad fast_float compatibility.
    if (s.size() >= 2 && s.front() == '+') {
        const char next = s[1];
        if ((next >= '0' && next <= '9') || next == '.') {
            s.remove_prefix(1);
        }
    }
    double parsed = 0.0;
    const auto res = fast_float::from_chars(s.data(), s.data() + s.size(), parsed);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size()) {
        return false;
    }
    if (!std::isfinite(parsed)) {
        return false;
    }
    if (st::core::is_nodata(parsed) ||
        (geoeas_sentinel && std::fabs(parsed - kNoDataValue) < 1.0e32)) {
        out_val = std::numeric_limits<double>::quiet_NaN();
    } else {
        out_val = parsed;
    }
    return true;
}

[[nodiscard]] char detect_delimiter(std::string_view text) noexcept {
    constexpr std::array<char, 3> candidates{',', '\t', ';'};
    std::array<std::size_t, 3> header_counts{0, 0, 0};
    std::array<std::size_t, 3> consistent_lines{0, 0, 0};
    std::array<std::size_t, 3> total_counts{0, 0, 0};

    bool in_quotes = false;
    std::size_t line_index = 0;
    std::array<std::size_t, 3> line_counts{0, 0, 0};
    bool line_has_content = false;

    auto finish_line = [&]() {
        if (!line_has_content) {
            line_counts.fill(0);
            return;
        }
        for (std::size_t k = 0; k < candidates.size(); ++k) {
            total_counts[k] += line_counts[k];
            if (line_index == 0) {
                header_counts[k] = line_counts[k];
            } else if (header_counts[k] > 0 && line_counts[k] == header_counts[k]) {
                ++consistent_lines[k];
            }
        }
        line_counts.fill(0);
        line_has_content = false;
        ++line_index;
    };

    for (std::size_t i = 0; i < text.size() && line_index < 20; ++i) {
        const char ch = text[i];
        if (ch == '"') {
            if (in_quotes && i + 1 < text.size() && text[i + 1] == '"') {
                ++i;
            } else {
                in_quotes = !in_quotes;
            }
            line_has_content = true;
            continue;
        }
        if (!in_quotes) {
            if (ch == '\r' || ch == '\n') {
                if (ch == '\r' && i + 1 < text.size() && text[i + 1] == '\n') {
                    ++i;
                }
                finish_line();
                continue;
            }
            if (ch != ' ') {
                line_has_content = true;
            }
            for (std::size_t k = 0; k < candidates.size(); ++k) {
                if (ch == candidates[k]) {
                    ++line_counts[k];
                }
            }
        }
    }
    if (line_index < 20) {
        finish_line();
    }

    // Score candidates: prefer consistent non-zero header delimiter, then highest count.
    std::size_t best_idx = 0;
    bool found_any = false;
    for (std::size_t k = 0; k < candidates.size(); ++k) {
        if (total_counts[k] == 0) continue;
        if (!found_any) {
            best_idx = k;
            found_any = true;
            continue;
        }
        const bool k_hdr = header_counts[k] > 0;
        const bool b_hdr = header_counts[best_idx] > 0;
        if (k_hdr != b_hdr) {
            if (k_hdr) best_idx = k;
        } else if (consistent_lines[k] != consistent_lines[best_idx]) {
            if (consistent_lines[k] > consistent_lines[best_idx]) best_idx = k;
        } else if (header_counts[k] != header_counts[best_idx]) {
            if (header_counts[k] > header_counts[best_idx]) best_idx = k;
        } else if (total_counts[k] > total_counts[best_idx]) {
            best_idx = k;
        }
    }
    return found_any ? candidates[best_idx] : ',';
}

[[nodiscard]] std::vector<std::vector<std::string>>
parse_rfc4180_rows(std::string_view text, char delim) {
    std::vector<std::vector<std::string>> rows;
    std::vector<std::string> current_row;
    std::string field;
    bool in_quotes = false;
    bool field_started = false;

    auto commit_row = [&]() {
        current_row.push_back(std::move(field));
        field.clear();
        field_started = false;
        const bool all_empty = (current_row.size() == 1 &&
                                trim_ascii(current_row[0]).empty());
        if (!all_empty) {
            rows.push_back(std::move(current_row));
        }
        current_row.clear();
    };

    for (std::size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        if (in_quotes) {
            if (ch == '"') {
                if (i + 1 < text.size() && text[i + 1] == '"') {
                    field.push_back('"');
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                field.push_back(ch);
            }
            continue;
        }

        if (ch == '"' && field.empty() && !field_started) {
            in_quotes = true;
            field_started = true;
        } else if (ch == delim) {
            current_row.push_back(std::move(field));
            field.clear();
            field_started = false;
        } else if (ch == '\r' || ch == '\n') {
            if (ch == '\r' && i + 1 < text.size() && text[i + 1] == '\n') {
                ++i;
            }
            commit_row();
        } else {
            field.push_back(ch);
            field_started = true;
        }
    }

    if (!field.empty() || !current_row.empty() || field_started) {
        commit_row();
    }
    return rows;
}

[[nodiscard]] std::string make_unique_name(std::string base,
                                           std::size_t fallback_index,
                                           std::unordered_set<std::string>& used_lower) {
    base = std::string(trim_ascii(base));
    if (base.empty()) {
        base = "Col" + std::to_string(fallback_index + 1);
    }
    std::string candidate = base;
    std::string lower = to_lower_ascii(candidate);
    std::size_t suffix = 2;
    while (used_lower.contains(lower)) {
        candidate = base + "_" + std::to_string(suffix++);
        lower = to_lower_ascii(candidate);
    }
    used_lower.insert(std::move(lower));
    return candidate;
}

[[nodiscard]] Datasheet build_datasheet(std::string sheet_name,
                                        std::vector<std::string> headers,
                                        const std::vector<std::vector<std::string>>& data_rows,
                                        bool geoeas_sentinel) {
    std::size_t ncols = headers.size();
    for (const auto& r : data_rows) {
        ncols = std::max(ncols, r.size());
    }
    headers.resize(ncols);

    std::unordered_set<std::string> used_lower;
    used_lower.reserve(ncols);
    for (std::size_t c = 0; c < ncols; ++c) {
        headers[c] = make_unique_name(std::move(headers[c]), c, used_lower);
    }

    Datasheet sheet(std::move(sheet_name));
    sheet.columns.reserve(ncols);
    const std::size_t nrows = data_rows.size();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for (std::size_t c = 0; c < ncols; ++c) {
        bool all_numeric = true;
        std::vector<double> num_vals;
        num_vals.reserve(nrows);

        for (std::size_t r = 0; r < nrows; ++r) {
            if (c >= data_rows[r].size()) {
                num_vals.push_back(nan);
                continue;
            }
            double val = nan;
            if (!try_parse_number(data_rows[r][c], val, geoeas_sentinel)) {
                all_numeric = false;
                break;
            }
            num_vals.push_back(val);
        }

        if (all_numeric) {
            sheet.add_column(Column::make_numeric(headers[c], std::move(num_vals)));
        } else {
            std::vector<std::string> text_vals;
            text_vals.reserve(nrows);
            for (std::size_t r = 0; r < nrows; ++r) {
                if (c >= data_rows[r].size()) {
                    text_vals.emplace_back();
                } else {
                    text_vals.push_back(data_rows[r][c]);
                }
            }
            sheet.add_column(Column::make_text(headers[c], std::move(text_vals)));
        }
    }
    return sheet;
}

[[nodiscard]] std::string escape_delimited_field(std::string_view s, char delim) {
    bool needs_quote = false;
    for (char ch : s) {
        if (ch == delim || ch == '"' || ch == '\r' || ch == '\n') {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) return std::string(s);

    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (char ch : s) {
        if (ch == '"') out.push_back('"');
        out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

[[nodiscard]] std::vector<std::string> split_lines_raw(std::string_view text) {
    std::vector<std::string> lines;
    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\r' || text[i] == '\n') {
            lines.emplace_back(text.substr(start, i - start));
            if (text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n') {
                ++i;
            }
            start = i + 1;
        }
    }
    if (start < text.size()) {
        lines.emplace_back(text.substr(start));
    }
    return lines;
}

[[nodiscard]] std::vector<std::string> tokenize_geoeas_line(std::string_view line) {
    std::vector<std::string> tokens;
    std::size_t i = 0;
    const std::size_t n = line.size();
    while (i < n) {
        while (i < n && (line[i] == ' ' || line[i] == '\t')) ++i;
        if (i >= n) break;
        if (line[i] == '"') {
            ++i;
            std::string tok;
            while (i < n) {
                if (line[i] == '"') {
                    if (i + 1 < n && line[i + 1] == '"') {
                        tok.push_back('"');
                        i += 2;
                    } else {
                        ++i;
                        break;
                    }
                } else {
                    tok.push_back(line[i++]);
                }
            }
            tokens.push_back(std::move(tok));
        } else {
            const std::size_t start = i;
            while (i < n && line[i] != ' ' && line[i] != '\t') ++i;
            tokens.emplace_back(line.substr(start, i - start));
        }
    }
    return tokens;
}

[[nodiscard]] std::string format_geoeas_text(std::string_view s) {
    bool needs_quote = s.empty();
    for (char ch : s) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '"') {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) return std::string(s);

    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (char ch : s) {
        if (ch == '"') {
            out.push_back('"');
            out.push_back('"');
        } else if (ch == '\r' || ch == '\n') {
            out.push_back(' ');
        } else {
            out.push_back(ch);
        }
    }
    out.push_back('"');
    return out;
}

}  // namespace

// ---- CSV / TSV / Clipboard --------------------------------------------------

Result<Datasheet> parse_delimited_text(std::string_view text,
                                       std::string name,
                                       char delimiter) {
    text = strip_utf8_bom(text);
    if (trim_ascii(text).empty()) {
        return make_error(ErrorCode::ParseError, "Delimited text is empty");
    }
    const char delim = (delimiter == 0) ? detect_delimiter(text) : delimiter;
    auto rows = parse_rfc4180_rows(text, delim);
    if (rows.empty()) {
        return make_error(ErrorCode::ParseError, "No header row found in delimited text");
    }
    std::vector<std::string> headers = std::move(rows.front());
    rows.erase(rows.begin());
    return build_datasheet(std::move(name), std::move(headers), rows, false);
}

Result<Datasheet> read_csv(const std::filesystem::path& path, char delimiter) {
    auto content = read_entire_file(path);
    if (!content) return content.error();

    auto sheet = parse_delimited_text(*content, path.stem().string(), delimiter);
    if (!sheet) return sheet.error();

    sheet->source_path = path.string();
    return sheet;
}

Result<void> write_csv(const Datasheet& sheet,
                       const std::filesystem::path& path,
                       char delimiter) {
    std::string out;
    const std::size_t ncols = sheet.col_count();
    const std::size_t nrows = sheet.row_count();
    out.reserve((nrows + 1) * std::max<std::size_t>(ncols * 10, 16));

    for (std::size_t c = 0; c < ncols; ++c) {
        if (c > 0) out.push_back(delimiter);
        out += escape_delimited_field(sheet.columns[c].name, delimiter);
    }
    out.push_back('\n');

    for (std::size_t r = 0; r < nrows; ++r) {
        for (std::size_t c = 0; c < ncols; ++c) {
            if (c > 0) out.push_back(delimiter);
            const auto& col = sheet.columns[c];
            if (r >= col.size()) continue;
            if (col.type == ColumnType::Text) {
                out += escape_delimited_field(col.text[r], delimiter);
            } else {
                const double v = (col.type == ColumnType::Numeric)
                                     ? col.numeric[r]
                                     : col.datetime[r];
                if (!st::core::is_nodata(v) && std::isfinite(v)) {
                    out += format_double_exact(v);
                }
            }
        }
        out.push_back('\n');
    }

    return write_entire_file(path, out);
}

// ---- GeoEAS (.dat) ----------------------------------------------------------

Result<Datasheet> read_geoeas(const std::filesystem::path& path) {
    auto content = read_entire_file(path);
    if (!content) return content.error();

    const auto lines = split_lines_raw(strip_utf8_bom(*content));
    if (lines.size() < 2) {
        return make_error(ErrorCode::ParseError,
                          "GeoEAS file requires at least a title line and variable count line");
    }

    std::string title = std::string(trim_ascii(lines[0]));
    if (title.empty()) title = path.stem().string();

    const std::string_view count_line = trim_ascii(lines[1]);
    std::size_t tok_end = 0;
    while (tok_end < count_line.size() &&
           count_line[tok_end] != ' ' && count_line[tok_end] != '\t') {
        ++tok_end;
    }
    std::size_t ncols = 0;
    const auto count_tok = count_line.substr(0, tok_end);
    const auto parse_ec = std::from_chars(count_tok.data(),
                                          count_tok.data() + count_tok.size(),
                                          ncols);
    if (parse_ec.ec != std::errc{} || parse_ec.ptr != count_tok.data() + count_tok.size() ||
        ncols == 0) {
        return make_error(ErrorCode::ParseError,
                          "Invalid variable count in GeoEAS header",
                          std::string(count_line));
    }

    if (lines.size() < 2 + ncols) {
        return make_error(ErrorCode::ParseError,
                          "GeoEAS file ended before all variable names were read");
    }

    std::vector<std::string> headers;
    headers.reserve(ncols);
    for (std::size_t c = 0; c < ncols; ++c) {
        headers.emplace_back(trim_ascii(lines[2 + c]));
    }

    std::vector<std::vector<std::string>> data_rows;
    data_rows.reserve(lines.size() - (2 + ncols));
    for (std::size_t i = 2 + ncols; i < lines.size(); ++i) {
        if (trim_ascii(lines[i]).empty()) continue;
        auto tokens = tokenize_geoeas_line(lines[i]);
        if (!tokens.empty()) {
            data_rows.push_back(std::move(tokens));
        }
    }

    Datasheet sheet = build_datasheet(std::move(title), std::move(headers), data_rows, true);
    sheet.source_path = path.string();
    return sheet;
}

Result<void> write_geoeas(const Datasheet& sheet,
                          const std::filesystem::path& path,
                          std::string_view title) {
    std::string out;
    const std::string header_title =
        !title.empty() ? std::string(title)
                       : (!sheet.name.empty() ? sheet.name : std::string("StatStudio Datasheet"));

    auto sanitize_line = [](std::string_view s) {
        std::string res(s);
        std::replace(res.begin(), res.end(), '\r', ' ');
        std::replace(res.begin(), res.end(), '\n', ' ');
        return res;
    };

    const std::size_t ncols = sheet.col_count();
    const std::size_t nrows = sheet.row_count();

    out += sanitize_line(header_title);
    out.push_back('\n');
    out += std::to_string(ncols);
    out.push_back('\n');
    for (std::size_t c = 0; c < ncols; ++c) {
        out += sanitize_line(sheet.columns[c].name);
        out.push_back('\n');
    }

    for (std::size_t r = 0; r < nrows; ++r) {
        for (std::size_t c = 0; c < ncols; ++c) {
            if (c > 0) out.push_back(' ');
            const auto& col = sheet.columns[c];
            if (col.type == ColumnType::Text) {
                const std::string_view tv = (r < col.size()) ? std::string_view(col.text[r])
                                                             : std::string_view{};
                out += format_geoeas_text(tv);
            } else {
                const double v = (r < col.size())
                                     ? (col.type == ColumnType::Numeric ? col.numeric[r]
                                                                        : col.datetime[r])
                                     : std::numeric_limits<double>::quiet_NaN();
                if (st::core::is_nodata(v) || !std::isfinite(v)) {
                    out += "1.70141e+038";
                } else {
                    out += format_double_exact(v);
                }
            }
        }
        out.push_back('\n');
    }

    return write_entire_file(path, out);
}

// ---- Project (.stproj JSON) -------------------------------------------------

Result<void> save_project(const Session& session, const std::filesystem::path& path) {
    const std::string json_text = session.to_json().dump(2);
    return write_entire_file(path, json_text);
}

Result<Session> load_project(const std::filesystem::path& path) {
    auto content = read_entire_file(path);
    if (!content) return content.error();

    const std::string_view clean = strip_utf8_bom(*content);
    nlohmann::json j = nlohmann::json::parse(clean.begin(), clean.end(), nullptr, false);
    if (j.is_discarded()) {
        return make_error(ErrorCode::ParseError,
                          "Invalid JSON in project file: " + path.string());
    }
    auto session = Session::from_json(j);
    if (!session) return session.error();
    session->file_path = path.string();
    return session;
}

}  // namespace st::io
