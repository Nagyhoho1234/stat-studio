#include "st/io/tabular_io.hpp"

#include "file_util.hpp"

#include <fast_float/fast_float.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace st::io {

namespace {

using st::core::ErrorCode;
using st::core::Result;
using st::core::kNoDataValue;
using st::core::make_error;
using st::model::Column;
using st::model::ColumnRole;
using st::model::ColumnType;
using st::model::Datasheet;
using st::model::Session;
using detail::path_to_utf8;
using detail::read_entire_file;
using detail::write_file_atomic;

constexpr std::size_t kMaxColumns = 16384;            // Excel's limit
constexpr std::size_t kMaxCells = 250'000'000;        // about 2 GB of numbers
constexpr std::size_t kMaxPaddedCells = 10'000'000;   // blank cells added to ragged rows

// One parsed row. `quoted` is empty when no field of the row was quoted.
struct TextRow {
    std::vector<std::string> cells;
    std::vector<bool> quoted;

    void add(std::string cell, bool was_quoted) {
        if (was_quoted && quoted.empty()) quoted.resize(cells.size(), false);
        cells.push_back(std::move(cell));
        if (was_quoted || !quoted.empty()) quoted.push_back(was_quoted);
    }
    [[nodiscard]] std::size_t size() const noexcept { return cells.size(); }
    [[nodiscard]] bool is_quoted(std::size_t i) const { return i < quoted.size() && quoted[i]; }
};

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
        return lower == "na" || lower == "n/a" || lower == "nan" || lower == "null" || lower == "#n/a";
    }
    return false;
}

enum class NumberKind : std::uint8_t { Missing, Finite, Infinite, NotANumber };

[[nodiscard]] NumberKind parse_number(std::string_view raw, double& out_val, bool geoeas_sentinel) {
    out_val = std::numeric_limits<double>::quiet_NaN();
    std::string_view s = trim_ascii(raw);
    if (is_missing_token(s)) return NumberKind::Missing;
    // Strip optional leading '+' for broad fast_float compatibility.
    if (s.size() >= 2 && s.front() == '+' && s[1] != '+' && s[1] != '-') s.remove_prefix(1);

    double parsed = 0.0;
    const auto res = fast_float::from_chars(s.data(), s.data() + s.size(), parsed);
    if (res.ptr != s.data() + s.size() || res.ec == std::errc::invalid_argument) {
        return NumberKind::NotANumber;
    }
    if (std::isnan(parsed)) return NumberKind::Missing;
    if (!std::isfinite(parsed)) return NumberKind::Infinite;  // "inf", or 1e999
    if (st::core::is_nodata(parsed) ||
        (geoeas_sentinel && std::fabs(parsed - kNoDataValue) < 1.0e32)) {
        return NumberKind::Missing;
    }
    out_val = parsed;
    return NumberKind::Finite;
}

// "1,5" -> "1.5"; empty when the text is not a number with a single decimal comma.
[[nodiscard]] std::string replace_decimal_comma(std::string_view raw) {
    const std::string_view s = trim_ascii(raw);
    const std::size_t comma = s.find(',');
    if (comma == std::string_view::npos || s.find(',', comma + 1) != std::string_view::npos ||
        s.find('.') != std::string_view::npos) {
        return {};
    }
    std::string out(s);
    out[comma] = '.';
    return out;
}

// Codes such as postal codes and part numbers lose information as numbers.
[[nodiscard]] bool has_leading_zero_code(std::string_view raw) noexcept {
    const std::string_view s = trim_ascii(raw);
    return s.size() >= 2 && s.front() == '0' &&
           std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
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
    bool at_field_start = true;

    auto finish_line = [&]() {
        at_field_start = true;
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
        if (ch == '"' && (in_quotes || at_field_start)) {
            at_field_start = false;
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
            if (ch != ' ') at_field_start = false;
            for (std::size_t k = 0; k < candidates.size(); ++k) {
                if (ch == candidates[k]) {
                    ++line_counts[k];
                    at_field_start = true;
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

[[nodiscard]] Result<std::vector<TextRow>> parse_rfc4180_rows(std::string_view text, char delim) {
    std::vector<TextRow> rows;
    TextRow current_row;
    std::string field;
    bool in_quotes = false;
    bool quoted = false;
    std::size_t quoted_end = 0;  // length of the quoted part once the quote is closed
    std::size_t line = 1;
    std::size_t quote_line = 0;

    const auto only_blanks = [](std::string_view s) {
        return s.find_first_not_of(' ') == std::string_view::npos;
    };
    const auto commit_field = [&]() {
        // Blanks between the closing quote and the delimiter are not data.
        if (quoted && only_blanks(std::string_view(field).substr(quoted_end))) field.resize(quoted_end);
        current_row.add(std::move(field), quoted);
        field.clear();
        quoted = false;
    };
    const auto commit_row = [&]() {
        commit_field();
        rows.push_back(std::move(current_row));
        current_row = TextRow{};
    };

    for (std::size_t i = 0; i < text.size(); ++i) {
        const char ch = text[i];
        const bool line_break = ch == '\n' || (ch == '\r' && !(i + 1 < text.size() && text[i + 1] == '\n'));
        if (line_break) ++line;
        if (in_quotes) {
            if (ch != '"') {
                field.push_back(ch);
            } else if (i + 1 < text.size() && text[i + 1] == '"') {
                field.push_back('"');
                ++i;
            } else {
                in_quotes = false;
                quoted_end = field.size();
            }
        } else if (ch == '"' && !quoted && only_blanks(field)) {
            field.clear();
            in_quotes = quoted = true;
            quote_line = line;
        } else if (ch == delim) {
            commit_field();
        } else if (line_break) {
            commit_row();
        } else if (ch != '\r' || i + 1 >= text.size() || text[i + 1] != '\n') {
            field.push_back(ch);
        }
    }
    if (in_quotes) {
        return make_error(ErrorCode::ParseError,
                          "Unterminated quote: the quoted field that starts on line " +
                              std::to_string(quote_line) + " is never closed");
    }
    if (!field.empty() || quoted || current_row.size() > 0) commit_row();

    // An empty line is only a value (a missing one) in a one-column table.
    const auto is_blank = [](const TextRow& r) {
        return r.size() == 1 && !r.is_quoted(0) && trim_ascii(r.cells[0]).empty();
    };
    while (!rows.empty() && is_blank(rows.back())) rows.pop_back();
    rows.erase(rows.begin(), std::find_if_not(rows.begin(), rows.end(), is_blank));
    const bool one_column = std::all_of(rows.begin(), rows.end(),
                                        [](const TextRow& r) { return r.size() == 1; });
    if (!one_column) std::erase_if(rows, is_blank);
    return rows;
}

// Makes column names unique ("x", "x_2", ...), ignoring ASCII case.
class NameRegistry {
public:
    [[nodiscard]] std::string make_unique(std::string_view raw, std::size_t index) {
        std::string base(trim_ascii(raw));
        if (base.empty()) base = "Col" + std::to_string(index + 1);
        std::string candidate = base;
        std::size_t& suffix = next_suffix_.try_emplace(to_lower_ascii(base), 2).first->second;
        while (!used_.insert(to_lower_ascii(candidate)).second) {
            candidate = base + "_" + std::to_string(suffix++);
        }
        return candidate;
    }

private:
    std::unordered_set<std::string> used_;
    std::unordered_map<std::string, std::size_t> next_suffix_;
};

// How the cells of a column can be read as numbers.
struct ColumnScan {
    bool dot_numeric{true};       // every cell is missing or a number
    bool comma_numeric{true};     // ... after replacing a decimal comma
    bool has_comma{false};
    bool thousands_like{true};    // every comma is followed by exactly three digits
    bool any_finite{false};
    bool leading_zero_code{false};
    std::size_t infinite{0};
};

[[nodiscard]] ColumnScan scan_column(const std::vector<TextRow>& rows, std::size_t c,
                                     bool geoeas, bool allow_comma) {
    ColumnScan scan;
    scan.comma_numeric = allow_comma;
    for (const auto& row : rows) {
        if (c >= row.size()) continue;
        const std::string& cell = row.cells[c];
        double v = 0.0;
        NumberKind kind = parse_number(cell, v, geoeas);
        if (kind == NumberKind::NotANumber) {
            scan.dot_numeric = false;
            if (scan.comma_numeric) {
                const std::string dotted = replace_decimal_comma(cell);
                if (!dotted.empty()) kind = parse_number(dotted, v, geoeas);
                if (kind == NumberKind::NotANumber) {
                    scan.comma_numeric = false;
                } else {
                    scan.has_comma = true;
                    const std::string_view s = trim_ascii(cell);
                    if (s.size() - s.find(',') != 4) scan.thousands_like = false;
                }
            }
        } else if (kind == NumberKind::Finite) {
            if (!geoeas && has_leading_zero_code(cell)) scan.leading_zero_code = true;
            // A decimal point rules out a decimal comma in the same column.
            if (cell.find('.') != std::string::npos) scan.comma_numeric = false;
        }
        if (kind == NumberKind::Finite) scan.any_finite = true;
        if (kind == NumberKind::Infinite) ++scan.infinite;
        if (!scan.dot_numeric && !scan.comma_numeric) break;
    }
    return scan;
}

struct BuildOptions {
    bool geoeas{false};
    char delimiter{0};
    std::vector<std::string>* notes{nullptr};
};

void add_note(const BuildOptions& options, std::string note) {
    if (options.notes != nullptr) options.notes->push_back(std::move(note));
}

[[nodiscard]] Result<void> check_table_size(std::size_t header_cols, std::size_t ncols,
                                            const std::vector<TextRow>& rows) {
    std::size_t widest = 0;
    std::size_t cells = 0;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        cells += rows[r].size();
        if (rows[r].size() > rows[widest].size()) widest = r;
    }
    const auto too_wide = [&](const std::string& why) {
        std::string where = header_cols < ncols
            ? "data row " + std::to_string(widest + 1) + " has " + std::to_string(ncols) +
                  " fields, the header has " + std::to_string(header_cols)
            : "the header has " + std::to_string(ncols) + " fields";
        return make_error(ErrorCode::ParseError, why + ": " + where,
                          "Check the delimiter and the quotes of the file.");
    };
    if (ncols > kMaxColumns) {
        return too_wide("Too many columns (the limit is " + std::to_string(kMaxColumns) + ")");
    }
    if (rows.size() > kMaxCells / std::max<std::size_t>(ncols, 1)) return too_wide("The table is too large");
    const std::size_t padded = rows.size() * ncols - cells;
    if (padded > kMaxPaddedCells && padded / 4 > cells) {
        return too_wide("The rows have very different numbers of fields");
    }
    return {};
}

[[nodiscard]] Result<Datasheet> build_datasheet(std::string sheet_name,
                                                std::vector<std::string> headers,
                                                const std::vector<TextRow>& data_rows,
                                                const BuildOptions& options) {
    const std::size_t header_cols = headers.size();
    std::size_t ncols = header_cols;
    for (const auto& r : data_rows) ncols = std::max(ncols, r.size());
    if (auto ok = check_table_size(header_cols, ncols, data_rows); !ok) return ok.error();
    headers.resize(ncols);

    NameRegistry names;
    for (std::size_t c = 0; c < ncols; ++c) headers[c] = names.make_unique(headers[c], c);

    // In a comma-delimited file a comma inside a (quoted) number is a thousands separator.
    const bool allow_comma = !options.geoeas && options.delimiter != ',';
    std::vector<ColumnScan> scans;
    scans.reserve(ncols);
    bool dot_seen = false;
    bool comma_seen = false;
    for (std::size_t c = 0; c < ncols; ++c) {
        scans.push_back(scan_column(data_rows, c, options.geoeas, allow_comma));
        const auto& s = scans.back();
        dot_seen = dot_seen || (s.dot_numeric && allow_comma && !s.comma_numeric);
        comma_seen = comma_seen || (s.comma_numeric && s.has_comma && !s.thousands_like);
    }
    // "1,234" alone may be 1234 or 1.234. Semicolon files exist because the comma is
    // the decimal sign; elsewhere another column of the file has to show it.
    const bool comma_is_decimal = options.delimiter == ';' || (comma_seen && !dot_seen);

    Datasheet sheet(std::move(sheet_name));
    sheet.columns.reserve(ncols);
    const std::size_t nrows = data_rows.size();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for (std::size_t c = 0; c < ncols; ++c) {
        const ColumnScan& scan = scans[c];
        const bool use_comma = scan.comma_numeric && scan.has_comma &&
                               (!scan.thousands_like || comma_is_decimal);
        const bool numbers = (scan.dot_numeric || use_comma) && !scan.leading_zero_code &&
                             (scan.any_finite || scan.infinite == 0);
        if (numbers) {
            std::vector<double> values(nrows, nan);
            for (std::size_t r = 0; r < nrows; ++r) {
                if (c >= data_rows[r].size()) continue;
                const std::string& cell = data_rows[r].cells[c];
                double v = nan;
                if (parse_number(cell, v, options.geoeas) == NumberKind::NotANumber) {
                    (void)parse_number(replace_decimal_comma(cell), v, options.geoeas);
                }
                values[r] = v;
            }
            if (scan.infinite > 0) {
                add_note(options, "Column '" + headers[c] + "': " + std::to_string(scan.infinite) +
                                      " infinite or out-of-range value(s) were read as missing");
            }
            sheet.columns.push_back(Column::make_numeric(headers[c], std::move(values)));
            continue;
        }

        if (scan.comma_numeric && scan.has_comma) {
            add_note(options, "Column '" + headers[c] + "' was read as text: its commas may be "
                              "decimal or thousands separators");
        } else if (scan.dot_numeric && scan.leading_zero_code) {
            add_note(options, "Column '" + headers[c] + "' was read as text to keep leading zeros");
        }
        std::vector<std::string> texts(nrows);
        for (std::size_t r = 0; r < nrows; ++r) {
            const TextRow& row = data_rows[r];
            if (c >= row.size()) continue;
            // An unquoted NA is a missing value here too, not a category called "NA".
            if (row.is_quoted(c) || !is_missing_token(trim_ascii(row.cells[c]))) texts[r] = row.cells[c];
        }
        sheet.columns.push_back(Column::make_text(headers[c], std::move(texts)));
    }
    sheet.bump_revision();
    return sheet;
}

[[nodiscard]] std::string escape_delimited_field(std::string_view s, char delim) {
    // Quoting keeps a category called "NA" apart from a missing value.
    bool needs_quote = !s.empty() && (is_missing_token(trim_ascii(s)) || s.front() == ' ');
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

[[nodiscard]] TextRow tokenize_geoeas_line(std::string_view line) {
    TextRow tokens;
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
            tokens.add(std::move(tok), true);
        } else {
            const std::size_t start = i;
            while (i < n && line[i] != ' ' && line[i] != '\t') ++i;
            tokens.add(std::string(line.substr(start, i - start)), false);
        }
    }
    return tokens;
}

[[nodiscard]] std::string format_geoeas_text(std::string_view s) {
    bool needs_quote = is_missing_token(s);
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
                                       const ImportOptions& options) {
    auto decoded = decode_text(text, options.encoding);
    if (!decoded) return decoded.error();
    if (trim_ascii(*decoded).empty()) {
        return make_error(ErrorCode::ParseError, "Delimited text is empty");
    }
    const char delim = (options.delimiter == 0) ? detect_delimiter(*decoded) : options.delimiter;
    auto parsed = parse_rfc4180_rows(*decoded, delim);
    if (!parsed) return parsed.error();
    auto& rows = *parsed;
    if (rows.empty()) {
        return make_error(ErrorCode::ParseError, "No header row found in delimited text");
    }
    std::vector<std::string> headers = std::move(rows.front().cells);
    rows.erase(rows.begin());
    return build_datasheet(std::move(name), std::move(headers), rows,
                           BuildOptions{false, delim, options.notes});
}

Result<Datasheet> parse_delimited_text(std::string_view text, std::string name, char delimiter) {
    ImportOptions options;
    options.delimiter = delimiter;
    return parse_delimited_text(text, std::move(name), options);
}

Result<Datasheet> read_csv(const std::filesystem::path& path, const ImportOptions& options) {
    auto content = read_entire_file(path);
    if (!content) return content.error();

    auto sheet = parse_delimited_text(*content, path_to_utf8(path.stem()), options);
    if (!sheet) return sheet.error();

    sheet->source_path = path_to_utf8(path);
    return sheet;
}

Result<Datasheet> read_csv(const std::filesystem::path& path, char delimiter) {
    ImportOptions options;
    options.delimiter = delimiter;
    return read_csv(path, options);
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
        const std::size_t row_start = out.size();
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
        // An empty line would be skipped by readers, so a lone missing value is quoted.
        if (ncols == 1 && out.size() == row_start) out += "\"\"";
        out.push_back('\n');
    }

    return write_file_atomic(path, out);
}

// ---- GeoEAS (.dat) ----------------------------------------------------------

Result<Datasheet> read_geoeas(const std::filesystem::path& path, const ImportOptions& options) {
    auto content = read_entire_file(path);
    if (!content) return content.error();

    auto decoded = decode_text(*content, options.encoding);
    if (!decoded) return decoded.error();
    const auto lines = split_lines_raw(*decoded);
    if (lines.size() < 2) {
        return make_error(ErrorCode::ParseError,
                          "GeoEAS file requires at least a title line and variable count line");
    }

    std::string title = std::string(trim_ascii(lines[0]));
    if (title.empty()) title = path_to_utf8(path.stem());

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

    if (ncols > lines.size() - 2) {
        return make_error(ErrorCode::ParseError,
                          "GeoEAS file ended before all variable names were read");
    }

    std::vector<std::string> headers;
    headers.reserve(ncols);
    for (std::size_t c = 0; c < ncols; ++c) {
        headers.emplace_back(trim_ascii(lines[2 + c]));
    }

    std::vector<TextRow> data_rows;
    data_rows.reserve(lines.size() - (2 + ncols));
    for (std::size_t i = 2 + ncols; i < lines.size(); ++i) {
        if (trim_ascii(lines[i]).empty()) continue;
        auto tokens = tokenize_geoeas_line(lines[i]);
        if (tokens.size() > 0) {
            data_rows.push_back(std::move(tokens));
        }
    }

    auto sheet = build_datasheet(std::move(title), std::move(headers), data_rows,
                                 BuildOptions{true, ' ', options.notes});
    if (!sheet) return sheet.error();
    sheet->source_path = path_to_utf8(path);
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

    return write_file_atomic(path, out);
}

// ---- Project (.stproj JSON) -------------------------------------------------

namespace {

constexpr std::string_view kProjectFormat = "statstudio.project.v1";

// The model reads these two as enums without a range check.
[[nodiscard]] bool has_valid_column_kinds(const nlohmann::json& project) {
    const auto in_range = [](const nlohmann::json& column, const char* key, std::int64_t last) {
        const auto it = column.find(key);
        return it == column.end() ||
               (it->is_number_integer() && it->get<std::int64_t>() >= 0 && it->get<std::int64_t>() <= last);
    };
    const auto sheets = project.find("sheets");
    if (sheets == project.end() || !sheets->is_array()) return true;
    for (const auto& sheet : *sheets) {
        if (!sheet.is_object()) return false;
        const auto columns = sheet.find("columns");
        if (columns == sheet.end() || !columns->is_array()) continue;
        for (const auto& column : *columns) {
            if (!column.is_object() ||
                !in_range(column, "type", static_cast<std::int64_t>(ColumnType::DateTime)) ||
                !in_range(column, "role", static_cast<std::int64_t>(ColumnRole::Group))) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

Result<void> save_project(const Session& session, const std::filesystem::path& path) {
    try {
        const nlohmann::json j = session.to_json();
        std::string json_text;
        try {
            json_text = j.dump(2);
        } catch (const nlohmann::json::type_error&) {
            // Text that is not UTF-8 (imports convert it, other sources may not): better a
            // project with replacement characters than one that cannot be saved.
            json_text = j.dump(2, ' ', false, nlohmann::json::error_handler_t::replace);
        }
        return write_file_atomic(path, json_text);
    } catch (const std::exception& e) {
        return make_error(ErrorCode::IoError, "Could not save the project: " + path_to_utf8(path), e.what());
    }
}

Result<Session> load_project(const std::filesystem::path& path) {
    auto content = read_entire_file(path);
    if (!content) return content.error();

    std::string_view clean = *content;
    if (clean.starts_with("\xEF\xBB\xBF")) clean.remove_prefix(3);
    try {
        const nlohmann::json j = nlohmann::json::parse(clean.begin(), clean.end(), nullptr, false);
        if (j.is_discarded()) {
            return make_error(ErrorCode::ParseError,
                              "Invalid JSON in project file: " + path_to_utf8(path));
        }
        const auto format = j.is_object() ? j.find("format") : j.end();
        const bool known = j.is_object() && (format == j.end() ? j.contains("sheets")
                                                               : *format == std::string(kProjectFormat));
        if (!known) {
            const bool newer = j.is_object() && format != j.end() && format->is_string() &&
                               format->get_ref<const std::string&>().starts_with("statstudio.project.");
            return make_error(ErrorCode::UnsupportedFormat,
                              (newer ? "The project was saved by a newer version of StatStudio: "
                                     : "Not a StatStudio project file: ") + path_to_utf8(path));
        }
        if (!has_valid_column_kinds(j)) {
            return make_error(ErrorCode::ParseError,
                              "The project file has an invalid column type or role: " + path_to_utf8(path));
        }
        auto session = Session::from_json(j);
        if (!session) return session.error();
        session->file_path = path_to_utf8(path);
        return session;
    } catch (const std::exception& e) {
        return make_error(ErrorCode::ParseError, "The project file is damaged: " + path_to_utf8(path), e.what());
    }
}

}  // namespace st::io
