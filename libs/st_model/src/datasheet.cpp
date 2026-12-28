#include "st/model/datasheet.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace st::model {

// ---- Column -----------------------------------------------------------------

std::string Column::as_string(std::size_t row) const {
    if (row >= size()) return {};
    switch (type) {
        case ColumnType::Text:
            return text[row];
        case ColumnType::Numeric: {
            const double v = numeric[row];
            if (st::core::is_nodata(v)) return {};
            std::ostringstream oss;
            oss << std::setprecision(12) << v;
            return oss.str();
        }
        case ColumnType::DateTime: {
            const double v = datetime[row];
            if (st::core::is_nodata(v)) return {};
            std::ostringstream oss;
            oss << std::setprecision(12) << v;
            return oss.str();
        }
    }
    return {};
}

void Column::resize(std::size_t n) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    switch (type) {
        case ColumnType::Numeric:  numeric.resize(n, nan); break;
        case ColumnType::Text:     text.resize(n); break;
        case ColumnType::DateTime: datetime.resize(n, nan); break;
    }
}

void Column::clear() noexcept {
    numeric.clear();
    text.clear();
    datetime.clear();
}

std::vector<double> Column::finite_values() const {
    std::vector<double> out;
    if (type == ColumnType::Numeric) {
        out.reserve(numeric.size());
        for (double v : numeric) {
            if (st::core::is_finite_data(v)) out.push_back(v);
        }
    } else if (type == ColumnType::DateTime) {
        out.reserve(datetime.size());
        for (double v : datetime) {
            if (st::core::is_finite_data(v)) out.push_back(v);
        }
    }
    return out;
}

Column Column::make_numeric(std::string col_name, std::vector<double> vals,
                            std::string col_comment, std::string col_units) {
    Column c;
    c.name = std::move(col_name);
    c.comment = std::move(col_comment);
    c.units = std::move(col_units);
    c.type = ColumnType::Numeric;
    c.numeric = std::move(vals);
    return c;
}

Column Column::make_text(std::string col_name, std::vector<std::string> vals,
                         std::string col_comment) {
    Column c;
    c.name = std::move(col_name);
    c.comment = std::move(col_comment);
    c.type = ColumnType::Text;
    c.text = std::move(vals);
    return c;
}

Column Column::make_datetime(std::string col_name, std::vector<double> epoch_sec,
                             std::string col_comment) {
    Column c;
    c.name = std::move(col_name);
    c.comment = std::move(col_comment);
    c.type = ColumnType::DateTime;
    c.datetime = std::move(epoch_sec);
    return c;
}

// ---- Datasheet --------------------------------------------------------------

Datasheet::Datasheet(std::string sheet_name) : name(std::move(sheet_name)) {}

bool Datasheet::name_eq(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return true;
}

std::size_t Datasheet::row_count() const noexcept {
    std::size_t mx = 0;
    for (const auto& c : columns) {
        mx = std::max(mx, c.size());
    }
    return mx;
}

std::optional<std::size_t> Datasheet::column_index(std::string_view col_name) const noexcept {
    for (std::size_t i = 0; i < columns.size(); ++i) {
        if (name_eq(columns[i].name, col_name)) return i;
    }
    return std::nullopt;
}

Column* Datasheet::column(std::string_view col_name) noexcept {
    auto idx = column_index(col_name);
    return idx ? &columns[*idx] : nullptr;
}

const Column* Datasheet::column(std::string_view col_name) const noexcept {
    auto idx = column_index(col_name);
    return idx ? &columns[*idx] : nullptr;
}

Column& Datasheet::add_column(Column col) {
    if (auto idx = column_index(col.name)) {
        columns[*idx] = std::move(col);
        bump_revision();
        return columns[*idx];
    }
    columns.push_back(std::move(col));
    bump_revision();
    return columns.back();
}

bool Datasheet::remove_column(std::string_view col_name) {
    auto idx = column_index(col_name);
    if (!idx) return false;
    columns.erase(columns.begin() + static_cast<std::ptrdiff_t>(*idx));
    bump_revision();
    return true;
}

void Datasheet::pad_columns_to_max_rows() {
    const std::size_t mx = row_count();
    for (auto& c : columns) {
        if (c.size() < mx) c.resize(mx);
    }
}

// ---- DataBook ---------------------------------------------------------------

DataBook::DataBook() {
    for (std::size_t i = 0; i < kMaxSheets; ++i) {
        sheets_[i].name = std::string(1, sheet_letter(i));
    }
}

char DataBook::sheet_letter(std::size_t index) noexcept {
    return static_cast<char>('A' + (index % kMaxSheets));
}

Datasheet& DataBook::sheet(std::size_t index) {
    return sheets_.at(index);
}

const Datasheet& DataBook::sheet(std::size_t index) const {
    return sheets_.at(index);
}

Datasheet* DataBook::sheet_by_letter(char letter) noexcept {
    const auto upper = static_cast<unsigned char>(std::toupper(static_cast<unsigned char>(letter)));
    if (upper < 'A' || upper > 'Z') return nullptr;
    return &sheets_[static_cast<std::size_t>(upper - 'A')];
}

const Datasheet* DataBook::sheet_by_letter(char letter) const noexcept {
    const auto upper = static_cast<unsigned char>(std::toupper(static_cast<unsigned char>(letter)));
    if (upper < 'A' || upper > 'Z') return nullptr;
    return &sheets_[static_cast<std::size_t>(upper - 'A')];
}

void DataBook::set_active_sheet(std::size_t index) noexcept {
    if (index < kMaxSheets) active_sheet_ = index;
}

const Column* DataBook::resolve_column(std::string_view qualified_name,
                                       std::size_t* out_sheet) const noexcept {
    // Check "A.colname" prefix
    if (qualified_name.size() >= 3 && qualified_name[1] == '.') {
        const auto upper = static_cast<unsigned char>(std::toupper(static_cast<unsigned char>(qualified_name[0])));
        if (upper >= 'A' && upper <= 'Z') {
            const auto idx = static_cast<std::size_t>(upper - 'A');
            if (const auto* col = sheets_[idx].column(qualified_name.substr(2))) {
                if (out_sheet) *out_sheet = idx;
                return col;
            }
            return nullptr;
        }
    }
    // Check active sheet first
    if (const auto* col = sheets_[active_sheet_].column(qualified_name)) {
        if (out_sheet) *out_sheet = active_sheet_;
        return col;
    }
    // Fallback: search remaining sheets A..Z
    for (std::size_t i = 0; i < kMaxSheets; ++i) {
        if (i == active_sheet_) continue;
        if (const auto* col = sheets_[i].column(qualified_name)) {
            if (out_sheet) *out_sheet = i;
            return col;
        }
    }
    return nullptr;
}

Column* DataBook::resolve_column_mut(std::string_view qualified_name,
                                     std::size_t* out_sheet) noexcept {
    return const_cast<Column*>(
        const_cast<const DataBook*>(this)->resolve_column(qualified_name, out_sheet));
}

std::vector<std::string> DataBook::list_columns(bool sorted, bool active_only) const {
    std::vector<std::string> names;
    if (active_only) {
        for (const auto& c : sheets_[active_sheet_].columns) names.push_back(c.name);
    } else {
        for (std::size_t i = 0; i < kMaxSheets; ++i) {
            if (sheets_[i].columns.empty()) continue;
            const std::string prefix = (i == active_sheet_) ? "" : (std::string(1, sheet_letter(i)) + ".");
            for (const auto& c : sheets_[i].columns) names.push_back(prefix + c.name);
        }
    }
    if (sorted) {
        std::sort(names.begin(), names.end(), [](const std::string& a, const std::string& b) {
            for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
                const auto ca = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(a[i])));
                const auto cb = static_cast<unsigned char>(std::tolower(static_cast<unsigned char>(b[i])));
                if (ca != cb) return ca < cb;
            }
            return a.size() < b.size();
        });
    }
    return names;
}

void DataBook::clear() {
    for (std::size_t i = 0; i < kMaxSheets; ++i) {
        sheets_[i] = Datasheet(std::string(1, sheet_letter(i)));
    }
    active_sheet_ = 0;
}

}  // namespace st::model
