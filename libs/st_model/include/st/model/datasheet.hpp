#pragma once
// =============================================================================
//  st/model/datasheet.hpp — Datasheet & 26-sheet DataBook (A..Z)
// =============================================================================

#include "st/core/types.hpp"
#include "st/model/column.hpp"
#include "st/model/ids.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace st::model {

class Datasheet {
public:
    Datasheet() = default;
    explicit Datasheet(std::string name);

    std::string name;
    std::string source_path;
    bool read_only{false};
    Revision rev{1};
    std::vector<Column> columns;
    std::vector<WeightSet> weights;
    std::vector<TransformTable> transforms;
    std::optional<std::array<double, 3>> origin_shift;  // gw::Dataset compat

    [[nodiscard]] std::size_t row_count() const noexcept;
    [[nodiscard]] std::size_t col_count() const noexcept { return columns.size(); }
    [[nodiscard]] bool empty() const noexcept { return columns.empty() || row_count() == 0; }

    [[nodiscard]] std::optional<std::size_t> column_index(std::string_view col_name) const noexcept;
    [[nodiscard]] Column* column(std::string_view col_name) noexcept;
    [[nodiscard]] const Column* column(std::string_view col_name) const noexcept;

    Column& add_column(Column col);
    bool remove_column(std::string_view col_name);
    void pad_columns_to_max_rows();
    void bump_revision() noexcept { ++rev; }

    // Case-insensitive match helper.
    [[nodiscard]] static bool name_eq(std::string_view a, std::string_view b) noexcept;
};

class DataBook {
public:
    static constexpr std::size_t kMaxSheets = 26;  // A..Z per Statgraphics spec

    DataBook();

    [[nodiscard]] Datasheet& sheet(std::size_t index);
    [[nodiscard]] const Datasheet& sheet(std::size_t index) const;
    [[nodiscard]] Datasheet* sheet_by_letter(char letter) noexcept;
    [[nodiscard]] const Datasheet* sheet_by_letter(char letter) const noexcept;
    [[nodiscard]] static char sheet_letter(std::size_t index) noexcept;

    [[nodiscard]] std::size_t active_sheet_index() const noexcept { return active_sheet_; }
    void set_active_sheet(std::size_t index) noexcept;
    [[nodiscard]] Datasheet& active_sheet() { return sheets_[active_sheet_]; }
    [[nodiscard]] const Datasheet& active_sheet() const { return sheets_[active_sheet_]; }

    // Case-insensitive. Tries the literal name on the active sheet, then "A.col" as a column of
    // sheet A, then the literal name on the other sheets.
    [[nodiscard]] const Column* resolve_column(std::string_view qualified_name,
                                               std::size_t* out_sheet = nullptr) const noexcept;
    [[nodiscard]] Column* resolve_column_mut(std::string_view qualified_name,
                                             std::size_t* out_sheet = nullptr) noexcept;

    // List all column names across populated sheets (optionally qualified when ambiguous).
    [[nodiscard]] std::vector<std::string> list_columns(bool sorted = false,
                                                        bool active_only = true) const;

    void clear();

private:
    std::array<Datasheet, kMaxSheets> sheets_;
    std::size_t active_sheet_{0};
};

}  // namespace st::model
