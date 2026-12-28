#pragma once
// =============================================================================
//  st/model/column.hpp — typed columns, WeightSet, TransformTable
//  Fusion-compatible with Geostatistics Workbench gw/model/dataset.hpp.
// =============================================================================

#include "st/core/types.hpp"
#include "st/model/ids.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace st::model {

enum class ColumnType : uint8_t {
    Numeric,
    Text,
    DateTime
};

// Mirrors gw::ColumnRole for seamless fusion with geostat-workbench.
enum class ColumnRole : uint8_t {
    Other,
    X,
    Y,
    Z,
    Variable,
    Weight,
    Secondary,
    Time,
    Group
};

struct Column {
    std::string name;
    std::string comment;
    std::string units;
    ColumnType type{ColumnType::Numeric};
    ColumnRole role{ColumnRole::Other};

    // Numeric values (NaN = missing)
    std::vector<double> numeric;
    // Text values (empty string = missing when type == Text)
    std::vector<std::string> text;
    // Epoch seconds (NaN = missing when type == DateTime)
    std::vector<double> datetime;

    [[nodiscard]] std::size_t size() const noexcept {
        switch (type) {
            case ColumnType::Numeric:  return numeric.size();
            case ColumnType::Text:     return text.size();
            case ColumnType::DateTime: return datetime.size();
        }
        return 0;
    }

    [[nodiscard]] bool is_missing(std::size_t row) const noexcept {
        if (row >= size()) return true;
        switch (type) {
            case ColumnType::Numeric:  return st::core::is_nodata(numeric[row]);
            case ColumnType::Text:     return text[row].empty();
            case ColumnType::DateTime: return st::core::is_nodata(datetime[row]);
        }
        return true;
    }

    [[nodiscard]] double as_double(std::size_t row) const noexcept {
        if (row >= size()) return std::numeric_limits<double>::quiet_NaN();
        switch (type) {
            case ColumnType::Numeric:  return numeric[row];
            case ColumnType::DateTime: return datetime[row];
            case ColumnType::Text:     return std::numeric_limits<double>::quiet_NaN();
        }
        return std::numeric_limits<double>::quiet_NaN();
    }

    [[nodiscard]] std::string as_string(std::size_t row) const;
    void resize(std::size_t n);
    void clear() noexcept;

    [[nodiscard]] std::vector<double> finite_values() const;

    static Column make_numeric(std::string name, std::vector<double> vals,
                               std::string comment = {}, std::string units = {});
    static Column make_text(std::string name, std::vector<std::string> vals,
                            std::string comment = {});
    static Column make_datetime(std::string name, std::vector<double> epoch_sec,
                                std::string comment = {});
};

// Compatible with gw::WeightSet (declustering or analysis weights).
struct WeightSet {
    std::string name;
    std::vector<double> w;
    std::optional<ObjectId> producer;
};

// Compatible with gw::TransformTable (normal score / log / Box-Cox lookup).
struct TransformTable {
    enum class Kind : uint8_t { NormalScore, Log, BoxCox };
    Kind kind{Kind::NormalScore};
    std::string source_variable;
    std::optional<std::string> weight_set;
    std::vector<std::pair<double, double>> table;
    struct Tail {
        int option{1};
        double param{1.0};
    };
    Tail lower;
    Tail upper;
    double zmin{0.0};
    double zmax{0.0};
    double lambda{1.0};  // Box-Cox parameter
};

}  // namespace st::model
