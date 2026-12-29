#pragma once
// =============================================================================
//  st/engine/schema.hpp — declarative procedure input/option/output/save schemas
//  Drives Qt 6 UI dialogs, CLI flags, XML scripting, and StatWizard automatically.
// =============================================================================

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace st::engine {

enum class InputKind : uint8_t {
    NumericColumn,
    CategoricalColumn,
    AnyColumn,
    NumericColumnList,
    AnyColumnList,
    DateTimeColumn,
    Expression,
    ScalarNumber,
    Integer
};

struct InputFieldSpec {
    std::string key;           // e.g. "Data", "Y", "X", "Group", "Frequencies"
    std::string label;         // Human-readable UI label
    InputKind kind{InputKind::NumericColumn};
    bool required{true};
    std::string description;
    std::string default_value;
};

enum class OptionKind : uint8_t {
    Bool,
    Int,
    Double,
    String,
    Enum
};

// default_value is the effective default: the engine fills it in when the caller omits the
// option. A null default means "unset / automatic" and is never filled in.
struct OptionSpec {
    std::string key;
    std::string label;
    OptionKind kind{OptionKind::Double};
    nlohmann::json default_value;
    double min_val{0.0};
    double max_val{0.0};
    bool has_bounds{false};
    std::vector<std::string> enum_choices;
    std::string description;
    bool required{false};      // no usable default: must be supplied by the caller
};

enum class OutputKind : uint8_t {
    SummaryText,
    Table,
    Plot
};

struct OutputPaneSpec {
    std::string key;
    std::string title;
    OutputKind kind{OutputKind::Table};
    bool default_enabled{true};
    std::vector<OptionSpec> pane_options;
};

struct SaveItemSpec {
    std::string key;
    std::string label;
    std::string default_column_name;
    std::string description;
};

}  // namespace st::engine
