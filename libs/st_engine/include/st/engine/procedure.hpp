#pragma once
// =============================================================================
//  st/engine/procedure.hpp — IProcedure contract for all statistical procedures
// =============================================================================

#include "st/core/job.hpp"
#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/schema.hpp"
#include "st/model/datasheet.hpp"
#include "st/model/preferences.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace st::engine {

struct ProcedureMetadata {
    std::string id;            // Canonical XML/CLI identifier, e.g. "ONEVAR"
    std::string display_name;  // e.g. "One-Variable Analysis"
    std::string menu_path;     // e.g. "Describe/Numeric Data/One-Variable Analysis"
    std::string category;      // e.g. "Describe", "Compare", "Relate", "SPC", "Forecast", "DOE", "Plot", "SnapStats", "Statlets"
    std::string summary;
    std::string spec_file;     // Corresponding .original_md filename
    std::vector<std::string> tags;
    std::vector<std::string> aliases;
};

struct ProcedureRequest {
    std::map<std::string, std::string> inputs;  // field key -> column name / comma list / expr
    std::string select_expr;
    nlohmann::json options = nlohmann::json::object();
    std::vector<std::string> enabled_outputs;   // empty = all default-enabled
    nlohmann::json pane_options = nlohmann::json::object();
    std::vector<size_t> excluded_rows;          // 0-based rows excluded interactively
    st::model::SystemPreferences preferences;

    [[nodiscard]] std::string input_str(const std::string& key,
                                        const std::string& fallback = {}) const;
    [[nodiscard]] std::vector<std::string> input_list(const std::string& key) const;
    [[nodiscard]] double option_double(const std::string& key, double fallback) const;
    [[nodiscard]] int option_int(const std::string& key, int fallback) const;
    [[nodiscard]] bool option_bool(const std::string& key, bool fallback) const;
    [[nodiscard]] std::string option_str(const std::string& key,
                                         const std::string& fallback = {}) const;
    [[nodiscard]] bool output_enabled(const std::string& key, bool default_val = true) const;
    [[nodiscard]] bool is_row_excluded(size_t row) const;
};

class IProcedure {
public:
    virtual ~IProcedure() = default;

    [[nodiscard]] virtual ProcedureMetadata metadata() const = 0;
    [[nodiscard]] virtual std::vector<InputFieldSpec> inputs() const = 0;
    [[nodiscard]] virtual std::vector<OptionSpec> options() const { return {}; }
    [[nodiscard]] virtual std::vector<OutputPaneSpec> outputs() const = 0;
    [[nodiscard]] virtual std::vector<SaveItemSpec> save_items() const { return {}; }

    virtual st::core::Result<ProcedureOutput> run(
        const st::model::DataBook& databook,
        const ProcedureRequest& request,
        st::core::JobContext& job) const = 0;
};

}  // namespace st::engine
