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

// Permission to run user scripts in an external interpreter. Granted per request by the
// application after the user agreed. It is never written to, or read from, a project or script
// file: opening someone else's file must not run code or choose the program that runs it.
struct ExternalCodePolicy {
    bool allowed{false};
    std::string python_path;  // empty = search
    std::string r_path;       // empty = search
    int timeout_seconds{60};
};

struct ProcedureRequest {
    std::map<std::string, std::string> inputs;  // field key -> column name / comma list / expr
    std::string select_expr;
    nlohmann::json options = nlohmann::json::object();
    std::vector<std::string> enabled_outputs;   // empty = all default-enabled (see outputs_explicit)
    bool outputs_explicit{false};               // true: enabled_outputs is exhaustive, empty = none
    nlohmann::json pane_options = nlohmann::json::object();
    std::vector<size_t> excluded_rows;          // 0-based excluded rows; must be sorted ascending
                                                // (execute_procedure sorts and de-duplicates)
    st::model::SystemPreferences preferences;
    ExternalCodePolicy external_code;           // default: scripts are not run

    [[nodiscard]] std::string input_str(const std::string& key,
                                        const std::string& fallback = {}) const;
    [[nodiscard]] std::vector<std::string> input_list(const std::string& key) const;
    [[nodiscard]] double option_double(const std::string& key, double fallback) const;
    [[nodiscard]] int option_int(const std::string& key, int fallback) const;
    [[nodiscard]] bool option_bool(const std::string& key, bool fallback) const;
    // Numbers and booleans are returned as text.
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
