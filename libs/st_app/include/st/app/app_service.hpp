#pragma once
// =============================================================================
//  st/app/app_service.hpp — High-level application facade over Session,
//  ProcedureRegistry, DataBook I/O, expressions, XML scripting, and HTML export.
// =============================================================================

#include "st/core/job.hpp"
#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/engine/registry.hpp"
#include "st/expr/evaluator.hpp"
#include "st/io/sample_datasets.hpp"
#include "st/model/session.hpp"
#include "st/xmlscript/xml_script.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace st::app {

// Register all compiled-in proc_* libraries into the given ProcedureRegistry.
void register_all_procedures(st::engine::ProcedureRegistry& registry);

// Names of compiled-in procedure domain libraries (e.g. "proc_describe").
[[nodiscard]] std::vector<std::string> compiled_proc_domains();

class AppService {
public:
    AppService();

    // Accessors
    [[nodiscard]] st::model::Session& session() noexcept { return session_; }
    [[nodiscard]] const st::model::Session& session() const noexcept { return session_; }

    [[nodiscard]] st::engine::ProcedureRegistry& registry() noexcept { return registry_; }
    [[nodiscard]] const st::engine::ProcedureRegistry& registry() const noexcept { return registry_; }

    [[nodiscard]] st::engine::AnalysisRunner runner() const noexcept {
        return st::engine::AnalysisRunner(registry_);
    }

    // DataBook & sample dataset operations
    [[nodiscard]] static std::vector<st::io::SampleDatasetInfo> list_samples();
    st::core::Result<void> load_sample(std::string_view name,
                                       std::optional<std::size_t> sheet_index = std::nullopt);

    st::core::Result<void> import_csv(const std::filesystem::path& path,
                                      char delimiter = 0,
                                      std::optional<std::size_t> sheet_index = std::nullopt);
    [[nodiscard]] st::core::Result<void> export_csv(
        const std::filesystem::path& path,
        char delimiter = ',',
        std::optional<std::size_t> sheet_index = std::nullopt) const;

    st::core::Result<void> import_geoeas(const std::filesystem::path& path,
                                         std::optional<std::size_t> sheet_index = std::nullopt);
    [[nodiscard]] st::core::Result<void> export_geoeas(
        const std::filesystem::path& path,
        std::string_view title = {},
        std::optional<std::size_t> sheet_index = std::nullopt) const;

    // Geostatistics Workbench fusion bridge (.gwcol / .gwproj v1)
    st::core::Result<void> import_gwcol(const std::filesystem::path& path,
                                        std::optional<std::size_t> sheet_index = std::nullopt);
    [[nodiscard]] st::core::Result<void> export_gwcol(
        const std::filesystem::path& path,
        std::optional<std::size_t> sheet_index = std::nullopt) const;
    st::core::Result<std::size_t> import_gwproj(const std::filesystem::path& gwproj_dir);
    [[nodiscard]] st::core::Result<void> export_gwproj(
        const std::filesystem::path& gwproj_dir,
        const std::string& project_name = {},
        std::optional<std::size_t> sheet_index = std::nullopt) const;

    // Session project persistence (.stproj JSON)
    st::core::Result<void> open_project(const std::filesystem::path& path);
    [[nodiscard]] st::core::Result<void> save_project(const std::filesystem::path& path) const;

    // Undoable datasheet mutation helper (pushes ICommand onto Session undo stack).
    st::core::Result<void> apply_sheet_edit(
        std::size_t sheet_index,
        std::string label,
        std::function<void(st::model::Datasheet&)> mutator);

    // Expression evaluation & computed columns
    [[nodiscard]] st::core::Result<st::expr::EvalResult> eval_expression(
        std::string_view expr,
        std::size_t target_rows = 0) const;

    st::core::Result<std::string> add_computed_column(
        std::string_view col_name,
        std::string_view expr,
        std::optional<std::size_t> sheet_index = std::nullopt);

    // Procedure execution (automatically applies request.select_expr row filter)
    st::core::Result<st::engine::ProcedureOutput> run_procedure(
        std::string_view procedure_id,
        const st::engine::ProcedureRequest& request,
        st::core::JobContext& job,
        bool record_run = true);

    // Write procedure saveable_columns into a datasheet.
    // If key_to_colname is empty, saves all saveable columns using their default names.
    // Returns the list of written column names.
    st::core::Result<std::vector<std::string>> save_columns(
        const st::engine::ProcedureOutput& output,
        const std::map<std::string, std::string>& key_to_colname = {},
        std::optional<std::size_t> sheet_index = std::nullopt);

    // XML scripting
    st::core::Result<st::xmlscript::ScriptExecutionResult> run_xml_script(
        std::string_view xml_text,
        st::core::JobContext& job);
    [[nodiscard]] std::string serialize_xml(bool include_globals = true,
                                            bool include_profile = true) const;

    // HTML5 + inline SVG export
    [[nodiscard]] st::core::Result<void> export_html(
        const st::engine::ProcedureOutput& output,
        const std::filesystem::path& path,
        const std::string& title = {}) const;
    [[nodiscard]] std::string export_html_string(
        const st::engine::ProcedureOutput& output,
        const std::string& title = {}) const;
    [[nodiscard]] std::string export_session_html_string(
        const std::vector<st::engine::ProcedureOutput>& outputs,
        const std::string& session_name = "StatStudio Report") const;

private:
    [[nodiscard]] std::size_t resolve_sheet_index(std::optional<std::size_t> idx) const noexcept;
    st::core::Result<void> assign_sheet(st::model::Datasheet sheet,
                                        std::optional<std::size_t> sheet_index);

    st::model::Session session_;
    st::engine::ProcedureRegistry registry_;
};

}  // namespace st::app
