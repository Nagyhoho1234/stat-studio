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
#include "st/io/tabular_io.hpp"
#include "st/model/session.hpp"
#include "st/xmlscript/xml_script.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace st::app {

// Register all compiled-in proc_* libraries into the given ProcedureRegistry.
void register_all_procedures(st::engine::ProcedureRegistry& registry);

// Names of compiled-in procedure domain libraries (e.g. "proc_describe").
[[nodiscard]] std::vector<std::string> compiled_proc_domains();

// Filesystem paths <-> UTF-8 text. Never go through the ANSI code page.
[[nodiscard]] std::filesystem::path path_from_utf8(std::string_view utf8);
[[nodiscard]] std::string path_to_utf8(const std::filesystem::path& path);

// Sheets the request reads its columns from, in input order without repeats.
// Falls back to the active sheet when no input names a column.
[[nodiscard]] std::vector<std::size_t> input_sheets(
    const st::engine::IProcedure& proc,
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request);

// Apply the Select filter and on-the-fly expression inputs, then run the
// procedure. Uses only its arguments, so it can run on a worker thread against
// a snapshot of the DataBook.
[[nodiscard]] st::core::Result<st::engine::ProcedureOutput> execute_request(
    const st::engine::IProcedure& proc,
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job);

// PYTHON_EXEC and R_EXEC: they run a program text given by the user, a project or a
// script file on this computer.
[[nodiscard]] bool runs_external_code(const st::engine::IProcedure& proc);

// Procedures that run user code or write files (tag "side-effects"). They start only at
// the user's request, never because a project is opened or a session restored.
[[nodiscard]] bool has_side_effects(const st::engine::IProcedure& proc);

// Writes output.images into `dir` (created when missing) and returns the files. Names are
// reduced to plain characters; an existing file is kept and the image gets a numbered
// name, which `notes` tells.
[[nodiscard]] st::core::Result<std::vector<std::filesystem::path>> save_images(
    const st::engine::ProcedureOutput& output, const std::filesystem::path& dir,
    std::vector<std::string>* notes = nullptr);

// Which external code may run. Lives as long as the application and is not part of
// the session: nothing read from a file can change it.
struct ExternalCodeRules {
    // `allowed`: every script may run (statcli --allow-scripts). The GUI leaves it off
    // and approves script by script.
    st::engine::ExternalCodePolicy policy;

    // The policy for one request: allowed when everything is, or when exactly this
    // program text was approved for this procedure.
    [[nodiscard]] st::engine::ExternalCodePolicy for_request(
        const st::engine::IProcedure& proc, const st::engine::ProcedureRequest& request) const;
    void approve(const st::engine::IProcedure& proc, const st::engine::ProcedureRequest& request);

    // The program text of the request; empty for other procedures.
    [[nodiscard]] static std::string code_of(const st::engine::IProcedure& proc,
                                             const st::engine::ProcedureRequest& request);

private:
    std::set<std::string> approved_;
};

// A script run on a private copy of the session (see AppService::commit_script).
struct ScriptRun {
    st::model::Session session;
    // `use_approvals`: run the scripts approved one by one too, not only when the
    // policy allows everything.
    ExternalCodeRules external_code;
    bool use_approvals{false};
    std::size_t base_analyses{0};
    std::size_t base_runs{0};
    st::core::Result<st::xmlscript::ScriptExecutionResult> result{
        st::core::make_error(st::core::ErrorCode::ScriptError, "Script was not run")};
};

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

    [[nodiscard]] ExternalCodeRules& external_code() noexcept { return external_code_; }
    [[nodiscard]] const ExternalCodeRules& external_code() const noexcept { return external_code_; }

    // DataBook & sample dataset operations
    [[nodiscard]] static std::vector<st::io::SampleDatasetInfo> list_samples();
    st::core::Result<void> load_sample(std::string_view name,
                                       std::optional<std::size_t> sheet_index = std::nullopt);

    st::core::Result<void> import_csv(const std::filesystem::path& path,
                                      char delimiter = 0,
                                      std::optional<std::size_t> sheet_index = std::nullopt);
    // With a chosen encoding; options.notes receives remarks for the user.
    st::core::Result<void> import_csv(const std::filesystem::path& path,
                                      const st::io::ImportOptions& options,
                                      std::optional<std::size_t> sheet_index = std::nullopt);
    [[nodiscard]] st::core::Result<void> export_csv(
        const std::filesystem::path& path,
        char delimiter = ',',
        std::optional<std::size_t> sheet_index = std::nullopt) const;

    st::core::Result<void> import_geoeas(const std::filesystem::path& path,
                                         std::optional<std::size_t> sheet_index = std::nullopt);
    st::core::Result<void> import_geoeas(const std::filesystem::path& path,
                                         const st::io::ImportOptions& options,
                                         std::optional<std::size_t> sheet_index = std::nullopt);
    [[nodiscard]] st::core::Result<void> export_geoeas(
        const std::filesystem::path& path,
        std::string_view title = {},
        std::optional<std::size_t> sheet_index = std::nullopt) const;

    // Geostatistics Workbench fusion bridge (.gwcol / .gwproj v1)
    st::core::Result<void> import_gwcol(const std::filesystem::path& path,
                                        std::optional<std::size_t> sheet_index = std::nullopt);
    // Only numeric columns can be written; the names of the others are appended to
    // `left_out`.
    [[nodiscard]] st::core::Result<void> export_gwcol(
        const std::filesystem::path& path,
        std::optional<std::size_t> sheet_index = std::nullopt,
        std::vector<std::string>* left_out = nullptr) const;
    // Loads each dataset into its own empty sheet, starting at the active one.
    // Returns the number imported; names of datasets that did not fit (all 26
    // sheets in use) are appended to `skipped`.
    st::core::Result<std::size_t> import_gwproj(const std::filesystem::path& gwproj_dir,
                                                std::vector<std::string>* skipped = nullptr);
    [[nodiscard]] st::core::Result<void> export_gwproj(
        const std::filesystem::path& gwproj_dir,
        const std::string& project_name = {},
        std::optional<std::size_t> sheet_index = std::nullopt,
        std::vector<std::string>* left_out = nullptr) const;

    // Session project persistence (.stproj JSON)
    st::core::Result<void> open_project(const std::filesystem::path& path);
    [[nodiscard]] st::core::Result<void> save_project(const std::filesystem::path& path) const;

    // Unsaved-changes tracking. Every AppService mutation sets the flag; callers
    // that change the session directly must call mark_modified() themselves.
    [[nodiscard]] bool is_modified() const noexcept { return modified_; }
    void mark_modified() noexcept { modified_ = true; }
    void mark_saved() noexcept { modified_ = false; }
    void new_project();

    st::core::Result<void> undo();
    st::core::Result<void> redo();

    // Undoable datasheet mutation helper (pushes ICommand onto Session undo stack).
    st::core::Result<void> apply_sheet_edit(
        std::size_t sheet_index,
        std::string label,
        std::function<void(st::model::Datasheet&)> mutator);

    // Undoable single-cell edit that only touches the edited column. `value` is
    // used for numeric and date columns, `text` for text columns.
    st::core::Result<void> set_cell(std::size_t sheet_index, std::size_t row, std::size_t col,
                                    double value, std::string text);

    // Expression evaluation & computed columns
    [[nodiscard]] st::core::Result<st::expr::EvalResult> eval_expression(
        std::string_view expr,
        std::size_t target_rows = 0) const;

    st::core::Result<std::string> add_computed_column(
        std::string_view col_name,
        std::string_view expr,
        std::optional<std::size_t> sheet_index = std::nullopt);

    // Procedure execution (automatically applies request.select_expr row filter).
    // request.external_code is replaced by what external_code() permits.
    st::core::Result<st::engine::ProcedureOutput> run_procedure(
        std::string_view procedure_id,
        const st::engine::ProcedureRequest& request,
        st::core::JobContext& job,
        bool record_run = true);

    // Write procedure saveable_columns into a datasheet.
    // If key_to_colname is empty, saves all saveable columns under unused names.
    // Otherwise the given names are used as they are and replace existing columns
    // of the same name. A key the output does not have, or one name used twice,
    // is an error. Returns the list of written column names.
    st::core::Result<std::vector<std::string>> save_columns(
        const st::engine::ProcedureOutput& output,
        const std::map<std::string, std::string>& key_to_colname = {},
        std::optional<std::size_t> sheet_index = std::nullopt);

    // XML scripting. Python and R code in it runs only if external_code().policy
    // allows everything, or if it was approved and ScriptRun::use_approvals is set.
    st::core::Result<st::xmlscript::ScriptExecutionResult> run_xml_script(
        std::string_view xml_text,
        st::core::JobContext& job);

    // The same in three steps for a worker thread: prepare_script and
    // commit_script on the session's thread, execute_script anywhere.
    [[nodiscard]] std::shared_ptr<ScriptRun> prepare_script() const;
    static void execute_script(ScriptRun& run, const st::engine::ProcedureRegistry& registry,
                               std::string_view xml_text, st::core::JobContext& job);
    // The requests with Python or R code that a finished run came across.
    [[nodiscard]] std::vector<std::pair<std::shared_ptr<st::engine::IProcedure>, st::engine::ProcedureRequest>>
    external_code_in(const ScriptRun& run) const;
    // Moves the script's sheets (as one undoable step), preferences, analyses and
    // run log into the session. Does nothing when the script itself failed.
    st::core::Result<void> commit_script(ScriptRun& run);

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
                                        std::optional<std::size_t> sheet_index,
                                        const std::string& label);

    st::model::Session session_;
    st::engine::ProcedureRegistry registry_;
    ExternalCodeRules external_code_;
    bool modified_{false};
};

}  // namespace st::app
