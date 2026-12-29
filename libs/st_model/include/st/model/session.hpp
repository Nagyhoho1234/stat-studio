#pragma once
// =============================================================================
//  st/model/session.hpp — Session (StatFolio), Undo/Redo, Reporter, Gallery,
//  Dashboard, and RunRecord persistence.
// =============================================================================

#include "st/core/command.hpp"
#include "st/core/types.hpp"
#include "st/model/datasheet.hpp"
#include "st/model/ids.hpp"
#include "st/model/preferences.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace st::model {

struct AnalysisInstance {
    ObjectId id{kNullObjectId};
    std::string procedure_id;
    std::string title;
    std::map<std::string, std::string> inputs;
    std::string select_expr;
    nlohmann::json options = nlohmann::json::object();
    std::vector<std::string> enabled_outputs;
    nlohmann::json pane_options = nlohmann::json::object();
    std::map<std::string, std::string> save_mappings;
    std::vector<Dependency> dependencies;
    std::vector<size_t> excluded_rows;
    bool stale{false};
    Revision rev{1};
    bool outputs_explicit{false};  // see st::engine::ProcedureRequest::outputs_explicit
};

struct RunRecord {
    ObjectId id{kNullObjectId};
    std::string procedure_id;
    std::string timestamp_iso;
    bool success{true};
    std::string message;
    double elapsed_ms{0.0};
};

struct ReportEntry {
    std::string title;
    std::string html_content;
    std::string source_procedure;
};

struct GallerySlot {
    int page{0};
    int slot{0};
    std::string title;
    nlohmann::json plot_json;
};

struct DashboardPane {
    int index{0};
    std::string title;
    std::string alert_status{"ok"};  // "ok", "warning", "alert"
    std::string summary;
    std::string source_procedure;
    nlohmann::json plot_json;
};

class Session {
public:
    Session();

    std::string name{"Untitled"};
    std::string file_path;
    std::string owner_password_hash;
    std::string user_password_hash;
    bool read_only_user{false};

    DataBook databook;
    SystemPreferences preferences;
    std::vector<AnalysisInstance> analyses;
    std::vector<RunRecord> run_log;
    std::vector<ReportEntry> reporter;
    std::vector<GallerySlot> gallery;
    std::vector<DashboardPane> dashboard;
    std::vector<std::string> statlog_entries;

    // Analysis management with dependency & staleness tracking
    ObjectId add_analysis(AnalysisInstance inst);
    AnalysisInstance* find_analysis(ObjectId id) noexcept;
    const AnalysisInstance* find_analysis(ObjectId id) const noexcept;
    bool remove_analysis(ObjectId id);
    // Gives the sheet a revision it never had before (also after an undo restored older
    // contents) and marks dependent analyses stale.
    void mark_sheet_changed(size_t sheet_index);

    // Undo / Redo command stack. A command that throws or fails yields an Error and leaves both
    // stacks as they were. Only the latest kMaxUndo commands are kept.
    static constexpr std::size_t kMaxUndo = 200;
    st::core::Result<void> execute(std::unique_ptr<st::core::ICommand> cmd);
    st::core::Result<void> undo();
    st::core::Result<void> redo();
    [[nodiscard]] bool can_undo() const noexcept { return !undo_stack_.empty(); }
    [[nodiscard]] bool can_redo() const noexcept { return !redo_stack_.empty(); }
    [[nodiscard]] std::string undo_label() const;
    [[nodiscard]] std::string redo_label() const;
    void clear_undo() noexcept;

    // Run log (append-only, outside undo stack)
    ObjectId append_run(std::string procedure_id, bool success, std::string message, double elapsed_ms);

    // Serialization (.stproj JSON). from_json never throws: malformed content, another "format"
    // or an object that is not a project gives ParseError.
    [[nodiscard]] nlohmann::json to_json() const;
    static st::core::Result<Session> from_json(const nlohmann::json& j);

    void reset();

private:
    ObjectId next_id_{1};
    std::array<Revision, DataBook::kMaxSheets> highest_rev_{};
    std::vector<std::unique_ptr<st::core::ICommand>> undo_stack_;
    std::vector<std::unique_ptr<st::core::ICommand>> redo_stack_;
};

}  // namespace st::model
