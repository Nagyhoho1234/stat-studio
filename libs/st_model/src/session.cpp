#include "st/model/session.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>

namespace st::model {

// ---- GraphicsProfile --------------------------------------------------------

nlohmann::json GraphicsProfile::to_json() const {
    return nlohmann::json{
        {"id", id},
        {"background_color", background_color},
        {"plot_area_color", plot_area_color},
        {"grid_color", grid_color},
        {"axis_color", axis_color},
        {"text_color", text_color},
        {"font_family", font_family},
        {"title_font_size", title_font_size},
        {"axis_font_size", axis_font_size},
        {"label_font_size", label_font_size},
        {"show_grid_x", show_grid_x},
        {"show_grid_y", show_grid_y},
        {"show_legend", show_legend},
        {"palette", palette},
        {"default_line_width", default_line_width},
        {"default_point_size", default_point_size}
    };
}

GraphicsProfile GraphicsProfile::from_json(const nlohmann::json& j) {
    GraphicsProfile p;
    if (!j.is_object()) return p;
    p.id = j.value("id", p.id);
    p.background_color = j.value("background_color", p.background_color);
    p.plot_area_color = j.value("plot_area_color", p.plot_area_color);
    p.grid_color = j.value("grid_color", p.grid_color);
    p.axis_color = j.value("axis_color", p.axis_color);
    p.text_color = j.value("text_color", p.text_color);
    p.font_family = j.value("font_family", p.font_family);
    p.title_font_size = j.value("title_font_size", p.title_font_size);
    p.axis_font_size = j.value("axis_font_size", p.axis_font_size);
    p.label_font_size = j.value("label_font_size", p.label_font_size);
    p.show_grid_x = j.value("show_grid_x", p.show_grid_x);
    p.show_grid_y = j.value("show_grid_y", p.show_grid_y);
    p.show_legend = j.value("show_legend", p.show_legend);
    if (j.contains("palette") && j["palette"].is_array()) {
        p.palette = j["palette"].get<std::vector<std::string>>();
    }
    p.default_line_width = j.value("default_line_width", p.default_line_width);
    p.default_point_size = j.value("default_point_size", p.default_point_size);
    return p;
}

// ---- SystemPreferences ------------------------------------------------------

nlohmann::json SystemPreferences::to_json() const {
    return nlohmann::json{
        {"significant_digits", significant_digits},
        {"confidence_level", confidence_level},
        {"alpha", alpha},
        {"sort_variable_names", sort_variable_names},
        {"max_table_rows", max_table_rows},
        {"trimmed_mean_percent", trimmed_mean_percent},
        {"winsorized_percent", winsorized_percent},
        {"default_bins", default_bins},
        {"use_scientific_notation", use_scientific_notation},
        {"decimal_separator", decimal_separator},
        {"missing_display", missing_display},
        {"toolbar_shortcuts", toolbar_shortcuts},
        {"graphics_profile", graphics_profile.to_json()}
    };
}

SystemPreferences SystemPreferences::from_json(const nlohmann::json& j) {
    SystemPreferences s;
    if (!j.is_object()) return s;
    s.significant_digits = j.value("significant_digits", s.significant_digits);
    s.confidence_level = j.value("confidence_level", s.confidence_level);
    s.alpha = j.value("alpha", s.alpha);
    s.sort_variable_names = j.value("sort_variable_names", s.sort_variable_names);
    s.max_table_rows = j.value("max_table_rows", s.max_table_rows);
    s.trimmed_mean_percent = j.value("trimmed_mean_percent", s.trimmed_mean_percent);
    s.winsorized_percent = j.value("winsorized_percent", s.winsorized_percent);
    s.default_bins = j.value("default_bins", s.default_bins);
    s.use_scientific_notation = j.value("use_scientific_notation", s.use_scientific_notation);
    s.decimal_separator = j.value("decimal_separator", s.decimal_separator);
    s.missing_display = j.value("missing_display", s.missing_display);
    if (j.contains("toolbar_shortcuts") && j["toolbar_shortcuts"].is_array()) {
        const auto& arr = j["toolbar_shortcuts"];
        for (std::size_t i = 0; i < std::min<std::size_t>(arr.size(), s.toolbar_shortcuts.size()); ++i) {
            if (arr[i].is_string()) s.toolbar_shortcuts[i] = arr[i].get<std::string>();
        }
    }
    if (j.contains("graphics_profile")) {
        s.graphics_profile = GraphicsProfile::from_json(j["graphics_profile"]);
    }
    return s;
}

// ---- Session ----------------------------------------------------------------

namespace {
std::string now_iso_utc() {
    using clock = std::chrono::system_clock;
    const auto t = clock::to_time_t(clock::now());
    std::tm tm_buf{};
#ifdef _WIN32
    gmtime_s(&tm_buf, &t);
#else
    gmtime_r(&t, &tm_buf);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm_buf, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

nlohmann::json column_to_json(const Column& c) {
    nlohmann::json j{
        {"name", c.name},
        {"comment", c.comment},
        {"units", c.units},
        {"type", static_cast<int>(c.type)},
        {"role", static_cast<int>(c.role)}
    };
    if (c.type == ColumnType::Numeric) {
        nlohmann::json vals = nlohmann::json::array();
        for (double v : c.numeric) {
            if (st::core::is_nodata(v) || !std::isfinite(v)) vals.push_back(nullptr);
            else vals.push_back(v);
        }
        j["values"] = std::move(vals);
    } else if (c.type == ColumnType::Text) {
        j["values"] = c.text;
    } else {
        nlohmann::json vals = nlohmann::json::array();
        for (double v : c.datetime) {
            if (st::core::is_nodata(v) || !std::isfinite(v)) vals.push_back(nullptr);
            else vals.push_back(v);
        }
        j["values"] = std::move(vals);
    }
    return j;
}

Column column_from_json(const nlohmann::json& j) {
    Column c;
    c.name = j.value("name", "");
    c.comment = j.value("comment", "");
    c.units = j.value("units", "");
    c.type = static_cast<ColumnType>(j.value("type", 0));
    c.role = static_cast<ColumnRole>(j.value("role", 0));
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (j.contains("values") && j["values"].is_array()) {
        for (const auto& item : j["values"]) {
            if (c.type == ColumnType::Text) {
                c.text.push_back(item.is_string() ? item.get<std::string>() : "");
            } else {
                double v = item.is_number() ? item.get<double>() : nan;
                if (c.type == ColumnType::Numeric) c.numeric.push_back(v);
                else c.datetime.push_back(v);
            }
        }
    }
    return c;
}
}  // namespace

Session::Session() = default;

ObjectId Session::add_analysis(AnalysisInstance inst) {
    if (inst.id == kNullObjectId) inst.id = next_id_++;
    else if (inst.id >= next_id_) next_id_ = inst.id + 1;
    const ObjectId id = inst.id;
    analyses.push_back(std::move(inst));
    return id;
}

AnalysisInstance* Session::find_analysis(ObjectId id) noexcept {
    for (auto& a : analyses) {
        if (a.id == id) return &a;
    }
    return nullptr;
}

const AnalysisInstance* Session::find_analysis(ObjectId id) const noexcept {
    for (const auto& a : analyses) {
        if (a.id == id) return &a;
    }
    return nullptr;
}

bool Session::remove_analysis(ObjectId id) {
    auto it = std::find_if(analyses.begin(), analyses.end(),
                           [id](const AnalysisInstance& a) { return a.id == id; });
    if (it == analyses.end()) return false;
    analyses.erase(it);
    return true;
}

void Session::mark_sheet_changed(size_t sheet_index) {
    databook.sheet(sheet_index).bump_revision();
    for (auto& a : analyses) {
        for (const auto& dep : a.dependencies) {
            if (dep.object_id == sheet_index + 1) {
                a.stale = true;
            }
        }
    }
}

st::core::Result<void> Session::execute(std::unique_ptr<st::core::ICommand> cmd) {
    if (!cmd) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Null command");
    auto res = cmd->execute();
    if (!res) return res;
    if (!undo_stack_.empty() && undo_stack_.back()->can_merge_with(*cmd)) {
        undo_stack_.back()->merge_from(*cmd);
    } else {
        undo_stack_.push_back(std::move(cmd));
    }
    redo_stack_.clear();
    return {};
}

st::core::Result<void> Session::undo() {
    if (undo_stack_.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Nothing to undo");
    }
    auto cmd = std::move(undo_stack_.back());
    undo_stack_.pop_back();
    auto res = cmd->undo();
    if (!res) {
        undo_stack_.push_back(std::move(cmd));
        return res;
    }
    redo_stack_.push_back(std::move(cmd));
    return {};
}

st::core::Result<void> Session::redo() {
    if (redo_stack_.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Nothing to redo");
    }
    auto cmd = std::move(redo_stack_.back());
    redo_stack_.pop_back();
    auto res = cmd->execute();
    if (!res) {
        redo_stack_.push_back(std::move(cmd));
        return res;
    }
    undo_stack_.push_back(std::move(cmd));
    return {};
}

std::string Session::undo_label() const {
    return undo_stack_.empty() ? std::string{} : undo_stack_.back()->label();
}

std::string Session::redo_label() const {
    return redo_stack_.empty() ? std::string{} : redo_stack_.back()->label();
}

void Session::clear_undo() noexcept {
    undo_stack_.clear();
    redo_stack_.clear();
}

ObjectId Session::append_run(std::string procedure_id, bool success,
                             std::string message, double elapsed_ms) {
    RunRecord r;
    r.id = next_id_++;
    r.procedure_id = std::move(procedure_id);
    r.timestamp_iso = now_iso_utc();
    r.success = success;
    r.message = std::move(message);
    r.elapsed_ms = elapsed_ms;
    const ObjectId id = r.id;
    run_log.push_back(std::move(r));
    return id;
}

nlohmann::json Session::to_json() const {
    nlohmann::json sheets_json = nlohmann::json::array();
    for (std::size_t i = 0; i < DataBook::kMaxSheets; ++i) {
        const auto& sh = databook.sheet(i);
        if (sh.columns.empty() && sh.source_path.empty()) continue;
        nlohmann::json cols_json = nlohmann::json::array();
        for (const auto& c : sh.columns) cols_json.push_back(column_to_json(c));
        sheets_json.push_back({
            {"index", i},
            {"name", sh.name},
            {"source_path", sh.source_path},
            {"read_only", sh.read_only},
            {"rev", sh.rev},
            {"columns", std::move(cols_json)}
        });
    }

    nlohmann::json analyses_json = nlohmann::json::array();
    for (const auto& a : analyses) {
        nlohmann::json deps_json = nlohmann::json::array();
        for (const auto& d : a.dependencies) {
            deps_json.push_back({{"object_id", d.object_id}, {"rev", d.rev}, {"part", d.part}});
        }
        analyses_json.push_back({
            {"id", a.id},
            {"procedure_id", a.procedure_id},
            {"title", a.title},
            {"inputs", a.inputs},
            {"select_expr", a.select_expr},
            {"options", a.options},
            {"enabled_outputs", a.enabled_outputs},
            {"pane_options", a.pane_options},
            {"save_mappings", a.save_mappings},
            {"dependencies", std::move(deps_json)},
            {"excluded_rows", a.excluded_rows},
            {"stale", a.stale},
            {"rev", a.rev}
        });
    }

    nlohmann::json rep_json = nlohmann::json::array();
    for (const auto& r : reporter) {
        rep_json.push_back({
            {"title", r.title},
            {"html_content", r.html_content},
            {"source_procedure", r.source_procedure}
        });
    }

    nlohmann::json gal_json = nlohmann::json::array();
    for (const auto& g : gallery) {
        gal_json.push_back({
            {"page", g.page},
            {"slot", g.slot},
            {"title", g.title},
            {"plot_json", g.plot_json}
        });
    }

    nlohmann::json dash_json = nlohmann::json::array();
    for (const auto& d : dashboard) {
        dash_json.push_back({
            {"index", d.index},
            {"title", d.title},
            {"alert_status", d.alert_status},
            {"summary", d.summary},
            {"source_procedure", d.source_procedure},
            {"plot_json", d.plot_json}
        });
    }

    return nlohmann::json{
        {"format", "statstudio.project.v1"},
        {"name", name},
        {"active_sheet", databook.active_sheet_index()},
        {"preferences", preferences.to_json()},
        {"sheets", std::move(sheets_json)},
        {"analyses", std::move(analyses_json)},
        {"reporter", std::move(rep_json)},
        {"gallery", std::move(gal_json)},
        {"dashboard", std::move(dash_json)},
        {"statlog", statlog_entries}
    };
}

st::core::Result<Session> Session::from_json(const nlohmann::json& j) {
    if (!j.is_object()) {
        return st::core::make_error(st::core::ErrorCode::ParseError, "Project JSON must be an object");
    }
    Session s;
    s.name = j.value("name", "Untitled");
    if (j.contains("preferences")) {
        s.preferences = SystemPreferences::from_json(j["preferences"]);
    }
    if (j.contains("sheets") && j["sheets"].is_array()) {
        for (const auto& sj : j["sheets"]) {
            const auto idx = sj.value("index", static_cast<std::size_t>(0));
            if (idx >= DataBook::kMaxSheets) continue;
            auto& sh = s.databook.sheet(idx);
            sh.name = sj.value("name", sh.name);
            sh.source_path = sj.value("source_path", "");
            sh.read_only = sj.value("read_only", false);
            sh.rev = sj.value("rev", static_cast<Revision>(1));
            sh.columns.clear();
            if (sj.contains("columns") && sj["columns"].is_array()) {
                for (const auto& cj : sj["columns"]) {
                    sh.columns.push_back(column_from_json(cj));
                }
            }
        }
    }
    s.databook.set_active_sheet(j.value("active_sheet", static_cast<std::size_t>(0)));
    if (j.contains("analyses") && j["analyses"].is_array()) {
        for (const auto& aj : j["analyses"]) {
            AnalysisInstance a;
            a.id = aj.value("id", kNullObjectId);
            a.procedure_id = aj.value("procedure_id", "");
            a.title = aj.value("title", "");
            if (aj.contains("inputs") && aj["inputs"].is_object()) {
                a.inputs = aj["inputs"].get<std::map<std::string, std::string>>();
            }
            a.select_expr = aj.value("select_expr", "");
            if (aj.contains("options")) a.options = aj["options"];
            if (aj.contains("enabled_outputs") && aj["enabled_outputs"].is_array()) {
                a.enabled_outputs = aj["enabled_outputs"].get<std::vector<std::string>>();
            }
            if (aj.contains("pane_options")) a.pane_options = aj["pane_options"];
            if (aj.contains("save_mappings") && aj["save_mappings"].is_object()) {
                a.save_mappings = aj["save_mappings"].get<std::map<std::string, std::string>>();
            }
            if (aj.contains("dependencies") && aj["dependencies"].is_array()) {
                for (const auto& dj : aj["dependencies"]) {
                    a.dependencies.push_back(Dependency{
                        dj.value("object_id", kNullObjectId),
                        dj.value("rev", static_cast<Revision>(0)),
                        dj.value("part", "")
                    });
                }
            }
            if (aj.contains("excluded_rows") && aj["excluded_rows"].is_array()) {
                a.excluded_rows = aj["excluded_rows"].get<std::vector<size_t>>();
            }
            a.stale = aj.value("stale", false);
            a.rev = aj.value("rev", static_cast<Revision>(1));
            s.add_analysis(std::move(a));
        }
    }
    if (j.contains("reporter") && j["reporter"].is_array()) {
        for (const auto& rj : j["reporter"]) {
            s.reporter.push_back(ReportEntry{
                rj.value("title", ""),
                rj.value("html_content", ""),
                rj.value("source_procedure", "")
            });
        }
    }
    if (j.contains("gallery") && j["gallery"].is_array()) {
        for (const auto& gj : j["gallery"]) {
            s.gallery.push_back(GallerySlot{
                gj.value("page", 0),
                gj.value("slot", 0),
                gj.value("title", ""),
                gj.value("plot_json", nlohmann::json::object())
            });
        }
    }
    if (j.contains("dashboard") && j["dashboard"].is_array()) {
        for (const auto& dj : j["dashboard"]) {
            s.dashboard.push_back(DashboardPane{
                dj.value("index", 0),
                dj.value("title", ""),
                dj.value("alert_status", "ok"),
                dj.value("summary", ""),
                dj.value("source_procedure", ""),
                dj.value("plot_json", nlohmann::json::object())
            });
        }
    }
    if (j.contains("statlog") && j["statlog"].is_array()) {
        s.statlog_entries = j["statlog"].get<std::vector<std::string>>();
    }
    return s;
}

void Session::reset() {
    name = "Untitled";
    file_path.clear();
    owner_password_hash.clear();
    user_password_hash.clear();
    read_only_user = false;
    databook.clear();
    preferences = SystemPreferences{};
    analyses.clear();
    run_log.clear();
    reporter.clear();
    gallery.clear();
    dashboard.clear();
    statlog_entries.clear();
    clear_undo();
    next_id_ = 1;
}

}  // namespace st::model
