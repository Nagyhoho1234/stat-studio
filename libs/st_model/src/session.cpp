#include "st/model/session.hpp"
#include "st/model/json_util.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <exception>
#include <iomanip>
#include <limits>
#include <new>
#include <stdexcept>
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
    p.id = json_field_or(j, "id", p.id);
    p.background_color = json_field_or(j, "background_color", p.background_color);
    p.plot_area_color = json_field_or(j, "plot_area_color", p.plot_area_color);
    p.grid_color = json_field_or(j, "grid_color", p.grid_color);
    p.axis_color = json_field_or(j, "axis_color", p.axis_color);
    p.text_color = json_field_or(j, "text_color", p.text_color);
    p.font_family = json_field_or(j, "font_family", p.font_family);
    p.title_font_size = json_field_or(j, "title_font_size", p.title_font_size);
    p.axis_font_size = json_field_or(j, "axis_font_size", p.axis_font_size);
    p.label_font_size = json_field_or(j, "label_font_size", p.label_font_size);
    p.show_grid_x = json_field_or(j, "show_grid_x", p.show_grid_x);
    p.show_grid_y = json_field_or(j, "show_grid_y", p.show_grid_y);
    p.show_legend = json_field_or(j, "show_legend", p.show_legend);
    p.palette = json_field_or(j, "palette", p.palette);
    p.default_line_width = json_field_or(j, "default_line_width", p.default_line_width);
    p.default_point_size = json_field_or(j, "default_point_size", p.default_point_size);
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
        {"graphics_profile", graphics_profile.to_json()},
        {"random_seed", random_seed}
    };
}

SystemPreferences SystemPreferences::from_json(const nlohmann::json& j) {
    SystemPreferences s;
    if (!j.is_object()) return s;
    s.significant_digits = json_field_or(j, "significant_digits", s.significant_digits);
    s.confidence_level = json_field_or(j, "confidence_level", s.confidence_level);
    s.alpha = json_field_or(j, "alpha", s.alpha);
    s.sort_variable_names = json_field_or(j, "sort_variable_names", s.sort_variable_names);
    s.max_table_rows = json_field_or(j, "max_table_rows", s.max_table_rows);
    s.trimmed_mean_percent = json_field_or(j, "trimmed_mean_percent", s.trimmed_mean_percent);
    s.winsorized_percent = json_field_or(j, "winsorized_percent", s.winsorized_percent);
    s.default_bins = json_field_or(j, "default_bins", s.default_bins);
    s.use_scientific_notation = json_field_or(j, "use_scientific_notation", s.use_scientific_notation);
    s.decimal_separator = json_field_or(j, "decimal_separator", s.decimal_separator);
    s.missing_display = json_field_or(j, "missing_display", s.missing_display);
    s.random_seed = json_field_or(j, "random_seed", s.random_seed);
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

constexpr const char* kProjectFormat = "statstudio.project.v1";

// JSON has no infinities, so they are written as text; missing values are null.
nlohmann::json number_to_json(double v) {
    if (st::core::is_nodata(v) || std::isnan(v)) return nullptr;
    if (std::isinf(v)) return v > 0.0 ? "inf" : "-inf";
    return v;
}

double number_from_json(const nlohmann::json& j) {
    if (j.is_number()) return j.get<double>();
    if (j.is_null()) return std::numeric_limits<double>::quiet_NaN();
    if (j == "inf") return std::numeric_limits<double>::infinity();
    if (j == "-inf") return -std::numeric_limits<double>::infinity();
    throw std::invalid_argument("expected a number, got " + j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace));
}

nlohmann::json numbers_to_json(const std::vector<double>& values) {
    nlohmann::json out = nlohmann::json::array();
    for (double v : values) out.push_back(number_to_json(v));
    return out;
}

const nlohmann::json& array_field(const nlohmann::json& j, const char* key) {
    static const nlohmann::json kEmpty = nlohmann::json::array();
    const auto it = j.find(key);
    if (it == j.end() || it->is_null()) return kEmpty;
    if (!it->is_array()) throw std::invalid_argument("field '" + std::string(key) + "' must be an array");
    return *it;
}

std::vector<double> numbers_from_json(const nlohmann::json& j, const char* key) {
    std::vector<double> out;
    const auto& arr = array_field(j, key);
    out.reserve(arr.size());
    for (const auto& item : arr) out.push_back(number_from_json(item));
    return out;
}

template <typename E>
E enum_field(const nlohmann::json& j, const char* key, E last) {
    const int v = json_field(j, key, 0);
    if (v < 0 || v > static_cast<int>(last)) {
        throw std::invalid_argument("field '" + std::string(key) + "' is out of range");
    }
    return static_cast<E>(v);
}

nlohmann::json object_field(const nlohmann::json& j, const char* key) {
    const auto it = j.find(key);
    return (it == j.end() || it->is_null()) ? nlohmann::json::object() : *it;
}

nlohmann::json column_to_json(const Column& c) {
    nlohmann::json j{
        {"name", c.name},
        {"comment", c.comment},
        {"units", c.units},
        {"type", static_cast<int>(c.type)},
        {"role", static_cast<int>(c.role)}
    };
    switch (c.type) {
        case ColumnType::Numeric:  j["values"] = numbers_to_json(c.numeric); break;
        case ColumnType::Text:     j["values"] = c.text; break;
        case ColumnType::DateTime: j["values"] = numbers_to_json(c.datetime); break;
    }
    return j;
}

Column column_from_json(const nlohmann::json& j) {
    Column c;
    c.name = json_field(j, "name", std::string{});
    c.comment = json_field(j, "comment", std::string{});
    c.units = json_field(j, "units", std::string{});
    c.type = enum_field(j, "type", ColumnType::DateTime);
    c.role = enum_field(j, "role", ColumnRole::Group);
    switch (c.type) {
        case ColumnType::Numeric:  c.numeric = numbers_from_json(j, "values"); break;
        case ColumnType::DateTime: c.datetime = numbers_from_json(j, "values"); break;
        case ColumnType::Text:
            for (const auto& item : array_field(j, "values")) {
                if (!item.is_string() && !item.is_null()) {
                    throw std::invalid_argument("text column '" + c.name + "' contains a non-text value");
                }
                c.text.push_back(item.is_string() ? item.get<std::string>() : std::string{});
            }
            break;
    }
    return c;
}

nlohmann::json weights_to_json(const std::vector<WeightSet>& sets) {
    nlohmann::json out = nlohmann::json::array();
    for (const auto& w : sets) {
        nlohmann::json j{{"name", w.name}, {"w", numbers_to_json(w.w)}};
        if (w.producer) j["producer"] = *w.producer;
        out.push_back(std::move(j));
    }
    return out;
}

WeightSet weight_set_from_json(const nlohmann::json& j) {
    WeightSet w;
    w.name = json_field(j, "name", std::string{});
    w.w = numbers_from_json(j, "w");
    if (j.contains("producer") && !j["producer"].is_null()) {
        w.producer = json_field(j, "producer", kNullObjectId);
    }
    return w;
}

nlohmann::json transforms_to_json(const std::vector<TransformTable>& tables) {
    nlohmann::json out = nlohmann::json::array();
    const auto tail = [](const TransformTable::Tail& t) {
        return nlohmann::json{{"option", t.option}, {"param", number_to_json(t.param)}};
    };
    for (const auto& t : tables) {
        nlohmann::json rows = nlohmann::json::array();
        for (const auto& [a, b] : t.table) rows.push_back(nlohmann::json::array({number_to_json(a), number_to_json(b)}));
        nlohmann::json j{
            {"kind", static_cast<int>(t.kind)},
            {"source_variable", t.source_variable},
            {"table", std::move(rows)},
            {"lower", tail(t.lower)},
            {"upper", tail(t.upper)},
            {"zmin", number_to_json(t.zmin)},
            {"zmax", number_to_json(t.zmax)},
            {"lambda", number_to_json(t.lambda)}
        };
        if (t.weight_set) j["weight_set"] = *t.weight_set;
        out.push_back(std::move(j));
    }
    return out;
}

TransformTable transform_from_json(const nlohmann::json& j) {
    const auto num = [](const nlohmann::json& o, const char* key, double fallback) {
        return o.contains(key) ? number_from_json(o.at(key)) : fallback;
    };
    const auto tail = [&](const char* key) {
        const auto o = object_field(j, key);
        TransformTable::Tail t;
        t.option = json_field(o, "option", t.option);
        t.param = num(o, "param", t.param);
        return t;
    };
    TransformTable t;
    t.kind = enum_field(j, "kind", TransformTable::Kind::BoxCox);
    t.source_variable = json_field(j, "source_variable", std::string{});
    if (j.contains("weight_set") && !j["weight_set"].is_null()) {
        t.weight_set = json_field(j, "weight_set", std::string{});
    }
    for (const auto& row : array_field(j, "table")) {
        if (!row.is_array() || row.size() != 2) throw std::invalid_argument("transform table rows must be pairs");
        t.table.emplace_back(number_from_json(row[0]), number_from_json(row[1]));
    }
    t.lower = tail("lower");
    t.upper = tail("upper");
    t.zmin = num(j, "zmin", t.zmin);
    t.zmax = num(j, "zmax", t.zmax);
    t.lambda = num(j, "lambda", t.lambda);
    return t;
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
    auto& sheet = databook.sheet(sheet_index);
    sheet.rev = std::max(sheet.rev, highest_rev_[sheet_index]) + 1;
    highest_rev_[sheet_index] = sheet.rev;
    for (auto& a : analyses) {
        for (const auto& dep : a.dependencies) {
            if (dep.object_id == sheet_index + 1) {
                a.stale = true;
            }
        }
    }
}

namespace {
template <typename Step>
st::core::Result<void> run_guarded(Step&& step) {
    try {
        return step();
    } catch (const std::bad_alloc&) {
        return st::core::make_error(st::core::ErrorCode::OutOfMemory, "Not enough memory");
    } catch (const std::exception& e) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, std::string("Command failed: ") + e.what());
    }
}
}  // namespace

st::core::Result<void> Session::execute(std::unique_ptr<st::core::ICommand> cmd) {
    if (!cmd) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Null command");
    auto res = run_guarded([&] { return cmd->execute(); });
    if (!res) return res;
    if (!undo_stack_.empty() && undo_stack_.back()->can_merge_with(*cmd)) {
        undo_stack_.back()->merge_from(*cmd);
    } else {
        undo_stack_.push_back(std::move(cmd));
        if (undo_stack_.size() > kMaxUndo) undo_stack_.erase(undo_stack_.begin());
    }
    redo_stack_.clear();
    return {};
}

st::core::Result<void> Session::undo() {
    if (undo_stack_.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Nothing to undo");
    }
    auto res = run_guarded([&] { return undo_stack_.back()->undo(); });
    if (!res) return res;
    redo_stack_.push_back(std::move(undo_stack_.back()));
    undo_stack_.pop_back();
    return {};
}

st::core::Result<void> Session::redo() {
    if (redo_stack_.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Nothing to redo");
    }
    auto res = run_guarded([&] { return redo_stack_.back()->execute(); });
    if (!res) return res;
    undo_stack_.push_back(std::move(redo_stack_.back()));
    redo_stack_.pop_back();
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
        const bool unused = sh.columns.empty() && sh.source_path.empty() && sh.weights.empty() &&
                            sh.transforms.empty() && !sh.origin_shift && !sh.read_only &&
                            sh.name == std::string(1, DataBook::sheet_letter(i));
        if (unused) continue;
        nlohmann::json cols_json = nlohmann::json::array();
        for (const auto& c : sh.columns) cols_json.push_back(column_to_json(c));
        nlohmann::json sheet_json{
            {"index", i},
            {"name", sh.name},
            {"source_path", sh.source_path},
            {"read_only", sh.read_only},
            {"rev", sh.rev},
            {"columns", std::move(cols_json)}
        };
        if (!sh.weights.empty()) sheet_json["weights"] = weights_to_json(sh.weights);
        if (!sh.transforms.empty()) sheet_json["transforms"] = transforms_to_json(sh.transforms);
        if (sh.origin_shift) sheet_json["origin_shift"] = *sh.origin_shift;
        sheets_json.push_back(std::move(sheet_json));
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
            {"outputs_explicit", a.outputs_explicit},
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

    nlohmann::json runs_json = nlohmann::json::array();
    for (const auto& r : run_log) {
        runs_json.push_back({
            {"id", r.id},
            {"procedure_id", r.procedure_id},
            {"timestamp", r.timestamp_iso},
            {"success", r.success},
            {"message", r.message},
            {"elapsed_ms", number_to_json(r.elapsed_ms)}
        });
    }

    return nlohmann::json{
        {"format", kProjectFormat},
        {"name", name},
        {"active_sheet", databook.active_sheet_index()},
        {"preferences", preferences.to_json()},
        {"sheets", std::move(sheets_json)},
        {"analyses", std::move(analyses_json)},
        {"reporter", std::move(rep_json)},
        {"gallery", std::move(gal_json)},
        {"dashboard", std::move(dash_json)},
        {"statlog", statlog_entries},
        {"run_log", std::move(runs_json)},
        {"next_id", next_id_},
        {"owner_password_hash", owner_password_hash},
        {"user_password_hash", user_password_hash},
        {"read_only_user", read_only_user}
    };
}

namespace {

void read_sheet(DataBook& book, const nlohmann::json& j) {
    const auto idx = json_field(j, "index", std::size_t{0});
    if (idx >= DataBook::kMaxSheets) throw std::invalid_argument("sheet index is out of range");
    auto& sh = book.sheet(idx);
    sh.name = json_field(j, "name", sh.name);
    sh.source_path = json_field(j, "source_path", std::string{});
    sh.read_only = json_field(j, "read_only", false);
    sh.rev = json_field(j, "rev", Revision{1});
    sh.columns.clear();
    for (const auto& c : array_field(j, "columns")) sh.columns.push_back(column_from_json(c));
    for (const auto& w : array_field(j, "weights")) sh.weights.push_back(weight_set_from_json(w));
    for (const auto& t : array_field(j, "transforms")) sh.transforms.push_back(transform_from_json(t));
    const auto shift = json_field(j, "origin_shift", std::vector<double>{});
    if (shift.size() == 3) sh.origin_shift = std::array<double, 3>{shift[0], shift[1], shift[2]};
}

AnalysisInstance read_analysis(const nlohmann::json& j) {
    using StringMap = std::map<std::string, std::string>;
    AnalysisInstance a;
    a.id = json_field(j, "id", kNullObjectId);
    a.procedure_id = json_field(j, "procedure_id", std::string{});
    a.title = json_field(j, "title", std::string{});
    a.inputs = json_field(j, "inputs", StringMap{});
    a.select_expr = json_field(j, "select_expr", std::string{});
    a.options = object_field(j, "options");
    a.enabled_outputs = json_field(j, "enabled_outputs", std::vector<std::string>{});
    a.outputs_explicit = json_field(j, "outputs_explicit", false);
    a.pane_options = object_field(j, "pane_options");
    a.save_mappings = json_field(j, "save_mappings", StringMap{});
    for (const auto& d : array_field(j, "dependencies")) {
        a.dependencies.push_back(Dependency{json_field(d, "object_id", kNullObjectId),
                                            json_field(d, "rev", Revision{0}),
                                            json_field(d, "part", std::string{})});
    }
    a.excluded_rows = json_field(j, "excluded_rows", std::vector<std::size_t>{});
    a.stale = json_field(j, "stale", false);
    a.rev = json_field(j, "rev", Revision{1});
    return a;
}

}  // namespace

st::core::Result<Session> Session::from_json(const nlohmann::json& j) {
    using st::core::ErrorCode;
    using st::core::make_error;
    if (!j.is_object()) {
        return make_error(ErrorCode::ParseError, "Project JSON must be an object");
    }
    if (const auto it = j.find("format"); it != j.end()) {
        if (*it != kProjectFormat) {
            return make_error(ErrorCode::ParseError, "Unsupported project format (expected " +
                                                         std::string(kProjectFormat) + ")");
        }
    } else if (!j.contains("sheets")) {
        return make_error(ErrorCode::ParseError, "Not a StatStudio project");
    }
    try {
        const std::string none;
        Session s;
        s.name = json_field(j, "name", std::string("Untitled"));
        s.preferences = SystemPreferences::from_json(object_field(j, "preferences"));
        for (const auto& sheet : array_field(j, "sheets")) read_sheet(s.databook, sheet);
        s.databook.set_active_sheet(json_field(j, "active_sheet", std::size_t{0}));
        for (const auto& a : array_field(j, "analyses")) (void)s.add_analysis(read_analysis(a));
        for (const auto& r : array_field(j, "reporter")) {
            s.reporter.push_back(ReportEntry{json_field(r, "title", none), json_field(r, "html_content", none),
                                             json_field(r, "source_procedure", none)});
        }
        for (const auto& g : array_field(j, "gallery")) {
            s.gallery.push_back(GallerySlot{json_field(g, "page", 0), json_field(g, "slot", 0),
                                            json_field(g, "title", none), object_field(g, "plot_json")});
        }
        for (const auto& d : array_field(j, "dashboard")) {
            s.dashboard.push_back(DashboardPane{json_field(d, "index", 0), json_field(d, "title", none),
                                                json_field(d, "alert_status", std::string("ok")),
                                                json_field(d, "summary", none),
                                                json_field(d, "source_procedure", none),
                                                object_field(d, "plot_json")});
        }
        s.statlog_entries = json_field(j, "statlog", std::vector<std::string>{});
        for (const auto& r : array_field(j, "run_log")) {
            RunRecord rec;
            rec.id = json_field(r, "id", kNullObjectId);
            rec.procedure_id = json_field(r, "procedure_id", none);
            rec.timestamp_iso = json_field(r, "timestamp", none);
            rec.success = json_field(r, "success", true);
            rec.message = json_field(r, "message", none);
            rec.elapsed_ms = json_field(r, "elapsed_ms", 0.0);
            s.next_id_ = std::max(s.next_id_, rec.id + 1);
            s.run_log.push_back(std::move(rec));
        }
        s.next_id_ = std::max(s.next_id_, json_field(j, "next_id", ObjectId{1}));
        s.owner_password_hash = json_field(j, "owner_password_hash", none);
        s.user_password_hash = json_field(j, "user_password_hash", none);
        s.read_only_user = json_field(j, "read_only_user", false);
        return s;
    } catch (const std::exception& e) {
        return make_error(ErrorCode::ParseError, std::string("Invalid project file: ") + e.what());
    }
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
    highest_rev_.fill(0);
}

}  // namespace st::model
