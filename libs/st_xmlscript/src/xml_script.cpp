#include "st/core/number.hpp"
#include "st/xmlscript/xml_script.hpp"

#include <nlohmann/json.hpp>
#include <tinyxml2.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace st::xmlscript {

namespace {

constexpr int kMaxDefaultBins = 1000;
constexpr int kMaxTableRows = 1'000'000;
constexpr int kMaxFontSize = 200;

[[nodiscard]] std::string to_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] std::string trim(std::string_view s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n");
    return std::string(s.substr(first, last - first + 1));
}

[[nodiscard]] bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return true;
}

[[nodiscard]] std::optional<std::string> find_attr_ci(
    const tinyxml2::XMLElement* el, std::string_view attr_name) {
    if (!el) return std::nullopt;
    for (const auto* attr = el->FirstAttribute(); attr != nullptr; attr = attr->Next()) {
        if (attr->Name() && iequals(attr->Name(), attr_name)) {
            return std::string(attr->Value() ? attr->Value() : "");
        }
    }
    return std::nullopt;
}

[[nodiscard]] std::string element_value(const tinyxml2::XMLElement* el) {
    if (!el) return {};
    if (auto val = find_attr_ci(el, "Value")) {
        return trim(*val);
    }
    if (const char* txt = el->GetText()) {
        return trim(txt);
    }
    return {};
}

[[nodiscard]] bool parse_bool(std::string_view s, bool& out) noexcept {
    const std::string low = to_lower(trim(s));
    if (low == "true" || low == "yes" || low == "on" || low == "1") {
        out = true;
        return true;
    }
    if (low == "false" || low == "no" || low == "off" || low == "0") {
        out = false;
        return true;
    }
    return false;
}

[[nodiscard]] bool parse_int64(std::string_view s, int64_t& out) noexcept {
    const std::string t = trim(s);
    if (t.empty()) return false;
    const char* begin = t.data();
    const char* end = begin + t.size();
    int64_t val = 0;
    const auto [ptr, ec] = std::from_chars(begin, end, val);
    if (ec == std::errc{} && ptr == end) {
        out = val;
        return true;
    }
    return false;
}

[[nodiscard]] bool parse_int(std::string_view s, int& out) noexcept {
    int64_t val = 0;
    if (!parse_int64(s, val)) return false;
    if (val < std::numeric_limits<int>::min() || val > std::numeric_limits<int>::max()) {
        return false;
    }
    out = static_cast<int>(val);
    return true;
}

[[nodiscard]] bool parse_double(std::string_view s, double& out) noexcept {
    const std::string t = trim(s);
    if (t.empty()) return false;
    const char* begin = t.data();
    const char* end = begin + t.size();
    double val = 0.0;
    const auto [ptr, ec] = st::core::from_chars(begin, end, val);
    if (ec == std::errc{} && ptr == end && std::isfinite(val)) {
        out = val;
        return true;
    }
    return false;
}

[[nodiscard]] nlohmann::json parse_json_scalar(std::string_view raw) {
    const std::string t = trim(raw);
    if (t.empty()) return std::string{};
    bool bval = false;
    if (parse_bool(t, bval)) {
        // Treat bare integer "0"/"1" as integer rather than boolean when untyped,
        // unless it's explicitly true/false/yes/no/on/off.
        if (t == "0" || t == "1") {
            return static_cast<int64_t>(t[0] - '0');
        }
        return bval;
    }
    int64_t ival = 0;
    if (parse_int64(t, ival)) return ival;
    double dval = 0.0;
    if (parse_double(t, dval)) return dval;
    return t;
}

// nullopt when the text does not have the declared type of the option.
[[nodiscard]] std::optional<nlohmann::json> parse_option_value(
    std::string_view raw, const st::engine::OptionSpec* spec) {
    if (!spec) return parse_json_scalar(raw);
    switch (spec->kind) {
        case st::engine::OptionKind::Bool: {
            bool bval = false;
            if (parse_bool(raw, bval)) return nlohmann::json(bval);
            return std::nullopt;
        }
        case st::engine::OptionKind::Int: {
            int64_t ival = 0;
            if (parse_int64(raw, ival)) return nlohmann::json(ival);
            return std::nullopt;
        }
        case st::engine::OptionKind::Double: {
            double dval = 0.0;
            if (parse_double(raw, dval)) return nlohmann::json(dval);
            return std::nullopt;
        }
        case st::engine::OptionKind::String:
        case st::engine::OptionKind::Enum:
            return nlohmann::json(trim(raw));
    }
    return parse_json_scalar(raw);
}

[[nodiscard]] std::string format_double(double v) {
    char buf[64];
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);  // shortest exact form
    return ec == std::errc{} ? std::string(buf, ptr) : std::string{};
}

[[nodiscard]] std::string json_scalar_to_string(const nlohmann::json& v) {
    if (v.is_boolean()) return v.get<bool>() ? "Yes" : "No";
    if (v.is_number_integer()) return std::to_string(v.get<int64_t>());
    if (v.is_number_unsigned()) return std::to_string(v.get<uint64_t>());
    if (v.is_number_float()) return format_double(v.get<double>());
    if (v.is_string()) return v.get<std::string>();
    return v.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

[[nodiscard]] std::string sanitize_xml_tag(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() + 1);
    for (char ch : raw) {
        const auto uch = static_cast<unsigned char>(ch);
        if (std::isalnum(uch) || ch == '_' || ch == '-' || ch == '.') {
            out.push_back(ch);
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) return "Item";
    const auto first = static_cast<unsigned char>(out.front());
    if (!std::isalpha(first) && out.front() != '_') {
        out.insert(out.begin(), '_');
    }
    return out;
}

[[nodiscard]] std::vector<std::string> split_list(std::string_view raw) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&]() {
        std::string t = trim(cur);
        if (!t.empty()) out.push_back(std::move(t));
        cur.clear();
    };
    for (char ch : raw) {
        if (ch == ',' || ch == ';') flush();
        else cur.push_back(ch);
    }
    flush();
    return out;
}

[[nodiscard]] std::optional<std::size_t> parse_indexed_suffix(
    std::string_view key, std::string_view prefix) {
    if (key.size() <= prefix.size()) return std::nullopt;
    if (!iequals(key.substr(0, prefix.size()), prefix)) return std::nullopt;
    int idx = 0;
    if (!parse_int(key.substr(prefix.size()), idx) || idx < 1) return std::nullopt;
    return static_cast<std::size_t>(idx - 1);
}

void log_warning(ScriptExecutionResult& result, std::string message) {
    ++result.warnings;
    result.log.push_back("Warning: " + std::move(message));
}

void log_error(ScriptExecutionResult& result, std::string message) {
    ++result.errors;
    result.log.push_back(std::move(message));
}

// Replaces one sheet and the active sheet index; undo and redo swap them back.
class ReplaceSheetCommand final : public st::core::ICommand {
public:
    ReplaceSheetCommand(st::model::Session& session, std::size_t index, st::model::Datasheet sheet,
                        std::size_t active, std::string label)
        : session_(session), index_(index), sheet_(std::move(sheet)), active_(active),
          label_(std::move(label)) {}

    [[nodiscard]] std::string label() const override { return label_; }
    st::core::Result<void> execute() override { return swap(); }
    st::core::Result<void> undo() override { return swap(); }

private:
    st::core::Result<void> swap() {
        auto& book = session_.databook;
        const auto rev = book.sheet(index_).rev;
        std::swap(book.sheet(index_), sheet_);
        const std::size_t previous = book.active_sheet_index();
        book.set_active_sheet(active_);
        active_ = previous;
        // Revisions only go forward, so that results of either state are seen as stale.
        book.sheet(index_).rev = std::max(book.sheet(index_).rev, rev);
        session_.mark_sheet_changed(index_);
        return {};
    }

    st::model::Session& session_;
    std::size_t index_;
    st::model::Datasheet sheet_;
    std::size_t active_;
    std::string label_;
};

struct ScriptState {
    // Sheets whose last <data> failed ('?' = unknown sheet). Procedures are skipped until
    // they are loaded, because they would run on whatever the sheets held before.
    std::set<char> failed_sheets;
};

void apply_globals_element(
    const tinyxml2::XMLElement* globals_el,
    st::model::SystemPreferences& prefs,
    const std::unordered_map<std::string, st::model::GraphicsProfile>& profiles,
    ScriptExecutionResult& result) {
    for (const auto* child = globals_el->FirstChildElement();
         child != nullptr;
         child = child->NextSiblingElement()) {
        const std::string tag = to_lower(child->Name() ? child->Name() : "");
        const std::string val = element_value(child);
        if (tag.empty()) continue;

        if (tag == "significantdigits" || tag == "sigdigits") {
            int iv = 0;
            if (parse_int(val, iv) && iv >= 1 && iv <= 17) {
                prefs.significant_digits = iv;
            } else {
                ++result.errors;
                result.log.push_back("Invalid SignificantDigits value: " + val);
            }
        } else if (tag == "confidencelevel" || tag == "conflevel") {
            double dv = 0.0;
            if (parse_double(val, dv) && dv > 0.0 && dv < 100.0) {
                prefs.confidence_level = dv;
            } else {
                ++result.errors;
                result.log.push_back("Invalid ConfidenceLevel value: " + val);
            }
        } else if (tag == "alpha") {
            double dv = 0.0;
            if (parse_double(val, dv) && dv > 0.0 && dv < 1.0) {
                prefs.alpha = dv;
            } else {
                ++result.errors;
                result.log.push_back("Invalid Alpha value: " + val);
            }
        } else if (tag == "trimmedmeanpercent" || tag == "trimmedmeanpct") {
            double dv = 0.0;
            if (parse_double(val, dv) && dv >= 0.0 && dv < 50.0) {
                prefs.trimmed_mean_percent = dv;
            } else {
                ++result.errors;
                result.log.push_back("Invalid TrimmedMeanPercent value: " + val);
            }
        } else if (tag == "winsorizedpercent" || tag == "winsorizedpct") {
            double dv = 0.0;
            if (parse_double(val, dv) && dv >= 0.0 && dv < 50.0) {
                prefs.winsorized_percent = dv;
            } else {
                ++result.errors;
                result.log.push_back("Invalid WinsorizedPercent value: " + val);
            }
        } else if (tag == "sortvariablenames" || tag == "sortvars") {
            bool bv = false;
            if (parse_bool(val, bv)) {
                prefs.sort_variable_names = bv;
            } else {
                ++result.errors;
                result.log.push_back("Invalid SortVariableNames value: " + val);
            }
        } else if (tag == "maxtablerows") {
            int iv = 0;
            if (parse_int(val, iv) && iv > 0 && iv <= kMaxTableRows) {
                prefs.max_table_rows = iv;
            } else {
                ++result.errors;
                result.log.push_back("Invalid MaxTableRows value: " + val);
            }
        } else if (tag == "randomseed") {
            std::uint64_t seed = 0;
            const auto [ptr, ec] = std::from_chars(val.data(), val.data() + val.size(), seed);
            if (ec == std::errc{} && ptr == val.data() + val.size()) {
                prefs.random_seed = seed;
            } else {
                log_error(result, "Invalid RandomSeed value: " + val);
            }
        } else if (tag == "defaultbins") {
            int iv = 0;
            if (parse_int(val, iv) && iv >= 0 && iv <= kMaxDefaultBins) {
                prefs.default_bins = iv;
            } else {
                ++result.errors;
                result.log.push_back("Invalid DefaultBins value: " + val);
            }
        } else if (tag == "usescientificnotation" || tag == "scientificnotation") {
            bool bv = false;
            if (parse_bool(val, bv)) {
                prefs.use_scientific_notation = bv;
            } else {
                ++result.errors;
                result.log.push_back("Invalid UseScientificNotation value: " + val);
            }
        } else if (tag == "decimalseparator") {
            if (!val.empty()) prefs.decimal_separator = val;
        } else if (tag == "missingdisplay") {
            prefs.missing_display = val;
        } else if (tag == "graphicsprofile") {
            const std::string key = to_lower(val);
            if (auto it = profiles.find(key); it != profiles.end()) {
                prefs.graphics_profile = it->second;
            } else if (!val.empty()) {
                log_warning(result, "Unknown graphics profile '" + val + "': colors and fonts are unchanged");
                prefs.graphics_profile.id = val;
            }
        } else if (auto slot = parse_indexed_suffix(tag, "toolbarshortcut")) {
            if (*slot < prefs.toolbar_shortcuts.size()) {
                prefs.toolbar_shortcuts[*slot] = val;
            }
        } else {
            log_warning(result, "Ignored unsupported global tag: " + std::string(child->Name()));
        }
    }
}

void apply_profile_element(
    const tinyxml2::XMLElement* profile_el,
    st::model::SystemPreferences& prefs,
    std::unordered_map<std::string, st::model::GraphicsProfile>& profiles,
    ScriptExecutionResult& result) {
    st::model::GraphicsProfile p = prefs.graphics_profile;
    const auto id_attr = find_attr_ci(profile_el, "id");
    const auto name_attr = find_attr_ci(profile_el, "name");
    if (id_attr && !trim(*id_attr).empty()) {
        p.id = trim(*id_attr);
    } else if (name_attr && !trim(*name_attr).empty()) {
        p.id = trim(*name_attr);
    }

    for (const auto* child = profile_el->FirstChildElement();
         child != nullptr;
         child = child->NextSiblingElement()) {
        const std::string tag = to_lower(child->Name() ? child->Name() : "");
        const std::string val = element_value(child);
        if (tag.empty()) continue;

        if (tag == "backgroundcolor" || tag == "bgcolor") {
            p.background_color = val;
        } else if (tag == "plotareacolor" || tag == "plotbackgroundcolor") {
            p.plot_area_color = val;
        } else if (tag == "gridcolor") {
            p.grid_color = val;
        } else if (tag == "axiscolor") {
            p.axis_color = val;
        } else if (tag == "textcolor") {
            p.text_color = val;
        } else if (tag == "fontfamily" || tag == "font") {
            p.font_family = val;
        } else if (tag == "titlefontsize") {
            int iv = 0;
            if (parse_int(val, iv) && iv > 0 && iv <= kMaxFontSize) p.title_font_size = iv;
            else {
                ++result.errors;
                result.log.push_back("Invalid TitleFontSize value: " + val);
            }
        } else if (tag == "axisfontsize") {
            int iv = 0;
            if (parse_int(val, iv) && iv > 0 && iv <= kMaxFontSize) p.axis_font_size = iv;
            else {
                ++result.errors;
                result.log.push_back("Invalid AxisFontSize value: " + val);
            }
        } else if (tag == "labelfontsize") {
            int iv = 0;
            if (parse_int(val, iv) && iv > 0 && iv <= kMaxFontSize) p.label_font_size = iv;
            else {
                ++result.errors;
                result.log.push_back("Invalid LabelFontSize value: " + val);
            }
        } else if (tag == "showgridx") {
            bool bv = false;
            if (parse_bool(val, bv)) p.show_grid_x = bv;
            else {
                ++result.errors;
                result.log.push_back("Invalid ShowGridX value: " + val);
            }
        } else if (tag == "showgridy") {
            bool bv = false;
            if (parse_bool(val, bv)) p.show_grid_y = bv;
            else {
                ++result.errors;
                result.log.push_back("Invalid ShowGridY value: " + val);
            }
        } else if (tag == "grid") {
            const std::string g = to_lower(val);
            if (g == "none" || g == "off" || g == "no") {
                p.show_grid_x = false;
                p.show_grid_y = false;
            } else if (g == "horizontal" || g == "y") {
                p.show_grid_x = false;
                p.show_grid_y = true;
            } else if (g == "vertical" || g == "x") {
                p.show_grid_x = true;
                p.show_grid_y = false;
            } else if (g == "both" || g == "xy" || g == "yes" || g == "on") {
                p.show_grid_x = true;
                p.show_grid_y = true;
            } else {
                log_error(result, "Invalid Grid value: " + val);
            }
        } else if (tag == "showlegend" || tag == "legend") {
            bool bv = false;
            if (parse_bool(val, bv)) p.show_legend = bv;
            else {
                ++result.errors;
                result.log.push_back("Invalid ShowLegend value: " + val);
            }
        } else if (tag == "defaultlinewidth" || tag == "linewidth") {
            double dv = 0.0;
            if (parse_double(val, dv) && dv > 0.0) p.default_line_width = dv;
            else {
                ++result.errors;
                result.log.push_back("Invalid DefaultLineWidth value: " + val);
            }
        } else if (tag == "defaultpointsize" || tag == "pointsize") {
            double dv = 0.0;
            if (parse_double(val, dv) && dv > 0.0) p.default_point_size = dv;
            else {
                ++result.errors;
                result.log.push_back("Invalid DefaultPointSize value: " + val);
            }
        } else if (tag == "palette") {
            auto cols = split_list(val);
            if (!cols.empty()) p.palette = std::move(cols);
        } else if (auto idx = parse_indexed_suffix(tag, "fillcolor")) {
            if (*idx < 32) {
                if (p.palette.size() <= *idx) p.palette.resize(*idx + 1);
                p.palette[*idx] = val;
            }
        } else if (auto idx2 = parse_indexed_suffix(tag, "linecolor")) {
            if (*idx2 < 32) {
                if (p.palette.size() <= *idx2) p.palette.resize(*idx2 + 1);
                p.palette[*idx2] = val;
            }
        } else if (auto idx3 = parse_indexed_suffix(tag, "color")) {
            if (*idx3 < 32) {
                if (p.palette.size() <= *idx3) p.palette.resize(*idx3 + 1);
                p.palette[*idx3] = val;
            }
        } else {
            log_warning(result, "Ignored unsupported profile tag: " + std::string(child->Name()));
        }
    }

    profiles[to_lower(p.id)] = p;
    if (name_attr && !trim(*name_attr).empty()) {
        profiles[to_lower(trim(*name_attr))] = p;
    }
    prefs.graphics_profile = p;
    result.log.push_back("Applied graphics profile: " + p.id);
}

void apply_data_element(
    const tinyxml2::XMLElement* data_el,
    st::model::Session& session,
    const DataLoaderCallback& data_loader,
    ScriptState& state,
    ScriptExecutionResult& result) {
    std::string source = find_attr_ci(data_el, "Source").value_or("");
    std::string sheet_str = find_attr_ci(data_el, "Sheet").value_or("A");

    for (const auto* child = data_el->FirstChildElement();
         child != nullptr;
         child = child->NextSiblingElement()) {
        const std::string tag = to_lower(child->Name() ? child->Name() : "");
        if (tag == "source" && source.empty()) source = element_value(child);
        else if (tag == "sheet") sheet_str = element_value(child);
    }

    source = trim(source);
    sheet_str = trim(sheet_str);
    if (sheet_str.empty()) sheet_str = "A";

    const char sheet_ch = static_cast<char>(
        std::toupper(static_cast<unsigned char>(sheet_str.front())));
    if (sheet_str.size() != 1 || sheet_ch < 'A' || sheet_ch > 'Z') {
        log_error(result, "Invalid Sheet identifier in <data>: " + sheet_str);
        state.failed_sheets.insert('?');
        return;
    }
    const auto sheet_idx = static_cast<std::size_t>(sheet_ch - 'A');
    if (source.empty()) {
        state.failed_sheets.insert(sheet_ch);
        ++result.errors;
        result.log.push_back("Missing Source attribute in <data> element");
        return;
    }

    if (!data_loader) {
        state.failed_sheets.insert(sheet_ch);
        ++result.errors;
        result.log.push_back("No data loader configured for <data> source: " + source);
        return;
    }

    auto loaded = data_loader(source);
    if (!loaded) {
        state.failed_sheets.insert(sheet_ch);
        ++result.errors;
        result.log.push_back("Failed to load data from '" + source + "': " +
                             loaded.error().message);
        return;
    }

    st::model::Datasheet ds = std::move(loaded.value());
    if (ds.name.empty()) ds.name = std::string(1, sheet_ch);
    ds.source_path = source;
    const std::size_t nrows = ds.row_count();
    const std::size_t ncols = ds.col_count();

    if (auto done = session.execute(std::make_unique<ReplaceSheetCommand>(
            session, sheet_idx, std::move(ds), sheet_idx,
            "Script: load data into sheet " + std::string(1, sheet_ch)));
        !done) {
        state.failed_sheets.insert(sheet_ch);
        log_error(result, "Could not store data in sheet " + std::string(1, sheet_ch) + ": " +
                              done.error().message);
        return;
    }
    state.failed_sheets.erase(sheet_ch);
    state.failed_sheets.erase('?');

    result.log.push_back("Loaded data into sheet " + std::string(1, sheet_ch) +
                         " from '" + source + "' (" + std::to_string(nrows) +
                         " rows x " + std::to_string(ncols) + " cols)");
}

constexpr std::string_view kExcludedRowsTag = "ExcludedRows";

// "3, 5" (1-based, as shown in the data table) -> sorted 0-based rows.
[[nodiscard]] bool parse_excluded_rows(std::string_view raw, std::vector<std::size_t>& rows) {
    for (const auto& item : split_list(raw)) {
        int64_t row = 0;
        if (!parse_int64(item, row) || row < 1) return false;
        rows.push_back(static_cast<std::size_t>(row - 1));
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return true;
}

// Makes a sheet active for one procedure and restores the previous one afterwards.
class ActiveSheetScope {
public:
    ActiveSheetScope(st::model::DataBook& book, std::optional<std::size_t> sheet)
        : book_(book), previous_(book.active_sheet_index()) {
        if (sheet) book_.set_active_sheet(*sheet);
    }
    ~ActiveSheetScope() { book_.set_active_sheet(previous_); }
    ActiveSheetScope(const ActiveSheetScope&) = delete;
    ActiveSheetScope& operator=(const ActiveSheetScope&) = delete;

private:
    st::model::DataBook& book_;
    std::size_t previous_;
};

// Procedures that start another program on behalf of the script author.
[[nodiscard]] bool runs_external_code(const std::string& procedure_id) {
    return iequals(procedure_id, "PYTHON_EXEC") || iequals(procedure_id, "R_EXEC");
}

[[nodiscard]] st::engine::ProcedureOutput not_run_output(const st::engine::ProcedureMetadata& meta) {
    st::engine::ProcedureOutput out;
    out.procedure_id = meta.id;
    out.title = meta.display_name;
    out.analysis_summary = "NOT EXECUTED. This XML script contains external code (" + meta.id +
                           "), which was not run because external code was not allowed. "
                           "Review the code, then run the analysis yourself.";
    out.warnings.push_back("The external code was not run: it was not allowed for this XML script.");
    out.alert_status = "warning";
    return out;
}

void execute_proc_element(
    const tinyxml2::XMLElement* proc_el,
    st::model::Session& session,
    const st::engine::ProcedureRegistry& registry,
    st::core::JobContext& job,
    const ProcedureRunnerCallback& proc_runner,
    const st::engine::ExternalCodePolicy& external_code,
    const ScriptState& state,
    ScriptExecutionResult& result,
    bool& cancelled) {
    cancelled = false;
    std::string proc_name = find_attr_ci(proc_el, "Name").value_or("");
    if (proc_name.empty()) {
        proc_name = find_attr_ci(proc_el, "Id").value_or("");
    }
    proc_name = trim(proc_name);
    if (proc_name.empty()) {
        ++result.errors;
        result.log.push_back("Missing Name attribute in <proc> element");
        return;
    }

    auto proc = registry.find(proc_name);
    if (!proc) {
        ++result.errors;
        result.log.push_back("Unknown procedure: " + proc_name);
        session.append_run(proc_name, false, "Unknown procedure", 0.0);
        return;
    }

    if (!state.failed_sheets.empty()) {
        std::string sheets;
        for (char c : state.failed_sheets) sheets += (sheets.empty() ? "" : ", ") + std::string(1, c);
        log_error(result, "Skipped procedure '" + proc_name + "': the data of sheet " + sheets +
                              " could not be loaded");
        return;
    }

    // Optional extension: <proc Name="..." Sheet="B"> runs with sheet B active.
    std::optional<std::size_t> sheet_attr;
    if (const auto text = find_attr_ci(proc_el, "Sheet")) {
        const std::string letter = trim(*text);
        const int ch = letter.size() == 1 ? std::toupper(static_cast<unsigned char>(letter[0])) : 0;
        if (ch < 'A' || ch > 'Z') {
            log_error(result, "Invalid Sheet attribute of procedure '" + proc_name + "': " + letter);
            return;
        }
        sheet_attr = static_cast<std::size_t>(ch - 'A');
    }

    const auto input_specs = proc->inputs();
    const auto option_specs = proc->options();
    const auto output_specs = proc->outputs();
    const auto save_specs = proc->save_items();

    st::engine::ProcedureRequest request;
    request.preferences = session.preferences;
    request.external_code = external_code;

    std::vector<std::pair<std::string, std::string>> save_requests;
    std::vector<std::string> ignored_inputs;
    bool valid = true;

    for (const auto* section = proc_el->FirstChildElement();
         section != nullptr;
         section = section->NextSiblingElement()) {
        const std::string sec_tag = to_lower(section->Name() ? section->Name() : "");

        if (sec_tag == "input") {
            for (const auto* item = section->FirstChildElement();
                 item != nullptr;
                 item = item->NextSiblingElement()) {
                const std::string tag = item->Name() ? item->Name() : "";
                const std::string val = element_value(item);
                if (tag.empty()) continue;

                if (iequals(tag, "select") || iequals(tag, "selectexpr")) {
                    request.select_expr = val;
                    continue;
                }

                if (iequals(tag, kExcludedRowsTag)) {
                    if (!parse_excluded_rows(val, request.excluded_rows)) {
                        log_error(result, "Procedure '" + proc_name + "': invalid ExcludedRows: " + val);
                        valid = false;
                    }
                    continue;
                }

                std::string key = tag;
                bool known = false;
                for (const auto& spec : input_specs) {
                    if (iequals(spec.key, tag)) {
                        key = spec.key;
                        known = true;
                        break;
                    }
                }
                if (!known) {
                    std::string expected = "Select";
                    for (const auto& spec : input_specs) expected += ", " + spec.key;
                    log_error(result, "Procedure '" + proc_name + "' has no input '" + tag +
                                          "' (expected: " + expected + ")");
                    ignored_inputs.push_back(tag);
                }
                request.inputs[key] = val;
            }
        } else if (sec_tag == "options") {
            for (const auto* item = section->FirstChildElement();
                 item != nullptr;
                 item = item->NextSiblingElement()) {
                const std::string tag = item->Name() ? item->Name() : "";
                const std::string val = element_value(item);
                if (tag.empty()) continue;

                std::string key = tag;
                const st::engine::OptionSpec* matched_spec = nullptr;
                for (const auto& spec : option_specs) {
                    if (iequals(spec.key, tag)) {
                        key = spec.key;
                        matched_spec = &spec;
                        break;
                    }
                }
                // Undeclared options are reported by execute_procedure.
                if (auto parsed = parse_option_value(val, matched_spec)) {
                    request.options[key] = std::move(*parsed);
                } else {
                    log_error(result, "Procedure '" + proc_name + "': invalid value for option '" +
                                          key + "': " + val);
                    valid = false;
                }
            }
        } else if (sec_tag == "output") {
            request.outputs_explicit = true;  // <output> lists every pane wanted; empty = none
            for (const auto* item = section->FirstChildElement();
                 item != nullptr;
                 item = item->NextSiblingElement()) {
                const std::string tag = to_lower(item->Name() ? item->Name() : "");
                if (tag == "table" || tag == "graph" || tag == "plot" || tag == "pane") {
                    std::string pane_name = find_attr_ci(item, "Name").value_or("");
                    if (pane_name.empty()) pane_name = element_value(item);
                    pane_name = trim(pane_name);
                    if (pane_name.empty()) continue;

                    std::string canonical = pane_name;
                    bool known = false;
                    for (const auto& spec : output_specs) {
                        if (iequals(spec.key, pane_name)) {
                            canonical = spec.key;
                            known = true;
                            break;
                        }
                    }
                    if (!known) {
                        log_warning(result, "Procedure '" + proc_name + "' has no output '" + pane_name + "'");
                    }

                    if (std::find(request.enabled_outputs.begin(),
                                  request.enabled_outputs.end(),
                                  canonical) == request.enabled_outputs.end()) {
                        request.enabled_outputs.push_back(canonical);
                    }

                    for (const auto* opt = item->FirstChildElement();
                         opt != nullptr;
                         opt = opt->NextSiblingElement()) {
                        const std::string opt_tag = opt->Name() ? opt->Name() : "";
                        if (opt_tag.empty()) continue;
                        if (!request.pane_options.contains(canonical) ||
                            !request.pane_options[canonical].is_object()) {
                            request.pane_options[canonical] = nlohmann::json::object();
                        }
                        request.pane_options[canonical][opt_tag] =
                            parse_json_scalar(element_value(opt));
                    }
                } else {
                    log_warning(result, "Procedure '" + proc_name + "': ignored <" + tag + "> in <output>");
                }
            }
        } else if (sec_tag == "results") {
            for (const auto* item = section->FirstChildElement();
                 item != nullptr;
                 item = item->NextSiblingElement()) {
                const std::string tag = to_lower(item->Name() ? item->Name() : "");
                if (tag == "save") {
                    const std::string item_key =
                        trim(find_attr_ci(item, "Item").value_or(""));
                    const std::string col_name =
                        trim(find_attr_ci(item, "Name").value_or(""));
                    if (item_key.empty() || col_name.empty()) {
                        ++result.errors;
                        result.log.push_back(
                            "Invalid <save> element in procedure " + proc_name +
                            ": both Item and Name attributes are required");
                    } else {
                        save_requests.emplace_back(item_key, col_name);
                    }
                } else {
                    log_warning(result, "Procedure '" + proc_name + "': ignored <" + tag + "> in <results>");
                }
            }
        } else {
            log_warning(result, "Procedure '" + proc_name + "': ignored unknown section <" + sec_tag +
                                    "> (expected: input, options, output, results)");
        }
    }
    if (!valid) {
        result.log.push_back("Skipped procedure '" + proc_name + "' because of the errors above");
        return;
    }

    const ActiveSheetScope sheet_scope(session.databook, sheet_attr);

    const auto meta = proc->metadata();
    const bool blocked = runs_external_code(meta.id) && !external_code.allowed;
    if (blocked) session.append_run(meta.id, false, "Not run: external code was not allowed", 0.0);

    st::core::Result<st::engine::ProcedureOutput> run_res = blocked
        ? st::core::Result<st::engine::ProcedureOutput>(not_run_output(meta))
        : proc_runner
        ? proc_runner(proc_name, request, job)
        : st::engine::AnalysisRunner(registry).run(session, proc_name, request, job, true);
    if (!run_res) {
        if (run_res.error().code == st::core::ErrorCode::Cancelled) {
            cancelled = true;
            return;
        }
        ++result.errors;
        result.log.push_back("Procedure '" + proc_name + "' failed: " +
                             run_res.error().message);
        return;
    }

    st::engine::ProcedureOutput proc_out = std::move(run_res.value());
    if (!blocked) ++result.procedures_run;
    for (const auto& warning : proc_out.warnings) {
        log_warning(result, "Procedure '" + proc_name + "': " + warning);
    }
    // Keep the problem visible wherever the output is shown, not only in the script log.
    for (const auto& tag : ignored_inputs) {
        proc_out.warnings.push_back("The script input '" + tag + "' is not an input of this procedure");
    }

    std::map<std::string, std::string> save_mappings;
    if (blocked) {
        // Nothing to save yet; keep the requests for when the user runs the analysis.
        for (const auto& [item_key, target_name] : save_requests) save_mappings[item_key] = target_name;
        save_requests.clear();
    }
    for (const auto& [item_key, target_name] : save_requests) {
        const st::engine::SavedColumn* found = nullptr;
        for (const auto& sc : proc_out.saveable_columns) {
            if (iequals(sc.key, item_key)) {
                found = &sc;
                break;
            }
        }
        if (!found) {
            for (const auto& spec : save_specs) {
                if (iequals(spec.label, item_key)) {
                    for (const auto& sc : proc_out.saveable_columns) {
                        if (iequals(sc.key, spec.key)) {
                            found = &sc;
                            break;
                        }
                    }
                    if (found) break;
                }
            }
        }

        if (found) {
            st::model::Column col = found->column;
            col.name = target_name;
            const std::size_t active_idx = session.databook.active_sheet_index();
            st::model::Datasheet changed = session.databook.active_sheet();
            changed.add_column(std::move(col));
            if (auto done = session.execute(std::make_unique<ReplaceSheetCommand>(
                    session, active_idx, std::move(changed), active_idx,
                    "Script: save column " + target_name));
                !done) {
                log_error(result, "Could not save column '" + target_name + "': " + done.error().message);
                continue;
            }
            save_mappings[found->key] = target_name;
            result.log.push_back("Saved '" + item_key + "' as column '" +
                                 target_name + "' on sheet " +
                                 std::string(1, st::model::DataBook::sheet_letter(active_idx)));
        } else {
            ++result.errors;
            result.log.push_back("Save item '" + item_key +
                                 "' not available from procedure '" + proc->metadata().id + "'");
        }
    }

    st::model::AnalysisInstance inst;
    inst.procedure_id = proc->metadata().id;
    inst.title = proc_out.title;
    inst.inputs = request.inputs;
    inst.select_expr = request.select_expr;
    inst.options = request.options;
    inst.enabled_outputs = request.enabled_outputs;
    inst.outputs_explicit = request.outputs_explicit;
    inst.pane_options = request.pane_options;
    inst.save_mappings = std::move(save_mappings);
    inst.excluded_rows = request.excluded_rows;
    inst.dependencies.push_back(st::model::Dependency{
        session.databook.active_sheet_index() + 1,
        session.databook.active_sheet().rev,
        {}
    });
    session.add_analysis(std::move(inst));

    result.log.push_back((blocked ? "Not executed: " : "Executed procedure: ") + meta.id);
    result.outputs.push_back(std::move(proc_out));
}

void append_value_el(
    tinyxml2::XMLDocument& doc,
    tinyxml2::XMLElement* parent,
    const std::string& tag,
    const std::string& value) {
    auto* el = doc.NewElement(tag.c_str());
    el->SetAttribute("Value", value.c_str());
    parent->InsertEndChild(el);
}

}  // namespace

st::core::Result<ScriptExecutionResult> execute_xml_script(
    std::string_view xml_text,
    st::model::Session& session,
    const st::engine::ProcedureRegistry& registry,
    st::core::JobContext& job,
    DataLoaderCallback data_loader,
    ProcedureRunnerCallback proc_runner,
    const st::engine::ExternalCodePolicy& external_code) {
    if (xml_text.empty()) {
        return st::core::make_error(st::core::ErrorCode::ParseError,
                                    "XML script is empty");
    }

    tinyxml2::XMLDocument doc;
    const auto err = doc.Parse(xml_text.data(), xml_text.size());
    if (err != tinyxml2::XML_SUCCESS) {
        const char* err_str = doc.ErrorStr();
        return st::core::make_error(
            st::core::ErrorCode::ParseError,
            std::string("XML parse error: ") + (err_str ? err_str : "unknown error"));
    }

    const auto* root = doc.RootElement();
    if (!root || !iequals(root->Name() ? root->Name() : "", "statgraphics")) {
        return st::core::make_error(
            st::core::ErrorCode::ParseError,
            "XML root element must be <statgraphics>");
    }

    ScriptExecutionResult result;
    ScriptState state;
    std::unordered_map<std::string, st::model::GraphicsProfile> profiles;
    profiles[to_lower(session.preferences.graphics_profile.id)] =
        session.preferences.graphics_profile;

    for (const auto* child = root->FirstChildElement();
         child != nullptr;
         child = child->NextSiblingElement()) {
        if (job.is_cancelled()) {
            return st::core::make_error(st::core::ErrorCode::Cancelled,
                                        "XML script execution cancelled");
        }

        const std::string tag = to_lower(child->Name() ? child->Name() : "");
        if (tag == "globals") {
            apply_globals_element(child, session.preferences, profiles, result);
        } else if (tag == "profile") {
            apply_profile_element(child, session.preferences, profiles, result);
        } else if (tag == "data") {
            apply_data_element(child, session, data_loader, state, result);
        } else if (tag == "proc") {
            bool cancelled = false;
            execute_proc_element(child, session, registry, job, proc_runner, external_code, state, result, cancelled);
            if (cancelled) {
                return st::core::make_error(st::core::ErrorCode::Cancelled,
                                            "XML script execution cancelled");
            }
        } else {
            log_warning(result, "Ignored unknown top-level tag: " +
                                 std::string(child->Name() ? child->Name() : ""));
        }
    }

    return result;
}

std::string serialize_session_to_xml(
    const st::model::Session& session,
    bool include_globals,
    bool include_profile) {
    tinyxml2::XMLDocument doc;
    doc.InsertFirstChild(doc.NewDeclaration("xml version=\"1.0\" encoding=\"UTF-8\""));

    auto* root = doc.NewElement("statgraphics");
    doc.InsertEndChild(root);

    if (include_globals) {
        const auto& prefs = session.preferences;
        auto* globals = doc.NewElement("globals");
        root->InsertEndChild(globals);

        append_value_el(doc, globals, "SignificantDigits",
                        std::to_string(prefs.significant_digits));
        append_value_el(doc, globals, "ConfidenceLevel",
                        format_double(prefs.confidence_level));
        append_value_el(doc, globals, "Alpha",
                        format_double(prefs.alpha));
        append_value_el(doc, globals, "TrimmedMeanPercent",
                        format_double(prefs.trimmed_mean_percent));
        append_value_el(doc, globals, "WinsorizedPercent",
                        format_double(prefs.winsorized_percent));
        append_value_el(doc, globals, "SortVariableNames",
                        prefs.sort_variable_names ? "Yes" : "No");
        append_value_el(doc, globals, "MaxTableRows",
                        std::to_string(prefs.max_table_rows));
        append_value_el(doc, globals, "DefaultBins",
                        std::to_string(prefs.default_bins));
        append_value_el(doc, globals, "RandomSeed", std::to_string(prefs.random_seed));
        append_value_el(doc, globals, "UseScientificNotation",
                        prefs.use_scientific_notation ? "Yes" : "No");
        append_value_el(doc, globals, "DecimalSeparator", prefs.decimal_separator);
        if (!prefs.missing_display.empty()) {
            append_value_el(doc, globals, "MissingDisplay", prefs.missing_display);
        }
    }

    if (include_profile) {
        const auto& p = session.preferences.graphics_profile;
        auto* prof = doc.NewElement("profile");
        prof->SetAttribute("id", p.id.c_str());
        root->InsertEndChild(prof);

        append_value_el(doc, prof, "BackgroundColor", p.background_color);
        append_value_el(doc, prof, "PlotAreaColor", p.plot_area_color);
        append_value_el(doc, prof, "GridColor", p.grid_color);
        append_value_el(doc, prof, "AxisColor", p.axis_color);
        append_value_el(doc, prof, "TextColor", p.text_color);
        append_value_el(doc, prof, "FontFamily", p.font_family);
        append_value_el(doc, prof, "TitleFontSize", std::to_string(p.title_font_size));
        append_value_el(doc, prof, "AxisFontSize", std::to_string(p.axis_font_size));
        append_value_el(doc, prof, "LabelFontSize", std::to_string(p.label_font_size));
        append_value_el(doc, prof, "ShowGridX", p.show_grid_x ? "Yes" : "No");
        append_value_el(doc, prof, "ShowGridY", p.show_grid_y ? "Yes" : "No");
        append_value_el(doc, prof, "ShowLegend", p.show_legend ? "Yes" : "No");
        append_value_el(doc, prof, "DefaultLineWidth", format_double(p.default_line_width));
        append_value_el(doc, prof, "DefaultPointSize", format_double(p.default_point_size));
        for (std::size_t i = 0; i < p.palette.size(); ++i) {
            if (!p.palette[i].empty()) {
                append_value_el(doc, prof, "FillColor" + std::to_string(i + 1), p.palette[i]);
            }
        }
    }

    // <data> makes its sheet active, so the active sheet is written last.
    const std::size_t active = session.databook.active_sheet_index();
    std::vector<std::size_t> sheet_order;
    for (std::size_t i = 0; i < st::model::DataBook::kMaxSheets; ++i) {
        if (i != active) sheet_order.push_back(i);
    }
    sheet_order.push_back(active);
    for (const std::size_t i : sheet_order) {
        const auto& sh = session.databook.sheet(i);
        if (sh.source_path.empty()) continue;
        auto* data_el = doc.NewElement("data");
        const std::string letter(1, st::model::DataBook::sheet_letter(i));
        data_el->SetAttribute("Sheet", letter.c_str());
        data_el->SetAttribute("Source", sh.source_path.c_str());
        root->InsertEndChild(data_el);
    }

    for (const auto& inst : session.analyses) {
        auto* proc_el = doc.NewElement("proc");
        proc_el->SetAttribute("Name", inst.procedure_id.c_str());
        if (!inst.dependencies.empty()) {
            const auto id = inst.dependencies.front().object_id;  // sheet index + 1
            if (id >= 1 && id <= st::model::DataBook::kMaxSheets && id != active + 1) {
                const std::string letter(
                    1, st::model::DataBook::sheet_letter(static_cast<std::size_t>(id - 1)));
                proc_el->SetAttribute("Sheet", letter.c_str());
            }
        }
        root->InsertEndChild(proc_el);

        if (!inst.inputs.empty() || !inst.select_expr.empty() || !inst.excluded_rows.empty()) {
            auto* input_el = doc.NewElement("input");
            proc_el->InsertEndChild(input_el);
            for (const auto& [k, v] : inst.inputs) {
                append_value_el(doc, input_el, sanitize_xml_tag(k), v);
            }
            if (!inst.select_expr.empty()) {
                append_value_el(doc, input_el, "Select", inst.select_expr);
            }
            if (!inst.excluded_rows.empty()) {
                std::string rows;
                for (const std::size_t r : inst.excluded_rows) {
                    if (!rows.empty()) rows += ',';
                    rows += std::to_string(r + 1);
                }
                append_value_el(doc, input_el, std::string(kExcludedRowsTag), rows);
            }
        }

        if (inst.options.is_object() && !inst.options.empty()) {
            auto* opts_el = doc.NewElement("options");
            proc_el->InsertEndChild(opts_el);
            for (const auto& [k, v] : inst.options.items()) {
                append_value_el(doc, opts_el, sanitize_xml_tag(k), json_scalar_to_string(v));
            }
        }

        const bool has_pane_opts = inst.pane_options.is_object() && !inst.pane_options.empty();
        if (!inst.enabled_outputs.empty() || inst.outputs_explicit) {
            auto* out_el = doc.NewElement("output");
            proc_el->InsertEndChild(out_el);
            for (const auto& pane_name : inst.enabled_outputs) {
                auto* pane_el = doc.NewElement("pane");
                pane_el->SetAttribute("Name", pane_name.c_str());
                if (has_pane_opts && inst.pane_options.contains(pane_name) &&
                    inst.pane_options[pane_name].is_object()) {
                    for (const auto& [ok, ov] : inst.pane_options[pane_name].items()) {
                        append_value_el(doc, pane_el, sanitize_xml_tag(ok),
                                        json_scalar_to_string(ov));
                    }
                }
                out_el->InsertEndChild(pane_el);
            }
        }

        if (!inst.save_mappings.empty()) {
            auto* res_el = doc.NewElement("results");
            proc_el->InsertEndChild(res_el);
            for (const auto& [item_key, col_name] : inst.save_mappings) {
                auto* save_el = doc.NewElement("save");
                save_el->SetAttribute("Item", item_key.c_str());
                save_el->SetAttribute("Name", col_name.c_str());
                res_el->InsertEndChild(save_el);
            }
        }
    }

    tinyxml2::XMLPrinter printer;
    doc.Print(&printer);
    const std::size_t len =
        printer.CStrSize() > 0 ? static_cast<std::size_t>(printer.CStrSize() - 1) : std::size_t{0};
    return std::string(printer.CStr(), len);
}

}  // namespace st::xmlscript
