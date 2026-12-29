// =============================================================================
//  statcli — Headless command-line runner for StatStudio
// =============================================================================

#include "st/app/app_service.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <csignal>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

using nlohmann::json;

// Exit codes: 0 success, 1 the work failed, 2 the command line is wrong, 130 cancelled.
constexpr int kFailed = 1;
constexpr int kUsage = 2;
constexpr int kCancelled = 130;

constexpr std::string_view kUsageList = "  statcli list [--json] [--category <cat>]\n";
constexpr std::string_view kUsageDescribe = "  statcli describe <ID> [--json]\n";
constexpr std::string_view kUsageRun =
    "  statcli run <ID> [--sample <name> | --data <path>] [--input k=v ...]\n"
    "              [--encoding <name>] [--opt k=v ...] [--select <expr>] [--json]\n"
    "              [--html <out.html>] [--save <out.csv>] [--images-dir <dir>]\n"
    "              [--allow-scripts] [--python <path>] [--rscript <path>]\n"
    "              [--script-timeout <seconds>]\n";
constexpr std::string_view kScriptNotes =
    "\n"
    "  --allow-scripts   let PYTHON_EXEC and R_EXEC run their code on this computer.\n"
    "                    Off by default; use it only with code you trust.\n"
    "  --python, --rscript   interpreter to use instead of the one found automatically\n"
    "  --script-timeout  stop a script after this many seconds (default 60)\n";
constexpr std::string_view kRunNotes =
    "\n"
    "  --data   CSV/TSV, GeoEAS (.dat, .gslib, .geoeas) or .gwcol file\n"
    "  --encoding  auto (default), utf-8, utf-16, utf-16be, windows-1250, windows-1252\n"
    "  --save   write the data sheet with the result columns appended as CSV\n"
    "  Data may be left out for procedures without required inputs.\n"
    "  --images-dir      save the pictures a script produced; existing files are kept\n"
    "  Use 'statcli describe <ID>' for the input and option names.\n";
constexpr std::string_view kUsageScript =
    "  statcli script <file.sgs> [--json] [--html <out.html>]\n"
    "              [--allow-scripts] [--python <path>] [--rscript <path>]\n"
    "              [--script-timeout <seconds>]\n";
constexpr std::string_view kUsageGwproj =
    "  statcli import-gwproj <dir.gwproj> [--save <out.stproj>]\n";
constexpr std::string_view kUsageSelfTest = "  statcli self-test\n";

void print_usage(std::ostream& os) {
    os << "StatStudio CLI (statcli)\n"
       << "Usage:\n"
       << kUsageList << kUsageDescribe << kUsageRun << kUsageScript << kUsageGwproj << kUsageSelfTest
       << "\nExit codes: 0 success, 1 failure, 2 wrong command line, 130 cancelled (Ctrl+C).\n";
}

int usage_error(const std::string& message, std::string_view usage) {
    std::cerr << "Error: " << message << "\nUsage:\n" << usage;
    return kUsage;
}

[[nodiscard]] bool wants_help(const std::vector<std::string>& args) {
    return std::any_of(args.begin(), args.end(),
                       [](const std::string& a) { return a == "--help" || a == "-h"; });
}

int print_help(std::string_view usage, std::string_view notes = {}, std::string_view more = {}) {
    std::cout << "Usage:\n" << usage << notes << more;
    return 0;
}

// Value of the flag at args[i]; reports a missing one. Advances i.
[[nodiscard]] bool take_value(const std::vector<std::string>& args, std::size_t& i,
                              std::string& value, std::string& error) {
    if (i + 1 >= args.size() || args[i + 1].rfind("--", 0) == 0) {
        error = "missing value after " + args[i];
        return false;
    }
    value = args[++i];
    return true;
}

// Handles --allow-scripts and its companions. False: args[i] is something else.
[[nodiscard]] bool take_script_flag(const std::vector<std::string>& args, std::size_t& i,
                                    st::engine::ExternalCodePolicy& policy, std::string& error) {
    const std::string flag = args[i];
    if (flag == "--allow-scripts") {
        policy.allowed = true;
        return true;
    }
    if (flag != "--python" && flag != "--rscript" && flag != "--script-timeout") return false;
    std::string value;
    if (!take_value(args, i, value, error)) return true;
    if (flag == "--script-timeout") {
        int seconds = 0;
        const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), seconds);
        if (ec != std::errc{} || end != value.data() + value.size() || seconds < 1) {
            error = "--script-timeout needs a whole number of seconds, got '" + value + "'";
        } else {
            policy.timeout_seconds = seconds;
        }
        return true;
    }
    std::error_code ec;
    const auto path = std::filesystem::absolute(st::app::path_from_utf8(value), ec);
    if (ec || !std::filesystem::is_regular_file(path, ec)) {
        error = "no such program: " + value;
    } else {
        (flag == "--python" ? policy.python_path : policy.r_path) = st::app::path_to_utf8(path);
    }
    return true;
}

// Text from data files need not be valid UTF-8; a plain dump() would throw on it.
[[nodiscard]] std::string to_text(const json& j, int indent) {
    return j.dump(indent, ' ', false, json::error_handler_t::replace);
}

void print_json(const json& j) {
    std::cout << to_text(j, 2) << "\n";
}

// The job Ctrl+C cancels.
st::core::JobContext g_job;

#ifdef _WIN32
BOOL WINAPI on_console_event(DWORD type) {
    if (type != CTRL_C_EVENT || g_job.is_cancelled()) return FALSE;  // second time: terminate
    g_job.request_cancel();
    return TRUE;
}
#else
void on_interrupt(int sig) {
    g_job.request_cancel();
    std::signal(sig, SIG_DFL);
}
#endif

[[nodiscard]] std::string to_lower_copy(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] std::string input_kind_name(st::engine::InputKind k) {
    switch (k) {
        case st::engine::InputKind::NumericColumn:     return "NumericColumn";
        case st::engine::InputKind::CategoricalColumn: return "CategoricalColumn";
        case st::engine::InputKind::AnyColumn:         return "AnyColumn";
        case st::engine::InputKind::NumericColumnList: return "NumericColumnList";
        case st::engine::InputKind::AnyColumnList:     return "AnyColumnList";
        case st::engine::InputKind::DateTimeColumn:    return "DateTimeColumn";
        case st::engine::InputKind::Expression:        return "Expression";
        case st::engine::InputKind::ScalarNumber:      return "ScalarNumber";
        case st::engine::InputKind::Integer:           return "Integer";
    }
    return "Unknown";
}

[[nodiscard]] std::string option_kind_name(st::engine::OptionKind k) {
    switch (k) {
        case st::engine::OptionKind::Bool:   return "Bool";
        case st::engine::OptionKind::Int:    return "Int";
        case st::engine::OptionKind::Double: return "Double";
        case st::engine::OptionKind::String: return "String";
        case st::engine::OptionKind::Enum:   return "Enum";
    }
    return "Unknown";
}

[[nodiscard]] std::string output_kind_name(st::engine::OutputKind k) {
    switch (k) {
        case st::engine::OutputKind::SummaryText: return "SummaryText";
        case st::engine::OutputKind::Table:       return "Table";
        case st::engine::OutputKind::Plot:        return "Plot";
    }
    return "Unknown";
}

[[nodiscard]] bool split_kv(const std::string& token, std::string& key, std::string& value) {
    const auto pos = token.find('=');
    if (pos == std::string::npos || pos == 0) return false;
    key = token.substr(0, pos);
    value = token.substr(pos + 1);
    return true;
}

[[nodiscard]] int cmd_list(const st::app::AppService& app, const std::vector<std::string>& args) {
    if (wants_help(args)) return print_help(kUsageList);
    bool as_json = false;
    std::string category;
    std::string error;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--json") {
            as_json = true;
        } else if (args[i] == "--category") {
            if (!take_value(args, i, category, error)) return usage_error(error, kUsageList);
        } else {
            return usage_error("unknown argument for list: " + args[i], kUsageList);
        }
    }

    const auto items = category.empty()
        ? app.registry().list_all()
        : app.registry().list_by_category(category);
    if (!category.empty() && items.empty()) {
        std::set<std::string> known;
        for (const auto& m : app.registry().list_all()) known.insert(m.category);
        std::string names;
        for (const auto& k : known) names += (names.empty() ? "" : ", ") + k;
        std::cerr << "Error: unknown category '" << category << "'. Categories: " << names << "\n";
        return kUsage;
    }

    if (as_json) {
        json arr = json::array();
        for (const auto& m : items) {
            arr.push_back({
                {"id", m.id},
                {"display_name", m.display_name},
                {"category", m.category},
                {"menu_path", m.menu_path},
                {"summary", m.summary},
                {"tags", m.tags},
                {"aliases", m.aliases}
            });
        }
        print_json(arr);
    } else {
        for (const auto& m : items) {
            std::cout << m.id << "\t[" << m.category << "]\t" << m.display_name << "\n";
        }
        std::cout << "\nTotal procedures: " << items.size() << "\n";
    }
    return 0;
}

[[nodiscard]] int cmd_describe(const st::app::AppService& app, const std::vector<std::string>& args) {
    if (wants_help(args)) return print_help(kUsageDescribe);
    std::string id;
    bool as_json = false;
    for (const auto& a : args) {
        if (a == "--json") as_json = true;
        else if (id.empty() && a.rfind("--", 0) != 0) id = a;
        else return usage_error("unknown argument for describe: " + a, kUsageDescribe);
    }
    if (id.empty()) return usage_error("describe needs a procedure ID", kUsageDescribe);

    auto proc = app.registry().find(id);
    if (!proc) {
        std::cerr << "Error: unknown procedure: " << id << "\n";
        return kFailed;
    }

    const auto meta = proc->metadata();
    const auto inputs = proc->inputs();
    const auto opts = proc->options();
    const auto outs = proc->outputs();
    const auto saves = proc->save_items();

    if (as_json) {
        json j;
        j["id"] = meta.id;
        j["display_name"] = meta.display_name;
        j["category"] = meta.category;
        j["menu_path"] = meta.menu_path;
        j["summary"] = meta.summary;
        j["tags"] = meta.tags;
        j["aliases"] = meta.aliases;
        j["inputs"] = json::array();
        for (const auto& f : inputs) {
            j["inputs"].push_back({
                {"key", f.key},
                {"label", f.label},
                {"kind", input_kind_name(f.kind)},
                {"required", f.required},
                {"description", f.description},
                {"default_value", f.default_value}
            });
        }
        j["options"] = json::array();
        for (const auto& o : opts) {
            j["options"].push_back({
                {"key", o.key},
                {"label", o.label},
                {"kind", option_kind_name(o.kind)},
                {"required", o.required},
                {"default_value", o.default_value},
                {"has_bounds", o.has_bounds},
                {"min_val", o.min_val},
                {"max_val", o.max_val},
                {"enum_choices", o.enum_choices},
                {"description", o.description}
            });
        }
        j["outputs"] = json::array();
        for (const auto& o : outs) {
            j["outputs"].push_back({
                {"key", o.key},
                {"title", o.title},
                {"kind", output_kind_name(o.kind)},
                {"default_enabled", o.default_enabled}
            });
        }
        j["save_items"] = json::array();
        for (const auto& s : saves) {
            j["save_items"].push_back({
                {"key", s.key},
                {"label", s.label},
                {"default_column_name", s.default_column_name},
                {"description", s.description}
            });
        }
        print_json(j);
    } else {
        std::cout << meta.id << " — " << meta.display_name << "\n"
                  << "Category: " << meta.category << "\n"
                  << "Menu:     " << meta.menu_path << "\n"
                  << "Summary:  " << meta.summary << "\n\n";
        std::cout << "Inputs:\n";
        for (const auto& f : inputs) {
            std::cout << "  - " << f.key << " (" << input_kind_name(f.kind)
                      << (f.required ? ", required" : ", optional") << "): "
                      << f.label << "\n";
        }
        if (!opts.empty()) {
            std::cout << "\nOptions:\n";
            for (const auto& o : opts) {
                std::cout << "  - " << o.key << " (" << option_kind_name(o.kind)
                          << (o.required ? ", required"
                              : o.default_value.is_null() ? ", unset by default"
                              : ", default=" + to_text(o.default_value, -1));
                if (o.has_bounds) std::cout << ", " << o.min_val << " to " << o.max_val;
                for (std::size_t k = 0; k < o.enum_choices.size(); ++k) {
                    std::cout << (k == 0 ? ", one of " : " | ") << o.enum_choices[k];
                }
                std::cout << "): " << o.label << "\n";
            }
        }
        if (!outs.empty()) {
            std::cout << "\nOutputs:\n";
            for (const auto& o : outs) {
                std::cout << "  - " << o.key << " (" << output_kind_name(o.kind)
                          << "): " << o.title << "\n";
            }
        }
        if (!saves.empty()) {
            std::cout << "\nSave Items:\n";
            for (const auto& s : saves) {
                std::cout << "  - " << s.key << " -> " << s.default_column_name
                          << ": " << s.label << "\n";
            }
        }
    }
    return 0;
}

[[nodiscard]] st::core::Result<void> load_data(st::app::AppService& app, const std::string& path,
                                               const st::io::ImportOptions& options) {
    const auto p = st::app::path_from_utf8(path);
    const std::string ext = to_lower_copy(st::app::path_to_utf8(p.extension()));
    if (ext == ".dat" || ext == ".gslib" || ext == ".geoeas") return app.import_geoeas(p, options);
    if (ext == ".gwcol") return app.import_gwcol(p);
    return app.import_csv(p, options);
}

[[nodiscard]] int cmd_run(st::app::AppService& app, const std::vector<std::string>& args) {
    if (wants_help(args)) return print_help(kUsageRun, kRunNotes, kScriptNotes);
    if (args.empty() || args[0].rfind("--", 0) == 0) {
        return usage_error("run needs a procedure ID", kUsageRun);
    }

    const std::string proc_id = args[0];
    const auto proc = app.registry().find(proc_id);
    if (!proc) {
        std::cerr << "Error: unknown procedure: " << proc_id << "\n";
        return kFailed;
    }

    std::string sample_name;
    std::vector<std::string> notes;
    st::io::ImportOptions import;
    import.notes = &notes;
    std::string data_path;
    std::string html_path;
    std::string save_path;
    std::string images_dir;
    bool as_json = false;
    st::engine::ProcedureRequest req;
    req.preferences = app.session().preferences;

    const auto name_eq = st::model::Datasheet::name_eq;
    std::string error;
    for (std::size_t i = 1; i < args.size(); ++i) {
        const auto& a = args[i];
        if (a == "--json") {
            as_json = true;
            continue;
        }
        if (take_script_flag(args, i, app.external_code().policy, error)) {
            if (!error.empty()) return usage_error(error, kUsageRun);
            continue;
        }
        std::string value;
        if (a != "--sample" && a != "--data" && a != "--input" && a != "--opt" && a != "--select" &&
            a != "--html" && a != "--save" && a != "--encoding" && a != "--images-dir") {
            return usage_error("unknown argument for run: " + a, kUsageRun);
        }
        if (!take_value(args, i, value, error)) return usage_error(error, kUsageRun);
        if (a == "--sample") sample_name = value;
        else if (a == "--data") data_path = value;
        else if (a == "--select") req.select_expr = value;
        else if (a == "--html") html_path = value;
        else if (a == "--save") save_path = value;
        else if (a == "--images-dir") images_dir = value;
        else if (a == "--encoding") {
            const auto enc = st::io::parse_text_encoding(value);
            if (!enc) return usage_error("unknown encoding: " + value, kUsageRun);
            import.encoding = *enc;
        }
        else {
            std::string k, v;
            if (!split_kv(value, k, v)) {
                return usage_error("expected name=value after " + a + ", got '" + value + "'", kUsageRun);
            }
            std::vector<std::string> known;
            if (a == "--input") {
                for (const auto& f : proc->inputs()) known.push_back(f.key);
            } else {
                for (const auto& o : proc->options()) known.push_back(o.key);
                for (const auto& pane : proc->outputs()) {
                    for (const auto& o : pane.pane_options) known.push_back(o.key);
                }
            }
            const auto it = std::find_if(known.begin(), known.end(),
                                         [&](const std::string& n) { return name_eq(n, k); });
            if (it == known.end()) {
                std::string names;
                for (const auto& n : known) names += (names.empty() ? "" : ", ") + n;
                std::cerr << "Error: " << proc->metadata().id << " has no "
                          << (a == "--input" ? "input" : "option") << " '" << k << "'. "
                          << (known.empty() ? "It has none." : "Known: " + names) << "\n";
                return kUsage;
            }
            // Option values stay text here; the engine converts them by declared kind.
            if (a == "--input") req.inputs[*it] = v;
            else req.options[*it] = v;
        }
    }

    if (!sample_name.empty() && !data_path.empty()) {
        return usage_error("give only one of --sample and --data", kUsageRun);
    }
    const auto specs = proc->inputs();
    const bool needs_data = std::any_of(specs.begin(), specs.end(), [](const auto& f) { return f.required; });
    if (needs_data && sample_name.empty() && data_path.empty()) {
        return usage_error("give the data with --sample <name> or --data <path>", kUsageRun);
    }

    st::core::Result<void> load_res;
    if (!sample_name.empty()) load_res = app.load_sample(sample_name);
    else if (!data_path.empty()) load_res = load_data(app, data_path, import);
    for (const auto& n : notes) std::cerr << "Note: " << n << "\n";
    if (!load_res) {
        std::cerr << "Failed to load dataset: " << load_res.error().message << "\n";
        return kFailed;
    }

    if (st::app::runs_external_code(*proc) && !app.external_code().policy.allowed) {
        std::cerr << "Note: the script is not run without --allow-scripts\n";
    }
    auto res = app.run_procedure(proc_id, req, g_job);
    if (!res) {
        std::cerr << "Procedure failed [" << st::core::error_code_name(res.error().code)
                  << "]: " << res.error().message << "\n";
        return res.error().code == st::core::ErrorCode::Cancelled ? kCancelled : kFailed;
    }

    std::size_t n_saved = 0;
    if (!save_path.empty()) {
        if (res->saveable_columns.empty()) {
            std::cerr << "Error: this analysis has no result columns to save\n";
            return kFailed;
        }
        auto saved = app.save_columns(*res);
        if (saved) {
            n_saved = saved->size();
            auto written = app.export_csv(st::app::path_from_utf8(save_path));
            if (!written) saved = written.error();
        }
        if (!saved) {
            std::cerr << "Failed to save result columns: " << saved.error().message << "\n";
            return kFailed;
        }
    }

    if (!html_path.empty()) {
        auto hres = app.export_html(*res, st::app::path_from_utf8(html_path));
        if (!hres) {
            std::cerr << "Failed to write HTML report: " << hres.error().message << "\n";
            return kFailed;
        }
    }

    std::vector<std::filesystem::path> images;
    if (!images_dir.empty()) {
        notes.clear();
        auto saved = st::app::save_images(*res, st::app::path_from_utf8(images_dir), &notes);
        for (const auto& n : notes) std::cerr << "Note: " << n << "\n";
        if (!saved) {
            std::cerr << "Failed to save images: " << saved.error().message << "\n";
            return kFailed;
        }
        images = std::move(*saved);
        if (res->images.empty()) std::cerr << "Note: this analysis produced no images\n";
    }

    if (as_json) {
        print_json(res->to_json());
    } else {
        std::cout << "=== " << res->title << " (" << res->procedure_id << ") ===\n";
        if (!res->analysis_summary.empty()) {
            std::cout << res->analysis_summary << "\n\n";
        }
        for (const auto& t : res->tables) {
            std::cout << t.to_plain_text(6) << "\n";
        }
        if (!res->plots.empty()) {
            std::cout << "Plots generated: " << res->plots.size() << "\n";
            for (const auto& pl : res->plots) {
                std::cout << "  - " << pl.key << ": " << pl.title << "\n";
            }
        }
        if (!res->images.empty()) {
            std::cout << "Images: " << res->images.size()
                      << (images_dir.empty() ? " (save them with --images-dir)" : "") << "\n";
            for (const auto& path : images) std::cout << "  - " << st::app::path_to_utf8(path) << "\n";
        }
        if (!res->warnings.empty()) {
            std::cout << "Warnings:\n";
            for (const auto& w : res->warnings) {
                std::cout << "  ! " << w << "\n";
            }
        }
        if (!html_path.empty()) {
            std::cout << "HTML exported to: " << html_path << "\n";
        }
        if (!save_path.empty()) {
            std::cout << "Data and " << n_saved << " result column(s) written to: " << save_path << "\n";
        }
    }
    return 0;
}

[[nodiscard]] int cmd_script(st::app::AppService& app, const std::vector<std::string>& args) {
    if (wants_help(args)) return print_help(kUsageScript, kScriptNotes);
    std::string path;
    std::string html_path;
    std::string error;
    bool as_json = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--json") as_json = true;
        else if (take_script_flag(args, i, app.external_code().policy, error)) {
            if (!error.empty()) return usage_error(error, kUsageScript);
        } else if (args[i] == "--html") {
            if (!take_value(args, i, html_path, error)) return usage_error(error, kUsageScript);
        } else if (path.empty() && args[i].rfind("--", 0) != 0) path = args[i];
        else return usage_error("unknown argument for script: " + args[i], kUsageScript);
    }
    if (path.empty()) return usage_error("script needs an .sgs file", kUsageScript);

    std::ifstream ifs(st::app::path_from_utf8(path), std::ios::binary);
    if (!ifs) {
        std::cerr << "Failed to open script file: " << path << "\n";
        return kFailed;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    auto res = app.run_xml_script(oss.str(), g_job);
    if (!res) {
        std::cerr << "Script execution failed: " << res.error().message << "\n";
        return res.error().code == st::core::ErrorCode::Cancelled ? kCancelled : kFailed;
    }
    if (!html_path.empty()) {
        std::ofstream ofs(st::app::path_from_utf8(html_path), std::ios::binary);
        ofs << app.export_session_html_string(res->outputs, app.session().name);
        ofs.close();
        if (!ofs) {
            std::cerr << "Failed to write HTML report: " << html_path << "\n";
            return kFailed;
        }
    }
    if (as_json) {
        json outputs = json::array();
        for (const auto& o : res->outputs) outputs.push_back(o.to_json());
        print_json({{"procedures_run", res->procedures_run},
                    {"errors", res->errors},
                    {"warnings", res->warnings},
                    {"log", res->log},
                    {"outputs", std::move(outputs)}});
    } else {
        std::cout << "Procedures run: " << res->procedures_run << ", Errors: " << res->errors
                  << ", Warnings: " << res->warnings << "\n";
        for (const auto& line : res->log) std::cout << "  " << line << "\n";
        if (!html_path.empty()) std::cout << "HTML exported to: " << html_path << "\n";
    }
    return res->errors == 0 ? 0 : kFailed;
}

[[nodiscard]] int cmd_import_gwproj(st::app::AppService& app, const std::vector<std::string>& args) {
    if (wants_help(args)) return print_help(kUsageGwproj);
    std::string dir;
    std::string save_path;
    std::string error;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--save") {
            if (!take_value(args, i, save_path, error)) return usage_error(error, kUsageGwproj);
        } else if (dir.empty() && args[i].rfind("--", 0) != 0) dir = args[i];
        else return usage_error("unknown argument for import-gwproj: " + args[i], kUsageGwproj);
    }
    if (dir.empty()) return usage_error("import-gwproj needs a .gwproj directory", kUsageGwproj);

    std::vector<std::string> skipped;
    auto res = app.import_gwproj(st::app::path_from_utf8(dir), &skipped);
    if (!res) {
        std::cerr << "Failed to import .gwproj: " << res.error().message << "\n";
        return kFailed;
    }
    if (!save_path.empty()) {
        auto saved = app.save_project(st::app::path_from_utf8(save_path));
        if (!saved) {
            std::cerr << "Failed to save project: " << saved.error().message << "\n";
            return kFailed;
        }
    }
    std::cout << "Imported " << *res << " of " << (*res + skipped.size()) << " dataset(s) from " << dir << "\n";
    if (!skipped.empty()) {
        std::cerr << "Not imported, all 26 sheets are in use:\n";
        for (const auto& name : skipped) std::cerr << "  " << name << "\n";
        return kFailed;
    }
    return 0;
}

[[nodiscard]] int cmd_self_test(st::app::AppService& app) {
    const auto domains = st::app::compiled_proc_domains();
    const auto all_meta = app.registry().list_all();

    std::map<std::string, int> cat_counts;
    for (const auto& m : all_meta) {
        cat_counts[m.category]++;
    }

    std::cout << "StatStudio CLI self-test\n";
    std::cout << "Compiled domains (" << domains.size() << "):";
    for (const auto& d : domains) std::cout << " " << d;
    std::cout << "\nRegistered procedures: " << all_meta.size() << "\n";
    for (const auto& [cat, cnt] : cat_counts) {
        std::cout << "  " << cat << ": " << cnt << "\n";
    }

    int checks_passed = 0;
    int checks_failed = 0;
    st::core::JobContext job;

    auto run_check = [&](const std::string& sample,
                         const std::string& proc_id,
                         const std::map<std::string, std::string>& inputs,
                         const std::string& select_expr = {}) {
        if (!app.registry().contains(proc_id)) {
            std::cerr << "[FAIL] " << proc_id << " is not registered\n";
            ++checks_failed;
            return;
        }
        auto lres = app.load_sample(sample);
        if (!lres) {
            std::cerr << "[FAIL] load_sample(" << sample << "): " << lres.error().message << "\n";
            ++checks_failed;
            return;
        }
        st::engine::ProcedureRequest req;
        req.inputs = inputs;
        req.select_expr = select_expr;
        auto res = app.run_procedure(proc_id, req, job);
        if (!res) {
            std::cerr << "[FAIL] " << proc_id << " on " << sample << ": "
                      << res.error().message << "\n";
            ++checks_failed;
            return;
        }
        const std::string html = app.export_html_string(*res);
        if (html.find("<html") == std::string::npos && html.find("<HTML") == std::string::npos &&
            html.find("<!DOCTYPE") == std::string::npos) {
            std::cerr << "[FAIL] HTML export invalid for " << proc_id << "\n";
            ++checks_failed;
            return;
        }
        std::cout << "[PASS] " << proc_id << " (" << sample << ") -> "
                  << res->tables.size() << " tables, "
                  << res->plots.size() << " plots, "
                  << html.size() << " HTML bytes\n";
        ++checks_passed;
    };

    run_check("bodytemp", "ONEVAR", {{"Data", "Temperature"}});
    run_check("bodytemp", "TWOSAM", {{"Data", "Temperature"}, {"Group", "Gender"}});
    run_check("cars", "SREG", {{"Y", "MPG"}, {"X", "Weight"}});
    run_check("process", "XBARRCHART", {{"Data", "Measurement"}, {"Subgroup", "Subgroup"}});
    run_check("airline_ts", "TSFORECAST", {{"Data", "Passengers"}});
    run_check("reactor_doe", "DOEFIT", {{"Y", "Yield"}, {"Factors", "Temp,Pressure,Catalyst"}});
    run_check("cars", "XYPLOT", {{"Y", "MPG"}, {"X", "Weight"}});
    run_check("bodytemp", "ONEVAR", {{"Data", "Temperature"}}, "Temperature > 97.5");

    // XML script round-trip check
    {
        const std::string xml =
            "<statgraphics>\n"
            "  <data Source=\"sample:bodytemp\" Sheet=\"A\"/>\n"
            "  <proc Name=\"ONEVAR\">\n"
            "    <input>\n"
            "      <Data>Temperature</Data>\n"
            "    </input>\n"
            "  </proc>\n"
            "</statgraphics>\n";
        auto xres = app.run_xml_script(xml, job);
        if (!xres || xres->errors > 0 || xres->procedures_run < 1) {
            std::cerr << "[FAIL] XML script execution\n";
            ++checks_failed;
        } else {
            const std::string serialized = app.serialize_xml(true, true);
            if (serialized.empty()) {
                std::cerr << "[FAIL] XML serialize returned empty string\n";
                ++checks_failed;
            } else {
                std::cout << "[PASS] XML script round-trip (" << serialized.size() << " bytes)\n";
                ++checks_passed;
            }
        }
    }

    // Expression evaluation check
    {
        (void)app.load_sample("bodytemp");
        auto eres = app.eval_expression("MEAN(Temperature)");
        if (!eres || !eres->is_scalar) {
            std::cerr << "[FAIL] Expression evaluation MEAN(Temperature)\n";
            ++checks_failed;
        } else {
            std::cout << "[PASS] Expression MEAN(Temperature) = " << eres->scalar_value << "\n";
            ++checks_passed;
        }
    }

    std::cout << "Self-test summary: " << checks_passed << " passed, "
              << checks_failed << " failed\n";
    return checks_failed == 0 ? 0 : kFailed;
}

[[nodiscard]] int dispatch(const std::vector<std::string>& argv) {
    if (argv.empty()) {
        print_usage(std::cerr);
        return kUsage;
    }
    const std::string& cmd = argv[0];
    const std::vector<std::string> args(argv.begin() + 1, argv.end());
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_usage(std::cout);
        return 0;
    }

    st::app::AppService app;
    if (cmd == "list")          return cmd_list(app, args);
    if (cmd == "describe")      return cmd_describe(app, args);
    if (cmd == "run")           return cmd_run(app, args);
    if (cmd == "script")        return cmd_script(app, args);
    if (cmd == "import-gwproj") return cmd_import_gwproj(app, args);
    if (cmd == "self-test") {
        if (wants_help(args)) return print_help(kUsageSelfTest);
        if (!args.empty()) return usage_error("self-test takes no arguments", kUsageSelfTest);
        return cmd_self_test(app);
    }
    std::cerr << "Error: unknown command: " << cmd << "\n";
    print_usage(std::cerr);
    return kUsage;
}

// Command line as UTF-8. On Windows argv is in the ANSI code page, which cannot
// hold every file or column name.
[[nodiscard]] std::vector<std::string> utf8_args(int argc, char** argv) {
    std::vector<std::string> out;
#ifdef _WIN32
    (void)argv;
    (void)argc;
    int n = 0;
    if (LPWSTR* wide = CommandLineToArgvW(GetCommandLineW(), &n)) {
        for (int i = 1; i < n; ++i) {
            out.push_back(st::app::path_to_utf8(std::filesystem::path(wide[i])));
        }
        LocalFree(wide);
    }
#else
    for (int i = 1; i < argc; ++i) out.emplace_back(argv[i]);
#endif
    return out;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    const UINT old_cp = GetConsoleOutputCP();
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCtrlHandler(on_console_event, TRUE);
#else
    std::signal(SIGINT, on_interrupt);
#endif
    int rc = kFailed;
    try {
        rc = dispatch(utf8_args(argc, argv));
        std::cout.flush();
        if (!std::cout && rc == 0) {
            std::cerr << "Error: writing the output failed\n";
            rc = kFailed;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
    } catch (...) {
        std::cerr << "Error: unexpected failure\n";
    }
#ifdef _WIN32
    if (old_cp != 0) SetConsoleOutputCP(old_cp);
#endif
    return rc;
}
