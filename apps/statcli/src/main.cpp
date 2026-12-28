// =============================================================================
//  statcli — Headless command-line runner for StatStudio
// =============================================================================

#include "st/app/app_service.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using nlohmann::json;

void print_usage() {
    std::cout
        << "StatStudio CLI (statcli)\n"
        << "Usage:\n"
        << "  statcli list [--json] [--category <cat>]\n"
        << "  statcli describe <ID> [--json]\n"
        << "  statcli run <ID> (--sample <name> | --data <path>) [--input k=v ...]\n"
        << "              [--opt k=v ...] [--select <expr>] [--save] [--json] [--html <out.html>]\n"
        << "  statcli script <file.sgs>\n"
        << "  statcli import-gwproj <dir.gwproj>\n"
        << "  statcli self-test\n";
}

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

[[nodiscard]] json parse_option_value(const std::string& raw) {
    const std::string lower = to_lower_copy(raw);
    if (lower == "true") return true;
    if (lower == "false") return false;
    try {
        std::size_t consumed = 0;
        const long long iv = std::stoll(raw, &consumed);
        if (consumed == raw.size()) return iv;
    } catch (...) {}
    try {
        std::size_t consumed = 0;
        const double dv = std::stod(raw, &consumed);
        if (consumed == raw.size()) return dv;
    } catch (...) {}
    return raw;
}

[[nodiscard]] int cmd_list(const st::app::AppService& app, const std::vector<std::string>& args) {
    bool as_json = false;
    std::string category;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--json") {
            as_json = true;
        } else if (args[i] == "--category" && i + 1 < args.size()) {
            category = args[++i];
        } else {
            std::cerr << "Unknown argument for list: " << args[i] << "\n";
            return 1;
        }
    }

    const auto items = category.empty()
        ? app.registry().list_all()
        : app.registry().list_by_category(category);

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
        std::cout << arr.dump(2) << "\n";
    } else {
        for (const auto& m : items) {
            std::cout << m.id << "\t[" << m.category << "]\t" << m.display_name << "\n";
        }
        std::cout << "\nTotal procedures: " << items.size() << "\n";
    }
    return 0;
}

[[nodiscard]] int cmd_describe(const st::app::AppService& app, const std::vector<std::string>& args) {
    if (args.empty()) {
        std::cerr << "Error: describe requires a procedure ID\n";
        return 1;
    }
    std::string id;
    bool as_json = false;
    for (const auto& a : args) {
        if (a == "--json") as_json = true;
        else if (id.empty()) id = a;
        else {
            std::cerr << "Unknown argument for describe: " << a << "\n";
            return 1;
        }
    }

    auto proc = app.registry().find(id);
    if (!proc) {
        std::cerr << "Unknown procedure: " << id << "\n";
        return 1;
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
        std::cout << j.dump(2) << "\n";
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
                          << ", default=" << o.default_value.dump() << "): "
                          << o.label << "\n";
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

[[nodiscard]] int cmd_run(st::app::AppService& app, const std::vector<std::string>& args) {
    if (args.empty()) {
        std::cerr << "Error: run requires a procedure ID\n";
        return 1;
    }

    const std::string proc_id = args[0];
    std::string sample_name;
    std::string data_path;
    std::string html_path;
    bool as_json = false;
    bool save_cols = false;
    st::engine::ProcedureRequest req;

    for (std::size_t i = 1; i < args.size(); ++i) {
        const auto& a = args[i];
        if (a == "--sample" && i + 1 < args.size()) {
            sample_name = args[++i];
        } else if (a == "--data" && i + 1 < args.size()) {
            data_path = args[++i];
        } else if (a == "--input" && i + 1 < args.size()) {
            std::string k, v;
            if (!split_kv(args[++i], k, v)) {
                std::cerr << "Invalid --input format (expected k=v)\n";
                return 1;
            }
            req.inputs[k] = v;
        } else if (a == "--opt" && i + 1 < args.size()) {
            std::string k, v;
            if (!split_kv(args[++i], k, v)) {
                std::cerr << "Invalid --opt format (expected k=v)\n";
                return 1;
            }
            req.options[k] = parse_option_value(v);
        } else if (a == "--select" && i + 1 < args.size()) {
            req.select_expr = args[++i];
        } else if (a == "--html" && i + 1 < args.size()) {
            html_path = args[++i];
        } else if (a == "--json") {
            as_json = true;
        } else if (a == "--save") {
            save_cols = true;
        } else {
            std::cerr << "Unknown argument for run: " << a << "\n";
            return 1;
        }
    }

    if (sample_name.empty() == data_path.empty()) {
        std::cerr << "Error: specify exactly one of --sample <name> or --data <path>\n";
        return 1;
    }

    st::core::Result<void> load_res;
    if (!sample_name.empty()) {
        load_res = app.load_sample(sample_name);
    } else {
        const std::filesystem::path p(data_path);
        const std::string ext = to_lower_copy(p.extension().string());
        if (ext == ".dat" || ext == ".gslib" || ext == ".geoeas") {
            load_res = app.import_geoeas(p);
        } else if (ext == ".gwcol") {
            load_res = app.import_gwcol(p);
        } else {
            load_res = app.import_csv(p);
        }
    }
    if (!load_res) {
        std::cerr << "Failed to load dataset: " << load_res.error().message << "\n";
        return 1;
    }

    st::core::JobContext job;
    auto res = app.run_procedure(proc_id, req, job);
    if (!res) {
        std::cerr << "Procedure failed [" << st::core::error_code_name(res.error().code)
                  << "]: " << res.error().message << "\n";
        return 1;
    }

    if (save_cols) {
        auto saved = app.save_columns(*res);
        if (!saved) {
            std::cerr << "Warning: failed to save columns: " << saved.error().message << "\n";
        }
    }

    if (!html_path.empty()) {
        auto hres = app.export_html(*res, html_path);
        if (!hres) {
            std::cerr << "Failed to write HTML report: " << hres.error().message << "\n";
            return 1;
        }
    }

    if (as_json) {
        std::cout << res->to_json().dump(2) << "\n";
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
        if (!res->warnings.empty()) {
            std::cout << "Warnings:\n";
            for (const auto& w : res->warnings) {
                std::cout << "  ! " << w << "\n";
            }
        }
        if (!html_path.empty()) {
            std::cout << "HTML exported to: " << html_path << "\n";
        }
    }
    return 0;
}

[[nodiscard]] int cmd_script(st::app::AppService& app, const std::vector<std::string>& args) {
    if (args.empty()) {
        std::cerr << "Error: script requires a .sgs file path\n";
        return 1;
    }
    std::ifstream ifs(args[0], std::ios::binary);
    if (!ifs) {
        std::cerr << "Failed to open script file: " << args[0] << "\n";
        return 1;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    st::core::JobContext job;
    auto res = app.run_xml_script(oss.str(), job);
    if (!res) {
        std::cerr << "Script execution failed: " << res.error().message << "\n";
        return 1;
    }
    std::cout << "Procedures run: " << res->procedures_run
              << ", Errors: " << res->errors << "\n";
    for (const auto& line : res->log) {
        std::cout << "  " << line << "\n";
    }
    return res->errors == 0 ? 0 : 1;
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
    run_check("reactor_doe", "ANOVADOE", {{"Response", "Yield"}, {"Factors", "Temp,Pressure,Catalyst"}});
    run_check("cars", "XYPLOT", {{"Y", "MPG"}, {"X", "Weight"}});
    run_check("bodytemp", "ONEVAR", {{"Data", "Temperature"}}, "Temperature > 97.5");

    // XML script round-trip check
    if (app.registry().contains("ONEVAR")) {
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
    return checks_failed == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    const std::string cmd = argv[1];
    std::vector<std::string> args;
    args.reserve(static_cast<std::size_t>(std::max(0, argc - 2)));
    for (int i = 2; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }

    st::app::AppService app;

    if (cmd == "list")      return cmd_list(app, args);
    if (cmd == "describe")  return cmd_describe(app, args);
    if (cmd == "run")       return cmd_run(app, args);
    if (cmd == "script")    return cmd_script(app, args);
    if (cmd == "import-gwproj") {
        if (args.empty()) {
            std::cerr << "Error: import-gwproj requires a .gwproj directory path\n";
            return 1;
        }
        auto res = app.import_gwproj(args[0]);
        if (!res) {
            std::cerr << "Failed to import .gwproj: " << res.error().message << "\n";
            return 1;
        }
        std::cout << "Imported " << *res << " dataset(s) from " << args[0] << "\n";
        return 0;
    }
    if (cmd == "self-test") return cmd_self_test(app);
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
        print_usage();
        return 0;
    }

    std::cerr << "Unknown command: " << cmd << "\n";
    print_usage();
    return 1;
}
