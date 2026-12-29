// PYTHON_EXCHANGE / R_EXCHANGE write a CSV file; PYTHON_EXEC / R_EXEC run a script on the selected data.
//
// Script contract (EXEC):
//  - `data` (or the name in the option `dataframe`) holds the selected rows and columns (or all rows, the others
//    missing, see remove_unselected_rows): a pandas DataFrame (a dict of lists when pandas is not installed), or an
//    R data.frame.
//  - The option `timeout` can shorten the time limit of ProcedureRequest::external_code, never extend it: options are
//    stored in project files, which may come from somebody else.
//  - The working folder is a private temporary folder that is deleted afterwards.
//  - A file `results.csv` written there becomes a table and saveable columns.
//  - PNG and SVG files written there are returned as images. Python figures still open at the end and R plots
//    sent to the default device are saved there automatically.
//  - Scripts run only when ProcedureRequest::external_code.allowed is set by the application.
#include "plots_helpers.hpp"
#include "process_runner.hpp"

#include "st/core/number.hpp"
#include "st/engine/registry.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

namespace st::proc {
namespace {

using namespace st::engine;
using namespace st::proc::ps;
namespace fs = std::filesystem;

std::string utf8(const fs::path& p) {
    const auto u = p.generic_u8string();
    return {u.begin(), u.end()};
}

// Name of the variable that holds the data. It is written into code, so only plain ASCII identifiers are accepted.
// `lang`: empty when the name is only shown in a template.
std::optional<st::core::Error> check_frame_name(const std::string& name, const std::string& lang) {
    using st::core::ErrorCode;
    const auto letter = [](char ch) { return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z'); };
    const bool ok = !name.empty() && letter(name[0]) &&
                    std::all_of(name.begin(), name.end(), [&](char ch) { return letter(ch) || (ch >= '0' && ch <= '9') || ch == '_'; });
    if (!ok) return st::core::make_error(ErrorCode::InvalidArgument, "The data frame name must start with a letter and hold only letters, digits and underscores.");
    if (name.size() > 100) return st::core::make_error(ErrorCode::InvalidArgument, "The data frame name must not be longer than 100 characters.");
    // keyword.kwlist of Python 3.12; ?Reserved of R 4.4
    static const std::vector<std::string> kPython = {"False", "None", "True", "and", "as", "assert", "async", "await", "break", "class", "continue", "def",
                                                     "del", "elif", "else", "except", "finally", "for", "from", "global", "if", "import", "in", "is",
                                                     "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try", "while", "with", "yield"};
    static const std::vector<std::string> kR = {"if", "else", "repeat", "while", "function", "for", "in", "next", "break", "TRUE", "FALSE", "NULL",
                                                "Inf", "NaN", "NA", "NA_integer_", "NA_real_", "NA_complex_", "NA_character_"};
    const auto& reserved = lang == "Python" ? kPython : kR;
    if (std::find(reserved.begin(), reserved.end(), name) != reserved.end()) {
        return st::core::make_error(ErrorCode::InvalidArgument, "'" + name + "' is a reserved word of " + lang + " and cannot name the data frame.");
    }
    return std::nullopt;
}

// String literal valid in both Python and R.
std::string quoted(const std::string& s) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string q = "\"";
    for (const char ch : s) {
        const auto b = static_cast<unsigned char>(ch);
        if (ch == '"' || ch == '\\') {
            q += '\\';
            q += ch;
        } else if (ch == '\n') {
            q += "\\n";
        } else if (ch == '\r') {
            q += "\\r";
        } else if (ch == '\t') {
            q += "\\t";
        } else if (b < 0x20 || b == 0x7F) {
            q += "\\x";
            q += kHex[b >> 4];
            q += kHex[b & 0xFu];
        } else {
            q += ch;
        }
    }
    return q + "\"";
}

// Why a file must not be written there, or nothing. Project files are untrusted, so an export may only ever
// create or replace an ordinary .csv file. The Windows rules apply everywhere: projects move between systems.
std::optional<std::string> export_path_problem(const std::string& path) {
    std::string p = to_lower_ascii(path);
    std::replace(p.begin(), p.end(), '\\', '/');
    if (std::any_of(p.begin(), p.end(), [](unsigned char ch) { return ch < 0x20 || ch == 0x7F; })) return "it contains control characters";
    if (p.starts_with("//./") || p.starts_with("//?/")) return "device paths are not allowed";
    const std::size_t root = p.size() >= 3 && std::isalpha(static_cast<unsigned char>(p[0])) && p[1] == ':' && p[2] == '/' ? 3 : 0;
    if (p.find_first_of(":*?\"<>|", root) != std::string::npos) return "it contains one of : * ? \" < > |";
    for (std::size_t start = root; start <= p.size();) {
        const auto end = std::min(p.find('/', start), p.size());
        const std::string part = p.substr(start, end - start);
        start = end + 1;
        if (part.empty() || part == "." || part == "..") continue;
        if (part.back() == '.' || part.back() == ' ') return "a name ends with a dot or a blank";
        std::string stem = part.substr(0, part.find('.'));
        stem.erase(stem.find_last_not_of(' ') + 1);
        bool device = stem == "con" || stem == "prn" || stem == "aux" || stem == "nul" || stem == "conin$" || stem == "conout$";
        if (stem.starts_with("com") || stem.starts_with("lpt")) {
            const std::string port = stem.substr(3);  // superscript 1, 2 and 3 count as digits
            device = (port.size() == 1 && std::isdigit(static_cast<unsigned char>(port[0]))) || port == "\xC2\xB9" ||
                     port == "\xC2\xB2" || port == "\xC2\xB3";
        }
        if (device) return "'" + part + "' is a reserved device name";
    }
    const std::string name = p.substr(p.find_last_of('/') + 1);
    if (name.size() < 5 || !name.ends_with(".csv")) return "the file name must end with .csv";
    return std::nullopt;
}

bool write_file(const fs::path& path, const std::string& text) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    file.close();
    return static_cast<bool>(file);
}

// Never touches a file that exists already; `created` tells whether the file is ours.
bool write_new_file(const fs::path& path, const std::string& text, bool& created) {
#ifdef _WIN32
    std::FILE* file = nullptr;
    if (_wfopen_s(&file, path.c_str(), L"wbx") != 0) file = nullptr;
#else
    std::FILE* file = std::fopen(path.c_str(), "wbx");
#endif
    created = file != nullptr;
    if (!file) return false;
    const bool written = std::fwrite(text.data(), 1, text.size(), file) == text.size();
    return (std::fclose(file) == 0) && written;
}

// The columns named in the request, or every column of the active sheet.
st::core::Result<std::vector<const st::model::Column*>> selected_columns(
    const st::model::Datasheet& sheet, const st::model::DataBook& db, const ProcedureRequest& req) {
    std::vector<const st::model::Column*> cols;
    const auto names = pick_input_list(req, {"Columns", "Data"});
    for (const auto& name : names) {
        const auto* c = db.resolve_column(name);
        if (!c) return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Column not found: " + name);
        cols.push_back(c);
    }
    if (names.empty()) for (const auto& c : sheet.columns) cols.push_back(&c);
    return cols;
}

std::vector<std::size_t> selected_rows(const std::vector<const st::model::Column*>& cols, const ProcedureRequest& req) {
    std::size_t row_count = 0;
    for (const auto* c : cols) row_count = std::max(row_count, c->size());
    std::vector<std::size_t> rows;
    for (std::size_t r = 0; r < row_count; ++r) {
        if (!req.is_row_excluded(r)) rows.push_back(r);
    }
    return rows;
}

class ScriptExchangeProc final : public IProcedure {
public:
    ScriptExchangeProc(std::string id, std::string lang) : id_(std::move(id)), lang_(std::move(lang)) {}
    ProcedureMetadata metadata() const override {
        const std::string title = "Interface to " + lang_ + " - Exchange Data";
        return make_meta(id_, title, "Interfaces/" + lang_ + "/" + title, "Interfaces",
                         "Writes selected columns to a CSV file and gives the " + lang_ + " commands that read it.",
                         {"interface", to_lower_ascii(lang_), "exchange", "side-effects"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Columns", "Columns (optional)", InputKind::AnyColumnList, false, "Columns to export; all when empty", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"path", "Export File", OptionKind::String, "", 0, 0, false, {},
             "File to write, ending with .csv (replaced if it exists); empty: <data frame>.csv in the temporary folder"},
            {"dataframe", "Data Frame Name", OptionKind::String, "df", 0, 0, false, {}, "Name used in the generated commands"},
            {"categorical", "Text Columns as Categories", OptionKind::Bool, true, 0, 0, false, {},
             "Convert text columns to categories/factors in the generated commands"},
            {"max_rows", "Maximum Rows", OptionKind::Int, 0, 0, 100000000, true, {}, "0 = all selected rows"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"status", "Export Summary", OutputKind::Table, true, {}},
            {"commands", lang_ + " Commands", OutputKind::Table, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext&) const override {
        const auto& sheet = db.active_sheet();
        ProcedureOutput out;
        out.procedure_id = id_;
        TableOutput tbl;
        tbl.key = "status";
        tbl.headers = {"Item", "Value"};

        if (auto e = export_data(sheet, db, req, out, tbl)) return *e;
        out.tables.push_back(std::move(tbl));
        return out;
    }
private:
    std::optional<st::core::Error> export_data(const st::model::Datasheet& sheet, const st::model::DataBook& db,
                                               const ProcedureRequest& req, ProcedureOutput& out, TableOutput& tbl) const {
        using st::core::ErrorCode;
        const auto cols_r = selected_columns(sheet, db, req);
        if (!cols_r) return cols_r.error();
        const auto& cols = *cols_r;
        if (cols.empty()) return st::core::make_error(ErrorCode::InsufficientData, "The datasheet has no columns to export.");

        const std::string frame = req.option_str("dataframe", "df");
        if (auto e = check_frame_name(frame, lang_)) return *e;

        std::vector<std::size_t> rows = selected_rows(cols, req);
        const auto max_rows = bounded_int(req, "max_rows", 0, 0, 100000000);
        if (!max_rows) return max_rows.error();
        const std::size_t selected = rows.size();
        if (*max_rows > 0 && rows.size() > static_cast<std::size_t>(*max_rows)) {
            rows.resize(static_cast<std::size_t>(*max_rows));
            out.warnings.push_back("Only " + std::to_string(rows.size()) + " of " + std::to_string(selected) +
                                   " rows were written because of 'max_rows'.");
        }

        std::error_code ec;
        std::filesystem::path path;
        const std::string given = req.option_str("path", "");
        auto refuse = [](const std::string& p, const std::string& why) {
            return st::core::make_error(ErrorCode::InvalidArgument, "Cannot export to '" + p + "': " + why + ".");
        };
        if (!given.empty()) {
            if (const auto why = export_path_problem(given)) return refuse(given, *why);
        }
        if (given.empty()) {
            path = std::filesystem::temp_directory_path(ec) / (frame + ".csv");
        } else {
            path = std::filesystem::absolute(std::filesystem::path(std::u8string(given.begin(), given.end())), ec);
        }
        if (ec) return st::core::make_error(ErrorCode::IoError, "Cannot use the export path: " + ec.message());
        // Again for the full path: a data frame called "con" gives con.csv.
        if (const auto why = export_path_problem(utf8(path))) return refuse(utf8(path), *why);

        const std::string csv = columns_to_csv(cols, rows);
        // Written next to the target and renamed, so a failed export never leaves a partial file behind.
        auto part = path;
        part += "." + random_hex() + ".part";
        bool created = false;
        if (!write_new_file(part, csv, created)) {
            if (created) std::filesystem::remove(part, ec);
            return st::core::make_error(ErrorCode::IoError, "Cannot write " + utf8(path));
        }
        std::filesystem::rename(part, path, ec);
        if (ec) {
            const std::string why = ec.message();
            std::filesystem::remove(part, ec);
            return st::core::make_error(ErrorCode::IoError, "Cannot write " + utf8(path) + ": " + why);
        }

        const std::string file_name = utf8(path);
        out.title = lang_ + " Data Exchange";
        out.alert_status = out.warnings.empty() ? "ok" : "warning";
        out.scalars["rows_exported"] = static_cast<double>(rows.size());
        out.scalars["csv_bytes"] = static_cast<double>(csv.size());
        tbl.title = lang_ + " Export Summary";
        tbl.rows = {
            {"File", file_name},
            {"Datasheet", sheet.name},
            {"Columns", static_cast<std::int64_t>(cols.size())},
            {"Rows", static_cast<std::int64_t>(rows.size())},
            {"Size (bytes)", static_cast<std::int64_t>(csv.size())}
        };

        TableOutput cmd;
        cmd.key = "commands";
        cmd.title = lang_ + " commands to read the data";
        cmd.headers = {"Command"};
        const bool categorical = req.option_bool("categorical", true);
        for (const auto& line : read_commands(frame, file_name, cols, categorical)) {
            cmd.rows.push_back({line});
            cmd.summary_text += line + "\n";
        }
        out.tables.push_back(std::move(cmd));
        out.analysis_summary = "Wrote " + std::to_string(rows.size()) + " rows and " + std::to_string(cols.size()) +
                               " columns to " + file_name + ". Nothing was sent to " + lang_ + "; run the commands there to load the file.";
        return std::nullopt;
    }

    std::vector<std::string> read_commands(const std::string& frame, const std::string& file,
                                           const std::vector<const st::model::Column*>& cols, bool categorical) const {
        // Only empty cells are missing; text such as "NA" or "007" stays text.
        std::vector<std::string> lines;
        std::string types;
        for (const auto* c : cols) {
            if (c->type == st::model::ColumnType::Numeric) continue;
            if (!types.empty()) types += ", ";
            types += quoted(c->name) + (lang_ == "R" ? (categorical ? " = \"factor\"" : " = \"character\"") : ": str");
        }
        if (lang_ == "R") {
            lines.push_back(frame + " <- read.csv(" + quoted(file) + ", check.names = FALSE, na.strings = \"\", fileEncoding = \"UTF-8\"" +
                            (types.empty() ? "" : ", colClasses = c(" + types + ")") + ")");
            lines.push_back("str(" + frame + ")");
            return lines;
        }
        lines.push_back("import pandas as pd");
        lines.push_back(frame + " = pd.read_csv(" + quoted(file) + ", keep_default_na=False, na_values=[\"\"], encoding=\"utf-8\"" +
                        (types.empty() ? "" : ", dtype={" + types + "}") + ")");
        for (const auto* c : cols) {
            if (categorical && c->type == st::model::ColumnType::Text) {
                lines.push_back(frame + "[" + quoted(c->name) + "] = " + frame + "[" + quoted(c->name) + "].astype(\"category\")");
            }
        }
        lines.push_back(frame + ".info()");
        return lines;
    }

    std::string id_;
    std::string lang_;
};

class ScriptExecProc final : public IProcedure {
public:
    ScriptExecProc(std::string id, std::string lang) : id_(std::move(id)), lang_(std::move(lang)) {}
    ProcedureMetadata metadata() const override {
        const std::string title = "Interface to " + lang_ + " - Execute Script";
        return make_meta(id_, title, "Interfaces/" + lang_ + "/" + title, "Interfaces",
                         "Runs a " + lang_ + " script on the selected data and reads back its printed output and results.csv.",
                         {"interface", to_lower_ascii(lang_), "exec", "side-effects"});
    }
    std::vector<InputFieldSpec> inputs() const override {
        return {{"Columns", "Columns (optional)", InputKind::AnyColumnList, false,
                 "Columns passed to the script as 'data'; all when empty", {}}};
    }
    std::vector<OptionSpec> options() const override {
        return {
            {"script", lang_ + " Script", OptionKind::String, "", 0, 0, false, {},
             "The selected data are in 'data' (see Data Frame Name). Write results.csv in the working folder to return columns; plots are shown."},
            {"categorical", "Text Columns as Categories", OptionKind::Bool, true, 0, 0, false, {},
             "Pass text columns as categories/factors"},
            {"remove_unselected_rows", "Remove Unselected Rows", OptionKind::Bool, true, 0, 0, false, {},
             "Off: rows that are not selected are passed as missing values, so that 'data' has all rows of the datasheet"},
            {"dataframe", "Data Frame Name", OptionKind::String, "data", 0, 0, false, {},
             "Variable that holds the data in the script: a letter, then letters, digits and underscores"},
            {"timeout", "Timeout (seconds)", OptionKind::Double, nullptr, 1.0, 86400.0, true, {},
             "Stops the script earlier than the time limit set in the application; it cannot extend that limit"},
            {"graph_width", "Graph Width (inches)", OptionKind::Double, nullptr, 0.5, 50.0, true, {},
             lang_ == "Python" ? "Default width of matplotlib figures; empty: matplotlib's own default" : "Width of plots on the default device; empty: 8"},
            {"graph_height", "Graph Height (inches)", OptionKind::Double, nullptr, 0.5, 50.0, true, {},
             lang_ == "Python" ? "Default height of matplotlib figures; empty: matplotlib's own default" : "Height of plots on the default device; empty: 6"}
        };
    }
    std::vector<OutputPaneSpec> outputs() const override {
        return {
            {"status", "Script Status", OutputKind::Table, true, {}},
            {"output", "Printed Output", OutputKind::Table, true, {}},
            {"messages", lang_ + " Messages", OutputKind::Table, true, {}},
            {"results", "Results", OutputKind::Table, true, {}}
        };
    }
    st::core::Result<ProcedureOutput> run(const st::model::DataBook& db,
                                          const ProcedureRequest& req,
                                          st::core::JobContext& job) const override {
        using st::core::ErrorCode;
        const std::string script = req.option_str("script", "");
        if (script.find_first_not_of(" \t\r\n") == std::string::npos) {
            return st::core::make_error(ErrorCode::InvalidArgument, "The script is empty.");
        }
        const auto& policy = req.external_code;
        const std::string frame = req.option_str("dataframe", "data");
        if (auto e = check_frame_name(frame, lang_)) return *e;
        const double wanted = req.option_double("timeout", kNaN);  // NaN: not given
        if (!std::isnan(wanted) && !(wanted >= 1.0 && wanted <= 86400.0)) {
            return st::core::make_error(ErrorCode::InvalidArgument, "The timeout must be between 1 and 86400 seconds.");
        }
        if (!policy.allowed) return not_executed(script);

        const auto cols = selected_columns(db.active_sheet(), db, req);
        if (!cols) return cols.error();
        const auto selected = selected_rows(*cols, req);
        const bool keep_rows = !req.option_bool("remove_unselected_rows", true) && !req.excluded_rows.empty();
        std::vector<st::model::Column> blanked;
        auto passed = *cols;
        if (keep_rows) {
            blanked.reserve(cols->size());
            for (auto& c : passed) c = &blanked.emplace_back(without_unselected(*c, req));
        }
        const auto rows = keep_rows ? all_rows(*cols) : selected;
        const GraphSize size{req.option_double("graph_width", kNaN), req.option_double("graph_height", kNaN)};
        for (const double v : {size.width, size.height}) {
            if (!std::isnan(v) && !(v >= 0.5 && v <= 50.0)) return st::core::make_error(ErrorCode::InvalidArgument, "Graph width and height must be between 0.5 and 50 inches.");
        }

        const bool python = lang_ == "Python";
        const auto exe = python ? find_python(policy.python_path) : find_rscript(policy.r_path);
        if (!exe) return exe.error();

        TempFolder folder;
        if (!folder.ok()) return st::core::make_error(ErrorCode::IoError, "Cannot create a temporary folder for the script.");
        const auto& dir = folder.path();
        std::error_code ec;
        fs::create_directory(dir / "tmp", ec);
        const std::string driver = python ? "_statstudio_run.py" : "_statstudio_run.R";
        const bool categorical = req.option_bool("categorical", true);
        if (ec || !write_file(dir / (python ? "script.py" : "script.R"), script) ||
            !write_file(dir / driver, python ? python_driver(*cols, categorical, size, frame) : r_driver(*cols, categorical, size, frame)) ||
            (!cols->empty() && !write_file(dir / "data.csv", columns_to_csv(passed, rows)))) {
            return st::core::make_error(ErrorCode::IoError, "Cannot write the script files to " + utf8(dir));
        }

        ProcessSpec spec;
        spec.executable = *exe;
        spec.working_dir = dir;
        const int allowed = std::clamp(policy.timeout_seconds, 1, 86400);
        spec.timeout_seconds = std::isnan(wanted) ? allowed : static_cast<int>(std::min<double>(allowed, std::ceil(wanted)));
        std::string tmp = utf8_native(dir / "tmp");
#ifndef _WIN32
        std::optional<TempFolder> plain;  // R does not start with a space in the path of its temporary folder
        if (!python && tmp.find(' ') != std::string::npos) {
            plain.emplace("/tmp");
            if (!plain->ok()) return st::core::make_error(ErrorCode::IoError, "Cannot create a temporary folder for the script.");
            tmp = utf8_native(plain->path());
        }
#endif
        spec.environment = {{"TEMP", tmp}, {"TMP", tmp}, {"TMPDIR", tmp}};
        if (python) {
            spec.arguments = {driver};
            spec.environment.insert(spec.environment.end(), {{"PYTHONUTF8", "1"}, {"PYTHONIOENCODING", "utf-8"},
                                                             {"PYTHONUNBUFFERED", "1"}, {"PYTHONDONTWRITEBYTECODE", "1"},
                                                             {"MPLBACKEND", "Agg"}});
        } else {
            spec.arguments = {"--vanilla", "--encoding=UTF-8", driver};
#ifndef _WIN32
            // R reads the data and the script as UTF-8 only in such a locale. Programs started from the macOS Finder have none.
            const auto value = [](const char* name) { const char* s = std::getenv(name); return std::string(s ? s : ""); };
            std::string locale = value("LC_ALL");
            if (locale.empty()) locale = value("LC_CTYPE");
            if (locale.empty()) locale = value("LANG");
            std::erase(locale, '-');
            std::transform(locale.begin(), locale.end(), locale.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (locale.find("utf8") == std::string::npos) {
                spec.environment.emplace_back("LC_ALL", "");
#ifdef __APPLE__
                spec.environment.emplace_back("LC_CTYPE", "UTF-8");
#else
                spec.environment.emplace_back("LC_CTYPE", "C.UTF-8");
#endif
            }
#endif
        }
        const auto done = run_process(spec, job);
        if (!done) return done.error();
        job.throw_if_cancelled();
        if (done->timed_out) {
            return st::core::make_error(ErrorCode::ScriptError,
                                        "The " + lang_ + " script was stopped after " + std::to_string(spec.timeout_seconds) +
                                            " seconds (time limit).",
                                        tail(done->err_text));
        }
        if (done->exit_code != 0) {
            std::string why = tail(done->err_text);
            if (why.empty()) why = tail(done->out_text);
            return st::core::make_error(ErrorCode::ScriptError,
                                        "The " + lang_ + " script failed (exit code " + std::to_string(done->exit_code) + ")." +
                                            (why.empty() ? "" : "\n" + why));
        }

        ProcedureOutput out;
        out.procedure_id = id_;
        out.title = lang_ + " Script";
        out.scalars["executed"] = 1.0;
        out.scalars["exit_code"] = 0.0;
        out.scalars["script_bytes"] = static_cast<double>(script.size());
        TableOutput status;
        status.key = "status";
        status.title = lang_ + " Script Status";
        status.headers = {"Item", "Value"};
        status.rows = {
            {"Interpreter", utf8(*exe)}, {"Status", std::string("Finished")}, {"Exit code", std::int64_t{0}},
            {"Rows passed", static_cast<std::int64_t>(rows.size())}, {"Columns passed", static_cast<std::int64_t>(cols->size())}
        };
        std::string limit = std::to_string(spec.timeout_seconds);
        if (wanted > allowed) limit += " (set in the application; the timeout of " + fmt_num(wanted, 10) + " cannot extend it)";
        status.rows.push_back({"Time limit (seconds)", limit});
        if (keep_rows) status.rows.push_back({"Rows selected", static_cast<std::int64_t>(selected.size())});
        status.summary_text = script;
        add_images(out, dir);
        for (const auto& image : out.images) status.rows.push_back({"Plot", image.title});
        out.tables.push_back(std::move(status));
        add_text(out, "output", "Printed Output", done->out_text, done->out_truncated);
        add_text(out, "messages", lang_ + " Messages", done->err_text, done->err_truncated);
        if (auto e = add_results(out, dir / "results.csv", rows, keep_rows || req.excluded_rows.empty())) return *e;
        out.alert_status = out.warnings.empty() ? "ok" : "warning";
        out.analysis_summary = "The " + lang_ + " script finished." +
                               (out.saveable_columns.empty() ? " It returned no results.csv."
                                                             : " It returned " + std::to_string(out.saveable_columns.size()) + " column(s).");
        return out;
    }

private:
    struct GraphSize {
        double width, height;  // inches; NaN = default
    };

    static std::vector<std::size_t> all_rows(const std::vector<const st::model::Column*>& cols) {
        return selected_rows(cols, ProcedureRequest{});
    }
    static st::model::Column without_unselected(const st::model::Column& c, const ProcedureRequest& req) {
        if (c.type == st::model::ColumnType::Numeric) {
            auto v = c.numeric;
            for (std::size_t r = 0; r < v.size(); ++r) if (c.is_missing(r) || req.is_row_excluded(r)) v[r] = kNaN;
            return st::model::Column::make_numeric(c.name, std::move(v));
        }
        std::vector<std::string> v(c.size());
        for (std::size_t r = 0; r < v.size(); ++r) if (!c.is_missing(r) && !req.is_row_excluded(r)) v[r] = c.as_string(r);
        return st::model::Column::make_text(c.name, std::move(v));
    }

    static constexpr std::uintmax_t kMaxResultBytes = 256u * 1024u * 1024u;
    static constexpr std::size_t kMaxShownRows = 1000;
    static constexpr std::uintmax_t kMaxImageBytes = 20u * 1024u * 1024u;
    static constexpr std::size_t kMaxImages = 20;

    static void add_images(ProcedureOutput& out, const fs::path& dir) {
        std::error_code ec;
        std::vector<std::pair<std::string, fs::path>> files;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            const auto ext = to_lower_ascii(utf8(it->path().extension()));
            if (ext == ".png" || ext == ".svg") files.emplace_back(utf8(it->path().filename()), it->path());
        }
        std::sort(files.begin(), files.end());
        std::size_t extra = 0;
        for (const auto& [name, path] : files) {
            const bool png = name.size() >= 4 && to_lower_ascii(name).ends_with(".png");
            const auto status = fs::symlink_status(path, ec);
            const auto bytes = fs::is_regular_file(status) ? fs::file_size(path, ec) : 0;
            if (!fs::is_regular_file(status) || ec) {
                out.warnings.push_back("The plot " + name + " cannot be read.");
                continue;
            }
            if (bytes > kMaxImageBytes) {
                out.warnings.push_back("The plot " + name + " is larger than 20 MB and is not shown.");
                continue;
            }
            std::ifstream in(path, std::ios::binary);
            std::string data{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
            if (png ? !data.starts_with("\x89PNG\r\n\x1A\n") : data.find("<svg") == std::string::npos) {
                out.warnings.push_back("The file " + name + " is not a valid " + (png ? "PNG" : "SVG") + " picture and is not shown.");
                continue;
            }
            if (out.images.size() == kMaxImages) {
                ++extra;
                continue;
            }
            out.images.push_back({"image_" + std::to_string(out.images.size() + 1), name,
                                  png ? "image/png" : "image/svg+xml", std::move(data)});
        }
        if (extra > 0) {
            out.warnings.push_back("Only the first " + std::to_string(kMaxImages) + " plots are shown; " + std::to_string(extra) + " more were written.");
        }
    }

    ProcedureOutput not_executed(const std::string& script) const {
        ProcedureOutput out;
        out.procedure_id = id_;
        out.title = lang_ + " Script (not executed)";
        out.alert_status = "warning";
        out.scalars["executed"] = 0.0;
        out.scalars["script_bytes"] = static_cast<double>(script.size());
        TableOutput t;
        t.key = "status";
        t.title = lang_ + " Script Status";
        t.headers = {"Item", "Value"};
        t.rows = {{"Status", std::string("Not executed")}, {"Script length (bytes)", static_cast<std::int64_t>(script.size())}};
        t.summary_text = script;
        out.tables.push_back(std::move(t));
        out.warnings.push_back("The script was not executed because running scripts has not been allowed. "
                               "In the application, press Run and confirm the script; on the command line, add --allow-scripts.");
        out.analysis_summary = "The " + lang_ + " script was NOT executed and produced no results.";
        return out;
    }

    // Loads the data, then runs script.py so that error messages show the user's own line numbers.
    static std::string python_driver(const std::vector<const st::model::Column*>& cols, bool categorical, const GraphSize& size,
                                     const std::string& frame) {
        // Columns are named here, not from the file: readers may change line breaks inside a header.
        std::string names, text_cols;
        for (const auto* c : cols) {
            names += quoted(c->name) + ", ";
            if (c->type != st::model::ColumnType::Numeric) text_cols += quoted(c->name) + ", ";
        }
        std::string s =
            "def _load():\n"
            "    names = [" + names + "]\n"
            "    text = [" + text_cols + "]\n"
            "    try:\n"
            "        import pandas\n"
            "    except ImportError:\n"
            "        import csv\n"
            "        csv.field_size_limit(2**31 - 1)\n"
            "        with open('data.csv', newline='', encoding='utf-8') as f:\n"
            "            rows = list(csv.reader(f))\n"
            "        return {name: [None if r[i] == '' else r[i] if name in text else float(r[i]) for r in rows[1:]]\n"
            "                for i, name in enumerate(names)}\n"
            "    d = pandas.read_csv('data.csv', header=0, names=names, index_col=False, keep_default_na=False, na_values=[''],\n"
            "                        encoding='utf-8', dtype={name: str for name in text})\n";
        if (categorical) {
            s += "    for name in text:\n"
                 "        d[name] = d[name].astype('category')\n";
        }
        s += "    return d\n\n"
             // Saves the open figures, except those that equal a PNG the script has written itself.
             "def _save_figures(folder):\n"
             "    import sys\n"
             "    plt = sys.modules.get('matplotlib.pyplot')\n"
             "    if plt is None:\n"
             "        return\n"
             "    import glob, io, os\n"
             "    seen = set()\n"
             "    for name in glob.glob(os.path.join(glob.escape(folder), '*.png')):\n"
             "        with open(name, 'rb') as f:\n"
             "            seen.add(f.read())\n"
             "    for num in plt.get_fignums():\n"
             "        fig = plt.figure(num)\n"
             "        if not (fig.axes or fig.texts or fig.images or fig.lines or fig.patches or fig.artists or fig.subfigs):\n"
             "            continue\n"
             "        buf = io.BytesIO()\n"
             "        fig.savefig(buf, format='png')\n"
             "        if buf.getvalue() in seen:\n"
             "            continue\n"
             "        path, k = os.path.join(folder, 'figure_%03d.png' % num), 1\n"
             "        while os.path.exists(path):\n"
             "            path, k = os.path.join(folder, 'figure_%03d_%d.png' % (num, k)), k + 1\n"
             "        with open(path, 'wb') as f:\n"
             "            f.write(buf.getvalue())\n\n";
        s += "def _run():\n"
             "    import os\n"
             "    folder = os.getcwd()\n"
             "    with open('script.py', encoding='utf-8-sig') as f:\n"
             "        code = f.read()\n"
             "    data = ";
        s += cols.empty() ? "{}\n" : "_load()\n";
        if (!std::isnan(size.width) || !std::isnan(size.height)) {
            const auto inches = [](double v, const char* own) { return std::isnan(v) ? std::string(own) : fmt_num(v, 10); };
            s += "    try:\n"
                 "        import matplotlib\n"
                 "        w, h = matplotlib.rcParams['figure.figsize']\n"
                 "        matplotlib.rcParams['figure.figsize'] = [" + inches(size.width, "w") + ", " + inches(size.height, "h") + "]\n"
                 "    except ImportError:\n"
                 "        pass\n";
        }
        s += "    try:\n"
             "        exec(compile(code, 'script.py', 'exec'), {'__name__': '__main__', '__file__': 'script.py', '" + frame + "': data})\n"
             "    except SystemExit as e:\n"
             "        if e.code not in (None, 0):\n"
             "            raise\n"
             "    _save_figures(folder)\n\n"
             "_run()\n";
        return s;
    }

    static std::string r_driver(const std::vector<const st::model::Column*>& cols, bool categorical, const GraphSize& size,
                                const std::string& frame) {
        const std::string device = "width = " + std::to_string(std::lround(120.0 * (std::isnan(size.width) ? 8.0 : size.width))) +
                                   ", height = " + std::to_string(std::lround(120.0 * (std::isnan(size.height) ? 6.0 : size.height))) + ", res = 120)\n";
        std::string s = frame + " <- data.frame()\n";
        if (!cols.empty()) {
            std::string names, types;
            for (const auto* c : cols) {
                const bool numeric = c->type == st::model::ColumnType::Numeric;
                names += (names.empty() ? "" : ", ") + quoted(c->name);
                types += std::string(types.empty() ? "" : ", ") + (numeric ? "\"numeric\"" : (categorical ? "\"factor\"" : "\"character\""));
            }
            s = frame + " <- read.csv(\"data.csv\", check.names = FALSE, na.strings = \"\", fileEncoding = \"UTF-8\", colClasses = c(" + types +
                "))\nnames(" + frame + ") <- c(" + names + ")\n";
        }
        // The default device writes PNG pages, opened only when something is drawn. Some functions open a page
        // without drawing on it; such pages are recognised by comparing them with an empty one.
        return s +
               "local({\n"
               "  folder <- gsub(\"%\", \"%%\", getwd(), fixed = TRUE)\n"
               "  opened <- 0L\n"
               "  options(device = function(...) {\n"
               "    opened <<- opened + 1L\n"
               "    name <- if (opened == 1L) \"Rplot%03d.png\" else sprintf(\"Rplot%d_%%03d.png\", opened)\n"
               "    grDevices::png(file.path(folder, name), " + device +
               "  })\n"
               "})\n"
               ".statstudio_finish <- local({\n"
               "  folder <- getwd()\n"
               "  function() {\n"
               "    grDevices::graphics.off()\n"
               "    pages <- list.files(folder, \"^Rplot[0-9_]+[.]png$\", full.names = TRUE)\n"
               "    if (length(pages) == 0L) return(invisible())\n"
               "    empty <- file.path(folder, \"tmp\", \"empty.png\")\n"
               "    grDevices::png(gsub(\"%\", \"%%\", empty, fixed = TRUE), " + device +
               "    graphics::plot.new()\n"
               "    grDevices::dev.off()\n"
               "    bytes <- function(f) readBin(f, \"raw\", file.size(f))\n"
               "    blank <- bytes(empty)\n"
               "    for (f in pages) if (identical(bytes(f), blank)) unlink(f)\n"
               "  }\n"
               "})\n"
               "source(\"script.R\", local = FALSE, echo = FALSE, print.eval = TRUE, encoding = \"UTF-8\")\n"
               ".statstudio_finish()\n";
    }

    // The end of a message, cut at a line break.
    static std::string tail(const std::string& s) {
        constexpr std::size_t kKeep = 3000;
        const auto last = s.find_last_not_of(" \r\n\t");
        if (last == std::string::npos) return {};
        const std::string t = s.substr(0, last + 1);
        if (t.size() <= kKeep) return t;
        const auto cut = t.find('\n', t.size() - kKeep);
        return "...\n" + (cut == std::string::npos ? utf8_clean(t.substr(t.size() - kKeep)) : t.substr(cut + 1));
    }

    static void add_text(ProcedureOutput& out, const std::string& key, const std::string& title,
                         const std::string& text, bool truncated) {
        if (truncated) out.warnings.push_back(title + " was longer than 4 MB; the rest is not shown.");
        if (text.empty()) return;
        TableOutput t;
        t.key = key;
        t.title = title;
        t.headers = {"Line"};
        std::size_t start = 0;
        while (start < text.size() && t.rows.size() < kMaxShownRows) {
            const auto end = std::min(text.find('\n', start), text.size());
            t.rows.push_back({text.substr(start, end - start)});
            start = end + 1;
        }
        if (start < text.size()) t.footnotes.push_back("Only the first " + std::to_string(kMaxShownRows) + " lines are listed; the full text is kept with the table.");
        t.summary_text = text;
        out.tables.push_back(std::move(t));
    }

    struct Field {
        std::string text;
        bool quoted{false};
    };
    static std::vector<std::vector<Field>> parse_csv(const std::string& s) {
        std::vector<std::vector<Field>> rows;
        std::vector<Field> row;
        Field f;
        bool inside = false;
        auto end_row = [&] {
            row.push_back(std::move(f));
            f = {};
            if (row.size() > 1 || row[0].quoted || !row[0].text.empty()) rows.push_back(std::move(row));
            row.clear();
        };
        for (std::size_t i = s.starts_with("\xEF\xBB\xBF") ? 3 : 0; i < s.size(); ++i) {
            const char ch = s[i];
            if (inside) {
                if (ch != '"') f.text += ch;
                else if (i + 1 < s.size() && s[i + 1] == '"') f.text += s[++i];
                else inside = false;
            } else if (ch == '"') {
                inside = f.quoted = true;
            } else if (ch == ',') {
                row.push_back(std::move(f));
                f = {};
            } else if (ch == '\n') {
                end_row();
            } else if (ch != '\r') {
                f.text += ch;
            }
        }
        if (!f.text.empty() || f.quoted || !row.empty()) end_row();
        return rows;
    }

    static std::optional<st::core::Error> add_results(ProcedureOutput& out, const fs::path& file,
                                                      const std::vector<std::size_t>& rows, bool all_rows) {
        using st::core::ErrorCode;
        std::error_code ec;
        if (!fs::is_regular_file(file, ec)) return std::nullopt;
        const auto bytes = fs::file_size(file, ec);
        if (ec || bytes > kMaxResultBytes) {
            return st::core::make_error(ErrorCode::ScriptError, "results.csv cannot be read or is larger than 256 MB.");
        }
        std::ifstream in(file, std::ios::binary);
        const std::string raw{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
        const auto cells = parse_csv(utf8_clean(raw));
        if (cells.empty()) {
            out.warnings.push_back("results.csv is empty.");
            return std::nullopt;
        }
        const std::size_t k = cells[0].size(), n = cells.size() - 1;
        for (std::size_t i = 1; i <= n; ++i) {
            if (cells[i].size() != k) {
                return st::core::make_error(ErrorCode::ScriptError, "results.csv: record " + std::to_string(i + 1) + " has " +
                                                                        std::to_string(cells[i].size()) + " fields instead of " + std::to_string(k) + ".");
            }
        }

        // One result per selected row: put the values back on their own datasheet rows.
        const bool align = !all_rows && n > 0 && n == rows.size();
        const std::size_t len = align ? rows.back() + 1 : n;
        TableOutput t;
        t.key = "results";
        t.title = "Results (results.csv)";
        for (std::size_t j = 0; j < k; ++j) {
            const std::string name = cells[0][j].text.empty() ? "Column" + std::to_string(j + 1) : cells[0][j].text;
            t.headers.push_back(name);
            std::vector<double> num(len, kNaN);
            std::vector<std::string> txt(len);
            bool numeric = false, text = false;
            for (std::size_t i = 0; i < n; ++i) {
                const Field& f = cells[i + 1][j];
                if (f.text.empty() || (!f.quoted && (f.text == "NA" || f.text == "NaN" || f.text == "nan"))) continue;
                const std::size_t at = align ? rows[i] : i;
                txt[at] = f.text;
                const char* end = f.text.data() + f.text.size();
                const auto r = st::core::from_chars(f.text.data(), end, num[at]);
                (r.ec == std::errc() && r.ptr == end && !f.quoted ? numeric : text) = true;
            }
            const bool as_number = numeric && !text;
            for (std::size_t i = 0; i < std::min(n, kMaxShownRows); ++i) {
                if (t.rows.size() <= i) t.rows.emplace_back();
                const std::size_t at = align ? rows[i] : i;
                if (txt[at].empty()) t.rows[i].push_back(std::monostate{});
                else if (as_number) t.rows[i].push_back(num[at]);
                else t.rows[i].push_back(txt[at]);
            }
            out.saveable_columns.push_back({"results_" + std::to_string(j + 1),
                                            as_number ? st::model::Column::make_numeric(name, std::move(num))
                                                      : st::model::Column::make_text(name, std::move(txt))});
        }
        if (n > kMaxShownRows) {
            t.footnotes.push_back("First " + std::to_string(kMaxShownRows) + " of " + std::to_string(n) + " rows; saving the columns keeps all of them.");
        }
        if (align) t.footnotes.push_back("One row per selected datasheet row; saved columns are aligned with those rows.");
        out.scalars["result_rows"] = static_cast<double>(n);
        out.tables.push_back(std::move(t));
        return std::nullopt;
    }

    std::string id_;
    std::string lang_;
};

}  // namespace

void register_script_bridge_procedures(st::engine::ProcedureRegistry& registry) {
    registry.register_procedure(std::make_shared<ScriptExchangeProc>("PYTHON_EXCHANGE", "Python"));
    registry.register_procedure(std::make_shared<ScriptExecProc>("PYTHON_EXEC", "Python"));
    registry.register_procedure(std::make_shared<ScriptExchangeProc>("R_EXCHANGE", "R"));
    registry.register_procedure(std::make_shared<ScriptExecProc>("R_EXEC", "R"));
}

}  // namespace st::proc
