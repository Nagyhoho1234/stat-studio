#include "st/app/app_service.hpp"

#include "st/gw_bridge/gw_bridge.hpp"
#include "st/io/html_publish.hpp"
#include "st/io/tabular_io.hpp"

#ifdef ST_HAS_PROC_DESCRIBE
#include "st/proc/describe.hpp"
#endif
#ifdef ST_HAS_PROC_COMPARE
#include "st/proc/compare.hpp"
#endif
#ifdef ST_HAS_PROC_RELATE
#include "st/proc/relate.hpp"
#endif
#ifdef ST_HAS_PROC_SPC
#include "st/proc/spc.hpp"
#endif
#ifdef ST_HAS_PROC_FORECAST_LIFE
#include "st/proc/forecast_life.hpp"
#endif
#ifdef ST_HAS_PROC_DOE
#include "st/proc/doe.hpp"
#endif
#ifdef ST_HAS_PROC_PLOTS_SNAPSTATS
#include "st/proc/plots_snapstats.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <new>
#include <string>
#include <type_traits>
#include <utility>

namespace st::app {

namespace {

[[nodiscard]] std::string to_lower_copy(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] std::string unique_column_name(const st::model::Datasheet& sheet,
                                             const std::string& base) {
    if (!sheet.column_index(base).has_value()) {
        return base;
    }
    for (int i = 2; i < 10000; ++i) {
        std::string candidate = base + "_" + std::to_string(i);
        if (!sheet.column_index(candidate).has_value()) {
            return candidate;
        }
    }
    return base + "_saved";
}

[[nodiscard]] bool is_number_literal(std::string_view sv) {
    const std::string text(sv);
    char* end = nullptr;
    (void)std::strtod(text.c_str(), &end);
    return !text.empty() && end == text.c_str() + text.size();
}

[[nodiscard]] bool looks_like_expression(std::string_view sv) {
    return sv.find_first_of("()+-*/^&|=<>") != std::string_view::npos && !is_number_literal(sv);
}

// Turn any exception that escapes `f` into an error, so that neither a Qt slot
// nor main() ever sees one.
template <class F>
[[nodiscard]] auto guarded(st::core::ErrorCode code, F&& f) -> std::invoke_result_t<F> {
    try {
        return std::forward<F>(f)();
    } catch (const std::bad_alloc&) {
        return st::core::make_error(st::core::ErrorCode::OutOfMemory, "Out of memory");
    } catch (const std::exception& e) {
        return st::core::make_error(code, e.what());
    } catch (...) {
        return st::core::make_error(code, "Unknown error");
    }
}

// ---- Undoable sheet changes -------------------------------------------------

[[nodiscard]] bool same_doubles(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

[[nodiscard]] bool same_column(const st::model::Column& a, const st::model::Column& b) {
    return a.name == b.name && a.comment == b.comment && a.units == b.units &&
           a.type == b.type && a.role == b.role && same_doubles(a.numeric, b.numeric) &&
           a.text == b.text && same_doubles(a.datetime, b.datetime);
}

[[nodiscard]] st::model::Datasheet sheet_without_columns(const st::model::Datasheet& s) {
    st::model::Datasheet m;
    m.name = s.name;
    m.source_path = s.source_path;
    m.read_only = s.read_only;
    m.rev = s.rev;
    m.weights = s.weights;
    m.transforms = s.transforms;
    m.origin_shift = s.origin_shift;
    return m;
}

// One sheet before and after a change. Columns that did not change are stored
// as nullopt, so editing a cell keeps one column instead of the whole sheet.
struct SheetDelta {
    using Columns = std::vector<std::optional<st::model::Column>>;

    std::size_t index{0};
    st::model::Datasheet before_meta;
    st::model::Datasheet after_meta;
    Columns before;
    Columns after;

    [[nodiscard]] static std::optional<SheetDelta> between(std::size_t index,
                                                           const st::model::Datasheet& b,
                                                           const st::model::Datasheet& a) {
        SheetDelta d;
        d.index = index;
        d.before.resize(b.columns.size());
        d.after.resize(a.columns.size());
        bool changed = b.columns.size() != a.columns.size() || b.name != a.name ||
                       b.source_path != a.source_path || b.read_only != a.read_only ||
                       b.origin_shift != a.origin_shift || b.weights.size() != a.weights.size() ||
                       b.transforms.size() != a.transforms.size();
        for (std::size_t i = 0; i < std::max(b.columns.size(), a.columns.size()); ++i) {
            const bool in_b = i < b.columns.size();
            const bool in_a = i < a.columns.size();
            if (in_b && in_a && same_column(b.columns[i], a.columns[i])) continue;
            changed = true;
            if (in_b) d.before[i] = b.columns[i];
            if (in_a) d.after[i] = a.columns[i];
        }
        if (!changed) return std::nullopt;
        d.before_meta = sheet_without_columns(b);
        d.after_meta = sheet_without_columns(a);
        return d;
    }

    [[nodiscard]] static bool apply(st::model::Datasheet& sheet, const st::model::Datasheet& meta,
                                    const Columns& from, const Columns& to) {
        if (sheet.columns.size() != from.size()) return false;
        std::vector<st::model::Column> cols;
        cols.reserve(to.size());
        for (std::size_t i = 0; i < to.size(); ++i) {
            cols.push_back(to[i] ? *to[i] : std::move(sheet.columns[i]));
        }
        const auto rev = std::max(sheet.rev, meta.rev);
        sheet = meta;
        sheet.columns = std::move(cols);
        sheet.rev = rev;
        return true;
    }
};

class SheetsCommand final : public st::core::ICommand {
public:
    SheetsCommand(st::model::Session& session, std::string label, std::vector<SheetDelta> deltas)
        : session_(session), label_(std::move(label)), deltas_(std::move(deltas)) {}

    [[nodiscard]] std::string label() const override { return label_; }

    st::core::Result<void> execute() override { return apply(true); }
    st::core::Result<void> undo() override { return apply(false); }

private:
    st::core::Result<void> apply(bool forward) {
        for (const auto& d : deltas_) {
            if (session_.databook.sheet(d.index).columns.size() !=
                (forward ? d.before : d.after).size()) {
                return st::core::make_error(
                    st::core::ErrorCode::InvalidArgument,
                    "Sheet " + std::string(1, st::model::DataBook::sheet_letter(d.index)) +
                        " was changed outside the undo history");
            }
        }
        for (const auto& d : deltas_) {
            auto& sheet = session_.databook.sheet(d.index);
            (void)(forward ? SheetDelta::apply(sheet, d.after_meta, d.before, d.after)
                           : SheetDelta::apply(sheet, d.before_meta, d.after, d.before));
            session_.mark_sheet_changed(d.index);
        }
        return {};
    }

    st::model::Session& session_;
    std::string label_;
    std::vector<SheetDelta> deltas_;
};

// ---- Request preparation ----------------------------------------------------

[[nodiscard]] bool is_list_kind(st::engine::InputKind k) {
    return k == st::engine::InputKind::NumericColumnList || k == st::engine::InputKind::AnyColumnList;
}

// Column names or expressions given for a declared or undeclared input field.
[[nodiscard]] std::vector<std::string> input_tokens(
    const st::model::DataBook& db, const std::vector<st::engine::InputFieldSpec>& specs,
    const std::string& key, const std::string& value) {
    // A column name may contain a comma, so the whole text is tried first.
    if (db.resolve_column(value)) return {value};
    for (const auto& sp : specs) {
        if (st::model::Datasheet::name_eq(sp.key, key)) {
            if (is_list_kind(sp.kind)) return st::engine::split_column_list(value);
            break;
        }
    }
    return {value};
}

void collect_sheets(const st::model::DataBook& db, std::string_view token,
                    std::vector<std::size_t>& out) {
    auto add = [&](std::string_view name) {
        std::size_t idx = 0;
        if (!db.resolve_column(name, &idx)) return false;
        if (std::find(out.begin(), out.end(), idx) == out.end()) out.push_back(idx);
        return true;
    };
    if (token.empty() || add(token) || !looks_like_expression(token)) return;
    std::size_t i = 0;
    while (i < token.size()) {
        auto in_name = [&](std::size_t k) {
            const auto ch = static_cast<unsigned char>(token[k]);
            return std::isalnum(ch) != 0 || ch == '_' || ch == '.' || ch >= 0x80;
        };
        if (!in_name(i)) { ++i; continue; }
        std::size_t end = i;
        while (end < token.size() && in_name(end)) ++end;
        (void)add(token.substr(i, end - i));
        i = end;
    }
}

st::core::Result<st::engine::ProcedureOutput> run_on_session(
    st::model::Session& session, const st::engine::ProcedureRegistry& registry,
    std::string_view procedure_id, const st::engine::ProcedureRequest& request,
    const ExternalCodeRules& external_code, st::core::JobContext& job, bool record_run) {
    auto proc = registry.find(procedure_id);
    if (!proc) {
        if (record_run) {
            session.append_run(std::string(procedure_id), false, "Unknown procedure", 0.0);
        }
        return st::core::make_error(st::core::ErrorCode::UnknownProcedure,
                                    "Unknown procedure: " + std::string(procedure_id));
    }
    const auto t0 = std::chrono::steady_clock::now();
    st::engine::ProcedureRequest permitted = request;
    if (permitted.preferences.random_seed == 0) {
        permitted.preferences.random_seed = session.preferences.random_seed;
    }
    permitted.external_code = external_code.for_request(*proc, request);
    auto res = execute_request(*proc, session.databook, permitted, job);
    if (record_run) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        session.append_run(proc->metadata().id, res.has_value(),
                           res.has_value() ? "OK" : res.error().message, ms);
    }
    return res;
}

st::core::Result<st::model::Datasheet> load_script_source(const std::string& source) {
    if (source.empty()) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Empty XML data source");
    }
    const std::string lower = to_lower_copy(source);
    constexpr std::string_view kSamplePrefix = "sample:";
    if (lower.rfind(kSamplePrefix, 0) == 0) {
        return st::io::load_sample_dataset(source.substr(kSamplePrefix.size()));
    }
    const std::filesystem::path p = path_from_utf8(source);
    std::error_code ec;
    if (std::filesystem::exists(p, ec)) {
        const std::string ext = to_lower_copy(path_to_utf8(p.extension()));
        if (ext == ".dat" || ext == ".gslib" || ext == ".geoeas") return st::io::read_geoeas(p);
        if (ext == ".gwcol") return st::gw_bridge::read_gwcol(p);
        return st::io::read_csv(p);
    }
    // Fallback: a built-in sample dataset given by its bare name
    if (auto sample = st::io::load_sample_dataset(source)) return sample;
    return st::core::make_error(st::core::ErrorCode::FileNotFound,
                                "Data source not found: " + source);
}

}  // namespace

void register_all_procedures(st::engine::ProcedureRegistry& registry) {
#ifdef ST_HAS_PROC_DESCRIBE
    st::proc::register_describe_procedures(registry);
#endif
#ifdef ST_HAS_PROC_COMPARE
    st::proc::register_compare_procedures(registry);
#endif
#ifdef ST_HAS_PROC_RELATE
    st::proc::register_relate_procedures(registry);
#endif
#ifdef ST_HAS_PROC_SPC
    st::proc::register_spc_procedures(registry);
#endif
#ifdef ST_HAS_PROC_FORECAST_LIFE
    st::proc::register_forecast_life_procedures(registry);
#endif
#ifdef ST_HAS_PROC_DOE
    st::proc::register_doe_procedures(registry);
#endif
#ifdef ST_HAS_PROC_PLOTS_SNAPSTATS
    st::proc::register_plots_snapstats_procedures(registry);
#endif
    (void)registry;
}

std::vector<std::string> compiled_proc_domains() {
    std::vector<std::string> domains;
#ifdef ST_HAS_PROC_DESCRIBE
    domains.emplace_back("proc_describe");
#endif
#ifdef ST_HAS_PROC_COMPARE
    domains.emplace_back("proc_compare");
#endif
#ifdef ST_HAS_PROC_RELATE
    domains.emplace_back("proc_relate");
#endif
#ifdef ST_HAS_PROC_SPC
    domains.emplace_back("proc_spc");
#endif
#ifdef ST_HAS_PROC_FORECAST_LIFE
    domains.emplace_back("proc_forecast_life");
#endif
#ifdef ST_HAS_PROC_DOE
    domains.emplace_back("proc_doe");
#endif
#ifdef ST_HAS_PROC_PLOTS_SNAPSTATS
    domains.emplace_back("proc_plots_snapstats");
#endif
    return domains;
}

std::filesystem::path path_from_utf8(std::string_view utf8) {
    return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
}

std::string path_to_utf8(const std::filesystem::path& path) {
    const std::u8string s = path.u8string();
    return std::string(s.begin(), s.end());
}

bool runs_external_code(const st::engine::IProcedure& proc) {
    const std::string id = proc.metadata().id;
    return id == "PYTHON_EXEC" || id == "R_EXEC";
}

bool has_side_effects(const st::engine::IProcedure& proc) {
    const auto meta = proc.metadata();
    if (std::find(meta.tags.begin(), meta.tags.end(), "side-effects") != meta.tags.end()) return true;
    return runs_external_code(proc) || meta.id == "PYTHON_EXCHANGE" || meta.id == "R_EXCHANGE";
}

st::core::Result<std::vector<std::filesystem::path>> save_images(
    const st::engine::ProcedureOutput& output, const std::filesystem::path& dir,
    std::vector<std::string>* notes) {
    namespace fs = std::filesystem;
    std::vector<fs::path> written;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (!fs::is_directory(dir, ec)) {
        return st::core::make_error(st::core::ErrorCode::IoError, "Cannot create the folder " + path_to_utf8(dir));
    }
    const auto note = [&](std::string text) { if (notes) notes->push_back(std::move(text)); };
    for (const auto& image : output.images) {
        const std::string title = image.title.empty() ? image.key : image.title;
        const char* ext = image.mime == "image/png" ? ".png" : image.mime == "image/svg+xml" ? ".svg" : nullptr;
        if (!ext) {
            note("Image '" + title + "' has the unsupported type '" + image.mime + "' and was not saved");
            continue;
        }
        // Names come from user scripts: plain characters only, never a path or a device name.
        std::string stem = title;
        for (auto& c : stem) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        const bool has_ext = stem.size() > 4 && stem.ends_with(ext);
        stem = title.substr(0, std::min<std::size_t>(title.size() - (has_ext ? 4 : 0), 80));
        for (auto& c : stem) {
            const bool plain = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                               c == '-' || c == '_';
            if (!plain) c = '_';
        }
        std::string upper = stem;
        for (auto& c : upper) if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
        const bool device = upper == "CON" || upper == "PRN" || upper == "AUX" || upper == "NUL" ||
                            (upper.size() == 4 && (upper.starts_with("COM") || upper.starts_with("LPT")));
        if (stem.empty() || device) stem = "image_" + stem;
        fs::path path = dir / (stem + ext);
        for (int k = 2; fs::exists(fs::symlink_status(path, ec)); ++k) {
            path = dir / (stem + "-" + std::to_string(k) + ext);
        }
        if (path.filename() != fs::path(stem + ext)) {
            note(stem + ext + " exists already; the image was saved as " + path_to_utf8(path.filename()));
        }
        std::ofstream out(path, std::ios::binary);
        out.write(image.bytes.data(), static_cast<std::streamsize>(image.bytes.size()));
        out.close();
        if (!out) return st::core::make_error(st::core::ErrorCode::IoError, "Cannot write " + path_to_utf8(path));
        written.push_back(std::move(path));
    }
    return written;
}

std::string ExternalCodeRules::code_of(const st::engine::IProcedure& proc,
                                       const st::engine::ProcedureRequest& request) {
    std::string code;
    if (!runs_external_code(proc) || !request.options.is_object()) return code;
    // Options are found by name in any case: take in every spelling, so that no
    // text can run that was not shown.
    for (const auto& [key, value] : request.options.items()) {
        if (!st::model::Datasheet::name_eq(key, "script") || value.is_null()) continue;
        if (!code.empty()) code += "\n";
        code += value.is_string() ? value.get<std::string>() : value.dump();
    }
    return code;
}

st::engine::ExternalCodePolicy ExternalCodeRules::for_request(
    const st::engine::IProcedure& proc, const st::engine::ProcedureRequest& request) const {
    auto out = policy;
    if (!runs_external_code(proc)) {
        out.allowed = false;
    } else if (!out.allowed) {
        const std::string code = code_of(proc, request);
        out.allowed = !code.empty() && approved_.contains(proc.metadata().id + '\n' + code);
    }
    return out;
}

void ExternalCodeRules::approve(const st::engine::IProcedure& proc,
                                const st::engine::ProcedureRequest& request) {
    const std::string code = code_of(proc, request);
    if (!code.empty()) approved_.insert(proc.metadata().id + '\n' + code);
}

std::vector<std::size_t> input_sheets(const st::engine::IProcedure& proc,
                                      const st::model::DataBook& databook,
                                      const st::engine::ProcedureRequest& request) {
    std::vector<std::size_t> out;
    const auto specs = proc.inputs();
    for (const auto& sp : specs) {
        for (const auto& tok : input_tokens(databook, specs, sp.key, request.input_str(sp.key))) {
            collect_sheets(databook, tok, out);
        }
    }
    if (out.empty()) out.push_back(databook.active_sheet_index());
    return out;
}

st::core::Result<st::engine::ProcedureOutput> execute_request(
    const st::engine::IProcedure& proc,
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job) {
    using Out = st::core::Result<st::engine::ProcedureOutput>;
    return guarded(st::core::ErrorCode::InvalidArgument, [&]() -> Out {
        st::engine::ProcedureRequest effective = request;
        const auto specs = proc.inputs();

        std::vector<std::string> expressions;
        for (const auto& [key, value] : effective.inputs) {
            if (value.empty()) continue;
            for (const auto& tok : input_tokens(databook, specs, key, value)) {
                if (!tok.empty() && !databook.resolve_column(tok) && looks_like_expression(tok)) {
                    expressions.push_back(tok);
                }
            }
        }

        // The Select filter and expression inputs are about the rows of the sheet
        // the data comes from, which need not be the sheet on screen.
        std::optional<st::model::DataBook> copy;
        const st::model::DataBook* book = &databook;
        const std::size_t data_sheet = input_sheets(proc, databook, request).front();
        const std::size_t n_rows = databook.sheet(data_sheet).row_count();
        const bool other_sheet = data_sheet != databook.active_sheet_index();
        if (!expressions.empty() || (other_sheet && !effective.select_expr.empty())) {
            copy = databook;
            copy->set_active_sheet(data_sheet);
            book = &*copy;
        }

        if (!effective.select_expr.empty()) {
            auto mask = st::expr::evaluate_select(*book, effective.select_expr, n_rows,
                                                  effective.preferences.random_seed);
            if (!mask) {
                return st::core::make_error(mask.error().code,
                                            "Select expression error: " + mask.error().message);
            }
            for (std::size_t r = 0; r < mask->size(); ++r) {
                if (!(*mask)[r]) effective.excluded_rows.push_back(r);
            }
        }
        std::sort(effective.excluded_rows.begin(), effective.excluded_rows.end());
        effective.excluded_rows.erase(
            std::unique(effective.excluded_rows.begin(), effective.excluded_rows.end()),
            effective.excluded_rows.end());

        for (const auto& tok : expressions) {
            if (copy->resolve_column(tok)) continue;
            auto eres = st::expr::evaluate_expression(*copy, tok, n_rows,
                                                      effective.preferences.random_seed);
            if (!eres) {
                return st::core::make_error(
                    eres.error().code,
                    "Input expression error ('" + tok + "'): " + eres.error().message);
            }
            st::model::Column col = std::move(eres->column);
            col.name = tok;
            copy->active_sheet().add_column(std::move(col));
        }
        if (copy) copy->set_active_sheet(databook.active_sheet_index());
        return st::engine::execute_procedure(proc, *book, effective, job);
    });
}

AppService::AppService() {
    register_all_procedures(registry_);
}

std::vector<st::io::SampleDatasetInfo> AppService::list_samples() {
    return st::io::list_sample_datasets();
}

std::size_t AppService::resolve_sheet_index(std::optional<std::size_t> idx) const noexcept {
    if (idx.has_value() && *idx < st::model::DataBook::kMaxSheets) {
        return *idx;
    }
    return session_.databook.active_sheet_index();
}

st::core::Result<void> AppService::assign_sheet(st::model::Datasheet sheet,
                                                std::optional<std::size_t> sheet_index,
                                                const std::string& label) {
    const std::size_t target = resolve_sheet_index(sheet_index);
    if (auto d = SheetDelta::between(target, session_.databook.sheet(target), sheet)) {
        std::vector<SheetDelta> deltas;
        deltas.push_back(std::move(*d));
        auto res = session_.execute(
            std::make_unique<SheetsCommand>(session_, label, std::move(deltas)));
        if (!res) return res;
        modified_ = true;
    }
    session_.databook.set_active_sheet(target);
    return {};
}

st::core::Result<void> AppService::load_sample(std::string_view name,
                                               std::optional<std::size_t> sheet_index) {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<void> {
        auto res = st::io::load_sample_dataset(name);
        if (!res) return res.error();
        return assign_sheet(std::move(*res), sheet_index, "Import Data");
    });
}

st::core::Result<void> AppService::import_csv(const std::filesystem::path& path,
                                              char delimiter,
                                              std::optional<std::size_t> sheet_index) {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<void> {
        auto res = st::io::read_csv(path, delimiter);
        if (!res) return res.error();
        return assign_sheet(std::move(*res), sheet_index, "Import Data");
    });
}

st::core::Result<void> AppService::import_csv(const std::filesystem::path& path,
                                              const st::io::ImportOptions& options,
                                              std::optional<std::size_t> sheet_index) {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<void> {
        auto res = st::io::read_csv(path, options);
        if (!res) return res.error();
        return assign_sheet(std::move(*res), sheet_index, "Import Data");
    });
}

st::core::Result<void> AppService::export_csv(const std::filesystem::path& path,
                                              char delimiter,
                                              std::optional<std::size_t> sheet_index) const {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<void> {
        const std::size_t target = resolve_sheet_index(sheet_index);
        return st::io::write_csv(session_.databook.sheet(target), path, delimiter);
    });
}

st::core::Result<void> AppService::import_geoeas(const std::filesystem::path& path,
                                                 std::optional<std::size_t> sheet_index) {
    return import_geoeas(path, st::io::ImportOptions{}, sheet_index);
}

st::core::Result<void> AppService::import_geoeas(const std::filesystem::path& path,
                                                 const st::io::ImportOptions& options,
                                                 std::optional<std::size_t> sheet_index) {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<void> {
        auto res = st::io::read_geoeas(path, options);
        if (!res) return res.error();
        return assign_sheet(std::move(*res), sheet_index, "Import Data");
    });
}

st::core::Result<void> AppService::export_geoeas(const std::filesystem::path& path,
                                                 std::string_view title,
                                                 std::optional<std::size_t> sheet_index) const {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<void> {
        const std::size_t target = resolve_sheet_index(sheet_index);
        return st::io::write_geoeas(session_.databook.sheet(target), path, title);
    });
}

st::core::Result<void> AppService::import_gwcol(const std::filesystem::path& path,
                                                std::optional<std::size_t> sheet_index) {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<void> {
        auto res = st::gw_bridge::read_gwcol(path);
        if (!res) return res.error();
        return assign_sheet(std::move(*res), sheet_index, "Import Data");
    });
}

st::core::Result<void> AppService::export_gwcol(const std::filesystem::path& path,
                                                std::optional<std::size_t> sheet_index,
                                                std::vector<std::string>* left_out) const {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<void> {
        const auto& sheet = session_.databook.sheet(resolve_sheet_index(sheet_index));
        if (left_out) *left_out = st::gw_bridge::gwproj_skipped_columns(sheet);
        return st::gw_bridge::write_gwcol(sheet, path);
    });
}

st::core::Result<std::size_t> AppService::import_gwproj(const std::filesystem::path& gwproj_dir,
                                                        std::vector<std::string>* skipped) {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<std::size_t> {
        auto res = st::gw_bridge::import_gwproj_datasets(gwproj_dir);
        if (!res) return res.error();

        std::vector<std::size_t> free_sheets;
        const std::size_t base = session_.databook.active_sheet_index();
        for (std::size_t k = 0; k < st::model::DataBook::kMaxSheets; ++k) {
            const std::size_t i = (base + k) % st::model::DataBook::kMaxSheets;
            if (session_.databook.sheet(i).columns.empty()) free_sheets.push_back(i);
        }

        std::vector<SheetDelta> deltas;
        std::size_t loaded = 0;
        for (auto& ds : *res) {
            if (loaded >= free_sheets.size()) {
                if (skipped) skipped->push_back(ds.name);
                continue;
            }
            const std::size_t i = free_sheets[loaded++];
            if (auto d = SheetDelta::between(i, session_.databook.sheet(i), ds)) {
                deltas.push_back(std::move(*d));
            }
        }
        if (!deltas.empty()) {
            auto ex = session_.execute(std::make_unique<SheetsCommand>(
                session_, "Import " + path_to_utf8(gwproj_dir.filename()), std::move(deltas)));
            if (!ex) return ex.error();
            modified_ = true;
            session_.databook.set_active_sheet(free_sheets.front());
        }
        return loaded;
    });
}

st::core::Result<void> AppService::export_gwproj(const std::filesystem::path& gwproj_dir,
                                                 const std::string& project_name,
                                                 std::optional<std::size_t> sheet_index,
                                                 std::vector<std::string>* left_out) const {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<void> {
        const auto& sheet = session_.databook.sheet(resolve_sheet_index(sheet_index));
        if (left_out) *left_out = st::gw_bridge::gwproj_skipped_columns(sheet);
        return st::gw_bridge::export_datasheet_to_gwproj(
            sheet, gwproj_dir,
            project_name.empty() ? session_.name : project_name);
    });
}

st::core::Result<void> AppService::open_project(const std::filesystem::path& path) {
    return guarded(st::core::ErrorCode::ParseError, [&]() -> st::core::Result<void> {
        auto res = st::io::load_project(path);
        if (!res) return res.error();
        session_ = std::move(*res);
        session_.file_path = path_to_utf8(path);
        modified_ = false;
        return {};
    });
}

void AppService::new_project() {
    session_.reset();
    modified_ = false;
}

st::core::Result<void> AppService::undo() {
    return guarded(st::core::ErrorCode::InvalidArgument, [&]() -> st::core::Result<void> {
        auto res = session_.undo();
        if (res) modified_ = true;
        return res;
    });
}

st::core::Result<void> AppService::redo() {
    return guarded(st::core::ErrorCode::InvalidArgument, [&]() -> st::core::Result<void> {
        auto res = session_.redo();
        if (res) modified_ = true;
        return res;
    });
}

st::core::Result<void> AppService::save_project(const std::filesystem::path& path) const {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<void> {
        return st::io::save_project(session_, path);
    });
}

st::core::Result<st::expr::EvalResult> AppService::eval_expression(
    std::string_view expr,
    std::size_t target_rows) const {
    return guarded(st::core::ErrorCode::InvalidArgument, [&]() -> st::core::Result<st::expr::EvalResult> {
        return st::expr::evaluate_expression(session_.databook, expr, target_rows,
                                             session_.preferences.random_seed);
    });
}

st::core::Result<void> AppService::apply_sheet_edit(
    std::size_t sheet_index,
    std::string label,
    std::function<void(st::model::Datasheet&)> mutator) {
    return guarded(st::core::ErrorCode::InvalidArgument, [&]() -> st::core::Result<void> {
        if (sheet_index >= st::model::DataBook::kMaxSheets) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Sheet index out of range (0..25)");
        }
        if (!mutator) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Null sheet mutator");
        }
        const st::model::Datasheet& before = session_.databook.sheet(sheet_index);
        st::model::Datasheet after = before;
        mutator(after);
        auto delta = SheetDelta::between(sheet_index, before, after);
        if (!delta) return {};
        std::vector<SheetDelta> deltas;
        deltas.push_back(std::move(*delta));
        auto res = session_.execute(
            std::make_unique<SheetsCommand>(session_, std::move(label), std::move(deltas)));
        if (res) modified_ = true;
        return res;
    });
}

st::core::Result<void> AppService::set_cell(std::size_t sheet_index, std::size_t row,
                                            std::size_t col, double value, std::string text) {
    return guarded(st::core::ErrorCode::InvalidArgument, [&]() -> st::core::Result<void> {
        if (sheet_index >= st::model::DataBook::kMaxSheets) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Sheet index out of range (0..25)");
        }
        const auto& sheet = session_.databook.sheet(sheet_index);
        if (col >= sheet.columns.size() || row >= sheet.columns[col].size()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument, "Cell out of range");
        }
        st::model::Column after = sheet.columns[col];
        switch (after.type) {
            case st::model::ColumnType::Numeric:  after.numeric[row] = value; break;
            case st::model::ColumnType::DateTime: after.datetime[row] = value; break;
            case st::model::ColumnType::Text:     after.text[row] = std::move(text); break;
        }
        if (same_column(after, sheet.columns[col])) return {};
        SheetDelta d;
        d.index = sheet_index;
        d.before_meta = sheet_without_columns(sheet);
        d.after_meta = d.before_meta;
        d.before.resize(sheet.columns.size());
        d.after.resize(sheet.columns.size());
        d.before[col] = sheet.columns[col];
        d.after[col] = std::move(after);
        std::vector<SheetDelta> deltas;
        deltas.push_back(std::move(d));
        auto res = session_.execute(
            std::make_unique<SheetsCommand>(session_, "Edit Cell", std::move(deltas)));
        if (res) modified_ = true;
        return res;
    });
}

st::core::Result<std::string> AppService::add_computed_column(
    std::string_view col_name,
    std::string_view expr,
    std::optional<std::size_t> sheet_index) {
    return guarded(st::core::ErrorCode::InvalidArgument, [&]() -> st::core::Result<std::string> {
        const std::size_t target = resolve_sheet_index(sheet_index);
        const auto& sheet = session_.databook.sheet(target);
        const std::size_t n_rows = sheet.row_count();

        auto res = st::expr::evaluate_expression(session_.databook, expr, n_rows,
                                                 session_.preferences.random_seed);
        if (!res) return res.error();

        st::model::Column col = std::move(res->column);
        col.name = col_name.empty() ? unique_column_name(sheet, "Expr") : std::string(col_name);
        const std::string final_name = col.name;

        auto edit_res = apply_sheet_edit(target, "Compute " + final_name,
                                         [col = std::move(col)](st::model::Datasheet& ds) mutable {
                                             if (auto existing_idx = ds.column_index(col.name); existing_idx.has_value()) {
                                                 ds.columns[*existing_idx] = std::move(col);
                                             } else {
                                                 ds.add_column(std::move(col));
                                             }
                                             ds.pad_columns_to_max_rows();
                                         });
        if (!edit_res) return edit_res.error();
        return final_name;
    });
}

st::core::Result<st::engine::ProcedureOutput> AppService::run_procedure(
    std::string_view procedure_id,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job,
    bool record_run) {
    return run_on_session(session_, registry_, procedure_id, request, external_code_, job, record_run);
}

st::core::Result<std::vector<std::string>> AppService::save_columns(
    const st::engine::ProcedureOutput& output,
    const std::map<std::string, std::string>& key_to_colname,
    std::optional<std::size_t> sheet_index) {
    return guarded(st::core::ErrorCode::InvalidArgument, [&]() -> st::core::Result<std::vector<std::string>> {
        if (output.saveable_columns.empty()) {
            return std::vector<std::string>{};
        }

        const std::size_t target = resolve_sheet_index(sheet_index);
        const auto name_eq = st::model::Datasheet::name_eq;
        // Names in use: the sheet's columns plus the ones added by this call.
        st::model::Datasheet names;
        for (const auto& c : session_.databook.sheet(target).columns) {
            names.columns.push_back(st::model::Column::make_numeric(c.name, {}));
        }
        std::vector<st::model::Column> to_save;
        std::vector<std::string> saved_names;

        auto add = [&](const st::engine::SavedColumn& item, std::string name) {
            if (name.empty()) {
                name = unique_column_name(names,
                                          item.column.name.empty() ? item.key : item.column.name);
            }
            st::model::Column col = item.column;
            col.name = name;
            names.columns.push_back(st::model::Column::make_numeric(name, {}));
            to_save.push_back(std::move(col));
            saved_names.push_back(std::move(name));
        };

        if (key_to_colname.empty()) {
            for (const auto& item : output.saveable_columns) add(item, {});
        }
        for (const auto& [key, wanted] : key_to_colname) {
            const auto it = std::find_if(output.saveable_columns.begin(), output.saveable_columns.end(),
                                         [&](const auto& sc) { return name_eq(sc.key, key); });
            if (it == output.saveable_columns.end()) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "This analysis has no result column '" + key + "'");
            }
            if (std::any_of(saved_names.begin(), saved_names.end(),
                            [&](const std::string& n) { return name_eq(n, wanted); })) {
                return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                            "Two results would be saved as '" + wanted + "'");
            }
            add(*it, wanted);
        }

        if (!to_save.empty()) {
            auto edit_res = apply_sheet_edit(target, "Save Results (" + output.procedure_id + ")",
                                             [cols = std::move(to_save)](st::model::Datasheet& ds) mutable {
                                                 for (auto& col : cols) {
                                                     if (auto existing = ds.column_index(col.name); existing.has_value()) {
                                                         ds.columns[*existing] = std::move(col);
                                                     } else {
                                                         ds.add_column(std::move(col));
                                                     }
                                                 }
                                                 ds.pad_columns_to_max_rows();
                                             });
            if (!edit_res) return edit_res.error();
        }
        return saved_names;
    });
}

st::core::Result<st::xmlscript::ScriptExecutionResult> AppService::run_xml_script(
    std::string_view xml_text,
    st::core::JobContext& job) {
    auto run = prepare_script();
    execute_script(*run, registry_, xml_text, job);
    auto res = commit_script(*run);
    if (!res) return res.error();
    return std::move(run->result);
}

std::shared_ptr<ScriptRun> AppService::prepare_script() const {
    auto run = std::make_shared<ScriptRun>();
    auto& s = run->session;
    s.name = session_.name;
    s.file_path = session_.file_path;
    s.databook = session_.databook;
    s.preferences = session_.preferences;
    for (const auto& a : session_.analyses) (void)s.add_analysis(a);
    run->base_analyses = s.analyses.size();
    run->external_code = external_code_;
    return run;
}

void AppService::execute_script(ScriptRun& run, const st::engine::ProcedureRegistry& registry,
                                std::string_view xml_text, st::core::JobContext& job) {
    using Out = st::core::Result<st::xmlscript::ScriptExecutionResult>;
    run.result = guarded(st::core::ErrorCode::ScriptError, [&]() -> Out {
        // The engine asks for one answer for the whole script; which code really runs
        // is decided for each request below.
        auto policy = run.external_code.policy;
        policy.allowed = policy.allowed || run.use_approvals;
        return st::xmlscript::execute_xml_script(
            xml_text, run.session, registry, job,
            [](const std::string& source) {
                return guarded(st::core::ErrorCode::IoError,
                               [&] { return load_script_source(source); });
            },
            [&](std::string_view pid, const st::engine::ProcedureRequest& req,
                st::core::JobContext& j) {
                return run_on_session(run.session, registry, pid, req, run.external_code, j, true);
            },
            policy);
    });
}

std::vector<std::pair<std::shared_ptr<st::engine::IProcedure>, st::engine::ProcedureRequest>>
AppService::external_code_in(const ScriptRun& run) const {
    std::vector<std::pair<std::shared_ptr<st::engine::IProcedure>, st::engine::ProcedureRequest>> out;
    for (std::size_t i = run.base_analyses; i < run.session.analyses.size(); ++i) {
        const auto& a = run.session.analyses[i];
        auto proc = registry_.find(a.procedure_id);
        st::engine::ProcedureRequest req;
        req.options = a.options;
        if (proc && !ExternalCodeRules::code_of(*proc, req).empty()) out.emplace_back(proc, std::move(req));
    }
    return out;
}

st::core::Result<void> AppService::commit_script(ScriptRun& run) {
    return guarded(st::core::ErrorCode::ScriptError, [&]() -> st::core::Result<void> {
        for (std::size_t i = run.base_runs; i < run.session.run_log.size(); ++i) {
            const auto& r = run.session.run_log[i];
            session_.append_run(r.procedure_id, r.success, r.message, r.elapsed_ms);
        }
        if (!run.result) return {};

        std::vector<SheetDelta> deltas;
        for (std::size_t i = 0; i < st::model::DataBook::kMaxSheets; ++i) {
            if (auto d = SheetDelta::between(i, session_.databook.sheet(i),
                                             run.session.databook.sheet(i))) {
                deltas.push_back(std::move(*d));
            }
        }
        if (!deltas.empty()) {
            auto ex = session_.execute(
                std::make_unique<SheetsCommand>(session_, "Run Script", std::move(deltas)));
            if (!ex) return ex;
        }
        session_.databook.set_active_sheet(run.session.databook.active_sheet_index());
        session_.preferences = run.session.preferences;
        for (std::size_t i = run.base_analyses; i < run.session.analyses.size(); ++i) {
            auto inst = run.session.analyses[i];
            inst.id = st::model::kNullObjectId;
            // The commit gave the sheets new revisions. Results from the script's final
            // data are current; those a later step of the script outdated stay behind.
            for (auto& d : inst.dependencies) {
                if (d.object_id < 1 || d.object_id > st::model::DataBook::kMaxSheets) continue;
                const auto sheet = static_cast<std::size_t>(d.object_id - 1);
                const auto now = session_.databook.sheet(sheet).rev;
                if (d.rev == run.session.databook.sheet(sheet).rev) d.rev = now;
                else if (d.rev >= now && now > 0) d.rev = now - 1;
            }
            run.session.analyses[i].id = session_.add_analysis(std::move(inst));
        }
        modified_ = true;
        return {};
    });
}

std::string AppService::serialize_xml(bool include_globals, bool include_profile) const {
    return st::xmlscript::serialize_session_to_xml(session_, include_globals, include_profile);
}

st::core::Result<void> AppService::export_html(const st::engine::ProcedureOutput& output,
                                               const std::filesystem::path& path,
                                               const std::string& title) const {
    return guarded(st::core::ErrorCode::IoError, [&]() -> st::core::Result<void> {
        return st::io::write_output_html(output, path, title);
    });
}

std::string AppService::export_html_string(const st::engine::ProcedureOutput& output,
                                           const std::string& title) const {
    return st::io::export_output_html(output, title);
}

std::string AppService::export_session_html_string(
    const std::vector<st::engine::ProcedureOutput>& outputs,
    const std::string& session_name) const {
    return st::io::export_session_html(outputs, session_name);
}

}  // namespace st::app
