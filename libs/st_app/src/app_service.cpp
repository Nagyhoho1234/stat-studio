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
#include <string>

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
                                                std::optional<std::size_t> sheet_index) {
    const std::size_t target = resolve_sheet_index(sheet_index);
    if (target >= st::model::DataBook::kMaxSheets) {
        return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                    "Sheet index out of range (0..25)");
    }
    session_.databook.sheet(target) = std::move(sheet);
    session_.databook.sheet(target).bump_revision();
    session_.databook.set_active_sheet(target);
    session_.mark_sheet_changed(target);
    return {};
}

st::core::Result<void> AppService::load_sample(std::string_view name,
                                               std::optional<std::size_t> sheet_index) {
    auto res = st::io::load_sample_dataset(name);
    if (!res) return res.error();
    return assign_sheet(std::move(*res), sheet_index);
}

st::core::Result<void> AppService::import_csv(const std::filesystem::path& path,
                                              char delimiter,
                                              std::optional<std::size_t> sheet_index) {
    auto res = st::io::read_csv(path, delimiter);
    if (!res) return res.error();
    return assign_sheet(std::move(*res), sheet_index);
}

st::core::Result<void> AppService::export_csv(const std::filesystem::path& path,
                                              char delimiter,
                                              std::optional<std::size_t> sheet_index) const {
    const std::size_t target = resolve_sheet_index(sheet_index);
    return st::io::write_csv(session_.databook.sheet(target), path, delimiter);
}

st::core::Result<void> AppService::import_geoeas(const std::filesystem::path& path,
                                                 std::optional<std::size_t> sheet_index) {
    auto res = st::io::read_geoeas(path);
    if (!res) return res.error();
    return assign_sheet(std::move(*res), sheet_index);
}

st::core::Result<void> AppService::export_geoeas(const std::filesystem::path& path,
                                                 std::string_view title,
                                                 std::optional<std::size_t> sheet_index) const {
    const std::size_t target = resolve_sheet_index(sheet_index);
    return st::io::write_geoeas(session_.databook.sheet(target), path, title);
}

st::core::Result<void> AppService::import_gwcol(const std::filesystem::path& path,
                                                std::optional<std::size_t> sheet_index) {
    auto res = st::gw_bridge::read_gwcol(path);
    if (!res) return res.error();
    return assign_sheet(std::move(*res), sheet_index);
}

st::core::Result<void> AppService::export_gwcol(const std::filesystem::path& path,
                                                std::optional<std::size_t> sheet_index) const {
    const std::size_t target = resolve_sheet_index(sheet_index);
    return st::gw_bridge::write_gwcol(session_.databook.sheet(target), path);
}

st::core::Result<std::size_t> AppService::import_gwproj(const std::filesystem::path& gwproj_dir) {
    auto res = st::gw_bridge::import_gwproj_datasets(gwproj_dir);
    if (!res) return res.error();
    std::size_t loaded = 0;
    const std::size_t base = session_.databook.active_sheet_index();
    for (auto& ds : *res) {
        if (base + loaded >= st::model::DataBook::kMaxSheets) break;
        auto ares = assign_sheet(std::move(ds), base + loaded);
        if (!ares) return ares.error();
        ++loaded;
    }
    if (loaded > 0) {
        session_.databook.set_active_sheet(base);
    }
    return loaded;
}

st::core::Result<void> AppService::export_gwproj(const std::filesystem::path& gwproj_dir,
                                                 const std::string& project_name,
                                                 std::optional<std::size_t> sheet_index) const {
    const std::size_t target = resolve_sheet_index(sheet_index);
    return st::gw_bridge::export_datasheet_to_gwproj(
        session_.databook.sheet(target), gwproj_dir,
        project_name.empty() ? session_.name : project_name);
}

st::core::Result<void> AppService::open_project(const std::filesystem::path& path) {
    auto res = st::io::load_project(path);
    if (!res) return res.error();
    session_ = std::move(*res);
    return {};
}

st::core::Result<void> AppService::save_project(const std::filesystem::path& path) const {
    return st::io::save_project(session_, path);
}

st::core::Result<st::expr::EvalResult> AppService::eval_expression(
    std::string_view expr,
    std::size_t target_rows) const {
    return st::expr::evaluate_expression(session_.databook, expr, target_rows);
}

st::core::Result<std::string> AppService::add_computed_column(
    std::string_view col_name,
    std::string_view expr,
    std::optional<std::size_t> sheet_index) {
    const std::size_t target = resolve_sheet_index(sheet_index);
    auto& sheet = session_.databook.sheet(target);
    const std::size_t n_rows = sheet.row_count();

    auto res = st::expr::evaluate_expression(session_.databook, expr, n_rows);
    if (!res) return res.error();

    st::model::Column col = std::move(res->column);
    col.name = std::string(col_name);
    if (col.name.empty()) {
        col.name = unique_column_name(sheet, "Expr");
    }

    if (auto existing_idx = sheet.column_index(col.name); existing_idx.has_value()) {
        sheet.columns[*existing_idx] = std::move(col);
    } else {
        sheet.add_column(std::move(col));
    }
    sheet.pad_columns_to_max_rows();
    sheet.bump_revision();
    session_.mark_sheet_changed(target);
    return col_name.empty() ? sheet.columns.back().name : std::string(col_name);
}

st::core::Result<st::engine::ProcedureOutput> AppService::run_procedure(
    std::string_view procedure_id,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job,
    bool record_run) {
    st::engine::ProcedureRequest effective = request;

    if (!effective.select_expr.empty()) {
        const std::size_t n_rows = session_.databook.active_sheet().row_count();
        auto mask_res = st::expr::evaluate_select(
            session_.databook, effective.select_expr, n_rows);
        if (!mask_res) {
            if (record_run) {
                session_.append_run(std::string(procedure_id), false,
                                    "Select expression error: " + mask_res.error().message, 0.0);
            }
            return mask_res.error();
        }
        const auto& mask = *mask_res;
        for (std::size_t r = 0; r < mask.size(); ++r) {
            if (!mask[r]) {
                effective.excluded_rows.push_back(r);
            }
        }
        std::sort(effective.excluded_rows.begin(), effective.excluded_rows.end());
        effective.excluded_rows.erase(
            std::unique(effective.excluded_rows.begin(), effective.excluded_rows.end()),
            effective.excluded_rows.end());
    }

    return runner().run(session_, procedure_id, effective, job, record_run);
}

st::core::Result<std::vector<std::string>> AppService::save_columns(
    const st::engine::ProcedureOutput& output,
    const std::map<std::string, std::string>& key_to_colname,
    std::optional<std::size_t> sheet_index) {
    if (output.saveable_columns.empty()) {
        return std::vector<std::string>{};
    }

    const std::size_t target = resolve_sheet_index(sheet_index);
    auto& sheet = session_.databook.sheet(target);
    std::vector<std::string> saved_names;

    for (const auto& item : output.saveable_columns) {
        std::string target_name;
        if (key_to_colname.empty()) {
            target_name = item.column.name.empty() ? item.key : item.column.name;
            target_name = unique_column_name(sheet, target_name);
        } else {
            auto it = key_to_colname.find(item.key);
            if (it == key_to_colname.end()) {
                // Case-insensitive match
                bool found = false;
                for (const auto& [k, v] : key_to_colname) {
                    if (st::model::Datasheet::name_eq(k, item.key)) {
                        target_name = v;
                        found = true;
                        break;
                    }
                }
                if (!found) continue;
            } else {
                target_name = it->second;
            }
            if (target_name.empty()) {
                target_name = unique_column_name(
                    sheet, item.column.name.empty() ? item.key : item.column.name);
            }
        }

        st::model::Column col = item.column;
        col.name = target_name;
        if (auto existing = sheet.column_index(col.name); existing.has_value()) {
            sheet.columns[*existing] = std::move(col);
        } else {
            sheet.add_column(std::move(col));
        }
        saved_names.push_back(target_name);
    }

    if (!saved_names.empty()) {
        sheet.pad_columns_to_max_rows();
        sheet.bump_revision();
        session_.mark_sheet_changed(target);
    }
    return saved_names;
}

st::core::Result<st::xmlscript::ScriptExecutionResult> AppService::run_xml_script(
    std::string_view xml_text,
    st::core::JobContext& job) {
    auto loader = [](const std::string& source) -> st::core::Result<st::model::Datasheet> {
        if (source.empty()) {
            return st::core::make_error(st::core::ErrorCode::InvalidArgument,
                                        "Empty XML data source");
        }
        // Check sample: prefix first
        const std::string lower = to_lower_copy(source);
        constexpr std::string_view kSamplePrefix = "sample:";
        if (lower.rfind(kSamplePrefix, 0) == 0) {
            return st::io::load_sample_dataset(source.substr(kSamplePrefix.size()));
        }
        const std::filesystem::path p(source);
        const std::string ext = to_lower_copy(p.extension().string());
        if (std::filesystem::exists(p)) {
            if (ext == ".dat" || ext == ".gslib" || ext == ".geoeas") {
                return st::io::read_geoeas(p);
            }
            return st::io::read_csv(p);
        }
        // Fallback: try built-in sample dataset by bare name
        auto sample_res = st::io::load_sample_dataset(source);
        if (sample_res) return sample_res;
        return st::core::make_error(st::core::ErrorCode::FileNotFound,
                                    "Data source not found: " + source);
    };

    return st::xmlscript::execute_xml_script(xml_text, session_, registry_, job, loader);
}

std::string AppService::serialize_xml(bool include_globals, bool include_profile) const {
    return st::xmlscript::serialize_session_to_xml(session_, include_globals, include_profile);
}

st::core::Result<void> AppService::export_html(const st::engine::ProcedureOutput& output,
                                               const std::filesystem::path& path,
                                               const std::string& title) const {
    return st::io::write_output_html(output, path, title);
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
