#pragma once
// Shared helpers for the proc_describe tests.

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/column.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/describe.hpp"

#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace describe_test {

inline constexpr double kMissing = std::numeric_limits<double>::quiet_NaN();

using Inputs = std::map<std::string, std::string>;

inline const st::engine::ProcedureRegistry& registry() {
    static const st::engine::ProcedureRegistry reg = [] {
        st::engine::ProcedureRegistry r;
        st::proc::register_describe_procedures(r);
        return r;
    }();
    return reg;
}

inline st::model::DataBook book(const std::vector<std::pair<std::string, std::vector<double>>>& numeric,
                                const std::vector<std::pair<std::string, std::vector<std::string>>>& text = {}) {
    st::model::DataBook db;
    for (const auto& [name, v] : numeric) db.active_sheet().add_column(st::model::Column::make_numeric(name, v));
    for (const auto& [name, v] : text) db.active_sheet().add_column(st::model::Column::make_text(name, v));
    return db;
}

inline st::core::Result<st::engine::ProcedureOutput> run(const std::string& id, const st::model::DataBook& db,
                                                         const Inputs& inputs,
                                                         const nlohmann::json& options = nlohmann::json::object(),
                                                         const std::vector<std::size_t>& excluded = {}) {
    st::engine::ProcedureRequest req;
    req.inputs = inputs;
    req.options = options;
    req.excluded_rows = excluded;
    st::core::JobContext job;
    return registry().find(id)->run(db, req, job);
}

inline double num(const st::engine::CellValue& v) {
    if (const auto* d = std::get_if<double>(&v)) return *d;
    if (const auto* i = std::get_if<std::int64_t>(&v)) return static_cast<double>(*i);
    return kMissing;
}

inline bool blank(const st::engine::CellValue& v) { return std::holds_alternative<std::monostate>(v); }

// First row whose first cell is the given text.
inline const std::vector<st::engine::CellValue>* row(const st::engine::ProcedureOutput& out, const std::string& table,
                                                     const std::string& label) {
    const auto* t = out.find_table(table);
    if (!t) return nullptr;
    for (const auto& r : t->rows) {
        const auto* s = std::get_if<std::string>(&r.front());
        if (s && *s == label) return &r;
    }
    return nullptr;
}

}  // namespace describe_test
