#pragma once
// Helpers shared by the tests that compare proc_forecast_life with other programs.
#include "st/proc/forecast_life.hpp"
#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace fl_test {

using namespace st::engine;
using namespace st::model;
using nlohmann::json;
using Inputs = std::map<std::string, std::string>;

inline st::core::Result<ProcedureOutput> try_run(const std::string& id, const DataBook& db, const Inputs& inputs, const json& options = json::object(),
                                                 const std::vector<std::string>& outputs = {}, bool cancel = false) {
    static const auto reg = [] {
        ProcedureRegistry r;
        st::proc::register_forecast_life_procedures(r);
        return r;
    }();
    ProcedureRequest req;
    for (const auto& [k, v] : inputs) req.inputs[k] = v;
    req.options = options;
    req.enabled_outputs = outputs;
    st::core::JobContext job;
    if (cancel) job.request_cancel();
    const auto proc = reg.find(id);
    REQUIRE(proc != nullptr);
    return execute_procedure(*proc, db, req, job);
}

inline ProcedureOutput run(const std::string& id, const DataBook& db, const Inputs& inputs, const json& options = json::object(),
                           const std::vector<std::string>& outputs = {}) {
    auto res = try_run(id, db, inputs, options, outputs);
    INFO(id << " " << options.dump() << ": " << (res ? std::string("ok") : res.error().message));
    REQUIRE(res.has_value());
    return std::move(*res);
}

inline std::string failure(const std::string& id, const DataBook& db, const Inputs& inputs, const json& options = json::object()) {
    const auto res = try_run(id, db, inputs, options);
    INFO(id << " " << options.dump());
    REQUIRE_FALSE(res.has_value());
    return res.error().message;
}

inline double num(const CellValue& c) {
    if (const auto* v = std::get_if<double>(&c)) return *v;
    if (const auto* i = std::get_if<int64_t>(&c)) return static_cast<double>(*i);
    return std::nan("");
}

inline size_t header_index(const TableOutput& t, const std::string& header) {
    const auto h = std::find(t.headers.begin(), t.headers.end(), header);
    INFO(t.key << " / " << header);
    REQUIRE(h != t.headers.end());
    return static_cast<size_t>(h - t.headers.begin());
}

inline const TableOutput& table(const ProcedureOutput& out, const std::string& key) {
    const auto* t = out.find_table(key);
    INFO("table " << key);
    REQUIRE(t != nullptr);
    return *t;
}

inline double cell(const ProcedureOutput& out, const std::string& key, size_t row, const std::string& header) {
    const auto& t = table(out, key);
    REQUIRE(row < t.rows.size());
    return num(t.rows[row][header_index(t, header)]);
}

// In the row whose first cell is `name`
inline double cell(const ProcedureOutput& out, const std::string& key, const std::string& name, const std::string& header) {
    const auto& t = table(out, key);
    const size_t h = header_index(t, header);
    for (const auto& row : t.rows) {
        const auto* s = std::get_if<std::string>(&row[0]);
        if (s && *s == name) return num(row[h]);
    }
    INFO(key << " / " << name);
    FAIL("row not found");
    return std::nan("");
}

inline std::string notes(const ProcedureOutput& out, const std::string& key) {
    std::string all;
    for (const auto& f : table(out, key).footnotes) all += f + "\n";
    return all;
}

inline const std::vector<double>& saved(const ProcedureOutput& out, const std::string& key) {
    for (const auto& s : out.saveable_columns) {
        if (s.key == key) return s.column.numeric;
    }
    FAIL("saved column not found: " << key);
    static const std::vector<double> none;
    return none;
}

}  // namespace fl_test
