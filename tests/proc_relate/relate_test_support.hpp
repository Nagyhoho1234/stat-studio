// Shared helpers for the Relate tests.
#pragma once

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "st/core/job.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"
#include "st/proc/relate.hpp"

#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace relate_test {

using Catch::Approx;
using st::engine::ProcedureOutput;
using st::engine::ProcedureRequest;
using st::model::Column;
using st::model::DataBook;
using Result = st::core::Result<ProcedureOutput>;
using Options = nlohmann::json;
using Vec = std::vector<double>;

inline constexpr double kMissing = std::numeric_limits<double>::quiet_NaN();
inline constexpr double kInf = std::numeric_limits<double>::infinity();

inline DataBook sheet(std::vector<std::pair<std::string, Vec>> numeric,
                      std::vector<std::pair<std::string, std::vector<std::string>>> text = {}) {
    DataBook db;
    for (auto& [name, values] : numeric) db.active_sheet().add_column(Column::make_numeric(name, std::move(values)));
    for (auto& [name, values] : text) db.active_sheet().add_column(Column::make_text(name, std::move(values)));
    return db;
}

// Runs a procedure the way the application does.
inline Result run(const std::string& id, const DataBook& db, const std::map<std::string, std::string>& inputs,
                  const Options& options = Options::object()) {
    static const st::engine::ProcedureRegistry registry = [] {
        st::engine::ProcedureRegistry r;
        st::proc::register_relate_procedures(r);
        return r;
    }();
    ProcedureRequest request;
    request.inputs = inputs;
    request.options = options;
    st::core::JobContext job;
    const auto procedure = registry.find(id);
    REQUIRE(procedure != nullptr);
    return st::engine::execute_procedure(*procedure, db, request, job);
}

inline ProcedureOutput run_ok(const std::string& id, const DataBook& db, const std::map<std::string, std::string>& inputs,
                              const Options& options = Options::object()) {
    Result r = run(id, db, inputs, options);
    INFO(id << ": " << (r.has_value() ? std::string() : r.error().message));
    REQUIRE(r.has_value());
    return std::move(r).value();
}

// The error message; fails the test when the run succeeds.
inline std::string error_of(const std::string& id, const DataBook& db, const std::map<std::string, std::string>& inputs,
                            const Options& options = Options::object()) {
    const Result r = run(id, db, inputs, options);
    INFO(id << " should have failed");
    REQUIRE_FALSE(r.has_value());
    return r.error().message;
}

inline bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

inline bool warns(const ProcedureOutput& out, const std::string& part) {
    for (const auto& w : out.warnings) {
        if (contains(w, part)) return true;
    }
    return false;
}

inline double number(const st::engine::CellValue& c) {
    if (const auto* d = std::get_if<double>(&c)) return *d;
    if (const auto* i = std::get_if<std::int64_t>(&c)) return static_cast<double>(*i);
    return kMissing;
}

inline std::string text(const st::engine::CellValue& c) {
    const auto* s = std::get_if<std::string>(&c);
    return s ? *s : std::string();
}

// Numeric cell in the row whose first cell is `row`, or the n-th row, and the named column.
inline double cell(const ProcedureOutput& out, const std::string& table, const std::string& row, const std::string& column) {
    const auto* t = out.find_table(table);
    INFO("table " << table << ", row " << row << ", column " << column);
    REQUIRE(t != nullptr);
    for (size_t c = 0; c < t->headers.size(); ++c) {
        if (t->headers[c] != column) continue;
        for (const auto& r : t->rows) {
            if (text(r[0]) == row) return number(r[c]);
        }
    }
    FAIL("cell not found");
    return kMissing;
}

inline double cell(const ProcedureOutput& out, const std::string& table, size_t row, const std::string& column) {
    const auto* t = out.find_table(table);
    INFO("table " << table << ", row " << row << ", column " << column);
    REQUIRE(t != nullptr);
    REQUIRE(row < t->rows.size());
    for (size_t c = 0; c < t->headers.size(); ++c) {
        if (t->headers[c] == column) return number(t->rows[row][c]);
    }
    FAIL("column not found");
    return kMissing;
}

inline Vec scaled(Vec v, double factor, double shift = 0.0) {
    for (double& x : v) x = x * factor + shift;
    return v;
}

inline Approx near(double expected, double relative = 1e-6) { return Approx(expected).epsilon(relative).margin(0.0); }

}  // namespace relate_test
