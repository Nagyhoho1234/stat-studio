#pragma once
// =============================================================================
//  st/expr/evaluator.hpp — Statgraphics-compatible expression & select engine
// =============================================================================

#include "st/core/types.hpp"
#include "st/model/column.hpp"
#include "st/model/datasheet.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace st::expr {

struct EvalResult {
    st::model::Column column;
    bool is_scalar{false};
    double scalar_value{std::numeric_limits<double>::quiet_NaN()};
    std::string scalar_text;

    [[nodiscard]] bool is_text() const noexcept {
        return column.type == st::model::ColumnType::Text;
    }

    [[nodiscard]] std::size_t size() const noexcept {
        return column.size();
    }
};

// Evaluate an expression against a DataBook.
// When target_rows > 0 and the expression produces a scalar, column is broadcast
// to target_rows elements while is_scalar remains true.
// random_seed is SystemPreferences::random_seed: 0 draws new random numbers each time;
// otherwise RNORMAL(...), RANDOM(k) etc. repeat for the same expression text and seed.
// A seed argument in the expression takes precedence.
[[nodiscard]] st::core::Result<EvalResult> evaluate_expression(
    const st::model::DataBook& databook,
    std::string_view expr,
    std::size_t target_rows = 0,
    std::uint64_t random_seed = 0);

// Evaluate a row-selection (boolean) expression against a DataBook.
// Enables select-only helpers: FIRST(k), LAST(k), RANDOM(k), ROWS(from, to).
// Empty/whitespace select_expr selects all rows (returns vector of true).
[[nodiscard]] st::core::Result<std::vector<bool>> evaluate_select(
    const st::model::DataBook& databook,
    std::string_view select_expr,
    std::size_t row_count,
    std::uint64_t random_seed = 0);

// Return formatted signatures for built-in operators and functions (for UI).
[[nodiscard]] std::vector<std::string> list_builtin_operators();

}  // namespace st::expr
