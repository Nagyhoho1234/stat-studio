#pragma once
// =============================================================================
//  value.hpp - runtime value and broadcasting helpers of the expression engine
//  (internal to st_expr)
// =============================================================================

#include "st/core/types.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace st::expr::detail {

inline constexpr std::size_t kMaxGeneratedRows = 1'000'000;

[[nodiscard]] constexpr double qnan() noexcept {
    return std::numeric_limits<double>::quiet_NaN();
}

[[nodiscard]] inline bool is_missing(double v) noexcept {
    return st::core::is_nodata(v);
}

[[nodiscard]] inline double normalize_num(double v) noexcept {
    return st::core::is_nodata(v) ? qnan() : v;
}

[[nodiscard]] inline double sanitize_finite(double v) noexcept {
    return (st::core::is_nodata(v) || !std::isfinite(v)) ? qnan() : v;
}

[[nodiscard]] inline std::string to_upper_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] inline st::core::Error parse_err(std::string msg) {
    return st::core::make_error(st::core::ErrorCode::ParseError, std::move(msg));
}

[[nodiscard]] inline st::core::Error arg_err(std::string msg) {
    return st::core::make_error(st::core::ErrorCode::InvalidArgument, std::move(msg));
}

// =============================================================================
//  Runtime Value (scalar or vector, numeric or text)
// =============================================================================

struct Value {
    enum class Kind : uint8_t { Numeric, Text };

    Kind kind{Kind::Numeric};
    bool is_scalar{true};
    std::vector<double> num;
    std::vector<std::string> text;
    bool is_datetime{false};  // numeric values are epoch seconds from a DateTime column

    [[nodiscard]] std::size_t size() const noexcept {
        return kind == Kind::Numeric ? num.size() : text.size();
    }

    static Value make_scalar_num(double v) {
        Value out;
        out.kind = Kind::Numeric;
        out.is_scalar = true;
        out.num = {normalize_num(v)};
        return out;
    }

    static Value make_vec_num(std::vector<double> vals) {
        Value out;
        out.kind = Kind::Numeric;
        out.is_scalar = false;
        for (double& v : vals) {
            if (v == st::core::kNoDataValue) v = qnan();
        }
        out.num = std::move(vals);
        return out;
    }

    static Value make_scalar_text(std::string s) {
        Value out;
        out.kind = Kind::Text;
        out.is_scalar = true;
        out.text = {std::move(s)};
        return out;
    }

    static Value make_vec_text(std::vector<std::string> vals) {
        Value out;
        out.kind = Kind::Text;
        out.is_scalar = false;
        out.text = std::move(vals);
        return out;
    }

    [[nodiscard]] double num_at(std::size_t i) const noexcept {
        if (num.empty()) return qnan();
        return is_scalar ? num[0] : num[i];
    }

    [[nodiscard]] const std::string& text_at(std::size_t i) const noexcept {
        return is_scalar ? text[0] : text[i];
    }
};

// Compute broadcast output length and whether result is scalar.
[[nodiscard]] inline st::core::Result<std::pair<std::size_t, bool>> broadcast_shape(
    const Value& a, const Value& b, std::string_view op_name) {
    if (a.is_scalar && b.is_scalar) {
        return std::pair<std::size_t, bool>{1, true};
    }
    if (a.is_scalar) {
        return std::pair<std::size_t, bool>{b.size(), false};
    }
    if (b.is_scalar) {
        return std::pair<std::size_t, bool>{a.size(), false};
    }
    if (a.size() != b.size()) {
        return arg_err("Vector length mismatch for '" + std::string(op_name) + "': " +
                       std::to_string(a.size()) + " vs " + std::to_string(b.size()));
    }
    return std::pair<std::size_t, bool>{a.size(), false};
}

[[nodiscard]] inline st::core::Result<std::pair<std::size_t, bool>> broadcast_shape_many(
    const std::vector<Value>& args, std::string_view op_name) {
    bool all_scalar = true;
    std::size_t vec_len = 0;
    for (const auto& a : args) {
        if (!a.is_scalar) {
            if (all_scalar) {
                all_scalar = false;
                vec_len = a.size();
            } else if (a.size() != vec_len) {
                return arg_err("Vector length mismatch in " + std::string(op_name) + ": " +
                               std::to_string(vec_len) + " vs " + std::to_string(a.size()));
            }
        }
    }
    return std::pair<std::size_t, bool>{all_scalar ? 1 : vec_len, all_scalar};
}

[[nodiscard]] inline st::core::Result<double> require_scalar_num(const Value& v, std::string_view desc) {
    if (v.kind != Value::Kind::Numeric) {
        return arg_err(std::string(desc) + " must be numeric");
    }
    if (!v.is_scalar && v.size() != 1) {
        return arg_err(std::string(desc) + " must be a scalar value");
    }
    if (v.num.empty()) {
        return arg_err(std::string(desc) + " is empty");
    }
    return v.num[0];
}

[[nodiscard]] inline st::core::Result<std::size_t> require_nonneg_int(const Value& v, std::string_view desc) {
    auto s = require_scalar_num(v, desc);
    if (!s) return s.error();
    if (!st::core::is_finite_data(*s)) {
        return arg_err(std::string(desc) + " must be finite");
    }
    if (*s < 0.0) {
        return arg_err(std::string(desc) + " must be non-negative");
    }
    if (*s > static_cast<double>(kMaxGeneratedRows)) {
        return arg_err(std::string(desc) + " exceeds maximum allowed size");
    }
    return static_cast<std::size_t>(std::llround(*s));
}

template <typename Fn>
[[nodiscard]] st::core::Result<Value> apply_unary_num(const Value& a, std::string_view name, Fn&& fn) {
    if (a.kind != Value::Kind::Numeric) {
        return arg_err("Function " + std::string(name) + " requires a numeric argument");
    }
    if (a.is_scalar) {
        const double x = a.num.empty() ? qnan() : a.num[0];
        return Value::make_scalar_num(is_missing(x) ? qnan() : sanitize_finite(fn(x)));
    }
    std::vector<double> out(a.size(), qnan());
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = a.num[i];
        if (!is_missing(x)) {
            out[i] = sanitize_finite(fn(x));
        }
    }
    return Value::make_vec_num(std::move(out));
}

template <typename Fn>
[[nodiscard]] st::core::Result<Value> apply_binary_num(
    const Value& a, const Value& b, std::string_view name, Fn&& fn) {
    if (a.kind != Value::Kind::Numeric || b.kind != Value::Kind::Numeric) {
        return arg_err("Operator/function '" + std::string(name) + "' requires numeric operands");
    }
    auto shape = broadcast_shape(a, b, name);
    if (!shape) return shape.error();
    const auto [len, is_sc] = *shape;
    if (is_sc) {
        const double av = a.num_at(0);
        const double bv = b.num_at(0);
        const double r = (is_missing(av) || is_missing(bv)) ? qnan() : sanitize_finite(fn(av, bv));
        return Value::make_scalar_num(r);
    }
    std::vector<double> out(len, qnan());
    for (std::size_t i = 0; i < len; ++i) {
        const double av = a.num_at(i);
        const double bv = b.num_at(i);
        if (!is_missing(av) && !is_missing(bv)) {
            out[i] = sanitize_finite(fn(av, bv));
        }
    }
    return Value::make_vec_num(std::move(out));
}

[[nodiscard]] inline st::core::Result<void> check_argc(
    std::string_view fn, const std::vector<Value>& args, std::size_t min_c, std::size_t max_c) {
    if (args.size() < min_c || args.size() > max_c) {
        if (min_c == max_c) {
            return arg_err("Function " + std::string(fn) + " expects " +
                           std::to_string(min_c) + " argument(s), got " +
                           std::to_string(args.size()));
        }
        return arg_err("Function " + std::string(fn) + " expects " +
                       std::to_string(min_c) + " to " + std::to_string(max_c) +
                       " argument(s), got " + std::to_string(args.size()));
    }
    return {};
}

[[nodiscard]] inline std::vector<double> finite_of(const Value& v) {
    std::vector<double> out;
    out.reserve(v.num.size());
    for (double x : v.num) {
        if (st::core::is_finite_data(x)) out.push_back(x);
    }
    return out;
}

// Percentile as the Statgraphics documentation defines it: with n sorted values and fraction q, take
// x(floor(1 + nq)), or the average of x(nq) and x(nq + 1) when nq is an integer.
[[nodiscard]] double percentile_of_sorted(const std::vector<double>& sorted, double q);

// Generators for the random functions of one expression.
class RandomSource {
public:
    RandomSource(std::uint64_t preference_seed, std::string_view expr);

    // Seeded by the function's own seed argument, else derived from the preference seed, else
    // from system entropy. With a preference seed every call in the expression and every
    // different expression gets its own stream; RNORMAL(9,0,1) - RNORMAL(9,0,1) is not 0.
    [[nodiscard]] std::mt19937_64 next(std::optional<double> seed);

private:
    std::uint64_t base_{0};  // 0 = system entropy
    std::uint64_t calls_{0};
};

[[nodiscard]] st::core::Result<std::optional<double>> optional_seed(
    const std::vector<Value>& args, std::size_t index, std::string_view fn);

// Functions of "STATGRAPHICS Operators.md" that need no evaluation context.
// Returns nullopt when the (upper-case) name is not one of them.
[[nodiscard]] std::optional<st::core::Result<Value>> call_spec_function(
    const std::string& fn, const std::vector<Value>& args, RandomSource& random);

}  // namespace st::expr::detail
