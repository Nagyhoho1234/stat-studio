#pragma once
// =============================================================================
//  describe_probdist.hpp — distributions offered by PROBDIST and SAMPDIST
// =============================================================================

#include "st/core/types.hpp"
#include "st/math/distributions.hpp"

#include <array>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace st::proc::detail {

inline constexpr std::size_t kMaxDistParams = 4;

enum class ParamRule {
    None,             // the distribution has no such parameter
    Any,
    Positive,
    NonNegative,
    AboveMinusOne,
    Probability,      // 0 < p < 1
    ZeroInflation,    // 0 <= p < 1
    PositiveInteger,
    CountInteger,     // whole number from 0 to 1e9
    Integer,
    Noncentrality     // 0 to 1e5: the series take too many terms beyond that
};

struct DistParam {
    const char* name{""};
    double default_value{0.0};
    ParamRule rule{ParamRule::None};
};

struct DistInfo {
    const char* key{""};
    const char* label{""};
    bool discrete{false};
    std::array<DistParam, kMaxDistParams> params{};
    std::optional<st::math::DistKind> kind{};  // set when st_math provides the distribution
};

[[nodiscard]] const std::vector<DistInfo>& all_dist_info();
[[nodiscard]] const DistInfo& dist_info(st::math::DistKind kind);

// Finds a distribution by key, label or the aliases of parse_dist_kind. nullptr when unknown.
[[nodiscard]] const DistInfo* find_dist_info(const std::string& name);

// Fills in defaults and checks every parameter; the message names the offending one.
[[nodiscard]] st::core::Result<std::vector<double>> resolve_params(
    const DistInfo& info, const std::array<std::optional<double>, kMaxDistParams>& given);

[[nodiscard]] std::string describe_params(const DistInfo& info, const std::vector<double>& params);

// Functions of one fully specified distribution. They return NaN when a value cannot be computed.
struct DistFunctions {
    std::function<double(double)> pdf;
    std::function<double(double)> cdf;
    std::function<double(double)> sf;        // upper tail, computed without 1 - cdf cancellation
    std::function<double(double)> quantile;  // smallest x with cdf(x) >= p
};

[[nodiscard]] DistFunctions make_dist_functions(const DistInfo& info, const std::vector<double>& params);

}  // namespace st::proc::detail
