#pragma once
// =============================================================================
//  compare_tolerance.hpp — how often tolerance limits fall inside specification
//  limits, for the distributions of SAMSIZETOL
// =============================================================================

#include "compare_common.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace st::proc::cmp_detail {

// Factors of normal tolerance limits. Two-sided: Howe. One-sided: exact, k with P(mean + k s >= mu + z sigma) = conf.
double howe_factor(double coverage, double conf, double n);
double one_sided_factor(double z, double conf, double n);

struct ToleranceProblem {
    std::string distribution;
    bool two_sided{true};
    bool lower{true};  // which limits are wanted
    bool upper{true};
    double coverage{0.95};
    double conf{0.95};
    double lsl{-kInf}, usl{kInf};
    double mean{0.0}, sd{1.0};                    // normal, lognormal (of the logarithms), after transformation
    double location{0.0}, scale{1.0}, shape{1.0};
    double threshold{0.0};
    double power{1.0};
};

struct Inclusion {
    double probability{0.0};
    double std_error{0.0};  // 0 when it is computed rather than simulated
};

// Part of the progress bar given to one step of the search
struct ProgressSpan {
    double from{0.0}, to{0.0};
};

// Tolerance limits of one distribution, by the formulas of "Statistical Tolerance Limits (Observations)" with maximum
// likelihood estimates.
class ToleranceModel {
public:
    virtual ~ToleranceModel() = default;
    [[nodiscard]] virtual bool simulated() const { return false; }
    // Probability that the limits from n observations fall inside the specification limits. A simulation may stop
    // early once it is clear on which side of `target` the probability lies (target < 0: never).
    virtual Inclusion inclusion(int n, double target, st::core::JobContext& job, ProgressSpan span = {}) const = 0;
    // Simulated probability that the limits hold the wanted part of the population, for formulas known to fall short of
    // the confidence level in small samples. Negative: not needed.
    virtual Inclusion simulated_confidence(int, st::core::JobContext&, ProgressSpan = {}) const { return {-1.0, 0.0}; }
    // Limits when the estimates equal the true parameters; n = infinity gives the limits of an unlimited sample.
    [[nodiscard]] virtual std::pair<double, double> limits(double n) const = 0;
    [[nodiscard]] virtual double pdf(double x) const = 0;
    [[nodiscard]] virtual double quantile(double p) const = 0;
};

const std::vector<std::string>& tolerance_distributions();  // without "nonparametric" and "normal"
st::core::Result<std::unique_ptr<ToleranceModel>> make_tolerance_model(const ToleranceProblem& p, int trials, std::uint64_t seed);

}  // namespace st::proc::cmp_detail
