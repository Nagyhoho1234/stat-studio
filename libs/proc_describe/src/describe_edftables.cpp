#include "describe_edftables.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace st::proc::detail {

namespace {

// Sources of the critical values (upper tail points at 10%, 5% and 1%):
//  [1] M. A. Stephens, "EDF Statistics for Goodness-of-Fit: Part I", Technical Report No. 186, Stanford University, 1972
//      (DTIC AD0737653), Table A: case 0, normal, exponential.
//  [2] M. A. Stephens, "Goodness-of-Fit for the Extreme Value Distribution", Technical Report No. 7, Stanford University,
//      1977 (DTIC ADA044900), Table 1.
//  [3] M. Chandra, N. D. Singpurwalla and M. A. Stephens, "Goodness of Fit Tests for the Weibull and the Extreme Value
//      Distribution with Estimated Parameters", 1981 (DTIC ADA096981), Table 4.0, case 3.
//  [4] M. A. Stephens, "EDF Tests of Fit for the Logistic Distribution", Technical Report No. 36, Stanford University, 1979
//      (DTIC ADA076561), Tables 1 and 2, case 3.
//  [5] M. A. Stephens, "The Anderson-Darling Statistic", Technical Report No. 39, Stanford University, 1979 (DTIC ADA079807).
//  [6] Table for the 3-parameter Weibull distribution of Lockhart and Stephens (1994) as reproduced in SciPy 1.16,
//      scipy/stats/_morestats.py (BSD-3-Clause).
//  [7] P-value formula of D'Agostino and Stephens (1986) as used by statsmodels 0.14, normal_ad (BSD-3-Clause).
// The reports [1] to [5] are approved for public release with unlimited distribution.
using Points = std::array<double, 3>;

st::engine::CellValue category(double v, const Points& c) {
    if (!std::isfinite(v)) return std::string("<0.01");
    return std::string(v >= c[2] ? "<0.01" : v >= c[1] ? "<0.05" : v >= c[0] ? "<0.10" : ">=0.10");
}

EdfPValue compare(double modified, const Points& c) { return {modified, category(modified, c)}; }

// Points for sample sizes 5 (or 10), ..., 50 and infinity; they are close to linear in 1 / n.
struct Row {
    double n;  // 0 = infinity
    Points c;
};

std::optional<EdfPValue> by_sample_size(double value, double n, const std::vector<Row>& rows) {
    if (n < rows.front().n) return std::nullopt;
    const double v = std::sqrt(n) * value;
    for (std::size_t i = 1; i < rows.size(); ++i) {
        const auto& a = rows[i - 1];
        const auto& b = rows[i];
        if (b.n > 0.0 && n > b.n) continue;
        const double ia = 1.0 / a.n, ib = b.n > 0.0 ? 1.0 / b.n : 0.0, w = (ia - 1.0 / n) / (ia - ib);
        Points c{};
        for (std::size_t k = 0; k < c.size(); ++k) c[k] = a.c[k] + w * (b.c[k] - a.c[k]);
        return compare(v, c);
    }
    return std::nullopt;
}

double normal_ad_pvalue(double a) {  // [7]
    if (a < 0.2) return 1.0 - std::exp(-13.436 + 101.14 * a - 223.73 * a * a);
    if (a < 0.34) return 1.0 - std::exp(-8.318 + 42.796 * a - 59.938 * a * a);
    if (a < 0.6) return std::exp(0.9177 - 4.279 * a - 1.38 * a * a);
    if (a <= 13.0) return std::exp(1.2937 - 5.709 * a + 0.0186 * a * a);
    return 0.0;
}

std::optional<EdfPValue> normal_case(EdfTest test, double v, double n, bool formula) {
    const double r = std::sqrt(n);
    switch (test) {
        case EdfTest::D: return compare(v * (r - 0.01 + 0.85 / r), {0.819, 0.895, 1.035});
        case EdfTest::V: return compare(v * (r + 0.05 + 0.82 / r), {1.386, 1.489, 1.693});
        case EdfTest::W2: return compare(v * (1.0 + 0.5 / n), {0.104, 0.126, 0.178});
        case EdfTest::U2: return compare(v * (1.0 + 0.5 / n), {0.096, 0.116, 0.163});
        case EdfTest::A2: {
            const double a = v * (1.0 + 0.75 / n + 2.25 / (n * n));  // [5]
            if (!formula) return compare(a, {0.631, 0.752, 1.035});
            return EdfPValue{a, std::isfinite(a) ? normal_ad_pvalue(a) : 0.0};
        }
        default: return std::nullopt;
    }
}

std::optional<EdfPValue> exponential_case(EdfTest test, double v, double n) {
    const double r = std::sqrt(n);
    switch (test) {
        case EdfTest::D: return compare((v - 0.2 / n) * (r + 0.26 + 0.5 / r), {0.990, 1.094, 1.308});
        case EdfTest::V: return compare((v - 0.2 / n) * (r + 0.24 + 0.35 / r), {1.527, 1.655, 1.910});
        case EdfTest::W2: return compare(v * (1.0 + 0.16 / n), {0.177, 0.224, 0.337});
        case EdfTest::U2: return compare(v * (1.0 + 0.16 / n), {0.130, 0.161, 0.230});
        case EdfTest::A2: return compare(v * (1.0 + 0.3 / n), {1.062, 1.321, 1.959});  // [5]
        default: return std::nullopt;
    }
}

// Largest extreme value distribution. For the smallest extreme value, D+ and D- change places.
std::optional<EdfPValue> extreme_value_case(EdfTest test, double v, double n) {
    static const std::vector<Row> d_plus = {{10, {0.685, 0.755, 0.897}}, {20, {0.710, 0.780, 0.926}}, {50, {0.727, 0.796, 0.940}}, {0, {0.732, 0.808, 0.951}}};
    static const std::vector<Row> d_minus = {{10, {0.700, 0.766, 0.892}}, {20, {0.715, 0.785, 0.926}}, {50, {0.724, 0.796, 0.944}}, {0, {0.73, 0.81, 0.96}}};
    static const std::vector<Row> d = {{10, {0.760, 0.819, 0.944}}, {20, {0.779, 0.843, 0.973}}, {50, {0.790, 0.856, 0.988}}, {0, {0.797, 0.868, 1.001}}};
    static const std::vector<Row> kuiper = {{10, {1.287, 1.381, 1.535}}, {20, {1.323, 1.428, 1.600}}, {50, {1.344, 1.453, 1.639}}, {0, {1.360, 1.471, 1.664}}};
    const double scale = 1.0 + 0.2 / std::sqrt(n);
    switch (test) {
        case EdfTest::DPlus: return by_sample_size(v, n, d_plus);
        case EdfTest::DMinus: return by_sample_size(v, n, d_minus);
        case EdfTest::D: return by_sample_size(v, n, d);
        case EdfTest::V: return by_sample_size(v, n, kuiper);
        case EdfTest::W2: return compare(v * scale, {0.102, 0.124, 0.175});  // [2]
        case EdfTest::U2: return compare(v * scale, {0.097, 0.117, 0.165});
        case EdfTest::A2: return compare(v * scale, {0.637, 0.757, 1.038});
    }
    return std::nullopt;
}

std::optional<EdfPValue> logistic_case(EdfTest test, double v, double n) {
    static const std::vector<Row> d_one = {{5, {0.603, 0.650, 0.735}}, {10, {0.636, 0.687, 0.789}}, {20, {0.653, 0.705, 0.816}}, {50, {0.663, 0.716, 0.832}}, {0, {0.669, 0.723, 0.842}}};
    static const std::vector<Row> d = {{5, {0.643, 0.679, 0.751}}, {10, {0.679, 0.730, 0.823}}, {20, {0.698, 0.755, 0.854}}, {50, {0.708, 0.770, 0.873}}, {0, {0.715, 0.780, 0.886}}};
    static const std::vector<Row> kuiper = {{5, {1.170, 1.246, 1.373}}, {10, {1.230, 1.311, 1.466}}, {20, {1.260, 1.344, 1.514}}, {50, {1.277, 1.364, 1.542}}, {0, {1.289, 1.376, 1.560}}};
    switch (test) {
        case EdfTest::DPlus:
        case EdfTest::DMinus: return by_sample_size(v, n, d_one);
        case EdfTest::D: return by_sample_size(v, n, d);
        case EdfTest::V: return by_sample_size(v, n, kuiper);
        case EdfTest::W2:
        case EdfTest::U2: return compare((n * v - 0.08) / (n - 1.0), {0.081, 0.098, 0.136});  // the two statistics coincide in this case
        case EdfTest::A2: return compare(v * (1.0 + 0.25 / n), {0.563, 0.660, 0.906});
    }
    return std::nullopt;
}

// [6]: rows for 1 / shape = 0, 0.05, ..., 0.5; larger values use the last row.
EdfPValue weibull3_a2(double v, double n, double shape) {
    static constexpr std::array<Points, 11> table = {{{0.522, 0.617, 0.836}, {0.527, 0.623, 0.845}, {0.534, 0.631, 0.856}, {0.541, 0.640, 0.869},
                                                      {0.549, 0.650, 0.885}, {0.559, 0.662, 0.902}, {0.570, 0.676, 0.923}, {0.583, 0.692, 0.947},
                                                      {0.598, 0.711, 0.974}, {0.615, 0.732, 1.006}, {0.636, 0.757, 1.043}}};
    const double at = std::clamp(20.0 / shape, 0.0, 10.0);
    const auto i = std::min<std::size_t>(9, static_cast<std::size_t>(at));
    Points c{};
    for (std::size_t k = 0; k < c.size(); ++k) c[k] = table[i][k] + (at - static_cast<double>(i)) * (table[i + 1][k] - table[i][k]);
    return compare(v * (1.0 + 0.2 / std::sqrt(n)), c);
}

}  // namespace

EdfPValue general_edf_pvalue(EdfTest test, double v, double n) {  // [1], Table 0
    const double r = std::sqrt(n);
    switch (test) {
        case EdfTest::DPlus:
        case EdfTest::DMinus: return compare(v * (r + 0.12 + 0.11 / r), {1.073, 1.224, 1.518});
        case EdfTest::D: return compare(v * (r + 0.12 + 0.11 / r), {1.224, 1.358, 1.628});
        case EdfTest::V: return compare(v * (r + 0.155 + 0.24 / r), {1.620, 1.747, 2.001});
        case EdfTest::W2: return compare((v - 0.4 / n + 0.6 / (n * n)) * (1.0 + 1.0 / n), {0.347, 0.461, 0.743});
        case EdfTest::U2: return compare((v - 0.1 / n + 0.1 / (n * n)) * (1.0 + 0.8 / n), {0.152, 0.187, 0.267});
        default: return compare(v, {1.933, 2.492, 3.857});
    }
}

std::optional<EdfPValue> specific_edf_pvalue(const std::string& key, const std::vector<double>& params, int estimated, EdfTest test,
                                             double value, double n) {
    if (n < 5.0) return std::nullopt;
    if (key == "Normal" || key == "Lognormal") return normal_case(test, value, n, key == "Normal");
    // The logarithm of a Pareto variable and the square of a Rayleigh variable are exponential.
    if (key == "Exponential" || ((key == "Pareto" || key == "Rayleigh") && estimated == 1)) return exponential_case(test, value, n);
    if (key == "ExtremeValue") return extreme_value_case(test, value, n);
    if (key == "SmallestExtremeValue" || key == "Weibull") {
        const EdfTest mirrored = test == EdfTest::DPlus ? EdfTest::DMinus : test == EdfTest::DMinus ? EdfTest::DPlus : test;
        return extreme_value_case(mirrored, value, n);
    }
    if (key == "Logistic" || key == "Loglogistic") return logistic_case(test, value, n);
    if (key == "Weibull3" && estimated == 3 && test == EdfTest::A2) return weibull3_a2(value, n, params[0]);
    return std::nullopt;
}

}  // namespace st::proc::detail
