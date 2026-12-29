#pragma once
// =============================================================================
//  describe_edftables.hpp — P-values of tests based on the empirical
//  distribution function, from published tables of critical values
// =============================================================================

#include "st/engine/output.hpp"

#include <optional>
#include <string>
#include <vector>

namespace st::proc::detail {

enum class EdfTest { DPlus, DMinus, D, V, W2, U2, A2 };

struct EdfPValue {
    double modified{0.0};       // the statistic in the form that is compared with the table
    st::engine::CellValue p;    // ">=0.10", "<0.10", "<0.05", "<0.01" or an approximate P-value
};

// Table for a completely specified distribution. It applies to every continuous distribution, and is conservative when
// parameters were estimated.
[[nodiscard]] EdfPValue general_edf_pvalue(EdfTest test, double value, double n);

// Table for the distribution with the given key, whose parameters were estimated by maximum likelihood from a complete
// sample. estimated: number of parameters estimated. Empty when no table was found for the case.
[[nodiscard]] std::optional<EdfPValue> specific_edf_pvalue(const std::string& key, const std::vector<double>& params, int estimated,
                                                           EdfTest test, double value, double n);

}  // namespace st::proc::detail
