#pragma once
// =============================================================================
//  describe_gofpane.hpp — goodness-of-fit pane shared by DISTFIT and CENSORED
// =============================================================================

#include "describe_censfit.hpp"
#include "describe_gof.hpp"

#include <string>
#include <vector>

namespace st::proc::detail {

enum class CensorType { Random, TypeI, TypeII };

struct GofValues {
    EdfStatistics s;
    double n{0.0};  // sample size used in the statistics
};

// Common value of all censored observations on one side; NaN when they differ, infinite when there are none.
[[nodiscard]] double censoring_value(const std::vector<CensoredObs>& obs, bool right);

[[nodiscard]] GofValues gof_values(const std::vector<CensoredObs>& obs, const DistFunctions& f, CensorType type);

// Chi-squared test with the given number of equiprobable classes, merged where they coincide (discrete
// distributions) or where censoring hides the class of an observation.
[[nodiscard]] Chi2Gof censored_chi2(const std::vector<CensoredObs>& obs, const DistributionFit& fit, double classes);

// Pane "goodness_of_fit". Reads the options gof_simulations and seed; keys name the fits for the simulation.
// first_settings: those of the first fit when it was made with others.
[[nodiscard]] st::core::Result<bool> add_goodness_of_fit(st::engine::ProcedureOutput& out, const st::engine::ProcedureRequest& request,
                                                         const std::vector<CensoredObs>& obs, const std::string& name,
                                                         const std::vector<DistributionFit>& fits, const std::vector<std::string>& keys,
                                                         const CensFitSettings& settings, CensorType type,
                                                         const st::core::JobContext& job, const CensFitSettings* first_settings = nullptr);

}  // namespace st::proc::detail
