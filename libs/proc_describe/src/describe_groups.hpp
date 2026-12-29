#pragma once
// =============================================================================
//  describe_groups.hpp — tables and plots of groups shared by SUBSET and ROWSTATS
// =============================================================================

#include "describe_helpers.hpp"

#include <string>
#include <utility>
#include <vector>

namespace st::proc::detail {

using LabeledGroups = std::vector<std::pair<std::string, std::vector<double>>>;

[[nodiscard]] std::vector<st::engine::OptionSpec> group_pane_options(const char* default_interval);
[[nodiscard]] std::vector<st::engine::OutputPaneSpec> group_panes();

// Means table with intervals, percentiles table, and plots of the data, means, medians, standard deviations,
// ranges and percentiles by group. An empty group gives blank cells and no points.
[[nodiscard]] st::core::Result<bool> add_group_panes(st::engine::ProcedureOutput& out, const st::engine::ProcedureRequest& request,
                                                     const LabeledGroups& groups, const std::string& group_name,
                                                     const std::string& data_name, const char* default_interval,
                                                     bool percentiles_by_default = true);

}  // namespace st::proc::detail
