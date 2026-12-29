#pragma once
// =============================================================================
//  spc_milstd_tables.hpp — tables of MIL-STD-105E, MIL-STD-414 and MIL-STD-1916
//  Sources are listed in spc_milstd_tables.cpp. A plan that the tables do not
//  contain is reported as an error, never approximated.
// =============================================================================

#include "st/core/types.hpp"

#include <string>
#include <vector>

namespace st::proc::spc::milstd {

enum class Inspection { Tightened, Normal, Reduced };

// ---- MIL-STD-105E -------------------------------------------------------------
enum class PlanKind { Single, Double, Multiple };

struct Stage {
    int n{0};
    int accept{0};  // -1: acceptance is not permitted at this stage
    int reject{0};
};

struct AttributePlan {
    std::string letter_table1;  // code letter from the lot size and inspection level
    std::string letter;         // code letter of the plan used, after following arrows
    PlanKind kind{PlanKind::Single};  // may differ from the request, where the standard says so
    std::vector<Stage> stages;
};

// The 26 preferred AQL values.
[[nodiscard]] const std::vector<double>& aql_values_105();

// level: "S-1".."S-4", "I", "II" or "III".
[[nodiscard]] st::core::Result<AttributePlan> plan_105e(double lot_size, const std::string& level, double aql,
                                                        Inspection inspection, PlanKind kind);

// ---- MIL-STD-414 (1957) -------------------------------------------------------
struct VariablesPlan {
    std::string letter_table;
    std::string letter;
    double aql{0.0};  // value of the AQL column used (Table A-1)
    int n{0};
    double k{0.0};  // acceptability constant
    double m{0.0};  // maximum allowable percent nonconforming
};

// level: "I".."V".
[[nodiscard]] st::core::Result<VariablesPlan> plan_414(double lot_size, const std::string& level, double aql,
                                                       Inspection inspection, bool sigma_known);

// ---- MIL-STD-1916 -------------------------------------------------------------
struct Plan1916 {
    char letter{'A'};
    int n_attributes{0};
    int n_variables{0};
    double k{0.0};
    double f{0.0};
    int clearance{0};               // continuous sampling: units in the screening phase
    std::string sampling_fraction;  // continuous sampling: fraction inspected afterwards
};

// level: verification level 1..7.
[[nodiscard]] Plan1916 plan_1916(double lot_size, int level, Inspection inspection);

}  // namespace st::proc::spc::milstd
