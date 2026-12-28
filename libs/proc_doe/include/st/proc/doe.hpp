#pragma once
// =============================================================================
//  st/proc/doe.hpp — Design of Experiments (DOE) procedure registration
// =============================================================================

#include "st/engine/registry.hpp"

namespace st::proc {

void register_doe_procedures(st::engine::ProcedureRegistry& registry);

}  // namespace st::proc
