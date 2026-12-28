#pragma once
// =============================================================================
//  st/proc/spc.hpp — Statistical Process Control procedure registration
// =============================================================================

#include "st/engine/registry.hpp"

namespace st::proc {

void register_spc_procedures(st::engine::ProcedureRegistry& registry);

}  // namespace st::proc
