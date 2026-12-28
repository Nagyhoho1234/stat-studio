#pragma once
// =============================================================================
//  st/proc/forecast_life.hpp — registration entry point for Forecast, Life Data,
//  Reliability, Monte Carlo & Spatial procedures (20)
// =============================================================================

#include "st/engine/registry.hpp"

namespace st::proc {

void register_forecast_life_procedures(st::engine::ProcedureRegistry& registry);

}  // namespace st::proc
