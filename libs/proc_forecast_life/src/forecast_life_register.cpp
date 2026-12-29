// =============================================================================
//  forecast_life_register.cpp — registers all 20 Forecast/Life/Sim procedures
// =============================================================================

#include "st/proc/forecast_life.hpp"
#include "forecast_life_common.hpp"

namespace st::proc {

void register_forecast_life_procedures(st::engine::ProcedureRegistry& registry) {
    fl_detail::register_forecast_life_ts(registry);
    fl_detail::register_forecast_life_x13(registry);
    fl_detail::register_forecast_life_life(registry);
    fl_detail::register_forecast_life_lifereg(registry);
    fl_detail::register_forecast_life_rel(registry);
    fl_detail::register_forecast_life_sim(registry);
    fl_detail::register_forecast_life_kriging(registry);
}

}  // namespace st::proc
