#include "st/proc/plots_snapstats.hpp"

namespace st::proc {

void register_plots_basic_procedures(st::engine::ProcedureRegistry& registry);
void register_plots_multiv_procedures(st::engine::ProcedureRegistry& registry);
void register_map_procedures(st::engine::ProcedureRegistry& registry);
void register_snapstats_procedures(st::engine::ProcedureRegistry& registry);
void register_statlets_tools_procedures(st::engine::ProcedureRegistry& registry);
void register_script_bridge_procedures(st::engine::ProcedureRegistry& registry);

void register_plots_snapstats_procedures(st::engine::ProcedureRegistry& registry) {
    register_plots_basic_procedures(registry);
    register_plots_multiv_procedures(registry);
    register_map_procedures(registry);
    register_snapstats_procedures(registry);
    register_statlets_tools_procedures(registry);
    register_script_bridge_procedures(registry);
}

}  // namespace st::proc
