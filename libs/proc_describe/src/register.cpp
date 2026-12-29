#include "st/proc/describe.hpp"

namespace st::proc {

void register_basic_describe_procedures(st::engine::ProcedureRegistry& registry);
void register_dist_describe_procedures(st::engine::ProcedureRegistry& registry);
void register_censored_describe_procedures(st::engine::ProcedureRegistry& registry);
void register_mixture_describe_procedures(st::engine::ProcedureRegistry& registry);
void register_calc_describe_procedures(st::engine::ProcedureRegistry& registry);
void register_boxcox_describe_procedures(st::engine::ProcedureRegistry& registry);

void register_describe_procedures(st::engine::ProcedureRegistry& registry) {
    register_basic_describe_procedures(registry);
    register_dist_describe_procedures(registry);
    register_censored_describe_procedures(registry);
    register_mixture_describe_procedures(registry);
    register_calc_describe_procedures(registry);
    register_boxcox_describe_procedures(registry);
}

}  // namespace st::proc
