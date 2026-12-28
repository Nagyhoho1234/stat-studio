#include "st/proc/spc.hpp"
#include "spc_common.hpp"

namespace st::proc {

void register_spc_procedures(st::engine::ProcedureRegistry& registry) {
    spc::register_var_charts(registry);
    spc::register_attr_charts(registry);
    spc::register_adv_charts(registry);
    spc::register_capability_procs(registry);
    spc::register_gage_procs(registry);
    spc::register_sampling_qm_procs(registry);
}

}  // namespace st::proc
