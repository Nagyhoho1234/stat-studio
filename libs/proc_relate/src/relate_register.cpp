#include "st/proc/relate.hpp"
#include "relate_common.hpp"

namespace st::proc {

void register_relate_procedures(st::engine::ProcedureRegistry& registry) {
    relate::register_regression_procedures(registry);
    relate::register_nonlinear_procedures(registry);
    relate::register_glm_procedures(registry);
    relate::register_count_procedures(registry);
    relate::register_multivar_procedures(registry);
    relate::register_ml_text_procedures(registry);
}

}  // namespace st::proc
