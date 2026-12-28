// =============================================================================
//  compare_register.cpp — registers all 25 Compare procedures
// =============================================================================

#include "st/proc/compare.hpp"
#include "compare_common.hpp"

namespace st::proc {

void register_compare_procedures(st::engine::ProcedureRegistry& registry) {
    cmp_detail::register_compare_samples(registry);
    cmp_detail::register_compare_anova(registry);
    cmp_detail::register_compare_hyptest(registry);
    cmp_detail::register_compare_equiv(registry);
    cmp_detail::register_compare_misc(registry);
}

}  // namespace st::proc
