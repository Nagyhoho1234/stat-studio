#include "st/proc/doe.hpp"

namespace st::proc::doe {
void register_all_doe_procedures(st::engine::ProcedureRegistry& registry);
}  // namespace st::proc::doe

namespace st::proc {

void register_doe_procedures(st::engine::ProcedureRegistry& registry) {
    doe::register_all_doe_procedures(registry);
}

}  // namespace st::proc
