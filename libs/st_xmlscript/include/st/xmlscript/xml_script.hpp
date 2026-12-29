#pragma once
// =============================================================================
//  st/xmlscript/xml_script.hpp — STATGRAPHICS-compatible XML scripting engine
// =============================================================================

#include "st/core/job.hpp"
#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/engine/registry.hpp"
#include "st/model/datasheet.hpp"
#include "st/model/session.hpp"

#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace st::xmlscript {

struct ScriptExecutionResult {
    std::vector<st::engine::ProcedureOutput> outputs;
    std::vector<std::string> log;
    int procedures_run{0};
    int errors{0};    // invalid values, unknown inputs, failed or skipped steps
    int warnings{0};  // ignored tags and warnings of the procedures (see log)
};

// Optional callback for loading external data sources referenced by <data Source="..."/>.
// Keeps st_xmlscript decoupled from st_io.
using DataLoaderCallback =
    std::function<st::core::Result<st::model::Datasheet>(const std::string& source)>;

// Optional callback for running procedures (e.g. via AppService::run_procedure) so
// <Select> filters and expression inputs are evaluated consistently.
using ProcedureRunnerCallback =
    std::function<st::core::Result<st::engine::ProcedureOutput>(
        std::string_view procedure_id,
        const st::engine::ProcedureRequest& request,
        st::core::JobContext& job)>;

// Parse and execute a STATGRAPHICS-compatible XML script against the given session
// and procedure registry. Updates session globals, graphics profile, loaded sheets,
// saved result columns, run log, and analysis instances. Changes to sheets go through
// Session::execute, so they can be undone.
//
// PYTHON_EXEC and R_EXEC run only when the caller passes a policy that allows it;
// nothing in the XML can grant that. Otherwise they are added to the session without
// being run or passed to proc_runner, with a warning in the log and an output that says so.
st::core::Result<ScriptExecutionResult> execute_xml_script(
    std::string_view xml_text,
    st::model::Session& session,
    const st::engine::ProcedureRegistry& registry,
    st::core::JobContext& job,
    DataLoaderCallback data_loader = {},
    ProcedureRunnerCallback proc_runner = {},
    const st::engine::ExternalCodePolicy& external_code = {});

// Serialize a Session's globals, graphics profile, data sources, and analyses
// into STATGRAPHICS-compatible XML script text.
[[nodiscard]] std::string serialize_session_to_xml(
    const st::model::Session& session,
    bool include_globals = true,
    bool include_profile = true);

}  // namespace st::xmlscript
