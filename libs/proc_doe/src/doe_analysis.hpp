#pragma once
// =============================================================================
//  doe_analysis.hpp — DOEFIT, DOEMULTRESPONSE, DOEAUGMENT, SCREENINGSELECT
// =============================================================================

#include "st/core/job.hpp"
#include "st/core/types.hpp"
#include "st/engine/output.hpp"
#include "st/engine/procedure.hpp"
#include "st/model/datasheet.hpp"

namespace st::proc::doe {

[[nodiscard]] st::core::Result<st::engine::ProcedureOutput> run_doe_fit(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job);

[[nodiscard]] st::core::Result<st::engine::ProcedureOutput> run_doe_multiresponse(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job);

[[nodiscard]] st::core::Result<st::engine::ProcedureOutput> run_doe_augment(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job);

[[nodiscard]] st::core::Result<st::engine::ProcedureOutput> run_screening_select(
    const st::model::DataBook& databook,
    const st::engine::ProcedureRequest& request,
    st::core::JobContext& job);

}  // namespace st::proc::doe
