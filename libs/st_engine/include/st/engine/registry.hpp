#pragma once
// =============================================================================
//  st/engine/registry.hpp — ProcedureRegistry & AnalysisRunner
// =============================================================================

#include "st/core/job.hpp"
#include "st/core/types.hpp"
#include "st/engine/procedure.hpp"
#include "st/model/session.hpp"

#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace st::engine {

class ProcedureRegistry {
public:
    ProcedureRegistry() = default;

    // False for a null procedure or an empty id. Also false, although the new procedure replaces the
    // old one, when the id was already registered.
    bool register_procedure(std::shared_ptr<IProcedure> proc);
    [[nodiscard]] std::shared_ptr<IProcedure> find(std::string_view id_or_alias) const;
    [[nodiscard]] bool contains(std::string_view id_or_alias) const;
    [[nodiscard]] std::vector<ProcedureMetadata> list_all() const;
    [[nodiscard]] std::vector<ProcedureMetadata> list_by_category(std::string_view category) const;
    // Every word of the query must occur in the id, name, menu path, summary, a tag or an alias.
    [[nodiscard]] std::vector<ProcedureMetadata> search(std::string_view query) const;
    [[nodiscard]] std::size_t size() const noexcept { return procedures_.size(); }

    void clear() noexcept;

private:
    static std::string normalize_key(std::string_view s);

    std::unordered_map<std::string, std::shared_ptr<IProcedure>> procedures_;
    std::unordered_map<std::string, std::string> aliases_;
    std::vector<std::string> order_;
};

// Validates a request against the procedure's declared inputs and options, fills in declared
// defaults, runs the procedure and converts every exception into an Error. This is the only
// supported way to run a procedure from application code.
[[nodiscard]] st::core::Result<ProcedureOutput> execute_procedure(
    const IProcedure& procedure,
    const st::model::DataBook& databook,
    const ProcedureRequest& request,
    st::core::JobContext& job);

class AnalysisRunner {
public:
    explicit AnalysisRunner(const ProcedureRegistry& registry) : registry_(registry) {}

    st::core::Result<ProcedureOutput> run(
        st::model::Session& session,
        std::string_view procedure_id,
        const ProcedureRequest& request,
        st::core::JobContext& job,
        bool record_run = true) const;

private:
    const ProcedureRegistry& registry_;
};

// Splits a column list at commas, semicolons and newlines, except inside (), [] or "".
// An item that is entirely double-quoted is returned without its quotes.
[[nodiscard]] std::vector<std::string> split_column_list(std::string_view raw);

}  // namespace st::engine
