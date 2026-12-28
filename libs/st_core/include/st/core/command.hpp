#pragma once
// =============================================================================
//  st/core/command.hpp — ICommand undo/redo interface (matches gs_core)
// =============================================================================

#include "st/core/types.hpp"

#include <cstdint>
#include <string>

namespace st::core {

using ObjectId = uint64_t;

class ICommand {
public:
    virtual ~ICommand() = default;

    [[nodiscard]] virtual std::string label() const = 0;
    virtual Result<void> execute() = 0;
    virtual Result<void> undo() = 0;

    [[nodiscard]] virtual bool can_merge_with(const ICommand&) const { return false; }
    virtual void merge_from(ICommand&) {}
};

}  // namespace st::core
