#pragma once
// =============================================================================
//  st/model/ids.hpp — strong identifiers & revision tracking
// =============================================================================

#include <cstdint>
#include <string>

namespace st::model {

using ObjectId = uint64_t;
using Revision = uint64_t;

inline constexpr ObjectId kNullObjectId = 0;

struct Dependency {
    ObjectId object_id{kNullObjectId};
    Revision rev{0};
    std::string part;  // e.g. column name or weight set name

    bool operator==(const Dependency&) const = default;
};

}  // namespace st::model
