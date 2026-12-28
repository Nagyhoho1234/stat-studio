#pragma once
// =============================================================================
//  st/io/sample_datasets.hpp — Built-in deterministic sample datasets
// =============================================================================

#include "st/core/types.hpp"
#include "st/model/datasheet.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace st::io {

struct SampleDatasetInfo {
    std::string name;
    std::string description;
    std::size_t rows{0};
    std::size_t cols{0};
};

// List metadata for all built-in sample datasets.
[[nodiscard]] std::vector<SampleDatasetInfo> list_sample_datasets();

// Load a built-in sample dataset by name (case-insensitive).
[[nodiscard]] st::core::Result<st::model::Datasheet>
load_sample_dataset(std::string_view name);

}  // namespace st::io
