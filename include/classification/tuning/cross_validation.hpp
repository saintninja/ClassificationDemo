#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace classification {

struct Fold {
  std::vector<std::size_t> train_positions;
  std::vector<std::size_t> validation_positions;
};

[[nodiscard]] std::vector<Fold> StratifiedFolds(std::span<const int> classes, std::size_t fold_count,
                                                std::uint64_t seed);

[[nodiscard]] std::vector<std::size_t> StratifiedSubsetPositions(std::span<const int> classes,
                                                                 std::size_t subset_size,
                                                                 std::uint64_t seed);

}
