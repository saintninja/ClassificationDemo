#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace classification {

struct SplitIndices {
  std::vector<std::size_t> train;
  std::vector<std::size_t> test;
};

[[nodiscard]] SplitIndices StratifiedSplit(std::span<const int> classes, double test_fraction,
                                           std::uint64_t seed, bool shuffle);

}
