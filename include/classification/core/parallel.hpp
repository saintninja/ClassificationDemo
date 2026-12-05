#pragma once

#include <cstddef>
#include <functional>

namespace classification {

[[nodiscard]] std::size_t ResolveThreadCount(std::size_t requested);

void ParallelForRanges(std::size_t item_count, std::size_t thread_count,
                       const std::function<void(std::size_t begin, std::size_t end)>& body);

}
