#pragma once

#include <optional>
#include <string_view>

#include "classification/distance/distance_metric.hpp"

namespace classification {

enum class MetricKind { kEuclidean, kManhattan, kChebyshev, kCosine, kMahalanobis };

[[nodiscard]] std::optional<MetricKind> ParseMetricKind(std::string_view name);
[[nodiscard]] MetricPtr MakeMetric(MetricKind kind, const Matrix& training_data);

}
