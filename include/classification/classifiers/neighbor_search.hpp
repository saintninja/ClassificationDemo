#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "classification/core/matrix.hpp"
#include "classification/distance/distance_metric.hpp"

namespace classification {

struct Neighbor {
  std::size_t index;
  double distance;
};

[[nodiscard]] std::vector<double> DistancesToAll(Point query, const Matrix& data,
                                                 const DistanceMetric& metric);
[[nodiscard]] std::vector<double> DistancesToRows(Point query, const Matrix& data,
                                                  std::span<const std::size_t> rows,
                                                  const DistanceMetric& metric);
[[nodiscard]] std::vector<Neighbor> SelectNearest(std::span<const double> distances,
                                                  std::size_t count);

}
