// ClussificationDemo - pure C++ library for demo classification algos
// Copyright (C) 2026 Stanislav Furmavnin (GitHub: saintninja)
// SPDX-License-Identifier: LicenseRef-EIL-1.0
//
// This program is licensed under the Educational Integrity License (EIL) v1.0.
// You may use, modify, and distribute this file strictly for Permitted Uses
// (commercial or personal non-evaluated projects).
//
// ANY USE FOR ACADEMIC WORK OR SUBMISSION FOR CREDIT IS STRICTLY PROHIBITED.
// Any modification or redistribution must retain this license under Copyleft terms.
//
// See the full LICENSE file in the repository root for terms and conditions.
#include "classification/classifiers/neighbor_search.hpp"

#include <algorithm>
#include <numeric>

namespace classification {

std::vector<double> DistancesToAll(Point query, const Matrix& data, const DistanceMetric& metric) {
  std::vector<double> distances(data.RowCount());
  for (std::size_t row = 0; row < data.RowCount(); ++row) {
    distances[row] = metric.Distance(query, data.Row(row));
  }
  return distances;
}

std::vector<double> DistancesToRows(Point query, const Matrix& data,
                                    std::span<const std::size_t> rows, const DistanceMetric& metric) {
  std::vector<double> distances(rows.size());
  for (std::size_t position = 0; position < rows.size(); ++position) {
    distances[position] = metric.Distance(query, data.Row(rows[position]));
  }
  return distances;
}

std::vector<Neighbor> SelectNearest(std::span<const double> distances, std::size_t count) {
  count = std::min(count, distances.size());
  std::vector<std::size_t> order(distances.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  const auto closer = [&](std::size_t first, std::size_t second) {
    return distances[first] != distances[second] ? distances[first] < distances[second] : first < second;
  };
  std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count), order.end(), closer);

  std::vector<Neighbor> nearest;
  nearest.reserve(count);
  for (std::size_t position = 0; position < count; ++position) {
    nearest.push_back({order[position], distances[order[position]]});
  }
  return nearest;
}

}
