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
