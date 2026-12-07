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
#include "classification/distance/euclidean_distance.hpp"

#include <cmath>
#include <functional>
#include <numeric>

namespace classification {

double EuclideanDistance::Distance(Point first, Point second) const {
  const double squared_sum = std::transform_reduce(
      first.begin(), first.end(), second.begin(), 0.0, std::plus<>{},
      [](double left, double right) { return (left - right) * (left - right); });
  return std::sqrt(squared_sum);
}

}
