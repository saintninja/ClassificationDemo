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
#include "classification/distance/chebyshev_distance.hpp"

#include <algorithm>
#include <cmath>

namespace classification {

double ChebyshevDistance::Distance(Point first, Point second) const {
  double largest_difference = 0.0;
  for (std::size_t feature = 0; feature < first.size(); ++feature) {
    largest_difference = std::max(largest_difference, std::abs(first[feature] - second[feature]));
  }
  return largest_difference;
}

}
