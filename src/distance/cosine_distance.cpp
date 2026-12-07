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
#include "classification/distance/cosine_distance.hpp"

#include <algorithm>
#include <cmath>

namespace classification {

double CosineDistance::Distance(Point first, Point second) const {
  double dot_product = 0.0;
  double first_norm_squared = 0.0;
  double second_norm_squared = 0.0;
  for (std::size_t feature = 0; feature < first.size(); ++feature) {
    dot_product += first[feature] * second[feature];
    first_norm_squared += first[feature] * first[feature];
    second_norm_squared += second[feature] * second[feature];
  }
  if (first_norm_squared == 0.0 || second_norm_squared == 0.0) {
    return first_norm_squared == second_norm_squared ? 0.0 : 1.0;
  }
  const double cosine = dot_product / std::sqrt(first_norm_squared * second_norm_squared);
  return std::max(0.0, 1.0 - cosine);
}

}
