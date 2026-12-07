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

#include "classification/distance/distance_metric.hpp"

namespace classification {

class MahalanobisDistance final : public DistanceMetric {
 public:
  explicit MahalanobisDistance(Matrix inverse_covariance);

  [[nodiscard]] static MahalanobisDistance FitTo(const Matrix& data);

  [[nodiscard]] double Distance(Point first, Point second) const override;
  [[nodiscard]] std::string_view Name() const override { return "mahalanobis"; }

 private:
  Matrix inverse_covariance_;
};

}
