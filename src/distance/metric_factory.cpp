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
#include "classification/distance/metric_factory.hpp"

#include <utility>

#include "classification/distance/chebyshev_distance.hpp"
#include "classification/distance/cosine_distance.hpp"
#include "classification/distance/euclidean_distance.hpp"
#include "classification/distance/mahalanobis_distance.hpp"
#include "classification/distance/manhattan_distance.hpp"

namespace classification {

std::optional<MetricKind> ParseMetricKind(std::string_view name) {
  if (name == "euclidean") return MetricKind::kEuclidean;
  if (name == "manhattan") return MetricKind::kManhattan;
  if (name == "chebyshev") return MetricKind::kChebyshev;
  if (name == "cosine") return MetricKind::kCosine;
  if (name == "mahalanobis") return MetricKind::kMahalanobis;
  return std::nullopt;
}

MetricPtr MakeMetric(MetricKind kind, const Matrix& training_data) {
  switch (kind) {
    case MetricKind::kEuclidean:
      return std::make_shared<EuclideanDistance>();
    case MetricKind::kManhattan:
      return std::make_shared<ManhattanDistance>();
    case MetricKind::kChebyshev:
      return std::make_shared<ChebyshevDistance>();
    case MetricKind::kCosine:
      return std::make_shared<CosineDistance>();
    case MetricKind::kMahalanobis:
      return std::make_shared<MahalanobisDistance>(MahalanobisDistance::FitTo(training_data));
  }
  std::unreachable();
}

}
