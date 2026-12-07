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

#include <optional>
#include <string_view>

#include "classification/distance/distance_metric.hpp"

namespace classification {

enum class MetricKind { kEuclidean, kManhattan, kChebyshev, kCosine, kMahalanobis };

[[nodiscard]] std::optional<MetricKind> ParseMetricKind(std::string_view name);
[[nodiscard]] MetricPtr MakeMetric(MetricKind kind, const Matrix& training_data);

}
