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
#include <span>
#include <vector>

#include "classification/evaluation/confusion_matrix.hpp"

namespace classification {

struct ClassificationReport {
  ConfusionMatrix confusion;
  double accuracy = 0.0;
  std::vector<ClassMetrics> per_class{};
  ClassMetrics macro_average{};
  ClassMetrics weighted_average{};
  ClassMetrics headline{};
  std::optional<std::size_t> headline_class{};
};

[[nodiscard]] ClassificationReport BuildReport(std::span<const int> true_classes,
                                               std::span<const int> predicted_classes,
                                               std::size_t class_count,
                                               std::optional<std::size_t> headline_class);

}
