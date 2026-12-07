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
#include "classification/evaluation/classification_report.hpp"

#include <stdexcept>

namespace classification {

ClassificationReport BuildReport(std::span<const int> true_classes,
                                 std::span<const int> predicted_classes, std::size_t class_count,
                                 std::optional<std::size_t> headline_class) {
  if (true_classes.size() != predicted_classes.size() || true_classes.empty()) {
    throw std::invalid_argument("true and predicted classes must be non-empty and of equal length");
  }
  ConfusionMatrix confusion(class_count);
  for (std::size_t object = 0; object < true_classes.size(); ++object) {
    confusion.Add(true_classes[object], predicted_classes[object]);
  }

  ClassificationReport report{.confusion = confusion};
  report.accuracy = confusion.Accuracy();
  for (std::size_t class_index = 0; class_index < class_count; ++class_index) {
    report.per_class.push_back(confusion.MetricsOf(class_index));
  }
  report.macro_average = confusion.MacroAverage();
  report.weighted_average = confusion.WeightedAverage();
  report.headline_class = headline_class;
  report.headline = headline_class ? report.per_class.at(*headline_class) : report.macro_average;
  return report;
}

}
