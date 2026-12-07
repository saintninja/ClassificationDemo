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
#include "classification/evaluation/confusion_matrix.hpp"

#include <algorithm>
#include <stdexcept>

namespace classification {

namespace {

double SafeRatio(double numerator, double denominator) {
  return denominator > 0.0 ? numerator / denominator : 0.0;
}

double FValue(double precision, double recall) { return SafeRatio(2.0 * precision * recall, precision + recall); }

}

ConfusionMatrix::ConfusionMatrix(std::size_t class_count)
    : class_count_(class_count), counts_(class_count * class_count, 0) {}

void ConfusionMatrix::Add(int true_class, int predicted_class) {
  if (true_class < 0 || predicted_class < 0 || static_cast<std::size_t>(true_class) >= class_count_ ||
      static_cast<std::size_t>(predicted_class) >= class_count_) {
    throw std::invalid_argument("class index is outside of the confusion matrix");
  }
  ++counts_[static_cast<std::size_t>(true_class) * class_count_ + static_cast<std::size_t>(predicted_class)];
  ++total_;
}

std::size_t ConfusionMatrix::Count(std::size_t true_class, std::size_t predicted_class) const {
  return counts_[true_class * class_count_ + predicted_class];
}

double ConfusionMatrix::Accuracy() const {
  std::size_t correct = 0;
  for (std::size_t class_index = 0; class_index < class_count_; ++class_index) {
    correct += Count(class_index, class_index);
  }
  return SafeRatio(static_cast<double>(correct), static_cast<double>(total_));
}

ClassMetrics ConfusionMatrix::MetricsOf(std::size_t class_index) const {
  const std::size_t true_positive = Count(class_index, class_index);
  std::size_t support = 0;
  std::size_t predicted_count = 0;
  for (std::size_t other = 0; other < class_count_; ++other) {
    support += Count(class_index, other);
    predicted_count += Count(other, class_index);
  }
  ClassMetrics metrics;
  metrics.support = support;
  metrics.predicted_count = predicted_count;
  metrics.precision = SafeRatio(static_cast<double>(true_positive), static_cast<double>(predicted_count));
  metrics.recall = SafeRatio(static_cast<double>(true_positive), static_cast<double>(support));
  metrics.f_value = FValue(metrics.precision, metrics.recall);
  return metrics;
}

ClassMetrics ConfusionMatrix::MacroAverage() const {
  ClassMetrics average;
  std::size_t counted_classes = 0;
  for (std::size_t class_index = 0; class_index < class_count_; ++class_index) {
    const ClassMetrics metrics = MetricsOf(class_index);
    if (metrics.support == 0 && metrics.predicted_count == 0) {
      continue;
    }
    average.precision += metrics.precision;
    average.recall += metrics.recall;
    average.f_value += metrics.f_value;
    average.support += metrics.support;
    average.predicted_count += metrics.predicted_count;
    ++counted_classes;
  }
  const auto divisor = static_cast<double>(std::max<std::size_t>(1, counted_classes));
  average.precision /= divisor;
  average.recall /= divisor;
  average.f_value /= divisor;
  return average;
}

ClassMetrics ConfusionMatrix::WeightedAverage() const {
  ClassMetrics average;
  for (std::size_t class_index = 0; class_index < class_count_; ++class_index) {
    const ClassMetrics metrics = MetricsOf(class_index);
    const auto weight = static_cast<double>(metrics.support);
    average.precision += weight * metrics.precision;
    average.recall += weight * metrics.recall;
    average.f_value += weight * metrics.f_value;
    average.support += metrics.support;
    average.predicted_count += metrics.predicted_count;
  }
  const auto divisor = static_cast<double>(std::max<std::size_t>(1, average.support));
  average.precision /= divisor;
  average.recall /= divisor;
  average.f_value /= divisor;
  return average;
}

std::optional<ScoreKind> ParseScoreKind(std::string_view name) {
  if (name == "accuracy") return ScoreKind::kAccuracy;
  if (name == "macro-f1") return ScoreKind::kMacroF1;
  return std::nullopt;
}

double Score(const ConfusionMatrix& confusion, ScoreKind kind) {
  return kind == ScoreKind::kAccuracy ? confusion.Accuracy() : confusion.MacroAverage().f_value;
}

}
