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
#include <string_view>
#include <optional>
#include <vector>

namespace classification {

struct ClassMetrics {
  double precision = 0.0;
  double recall = 0.0;
  double f_value = 0.0;
  std::size_t support = 0;
  std::size_t predicted_count = 0;
};

class ConfusionMatrix {
 public:
  ConfusionMatrix() : ConfusionMatrix(0) {}
  explicit ConfusionMatrix(std::size_t class_count);

  void Add(int true_class, int predicted_class);

  [[nodiscard]] std::size_t ClassCount() const noexcept { return class_count_; }
  [[nodiscard]] std::size_t Total() const noexcept { return total_; }
  [[nodiscard]] std::size_t Count(std::size_t true_class, std::size_t predicted_class) const;
  [[nodiscard]] double Accuracy() const;
  [[nodiscard]] ClassMetrics MetricsOf(std::size_t class_index) const;
  [[nodiscard]] ClassMetrics MacroAverage() const;
  [[nodiscard]] ClassMetrics WeightedAverage() const;

 private:
  std::size_t class_count_;
  std::size_t total_ = 0;
  std::vector<std::size_t> counts_;
};

enum class ScoreKind { kAccuracy, kMacroF1 };

[[nodiscard]] std::optional<ScoreKind> ParseScoreKind(std::string_view name);
[[nodiscard]] double Score(const ConfusionMatrix& confusion, ScoreKind kind);

}
