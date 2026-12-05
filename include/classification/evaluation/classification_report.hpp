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
