#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string>

#include "classification/app/run_configuration.hpp"
#include "classification/classifiers/classifier.hpp"
#include "classification/tuning/parameter_tuning.hpp"

namespace classification {

struct TuningSummary {
  std::string parameter_name;
  TuningResult result;
};

struct BuiltClassifier {
  std::unique_ptr<Classifier> classifier;
  std::optional<TuningSummary> tuning;
};

[[nodiscard]] BuiltClassifier BuildClassifier(const RunConfiguration& configuration,
                                              const Matrix& training_features,
                                              std::span<const int> training_classes,
                                              std::size_t class_count);

}
