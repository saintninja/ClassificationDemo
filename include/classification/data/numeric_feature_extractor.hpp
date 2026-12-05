#pragma once

#include <vector>

#include "classification/data/feature_extractor.hpp"

namespace classification {

class NumericFeatureExtractor final : public FeatureExtractor {
 public:
  explicit NumericFeatureExtractor(bool standardize) : standardize_(standardize) {}

  void Fit(const RawSamples& training_samples) override;
  [[nodiscard]] Matrix Transform(const RawSamples& samples) const override;
  [[nodiscard]] std::string Describe() const override;

 private:
  bool standardize_;
  std::vector<double> means_;
  std::vector<double> standard_deviations_;
};

}
