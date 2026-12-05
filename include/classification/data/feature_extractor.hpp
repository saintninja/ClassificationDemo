#pragma once

#include <string>

#include "classification/core/matrix.hpp"
#include "classification/data/raw_samples.hpp"

namespace classification {

class FeatureExtractor {
 public:
  virtual ~FeatureExtractor() = default;

  virtual void Fit(const RawSamples& training_samples) = 0;
  [[nodiscard]] virtual Matrix Transform(const RawSamples& samples) const = 0;
  [[nodiscard]] virtual std::string Describe() const = 0;
};

}
