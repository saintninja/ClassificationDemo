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
#include "classification/data/numeric_feature_extractor.hpp"

#include <cmath>
#include <format>
#include <stdexcept>

#include "classification/core/linear_algebra.hpp"
#include "classification/core/validation.hpp"

namespace classification {

void NumericFeatureExtractor::Fit(const RawSamples& training_samples) {
  RequireNonEmpty(training_samples.numeric);
  const Matrix& data = training_samples.numeric;
  means_ = ColumnMeans(data);
  standard_deviations_.assign(data.ColumnCount(), 0.0);
  for (std::size_t row = 0; row < data.RowCount(); ++row) {
    for (std::size_t column = 0; column < data.ColumnCount(); ++column) {
      const double deviation = data(row, column) - means_[column];
      standard_deviations_[column] += deviation * deviation;
    }
  }
  for (double& value : standard_deviations_) {
    value = std::sqrt(value / static_cast<double>(data.RowCount()));
    if (value == 0.0) {
      value = 1.0;
    }
  }
}

Matrix NumericFeatureExtractor::Transform(const RawSamples& samples) const {
  if (samples.numeric.ColumnCount() != means_.size()) {
    throw std::invalid_argument("samples have a different number of features than the training set");
  }
  if (!standardize_) {
    return samples.numeric;
  }
  Matrix standardized(samples.numeric.RowCount(), samples.numeric.ColumnCount());
  for (std::size_t row = 0; row < standardized.RowCount(); ++row) {
    for (std::size_t column = 0; column < standardized.ColumnCount(); ++column) {
      standardized(row, column) = (samples.numeric(row, column) - means_[column]) / standard_deviations_[column];
    }
  }
  return standardized;
}

std::string NumericFeatureExtractor::Describe() const {
  return std::format("numeric features: {}{}", means_.size(), standardize_ ? ", standardized" : "");
}

}
