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
#include "classification/classifiers/parzen_window_classifier.hpp"

#include <format>
#include <stdexcept>

#include "classification/classifiers/neighbor_search.hpp"
#include "classification/classifiers/voting.hpp"
#include "classification/core/validation.hpp"

namespace classification {

ParzenWindowClassifier::ParzenWindowClassifier(WindowKernelPtr kernel, WindowWidthPtr width,
                                               MetricPtr metric)
    : kernel_(std::move(kernel)), width_(std::move(width)), metric_(std::move(metric)) {
  if (!kernel_ || !width_ || !metric_) {
    throw std::invalid_argument("the Parzen window needs a kernel, a width policy and a metric");
  }
}

void ParzenWindowClassifier::Fit(Matrix features, std::vector<int> classes, std::size_t class_count) {
  RequireNonEmpty(features);
  if (features.RowCount() != classes.size()) {
    throw std::invalid_argument("every training object needs a class");
  }
  class_priors_ = ClassPriors(classes, class_count);
  training_features_ = std::move(features);
  training_classes_ = std::move(classes);
}

Prediction ParzenWindowClassifier::Predict(Point object) const {
  const std::vector<double> distances = DistancesToAll(object, training_features_, *metric_);
  return VoteByWindow(distances, training_classes_, class_priors_, *kernel_, width_->Width(distances));
}

std::string ParzenWindowClassifier::Describe() const {
  return std::format("Parzen window (kernel: {}, {}, metric: {})", kernel_->Name(), width_->Describe(),
                     metric_->Name());
}

}
