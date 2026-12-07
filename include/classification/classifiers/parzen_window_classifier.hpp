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

#include "classification/classifiers/classifier.hpp"
#include "classification/classifiers/window_kernels.hpp"
#include "classification/distance/distance_metric.hpp"

namespace classification {

class ParzenWindowClassifier final : public Classifier {
 public:
  ParzenWindowClassifier(WindowKernelPtr kernel, WindowWidthPtr width, MetricPtr metric);

  void Fit(Matrix features, std::vector<int> classes, std::size_t class_count) override;
  [[nodiscard]] Prediction Predict(Point object) const override;
  [[nodiscard]] std::string Describe() const override;

 private:
  WindowKernelPtr kernel_;
  WindowWidthPtr width_;
  MetricPtr metric_;
  Matrix training_features_;
  std::vector<int> training_classes_;
  std::vector<double> class_priors_;
};

}
