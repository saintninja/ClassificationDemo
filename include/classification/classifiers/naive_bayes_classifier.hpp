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

#include <memory>

#include "classification/classifiers/classifier.hpp"
#include "classification/classifiers/likelihood_models.hpp"

namespace classification {

class NaiveBayesClassifier final : public Classifier {
 public:
  explicit NaiveBayesClassifier(std::unique_ptr<LikelihoodModel> likelihood);

  void Fit(Matrix features, std::vector<int> classes, std::size_t class_count) override;
  [[nodiscard]] Prediction Predict(Point object) const override;
  [[nodiscard]] std::string Describe() const override;

 private:
  std::unique_ptr<LikelihoodModel> likelihood_;
  std::vector<double> log_priors_;
};

}
