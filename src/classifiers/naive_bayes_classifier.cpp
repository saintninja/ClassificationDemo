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
#include "classification/classifiers/naive_bayes_classifier.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>

#include "classification/classifiers/voting.hpp"
#include "classification/core/validation.hpp"

namespace classification {

NaiveBayesClassifier::NaiveBayesClassifier(std::unique_ptr<LikelihoodModel> likelihood)
    : likelihood_(std::move(likelihood)) {
  if (!likelihood_) {
    throw std::invalid_argument("naive Bayes needs a likelihood model");
  }
}

void NaiveBayesClassifier::Fit(Matrix features, std::vector<int> classes, std::size_t class_count) {
  RequireNonEmpty(features);
  if (features.RowCount() != classes.size()) {
    throw std::invalid_argument("every training object needs a class");
  }
  const std::vector<double> priors = ClassPriors(classes, class_count);
  log_priors_.assign(class_count, -std::numeric_limits<double>::infinity());
  for (std::size_t class_index = 0; class_index < class_count; ++class_index) {
    if (priors[class_index] > 0.0) {
      log_priors_[class_index] = std::log(priors[class_index]);
    }
  }
  likelihood_->Fit(features, classes, class_count);
}

Prediction NaiveBayesClassifier::Predict(Point object) const {
  std::vector<double> log_posteriors(log_priors_.size(), -std::numeric_limits<double>::infinity());
  for (std::size_t class_index = 0; class_index < log_priors_.size(); ++class_index) {
    if (std::isfinite(log_priors_[class_index])) {
      log_posteriors[class_index] = log_priors_[class_index] + likelihood_->LogLikelihood(object, class_index);
    }
  }

  const auto best = std::ranges::max_element(log_posteriors);
  double exponent_sum = 0.0;
  for (const double value : log_posteriors) {
    exponent_sum += std::exp(value - *best);
  }
  const double log_normalizer = *best + std::log(exponent_sum);

  Prediction prediction;
  prediction.predicted_class = static_cast<int>(best - log_posteriors.begin());
  prediction.class_probabilities.reserve(log_posteriors.size());
  for (const double value : log_posteriors) {
    prediction.class_probabilities.push_back(std::exp(value - log_normalizer));
  }
  return prediction;
}

std::string NaiveBayesClassifier::Describe() const {
  return std::format("naive Bayes ({} likelihood)", likelihood_->Name());
}

}
