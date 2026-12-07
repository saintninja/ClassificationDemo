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
#include "classification/classifiers/knn_classifier.hpp"

#include <format>
#include <stdexcept>

#include "classification/classifiers/neighbor_search.hpp"
#include "classification/classifiers/voting.hpp"
#include "classification/core/validation.hpp"

namespace classification {

KnnClassifier::KnnClassifier(std::size_t neighbor_count, MetricPtr metric, NeighborWeightPtr weight)
    : neighbor_count_(neighbor_count), metric_(std::move(metric)), weight_(std::move(weight)) {
  if (neighbor_count_ == 0) {
    throw std::invalid_argument("k must be positive");
  }
  if (!metric_ || !weight_) {
    throw std::invalid_argument("k-NN needs a distance metric and a weight function");
  }
}

void KnnClassifier::Fit(Matrix features, std::vector<int> classes, std::size_t class_count) {
  RequireNonEmpty(features);
  if (features.RowCount() != classes.size()) {
    throw std::invalid_argument("every training object needs a class");
  }
  training_features_ = std::move(features);
  training_classes_ = std::move(classes);
  class_count_ = class_count;
}

Prediction KnnClassifier::Predict(Point object) const {
  const std::vector<double> distances = DistancesToAll(object, training_features_, *metric_);
  const std::vector<Neighbor> neighbors = SelectNearest(distances, neighbor_count_);
  return VoteByNeighbors(neighbors, training_classes_, class_count_, *weight_);
}

std::string KnnClassifier::Describe() const {
  const bool is_classic = weight_->Name() == "uniform";
  return std::format("{} (k={}, weight: {}, metric: {})", is_classic ? "k-NN" : "weighted k-NN",
                     neighbor_count_, weight_->Name(), metric_->Name());
}

}
