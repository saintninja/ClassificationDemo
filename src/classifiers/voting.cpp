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
#include "classification/classifiers/voting.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace classification {

namespace {

constexpr double kTieTolerance = 1e-12;

void NormalizeInPlace(std::vector<double>& scores, double total) {
  for (double& score : scores) {
    score /= total;
  }
}

}

std::vector<double> ClassPriors(std::span<const int> training_classes, std::size_t class_count) {
  std::vector<double> priors(class_count, 0.0);
  for (const int class_index : training_classes) {
    priors[static_cast<std::size_t>(class_index)] += 1.0;
  }
  NormalizeInPlace(priors, static_cast<double>(training_classes.size()));
  return priors;
}

Prediction VoteByNeighbors(std::span<const Neighbor> neighbors, std::span<const int> training_classes,
                           std::size_t class_count, const NeighborWeight& weight) {
  if (neighbors.empty()) {
    throw std::invalid_argument("at least one neighbor is required to vote");
  }
  NeighborContext context{.nearest_distance = neighbors.front().distance,
                          .farthest_distance = neighbors.back().distance,
                          .rank = 0,
                          .neighbor_count = neighbors.size()};

  std::vector<double> scores(class_count, 0.0);
  double total = 0.0;
  for (std::size_t rank = 0; rank < neighbors.size(); ++rank) {
    context.rank = rank;
    const double neighbor_weight = std::max(0.0, weight.Weight(neighbors[rank].distance, context));
    scores[static_cast<std::size_t>(training_classes[neighbors[rank].index])] += neighbor_weight;
    total += neighbor_weight;
  }
  if (total <= 0.0) {
    std::ranges::fill(scores, 0.0);
    for (const Neighbor& neighbor : neighbors) {
      scores[static_cast<std::size_t>(training_classes[neighbor.index])] += 1.0;
    }
    total = static_cast<double>(neighbors.size());
  }

  const double best_score = *std::ranges::max_element(scores);
  Prediction prediction;
  for (const Neighbor& neighbor : neighbors) {
    const auto class_index = static_cast<std::size_t>(training_classes[neighbor.index]);
    if (scores[class_index] >= best_score - kTieTolerance * std::max(1.0, best_score)) {
      prediction.predicted_class = static_cast<int>(class_index);
      break;
    }
  }
  NormalizeInPlace(scores, total);
  prediction.class_probabilities = std::move(scores);
  return prediction;
}

Prediction VoteByWindow(std::span<const double> distances, std::span<const int> training_classes,
                        std::span<const double> class_priors, const WindowKernel& kernel,
                        double window_width) {
  std::vector<double> scores(class_priors.size(), 0.0);
  double total = 0.0;
  for (std::size_t object = 0; object < distances.size(); ++object) {
    const double scaled = window_width > 0.0 ? distances[object] / window_width
                                             : (distances[object] <= 0.0 ? 0.0
                                                                          : std::numeric_limits<double>::infinity());
    const double object_weight = kernel.Weight(scaled);
    if (object_weight > 0.0) {
      scores[static_cast<std::size_t>(training_classes[object])] += object_weight;
      total += object_weight;
    }
  }

  Prediction prediction;
  if (total <= 0.0) {
    prediction.used_fallback = true;
    prediction.class_probabilities.assign(class_priors.begin(), class_priors.end());
    prediction.predicted_class = static_cast<int>(std::ranges::max_element(class_priors) - class_priors.begin());
    return prediction;
  }
  prediction.predicted_class = static_cast<int>(std::ranges::max_element(scores) - scores.begin());
  NormalizeInPlace(scores, total);
  prediction.class_probabilities = std::move(scores);
  return prediction;
}

}
