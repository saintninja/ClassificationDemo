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

#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "classification/classifiers/neighbor_weights.hpp"
#include "classification/classifiers/window_kernels.hpp"
#include "classification/core/matrix.hpp"
#include "classification/distance/distance_metric.hpp"
#include "classification/evaluation/confusion_matrix.hpp"
#include "classification/optimization/scalar_optimizer.hpp"

namespace classification {

struct TuningOptions {
  std::size_t fold_count = 5;
  ScoreKind score = ScoreKind::kAccuracy;
  std::uint64_t seed = 42;
  std::size_t thread_count = 0;
  std::size_t sample_size = 0;
};

struct ScoredCandidate {
  double parameter = 0.0;
  double score = 0.0;
};

struct TuningResult {
  double best_parameter = 0.0;
  double best_score = 0.0;
  std::vector<ScoredCandidate> candidates;
  std::string method;
  std::size_t evaluations = 0;
};

struct TuningData {
  const Matrix& features;
  std::span<const int> classes;
  std::size_t class_count;
};

[[nodiscard]] TuningResult TuneNeighborCount(const TuningData& data, const DistanceMetric& metric,
                                             const NeighborWeight& weight, std::size_t max_neighbors,
                                             const TuningOptions& options);

[[nodiscard]] TuningResult TuneAdaptiveWindowNeighborCount(const TuningData& data,
                                                           const DistanceMetric& metric,
                                                           const WindowKernel& kernel,
                                                           std::size_t max_neighbors,
                                                           const TuningOptions& options);

[[nodiscard]] TuningResult TuneWindowWidth(const TuningData& data, const DistanceMetric& metric,
                                           const WindowKernel& kernel, const ScalarOptimizer& optimizer,
                                           std::pair<double, double> width_range,
                                           const TuningOptions& options);

[[nodiscard]] std::pair<double, double> SuggestWidthRange(const Matrix& features,
                                                          const DistanceMetric& metric,
                                                          std::uint64_t seed);

}
