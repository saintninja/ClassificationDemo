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
#include "classification/app/classifier_builder.hpp"

#include <stdexcept>
#include <utility>

#include "classification/classifiers/knn_classifier.hpp"
#include "classification/classifiers/naive_bayes_classifier.hpp"
#include "classification/classifiers/parzen_window_classifier.hpp"

namespace classification {

namespace {

TuningOptions MakeTuningOptions(const RunConfiguration& configuration) {
  return {.fold_count = configuration.fold_count,
          .score = configuration.cv_score,
          .seed = configuration.seed,
          .thread_count = configuration.thread_count,
          .sample_size = configuration.tuning_sample_size};
}

BuiltClassifier BuildNeighborClassifier(const RunConfiguration& configuration,
                                        const TuningData& data) {
  const MetricPtr metric =
      MakeMetric(configuration.metric.value_or(MetricKind::kEuclidean), data.features);
  const WeightKind weight_kind =
      configuration.algorithm == AlgorithmKind::kKnn
          ? WeightKind::kUniform
          : configuration.weight.value_or(WeightKind::kInverse);
  const NeighborWeightPtr weight = MakeWeight(weight_kind);

  BuiltClassifier built;
  std::size_t neighbor_count = 0;
  if (configuration.neighbor_count) {
    neighbor_count = *configuration.neighbor_count;
  } else {
    TuningResult tuned =
        TuneNeighborCount(data, *metric, *weight, configuration.max_neighbors, MakeTuningOptions(configuration));
    neighbor_count = static_cast<std::size_t>(tuned.best_parameter);
    built.tuning = TuningSummary{"k", std::move(tuned)};
  }
  built.classifier = std::make_unique<KnnClassifier>(neighbor_count, metric, weight);
  return built;
}

BuiltClassifier BuildParzenClassifier(const RunConfiguration& configuration, const TuningData& data) {
  const WindowShape shape = configuration.window_shape.value_or(WindowShape::kSquare);
  const MetricPtr metric = MakeMetric(MetricOfShape(shape), data.features);
  const WindowKernelPtr kernel = MakeKernel(configuration.kernel.value_or(KernelKind::kRectangular));
  const TuningOptions tuning_options = MakeTuningOptions(configuration);

  BuiltClassifier built;
  WindowWidthPtr width;
  if (configuration.window_mode.value_or(WindowMode::kFixed) == WindowMode::kAdaptive) {
    std::size_t neighbor_count = 0;
    if (configuration.neighbor_count) {
      neighbor_count = *configuration.neighbor_count;
    } else {
      TuningResult tuned = TuneAdaptiveWindowNeighborCount(data, *metric, *kernel,
                                                           configuration.max_neighbors, tuning_options);
      neighbor_count = static_cast<std::size_t>(tuned.best_parameter);
      built.tuning = TuningSummary{"k", std::move(tuned)};
    }
    width = std::make_shared<NeighborDistanceWindowWidth>(neighbor_count);
  } else if (configuration.window_width) {
    width = std::make_shared<FixedWindowWidth>(*configuration.window_width);
  } else {
    std::pair<double, double> range = SuggestWidthRange(data.features, *metric, configuration.seed);
    range.first = configuration.width_min.value_or(range.first);
    range.second = configuration.width_max.value_or(range.second);
    const ScalarOptimizerPtr optimizer =
        MakeOptimizer(configuration.width_optimizer.value_or(OptimizerKind::kGoldenSection));
    TuningResult tuned = TuneWindowWidth(data, *metric, *kernel, *optimizer, range, tuning_options);
    width = std::make_shared<FixedWindowWidth>(tuned.best_parameter);
    built.tuning = TuningSummary{"window width", std::move(tuned)};
  }
  built.classifier = std::make_unique<ParzenWindowClassifier>(kernel, width, metric);
  return built;
}

BuiltClassifier BuildBayesClassifier(const RunConfiguration& configuration) {
  const LikelihoodKind kind = configuration.likelihood.value_or(
      configuration.text_column ? LikelihoodKind::kBernoulli : LikelihoodKind::kGaussian);
  BuiltClassifier built;
  built.classifier = std::make_unique<NaiveBayesClassifier>(
      MakeLikelihood(kind, configuration.smoothing.value_or(1.0)));
  return built;
}

}

BuiltClassifier BuildClassifier(const RunConfiguration& configuration, const Matrix& training_features,
                                std::span<const int> training_classes, std::size_t class_count) {
  const TuningData data{training_features, training_classes, class_count};
  switch (configuration.algorithm) {
    case AlgorithmKind::kKnn:
    case AlgorithmKind::kWeightedKnn:
      return BuildNeighborClassifier(configuration, data);
    case AlgorithmKind::kParzen:
      return BuildParzenClassifier(configuration, data);
    case AlgorithmKind::kNaiveBayes:
      return BuildBayesClassifier(configuration);
  }
  std::unreachable();
}

}
