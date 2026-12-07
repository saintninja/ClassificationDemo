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
#include "classification/tuning/parameter_tuning.hpp"

#include <algorithm>
#include <format>
#include <numeric>
#include <random>
#include <stdexcept>

#include "classification/classifiers/neighbor_search.hpp"
#include "classification/classifiers/voting.hpp"
#include "classification/core/linear_algebra.hpp"
#include "classification/core/parallel.hpp"
#include "classification/tuning/cross_validation.hpp"

namespace classification {

namespace {

constexpr std::size_t kMaximumCachedDistances = 250'000'000;

struct FoldView {
  std::vector<std::size_t> train_rows;
  std::vector<int> train_classes;
  std::vector<std::size_t> validation_rows;
  std::vector<int> validation_classes;
};

std::vector<FoldView> BuildFoldViews(const TuningData& data, const TuningOptions& options) {
  const std::vector<std::size_t> subset =
      StratifiedSubsetPositions(data.classes, options.sample_size, options.seed);
  std::vector<int> subset_classes;
  subset_classes.reserve(subset.size());
  for (const std::size_t row : subset) {
    subset_classes.push_back(data.classes[row]);
  }

  std::vector<FoldView> views;
  for (const Fold& fold : StratifiedFolds(subset_classes, options.fold_count, options.seed)) {
    FoldView view;
    for (const std::size_t position : fold.train_positions) {
      view.train_rows.push_back(subset[position]);
      view.train_classes.push_back(subset_classes[position]);
    }
    for (const std::size_t position : fold.validation_positions) {
      view.validation_rows.push_back(subset[position]);
      view.validation_classes.push_back(subset_classes[position]);
    }
    views.push_back(std::move(view));
  }
  return views;
}

std::size_t SmallestTrainSize(const std::vector<FoldView>& views) {
  std::size_t smallest = views.front().train_rows.size();
  for (const FoldView& view : views) {
    smallest = std::min(smallest, view.train_rows.size());
  }
  return smallest;
}

TuningResult PickBestCandidate(std::vector<ScoredCandidate> candidates, std::string method,
                               std::size_t evaluations) {
  TuningResult result;
  result.candidates = std::move(candidates);
  result.best_parameter = result.candidates.front().parameter;
  result.best_score = result.candidates.front().score;
  for (const ScoredCandidate& candidate : result.candidates) {
    if (candidate.score > result.best_score) {
      result.best_parameter = candidate.parameter;
      result.best_score = candidate.score;
    }
  }
  result.method = std::move(method);
  result.evaluations = evaluations;
  return result;
}

template <typename PredictAtParameter>
TuningResult TuneIntegerParameter(const TuningData& data, std::size_t max_parameter,
                                  const TuningOptions& options, std::string method,
                                  const PredictAtParameter& predict_for_validation_object) {
  const std::vector<FoldView> views = BuildFoldViews(data, options);
  const std::size_t largest_parameter = std::min(max_parameter, SmallestTrainSize(views) - 1);
  if (largest_parameter == 0) {
    throw std::invalid_argument("the training set is too small for cross-validation");
  }

  std::vector<ConfusionMatrix> confusions(largest_parameter, ConfusionMatrix(data.class_count));
  for (const FoldView& view : views) {
    std::vector<std::vector<int>> predicted(largest_parameter,
                                            std::vector<int>(view.validation_rows.size(), 0));
    ParallelForRanges(view.validation_rows.size(), options.thread_count, [&](std::size_t begin, std::size_t end) {
      for (std::size_t object = begin; object < end; ++object) {
        const std::vector<double> distances =
            predict_for_validation_object.DistancesFor(view, view.validation_rows[object]);
        for (std::size_t parameter = 1; parameter <= largest_parameter; ++parameter) {
          predicted[parameter - 1][object] =
              predict_for_validation_object.Predict(view, distances, parameter).predicted_class;
        }
      }
    });
    for (std::size_t parameter = 0; parameter < largest_parameter; ++parameter) {
      for (std::size_t object = 0; object < view.validation_rows.size(); ++object) {
        confusions[parameter].Add(view.validation_classes[object], predicted[parameter][object]);
      }
    }
  }

  std::vector<ScoredCandidate> candidates;
  for (std::size_t parameter = 1; parameter <= largest_parameter; ++parameter) {
    candidates.push_back({static_cast<double>(parameter), Score(confusions[parameter - 1], options.score)});
  }
  return PickBestCandidate(std::move(candidates), std::move(method), largest_parameter);
}

struct NeighborVoter {
  const TuningData& data;
  const DistanceMetric& metric;
  const NeighborWeight& weight;

  [[nodiscard]] std::vector<double> DistancesFor(const FoldView& view, std::size_t row) const {
    return DistancesToRows(data.features.Row(row), data.features, view.train_rows, metric);
  }

  [[nodiscard]] Prediction Predict(const FoldView& view, const std::vector<double>& distances,
                                   std::size_t neighbor_count) const {
    const std::vector<Neighbor> neighbors = SelectNearest(distances, neighbor_count);
    return VoteByNeighbors(neighbors, view.train_classes, data.class_count, weight);
  }
};

struct AdaptiveWindowVoter {
  const TuningData& data;
  const DistanceMetric& metric;
  const WindowKernel& kernel;

  [[nodiscard]] std::vector<double> DistancesFor(const FoldView& view, std::size_t row) const {
    return DistancesToRows(data.features.Row(row), data.features, view.train_rows, metric);
  }

  [[nodiscard]] Prediction Predict(const FoldView& view, const std::vector<double>& distances,
                                   std::size_t neighbor_count) const {
    const double width = NeighborDistanceWindowWidth(neighbor_count).Width(distances);
    return VoteByWindow(distances, view.train_classes, ClassPriors(view.train_classes, data.class_count),
                        kernel, width);
  }
};

struct CachedFold {
  FoldView view;
  std::vector<float> distances;
  std::vector<double> priors;
};

}

TuningResult TuneNeighborCount(const TuningData& data, const DistanceMetric& metric,
                               const NeighborWeight& weight, std::size_t max_neighbors,
                               const TuningOptions& options) {
  return TuneIntegerParameter(
      data, max_neighbors, options,
      std::format("{}-fold cross-validation over k = 1..{}", options.fold_count, max_neighbors),
      NeighborVoter{data, metric, weight});
}

TuningResult TuneAdaptiveWindowNeighborCount(const TuningData& data, const DistanceMetric& metric,
                                             const WindowKernel& kernel, std::size_t max_neighbors,
                                             const TuningOptions& options) {
  return TuneIntegerParameter(
      data, max_neighbors, options,
      std::format("{}-fold cross-validation over k = 1..{}", options.fold_count, max_neighbors),
      AdaptiveWindowVoter{data, metric, kernel});
}

TuningResult TuneWindowWidth(const TuningData& data, const DistanceMetric& metric,
                             const WindowKernel& kernel, const ScalarOptimizer& optimizer,
                             std::pair<double, double> width_range, const TuningOptions& options) {
  std::vector<CachedFold> folds;
  std::size_t cached_distances = 0;
  for (FoldView& view : BuildFoldViews(data, options)) {
    cached_distances += view.validation_rows.size() * view.train_rows.size();
    if (cached_distances > kMaximumCachedDistances) {
      throw std::invalid_argument(
          "too many objects for the window width search; limit them with --tuning-sample");
    }
    CachedFold fold;
    fold.priors = ClassPriors(view.train_classes, data.class_count);
    fold.distances.resize(view.validation_rows.size() * view.train_rows.size());
    const std::size_t train_size = view.train_rows.size();
    ParallelForRanges(view.validation_rows.size(), options.thread_count, [&](std::size_t begin, std::size_t end) {
      for (std::size_t object = begin; object < end; ++object) {
        const std::vector<double> row_distances =
            DistancesToRows(data.features.Row(view.validation_rows[object]), data.features,
                            view.train_rows, metric);
        std::ranges::copy(row_distances, fold.distances.begin() + static_cast<std::ptrdiff_t>(object * train_size));
      }
    });
    fold.view = std::move(view);
    folds.push_back(std::move(fold));
  }

  std::vector<ScoredCandidate> evaluated;
  const auto objective = [&](double width) {
    ConfusionMatrix confusion(data.class_count);
    for (const CachedFold& fold : folds) {
      const std::size_t train_size = fold.view.train_rows.size();
      std::vector<int> predicted(fold.view.validation_rows.size(), 0);
      ParallelForRanges(predicted.size(), options.thread_count, [&](std::size_t begin, std::size_t end) {
        std::vector<double> row(train_size);
        for (std::size_t object = begin; object < end; ++object) {
          const auto first = fold.distances.begin() + static_cast<std::ptrdiff_t>(object * train_size);
          std::copy(first, first + static_cast<std::ptrdiff_t>(train_size), row.begin());
          predicted[object] =
              VoteByWindow(row, fold.view.train_classes, fold.priors, kernel, width).predicted_class;
        }
      });
      for (std::size_t object = 0; object < predicted.size(); ++object) {
        confusion.Add(fold.view.validation_classes[object], predicted[object]);
      }
    }
    const double score = Score(confusion, options.score);
    evaluated.push_back({width, score});
    return score;
  };

  const OptimizationResult optimum = optimizer.Maximize(objective, width_range.first, width_range.second);
  std::ranges::sort(evaluated, {}, &ScoredCandidate::parameter);
  TuningResult result;
  result.best_parameter = optimum.argument;
  result.best_score = optimum.value;
  result.candidates = std::move(evaluated);
  result.method = std::format("{}-fold cross-validation, {} on [{:.6g}, {:.6g}]", options.fold_count,
                              optimizer.Name(), width_range.first, width_range.second);
  result.evaluations = optimum.evaluations;
  return result;
}

std::pair<double, double> SuggestWidthRange(const Matrix& features, const DistanceMetric& metric,
                                            std::uint64_t seed) {
  constexpr std::size_t kQueryCount = 200;
  constexpr std::size_t kReferenceCount = 2000;
  std::mt19937_64 random_engine(seed);
  std::vector<std::size_t> rows(features.RowCount());
  std::iota(rows.begin(), rows.end(), std::size_t{0});
  std::ranges::shuffle(rows, random_engine);
  const std::vector<std::size_t> references(rows.begin(), rows.begin() + static_cast<std::ptrdiff_t>(std::min(kReferenceCount, rows.size())));
  const std::size_t query_count = std::min(kQueryCount, rows.size());

  std::vector<double> nearest_positive;
  std::vector<double> all_positive;
  for (std::size_t query = 0; query < query_count; ++query) {
    double nearest = 0.0;
    for (const double distance : DistancesToRows(features.Row(rows[query]), features, references, metric)) {
      if (distance <= 0.0) {
        continue;
      }
      all_positive.push_back(distance);
      nearest = nearest == 0.0 ? distance : std::min(nearest, distance);
    }
    if (nearest > 0.0) {
      nearest_positive.push_back(nearest);
    }
  }
  if (all_positive.empty()) {
    throw std::invalid_argument("all training objects coincide: the window width cannot be tuned");
  }

  const auto quantile = [](std::vector<double>& values, double fraction) {
    const auto position = values.begin() + static_cast<std::ptrdiff_t>(fraction * static_cast<double>(values.size() - 1));
    std::ranges::nth_element(values, position);
    return *position;
  };
  double lower = 0.5 * quantile(nearest_positive, 0.1);
  double upper = quantile(all_positive, 0.5);
  if (!(upper > lower)) {
    upper = lower * 2.0;
  }
  return {lower, upper};
}

}
