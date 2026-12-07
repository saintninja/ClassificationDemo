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
#include "classification/optimization/scalar_optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <utility>

namespace classification {

namespace {

class BestPointTracker {
 public:
  explicit BestPointTracker(const std::function<double(double)>& objective) : objective_(objective) {}

  double EvaluateAtLogArgument(double log_argument) {
    const double argument = std::exp(log_argument);
    const double value = objective_(argument);
    ++result_.evaluations;
    if (result_.evaluations == 1 || value > result_.value) {
      result_.argument = argument;
      result_.value = value;
    }
    return value;
  }

  [[nodiscard]] const OptimizationResult& Result() const { return result_; }

 private:
  const std::function<double(double)>& objective_;
  OptimizationResult result_;
};

void RequirePositiveInterval(double lower_bound, double upper_bound) {
  if (!(lower_bound > 0.0) || !(upper_bound > lower_bound)) {
    throw std::invalid_argument("the search interval must satisfy 0 < lower < upper");
  }
}

}

GridSearchOptimizer::GridSearchOptimizer(std::size_t point_count) : point_count_(point_count) {
  if (point_count_ < 2) {
    throw std::invalid_argument("grid search needs at least two points");
  }
}

OptimizationResult GridSearchOptimizer::Maximize(const std::function<double(double)>& objective,
                                                 double lower_bound, double upper_bound) const {
  RequirePositiveInterval(lower_bound, upper_bound);
  BestPointTracker tracker(objective);
  const double log_lower = std::log(lower_bound);
  const double log_step = (std::log(upper_bound) - log_lower) / static_cast<double>(point_count_ - 1);
  for (std::size_t point = 0; point < point_count_; ++point) {
    tracker.EvaluateAtLogArgument(log_lower + log_step * static_cast<double>(point));
  }
  return tracker.Result();
}

std::string GridSearchOptimizer::Name() const {
  return std::format("grid search over {} logarithmically spaced points", point_count_);
}

GoldenSectionOptimizer::GoldenSectionOptimizer(std::size_t coarse_point_count, double log_tolerance,
                                               std::size_t max_iterations)
    : coarse_point_count_(coarse_point_count),
      log_tolerance_(log_tolerance),
      max_iterations_(max_iterations) {
  if (coarse_point_count_ < 3 || !(log_tolerance_ > 0.0) || max_iterations_ == 0) {
    throw std::invalid_argument("invalid golden section search parameters");
  }
}

OptimizationResult GoldenSectionOptimizer::Maximize(const std::function<double(double)>& objective,
                                                    double lower_bound, double upper_bound) const {
  RequirePositiveInterval(lower_bound, upper_bound);
  BestPointTracker tracker(objective);

  const double log_lower = std::log(lower_bound);
  const double log_step =
      (std::log(upper_bound) - log_lower) / static_cast<double>(coarse_point_count_ - 1);
  std::size_t best_point = 0;
  double best_value = 0.0;
  for (std::size_t point = 0; point < coarse_point_count_; ++point) {
    const double value = tracker.EvaluateAtLogArgument(log_lower + log_step * static_cast<double>(point));
    if (point == 0 || value > best_value) {
      best_value = value;
      best_point = point;
    }
  }

  const std::size_t left_point = best_point == 0 ? 0 : best_point - 1;
  const std::size_t right_point = std::min(best_point + 1, coarse_point_count_ - 1);
  double left = log_lower + log_step * static_cast<double>(left_point);
  double right = log_lower + log_step * static_cast<double>(right_point);

  constexpr double kInverseGoldenRatio = 0.6180339887498949;
  double inner_left = right - kInverseGoldenRatio * (right - left);
  double inner_right = left + kInverseGoldenRatio * (right - left);
  double value_left = tracker.EvaluateAtLogArgument(inner_left);
  double value_right = tracker.EvaluateAtLogArgument(inner_right);
  for (std::size_t iteration = 0; iteration < max_iterations_ && right - left > log_tolerance_; ++iteration) {
    if (value_left >= value_right) {
      right = inner_right;
      inner_right = inner_left;
      value_right = value_left;
      inner_left = right - kInverseGoldenRatio * (right - left);
      value_left = tracker.EvaluateAtLogArgument(inner_left);
    } else {
      left = inner_left;
      inner_left = inner_right;
      value_left = value_right;
      inner_right = left + kInverseGoldenRatio * (right - left);
      value_right = tracker.EvaluateAtLogArgument(inner_right);
    }
  }
  return tracker.Result();
}

std::string GoldenSectionOptimizer::Name() const {
  return std::format("golden section search (coarse grid of {} points, then refinement)",
                     coarse_point_count_);
}

std::optional<OptimizerKind> ParseOptimizerKind(std::string_view name) {
  if (name == "grid") return OptimizerKind::kGridSearch;
  if (name == "golden") return OptimizerKind::kGoldenSection;
  return std::nullopt;
}

ScalarOptimizerPtr MakeOptimizer(OptimizerKind kind) {
  switch (kind) {
    case OptimizerKind::kGridSearch:
      return std::make_shared<GridSearchOptimizer>();
    case OptimizerKind::kGoldenSection:
      return std::make_shared<GoldenSectionOptimizer>();
  }
  std::unreachable();
}

}
