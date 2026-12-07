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

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace classification {

struct OptimizationResult {
  double argument = 0.0;
  double value = 0.0;
  std::size_t evaluations = 0;
};

class ScalarOptimizer {
 public:
  virtual ~ScalarOptimizer() = default;

  [[nodiscard]] virtual OptimizationResult Maximize(const std::function<double(double)>& objective,
                                                    double lower_bound, double upper_bound) const = 0;
  [[nodiscard]] virtual std::string Name() const = 0;
};

using ScalarOptimizerPtr = std::shared_ptr<const ScalarOptimizer>;

class GridSearchOptimizer final : public ScalarOptimizer {
 public:
  explicit GridSearchOptimizer(std::size_t point_count = 40);

  [[nodiscard]] OptimizationResult Maximize(const std::function<double(double)>& objective,
                                            double lower_bound, double upper_bound) const override;
  [[nodiscard]] std::string Name() const override;

 private:
  std::size_t point_count_;
};

class GoldenSectionOptimizer final : public ScalarOptimizer {
 public:
  GoldenSectionOptimizer(std::size_t coarse_point_count = 15, double log_tolerance = 1e-3,
                         std::size_t max_iterations = 40);

  [[nodiscard]] OptimizationResult Maximize(const std::function<double(double)>& objective,
                                            double lower_bound, double upper_bound) const override;
  [[nodiscard]] std::string Name() const override;

 private:
  std::size_t coarse_point_count_;
  double log_tolerance_;
  std::size_t max_iterations_;
};

enum class OptimizerKind { kGridSearch, kGoldenSection };

[[nodiscard]] std::optional<OptimizerKind> ParseOptimizerKind(std::string_view name);
[[nodiscard]] ScalarOptimizerPtr MakeOptimizer(OptimizerKind kind);

}
