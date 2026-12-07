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
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "classification/core/matrix.hpp"

namespace classification {

class LikelihoodModel {
 public:
  virtual ~LikelihoodModel() = default;

  virtual void Fit(const Matrix& features, std::span<const int> classes, std::size_t class_count) = 0;
  [[nodiscard]] virtual double LogLikelihood(Point object, std::size_t class_index) const = 0;
  [[nodiscard]] virtual std::string Name() const = 0;
};

class GaussianLikelihood final : public LikelihoodModel {
 public:
  explicit GaussianLikelihood(double variance_smoothing = 1e-9);

  void Fit(const Matrix& features, std::span<const int> classes, std::size_t class_count) override;
  [[nodiscard]] double LogLikelihood(Point object, std::size_t class_index) const override;
  [[nodiscard]] std::string Name() const override { return "gaussian"; }

 private:
  double variance_smoothing_;
  Matrix means_;
  Matrix variances_;
};

class BernoulliLikelihood final : public LikelihoodModel {
 public:
  explicit BernoulliLikelihood(double smoothing = 1.0);

  void Fit(const Matrix& features, std::span<const int> classes, std::size_t class_count) override;
  [[nodiscard]] double LogLikelihood(Point object, std::size_t class_index) const override;
  [[nodiscard]] std::string Name() const override { return "bernoulli"; }

 private:
  double smoothing_;
  Matrix log_presence_;
  Matrix log_absence_;
  std::vector<double> baseline_;
};

enum class LikelihoodKind { kGaussian, kBernoulli };

[[nodiscard]] std::optional<LikelihoodKind> ParseLikelihoodKind(std::string_view name);
[[nodiscard]] std::unique_ptr<LikelihoodModel> MakeLikelihood(LikelihoodKind kind, double smoothing);

}
