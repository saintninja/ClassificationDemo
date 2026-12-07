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
#include "classification/classifiers/likelihood_models.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace classification {

namespace {

std::vector<std::size_t> ClassSizes(std::span<const int> classes, std::size_t class_count) {
  std::vector<std::size_t> sizes(class_count, 0);
  for (const int class_index : classes) {
    ++sizes[static_cast<std::size_t>(class_index)];
  }
  return sizes;
}

}

GaussianLikelihood::GaussianLikelihood(double variance_smoothing)
    : variance_smoothing_(variance_smoothing) {
  if (!(variance_smoothing_ > 0.0)) {
    throw std::invalid_argument("variance smoothing must be positive");
  }
}

void GaussianLikelihood::Fit(const Matrix& features, std::span<const int> classes,
                             std::size_t class_count) {
  const std::size_t feature_count = features.ColumnCount();
  const std::vector<std::size_t> sizes = ClassSizes(classes, class_count);
  means_ = Matrix(class_count, feature_count);
  variances_ = Matrix(class_count, feature_count);

  for (std::size_t object = 0; object < features.RowCount(); ++object) {
    const auto class_index = static_cast<std::size_t>(classes[object]);
    for (std::size_t feature = 0; feature < feature_count; ++feature) {
      means_(class_index, feature) += features(object, feature);
    }
  }
  for (std::size_t class_index = 0; class_index < class_count; ++class_index) {
    for (std::size_t feature = 0; feature < feature_count; ++feature) {
      means_(class_index, feature) /= static_cast<double>(std::max<std::size_t>(1, sizes[class_index]));
    }
  }
  for (std::size_t object = 0; object < features.RowCount(); ++object) {
    const auto class_index = static_cast<std::size_t>(classes[object]);
    for (std::size_t feature = 0; feature < feature_count; ++feature) {
      const double deviation = features(object, feature) - means_(class_index, feature);
      variances_(class_index, feature) += deviation * deviation;
    }
  }
  for (std::size_t class_index = 0; class_index < class_count; ++class_index) {
    for (std::size_t feature = 0; feature < feature_count; ++feature) {
      variances_(class_index, feature) /= static_cast<double>(std::max<std::size_t>(1, sizes[class_index]));
    }
  }

  double largest_feature_variance = 0.0;
  for (std::size_t feature = 0; feature < feature_count; ++feature) {
    double mean = 0.0;
    for (std::size_t object = 0; object < features.RowCount(); ++object) {
      mean += features(object, feature);
    }
    mean /= static_cast<double>(features.RowCount());
    double variance = 0.0;
    for (std::size_t object = 0; object < features.RowCount(); ++object) {
      variance += (features(object, feature) - mean) * (features(object, feature) - mean);
    }
    largest_feature_variance = std::max(largest_feature_variance, variance / static_cast<double>(features.RowCount()));
  }
  const double floor = variance_smoothing_ * std::max(largest_feature_variance, 1e-300);
  for (std::size_t class_index = 0; class_index < class_count; ++class_index) {
    for (std::size_t feature = 0; feature < feature_count; ++feature) {
      variances_(class_index, feature) += floor;
    }
  }
}

double GaussianLikelihood::LogLikelihood(Point object, std::size_t class_index) const {
  double log_likelihood = 0.0;
  for (std::size_t feature = 0; feature < object.size(); ++feature) {
    const double variance = variances_(class_index, feature);
    const double deviation = object[feature] - means_(class_index, feature);
    log_likelihood -= 0.5 * (std::log(2.0 * std::numbers::pi * variance) + deviation * deviation / variance);
  }
  return log_likelihood;
}

BernoulliLikelihood::BernoulliLikelihood(double smoothing) : smoothing_(smoothing) {
  if (!(smoothing_ > 0.0)) {
    throw std::invalid_argument("smoothing must be positive");
  }
}

void BernoulliLikelihood::Fit(const Matrix& features, std::span<const int> classes,
                              std::size_t class_count) {
  const std::size_t feature_count = features.ColumnCount();
  const std::vector<std::size_t> sizes = ClassSizes(classes, class_count);
  Matrix presence_counts(class_count, feature_count);
  for (std::size_t object = 0; object < features.RowCount(); ++object) {
    const auto class_index = static_cast<std::size_t>(classes[object]);
    for (std::size_t feature = 0; feature < feature_count; ++feature) {
      if (features(object, feature) > 0.5) {
        presence_counts(class_index, feature) += 1.0;
      }
    }
  }

  log_presence_ = Matrix(class_count, feature_count);
  log_absence_ = Matrix(class_count, feature_count);
  baseline_.assign(class_count, 0.0);
  for (std::size_t class_index = 0; class_index < class_count; ++class_index) {
    for (std::size_t feature = 0; feature < feature_count; ++feature) {
      const double probability = (presence_counts(class_index, feature) + smoothing_) /
                                 (static_cast<double>(sizes[class_index]) + 2.0 * smoothing_);
      log_presence_(class_index, feature) = std::log(probability);
      log_absence_(class_index, feature) = std::log1p(-probability);
      baseline_[class_index] += log_absence_(class_index, feature);
    }
  }
}

double BernoulliLikelihood::LogLikelihood(Point object, std::size_t class_index) const {
  double log_likelihood = baseline_[class_index];
  for (std::size_t feature = 0; feature < object.size(); ++feature) {
    if (object[feature] > 0.5) {
      log_likelihood += log_presence_(class_index, feature) - log_absence_(class_index, feature);
    }
  }
  return log_likelihood;
}

std::optional<LikelihoodKind> ParseLikelihoodKind(std::string_view name) {
  if (name == "gaussian") return LikelihoodKind::kGaussian;
  if (name == "bernoulli") return LikelihoodKind::kBernoulli;
  return std::nullopt;
}

std::unique_ptr<LikelihoodModel> MakeLikelihood(LikelihoodKind kind, double smoothing) {
  switch (kind) {
    case LikelihoodKind::kGaussian:
      return std::make_unique<GaussianLikelihood>();
    case LikelihoodKind::kBernoulli:
      return std::make_unique<BernoulliLikelihood>(smoothing);
  }
  std::unreachable();
}

}
