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
#include "classification/classifiers/window_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <utility>
#include <vector>

namespace classification {

double RectangularKernel::Weight(double scaled_distance) const {
  return scaled_distance < 1.0 ? 1.0 : 0.0;
}

double TriangularKernel::Weight(double scaled_distance) const {
  return scaled_distance < 1.0 ? 1.0 - scaled_distance : 0.0;
}

double EpanechnikovKernel::Weight(double scaled_distance) const {
  return scaled_distance < 1.0 ? 1.0 - scaled_distance * scaled_distance : 0.0;
}

double QuarticKernel::Weight(double scaled_distance) const {
  if (scaled_distance >= 1.0) {
    return 0.0;
  }
  const double inner = 1.0 - scaled_distance * scaled_distance;
  return inner * inner;
}

double GaussianKernel::Weight(double scaled_distance) const {
  return std::exp(-0.5 * scaled_distance * scaled_distance);
}

std::optional<KernelKind> ParseKernelKind(std::string_view name) {
  if (name == "rectangular") return KernelKind::kRectangular;
  if (name == "triangular") return KernelKind::kTriangular;
  if (name == "epanechnikov") return KernelKind::kEpanechnikov;
  if (name == "quartic") return KernelKind::kQuartic;
  if (name == "gaussian") return KernelKind::kGaussian;
  return std::nullopt;
}

WindowKernelPtr MakeKernel(KernelKind kind) {
  switch (kind) {
    case KernelKind::kRectangular:
      return std::make_shared<RectangularKernel>();
    case KernelKind::kTriangular:
      return std::make_shared<TriangularKernel>();
    case KernelKind::kEpanechnikov:
      return std::make_shared<EpanechnikovKernel>();
    case KernelKind::kQuartic:
      return std::make_shared<QuarticKernel>();
    case KernelKind::kGaussian:
      return std::make_shared<GaussianKernel>();
  }
  std::unreachable();
}

FixedWindowWidth::FixedWindowWidth(double width) : width_(width) {
  if (!(width_ > 0.0)) {
    throw std::invalid_argument("window width must be positive");
  }
}

double FixedWindowWidth::Width(std::span<const double>) const { return width_; }

std::string FixedWindowWidth::Describe() const { return std::format("fixed width {:.6g}", width_); }

NeighborDistanceWindowWidth::NeighborDistanceWindowWidth(std::size_t neighbor_count)
    : neighbor_count_(neighbor_count) {
  if (neighbor_count_ == 0) {
    throw std::invalid_argument("the number of neighbors defining the window must be positive");
  }
}

double NeighborDistanceWindowWidth::Width(std::span<const double> distances) const {
  std::vector<double> scratch(distances.begin(), distances.end());
  const std::size_t position = std::min(neighbor_count_, scratch.size() - 1);
  std::ranges::nth_element(scratch, scratch.begin() + static_cast<std::ptrdiff_t>(position));
  return scratch[position];
}

std::string NeighborDistanceWindowWidth::Describe() const {
  return std::format("adaptive width: distance to the neighbor number {}", neighbor_count_ + 1);
}

}
