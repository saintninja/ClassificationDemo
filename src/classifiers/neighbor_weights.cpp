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
#include "classification/classifiers/neighbor_weights.hpp"

#include <cmath>
#include <utility>

namespace classification {

namespace {

constexpr double kDistanceFloor = 1e-9;

}

double UniformWeight::Weight(double, const NeighborContext&) const { return 1.0; }

double InverseDistanceWeight::Weight(double distance, const NeighborContext&) const {
  return 1.0 / (distance + kDistanceFloor);
}

double InverseSquareDistanceWeight::Weight(double distance, const NeighborContext&) const {
  return 1.0 / (distance * distance + kDistanceFloor);
}

double GaussianWeight::Weight(double distance, const NeighborContext& context) const {
  if (context.farthest_distance <= 0.0) {
    return 1.0;
  }
  const double scaled = distance / context.farthest_distance;
  return std::exp(-0.5 * scaled * scaled);
}

double DudaniWeight::Weight(double distance, const NeighborContext& context) const {
  const double spread = context.farthest_distance - context.nearest_distance;
  if (spread <= 0.0) {
    return 1.0;
  }
  return (context.farthest_distance - distance) / spread;
}

double RankWeight::Weight(double, const NeighborContext& context) const {
  return static_cast<double>(context.neighbor_count - context.rank) /
         static_cast<double>(context.neighbor_count);
}

std::optional<WeightKind> ParseWeightKind(std::string_view name) {
  if (name == "uniform") return WeightKind::kUniform;
  if (name == "inverse") return WeightKind::kInverse;
  if (name == "inverse-square") return WeightKind::kInverseSquare;
  if (name == "gaussian") return WeightKind::kGaussian;
  if (name == "dudani") return WeightKind::kDudani;
  if (name == "rank") return WeightKind::kRank;
  return std::nullopt;
}

NeighborWeightPtr MakeWeight(WeightKind kind) {
  switch (kind) {
    case WeightKind::kUniform:
      return std::make_shared<UniformWeight>();
    case WeightKind::kInverse:
      return std::make_shared<InverseDistanceWeight>();
    case WeightKind::kInverseSquare:
      return std::make_shared<InverseSquareDistanceWeight>();
    case WeightKind::kGaussian:
      return std::make_shared<GaussianWeight>();
    case WeightKind::kDudani:
      return std::make_shared<DudaniWeight>();
    case WeightKind::kRank:
      return std::make_shared<RankWeight>();
  }
  std::unreachable();
}

}
