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
#include "classification/app/window_options.hpp"

#include <utility>

namespace classification {

std::optional<WindowShape> ParseWindowShape(std::string_view name) {
  if (name == "square") return WindowShape::kSquare;
  if (name == "round") return WindowShape::kRound;
  if (name == "diamond") return WindowShape::kDiamond;
  if (name == "ellipse") return WindowShape::kEllipse;
  return std::nullopt;
}

std::optional<WindowMode> ParseWindowMode(std::string_view name) {
  if (name == "fixed") return WindowMode::kFixed;
  if (name == "adaptive") return WindowMode::kAdaptive;
  return std::nullopt;
}

MetricKind MetricOfShape(WindowShape shape) {
  switch (shape) {
    case WindowShape::kSquare:
      return MetricKind::kChebyshev;
    case WindowShape::kRound:
      return MetricKind::kEuclidean;
    case WindowShape::kDiamond:
      return MetricKind::kManhattan;
    case WindowShape::kEllipse:
      return MetricKind::kMahalanobis;
  }
  std::unreachable();
}

}
