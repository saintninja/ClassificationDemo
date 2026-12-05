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
