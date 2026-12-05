#pragma once

#include "classification/distance/distance_metric.hpp"

namespace classification {

class ChebyshevDistance final : public DistanceMetric {
 public:
  [[nodiscard]] double Distance(Point first, Point second) const override;
  [[nodiscard]] std::string_view Name() const override { return "chebyshev"; }
};

}
