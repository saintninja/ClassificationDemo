#pragma once

#include <optional>
#include <string_view>

#include "classification/distance/metric_factory.hpp"

namespace classification {

enum class WindowShape { kSquare, kRound, kDiamond, kEllipse };
enum class WindowMode { kFixed, kAdaptive };

[[nodiscard]] std::optional<WindowShape> ParseWindowShape(std::string_view name);
[[nodiscard]] std::optional<WindowMode> ParseWindowMode(std::string_view name);
[[nodiscard]] MetricKind MetricOfShape(WindowShape shape);

}
