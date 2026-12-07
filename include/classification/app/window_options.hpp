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
