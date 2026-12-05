#pragma once

#include <span>
#include <string_view>

#include "classification/app/run_configuration.hpp"
#include "classification/core/result.hpp"

namespace classification {

[[nodiscard]] Result<RunConfiguration> ParseCommandLine(std::span<const std::string_view> arguments);
[[nodiscard]] std::string_view UsageText();

}
