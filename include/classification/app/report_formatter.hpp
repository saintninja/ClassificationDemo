#pragma once

#include <string>

#include "classification/app/pipeline.hpp"

namespace classification {

[[nodiscard]] std::string FormatOutcome(const PipelineOutcome& outcome);

}
