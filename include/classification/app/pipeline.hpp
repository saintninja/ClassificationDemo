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
#include <string>
#include <vector>

#include "classification/app/classifier_builder.hpp"
#include "classification/app/run_configuration.hpp"
#include "classification/core/result.hpp"
#include "classification/evaluation/classification_report.hpp"

namespace classification {

struct PipelineOutcome {
  std::string classifier_description;
  std::string feature_description;
  std::vector<std::string> class_names;
  std::size_t training_size = 0;
  std::size_t test_size = 0;
  std::size_t feature_count = 0;
  std::size_t skipped_row_count = 0;
  std::size_t fallback_count = 0;
  std::optional<TuningSummary> tuning;
  ClassificationReport report;
  double tuning_and_fit_milliseconds = 0.0;
  double prediction_milliseconds = 0.0;
};

[[nodiscard]] Result<PipelineOutcome> RunPipeline(const RunConfiguration& configuration);

}
