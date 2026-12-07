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
#include <algorithm>
#include <iostream>
#include <string_view>
#include <vector>

#include "classification/app/command_line.hpp"
#include "classification/app/pipeline.hpp"
#include "classification/app/report_formatter.hpp"

int main(int argument_count, char** argument_values) {
  const std::vector<std::string_view> arguments(argument_values + 1, argument_values + argument_count);
  const bool help_requested =
      arguments.empty() || std::ranges::find(arguments, "--help") != arguments.end();
  if (help_requested) {
    std::cout << classification::UsageText();
    return 0;
  }

  const auto configuration = classification::ParseCommandLine(arguments);
  if (!configuration) {
    std::cerr << "Error: " << configuration.error().message << "\n\n" << classification::UsageText();
    return 2;
  }

  const auto outcome = classification::RunPipeline(*configuration);
  if (!outcome) {
    std::cerr << "Error: " << outcome.error().message << '\n';
    return 1;
  }

  std::cout << classification::FormatOutcome(*outcome);
  if (configuration->predictions_path) {
    std::cout << "\nPredictions written to " << configuration->predictions_path->string() << '\n';
  }
  return 0;
}
