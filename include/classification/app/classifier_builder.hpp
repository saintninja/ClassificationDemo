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

#include <memory>
#include <optional>
#include <span>
#include <string>

#include "classification/app/run_configuration.hpp"
#include "classification/classifiers/classifier.hpp"
#include "classification/tuning/parameter_tuning.hpp"

namespace classification {

struct TuningSummary {
  std::string parameter_name;
  TuningResult result;
};

struct BuiltClassifier {
  std::unique_ptr<Classifier> classifier;
  std::optional<TuningSummary> tuning;
};

[[nodiscard]] BuiltClassifier BuildClassifier(const RunConfiguration& configuration,
                                              const Matrix& training_features,
                                              std::span<const int> training_classes,
                                              std::size_t class_count);

}
