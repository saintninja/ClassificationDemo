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

#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "classification/classifiers/classifier.hpp"
#include "classification/core/result.hpp"

namespace classification {

[[nodiscard]] Result<void> WritePredictions(const std::filesystem::path& path,
                                            const std::vector<std::string>& class_names,
                                            std::span<const int> true_classes,
                                            const std::vector<Prediction>& predictions);

}
