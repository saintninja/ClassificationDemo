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

#include <cstdint>
#include <span>
#include <vector>

namespace classification {

struct Fold {
  std::vector<std::size_t> train_positions;
  std::vector<std::size_t> validation_positions;
};

[[nodiscard]] std::vector<Fold> StratifiedFolds(std::span<const int> classes, std::size_t fold_count,
                                                std::uint64_t seed);

[[nodiscard]] std::vector<std::size_t> StratifiedSubsetPositions(std::span<const int> classes,
                                                                 std::size_t subset_size,
                                                                 std::uint64_t seed);

}
