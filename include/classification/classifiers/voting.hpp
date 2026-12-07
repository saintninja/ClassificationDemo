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

#include <span>

#include "classification/classifiers/classifier.hpp"
#include "classification/classifiers/neighbor_search.hpp"
#include "classification/classifiers/neighbor_weights.hpp"
#include "classification/classifiers/window_kernels.hpp"

namespace classification {

[[nodiscard]] Prediction VoteByNeighbors(std::span<const Neighbor> neighbors,
                                         std::span<const int> training_classes,
                                         std::size_t class_count, const NeighborWeight& weight);

[[nodiscard]] Prediction VoteByWindow(std::span<const double> distances,
                                      std::span<const int> training_classes,
                                      std::span<const double> class_priors, const WindowKernel& kernel,
                                      double window_width);

[[nodiscard]] std::vector<double> ClassPriors(std::span<const int> training_classes,
                                              std::size_t class_count);

}
