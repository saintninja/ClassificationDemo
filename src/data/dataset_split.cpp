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
#include "classification/data/dataset_split.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <stdexcept>

namespace classification {

SplitIndices StratifiedSplit(std::span<const int> classes, double test_fraction, std::uint64_t seed,
                             bool shuffle) {
  if (!(test_fraction > 0.0 && test_fraction < 1.0)) {
    throw std::invalid_argument("test fraction must be between 0 and 1 exclusive");
  }
  std::map<int, std::vector<std::size_t>> objects_by_class;
  for (std::size_t object = 0; object < classes.size(); ++object) {
    objects_by_class[classes[object]].push_back(object);
  }

  std::mt19937_64 random_engine(seed);
  SplitIndices split;
  for (auto& [class_index, objects] : objects_by_class) {
    if (shuffle) {
      std::ranges::shuffle(objects, random_engine);
    }
    const auto desired_test_count = static_cast<std::size_t>(
        std::llround(test_fraction * static_cast<double>(objects.size())));
    const std::size_t test_count =
        objects.size() < 2 ? 0 : std::clamp<std::size_t>(desired_test_count, 1, objects.size() - 1);
    const std::size_t train_count = objects.size() - test_count;
    split.train.insert(split.train.end(), objects.begin(), objects.begin() + static_cast<std::ptrdiff_t>(train_count));
    split.test.insert(split.test.end(), objects.begin() + static_cast<std::ptrdiff_t>(train_count), objects.end());
  }
  std::ranges::sort(split.train);
  std::ranges::sort(split.test);
  if (split.train.empty() || split.test.empty()) {
    throw std::invalid_argument("the dataset is too small to be split into training and test parts");
  }
  return split;
}

}
