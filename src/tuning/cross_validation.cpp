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
#include "classification/tuning/cross_validation.hpp"

#include <algorithm>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>

#include "classification/data/dataset_split.hpp"

namespace classification {

std::vector<Fold> StratifiedFolds(std::span<const int> classes, std::size_t fold_count,
                                  std::uint64_t seed) {
  if (fold_count < 2 || fold_count > classes.size()) {
    throw std::invalid_argument("the number of folds must be between 2 and the number of objects");
  }
  std::map<int, std::vector<std::size_t>> objects_by_class;
  for (std::size_t object = 0; object < classes.size(); ++object) {
    objects_by_class[classes[object]].push_back(object);
  }

  std::mt19937_64 random_engine(seed);
  std::vector<std::size_t> fold_of_object(classes.size(), 0);
  std::size_t next_fold = 0;
  for (auto& [class_index, objects] : objects_by_class) {
    std::ranges::shuffle(objects, random_engine);
    for (const std::size_t object : objects) {
      fold_of_object[object] = next_fold;
      next_fold = (next_fold + 1) % fold_count;
    }
  }

  std::vector<Fold> folds(fold_count);
  for (std::size_t object = 0; object < classes.size(); ++object) {
    for (std::size_t fold = 0; fold < fold_count; ++fold) {
      (fold == fold_of_object[object] ? folds[fold].validation_positions : folds[fold].train_positions)
          .push_back(object);
    }
  }
  return folds;
}

std::vector<std::size_t> StratifiedSubsetPositions(std::span<const int> classes,
                                                   std::size_t subset_size, std::uint64_t seed) {
  if (subset_size == 0 || subset_size >= classes.size()) {
    std::vector<std::size_t> all(classes.size());
    std::iota(all.begin(), all.end(), std::size_t{0});
    return all;
  }
  const double fraction = static_cast<double>(subset_size) / static_cast<double>(classes.size());
  return StratifiedSplit(classes, std::min(fraction, 0.999), seed, true).test;
}

}
